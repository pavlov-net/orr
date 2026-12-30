//! A view's transient targets: textures and buffers whose contents live within one render of
//! the view, placed so that targets whose spans in the fixed frame order do not overlap share
//! memory.

use std::sync::Arc;
#[cfg(debug_assertions)]
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use orr_gpu::{
    Allocation, CommandList, Device, GpuPtr, Hazards, ImageSlots, MemoryKind, MemoryPriority,
    Stages, StorageImageIndex, Texture, TextureDesc, TextureIndex, TextureMemory, TextureUsage,
    TimelinePoint, ViewDesc,
};

use crate::Result;

/// The steps of one view's render in the fixed frame order. A render of a view enters them
/// in this order; steps it does not run are skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ViewStep {
    /// Culling, raster and the G-buffer resolve.
    Raster,
    /// The scene's lighting pass, the view's paths and its media.
    Lighting,
    /// From here to [`Self::Transparency`] a render writes what only later steps read: the view's
    /// guides. A frame whose render overlaps the output passes of the frame before waits for
    /// them here.
    Guides,
    /// The transparency point.
    Transparency,
    /// Ray reconstruction.
    Rr,
    /// Hook inputs, the scene-referred hook and the scene-referred screenshot.
    SceneReferred,
    /// Metering, adaptation, motion blur, depth of field and glare.
    Exposure,
    /// Tone mapping.
    Tonemap,
    /// The display-linear hook.
    DisplayLinear,
    /// UI, compose and the display screenshot.
    Compose,
    /// Passes the consumer records after the render, up to the end of the frame.
    After,
}

#[cfg(debug_assertions)]
impl ViewStep {
    const ALL: [Self; 11] = [
        Self::Raster,
        Self::Lighting,
        Self::Guides,
        Self::Transparency,
        Self::Rr,
        Self::SceneReferred,
        Self::Exposure,
        Self::Tonemap,
        Self::DisplayLinear,
        Self::Compose,
        Self::After,
    ];
}

/// The steps a target's contents live through, both included.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Span {
    /// The step the contents are first written in.
    pub first: ViewStep,
    /// The last step that reads them.
    pub last: ViewStep,
}

impl Span {
    /// The steps from `first` to `last`, both included.
    pub const fn new(first: ViewStep, last: ViewStep) -> Self {
        Self { first, last }
    }

    #[cfg(debug_assertions)]
    fn contains(self, step: ViewStep) -> bool {
        self.first <= step && step <= self.last
    }

    fn overlaps(self, other: Span) -> bool {
        self.first <= other.last && other.first <= self.last
    }

    /// Written while the output passes of the render before may still run.
    fn early(self) -> bool {
        self.first < ViewStep::Guides
    }

    /// Read or written by the output passes.
    fn output(self) -> bool {
        self.last >= ViewStep::Rr
    }
}

/// What a target is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArenaKind {
    /// Sampled through one view of every mip and, with `STORAGE` usage, written through a
    /// storage view per mip.
    Texture(TextureDesc),
    /// Device-local bytes at a 256-byte aligned address.
    Buffer { bytes: u64 },
}

/// One target of a view's arena. Names are unique within an arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaRequest {
    name: &'static str,
    kind: ArenaKind,
    span: Span,
}

impl ArenaRequest {
    pub(crate) const fn name(&self) -> &'static str {
        self.name
    }

    /// A texture target called `name`, unique within the arena, whose contents live through `span`.
    pub const fn texture(name: &'static str, desc: TextureDesc, span: Span) -> Self {
        Self {
            name,
            kind: ArenaKind::Texture(desc),
            span,
        }
    }

    pub(crate) const fn buffer(name: &'static str, bytes: u64, span: Span) -> Self {
        Self {
            name,
            kind: ArenaKind::Buffer { bytes },
            span,
        }
    }
}

/// Offsets within the shared block are multiples of this, so a buffer and an image never
/// share a `bufferImageGranularity` page unless they alias on purpose.
const PLACEMENT: u64 = 64 << 10;

/// The step and layout the arena is at, which debug builds check every target access
/// against.
#[cfg(debug_assertions)]
#[derive(Default)]
struct Shared {
    /// 1 + the `ViewStep` index; 0 before the first step is entered.
    step: AtomicU8,
    generation: AtomicU64,
}

/// Where a target sits, for access checks in debug builds.
#[derive(Clone)]
struct Place {
    #[cfg(debug_assertions)]
    name: &'static str,
    #[cfg(debug_assertions)]
    span: Span,
    #[cfg(debug_assertions)]
    generation: u64,
    #[cfg(debug_assertions)]
    shared: Arc<Shared>,
}

impl Place {
    #[inline]
    fn check(&self) {
        #[cfg(debug_assertions)]
        {
            let generation = self.shared.generation.load(Ordering::Relaxed);
            assert_eq!(
                self.generation, generation,
                "view target {} used after its arena was laid out again",
                self.name
            );
            let step = self.shared.step.load(Ordering::Relaxed);
            if let Some(step) = step.checked_sub(1).map(|i| ViewStep::ALL[usize::from(i)]) {
                assert!(
                    self.span.contains(step),
                    "view target {} used at {step:?}, outside its span {:?}",
                    self.name,
                    self.span
                );
            }
        }
    }
}

/// A texture of a [`ViewArena`]. Its accessors check, in debug builds, that the arena's
/// current step lies in its span.
#[derive(Clone)]
pub struct ArenaTexture {
    texture: Arc<Texture>,
    sampled: TextureIndex,
    storage: Vec<StorageImageIndex>,
    _slots: Arc<ImageSlots>,
    place: Place,
}

impl ArenaTexture {
    /// The texture. Debug builds panic when it is taken outside its span.
    pub fn texture(&self) -> &Arc<Texture> {
        self.place.check();
        &self.texture
    }

    /// Every mip.
    pub fn sampled(&self) -> TextureIndex {
        self.place.check();
        self.sampled
    }

    /// `mip` alone; [`StorageImageIndex::NONE`] without `STORAGE` usage.
    pub fn storage(&self, mip: u32) -> StorageImageIndex {
        self.place.check();
        self.storage
            .get(mip as usize)
            .copied()
            .unwrap_or(StorageImageIndex::NONE)
    }
}

/// A buffer of a [`ViewArena`], checked like [`ArenaTexture`].
#[derive(Clone)]
pub(crate) struct ArenaBuffer {
    gpu: GpuPtr<u8>,
    place: Place,
}

impl ArenaBuffer {
    pub(crate) fn gpu<T>(&self) -> GpuPtr<T> {
        self.place.check();
        self.gpu.cast()
    }
}

enum Made {
    Texture(ArenaTexture),
    Buffer(ArenaBuffer),
}

struct Entry {
    request: ArenaRequest,
    /// Which renders of the view use it, where they take turns between two copies.
    copy: Option<usize>,
    /// Offset in the shared block; 0 without aliasing.
    offset: u64,
    bytes: u64,
    /// Shares bytes with another target, so it is discarded at its first step each render.
    aliased: bool,
    made: Made,
    /// Its own memory without aliasing.
    _own: Option<Allocation<u8>>,
}

/// One target's place in [`ArenaReport`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArenaTarget {
    /// The name it was requested under.
    pub name: &'static str,
    /// The steps its contents live through.
    pub span: Span,
    /// Offset in the shared block; 0 without aliasing.
    pub offset: u64,
    /// Its size in bytes.
    pub bytes: u64,
    /// Whether it shares bytes of the block with other targets.
    pub aliased: bool,
}

/// What a view's arena holds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArenaReport {
    /// Device memory the targets take: the shared block with aliasing, else the sum.
    pub bytes: u64,
    /// The targets' sizes summed.
    pub unaliased_bytes: u64,
    /// Every target, in the order they were requested.
    pub targets: Vec<ArenaTarget>,
}

/// Which of the two copies of its targets a view's render uses, by turns, and until when the output
/// passes of the last render of each read it.
struct Copies<P> {
    current: usize,
    read: [Option<P>; 2],
}

impl<P: Copy> Copies<P> {
    fn new() -> Self {
        Self {
            current: 0,
            read: [None; 2],
        }
    }

    /// Moves on to the other copy for the next render.
    fn turn(&mut self) {
        self.current ^= 1;
    }

    /// The output passes that `point` signals, submitted now, read the current copy.
    fn submitted(&mut self, point: P) {
        self.read[self.current] = Some(point);
    }

    /// What a render that writes the current copy waits for.
    fn wait(&self) -> Option<P> {
        self.read[self.current]
    }
}

/// One view's transient targets. With aliasing they sit in one device-local block, and
/// targets whose spans do not overlap share bytes; without it each has its own memory.
/// A render lays the arena out once, before its first step ([`Self::layout`]), and then
/// enters each step it runs in order ([`Self::enter`]), which discards the aliased targets
/// that start there after a barrier from everything before. A target's contents are
/// undefined outside its span, and debug builds panic when a target is accessed outside it.
pub struct ViewArena {
    device: Device,
    aliasing: bool,
    /// What [`Self::layout`] was last asked for.
    overlapping: bool,
    requests: Vec<ArenaRequest>,
    entries: Vec<Entry>,
    copies: Copies<TimelinePoint>,
    block: Option<Allocation<u8>>,
    generation: u64,
    step: Option<ViewStep>,
    #[cfg(debug_assertions)]
    shared: Arc<Shared>,
}

impl ViewArena {
    /// An empty arena on `device`. With `aliasing`, targets whose spans do not overlap share
    /// memory.
    pub fn new(device: &Device, aliasing: bool) -> Self {
        Self {
            device: device.clone(),
            aliasing,
            overlapping: false,
            requests: Vec::new(),
            entries: Vec::new(),
            copies: Copies::new(),
            block: None,
            generation: 0,
            step: None,
            #[cfg(debug_assertions)]
            shared: Arc::default(),
        }
    }

    /// Whether targets whose spans do not overlap share memory.
    pub fn aliasing(&self) -> bool {
        self.aliasing
    }

    /// Changes on every new layout; targets taken before it are stale.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Makes the targets `requests` name, in place of the arena's, unless it holds exactly
    /// those already. New textures are discarded into `list`. Ends the arena's last render:
    /// no step is current until [`Self::enter`]. Returns whether it made new targets.
    ///
    /// With `overlapping`, the render's steps before [`ViewStep::Guides`] may run beside the
    /// steps from [`ViewStep::Rr`] on of the render before: a target live in both has two copies
    /// that renders take in turn, and targets live in one share no memory with targets live in
    /// the other.
    pub fn layout(
        &mut self,
        requests: &[ArenaRequest],
        overlapping: bool,
        list: &mut CommandList<'_>,
    ) -> Result<bool> {
        self.set_step(None);
        if self.overlapping == overlapping && self.requests == requests {
            if self.entries.iter().any(|e| e.copy.is_some()) {
                self.copies.turn();
                self.next_generation();
            }
            return Ok(false);
        }
        for (i, r) in requests.iter().enumerate() {
            assert!(
                requests[..i].iter().all(|o| o.name != r.name),
                "view target {} requested twice",
                r.name
            );
        }
        self.release();
        self.overlapping = overlapping;
        self.copies = Copies::new();
        self.next_generation();
        let copies: Vec<(ArenaRequest, Option<usize>)> = requests
            .iter()
            .flat_map(|r| {
                if overlapping && r.span.early() && r.span.output() {
                    vec![(*r, Some(0)), (*r, Some(1))]
                } else {
                    vec![(*r, None)]
                }
            })
            .collect();
        let requests: Vec<ArenaRequest> = copies.iter().map(|c| c.0).collect();
        let requests = &requests[..];

        let sizes: Vec<(u64, u64)> = requests.iter().map(|r| self.requirements(r)).collect();
        let offsets = if self.aliasing {
            place(requests, &sizes, overlapping)
        } else {
            vec![0; requests.len()]
        };
        let end = offsets
            .iter()
            .zip(&sizes)
            .map(|(o, (bytes, _))| o + bytes)
            .max()
            .unwrap_or(0);
        if self.aliasing && end > 0 {
            self.block = Some(self.device.gpu_malloc_with_priority(
                MemoryKind::DeviceLocal,
                MemoryPriority::High,
                end,
                "view targets",
            )?);
        }
        for (i, r) in requests.iter().enumerate() {
            let (bytes, _) = sizes[i];
            let aliased = self.aliasing
                && (0..requests.len()).any(|j| {
                    j != i
                        && offsets[j] < offsets[i] + bytes
                        && offsets[i] < offsets[j] + sizes[j].0
                });
            let place = Place {
                #[cfg(debug_assertions)]
                name: r.name,
                #[cfg(debug_assertions)]
                span: r.span,
                #[cfg(debug_assertions)]
                generation: self.generation,
                #[cfg(debug_assertions)]
                shared: Arc::clone(&self.shared),
            };
            let (made, own) = match r.kind {
                ArenaKind::Texture(desc) => {
                    let memory = match &self.block {
                        Some(block) => TextureMemory::Placed {
                            block,
                            offset: offsets[i],
                        },
                        None => TextureMemory::Dedicated,
                    };
                    let texture = self.device.create_texture(&desc, memory, r.name)?;
                    list.discard(&texture);
                    (Made::Texture(self.views(texture, &desc, place)?), None)
                }
                ArenaKind::Buffer { bytes } => {
                    let (gpu, own) = match &self.block {
                        Some(block) => (block.gpu().offset(offsets[i]), None),
                        None => {
                            let a = self.device.gpu_malloc::<u8>(
                                MemoryKind::DeviceLocal,
                                bytes.max(1),
                                r.name,
                            )?;
                            (a.gpu(), Some(a))
                        }
                    };
                    (Made::Buffer(ArenaBuffer { gpu, place }), own)
                }
            };
            self.entries.push(Entry {
                request: *r,
                copy: copies[i].1,
                offset: offsets[i],
                bytes,
                aliased,
                made,
                _own: own,
            });
        }
        self.requests = copies
            .iter()
            .filter(|c| c.1 != Some(1))
            .map(|c| c.0)
            .collect();
        Ok(true)
    }

    /// Makes targets taken before it stale.
    fn next_generation(&mut self) {
        self.generation += 1;
        #[cfg(debug_assertions)]
        {
            self.shared
                .generation
                .store(self.generation, Ordering::Relaxed);
            for e in &mut self.entries {
                match &mut e.made {
                    Made::Texture(t) => t.place.generation = self.generation,
                    Made::Buffer(b) => b.place.generation = self.generation,
                }
            }
        }
    }

    /// The output passes that last read the copies this render uses, which its steps before
    /// [`ViewStep::Guides`] wait for to write them beside the output passes of the render before.
    pub(crate) fn copies_read(&self) -> Option<TimelinePoint> {
        self.copies.wait()
    }

    /// This render's output passes were submitted, which `point` signals.
    pub(crate) fn output_submitted(&mut self, point: TimelinePoint) {
        self.copies.submitted(point);
    }

    /// Whether this render uses `e`.
    fn current(&self, e: &Entry) -> bool {
        e.copy.is_none_or(|c| c == self.copies.current)
    }

    /// Enters `step` of a render: after one barrier from all earlier work, discards the
    /// aliased textures whose span starts there. Steps are entered in order.
    pub fn enter(&mut self, step: ViewStep, list: &mut CommandList<'_>) {
        debug_assert!(
            self.step.is_none_or(|s| s < step),
            "view step {step:?} entered after {:?}",
            self.step
        );
        self.set_step(Some(step));
        let mut starts = self
            .entries
            .iter()
            .filter(|e| e.aliased && e.request.span.first == step && self.current(e))
            .peekable();
        if starts.peek().is_none() {
            return;
        }
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        for e in starts {
            if let Made::Texture(t) = &e.made {
                list.discard(&t.texture);
            }
        }
    }

    /// The texture `name`, if the layout holds one.
    pub fn texture(&self, name: &str) -> Option<&ArenaTexture> {
        self.entries.iter().find_map(|e| match &e.made {
            Made::Texture(t) if e.request.name == name && self.current(e) => Some(t),
            _ => None,
        })
    }

    /// The buffer `name`, if the layout holds one.
    pub(crate) fn buffer(&self, name: &str) -> Option<&ArenaBuffer> {
        self.entries.iter().find_map(|e| match &e.made {
            Made::Buffer(b) if e.request.name == name && self.current(e) => Some(b),
            _ => None,
        })
    }

    /// What the arena holds as last laid out.
    pub fn report(&self) -> ArenaReport {
        let unaliased_bytes = self.entries.iter().map(|e| e.bytes).sum();
        ArenaReport {
            bytes: self
                .block
                .as_ref()
                .map_or(unaliased_bytes, Allocation::size),
            unaliased_bytes,
            targets: self
                .entries
                .iter()
                .map(|e| ArenaTarget {
                    name: e.request.name,
                    span: e.request.span,
                    offset: e.offset,
                    bytes: e.bytes,
                    aliased: e.aliased,
                })
                .collect(),
        }
    }

    /// Drops every target, freeing their views once submitted work is done with them.
    fn release(&mut self) {
        self.entries.clear();
        self.block = None;
        self.requests.clear();
    }

    fn set_step(&mut self, step: Option<ViewStep>) {
        self.step = step;
        #[cfg(debug_assertions)]
        self.shared
            .step
            .store(step.map_or_default(|s| s as u8 + 1), Ordering::Relaxed);
    }

    /// Size and alignment of a target's memory.
    fn requirements(&self, r: &ArenaRequest) -> (u64, u64) {
        match r.kind {
            ArenaKind::Texture(desc) => self.device.texture_requirements(&desc),
            ArenaKind::Buffer { bytes } => (bytes.max(1), 256),
        }
    }

    fn views(&self, texture: Texture, desc: &TextureDesc, place: Place) -> Result<ArenaTexture> {
        let mut slots = ImageSlots::new(&self.device);
        let sampled = slots.sampled(&texture, &ViewDesc::default())?;
        let mut storage = Vec::new();
        if desc.usage.contains(TextureUsage::STORAGE) {
            for mip in 0..desc.mips {
                let view = ViewDesc {
                    base_mip: mip,
                    mips: 1,
                    ..ViewDesc::default()
                };
                storage.push(slots.storage(&texture, &view)?);
            }
        }
        Ok(ArenaTexture {
            texture: Arc::new(texture),
            sampled,
            storage,
            _slots: Arc::new(slots),
            place,
        })
    }
}

impl Drop for ViewArena {
    fn drop(&mut self) {
        self.release();
    }
}

/// Offsets for `requests` (sizes and alignments in `sizes`): largest first, each at the
/// lowest offset clear of every target placed before it whose span overlaps its own. With
/// `overlapping`, targets of the steps before [`ViewStep::Guides`] also stay clear of those the
/// output passes use.
fn place(requests: &[ArenaRequest], sizes: &[(u64, u64)], overlapping: bool) -> Vec<u64> {
    let conflict = |a: Span, b: Span| {
        a.overlaps(b) || (overlapping && (a.early() && b.output() || b.early() && a.output()))
    };
    let mut order: Vec<usize> = (0..requests.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(sizes[i].0), i));
    let mut offsets = vec![0u64; requests.len()];
    let mut placed: Vec<usize> = Vec::new();
    for &i in &order {
        let (bytes, align) = sizes[i];
        let align = align.max(PLACEMENT);
        let mut busy: Vec<(u64, u64)> = placed
            .iter()
            .filter(|&&j| conflict(requests[j].span, requests[i].span))
            .map(|&j| (offsets[j], offsets[j] + sizes[j].0))
            .collect();
        busy.sort_unstable();
        let mut at = 0;
        for (start, end) in busy {
            if at + bytes <= start {
                break;
            }
            at = at.max(end.next_multiple_of(align));
        }
        offsets[i] = at;
        placed.push(i);
    }
    offsets
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer(name: &'static str, bytes: u64, first: ViewStep, last: ViewStep) -> ArenaRequest {
        ArenaRequest::buffer(name, bytes, Span::new(first, last))
    }

    #[test]
    fn a_render_waits_for_the_last_output_submitted_that_read_its_copies() {
        let mut copies = Copies::new();
        let mut waits = Vec::new();
        // The fourth render's frame fails, as do two in a row later.
        for render in 0..9 {
            copies.turn();
            waits.push(copies.wait());
            if ![3, 6, 7].contains(&render) {
                copies.submitted(render);
            }
        }
        let expected = [
            None,
            None,
            Some(0),
            Some(1),
            Some(2),
            Some(1),
            Some(4),
            Some(5),
            Some(4),
        ];
        assert_eq!(waits, expected);
    }

    #[test]
    fn disjoint_spans_share_and_overlapping_spans_do_not() {
        use ViewStep::*;
        let requests = [
            buffer("gbuffer", 4 * PLACEMENT, Raster, Transparency),
            buffer("radiance", 2 * PLACEMENT, Lighting, After),
            buffer("linear", 2 * PLACEMENT, SceneReferred, After),
            buffer("cull", PLACEMENT, Raster, Raster),
        ];
        let sizes: Vec<_> = requests
            .iter()
            .map(|r| match r.kind {
                ArenaKind::Buffer { bytes } => (bytes, 256),
                ArenaKind::Texture(_) => unreachable!(),
            })
            .collect();
        let offsets = place(&requests, &sizes, false);
        for i in 0..requests.len() {
            for j in 0..i {
                let disjoint =
                    offsets[i] + sizes[i].0 <= offsets[j] || offsets[j] + sizes[j].0 <= offsets[i];
                if requests[i].span.overlaps(requests[j].span) {
                    assert!(
                        disjoint,
                        "{} and {} overlap",
                        requests[i].name, requests[j].name
                    );
                }
            }
        }
        // linear fits in the G-buffer's bytes, after which nothing reads them.
        assert!(offsets[2] + sizes[2].0 <= sizes[0].0);
        let end = (0..4).map(|i| offsets[i] + sizes[i].0).max().unwrap();
        assert_eq!(end, 6 * PLACEMENT);
    }
}
