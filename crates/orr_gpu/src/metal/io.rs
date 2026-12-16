//! Loads from files straight into buffers and textures, through Metal's fast resource loading.

use std::ffi::c_void;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

use block2::RcBlock;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, NSURL};
use objc2_metal::{
    MTL4CommandEncoder, MTL4CommandQueue, MTL4VisibilityOptions, MTLDevice, MTLIOCommandBuffer,
    MTLIOCommandQueue, MTLIOCommandQueueDescriptor, MTLIOCommandQueueType, MTLIOCompressionMethod,
    MTLIOFileHandle, MTLIOStatus, MTLSharedEvent, MTLStages,
};
use orr_io::MetalIoMethod;

use super::command::{CommandList, Finished};
use super::device::{Device, Shared, metal_error};
use super::queue::Queue;
use super::texture::{Texture, extent, origin, pitches};
use super::{Obj, lock};
use crate::{Error, GpuPtr, TextureRegion, TimelinePoint};

/// A file open for [`CommandList::load_from_file`] and
/// [`CommandList::load_rows_to_texture_from_file`]: plain, or a Metal IO file
/// (`MTLIOCreateCompressionContext`) read by its decoded offsets.
pub struct IoFile {
    handle: Obj<ProtocolObject<dyn MTLIOFileHandle>>,
}

/// A load a list records, encoded into the IO command buffer of its submit.
pub(super) type IoLoad = Box<dyn FnOnce(&ProtocolObject<dyn MTLIOCommandBuffer>) + Send>;

/// The device's IO command queue and the event its command buffers signal.
pub(super) struct IoQueue {
    queue: Obj<ProtocolObject<dyn MTLIOCommandQueue>>,
    event: Obj<ProtocolObject<dyn MTLSharedEvent>>,
    /// The event's last value, held while a command buffer takes the next and commits, so the
    /// serial queue runs them in the order of their values.
    last: Mutex<u64>,
    /// The outcomes of committed file loads, by the point of their submit.
    outcomes: Mutex<Outcomes>,
    /// Notified as each command buffer's completion handler records its outcome.
    resolved: Condvar,
}

/// The submits whose file loads have not reported yet, and those whose loads failed with
/// Metal's reason, until [`Device::check_file_loads`] takes them.
#[derive(Default)]
struct Outcomes {
    pending: Vec<TimelinePoint>,
    failed: Vec<(TimelinePoint, String)>,
}

impl Outcomes {
    /// The lowest pending value of `timeline`; `u64::MAX` when none is pending.
    fn unreported(&self, timeline: u32) -> u64 {
        (self.pending.iter())
            .filter(|p| p.timeline == timeline)
            .map(|p| p.value)
            .min()
            .unwrap_or(u64::MAX)
    }
}

impl IoQueue {
    fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, Error> {
        let desc = MTLIOCommandQueueDescriptor::new();
        // Serial, so its command buffers signal the event in order.
        desc.setType(MTLIOCommandQueueType::Serial);
        let queue = device
            .newIOCommandQueueWithDescriptor_error(&desc)
            .map_err(|e| metal_error("newIOCommandQueueWithDescriptor", &e))?;
        let event = device.newSharedEvent().ok_or_else(|| Error::Metal {
            call: "newSharedEvent",
            message: "file loads".into(),
        })?;
        Ok(Self {
            queue: Obj(queue),
            event: Obj(event),
            last: Mutex::new(0),
            outcomes: Mutex::default(),
            resolved: Condvar::new(),
        })
    }
}

impl Shared {
    /// Whether Metal has reported the outcome of the file loads of the submits up to `point` on
    /// its timeline, waiting up to `timeout` for them. Metal stops a queue's wait for an IO
    /// command buffer after a few seconds, so a submit's work can complete before its loads
    /// have.
    pub(super) fn file_loads_reported(&self, point: TimelinePoint, timeout: Duration) -> bool {
        let Some(io) = self.io.get() else {
            return true;
        };
        let outcomes = lock(&io.outcomes);
        let (outcomes, _) = io
            .resolved
            .wait_timeout_while(outcomes, timeout, |o| {
                o.unreported(point.timeline) <= point.value
            })
            .unwrap_or_else(PoisonError::into_inner);
        outcomes.unreported(point.timeline) > point.value
    }

    /// The first value of `timeline` whose submit's file loads Metal has not reported yet;
    /// `u64::MAX` when there is none.
    pub(super) fn file_loads_unreported(&self, timeline: u32) -> u64 {
        self.io
            .get()
            .map_or(u64::MAX, |io| lock(&io.outcomes).unreported(timeline))
    }
}

impl Device {
    /// Opens `path` for loads straight into buffers and textures: a Metal IO file compressed
    /// with `method`, or a plain file without. Needs [`Caps::file_loads`](crate::Caps).
    pub fn open_io_file(
        &self,
        path: &Path,
        method: Option<MetalIoMethod>,
    ) -> Result<IoFile, Error> {
        let shared = &self.shared;
        if shared.io.get().is_none() {
            let io = IoQueue::new(&shared.device)?;
            let _ = shared.io.set(io);
        }
        let url = NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()));
        let handle = match method {
            Some(m) => shared
                .device
                .newIOFileHandleWithURL_compressionMethod_error(&url, compression(m)),
            None => shared.device.newIOFileHandleWithURL_error(&url),
        }
        .map_err(|e| metal_error("newIOFileHandleWithURL", &e))?;
        Ok(IoFile {
            handle: Obj(handle),
        })
    }

    /// Reads `dst.len()` bytes at `offset` of `file` into `dst` on the CPU, waiting for them:
    /// for checks of the file the device loads from.
    pub fn read_io_file(&self, file: &IoFile, offset: u64, dst: &mut [u8]) -> Result<(), Error> {
        let io = self
            .shared
            .io
            .get()
            .expect("an open IoFile made the IO queue");
        let buffer = io.queue.commandBuffer();
        // SAFETY: `dst` holds the bytes and outlives the wait below; Metal checks the range.
        unsafe {
            buffer.loadBytes_size_sourceHandle_sourceHandleOffset(
                NonNull::from(&mut *dst).cast::<c_void>(),
                dst.len(),
                &file.handle,
                offset as usize,
            );
        }
        buffer.commit();
        buffer.waitUntilCompleted();
        match failure(&buffer) {
            None => Ok(()),
            Some(message) => Err(Error::Metal {
                call: "MTLIOCommandBuffer loadBytes",
                message,
            }),
        }
    }

    /// Fails when the file loads of a submit that signals one of `points`, which have all
    /// completed, failed, leaving their destinations undefined. Asked once per point.
    pub fn check_file_loads(&self, points: &[TimelinePoint]) -> Result<(), Error> {
        let Some(io) = self.shared.io.get() else {
            return Ok(());
        };
        let mut outcomes = lock(&io.outcomes);
        let mut failed = outcomes.failed.extract_if(.., |(p, _)| points.contains(p));
        match failed.next() {
            None => Ok(()),
            Some((_, message)) => {
                failed.for_each(drop);
                Err(Error::Metal {
                    call: "MTLIOCommandBuffer",
                    message,
                })
            }
        }
    }
}

/// Why a completed IO command buffer failed; none when its commands ran.
fn failure(b: &ProtocolObject<dyn MTLIOCommandBuffer>) -> Option<String> {
    (b.status() != MTLIOStatus::Complete).then(|| {
        b.error().map_or_else(
            || "canceled".into(),
            |e| e.localizedDescription().to_string(),
        )
    })
}

fn compression(m: MetalIoMethod) -> MTLIOCompressionMethod {
    match m {
        MetalIoMethod::Zlib => MTLIOCompressionMethod::Zlib,
        MetalIoMethod::Lzfse => MTLIOCompressionMethod::LZFSE,
        MetalIoMethod::Lz4 => MTLIOCompressionMethod::LZ4,
        MetalIoMethod::Lzma => MTLIOCompressionMethod::LZMA,
        MetalIoMethod::LzBitmap => MTLIOCompressionMethod::LZBitmap,
    }
}

impl CommandList<'_> {
    /// Loads `bytes` bytes at `offset` of `file` into `dst`. A list's file loads complete
    /// before any of its other commands run, after what its submit waits for; unlike its
    /// commands, they don't wait for the work submitted to its queue before it. Needs
    /// [`Caps::file_loads`](crate::Caps).
    pub fn load_from_file(&mut self, file: &IoFile, offset: u64, dst: GpuPtr<u8>, bytes: u64) {
        let (buffer, at) = self.buffer_at(dst.address().0, bytes, "file load destination");
        let handle = file.handle.clone();
        self.loads.push(Box::new(move |io| {
            // SAFETY: the destination lies within a live buffer (checked above), which the
            // list keeps until its submit completes; Metal checks the file range.
            unsafe {
                io.loadBuffer_offset_size_sourceHandle_sourceHandleOffset(
                    &buffer,
                    at as usize,
                    bytes as usize,
                    &handle,
                    offset as usize,
                );
            }
        }));
    }

    /// Loads texels into `region` of `dst` from `offset` of `file`, whose rows start
    /// `row_texels` texels apart, as [`CommandList::copy_rows_to_texture`] reads them; with
    /// [`CommandList::load_from_file`]'s ordering.
    pub fn load_rows_to_texture_from_file(
        &mut self,
        file: &IoFile,
        offset: u64,
        dst: &Texture,
        region: &TextureRegion,
        row_texels: u32,
    ) {
        let (row, image) = pitches(dst.desc().format, region, row_texels);
        let layer = image * u64::from(region.extent[2].max(1));
        let (texture, region, aliased) = dst.copied(region);
        let handle = file.handle.clone();
        self.loads.push(Box::new(move |io| {
            for l in 0..region.layers {
                // SAFETY: the texture lives until the submit completes (kept below); Metal
                // checks the region and the file range.
                unsafe {
                    io.loadTexture_slice_level_size_sourceBytesPerRow_sourceBytesPerImage_destinationOrigin_sourceHandle_sourceHandleOffset(
                        &texture,
                        (region.base_layer + l) as usize,
                        region.mip as usize,
                        extent(region.extent),
                        row as usize,
                        image as usize,
                        origin(region.offset),
                        &handle,
                        (offset + layer * u64::from(l)) as usize,
                    );
                }
            }
        }));
        if aliased {
            // What samples the texture reads the twin's writes by other addresses.
            let scratch = self.scratch();
            self.record(move |e| {
                e.carrier(&scratch)
                    .barrierAfterStages_beforeQueueStages_visibilityOptions(
                        MTLStages::All,
                        MTLStages::All,
                        MTL4VisibilityOptions::Device | MTL4VisibilityOptions::ResourceAlias,
                    );
            });
        }
        self.keep.push(Box::new(dst.raw.clone()));
    }
}

impl Queue {
    /// Encodes the file loads of `finished` into one IO command buffer that starts after
    /// `wait`, and makes the queue's next commits wait for it.
    pub(super) fn commit_loads(
        &self,
        wait: &[TimelinePoint],
        finished: &mut [Finished],
        point: TimelinePoint,
    ) {
        if finished.iter().all(|f| f.loads.is_empty()) {
            return;
        }
        let io = self
            .shared
            .io
            .get()
            .expect("file loads need a file opened by Device::open_io_file");
        let buffer = io.queue.commandBuffer();
        for p in wait {
            buffer.waitForEvent_value(&self.shared.event(p.timeline), p.value);
        }
        for f in finished.iter_mut() {
            for load in f.loads.drain(..) {
                load(&buffer);
            }
        }
        let mut last = lock(&io.last);
        *last += 1;
        let value = *last;
        buffer.signalEvent_value(&io.event, value);
        // Failed loads leave their destinations undefined: keep the point for
        // `Device::check_file_loads`.
        lock(&io.outcomes).pending.push(point);
        let shared = Arc::downgrade(&self.shared);
        let kind = self.kind;
        let done = RcBlock::new(move |b: NonNull<ProtocolObject<dyn MTLIOCommandBuffer>>| {
            // SAFETY: Metal passes a live command buffer for the call.
            let b = unsafe { b.as_ref() };
            let failed = failure(b);
            let Some(shared) = shared.upgrade() else {
                return;
            };
            let Some(io) = shared.io.get() else {
                return;
            };
            let mut outcomes = lock(&io.outcomes);
            outcomes.pending.retain(|&p| p != point);
            if let Some(why) = failed {
                outcomes
                    .failed
                    .push((point, format!("{kind:?} queue file loads: {why}")));
            }
            drop(outcomes);
            io.resolved.notify_all();
        });
        // SAFETY: Metal copies the block, which captures only `Send` values.
        unsafe { buffer.addCompletedHandler(RcBlock::as_ptr(&done)) };
        buffer.commit();
        drop(last);
        self.raw
            .waitForEvent_value(ProtocolObject::from_ref(&*io.event.0), value);
    }
}
