//! Hook points: consumer passes on a view's image after RR, at output resolution, with depth,
//! motion, a read-only source and the distortion field.

use orr_gpu::{
    CommandList, Device, Format, GpuPtr, Hazards, Stages, StorageImageIndex, Texture, TextureDesc,
    TextureIndex, TextureMemory, TextureUsage, ViewDesc,
};
use orr_scene::{ArenaRequest, Span, ViewConstants, ViewStep};

use crate::{Primaries, Result};

/// One run of a consumer hook. A screen warp reads [`Self::source`] and writes
/// [`Self::image`]; an overlay depth-tests against [`Self::depth`] in its own shader.
pub struct HookPass<'a, 'q> {
    /// The frame's command list, which the hook records into.
    pub cmd: &'a mut CommandList<'q>,
    /// The chain's image at this point; the hook writes it.
    pub image: StorageImageIndex,
    /// [`Self::image`] as it was before the hook, read-only.
    pub source: TextureIndex,
    /// R32F reverse-Z depth at [`Self::extent`].
    pub depth: TextureIndex,
    /// RG16F previous minus current UV at [`Self::extent`].
    pub motion: TextureIndex,
    /// Frame generation's distortion field at half of [`Self::extent`], rounded up; `NONE`
    /// unless the view has the field on. A hook that moves pixels reads
    /// [`Self::distortion_source`], composes its warp into it, writes every texel of
    /// [`Self::distortion`] and sets [`Self::distortion_written`].
    pub distortion: StorageImageIndex,
    /// The field before this hook, read-only; `NONE` unless the field is on.
    pub distortion_source: TextureIndex,
    /// Set by a hook that wrote [`Self::distortion`]; the field stays as it was otherwise.
    pub distortion_written: bool,
    /// The output extent the images are at.
    pub extent: [u32; 2],
    /// The view's constants: camera, projection and exposure.
    pub view: GpuPtr<ViewConstants>,
    /// Render pixels: each render sample sits at its pixel center minus the jitter.
    pub jitter: [f32; 2],
    /// The primaries of [`Self::image`]'s linear color: Rec.2020 for
    /// [`HookPoint::SceneReferred`], the display's ([`crate::ResolvedDisplay::primaries`]) for
    /// [`HookPoint::DisplayLinear`].
    pub primaries: Primaries,
}

/// Where a hook runs in a view's output chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookPoint {
    /// On RR's pre-exposed radiance, before metering.
    SceneReferred,
    /// On tonemap's display-linear image, before UI and compose.
    DisplayLinear,
}

/// The hooks a view sets this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hooks {
    /// Runs the hook at [`HookPoint::SceneReferred`].
    pub scene_referred: bool,
    /// Runs the hook at [`HookPoint::DisplayLinear`].
    pub display_linear: bool,
}

impl Hooks {
    /// Whether the view sets any hook.
    pub fn any(self) -> bool {
        self.scene_referred || self.display_linear
    }
}

/// The two output-resolution images a view's output chain alternates between: RGBA16F, or
/// RGBA32F for an accumulation reference's radiance.
/// [`Self::rr_output`] starts as RR's output, and tonemap writes [`Self::linear`] as the
/// display-linear target. A camera effect writes [`Self::linear`] and swaps the two. Each hook's
/// source is the other image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainImages {
    /// The image holding the radiance the next pass reads.
    pub rr_output: TextureIndex,
    /// The storage view of [`Self::rr_output`].
    pub rr_output_store: StorageImageIndex,
    /// The free image the next pass writes.
    pub linear: TextureIndex,
    /// The storage view of [`Self::linear`].
    pub linear_store: StorageImageIndex,
}

impl ChainImages {
    /// The chain after a pass that read `rr_output` and wrote `linear`.
    pub(crate) fn swapped(self) -> Self {
        Self {
            rr_output: self.linear,
            rr_output_store: self.linear_store,
            linear: self.rr_output,
            linear_store: self.rr_output_store,
        }
    }
}

/// A texture with a sampled and a storage view, both freed with it.
pub struct Image {
    texture: Texture,
    /// The sampled view, of every mip.
    pub sampled: TextureIndex,
    /// The storage view, of mip 0.
    pub storage: StorageImageIndex,
    bytes: u64,
    device: Device,
}

impl Image {
    /// A 2D image of `format` at `extent`, with one mip and sampled and storage usage.
    pub fn new(gpu: &Device, format: Format, extent: [u32; 2], name: &str) -> Result<Self> {
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        Self::with_desc(
            gpu,
            &TextureDesc::d2(format, extent[0], extent[1], usage),
            name,
        )
    }

    /// An image of `desc`, which has `SAMPLED` and `STORAGE` usage and may have more, such as
    /// `COLOR` for an upscaler that writes it as a render target. The sampled view covers every
    /// mip, the storage view mip 0.
    pub fn with_desc(gpu: &Device, desc: &TextureDesc, name: &str) -> Result<Self> {
        let texture = gpu.create_texture(desc, TextureMemory::Dedicated, name)?;
        let sampled = gpu.write_sampled(gpu.alloc_image_slot()?, &texture, &ViewDesc::default());
        let mip0 = ViewDesc {
            mips: 1,
            ..ViewDesc::default()
        };
        let storage = gpu.write_storage(gpu.alloc_image_slot()?, &texture, &mip0);
        Ok(Self {
            bytes: gpu.texture_requirements(desc).0,
            texture,
            sampled,
            storage,
            device: gpu.clone(),
        })
    }

    /// The texture.
    pub fn texture(&self) -> &Texture {
        &self.texture
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        self.device.free_image_slot_after_submitted(self.sampled.0);
        self.device.free_image_slot_after_submitted(self.storage.0);
    }
}

/// Frame generation's bidirectional distortion field (DLSS-FG's
/// `DLSSG.BidirectionalDistortionField`): RGBA16F at half the output resolution, RG the UV
/// offset from a presented pixel to its undistorted position, BA the reverse, zero for
/// identity. Two images ping-pong so each warping stage reads the previous field and writes
/// the next: [`OutputKernels::hook_inputs`](crate::OutputKernels::hook_inputs) clears it,
/// warping hooks and tonemap's lens distortion compose into it. A display keeps one.
pub struct DistortionField {
    images: [Image; 2],
    current: usize,
    fresh: bool,
    /// The frame whose stages wrote `current`; earlier stages this frame compose into it.
    written: Option<u64>,
}

impl DistortionField {
    /// A field for an output of `extent`.
    pub fn new(gpu: &Device, extent: [u32; 2]) -> Result<Self> {
        let half = Self::extent_for(extent);
        let image = || Image::new(gpu, Format::Rgba16Float, half, "distortion field");
        Ok(Self {
            images: [image()?, image()?],
            current: 0,
            fresh: true,
            written: None,
        })
    }

    pub(crate) fn extent_for(output: [u32; 2]) -> [u32; 2] {
        output.map(|n| n.div_ceil(2))
    }

    /// The field's extent: half the output's, rounded up.
    pub fn extent(&self) -> [u32; 2] {
        let [w, h, _] = self.images[0].texture.desc().extent;
        [w, h]
    }

    /// The field as the last stage left it: what frame generation reads.
    pub fn current(&self) -> TextureIndex {
        self.images[self.current].sampled
    }

    /// The texture of [`DistortionField::current`], for a frame generation recorded by hand.
    pub fn current_texture(&self) -> &Texture {
        self.images[self.current].texture()
    }

    pub(crate) fn current_storage(&self) -> StorageImageIndex {
        self.images[self.current].storage
    }

    /// Records the discard each image needs before its first write.
    pub(crate) fn prepare(&mut self, list: &mut CommandList<'_>) {
        if std::mem::take(&mut self.fresh) {
            for image in &self.images {
                list.discard(image.texture());
            }
        }
    }

    /// Marks `current` as frame `frame`'s field, which later stages compose into.
    pub(crate) fn mark_written(&mut self, frame: u64) {
        self.written = Some(frame);
    }

    /// For a stage of frame `frame` that writes every texel: the image it writes and the
    /// field it composes into, `NONE` when no earlier stage wrote one this frame. Flips the
    /// field, so record the stage before any later one.
    pub(crate) fn compose_next(
        &mut self,
        list: &mut CommandList<'_>,
        frame: u64,
    ) -> (StorageImageIndex, TextureIndex) {
        self.prepare(list);
        let source = if self.written == Some(frame) {
            self.current()
        } else {
            TextureIndex::NONE
        };
        self.current ^= 1;
        self.written = Some(frame);
        (self.current_storage(), source)
    }
}

/// Arena names of the hook inputs.
pub(crate) const HOOK_DEPTH: &str = "hook depth";
pub(crate) const HOOK_MOTION: &str = "hook motion";

/// The hook inputs, depth and motion at the output `extent`, which a view's arena holds while
/// the view sets a hook: from the scene-referred step through the display-linear hook.
pub fn hook_requests(extent: [u32; 2]) -> Vec<ArenaRequest> {
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let span = Span::new(ViewStep::SceneReferred, ViewStep::DisplayLinear);
    let d2 = |format| TextureDesc::d2(format, extent[0], extent[1], usage);
    vec![
        ArenaRequest::texture(HOOK_DEPTH, d2(Format::R32Float), span),
        ArenaRequest::texture(HOOK_MOTION, d2(Format::Rg16Float), span),
    ]
}

/// What a frame's hooks run with, from [`crate::OutputKernels::hook_inputs`].
#[derive(Clone, Copy, Debug)]
pub struct HookInputs {
    pub(crate) hooks: Hooks,
    pub(crate) display_primaries: Primaries,
    pub(crate) depth: TextureIndex,
    pub(crate) motion: TextureIndex,
    pub(crate) extent: [u32; 2],
    pub(crate) view: GpuPtr<ViewConstants>,
    pub(crate) jitter: [f32; 2],
}

impl HookInputs {
    /// Records the hook at `point`, between barriers that order everything before it and
    /// make its writes visible to every later pass. `chain` is the chain as it stands at the
    /// point: for [`HookPoint::SceneReferred`] the one given to
    /// [`OutputKernels::hook_inputs`](crate::OutputKernels::hook_inputs), for
    /// [`HookPoint::DisplayLinear`] the one tonemap wrote. Pass the field given to
    /// `hook_inputs`.
    pub fn run(
        &self,
        list: &mut CommandList<'_>,
        point: HookPoint,
        chain: &ChainImages,
        field: Option<&mut DistortionField>,
        hook: &mut dyn FnMut(&mut HookPass<'_, '_>),
    ) {
        let (image, source, primaries) = match point {
            HookPoint::SceneReferred => {
                debug_assert!(self.hooks.scene_referred, "no scene_referred source copied");
                (chain.rr_output_store, chain.linear, Primaries::Rec2020)
            }
            HookPoint::DisplayLinear => {
                debug_assert!(
                    self.hooks.display_linear,
                    "no display_linear source written"
                );
                (chain.linear_store, chain.rr_output, self.display_primaries)
            }
        };
        let (distortion, distortion_source) = match &field {
            Some(f) => (f.images[f.current ^ 1].storage, f.current()),
            None => (StorageImageIndex::NONE, TextureIndex::NONE),
        };
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        let mut pass = HookPass {
            cmd: list,
            image,
            source,
            depth: self.depth,
            motion: self.motion,
            distortion,
            distortion_source,
            distortion_written: false,
            extent: self.extent,
            view: self.view,
            jitter: self.jitter,
            primaries,
        };
        hook(&mut pass);
        let written = pass.distortion_written;
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        if let Some(f) = field
            && written
        {
            f.current ^= 1;
        }
    }
}
