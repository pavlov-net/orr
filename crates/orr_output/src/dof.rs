//! Depth of field, after RR at output resolution or before it at render resolution with the
//! RR guide.

use orr_gpu::{
    AddressMode, Allocation, CommandList, ComputePipeline, Device, DispatchArgs, Filter, Format,
    GpuPtr, Hazards, MemoryKind, SamplerDesc, SamplerIndex, ShaderStage, SpecData, Stages,
    StorageImageIndex, TextureDesc, TextureIndex, TextureUsage, ViewDesc,
};
use orr_scene::{DepthOfField, Focus, Lens, Projection, ViewConstants};

use crate::passes::groups;
use crate::shaders::post::dof::{self, LensState, Root, Share, Sprite};
use crate::{Image, OverlayFront, Result, ViewOutput};

/// Half-resolution pixels across a CoC tile (`TILE` in `dof.slang`).
const TILE: u32 = 8;
/// Entries of the diaphragm table (`DIAPHRAGM_ENTRIES`).
const DIAPHRAGM_ENTRIES: u64 = 256;
/// The gather source's mips.
const MIPS: u32 = 5;

/// Where a view's depth of field runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DofPath {
    /// On RR's output at output resolution.
    #[default]
    AfterRr,
    /// On lighting's radiance at render resolution before RR, which reads the blurred
    /// radiance as its color and the change as
    /// [`depth_of_field_guide`](crate::ReconstructionInputs::depth_of_field_guide). A backend
    /// that doesn't [read](crate::GuideReads) the guide runs [`DofPath::AfterRr`] instead.
    Guide,
}

/// Blurring one view's radiance by its lens's circle of confusion.
#[derive(Clone, Copy, Debug)]
pub struct DepthOfFieldPass<'a> {
    /// Lighting's `rr_depth`: R32F reverse-Z at render resolution.
    pub rr_depth: TextureIndex,
    /// Lighting's `rr_motion`: RG16F previous minus current UV at render resolution.
    pub rr_motion: TextureIndex,
    /// Lighting's front layer, whose depth and motion the blur follows as far as it covers
    /// each pixel.
    pub overlay: Option<OverlayFront>,
    /// The source is RR's: each of its pixels holds the samples of many jittered frames, where
    /// `rr_depth` holds this frame's alone. The pass then accumulates how much of each pixel is
    /// out of focus. Unread on the guide path, whose source is one frame's.
    pub accumulated: bool,
    /// The extent the effect runs at: the output extent after RR, the render extent on the
    /// guide path.
    pub extent: [u32; 2],
    /// The render's view constants: projection, render extent, jitter, exposure slots and
    /// `delta_time`.
    pub view: GpuPtr<ViewConstants>,
    /// [`Lens::aperture_radius`](orr_scene::Lens::aperture_radius) under the view's projection; 0
    /// without depth of field.
    pub aperture_radius: f32,
    /// [`Lens::depth_of_field`](orr_scene::Lens::depth_of_field); `None` records nothing and frees
    /// the view's targets.
    pub depth_of_field: Option<DepthOfField>,
    /// The view's history reset this frame: the stabilizer restarts and autofocus snaps.
    pub history_reset: bool,
    /// orr's frame id.
    pub frame: u64,
    /// The view's output settings.
    pub output: &'a ViewOutput,
    /// The render extent, at which the hole mask is written and lighting's background layer
    /// read.
    pub render_extent: [u32; 2],
    /// With [`PostQuality::dof_ray_hole_fill`](crate::PostQuality::dof_ray_hole_fill): lighting's
    /// background layer this frame, traced from the [`DofHoleMask`] the view returned before it
    /// (`LightingView::dof_background_index`). `None`, and any layer in the frame after a
    /// history reset, leaves the fill guessed from the background around it.
    pub background: Option<TextureIndex>,
}

/// What lighting traces a view's background layer from (`orr_lighting::DofBackgroundPass`),
/// from [`crate::OutputView::dof_hole_mask`].
#[derive(Clone, Copy, Debug)]
pub struct DofHoleMask {
    /// R16F at the render extent, written by the view's last depth-of-field pass: per pixel
    /// near out-of-focus foreground, the reverse-Z depth nearer than which everything is
    /// foreground; 0 elsewhere.
    pub mask: TextureIndex,
    /// [`Lens::aperture_radius`](orr_scene::Lens::aperture_radius), m.
    pub aperture_radius: f32,
    /// The focus distance, m, as the view's last depth-of-field pass found it.
    pub focus_distance: GpuPtr<f32>,
}

pub(crate) struct DofKernels {
    lens: ComputePipeline,
    share: ComputePipeline,
    setup: ComputePipeline,
    stabilize: ComputePipeline,
    select: ComputePipeline,
    reduce: ComputePipeline,
    dilate: ComputePipeline,
    gather: ComputePipeline,
    splat: ComputePipeline,
    median_background: ComputePipeline,
    median_foreground: ComputePipeline,
    composite: ComputePipeline,
    mark: ComputePipeline,
    point: SamplerIndex,
    linear: SamplerIndex,
}

impl DofKernels {
    pub(crate) fn new(gpu: &Device) -> Result<Self> {
        let pipeline = |entry, name| -> Result<ComputePipeline> {
            let stage = ShaderStage::new(gpu, &dof::MODULE, entry, SpecData::default())?;
            Ok(gpu.create_compute_pipeline(&stage, name)?)
        };
        let sampler = |filter| {
            gpu.sampler(&SamplerDesc {
                mag: filter,
                min: filter,
                mip: Filter::Nearest,
                address: [AddressMode::ClampToEdge; 3],
                ..SamplerDesc::default()
            })
        };
        Ok(Self {
            lens: pipeline("lens", "dof_lens")?,
            share: pipeline("share", "dof_share")?,
            setup: pipeline("setup", "dof_setup")?,
            stabilize: pipeline("stabilize", "dof_stabilize")?,
            select: pipeline("select", "dof_select")?,
            reduce: pipeline("reduce", "dof_reduce")?,
            dilate: pipeline("dilate", "dof_dilate")?,
            gather: pipeline("gather", "dof_gather")?,
            splat: pipeline("splat", "dof_splat")?,
            median_background: pipeline("median_background", "dof_median_background")?,
            median_foreground: pipeline("median_foreground", "dof_median_foreground")?,
            composite: pipeline("composite", "dof_composite")?,
            mark: pipeline("mark", "dof_mark")?,
            point: sampler(Filter::Nearest)?,
            linear: sampler(Filter::Linear)?,
        })
    }

    /// The pass's root, reading `source` and writing `target` and, on the guide path, `guide`.
    /// Flips the targets' history.
    pub(crate) fn root(
        &self,
        targets: &mut DofTargets,
        pass: &DepthOfFieldPass<'_>,
        dof: &DepthOfField,
        source: TextureIndex,
        target: StorageImageIndex,
        guide: Option<StorageImageIndex>,
    ) -> Root {
        let [width, height] = pass.extent;
        let [half_width, half_height] = targets.half;
        let [tiles_x, tiles_y] = tiles(targets.half);
        let reset = pass.history_reset || std::mem::take(&mut targets.fresh);
        let (read, write) = targets.flip();
        let (history, stable) = (&targets.histories[read], &targets.histories[write]);
        let max_radius = 0.5 * dof.max_coc * height as f32;
        let rings = pass.output.post.dof_rings.max(1);
        // The gathers read mips whose filter reaches half a ring past the blur.
        let filter = 1.0 + 0.5 / (rings as f32 + 0.5);
        let [overlay_depth, overlay_motion, overlay_weight] = OverlayFront::indices(pass.overlay);
        let (auto_focus, focus_distance, [focus_u, focus_v], focus_speed) = match dof.focus {
            Focus::Manual { distance_m } => (0, distance_m, [0.5, 0.5], 0.0),
            Focus::Auto { uv, speed } => (1, 0.0, uv, speed),
        };
        let mut root = Root {
            view: pass.view,
            lens: targets.lens.gpu(),
            diaphragm: targets.diaphragm.gpu(),
            sprites: targets.sprites.gpu(),
            scatter: targets.scatter.gpu(),
            splats: targets.splats.gpu(),
            shares: targets
                .shares
                .as_ref()
                .map_or(GpuPtr::NULL, Allocation::gpu),
            rr_depth: pass.rr_depth,
            rr_motion: pass.rr_motion,
            overlay_depth,
            overlay_motion,
            overlay_weight,
            source,
            target,
            guide: guide.unwrap_or(StorageImageIndex::NONE),
            layer: targets.layer.sampled,
            layer_store: targets.layer.storage,
            history: history.sampled,
            history_store: history.storage,
            stable: stable.sampled,
            stable_store: stable.storage,
            chain: targets.chain.image.sampled,
            chain0: targets.chain.image.storage,
            chain1: targets.chain.mips[0],
            chain2: targets.chain.mips[1],
            chain3: targets.chain.mips[2],
            chain4: targets.chain.mips[3],
            chain_weights: targets.chain_weights.image.sampled,
            fronts: targets.fronts.image.sampled,
            front_radii: targets.front_radii.image.sampled,
            chain_weights1: targets.chain_weights.mips[0],
            chain_weights2: targets.chain_weights.mips[1],
            chain_weights3: targets.chain_weights.mips[2],
            chain_weights4: targets.chain_weights.mips[3],
            fronts1: targets.fronts.mips[0],
            fronts2: targets.fronts.mips[1],
            fronts3: targets.fronts.mips[2],
            fronts4: targets.fronts.mips[3],
            front_radii1: targets.front_radii.mips[0],
            front_radii2: targets.front_radii.mips[1],
            front_radii3: targets.front_radii.mips[2],
            front_radii4: targets.front_radii.mips[3],
            tiles: targets.tiles.sampled,
            tiles_store: targets.tiles.storage,
            dilated: targets.dilated.sampled,
            dilated_store: targets.dilated.storage,
            background: TextureIndex::NONE,
            mask_store: StorageImageIndex::NONE,
            holes_history: TextureIndex::NONE,
            holes: TextureIndex::NONE,
            holes_store: StorageImageIndex::NONE,
            point: self.point,
            linear: self.linear,
            width,
            height,
            half_width,
            half_height,
            tiles_x,
            tiles_y,
            mips: targets.mip_count,
            rings,
            max_sprites: targets.max_sprites,
            reach: 1 + (0.5 * max_radius * filter / TILE as f32) as i32,
            aperture_radius: pass.aperture_radius,
            f_number: dof.f_number,
            focus_distance,
            auto_focus,
            focus_u,
            focus_v,
            focus_speed,
            reset: u32::from(reset),
            hole_reset: 1,
            blades: dof.blades,
            round_at_f_number: dof.round_at_f_number,
            max_radius,
            after_exposure: u32::from(guide.is_none()),
            _pad0: 0,
        };
        if let Some(h) = targets.holes.as_mut() {
            let hole_reset = reset || std::mem::take(&mut h.fresh);
            // Lighting traced this frame's layer from the mask the last pass wrote.
            let traced = std::mem::replace(&mut h.written, true);
            if let Some(background) = pass.background.filter(|_| traced && !hole_reset) {
                root.background = background;
            }
            root.mask_store = h.mask.storage;
            root.holes_history = h.accumulated[read].sampled;
            root.holes = h.accumulated[write].sampled;
            root.holes_store = h.accumulated[write].storage;
            root.hole_reset = u32::from(hole_reset);
        }
        root
    }

    /// Records the pass, then a barrier.
    pub(crate) fn record(
        &self,
        list: &mut CommandList<'_>,
        name: &'static str,
        targets: &DofTargets,
        root: GpuPtr<Root>,
        extent: [u32; 2],
    ) {
        let half = targets.half;
        let step = |list: &mut CommandList<'_>| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        list.begin_pass(name, false);
        list.dispatch(&self.lens, root, [1, 1, 1]);
        step(list);
        if targets.shares.is_some() {
            list.dispatch(&self.share, root, groups(extent, 8));
            step(list);
        }
        list.dispatch(&self.setup, root, groups(half, 8));
        step(list);
        list.dispatch(&self.stabilize, root, groups(half, 8));
        step(list);
        list.dispatch(&self.select, root, groups(half, TILE));
        step(list);
        list.dispatch(&self.reduce, root, groups(half.map(|n| n.div_ceil(2)), 16));
        list.dispatch(&self.dilate, root, groups(tiles(half), 8));
        if let Some(h) = &targets.holes {
            list.dispatch(&self.mark, root, groups(h.extent, 8));
        }
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
        list.dispatch(&self.gather, root, groups(half, 8));
        let args: GpuPtr<DispatchArgs> = targets.scatter.gpu().offset(1).cast();
        list.dispatch_indirect(&self.splat, root, args);
        step(list);
        list.dispatch(&self.median_background, root, groups(half, 8));
        step(list);
        list.dispatch(&self.median_foreground, root, groups(half, 8));
        step(list);
        list.dispatch(&self.composite, root, groups(extent, 8));
        list.end_pass();
        step(list);
    }
}

fn tiles(half: [u32; 2]) -> [u32; 2] {
    half.map(|n| n.div_ceil(TILE))
}

/// Ray-traced hole filling's images, while `PostQuality::dof_ray_hole_fill` is on.
struct HoleTargets {
    /// R16F at the render extent: [`DofHoleMask::mask`].
    mask: Image,
    /// Half resolution: lighting's background layer accumulated, RGB radiance and A its
    /// sample count; they flip with the stabilizer's histories.
    accumulated: [Image; 2],
    /// The render extent.
    extent: [u32; 2],
    /// A pass wrote the mask, so lighting may trace from it.
    written: bool,
    /// New, so the next pass restarts the accumulation.
    fresh: bool,
}

impl HoleTargets {
    fn new(gpu: &Device, extent: [u32; 2], half: [u32; 2]) -> Result<Self> {
        let accumulated = || Image::new(gpu, Format::Rgba16Float, half, "dof holes");
        Ok(Self {
            mask: Image::new(gpu, Format::R16Float, extent, "dof hole mask")?,
            accumulated: [accumulated()?, accumulated()?],
            extent,
            written: false,
            fresh: true,
        })
    }

    fn images(&self) -> [&Image; 3] {
        [&self.mask, &self.accumulated[0], &self.accumulated[1]]
    }
}

/// An image with mips and a storage view of each that `reduce` writes.
struct Mips {
    image: Image,
    /// Four mips from the first written on; ones past the last alias it.
    mips: [StorageImageIndex; 4],
    device: Device,
}

impl Mips {
    /// `count` mips from `extent` down, written from mip `first` on.
    fn new(
        gpu: &Device,
        format: Format,
        extent: [u32; 2],
        count: u32,
        first: u32,
        name: &str,
    ) -> Result<Self> {
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        let image = Image::with_desc(
            gpu,
            &TextureDesc {
                mips: count,
                ..TextureDesc::d2(format, extent[0], extent[1], usage)
            },
            name,
        )?;
        let mut chain = Self {
            image,
            mips: [StorageImageIndex::NONE; 4],
            device: gpu.clone(),
        };
        for (i, m) in chain.mips.iter_mut().enumerate() {
            let view = ViewDesc {
                base_mip: (first + i as u32).min(count - 1),
                mips: 1,
                ..ViewDesc::default()
            };
            *m = gpu.write_storage(gpu.alloc_image_slot()?, chain.image.texture(), &view);
        }
        Ok(chain)
    }
}

impl Drop for Mips {
    fn drop(&mut self) {
        for m in self.mips {
            if m != StorageImageIndex::NONE {
                self.device.free_image_slot_after_submitted(m.0);
            }
        }
    }
}

/// A view's depth-of-field images, allocated while its lens has depth of field.
pub(crate) struct DofTargets {
    layer: Image,
    histories: [Image; 2],
    /// The image the next frame reads as its history.
    current: usize,
    /// The gather source, whose mips from 1 on leave the foreground out, and their weights.
    chain: Mips,
    chain_weights: Mips,
    /// The foreground's color, and its radii, from the chain's mip 1 on.
    fronts: Mips,
    front_radii: Mips,
    mip_count: u32,
    tiles: Image,
    dilated: Image,
    lens: Allocation<LensState>,
    diaphragm: Allocation<f32>,
    sprites: Allocation<Sprite>,
    scatter: Allocation<u32>,
    splats: Allocation<f32>,
    /// One a pixel of an accumulated source.
    shares: Option<Allocation<Share>>,
    max_sprites: u32,
    /// The guide path's blurred radiance at the render resolution.
    pub(crate) color: Option<Image>,
    holes: Option<HoleTargets>,
    path: DofPath,
    extent: [u32; 2],
    half: [u32; 2],
    fresh: bool,
}

impl DofTargets {
    pub(crate) fn new(
        gpu: &Device,
        extent: [u32; 2],
        path: DofPath,
        accumulated: bool,
    ) -> Result<Self> {
        let half = extent.map(|n| n.div_ceil(2));
        let half_image = |name| Image::new(gpu, Format::Rgba16Float, half, name);
        let mip_count = MIPS.min(half[0].min(half[1]).bit_width());
        let color_format = Format::Rgba16Float;
        let chain = Mips::new(gpu, color_format, half, mip_count, 1, "dof chain")?;
        let quarter = half.map(|n| (n / 2).max(1));
        let quarters =
            |format, name| Mips::new(gpu, format, quarter, (mip_count - 1).max(1), 0, name);
        let chain_weights = quarters(Format::R16Float, "dof chain weights")?;
        let fronts = quarters(color_format, "dof fronts")?;
        let front_radii = quarters(Format::R16Float, "dof front radii")?;
        let [tx, ty] = tiles(half);
        let max_sprites = (half[0] * half[1] / 16).max(64);
        let color = match path {
            DofPath::AfterRr => None,
            DofPath::Guide => Some(Image::new(gpu, Format::Rgba16Float, extent, "dof color")?),
        };
        let device_local = MemoryKind::DeviceLocal;
        let pixels = u64::from(half[0]) * u64::from(half[1]);
        let layer = half_image("dof layer")?;
        let histories = [half_image("dof history")?, half_image("dof history")?];
        let tiles = Image::new(gpu, Format::R16Float, [tx, ty], "dof tiles")?;
        let dilated = Image::new(gpu, Format::R16Float, [tx, ty], "dof dilated tiles")?;
        let lens = gpu.gpu_malloc(device_local, 1, "dof lens")?;
        let diaphragm = gpu.gpu_malloc(device_local, DIAPHRAGM_ENTRIES, "diaphragm")?;
        let sprites = gpu.gpu_malloc(device_local, u64::from(max_sprites), "dof sprites")?;
        let scatter = gpu.gpu_malloc(device_local, 4, "dof scatter")?;
        let splats = gpu.gpu_malloc(device_local, 6 * pixels, "dof splats")?;
        let source = u64::from(extent[0]) * u64::from(extent[1]);
        let shares = accumulated
            .then(|| gpu.gpu_malloc(device_local, source, "dof shares"))
            .transpose()?;
        Ok(Self {
            layer,
            histories,
            current: 0,
            chain,
            chain_weights,
            fronts,
            front_radii,
            mip_count,
            tiles,
            dilated,
            lens,
            diaphragm,
            sprites,
            scatter,
            splats,
            shares,
            max_sprites,
            color,
            holes: None,
            path,
            extent,
            half,
            fresh: true,
        })
    }

    pub(crate) fn fits(&self, extent: [u32; 2], path: DofPath, accumulated: bool) -> bool {
        self.extent == extent && self.path == path && self.shares.is_some() == accumulated
    }

    /// The history this frame reads and the image it writes, which the next frame reads.
    fn flip(&mut self) -> (usize, usize) {
        let read = self.current;
        self.current ^= 1;
        (read, self.current)
    }

    /// Makes or frees the hole-filling images as `on` asks, at the render extent `extent`.
    pub(crate) fn set_holes(&mut self, gpu: &Device, on: bool, extent: [u32; 2]) -> Result<()> {
        if !on {
            self.holes = None;
        } else if self.holes.as_ref().is_none_or(|h| h.extent != extent) {
            self.holes = Some(HoleTargets::new(gpu, extent, self.half)?);
        }
        Ok(())
    }

    /// The mask lighting traces the view's background layer from, once a pass wrote one at
    /// `extent`.
    pub(crate) fn hole_mask(
        &self,
        lens: &Lens,
        projection: Projection,
        extent: [u32; 2],
    ) -> Option<DofHoleMask> {
        let holes = self
            .holes
            .as_ref()
            .filter(|h| h.written && h.extent == extent)?;
        Some(DofHoleMask {
            mask: holes.mask.sampled,
            aperture_radius: lens.aperture_radius(projection)?,
            focus_distance: self.lens.gpu().cast(),
        })
    }

    fn images(&self) -> impl Iterator<Item = &Image> {
        let holes = self.holes.iter().flat_map(HoleTargets::images);
        [
            &self.layer,
            &self.histories[0],
            &self.histories[1],
            &self.chain.image,
            &self.chain_weights.image,
            &self.fronts.image,
            &self.front_radii.image,
            &self.tiles,
            &self.dilated,
        ]
        .into_iter()
        .chain(&self.color)
        .chain(holes)
    }

    /// Discards the images of a new allocation, which the pass then resets.
    pub(crate) fn discard_fresh(&self, list: &mut CommandList<'_>) {
        if self.fresh {
            for image in self.images() {
                list.discard(image.texture());
            }
        } else if let Some(h) = self.holes.as_ref().filter(|h| h.fresh) {
            for image in h.images() {
                list.discard(image.texture());
            }
        }
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.images().map(Image::bytes).sum::<u64>()
            + self.lens.size()
            + self.diaphragm.size()
            + self.sprites.size()
            + self.scatter.size()
            + self.splats.size()
            + self.shares.as_ref().map_or(0, Allocation::size)
    }
}
