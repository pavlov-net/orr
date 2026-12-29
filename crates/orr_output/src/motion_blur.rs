//! Motion blur at output resolution, between adapt and the other camera effects.

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, Format, GpuPtr, Hazards, MemoryKind,
    ShaderStage, SpecData, Stages, StorageImageIndex, TextureIndex,
};
use orr_scene::ViewConstants;

use crate::passes::groups;
use crate::shaders::post::motion_blur::{self, Root};
use crate::{ChainImages, Image, OverlayFront, Result, ViewOutput};

/// Pixels across a velocity tile (`TILE` in `motion_blur.slang`).
const TILE: u32 = 20;

/// The longest half vector of a straight streak, as a fraction of the output width.
pub const MOTION_BLUR_MAX_RADIUS: f32 = 0.03;

/// Blurring one view's radiance along its screen motion over the open shutter, straight or, where
/// [`turns`](Self::turns) says so, along an arc.
#[derive(Clone, Copy, Debug)]
pub struct MotionBlurPass<'a> {
    /// Lighting's `rr_depth`: R32F reverse-Z at render resolution.
    pub rr_depth: TextureIndex,
    /// Lighting's `rr_motion`: RG16F previous minus current UV at render resolution.
    pub rr_motion: TextureIndex,
    /// Lighting's front layer, which the blur follows as far as it covers each pixel.
    pub overlay: Option<OverlayFront>,
    /// The view's [`GBufferGpu::turns`](orr_scene::GBufferGpu::turns), for the paths that bend. NONE
    /// blurs every pixel along its motion.
    pub turns: TextureIndex,
    /// The view's [`GBufferGpu::turning`](orr_scene::GBufferGpu::turning), with
    /// [`turns`](Self::turns).
    pub turning: GpuPtr<u32>,
    /// The output extent.
    pub extent: [u32; 2],
    /// The render's view constants: the render extent and jitter.
    pub view: GpuPtr<ViewConstants>,
    /// [`Lens::shutter`](orr_scene::Lens::shutter): the fraction of the time between presented
    /// images the shutter is open.
    pub shutter: f32,
    /// Frames generated after this one; 0 with frame generation off.
    pub generated: u32,
    /// A camera cut: the frame's motion spans no time, so the pass records nothing.
    pub camera_cut: bool,
    /// orr's frame id.
    pub frame: u64,
    /// The view's output settings.
    pub output: &'a ViewOutput,
}

pub(crate) struct MotionBlurKernels {
    tile_rows: ComputePipeline,
    tile_max: ComputePipeline,
    sweep: ComputePipeline,
    neighbors: ComputePipeline,
    gather: ComputePipeline,
}

impl MotionBlurKernels {
    pub(crate) fn new(gpu: &Device) -> Result<Self> {
        let pipeline = |entry, name| -> Result<ComputePipeline> {
            let stage = ShaderStage::new(gpu, &motion_blur::MODULE, entry, SpecData::default())?;
            Ok(gpu.create_compute_pipeline(&stage, name)?)
        };
        Ok(Self {
            tile_rows: pipeline("tile_rows", "motion_blur_tile_rows")?,
            tile_max: pipeline("tile_max", "motion_blur_tile_max")?,
            sweep: pipeline("sweep", "motion_blur_sweep")?,
            neighbors: pipeline("neighbors", "motion_blur_neighbors")?,
            gather: pipeline("gather", "motion_blur_gather")?,
        })
    }

    /// The pass's root, reading `chain.rr_output` and writing `chain.linear`.
    pub(crate) fn root(
        targets: &MotionBlurTargets,
        pass: &MotionBlurPass<'_>,
        chain: &ChainImages,
    ) -> Root {
        let [width, height] = pass.extent;
        let [tiles_x, tiles_y] = tiles(pass.extent);
        let max_radius = MOTION_BLUR_MAX_RADIUS * width as f32;
        let [overlay_depth, overlay_motion, overlay_weight] = OverlayFront::indices(pass.overlay);
        let turns = targets.turns.as_ref();
        Root {
            view: pass.view,
            rr_depth: pass.rr_depth,
            rr_motion: pass.rr_motion,
            overlay_depth,
            overlay_motion,
            overlay_weight,
            turns: pass.turns,
            turning: pass.turning,
            source: chain.rr_output,
            target: chain.linear_store,
            tile_rows: targets.tile_rows.sampled,
            tile_rows_store: targets.tile_rows.storage,
            tiles: targets.tiles.sampled,
            tiles_store: targets.tiles.storage,
            neighbors: targets.neighbors.sampled,
            neighbors_store: targets.neighbors.storage,
            turn_rows: turns.map_or(TextureIndex::NONE, |t| t.rows.sampled),
            turn_rows_store: turns.map_or(StorageImageIndex::NONE, |t| t.rows.storage),
            turn_tiles: turns.map_or(GpuPtr::NULL, |t| t.tiles.gpu()),
            swept: turns.map_or(GpuPtr::NULL, |t| t.swept.gpu()),
            width,
            height,
            tiles_x,
            tiles_y,
            reach: 1 + (max_radius / TILE as f32) as i32,
            scale: 0.5 * pass.shutter / (pass.generated + 1) as f32,
            max_radius,
            pairs: (pass.output.post.motion_blur_samples / 2).max(1),
        }
    }

    /// Records the pass's dispatches, then a barrier. `turns`: some pixels' paths may bend.
    pub(crate) fn record(
        &self,
        list: &mut CommandList<'_>,
        root: GpuPtr<Root>,
        extent: [u32; 2],
        turns: bool,
    ) {
        let height = extent[1];
        let [tiles_x, tiles_y] = tiles(extent);
        let step = |list: &mut CommandList<'_>| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        list.begin_pass("motion_blur", false);
        list.dispatch(&self.tile_rows, root, groups([tiles_x, height], 8));
        step(list);
        list.dispatch(&self.tile_max, root, groups([tiles_x, tiles_y], 8));
        step(list);
        if turns {
            list.dispatch(&self.sweep, root, groups([tiles_x, tiles_y], 8));
        }
        list.dispatch(&self.neighbors, root, groups([tiles_x, tiles_y], 8));
        step(list);
        list.dispatch(&self.gather, root, groups(extent, 8));
        list.end_pass();
        step(list);
    }
}

fn tiles(extent: [u32; 2]) -> [u32; 2] {
    extent.map(|n| n.div_ceil(TILE))
}

/// What the tiles hold of the paths that bend.
struct TurnTargets {
    rows: Image,
    tiles: Allocation<[u32; 2]>,
    swept: Allocation<u32>,
}

impl TurnTargets {
    fn new(gpu: &Device, extent: [u32; 2]) -> Result<Self> {
        let [tx, ty] = tiles(extent);
        let count = u64::from(tx * ty);
        Ok(Self {
            rows: Image::new(gpu, Format::Rg32Uint, [tx, extent[1]], "blur turn rows")?,
            tiles: gpu.gpu_malloc(MemoryKind::DeviceLocal, count, "blur turn tiles")?,
            swept: gpu.gpu_malloc(MemoryKind::DeviceLocal, count, "blur swept tiles")?,
        })
    }

    fn bytes(&self) -> u64 {
        self.rows.bytes() + self.tiles.size() + self.swept.size()
    }
}

/// A view's velocity tiles, allocated while it blurs.
pub(crate) struct MotionBlurTargets {
    tile_rows: Image,
    tiles: Image,
    neighbors: Image,
    turns: Option<TurnTargets>,
    extent: [u32; 2],
    pub(crate) fresh: bool,
}

impl MotionBlurTargets {
    pub(crate) fn new(gpu: &Device, extent: [u32; 2], turns: bool) -> Result<Self> {
        let [tx, ty] = tiles(extent);
        Ok(Self {
            turns: turns.then(|| TurnTargets::new(gpu, extent)).transpose()?,
            tile_rows: Image::new(gpu, Format::Rg16Float, [tx, extent[1]], "blur tile rows")?,
            tiles: Image::new(gpu, Format::Rg16Float, [tx, ty], "blur tiles")?,
            neighbors: Image::new(gpu, Format::Rgba16Float, [tx, ty], "blur neighbors")?,
            extent,
            fresh: true,
        })
    }

    pub(crate) fn extent(&self) -> [u32; 2] {
        self.extent
    }

    /// Whether they hold paths that bend.
    pub(crate) fn turns(&self) -> bool {
        self.turns.is_some()
    }

    pub(crate) fn discard(&self, list: &mut CommandList<'_>) {
        for image in [&self.tile_rows, &self.tiles, &self.neighbors] {
            list.discard(image.texture());
        }
        if let Some(turns) = &self.turns {
            list.discard(turns.rows.texture());
        }
    }

    pub(crate) fn bytes(&self) -> u64 {
        [&self.tile_rows, &self.tiles, &self.neighbors]
            .iter()
            .map(|i| i.bytes())
            .sum::<u64>()
            + self.turns.as_ref().map_or_default(TurnTargets::bytes)
    }
}
