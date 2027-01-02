//! A pan through a distorting lens, for frame generation to fill in.

use std::time::Duration;

use crate::gpu::read_texture_on;
use orr_gpu::{
    Allocation, ComputePipeline, Device, Format, Hazards, ImageSlots, MemoryKind, OutputFormat,
    QueueKind, ShaderStage, SpecData, Stages, StorageImageIndex, Texture, TextureDesc,
    TextureIndex, TextureMemory, TextureRegion, TextureUsage, ViewDesc,
};
use orr_math::{DVec3, Quat};
use orr_output::{
    ComposePass, ComposeRoot, ComposeSource, DisplayRequest, DistortionField, Exposure,
    ExposurePass, FrameGenerationBackend, FrameGenerationCamera, FrameGenerationInputs,
    OutputKernels, OutputView, ResolvedDisplay, TonemapImages, TonemapPass, ViewOutput,
};
use orr_scene::{ExposureState, LensDistortion, Projection, SceneId, SkyStats, ViewConstants};
use test_util::images::{Image, Pixels, flip};

use super::shaders::blur_scene;

const OUT: [u32; 2] = [1280, 720];
const FRAMES: u32 = 12;
/// Scene time per frame: the pan moves a fraction of a pixel past whole pixels, so
/// generated images resample with the lens off too.
const STEP: f32 = 0.6875;
/// The coarse pan in `blur_scene.slang`, whose textures stay well above the pixel pitch
/// through the lens.
const PAN: u32 = 2;
/// Points across and down each pixel. One would move the stripes by whole pixels, away from the
/// motion that frame generation is given.
const GRID: u32 = 8;
const LENS: LensDistortion = LensDistortion {
    k1: 0.15,
    k2: 0.04,
    chromatic_aberration: 0.003,
};

/// A storage texture with its sampled and storage views.
struct Target {
    texture: Texture,
    sampled: TextureIndex,
    storage: StorageImageIndex,
    _slots: ImageSlots,
}

impl Target {
    fn new(gpu: &Device, format: Format, name: &str) -> Self {
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        let desc = TextureDesc::d2(format, OUT[0], OUT[1], usage);
        let texture = gpu
            .create_texture(&desc, TextureMemory::Dedicated, name)
            .unwrap();
        let view = ViewDesc::default();
        let mut slots = ImageSlots::new(gpu);
        Self {
            sampled: slots.sampled(&texture, &view).unwrap(),
            storage: slots.storage(&texture, &view).unwrap(),
            texture,
            _slots: slots,
        }
    }
}

/// The pan rendered, tonemapped and composed for an SDR display, frame by frame, each
/// frame waited on.
struct Pan {
    gpu: Device,
    kernels: OutputKernels,
    output: OutputView,
    scene: ComputePipeline,
    display: ResolvedDisplay,
    scene_root: Allocation<blur_scene::Root>,
    exposure: Allocation<ExposureState>,
    constants: Allocation<ViewConstants>,
    sky: Allocation<SkyStats>,
    compose: ComposeRoot,
    radiance: Target,
    depth: Target,
    motion: Target,
    linear: Target,
    frame: u64,
}

impl Pan {
    fn new(gpu: &Device) -> Self {
        let stage =
            ShaderStage::new(gpu, &blur_scene::MODULE, "frame", SpecData::default()).unwrap();
        let mut exposure = gpu.gpu_malloc(MemoryKind::Upload, 2, "exposure").unwrap();
        exposure.as_mut_slice().unwrap().fill(ExposureState {
            pre_exposure: 1.0,
            prev_pre_exposure: 1.0,
            ..ExposureState::default()
        });
        let mut sky = gpu.gpu_malloc(MemoryKind::Upload, 1, "sky").unwrap();
        sky.as_mut_slice().unwrap()[0] = bytemuck::Zeroable::zeroed();
        let pan = Self {
            gpu: gpu.clone(),
            kernels: OutputKernels::new(&crate::gpu::at_first_use(gpu)).unwrap(),
            output: OutputView::new(gpu, 2).unwrap(),
            scene: gpu.create_compute_pipeline(&stage, "pan").unwrap(),
            display: DisplayRequest::default().resolve(&[OutputFormat::Sdr], None, false),
            scene_root: gpu.gpu_malloc(MemoryKind::Upload, 1, "pan root").unwrap(),
            exposure,
            constants: gpu.gpu_malloc(MemoryKind::Upload, 1, "view").unwrap(),
            sky,
            compose: ComposeRoot::new(gpu).unwrap(),
            radiance: Target::new(gpu, Format::Rgba16Float, "pan radiance"),
            depth: Target::new(gpu, Format::R32Float, "pan depth"),
            motion: Target::new(gpu, Format::Rg16Float, "pan motion"),
            linear: Target::new(gpu, Format::Rgba16Float, "pan linear"),
            frame: 0,
        };
        let queue = gpu.queue(QueueKind::Render).unwrap();
        let mut list = queue.command_list().unwrap();
        for t in [&pan.radiance, &pan.depth, &pan.motion, &pan.linear] {
            list.discard(&t.texture);
        }
        let done = queue.submit(vec![list], &[]).unwrap();
        queue.wait(done, Duration::from_secs(10)).unwrap();
        pan
    }

    /// Records the pan at `time` through tonemap with `lens` (writing `field`) and
    /// compose into `target`.
    fn record(
        &mut self,
        list: &mut orr_gpu::CommandList<'_>,
        time: f32,
        lens: Option<LensDistortion>,
        field: Option<&mut DistortionField>,
        target: &Target,
    ) {
        self.frame += 1;
        self.scene_root.as_mut_slice().unwrap()[0] = blur_scene::Root {
            reference: orr_gpu::GpuPtr::NULL,
            turning: orr_gpu::GpuPtr::NULL,
            radiance: self.radiance.storage,
            depth: self.depth.storage,
            motion: self.motion.storage,
            turns: StorageImageIndex::NONE,
            overlay_depth: StorageImageIndex::NONE,
            overlay_motion: StorageImageIndex::NONE,
            overlay_weight: StorageImageIndex::NONE,
            width: OUT[0],
            height: OUT[1],
            scene: PAN,
            subframes: 1,
            shutter: 0.0,
            motion_scale: STEP,
            time,
            focal: 0.0,
            grid: GRID,
            rate: [0.0; 4],
            axle: [0.0; 4],
            drift: [0.0; 4],
            center: [0.0; 4],
        };
        let mut c: ViewConstants = bytemuck::Zeroable::zeroed();
        c.exposure = self.exposure.gpu();
        c.exposure_slot = (self.frame % 2) as u32;
        c.exposure_newest = c.exposure_slot;
        c.exposure_next = c.exposure_slot ^ 1;
        c.extent = OUT;
        c.delta_time = 1.0 / 60.0;
        self.constants.as_mut_slice().unwrap()[0] = c;
        let output = ViewOutput {
            exposure: Exposure::Manual {
                ev100: -(1.2f32.log2()),
            },
            ..ViewOutput::default()
        };
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        list.dispatch(
            &self.scene,
            self.scene_root.gpu(),
            [OUT[0].div_ceil(8), OUT[1].div_ceil(8), 1],
        );
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        self.kernels
            .exposure(
                list,
                &mut self.output,
                &ExposurePass {
                    source: self.radiance.sampled,
                    extent: OUT,
                    denoised: None,
                    view: self.constants.gpu(),
                    sky: self.sky.gpu(),
                    frame: self.frame,
                    completed: self.frame - 1,
                    delayed: false,
                    output: &output,
                },
            )
            .unwrap();
        let roots = self.output.roots(self.frame);
        self.kernels.tonemap(
            list,
            roots,
            &TonemapPass {
                images: TonemapImages::Separate {
                    source: self.radiance.sampled,
                    target: self.linear.storage,
                },
                extent: OUT,
                view: self.constants.gpu(),
                display: &self.display,
                output: &output,
                glare: None,
                distortion: lens,
                frame: self.frame,
            },
            field,
        );
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        self.kernels.compose(
            list,
            &mut self.compose,
            &ComposePass {
                source: ComposeSource::Linear(self.linear.sampled, self.display.primaries()),
                ui: None,
                target: target.storage,
                extent: OUT,
                display: &self.display,
            },
        );
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
    }

    /// The pan at `time` with `lens`, as the display shows it.
    fn truth(&mut self, time: f32, lens: Option<LensDistortion>, target: &Target) -> Image {
        let gpu = self.gpu.clone();
        let queue = gpu.queue(QueueKind::Render).unwrap();
        let mut list = queue.command_list().unwrap();
        self.record(&mut list, time, lens, None, target);
        let done = queue.submit(vec![list], &[]).unwrap();
        queue.wait(done, Duration::from_secs(10)).unwrap();
        rgba8(&self.gpu, &target.texture)
    }
}

fn rgba8(gpu: &Device, t: &Texture) -> Image {
    Image {
        width: OUT[0],
        height: OUT[1],
        pixels: Pixels::Rgba8(read_texture_on(
            gpu,
            t,
            &TextureRegion::whole_mip(t.desc(), 0),
        )),
    }
}

/// Runs `FRAMES` frames of the pan generating `count` images each, the lens and field as
/// given. Returns, for each of the last frame's generated images, its FLIP to the pan
/// rendered at its time over the FLIP of showing the previous frame instead: the error
/// frame generation leaves, relative to the content's own.
fn run(
    gpu: &Device,
    backend: &impl FrameGenerationBackend,
    count: u32,
    lens: Option<LensDistortion>,
    with_field: bool,
) -> Vec<f32> {
    let mut pan = Pan::new(gpu);
    let backbuffer = Target::new(gpu, Format::Rgba8Unorm, "pan backbuffer");
    let truth = Target::new(gpu, Format::Rgba8Unorm, "pan truth");
    let generated: Vec<Target> = (0..count)
        .map(|_| Target::new(gpu, Format::Rgba8Unorm, "pan generated"))
        .collect();
    let mut field = DistortionField::new(gpu, OUT).unwrap();
    let mut fg = backend.feature(&backbuffer.texture, false).unwrap();
    let generated_textures: Vec<&Texture> = generated.iter().map(|g| &g.texture).collect();
    let camera = FrameGenerationCamera {
        scene: SceneId(0),
        position: DVec3::ZERO,
        rotation: Quat::IDENTITY,
        projection: Projection::Centered {
            fov_y: 60f32.to_radians(),
            near: 0.1,
        },
        extent: OUT,
        output: OUT,
    };
    let mut flag: Allocation<u32> = gpu
        .gpu_malloc(MemoryKind::Readback, 1, "interpolation disabled")
        .unwrap();
    let queue = gpu.queue(QueueKind::Render).unwrap();
    for f in 0..FRAMES {
        let mut list = queue.command_list().unwrap();
        if f == 0 {
            for t in [&backbuffer, &truth].into_iter().chain(&generated) {
                list.discard(&t.texture);
            }
        }
        flag.as_mut_slice().unwrap()[0] = 0;
        let written = with_field.then_some(&mut field);
        pan.record(&mut list, f as f32 * STEP, lens, written, &backbuffer);
        let inputs = FrameGenerationInputs {
            backbuffer: &backbuffer.texture,
            previous_backbuffer: None,
            depth: &pan.depth.texture,
            motion: &pan.motion.texture,
            distortion: with_field.then(|| field.current_texture()),
            outputs: &generated_textures,
            disable_interpolation: Some(&flag),
            camera,
            previous_camera: camera,
            anchor: DVec3::ZERO,
            jitter: [0.0; 2],
            delta_time: 1.0 / 60.0,
            reset: f == 0,
            frame_id: u64::from(f) + 1,
            not_rendering_scene: false,
        };
        fg.record(&mut list, &inputs).unwrap();
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        let done = queue.submit(vec![list], &[]).unwrap();
        queue.wait(done, Duration::from_secs(30)).unwrap();
    }
    assert!(
        !backend
            .interpolation_check()
            .is_some_and(|disabled| disabled(&flag)),
        "interpolation is off on a steady frame"
    );
    let images: Vec<Image> = generated.iter().map(|g| rgba8(gpu, &g.texture)).collect();
    let last = (FRAMES - 1) as f32;
    let previous = pan.truth((last - 1.0) * STEP, lens, &truth);
    let errors = images
        .iter()
        .enumerate()
        .map(|(k, image)| {
            let time = (last - 1.0 + (k as f32 + 1.0) / (count as f32 + 1.0)) * STEP;
            let want = pan.truth(time, lens, &truth);
            flip(&want, image).mean / flip(&want, &previous).mean
        })
        .collect();
    drop(fg);
    gpu.collect_garbage();
    errors
}

fn mean(errors: &[f32]) -> f32 {
    errors.iter().sum::<f32>() / errors.len() as f32
}

/// Checks that `backend`, generating `count` images of the pan through [`LENS`], does markedly
/// worse without the distortion field than with it. Returns [`run`]'s mean error with the field.
pub fn check_field(gpu: &Device, backend: &impl FrameGenerationBackend, count: u32) -> f32 {
    let distorted = mean(&run(gpu, backend, count, Some(LENS), true));
    let unaligned = mean(&run(gpu, backend, count, Some(LENS), false));
    log::info!(
        "{}x relative FLIP: lens with field {distorted:.4}, without {unaligned:.4}",
        count + 1
    );
    assert!(
        unaligned > 1.3 * distorted,
        "{}x: the field does not align the lens: {unaligned:.4} without it, {distorted:.4} with",
        count + 1
    );
    distorted
}

/// Checks `backend`, which generates up to `most` images, on a lens-distorted pan: tonemap writes
/// the lens into the distortion field, and with the field passed the generated images keep their
/// FLIP to the pan rendered at their own time, relative to the FLIP of showing the previous frame,
/// within 10% of the same pan without distortion. Relative, because the lens changes the content's
/// own FLIP. Without the field they do markedly worse.
pub fn check_lens(gpu: &Device, backend: &impl FrameGenerationBackend, most: u32) {
    let mut counts = vec![1];
    if most >= 3 {
        counts.push(3);
    }
    for count in counts {
        let plain = mean(&run(gpu, backend, count, None, false));
        log::info!("{}x relative FLIP: no lens {plain:.4}", count + 1);
        let distorted = check_field(gpu, backend, count);
        assert!(
            distorted <= 1.1 * plain,
            "{}x: relative FLIP {distorted:.4} with the lens, {plain:.4} without",
            count + 1
        );
    }
}
