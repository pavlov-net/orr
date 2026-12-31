//! The output area's kernels and models of orr_output. [`Harness`] drives one view frame by
//! frame as a renderer would, with a synthetic image in place of lighting.

use std::sync::LazyLock;

use half::f16;
use orr_color::{Chromaticity, RgbPrimaries};
use orr_gpu::{
    Allocation, ComputePipeline, Format, GpuPtr, Hazards, MemoryKind, OutputFormat, QueueKind,
    ShaderStage, SpecData, Stages, StorageImageIndex, Texture, TextureDesc, TextureIndex,
    TextureMemory, TextureRegion, TextureUsage, ViewDesc,
};
use orr_math::{DMat3, DVec3};
use orr_output::{
    CapturePass, ComposeSource, Denoised, DisplayRequest, ExposurePass, ExposureTelemetry,
    GlareComposite, GlareMethod, GlarePass, OutputKernels, OutputView, ResolvedDisplay,
    SceneCapturePass, Screenshot, ScreenshotRequest, TonemapImages, TonemapPass, ViewOutput,
};
use orr_scene::testing::{device, read_buffer, read_texture, wait};
use orr_scene::{ExposureState, Glare, SkyStats, ViewConstants};

pub mod glare_model;
pub mod math;
pub mod pan;
pub mod ui;
pub mod wall;

pub mod shaders {
    include!(concat!(env!("OUT_DIR"), "/output/orr_shaders.rs"));
}

use shaders::synth;

/// Whether the display's surface offers the HDR encodings the tests ask for, with a warning when
/// it does not, so that a test's skipped HDR checks show in its log.
pub fn offers_hdr(display: &orr_output::Display) -> bool {
    let supported = display.supported_formats();
    let hdr =
        supported.contains(&OutputFormat::Hdr10Pq) && supported.contains(&OutputFormat::ScRgb);
    if !hdr {
        log::warn!("skipping the HDR checks: the surface offers only {supported:?}");
    }
    hdr
}

/// One view rendered frame by frame: its exposure slots and view constants, a radiance
/// image lit from per-pixel luminance with the current pre-exposure (`synth.slang`), the
/// exposure passes and, on request, glare, tonemap into an RGBA16F display-linear image and
/// the view's screenshot, recorded where a renderer records them. Its first frame is a
/// camera cut. Every frame is waited on.
pub struct Harness {
    kernels: OutputKernels,
    synth: ComputePipeline,
    output: OutputView,
    exposure: Allocation<ExposureState>,
    exposure_start: Allocation<ExposureState>,
    constants: Allocation<ViewConstants>,
    synth_root: Allocation<synth::Root>,
    luminance: Allocation<f32>,
    colors: Allocation<f32>,
    per_pixel_color: bool,
    sky: Allocation<SkyStats>,
    radiance: Texture,
    linear: Texture,
    textures: Vec<Texture>,
    denoised: Option<(Denoised, [u32; 2])>,
    radiance_store: StorageImageIndex,
    radiance_index: TextureIndex,
    linear_store: StorageImageIndex,
    linear_index: TextureIndex,
    extent: [u32; 2],
    frame: u64,
    /// Seconds per frame.
    pub dt: f32,
    /// Frames the exposure passes read their telemetry back late: 1, the frame before's, by
    /// default.
    pub readback_lag: u64,
    /// Linear Rec.2020 color the luminance multiplies; gray by default.
    pub color: [f32; 3],
    /// The share of its last image the radiance keeps as it stands, whatever the pre-exposure
    /// it was lit with, as ray reconstruction's history does; 0 by default. It is dropped on
    /// the frames a renderer resets ray reconstruction on: a camera cut and a frame
    /// [`OutputView::pre_exposure_steps`] tells.
    pub history: f32,
    /// The lens's glare, run before tonemap; off by default.
    pub glare: Option<Glare>,
    pub sensor_height_mm: f32,
    composite: Option<(GlareComposite, GlareMethod)>,
    cut_next: bool,
    screenshot_next: Option<ScreenshotRequest>,
}

impl Harness {
    pub fn new(width: u32, height: u32) -> Self {
        let gpu = device();
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        let texture = |name| {
            let desc = TextureDesc::d2(Format::Rgba16Float, width, height, usage);
            gpu.create_texture(&desc, TextureMemory::Dedicated, name)
                .unwrap()
        };
        let radiance = texture("radiance");
        let linear = texture("display linear");
        let view = ViewDesc::default();
        let slot = || gpu.alloc_image_slot().unwrap();
        let radiance_store = gpu.write_storage(slot(), &radiance, &view);
        let radiance_index = gpu.write_sampled(slot(), &radiance, &view);
        let linear_store = gpu.write_storage(slot(), &linear, &view);
        let linear_index = gpu.write_sampled(slot(), &linear, &view);

        let exposure = gpu
            .gpu_malloc::<ExposureState>(MemoryKind::DeviceLocal, 2, "exposure slots")
            .unwrap();
        let queue = gpu.queue(QueueKind::Render).unwrap();
        let mut list = queue.command_list().unwrap();
        list.discard(&radiance);
        list.discard(&linear);
        wait(queue.submit(vec![list], &[]).unwrap());

        let mut sky = gpu
            .gpu_malloc::<SkyStats>(MemoryKind::Upload, 1, "sky stats")
            .unwrap();
        sky.as_mut_slice().unwrap()[0] = bytemuck::Zeroable::zeroed();
        let stage = ShaderStage::new(gpu, &synth::MODULE, "main", SpecData::default()).unwrap();
        let pixels = u64::from(width * height);
        Self {
            kernels: OutputKernels::new(&crate::gpu::at_first_use(gpu)).unwrap(),
            synth: gpu.create_compute_pipeline(&stage, "synth").unwrap(),
            output: OutputView::new(gpu, 2).unwrap(),
            exposure,
            exposure_start: gpu
                .gpu_malloc(MemoryKind::Upload, 2, "exposure start")
                .unwrap(),
            constants: gpu
                .gpu_malloc(MemoryKind::Upload, 1, "view constants")
                .unwrap(),
            synth_root: gpu.gpu_malloc(MemoryKind::Upload, 1, "synth root").unwrap(),
            luminance: gpu
                .gpu_malloc(MemoryKind::Upload, pixels, "luminance")
                .unwrap(),
            colors: gpu
                .gpu_malloc(MemoryKind::Upload, 3 * pixels, "colors")
                .unwrap(),
            per_pixel_color: false,
            sky,
            radiance,
            linear,
            textures: Vec::new(),
            denoised: None,
            radiance_store,
            radiance_index,
            linear_store,
            linear_index,
            extent: [width, height],
            frame: 0,
            dt: 1.0 / 30.0,
            readback_lag: 1,
            color: [1.0; 3],
            history: 0.0,
            glare: None,
            sensor_height_mm: orr_scene::Lens::default().sensor_height_mm,
            composite: None,
            cut_next: true,
            screenshot_next: None,
        }
    }

    pub fn pixels(&self) -> usize {
        (self.extent[0] * self.extent[1]) as usize
    }

    /// Sets each pixel's absolute luminance, cd/m2, row by row.
    pub fn set_image(&mut self, nits: &[f32]) {
        self.luminance.as_mut_slice().unwrap().copy_from_slice(nits);
    }

    /// Gives each pixel its own linear Rec.2020 color, row by row, in place of `color`;
    /// `None` goes back to `color`.
    pub fn set_colors(&mut self, colors: Option<&[[f32; 3]]>) {
        self.per_pixel_color = colors.is_some();
        if let Some(colors) = colors {
            self.colors
                .as_mut_slice()
                .unwrap()
                .copy_from_slice(colors.as_flattened());
        }
    }

    pub fn set_sky(&mut self, sky: SkyStats) {
        self.sky.as_mut_slice().unwrap()[0] = sky;
    }

    /// A metering mask that weighs every pixel `weight`.
    pub fn uniform_mask(&mut self, weight: f32) -> TextureIndex {
        self.texture("metering mask", [1, 1], &[[weight; 4]])
    }

    /// Makes the image a denoiser's from here on, which read and wrote `denoised` at `extent`.
    pub fn set_denoised(&mut self, extent: [u32; 2], denoised: Denoised) {
        self.denoised = Some((denoised, extent));
    }

    /// An RGBA16F texture of `texels`, row by row, which the harness keeps.
    pub fn texture(&mut self, name: &str, extent: [u32; 2], texels: &[[f32; 4]]) -> TextureIndex {
        let gpu = device();
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        let desc = TextureDesc::d2(Format::Rgba16Float, extent[0], extent[1], usage);
        let texture = gpu
            .create_texture(&desc, TextureMemory::Dedicated, name)
            .unwrap();
        let mut upload = gpu
            .gpu_malloc::<[f16; 4]>(MemoryKind::Upload, texels.len() as u64, name)
            .unwrap();
        for (to, from) in upload.as_mut_slice().unwrap().iter_mut().zip(texels) {
            *to = from.map(f16::from_f32);
        }
        let queue = gpu.queue(QueueKind::Render).unwrap();
        let mut list = queue.command_list().unwrap();
        list.discard(&texture);
        let whole = TextureRegion::whole_mip(texture.desc(), 0);
        list.copy_to_texture(&texture, &whole, upload.gpu().cast());
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        wait(queue.submit(vec![list], &[]).unwrap());
        let slot = gpu.alloc_image_slot().unwrap();
        let index = gpu.write_sampled(slot, &texture, &ViewDesc::default());
        self.textures.push(texture);
        index
    }

    /// Makes the next [`Self::frame`] a camera cut: its exposure state starts over as the
    /// output's exposure starts, as a renderer starts it.
    pub fn cut_next(&mut self) {
        self.cut_next = true;
    }

    /// Makes the next [`Self::frame`] take this screenshot: a scene-referred one before the
    /// exposure passes, a display one (without UI) after tonemap.
    pub fn screenshot_next(&mut self, request: ScreenshotRequest) {
        self.screenshot_next = Some(request);
    }

    /// Runs one frame with the image's luminance times `scale`: the exposure passes, then
    /// tonemap when `display` is set. Returns the frame's telemetry.
    pub fn frame(
        &mut self,
        scale: f32,
        output: &ViewOutput,
        display: Option<&ResolvedDisplay>,
    ) -> ExposureTelemetry {
        let gpu = device();
        self.frame += 1;
        let screenshot = self.screenshot_next.take();
        let cut = std::mem::take(&mut self.cut_next);
        let completed = self.frame.saturating_sub(self.readback_lag);
        let mut constants: ViewConstants = bytemuck::Zeroable::zeroed();
        constants.exposure = self.exposure.gpu();
        constants.exposure_slot = (self.frame % 2) as u32;
        constants.exposure_newest = constants.exposure_slot;
        constants.exposure_next = constants.exposure_slot ^ 1;
        constants.extent = self.denoised.map_or(self.extent, |(_, extent)| extent);
        constants.frame_index = self.frame as u32;
        constants.delta_time = self.dt;
        self.constants.as_mut_slice().unwrap()[0] = constants;
        let view = self.constants.gpu();
        let [r, g, b] = self.color;
        self.synth_root.as_mut_slice().unwrap()[0] = synth::Root {
            luminance: self.luminance.gpu(),
            colors: if self.per_pixel_color {
                self.colors.gpu()
            } else {
                GpuPtr::NULL
            },
            view,
            target: self.radiance_store,
            width: self.extent[0],
            height: self.extent[1],
            scale,
            r,
            g,
            b,
            history: if cut || self.output.pre_exposure_steps() {
                0.0
            } else {
                self.history
            },
            _pad1: 0,
            _pad2: 0,
        };

        let queue = gpu.queue(QueueKind::Render).unwrap();
        let mut list = queue.command_list().unwrap();
        if cut {
            self.output.exposure_restarted(self.frame);
            self.exposure_start
                .as_mut_slice()
                .unwrap()
                .fill(output.exposure.start());
            list.copy(
                self.exposure.gpu().cast(),
                self.exposure_start.gpu().cast(),
                self.exposure.size(),
            );
        }
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        let groups = [self.extent[0].div_ceil(8), self.extent[1].div_ceil(8), 1];
        list.dispatch(&self.synth, self.synth_root.gpu(), groups);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        if let Some(ScreenshotRequest::SceneReferred { rec709 }) = screenshot {
            let sdr = DisplayRequest::default().resolve(&[OutputFormat::Sdr], None, false);
            self.kernels
                .capture_scene_referred(
                    &mut list,
                    &mut self.output,
                    &SceneCapturePass {
                        source: self.radiance_index,
                        extent: self.extent,
                        view,
                        rec709,
                        display: display.unwrap_or(&sdr),
                        frame: self.frame,
                    },
                )
                .unwrap();
        }
        self.kernels
            .exposure(
                &mut list,
                &mut self.output,
                &ExposurePass {
                    source: self.radiance_index,
                    extent: self.extent,
                    denoised: self.denoised.map(|(denoised, _)| denoised),
                    view,
                    sky: self.sky.gpu(),
                    frame: self.frame,
                    completed,
                    delayed: false,
                    output,
                },
            )
            .unwrap();
        if let Some(display) = display {
            let composite = self
                .kernels
                .glare(
                    &mut list,
                    &mut self.output,
                    &GlarePass {
                        source: self.radiance_index,
                        extent: self.extent,
                        view,
                        sensor_height_mm: self.sensor_height_mm,
                        glare: self.glare,
                        display,
                        frame: self.frame,
                        output,
                    },
                )
                .unwrap();
            self.composite = composite.map(|c| (c, output.post.glare));
            let roots = self.output.roots(self.frame);
            self.kernels.tonemap(
                &mut list,
                roots,
                &TonemapPass {
                    images: TonemapImages::Separate {
                        source: self.radiance_index,
                        target: self.linear_store,
                    },
                    extent: self.extent,
                    view,
                    display,
                    output,
                    glare: composite,
                    distortion: None,
                    frame: self.frame,
                },
                None,
            );
            if let Some(ScreenshotRequest::Display { .. }) = screenshot {
                list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
                self.kernels
                    .capture(
                        &mut list,
                        &mut self.output,
                        &CapturePass {
                            source: ComposeSource::Linear(self.linear_index, display.primaries()),
                            ui: None,
                            extent: self.extent,
                            display,
                            frame: self.frame,
                        },
                    )
                    .unwrap();
            }
        }
        wait(queue.submit(vec![list], &[]).unwrap());
        let telemetry = self.output.telemetry(self.frame).expect("telemetry");
        assert_eq!(telemetry.frame, self.frame);
        telemetry
    }

    /// The screenshots of every frame run so far that have not been taken, oldest first.
    pub fn screenshots(&mut self) -> Vec<Screenshot> {
        self.output.screenshots(self.frame)
    }

    /// The last frame's radiance image, RGBA.
    pub fn radiance(&self) -> Vec<[f32; 4]> {
        read_rgba16f(&self.radiance)
    }

    /// The last frame's glare weights (`GlareComposite::weights`), if it ran glare.
    pub fn glare_weights(&self) -> Option<Vec<[f32; 4]>> {
        self.composite.map(|(c, method)| {
            let entries = match method {
                GlareMethod::Bands => 9,
                GlareMethod::Fft => 1,
            };
            read_buffer(c.weights, entries)
        })
    }

    /// The exposure the next frame is lit with, unless it is a cut.
    pub fn next_exposure(&self) -> ExposureState {
        read_buffer(self.exposure.gpu(), 2)[(self.frame % 2) as usize ^ 1]
    }

    /// The view's output state.
    pub fn output(&self) -> &OutputView {
        &self.output
    }

    /// The last tonemapped frame's display-linear image, RGBA.
    pub fn display_linear(&self) -> Vec<[f32; 4]> {
        read_rgba16f(&self.linear)
    }
}

/// Reads an RGBA16F texture's first mip back.
pub fn read_rgba16f(t: &Texture) -> Vec<[f32; 4]> {
    let region = TextureRegion::whole_mip(t.desc(), 0);
    read_texture(t, &region)
        .as_chunks::<2>()
        .0
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| p.map(|c| f16::from_le_bytes(c).to_f32()))
        .collect()
}

/// A deterministic image of `n` pixels whose EV100 is normal around `ev100` with `sigma`
/// stops, cut at four sigma.
pub fn natural_image(n: usize, ev100: f32, sigma: f32) -> Vec<f32> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut uniform = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    Vec::from_fn(n, |_| {
        // Irwin-Hall: 12 uniforms less 6 have unit variance.
        let z = ((0..12).map(|_| uniform()).sum::<f32>() - 6.0).clamp(-4.0, 4.0);
        orr_output::luminance_from_ev100(ev100 + sigma * z)
    })
}

/// The CPU model of the meter: the mean EV100 of `nits` between the `filter` percentiles,
/// with the pixels at the window's edges counted fractionally.
pub fn window_mean_ev100(nits: &[f32], filter: (f64, f64)) -> f64 {
    let mut ev: Vec<f64> = nits
        .iter()
        .filter(|&&l| l > 0.0)
        .map(|&l| f64::from(l).log2() + 3.0)
        .collect();
    ev.sort_by(f64::total_cmp);
    let n = ev.len() as f64;
    let (low, high) = (filter.0 * n, filter.1 * n);
    let (mut sum, mut weight) = (0.0, 0.0);
    for (i, e) in ev.iter().enumerate() {
        let w = (i as f64 + 1.0).min(high) - (i as f64).max(low);
        if w > 0.0 {
            sum += w * e;
            weight += w;
        }
    }
    sum / weight
}

/// The CPU model of one adaptation step (`adapt_ev100` in `exposure.slang`).
pub fn adapt_step(current: f64, target: f64, up: f64, down: f64, exponential: f64, dt: f64) -> f64 {
    let d = target - current;
    if d == 0.0 {
        return current;
    }
    let speed = if d > 0.0 { up } else { down };
    if d.abs() > exponential {
        current + d.signum() * (speed * dt).min(d.abs())
    } else {
        current + d * (1.0 - (-speed * dt / exponential).exp())
    }
}

/// [`orr_output::keyed_ev100`] in f64.
pub fn keyed(metered_ev100: f64, stops: f64) -> f64 {
    let luminance = (metered_ev100 - 3.0).exp2();
    -(1.2 * 0.18 * stops.exp2() / luminance).log2()
}

/// The xy chromaticity of a CIE XYZ color.
pub fn xy_from_xyz(xyz: DVec3) -> [f64; 2] {
    Chromaticity::from_xyz(xyz).into()
}

/// Linear Rec.2020 of chromaticity `xy` at luminance 1.
pub fn rec2020_from_xy(xy: [f64; 2]) -> [f32; 3] {
    static XYZ_TO_REC2020: LazyLock<DMat3> = LazyLock::new(|| RgbPrimaries::REC2020.xyz_to_rgb());
    (*XYZ_TO_REC2020 * Chromaticity::from(xy).to_xyz(1.0))
        .as_vec3()
        .to_array()
}

/// The CPU model of adapt's white point range: `xy` unchanged inside it, else rebuilt at the
/// clamped CCT and Duv.
pub fn white_in_range(xy: [f64; 2]) -> [f64; 2] {
    use orr_output::{WHITE_BALANCE_CCT, WHITE_BALANCE_DUV};
    let p = Chromaticity::from(xy);
    let cct = p.cct();
    let duv = p.duv(cct);
    let c = cct.clamp(
        f64::from(WHITE_BALANCE_CCT.start),
        f64::from(WHITE_BALANCE_CCT.last),
    );
    let limit = f64::from(WHITE_BALANCE_DUV);
    let d = duv.clamp(-limit, limit);
    if (c, d) == (cct, duv) {
        xy
    } else {
        Chromaticity::from_cct_duv(c, d).into()
    }
}

/// The CPU model of adapt's white point target: each pixel `(luminance, Rec.2020 color)`
/// between the `filter` percentiles of luminance (edges counted fractionally), the sky's dome
/// and directional light, and the virtual D65 light, averaged in Yxy by luminance times
/// weight, then held in range.
pub fn white_target(
    pixels: &[(f32, [f32; 3])],
    filter: (f64, f64),
    weights: orr_output::MeterWeights,
    virtual_light_nits: f64,
    sky: &SkyStats,
) -> [f64; 2] {
    let to_xyz = RgbPrimaries::REC2020.rgb_to_xyz();
    let mut lit: Vec<(f64, [f64; 2])> = pixels
        .iter()
        .filter(|p| p.0 > 0.0)
        .map(|&(l, c)| {
            let xyz = to_xyz * DVec3::from(c.map(|c| f64::from(l) * f64::from(c)));
            (xyz.y, xy_from_xyz(xyz))
        })
        .collect();
    lit.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = lit.len() as f64;
    let (low, high) = (filter.0 * n, filter.1 * n);
    let (mut yxy, mut count) = ([0.0; 3], 0.0);
    for (i, (y, xy)) in lit.iter().enumerate() {
        let w = (i as f64 + 1.0).min(high) - (i as f64).max(low);
        if w > 0.0 {
            yxy = [
                yxy[0] + w * y * xy[0],
                yxy[1] + w * y * xy[1],
                yxy[2] + w * y,
            ];
            count += w;
        }
    }
    let mut sum = [0.0; 3];
    let mut add = |weight: f64, y: f64, xy: [f64; 2]| {
        sum = [
            sum[0] + weight * y * xy[0],
            sum[1] + weight * y * xy[1],
            sum[2] + weight * y,
        ];
    };
    add(1.0, virtual_light_nits, Chromaticity::D65.into());
    if count > 0.0 {
        let mean_xy = [yxy[0] / yxy[2], yxy[1] / yxy[2]];
        add(f64::from(weights.histogram), yxy[2] / count, mean_xy);
    }
    if sky.dome_luminance > 0.0 {
        add(
            f64::from(weights.dome),
            f64::from(sky.dome_luminance),
            sky.dome_xy.map(f64::from),
        );
    }
    let e = to_xyz
        * DVec3::from([sky.directional[0], sky.directional[1], sky.directional[2]].map(f64::from));
    if e.y > 0.0 {
        let card = 0.18 * e.y / std::f64::consts::PI;
        add(f64::from(weights.directional), card, xy_from_xyz(e));
    }
    white_in_range([sum[0] / sum[2], sum[1] / sum[2]])
}

/// The lens map of `orr_scene::LensDistortion` in f64, in output pixels with pixel centers
/// at `i + 0.5`, for checking tonemap's gather and distortion field.
#[derive(Clone, Copy, Debug)]
pub struct LensModel {
    center: [f64; 2],
    half_diagonal: f64,
    k1: f64,
    k2: f64,
    chromatic_aberration: f64,
    scale: f64,
}

impl LensModel {
    /// The scale is found by walking the image's border: the largest radial factor there,
    /// times the wider of the red and blue scales, maps to the source's edge.
    pub fn new(lens: &orr_scene::LensDistortion, extent: [u32; 2]) -> Self {
        let [w, h] = extent.map(f64::from);
        let mut model = Self {
            center: [0.5 * w, 0.5 * h],
            half_diagonal: 0.5 * w.hypot(h),
            k1: f64::from(lens.k1),
            k2: f64::from(lens.k2),
            chromatic_aberration: f64::from(lens.chromatic_aberration),
            scale: 1.0,
        };
        let steps = 4096;
        let mut reach = 0.0f64;
        for i in 0..=steps {
            let t = f64::from(i) / f64::from(steps);
            for p in [[t * w, 0.0], [t * w, h], [0.0, t * h], [w, t * h]] {
                let s = model.forward(p);
                reach = reach
                    .max((s[0] - model.center[0]).abs() / (0.5 * w))
                    .max((s[1] - model.center[1]).abs() / (0.5 * h));
            }
        }
        model.scale = 1.0 / (reach * (1.0 + model.chromatic_aberration.abs()));
        model
    }

    /// Where output position `p` takes green from.
    pub fn forward(&self, p: [f64; 2]) -> [f64; 2] {
        let d = [p[0] - self.center[0], p[1] - self.center[1]];
        let u = (d[0] * d[0] + d[1] * d[1]) / (self.half_diagonal * self.half_diagonal);
        let f = self.scale * (1.0 + self.k1 * u + self.k2 * u * u);
        [self.center[0] + d[0] * f, self.center[1] + d[1] * f]
    }

    /// Where output position `p` takes red and blue from.
    pub fn red_blue(&self, p: [f64; 2]) -> ([f64; 2], [f64; 2]) {
        let g = self.forward(p);
        let at = |s: f64| std::array::from_fn(|a| self.center[a] + (g[a] - self.center[a]) * s);
        (
            at(1.0 + self.chromatic_aberration),
            at(1.0 - self.chromatic_aberration),
        )
    }

    /// The output position whose green tap lands on `x`, by bisection on the radius.
    pub fn inverse(&self, x: [f64; 2]) -> [f64; 2] {
        let d = [x[0] - self.center[0], x[1] - self.center[1]];
        let rho = d[0].hypot(d[1]);
        if rho == 0.0 {
            return x;
        }
        let radial = |r: f64| {
            let u = (r / self.half_diagonal).powi(2);
            r * self.scale * (1.0 + self.k1 * u + self.k2 * u * u)
        };
        let (mut lo, mut hi) = (0.0, 1.5 * self.half_diagonal);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if radial(mid) < rho {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let r = 0.5 * (lo + hi);
        [
            self.center[0] + d[0] * r / rho,
            self.center[1] + d[1] * r / rho,
        ]
    }
}
