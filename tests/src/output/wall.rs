//! A lit wall whose answer is known, seen by a moving camera, for denoisers and upscalers to bring
//! back from few and noisy samples.

use std::f32::consts::TAU;
use std::time::Duration;

use bytemuck::Pod;
use half::f16;
use orr_gpu::{
    Allocation, CommandList, Device, Format, GpuPtr, Hazards, MemoryKind, QueueKind, Stages,
    Texture, TextureDesc, TextureMemory, TextureRegion, TextureUsage,
};
use orr_math::{DVec3, Quat};
use orr_output::{ReconstructionBackend, ReconstructionInputs};
use orr_scene::{Lens, Projection, SceneId, TextureFilter, ViewDesc, ViewHistoryId};

use test_util::rng::Rng;

pub const FRAMES: usize = 16;
pub const NEAR: f32 = 0.1;
/// The wall's width in the image, in m, at 1 m.
const VIEW: f32 = 1.2;

/// The camera of a frame, which slides along the wall and backs away from it.
#[derive(Clone, Copy, Debug)]
struct Camera {
    x: f32,
    distance: f32,
}

impl Camera {
    fn at(frame: usize) -> Self {
        let t = frame as f32;
        Self {
            x: 0.03 * t,
            distance: 3.0 + 0.1 * t,
        }
    }

    /// The point of the wall at `uv`, in m.
    fn wall(self, [u, v]: [f32; 2], aspect: f32) -> [f32; 2] {
        let width = VIEW * self.distance;
        let height = width / aspect;
        [self.x + (u - 0.5) * width, (v - 0.5) * height]
    }

    fn uv(self, [x, y]: [f32; 2], aspect: f32) -> [f32; 2] {
        let width = VIEW * self.distance;
        let height = width / aspect;
        [(x - self.x) / width + 0.5, y / height + 0.5]
    }
}

/// The light at a point of the wall, which no guide shows.
fn light([x, y]: [f32; 2]) -> f32 {
    1.0 + 0.8 * (TAU * x / 0.9).sin() * (TAU * y / 0.9).cos()
}

/// A denoiser's or an upscaler's images of the wall.
pub struct Images {
    device: Device,
    render: [u32; 2],
    size: [u32; 2],
    pub color: Texture,
    pub diffuse: Texture,
    pub specular: Texture,
    pub normal_roughness: Texture,
    pub depth: Texture,
    pub depth_change: Texture,
    pub motion: Texture,
    pub output: Texture,
    back: Allocation<[f16; 4]>,
    held: Vec<Allocation<u8>>,
}

impl Images {
    pub fn new(device: &Device, render: [u32; 2], size: [u32; 2]) -> Self {
        let texture = |format, extent, name| texture(device, format, extent, name);
        let rgba = |name| texture(Format::Rgba16Float, render, name);
        let texels = u64::from(size[0] * size[1]);
        Self {
            device: device.clone(),
            render,
            size,
            color: rgba("color"),
            diffuse: rgba("diffuse"),
            specular: rgba("specular"),
            normal_roughness: rgba("normal"),
            depth: texture(Format::R32Float, render, "depth"),
            depth_change: texture(Format::R16Float, render, "depth change"),
            motion: texture(Format::Rg16Float, render, "motion"),
            output: texture(Format::Rgba16Float, size, "output"),
            back: device
                .gpu_malloc(MemoryKind::Readback, texels, "wall")
                .unwrap(),
            held: Vec::new(),
        }
    }

    /// Fills the inputs with `frame`, sampled at `jitter`, each sample's light times what `sample`
    /// gives.
    pub fn draw(
        &mut self,
        list: &mut CommandList<'_>,
        frame: usize,
        jitter: [f32; 2],
        mut sample: impl FnMut() -> f32,
    ) {
        let [w, h] = self.render;
        let aspect = aspect(self.size);
        let camera = Camera::at(frame);
        let last = Camera::at(frame.saturating_sub(1));
        let mut colors = Vec::new();
        let mut motions = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let uv = [
                    (x as f32 + 0.5 - jitter[0]) / w as f32,
                    (y as f32 + 0.5 - jitter[1]) / h as f32,
                ];
                let point = camera.wall(uv, aspect);
                let c = light(point) * sample();
                colors.push([c, c, c, 1.0].map(f16::from_f32));
                let before = last.uv(point, aspect);
                motions.push([before[0] - uv[0], before[1] - uv[1]].map(f16::from_f32));
            }
        }
        let texels = colors.len();
        let flat = |v: [f32; 4]| vec![v.map(f16::from_f32); texels];
        let change = f16::from_f32(last.distance - camera.distance);
        let device = &self.device;
        if frame == 0 {
            list.discard(&self.output);
        }
        self.held.extend([
            filled(device, list, &self.color, &colors),
            filled(device, list, &self.motion, &motions),
            filled(device, list, &self.diffuse, &flat([0.5, 0.5, 0.5, 1.0])),
            filled(device, list, &self.specular, &flat([0.04, 0.04, 0.04, 1.0])),
            filled(
                device,
                list,
                &self.normal_roughness,
                &flat([0.0, 0.0, 1.0, 0.6]),
            ),
            filled(
                device,
                list,
                &self.depth,
                &vec![NEAR / camera.distance; texels],
            ),
            filled(device, list, &self.depth_change, &vec![change; texels]),
        ]);
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
    }

    /// Copies the output for [`Self::shown`].
    pub fn read(&self, list: &mut CommandList<'_>) {
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        list.copy_from_texture(
            self.back.gpu().cast(),
            &self.output,
            &TextureRegion::whole_mip(self.output.desc(), 0),
        );
    }

    /// The light the output shows, once every list so far has run.
    pub fn shown(&mut self) -> Vec<f32> {
        self.held.clear();
        let texels = self.back.as_slice().unwrap();
        texels.iter().map(|t| t[1].to_f32()).collect()
    }
}

/// The last of [`FRAMES`] noisy frames that `backend` denoises, from `render` pixels to `output`.
/// With `overlay`, a black layer lies over them that covers them more from left, not at all, to
/// right, where it hides them.
pub fn denoised(
    device: &Device,
    backend: &impl ReconstructionBackend,
    render: [u32; 2],
    output: [u32; 2],
    overlay: bool,
) -> Vec<f32> {
    let mut feature = backend.feature_at(render, output).unwrap();
    let mut images = Images::new(device, render, output);
    let layer = texture(device, Format::Rgba16Float, render, "overlay");
    let queue = device.queue(QueueKind::Render).unwrap();
    let wait = Duration::from_secs(if device.caps().cpu { 3600 } else { 30 });
    let mut rng = Rng::new(7);
    let mut random = || rng.f32();
    for frame in 0..FRAMES {
        let jitter = feature.jitter(frame as u64);
        let mut list = queue.command_list().unwrap();
        let coverage: Vec<_> = (0..render[0] * render[1])
            .map(|i| ((i % render[0]) as f32 + 0.5 - jitter[0]) / render[0] as f32)
            .map(|a| [0.0, 0.0, 0.0, a].map(f16::from_f32))
            .collect();
        images
            .held
            .push(filled(device, &mut list, &layer, &coverage));
        // One sample of an exponential distribution, whose mean is 1.
        images.draw(&mut list, frame, jitter, || -(1.0 - random()).ln());
        let inputs = ReconstructionInputs {
            color: &images.color,
            exposure: GpuPtr::NULL,
            color_before_transparency: None,
            depth: &images.depth,
            motion: &images.motion,
            depth_change: Some(&images.depth_change),
            diffuse_albedo: &images.diffuse,
            specular_albedo: &images.specular,
            normal_roughness: &images.normal_roughness,
            roughness: None,
            specular_motion: &images.motion,
            specular_hit_distance: None,
            transparency: overlay.then_some(&layer),
            depth_of_field_guide: None,
            output: &images.output,
            reset: frame == 0,
            view: &view(frame, render, output, jitter),
        };
        feature.record(&mut list, &inputs).unwrap();
        images.read(&mut list);
        let done = queue.submit(vec![list], &[]).unwrap();
        queue.wait(done, wait).unwrap();
    }
    images.shown()
}

/// The view of `frame` from [`Camera::at`].
fn view(frame: usize, render: [u32; 2], output: [u32; 2], jitter: [f32; 2]) -> ViewDesc {
    let camera = Camera::at(frame);
    ViewDesc {
        scene: SceneId(0),
        history: ViewHistoryId(0),
        position: DVec3::new(f64::from(camera.x), 0.0, f64::from(camera.distance)),
        rotation: Quat::IDENTITY,
        projection: Projection::Centered {
            fov_y: 2.0 * (0.5 * VIEW / aspect(output)).atan(),
            near: NEAR,
        },
        lens: Lens::default(),
        render_extent: render.into(),
        output_extent: output.into(),
        jitter: jitter.into(),
        camera_cut: frame == 0,
        mip_bias: 0.0,
        texture_filter: TextureFilter::default(),
        sample_index: frame as u32,
        seed: 0,
    }
}

/// The share of the wall's light that `picture` of the last frame, `size` pixels, shows away from
/// its edges, and the root mean square of its error.
pub fn compare(size: [u32; 2], picture: &[f32]) -> (f32, f32) {
    let [w, h] = size;
    let camera = Camera::at(FRAMES - 1);
    let (mut sum, mut lit, mut squares, mut count) = (0.0, 0.0, 0.0, 0.0);
    for y in 8..h - 8 {
        for x in 8..w - 8 {
            let uv = [(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32];
            let truth = light(camera.wall(uv, aspect(size)));
            let shown = picture[(y * w + x) as usize];
            sum += shown;
            lit += truth;
            squares += (shown - truth).powi(2);
            count += 1.0;
        }
    }
    (sum / lit, (squares / count).sqrt())
}

/// The width of `size` over its height.
fn aspect(size: [u32; 2]) -> f32 {
    size[0] as f32 / size[1] as f32
}

/// A texture that denoisers, upscalers and frame generators read and write.
pub fn texture(device: &Device, format: Format, [w, h]: [u32; 2], name: &str) -> Texture {
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let desc = TextureDesc::d2(format, w, h, usage);
    device
        .create_texture(&desc, TextureMemory::Dedicated, name)
        .unwrap()
}

/// Fills `texture` with `texels` by the time work after a barrier in `list` runs, from what it
/// returns.
pub fn filled<T: Pod>(
    device: &Device,
    list: &mut CommandList<'_>,
    texture: &Texture,
    texels: &[T],
) -> Allocation<u8> {
    let bytes: &[u8] = bytemuck::cast_slice(texels);
    let mut upload = device
        .gpu_malloc::<u8>(MemoryKind::Upload, bytes.len() as u64, "input")
        .unwrap();
    upload.as_mut_slice().unwrap().copy_from_slice(bytes);
    list.discard(texture);
    list.copy_to_texture(
        texture,
        &TextureRegion::whole_mip(texture.desc(), 0),
        upload.gpu(),
    );
    upload
}
