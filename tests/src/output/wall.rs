//! A lit wall whose answer is known, seen by a moving camera, for denoisers and upscalers to bring
//! back from few and noisy samples.

use std::f32::consts::TAU;

use bytemuck::Pod;
use half::f16;
use orr_gpu::{
    Allocation, CommandList, Device, Format, Hazards, MemoryKind, Stages, Texture, TextureDesc,
    TextureMemory, TextureRegion, TextureUsage,
};

pub const FRAMES: usize = 16;
pub const NEAR: f32 = 0.1;
/// The wall's width in the image, in m, at 1 m.
pub const VIEW: f32 = 1.2;

/// The camera of a frame, which slides along the wall and backs away from it.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub x: f32,
    pub distance: f32,
}

impl Camera {
    pub fn at(frame: usize) -> Self {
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
    pub render: [u32; 2],
    pub size: [u32; 2],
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
        let texture = |format, [w, h]: [u32; 2], name| {
            let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
            let desc = TextureDesc::d2(format, w, h, usage);
            device
                .create_texture(&desc, TextureMemory::Dedicated, name)
                .unwrap()
        };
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

    /// Fills `texture`, whose texels are `texels`, by the time work after this in `list` runs.
    pub fn fill<T: Pod>(&mut self, list: &mut CommandList<'_>, texture: &Texture, texels: &[T]) {
        self.held.push(filled(&self.device, list, texture, texels));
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
        let aspect = self.aspect();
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

    /// The output's width over its height, which is the camera's.
    fn aspect(&self) -> f32 {
        self.size[0] as f32 / self.size[1] as f32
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

    /// The share of the wall's light that `picture` of the last frame shows, away from its edges, and
    /// the root mean square of its error.
    pub fn compare(&self, picture: &[f32]) -> (f32, f32) {
        let [w, h] = self.size;
        let camera = Camera::at(FRAMES - 1);
        let (mut sum, mut lit, mut squares, mut count) = (0.0, 0.0, 0.0, 0.0);
        for y in 8..h - 8 {
            for x in 8..w - 8 {
                let uv = [(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32];
                let truth = light(camera.wall(uv, self.aspect()));
                let shown = picture[(y * w + x) as usize];
                sum += shown;
                lit += truth;
                squares += (shown - truth).powi(2);
                count += 1.0;
            }
        }
        (sum / lit, (squares / count).sqrt())
    }
}

fn filled<T: Pod>(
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
