//! Open Image Denoise's temporal denoiser with its real weights, on a lit wall whose answer is
//! known.

use std::f32::consts::TAU;
use std::sync::Arc;

use half::f16;
use orr_gpu::{
    Device, DeviceDesc, Format, Hazards, MemoryKind, QueueKind, Stages, Texture, TextureDesc,
    TextureMemory, TextureRegion, TextureUsage,
};
use orr_math::jitter::{jitter, jitter_phases};
use orr_output::oidn::{Denoiser, Inputs, Model, Network};
use tests::gpu::{assert_clean, device, noise, patience, require};

const RENDER: [u32; 2] = [64, 48];
const OUTPUT: [u32; 2] = [128, 96];
const FRAMES: usize = 16;
const NEAR: f32 = 0.1;
/// The wall's width in the image, in m, at 1 m.
const VIEW: f32 = 1.2;

/// The camera of a frame, which slides along the wall and backs away from it.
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
    fn wall(&self, [u, v]: [f32; 2]) -> [f32; 2] {
        let width = VIEW * self.distance;
        let height = width * OUTPUT[1] as f32 / OUTPUT[0] as f32;
        [self.x + (u - 0.5) * width, (v - 0.5) * height]
    }

    fn uv(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        let width = VIEW * self.distance;
        let height = width * OUTPUT[1] as f32 / OUTPUT[0] as f32;
        [(x - self.x) / width + 0.5, y / height + 0.5]
    }
}

/// The light at a point of the wall, which no guide shows.
fn light([x, y]: [f32; 2]) -> f32 {
    1.0 + 0.8 * (TAU * x / 0.9).sin() * (TAU * y / 0.9).cos()
}

/// The last of [`FRAMES`] noisy frames as `device` denoises them.
fn denoised(device: &Device, weights: &[u8]) -> Vec<f32> {
    let network = Arc::new(Network::new(device, &Model::new(weights).unwrap()).unwrap());
    let mut denoiser = Denoiser::new(&network, RENDER, OUTPUT).unwrap();
    let texture = |format, [w, h]: [u32; 2], name| {
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        let desc = TextureDesc::d2(format, w, h, usage);
        device
            .create_texture(&desc, TextureMemory::Dedicated, name)
            .unwrap()
    };
    let rgba = |name| texture(Format::Rgba16Float, RENDER, name);
    let [color, diffuse, specular, normal] = ["color", "diffuse", "specular", "normal"].map(rgba);
    let depth = texture(Format::R32Float, RENDER, "depth");
    let depth_change = texture(Format::R16Float, RENDER, "depth change");
    let motion = texture(Format::Rg16Float, RENDER, "motion");
    let output = texture(Format::Rgba16Float, OUTPUT, "output");
    let texels = u64::from(OUTPUT[0] * OUTPUT[1]);
    let back = device
        .gpu_malloc::<[f16; 4]>(MemoryKind::Readback, texels, "denoised")
        .unwrap();

    let queue = device.queue(QueueKind::Render).unwrap();
    let phases = jitter_phases(RENDER, OUTPUT);
    let mut random = noise(7);
    for frame in 0..FRAMES {
        let camera = Camera::at(frame);
        let last = Camera::at(frame.saturating_sub(1));
        let offset = jitter(frame as u64, phases);
        let mut colors = Vec::new();
        let mut motions = Vec::new();
        for y in 0..RENDER[1] {
            for x in 0..RENDER[0] {
                let uv = [
                    (x as f32 + 0.5 - offset[0]) / RENDER[0] as f32,
                    (y as f32 + 0.5 - offset[1]) / RENDER[1] as f32,
                ];
                let point = camera.wall(uv);
                // One sample of an exponential distribution, whose mean is 1.
                let sample = -(1.0 - random()).ln();
                let c = light(point) * sample;
                colors.push([c, c, c, 1.0].map(f16::from_f32));
                let before = last.uv(point);
                motions.push([before[0] - uv[0], before[1] - uv[1]].map(f16::from_f32));
            }
        }
        let texels = colors.len();
        let flat = |v: [f32; 4]| vec![v.map(f16::from_f32); texels];

        let mut list = queue.command_list().unwrap();
        let mut held = Vec::new();
        let mut fill = |t: &Texture, bytes: &[u8]| {
            let mut upload = device
                .gpu_malloc::<u8>(MemoryKind::Upload, bytes.len() as u64, "input")
                .unwrap();
            upload.as_mut_slice().unwrap().copy_from_slice(bytes);
            list.discard(t);
            list.copy_to_texture(t, &TextureRegion::whole_mip(t.desc(), 0), upload.gpu());
            held.push(upload);
        };
        fill(&color, bytemuck::cast_slice(&colors));
        fill(&motion, bytemuck::cast_slice(&motions));
        fill(&diffuse, bytemuck::cast_slice(&flat([0.5, 0.5, 0.5, 1.0])));
        fill(
            &specular,
            bytemuck::cast_slice(&flat([0.04, 0.04, 0.04, 1.0])),
        );
        fill(&normal, bytemuck::cast_slice(&flat([0.0, 0.0, 1.0, 0.6])));
        fill(
            &depth,
            bytemuck::cast_slice(&vec![NEAR / camera.distance; texels]),
        );
        let change = f16::from_f32(last.distance - camera.distance);
        fill(&depth_change, bytemuck::cast_slice(&vec![change; texels]));
        if frame == 0 {
            list.discard(&output);
        }
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        let inputs = Inputs {
            color: &color,
            depth: &depth,
            depth_change: &depth_change,
            motion: &motion,
            diffuse_albedo: &diffuse,
            specular_albedo: &specular,
            normal_roughness: &normal,
            transparency: None,
            output: &output,
            near: NEAR,
            jitter: offset,
            reset: frame == 0,
        };
        list.begin_pass("oidn", false);
        denoiser.record(&mut list, &inputs).unwrap();
        list.end_pass();
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        list.copy_from_texture(
            back.gpu().cast(),
            &output,
            &TextureRegion::whole_mip(output.desc(), 0),
        );
        let done = queue.submit(vec![list], &[]).unwrap();
        queue.wait(done, patience()).unwrap();
    }
    let texels = back.as_slice().unwrap();
    texels.iter().map(|t| t[1].to_f32()).collect()
}

fn weights() -> Vec<u8> {
    test_util::denoiser::oidn_weights().expect("Bazel names the weights")
}

#[test]
fn a_noisy_wall_keeps_its_light_as_the_camera_moves() {
    let picture = denoised(device(), &weights());
    let camera = Camera::at(FRAMES - 1);
    let (mut sum, mut lit, mut squares, mut count) = (0.0, 0.0, 0.0, 0.0);
    for y in 8..OUTPUT[1] - 8 {
        for x in 8..OUTPUT[0] - 8 {
            let uv = [
                (x as f32 + 0.5) / OUTPUT[0] as f32,
                (y as f32 + 0.5) / OUTPUT[1] as f32,
            ];
            let truth = light(camera.wall(uv));
            let shown = picture[(y * OUTPUT[0] + x) as usize];
            sum += shown;
            lit += truth;
            squares += (shown - truth).powi(2);
            count += 1.0;
        }
    }
    let (mean, error) = (sum / lit, (squares / count).sqrt());
    log::info!("{mean:.3} of the light, error {error:.3}");
    assert!((mean - 1.0).abs() < 0.04, "{mean} of the light is left");
    assert!(error < 0.125, "error {error} of the mean light");
    assert_clean();
}

#[test]
fn matrices_and_dot_products_give_the_same_picture() {
    let has = !device().caps().cooperative_matrix.is_empty();
    if !require(has, "no cooperative matrices") {
        return;
    }
    let plain = Device::new(&DeviceDesc {
        name: "without matrices",
        skip_extensions: &[c"VK_KHR_cooperative_matrix"],
        ..DeviceDesc::from_env().unwrap()
    })
    .unwrap();
    let weights = weights();
    assert!(denoised(device(), &weights) == denoised(&plain, &weights));
    assert_clean();
    assert_eq!(plain.validation_messages(), 0);
}
