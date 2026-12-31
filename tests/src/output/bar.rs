//! A light bar that crosses a dark background at a known speed, for frame generation to fill in.

use std::time::Duration;

use half::f16;
use orr_gpu::{
    Allocation, Device, Format, Hazards, MemoryKind, QueueKind, Stages, Texture, TextureRegion,
};
use orr_math::{DVec3, Quat};
use orr_output::{FrameGenerationBackend, FrameGenerationCamera, FrameGenerationInputs};
use orr_scene::{Projection, SceneId};

use super::wall::{filled, texture};

const EXTENT: [u32; 2] = [1280, 720];
const WIDTH: u32 = 48;
/// Pixels per rendered frame.
const SPEED: u32 = 24;
const FRAMES: u32 = 12;
const START: u32 = 160;
const BAR: u8 = 230;
const BACKGROUND: u8 = 40;
/// How far the bar may be from its share of the step, pixels.
const TOLERANCE: f64 = 2.0;

/// The bar's left edge in `frame`.
fn left(frame: u32) -> u32 {
    START + SPEED * frame
}

/// `bar` in the bar's pixels of `frame` and `background` in the others.
fn image<T: Copy>(frame: u32, bar: T, background: T) -> Vec<T> {
    let left = left(frame);
    let row = (0..EXTENT[0]).map(|x| {
        if (left..left + WIDTH).contains(&x) {
            bar
        } else {
            background
        }
    });
    row.collect::<Vec<_>>().repeat(EXTENT[1] as usize)
}

/// The bar's center in the middle row of `bgra`.
fn center(bgra: &[[u8; 4]]) -> f64 {
    let row = (EXTENT[1] / 2 * EXTENT[0]) as usize;
    let lit: Vec<_> = (0..EXTENT[0] as usize)
        .filter(|x| bgra[row + x][1] > u8::midpoint(BAR, BACKGROUND))
        .map(|x| x as f64 + 0.5)
        .collect();
    assert!(!lit.is_empty(), "no bar in the generated image");
    lit.iter().sum::<f64>() / lit.len() as f64
}

/// Where the last frame's generated image `index` of `count`, from 1, has the bar's center.
fn expected(index: u32, count: u32) -> f64 {
    let previous = f64::from(left(FRAMES - 2)) + f64::from(WIDTH) / 2.0;
    previous + f64::from(SPEED) * f64::from(index) / f64::from(count + 1)
}

/// What `backend` generated for the bar.
struct Generated {
    /// The bar's center in each image of the last frame.
    centers: Vec<f64>,
    /// Whether the backend held each frame's images back.
    held: Vec<bool>,
}

/// Generates `count` images a frame on `kind`.
fn generated(
    device: &Device,
    backend: &impl FrameGenerationBackend,
    kind: QueueKind,
    count: u32,
) -> Generated {
    let [w, h] = EXTENT;
    let texture = |format, name| texture(device, format, EXTENT, name);
    let backbuffer = texture(Format::Bgra8Unorm, "backbuffer");
    let depth = texture(Format::R32Float, "depth");
    let motion = texture(Format::Rg16Float, "motion");
    let outputs: Vec<_> = (0..count)
        .map(|_| texture(Format::Bgra8Unorm, "generated"))
        .collect();
    let outputs: Vec<&Texture> = outputs.iter().collect();
    let backs: Vec<Allocation<[u8; 4]>> = (0..count)
        .map(|_| {
            device
                .gpu_malloc(MemoryKind::Readback, u64::from(w * h), "generated")
                .unwrap()
        })
        .collect();
    let mut flag: Allocation<u32> = device.gpu_malloc(MemoryKind::Readback, 1, "flag").unwrap();
    let mut feature = backend.feature(&backbuffer, false).unwrap();
    let disabled = backend.interpolation_check().unwrap();
    let camera = FrameGenerationCamera {
        scene: SceneId(0),
        position: DVec3::ZERO,
        rotation: Quat::IDENTITY,
        projection: Projection::Centered {
            fov_y: 60f32.to_radians(),
            near: 0.1,
        },
        extent: EXTENT,
        output: EXTENT,
    };
    let queue = device.queue(kind).unwrap();
    let mut held = Vec::new();
    for frame in 0..FRAMES {
        let step = [-(SPEED as f32) / w as f32, 0.0].map(f16::from_f32);
        let gray = |v| [v, v, v, 255];
        let mut list = queue.command_list().unwrap();
        let _uploads = [
            filled(
                device,
                &mut list,
                &backbuffer,
                &image(frame, gray(BAR), gray(BACKGROUND)),
            ),
            filled(
                device,
                &mut list,
                &motion,
                &image(frame, step, [f16::ZERO; 2]),
            ),
            filled(device, &mut list, &depth, &image(frame, 0.02f32, 0.005)),
        ];
        for output in &outputs {
            list.discard(output);
        }
        flag.as_mut_slice().unwrap()[0] = 0;
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        let inputs = FrameGenerationInputs {
            backbuffer: &backbuffer,
            previous_backbuffer: None,
            depth: &depth,
            motion: &motion,
            distortion: None,
            outputs: &outputs,
            disable_interpolation: Some(&flag),
            camera,
            previous_camera: camera,
            anchor: DVec3::ZERO,
            jitter: [0.0; 2],
            delta_time: 1.0 / 60.0,
            reset: frame == 0,
            frame_id: u64::from(frame) + 1,
            not_rendering_scene: false,
        };
        feature.record(&mut list, &inputs).unwrap();
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        for (output, back) in outputs.iter().zip(&backs) {
            let region = TextureRegion::whole_mip(output.desc(), 0);
            list.copy_from_texture(back.gpu().cast(), output, &region);
        }
        let done = queue.submit(vec![list], &[]).unwrap();
        queue.wait(done, Duration::from_secs(30)).unwrap();
        held.push(disabled(&flag));
    }
    let centers = backs
        .iter()
        .map(|b| center(b.as_slice().unwrap()))
        .collect();
    Generated { centers, held }
}

/// Checks that each image `backend` generates, of up to `most` a frame, has the bar at its share of
/// the step, on the Render queue and on the compute queue of the render thread, and that the
/// backend shows them. Returns whether it held back those of every first frame, which follow none.
pub fn check_split(device: &Device, backend: &impl FrameGenerationBackend, most: u32) -> bool {
    let mut counts = vec![1];
    if most > 1 {
        counts.push(most.min(3));
    }
    let mut first_held = true;
    for count in counts {
        for kind in [QueueKind::Render, QueueKind::Compute] {
            let Generated { centers, held } = generated(device, backend, kind, count);
            log::info!("{count} images on {kind:?}: {centers:?}");
            assert!(!held[1..].contains(&true), "{kind:?}: held back {held:?}");
            first_held &= held[0];
            for (index, center) in (1..).zip(centers) {
                let expected = expected(index, count);
                assert!(
                    (center - expected).abs() <= TOLERANCE,
                    "image {index} of {count} on {kind:?}: the bar is at {center}, not {expected}"
                );
            }
        }
    }
    first_held
}
