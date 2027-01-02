//! The frame accumulator's per-pixel mean against an f64 computation on the CPU, over a
//! synthetic sequence.

use std::collections::VecDeque;

use orr_gpu::{
    Format, Hazards, ImageSlots, MemoryKind, QueueKind, Stages, StorageImageIndex, TextureDesc,
    TextureIndex, TextureMemory, TextureRegion, TextureUsage, ViewDesc,
};
use orr_output::{Accumulated, Accumulator, HookPass, Primaries};
use orr_scene::{ExposureState, ViewConstants};
use tests::gpu::{assert_clean, device, wait};

const EXTENT: [u32; 2] = [64, 32];
const PIXELS: usize = (EXTENT[0] * EXTENT[1]) as usize;
const FRAMES_IN_FLIGHT: u32 = 2;
/// Frames each run renders; the first run skips the first `SKIP`. The first adds them in a hook, the
/// second after the view.
const FRAMES: u32 = 64;
const SKIP: u32 = 3;
/// A power of two, so the pre-exposed image holds the radiance exactly.
const PRE_EXPOSURE: f32 = 0.25;

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Radiance of `frame` of `run` at pixel `i`: a level per pixel from 2^-20 to 2^100, far past
/// any 16-bit float, with noise of a tenth of it. Pixel 1 is black, and pixels 2 and 3 hold NaN
/// and infinity in one frame each, which the mean keeps.
fn radiance(run: u32, frame: u32, i: usize) -> [f32; 3] {
    let i = i as u32;
    std::array::from_fn(|c| {
        match (i, frame) {
            (1, _) => return 0.0,
            (2, 5) => return f32::NAN,
            (3, 7) => return f32::INFINITY,
            _ => {}
        }
        let level = (2.0f32).powi((i % 121) as i32 - 20) * (1.0 + (c as f32 + 1.0) / 7.0);
        let h = hash(hash(hash(i) ^ (run << 24) ^ frame) ^ c as u32);
        let u = f32::from_bits(0x3f80_0000 | (h >> 9)) - 1.5;
        level * (1.0 + 0.1 * u)
    })
}

/// The mean of `run`'s `frames` at each pixel, in f64.
fn reference(run: u32, frames: std::ops::Range<u32>) -> Vec<[f64; 3]> {
    let n = f64::from(frames.len() as u32);
    (0..PIXELS)
        .map(|i| {
            std::array::from_fn(|c| {
                frames
                    .clone()
                    .map(|k| f64::from(radiance(run, k, i)[c]))
                    .sum::<f64>()
                    / n
            })
        })
        .collect()
}

fn check(accumulated: &Accumulated, reference: &[[f64; 3]]) {
    for (i, (m, r)) in accumulated.mean.iter().zip(reference).enumerate() {
        for c in 0..3 {
            let m = f64::from(m[c]);
            // An f32 sum of positive terms is within (n - 1) f32 ulps of its value.
            let close = if r[c].is_nan() {
                m.is_nan()
            } else if r[c].is_infinite() {
                m == r[c]
            } else {
                (m - r[c]).abs() <= 1e-5 * r[c]
            };
            assert!(close, "pixel {i} channel {c}: mean {m} against {}", r[c]);
        }
    }
}

#[test]
fn accumulator_mean_matches_f64_mean() {
    let gpu = device();
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let desc = TextureDesc::d2(Format::Rgba32Float, EXTENT[0], EXTENT[1], usage);
    let image = gpu
        .create_texture(&desc, TextureMemory::Dedicated, "accumulated image")
        .unwrap();
    let mut slots = ImageSlots::new(gpu);
    let store = slots.storage(&image, &ViewDesc::default()).unwrap();
    let sampled = slots.sampled(&image, &ViewDesc::default()).unwrap();

    let frame_bytes = PIXELS * 16;
    let mut upload = gpu
        .gpu_malloc::<u8>(
            MemoryKind::Upload,
            (2 * FRAMES as usize * frame_bytes) as u64,
            "frames",
        )
        .unwrap();
    let bytes = upload.as_mut_slice().unwrap();
    for run in 0..2 {
        for k in 0..FRAMES {
            let at = (run * FRAMES + k) as usize * frame_bytes;
            let texels = (0..PIXELS).flat_map(|i| {
                let [r, g, b] = radiance(run, k, i).map(|x| x * PRE_EXPOSURE);
                [r, g, b, 1.0]
            });
            for (j, v) in texels.enumerate() {
                bytes[at + 4 * j..at + 4 * j + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    let mut exposure = gpu
        .gpu_malloc::<ExposureState>(MemoryKind::Upload, 1, "exposure")
        .unwrap();
    exposure.as_mut_slice().unwrap()[0] = ExposureState {
        pre_exposure: PRE_EXPOSURE,
        prev_pre_exposure: PRE_EXPOSURE,
        ..ExposureState::default()
    };
    let mut constants: ViewConstants = bytemuck::Zeroable::zeroed();
    constants.exposure = exposure.gpu();
    constants.extent = EXTENT;
    let mut view = gpu
        .gpu_malloc::<ViewConstants>(MemoryKind::Upload, 1, "view")
        .unwrap();
    view.as_mut_slice().unwrap()[0] = constants;

    let mut accumulator = Accumulator::new(gpu, FRAMES_IN_FLIGHT, SKIP).unwrap();
    let queue = gpu.queue(QueueKind::Render).unwrap();
    let mut in_flight = VecDeque::new();
    let mut frame = 0;
    for run in 0..2 {
        if run == 1 {
            accumulator.restart(0);
        }
        for k in 0..FRAMES {
            frame += 1;
            if in_flight.len() == FRAMES_IN_FLIGHT as usize {
                wait(in_flight.pop_front().unwrap());
            }
            let mut list = queue.command_list().unwrap();
            if frame == 1 {
                list.discard(&image);
            }
            list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
            let at = u64::from(run * FRAMES + k) * frame_bytes as u64;
            let whole = TextureRegion::whole_mip(image.desc(), 0);
            list.copy_to_texture(&image, &whole, upload.gpu().offset(at));
            list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
            let capture = k + 1 == FRAMES;
            if run == 1 {
                accumulator
                    .add(&mut list, frame, sampled, view.gpu(), EXTENT, capture)
                    .unwrap();
            } else {
                let mut hook = accumulator.hook(frame, EXTENT, capture).unwrap();
                hook(&mut HookPass {
                    cmd: &mut list,
                    image: store,
                    source: TextureIndex::NONE,
                    depth: TextureIndex::NONE,
                    motion: TextureIndex::NONE,
                    distortion: StorageImageIndex::NONE,
                    distortion_source: TextureIndex::NONE,
                    distortion_written: false,
                    extent: EXTENT,
                    view: view.gpu(),
                    jitter: [0.0; 2],
                    primaries: Primaries::Rec2020,
                });
            }
            in_flight.push_back(queue.submit(vec![list], &[]).unwrap());
            // One more of the same is lost: it joins no mean and gives no capture.
            if k % 8 == 7 {
                in_flight.drain(..).for_each(wait);
                let mut list = queue.command_list().unwrap();
                accumulator
                    .add(&mut list, frame, sampled, view.gpu(), EXTENT, true)
                    .unwrap();
                drop(list);
                assert_eq!(
                    accumulator.frames(),
                    k + 1 - if run == 0 { SKIP } else { 0 }
                );
            }
        }
    }
    for point in in_flight {
        wait(point);
    }

    let captures = accumulator.take(frame);
    assert_eq!(captures.len(), 2);
    assert_eq!(captures[0].frames, FRAMES - SKIP);
    assert_eq!(captures[1].frames, FRAMES);
    check(&captures[0], &reference(0, SKIP..FRAMES));
    check(&captures[1], &reference(1, 0..FRAMES));
    assert_clean();
}
