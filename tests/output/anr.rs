//! ANR through orr_output's backend, on a lit wall whose answer is known and on a bar that moves at
//! a known speed.
#![cfg(all(feature = "anr", not(target_vendor = "apple")))]

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use half::f16;
use orr_gpu::{
    Allocation, Device, DeviceDesc, Format, Hazards, MemoryKind, QueueKind, QueueRequest, Stages,
    Texture, TextureRegion,
};
use orr_math::{DVec3, Quat};
use orr_output::anr::AnrSdk;
use orr_output::{
    Anr, FrameGenerationBackend, FrameGenerationCamera, FrameGenerationInputs,
    ReconstructionBackend, UpscaleBackend, UpscaleInputs,
};
use orr_scene::{Projection, SceneId};
use tests::output::pan::check_field;
use tests::output::wall::{FRAMES, Images, NEAR, compare, denoised, filled, texture};

const WAIT: Duration = Duration::from_secs(30);
/// Ray reconstruction's sizes. In as many pixels the wall's light varies too slowly to look like
/// noise.
const RENDER: [u32; 2] = [256, 192];
const OUTPUT: [u32; 2] = [512, 384];

/// ANR on a device of its own, one test at a time, as ANR is one library for the process.
fn anr() -> (MutexGuard<'static, ()>, Device, Anr) {
    static TURN: Mutex<()> = Mutex::new(());
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    tests::gpu::log_to_stderr();
    let hooks = AnrSdk::device_hooks();
    let device = Device::new(&DeviceDesc {
        name: "tests anr",
        hooks: &[&hooks],
        queues: QueueRequest {
            render_compute: true,
            // Which turns on what frame generation presents with.
            present: true,
            ..QueueRequest::default()
        },
        ..DeviceDesc::from_env().expect("device settings")
    })
    .expect("device");
    let anr = Anr::new(&device).expect("ANR");
    (turn, device, anr)
}

#[test]
fn a_noisy_wall_keeps_its_light_as_the_camera_moves() {
    let (_turn, device, anr) = anr();
    assert!(anr.support().available, "ANR denoises on this device");
    let picture = denoised(&device, &anr, RENDER, OUTPUT, false);
    let (mean, error) = compare(OUTPUT, &picture);
    log::info!("{mean:.3} of the light, error {error:.3}");
    assert!((mean - 1.0).abs() < 0.04, "{mean} of the light is left");
    assert!(error < 0.125, "error {error} of the mean light");

    let covered = denoised(&device, &anr, RENDER, OUTPUT, true);
    for (i, (shown, plain)) in covered.iter().zip(&picture).enumerate() {
        let x = i as u32 % OUTPUT[0];
        if (4..OUTPUT[0] - 4).contains(&x) {
            let expected = plain * (1.0 - (x as f32 + 0.5) / OUTPUT[0] as f32);
            assert!(
                (shown - expected).abs() < 0.004,
                "{shown} at {x}, not {expected}, under the overlay"
            );
        }
    }
    assert_eq!(device.validation_messages(), 0);
}

#[test]
fn a_wall_is_sharp_at_twice_its_size() {
    let (_turn, device, anr) = anr();
    assert!(
        anr.upscale_support().available,
        "ANR upscales on this device"
    );
    let mut feature = anr.upscaler_at([64; 2], [128; 2]).unwrap();
    let mut images = Images::new(&device, [64; 2], [128; 2]);
    let queue = device.queue(QueueKind::Render).unwrap();
    for frame in 0..FRAMES {
        let jitter = feature.jitter(frame as u64);
        let mut list = queue.command_list().unwrap();
        images.draw(&mut list, frame, jitter, || 1.0);
        let inputs = UpscaleInputs {
            color: &images.color,
            depth: &images.depth,
            motion: &images.motion,
            exposure: None,
            pre_exposure: 1.0,
            near: NEAR,
            output: &images.output,
            reset: frame == 0,
            jitter,
        };
        feature.record(&mut list, &inputs).unwrap();
        images.read(&mut list);
        let done = queue.submit(vec![list], &[]).unwrap();
        queue.wait(done, WAIT).unwrap();
    }
    let picture = images.shown();
    let (mean, error) = compare([128; 2], &picture);
    log::info!("{mean:.3} of the light, error {error:.3}");
    assert!((mean - 1.0).abs() < 0.01, "{mean} of the light is left");
    assert!(error < 0.03, "error {error} of the mean light");
    assert_eq!(device.validation_messages(), 0);
}

/// A light bar that crosses a dark background.
mod bar {
    pub(super) const EXTENT: [u32; 2] = [1280, 720];
    pub(super) const WIDTH: u32 = 48;
    /// Pixels per rendered frame.
    pub(super) const SPEED: u32 = 24;
    pub(super) const FRAMES: u32 = 12;
    const START: u32 = 160;

    /// The bar's left edge in `frame`.
    fn left(frame: u32) -> u32 {
        START + SPEED * frame
    }

    /// `bar` in the bar's pixels of `frame` and `background` in the others.
    pub(super) fn image<T: Copy>(frame: u32, bar: T, background: T) -> Vec<T> {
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
    pub(super) fn center(bgra: &[[u8; 4]]) -> f64 {
        let row = (EXTENT[1] / 2 * EXTENT[0]) as usize;
        let lit: Vec<_> = (0..EXTENT[0] as usize)
            .filter(|x| bgra[row + x][1] > 135)
            .map(|x| x as f64 + 0.5)
            .collect();
        assert!(!lit.is_empty(), "no bar in the generated image");
        lit.iter().sum::<f64>() / lit.len() as f64
    }

    /// Where the last frame's generated image `index` of `count`, from 1, has the bar's center.
    pub(super) fn expected(index: u32, count: u32) -> f64 {
        let previous = f64::from(left(FRAMES - 2)) + f64::from(WIDTH) / 2.0;
        previous + f64::from(SPEED) * f64::from(index) / f64::from(count + 1)
    }
}

/// The bar's centers in the `count` images generated on `kind` for the last frame.
fn generated(device: &Device, anr: &Anr, kind: QueueKind, count: usize) -> Vec<f64> {
    let [w, h] = bar::EXTENT;
    let texture = |format, name| texture(device, format, bar::EXTENT, name);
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
    let mut feature = FrameGenerationBackend::feature(anr, &backbuffer, false).unwrap();
    let disabled = anr.interpolation_check().unwrap();
    let camera = FrameGenerationCamera {
        scene: SceneId(0),
        position: DVec3::ZERO,
        rotation: Quat::IDENTITY,
        projection: Projection::Centered {
            fov_y: 60f32.to_radians(),
            near: 0.1,
        },
        extent: bar::EXTENT,
        output: bar::EXTENT,
    };
    let queue = device.queue(kind).unwrap();
    for frame in 0..bar::FRAMES {
        let step = [-(bar::SPEED as f32) / w as f32, 0.0].map(f16::from_f32);
        let mut list = queue.command_list().unwrap();
        let color = bar::image(frame, [230, 230, 230, 255u8], [40, 40, 40, 255]);
        let moves = bar::image(frame, step, [f16::ZERO; 2]);
        let depths = bar::image(frame, 0.02f32, 0.005);
        let _held = [
            filled(device, &mut list, &backbuffer, &color),
            filled(device, &mut list, &motion, &moves),
            filled(device, &mut list, &depth, &depths),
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
        queue.wait(done, WAIT).unwrap();
        assert_eq!(
            disabled(&flag),
            frame == 0,
            "whether frame {frame} shows no generated images"
        );
    }
    backs
        .iter()
        .map(|b| bar::center(b.as_slice().unwrap()))
        .collect()
}

/// Full validation reports descriptor set layouts of ANR's own here and in the next test, so its
/// messages don't count.
#[test]
fn generated_images_split_the_step() {
    let (_turn, device, anr) = anr();
    let most = anr
        .max_generated(&device, false)
        .expect("ANR generates frames on this device");
    for count in [1, most.min(3)] {
        for kind in [QueueKind::Render, QueueKind::Compute] {
            let centers = generated(&device, &anr, kind, count as usize);
            log::info!("{count} images on {kind:?}: {centers:?}");
            for (index, center) in (1..).zip(centers) {
                let expected = bar::expected(index, count);
                assert!(
                    (center - expected).abs() <= 2.0,
                    "image {index} of {count} on {kind:?}: the bar is at {center}, not {expected}"
                );
            }
        }
    }
}

/// The motion and depth ANR gets are those the lens shows. How near its images then come to the
/// ones without a lens isn't checked: ANR ghosts more through a lens even with exact motion.
#[test]
fn the_distortion_field_aligns_generated_images() {
    let (_turn, device, anr) = anr();
    check_field(&device, &anr, 1);
}
