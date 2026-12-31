//! ANR through orr_output's backend, on a lit wall whose answer is known and on a bar that moves at
//! a known speed.
#![cfg(all(feature = "anr", not(target_vendor = "apple")))]

use std::sync::MutexGuard;
use std::time::Duration;

use orr_gpu::{Device, QueueKind};
use orr_output::anr::AnrSdk;
use orr_output::{
    Anr, FrameGenerationBackend, ReconstructionBackend, UpscaleBackend, UpscaleInputs,
};
use tests::gpu::assert_clean_on;
use tests::output::bar::check_split;
use tests::output::pan::check_field;
use tests::output::wall::{FRAMES, Images, NEAR, compare, denoised};

const WAIT: Duration = Duration::from_secs(30);
/// Ray reconstruction's sizes. In as many pixels the wall's light varies too slowly to look like
/// noise.
const RENDER: [u32; 2] = [256, 192];
const OUTPUT: [u32; 2] = [512, 384];

/// ANR on a device of its own, one test at a time, as ANR is one library for the process.
fn anr() -> (MutexGuard<'static, ()>, Device, Anr) {
    let turn = tests::gpu::serial();
    let device = tests::gpu::device_with_hooks(&[&AnrSdk::device_hooks()]).unwrap();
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
    assert_clean_on(&device);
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
    assert_clean_on(&device);
}

/// Full validation reports descriptor set layouts of ANR's own here and in the next test, so its
/// messages don't count.
#[test]
fn generated_images_split_the_step() {
    let (_turn, device, anr) = anr();
    let most = anr
        .max_generated(&device, false)
        .expect("ANR generates frames on this device");
    assert!(
        check_split(&device, &anr, most),
        "the first frame, which follows none, shows no generated images"
    );
}

/// The motion and depth ANR gets are those the lens shows. How near its images then come to the
/// ones without a lens isn't checked: ANR ghosts more through a lens even with exact motion.
#[test]
fn the_distortion_field_aligns_generated_images() {
    let (_turn, device, anr) = anr();
    check_field(&device, &anr, 1);
}
