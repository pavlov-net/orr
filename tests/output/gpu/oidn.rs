//! Open Image Denoise's temporal denoiser with its real weights, on a lit wall whose answer is
//! known.

use std::sync::Arc;

use orr_gpu::{Device, DeviceDesc, QueueKind};
use orr_math::jitter::{jitter, jitter_phases};
use orr_output::oidn::{Denoiser, Inputs, Model, Network};
use tests::gpu::{assert_clean, device, noise, patience, require};
use tests::output::wall::{FRAMES, Images, NEAR};

const RENDER: [u32; 2] = [64, 48];
const OUTPUT: [u32; 2] = [128, 96];

/// The last of [`FRAMES`] noisy frames as `device` denoises them, and its images.
fn denoised(device: &Device, weights: &[u8]) -> (Vec<f32>, Images) {
    let network = Arc::new(Network::new(device, &Model::new(weights).unwrap()).unwrap());
    let mut denoiser = Denoiser::new(&network, RENDER, OUTPUT).unwrap();
    let mut images = Images::new(device, RENDER, OUTPUT);
    let queue = device.queue(QueueKind::Render).unwrap();
    let phases = jitter_phases(RENDER, OUTPUT);
    let mut random = noise(7);
    for frame in 0..FRAMES {
        let offset = jitter(frame as u64, phases);
        let mut list = queue.command_list().unwrap();
        // One sample of an exponential distribution, whose mean is 1.
        images.draw(&mut list, frame, offset, || -(1.0 - random()).ln());
        let inputs = Inputs {
            color: &images.color,
            depth: &images.depth,
            depth_change: &images.depth_change,
            motion: &images.motion,
            diffuse_albedo: &images.diffuse,
            specular_albedo: &images.specular,
            normal_roughness: &images.normal_roughness,
            transparency: None,
            output: &images.output,
            near: NEAR,
            jitter: offset,
            reset: frame == 0,
        };
        list.begin_pass("oidn", false);
        denoiser.record(&mut list, &inputs).unwrap();
        list.end_pass();
        images.read(&mut list);
        let done = queue.submit(vec![list], &[]).unwrap();
        queue.wait(done, patience()).unwrap();
    }
    (images.shown(), images)
}

fn weights() -> Vec<u8> {
    test_util::denoiser::oidn_weights().expect("Bazel names the weights")
}

#[test]
fn a_noisy_wall_keeps_its_light_as_the_camera_moves() {
    let (picture, images) = denoised(device(), &weights());
    let (mean, error) = images.compare(&picture);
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
    assert!(denoised(device(), &weights).0 == denoised(&plain, &weights).0);
    assert_clean();
    assert_eq!(plain.validation_messages(), 0);
}
