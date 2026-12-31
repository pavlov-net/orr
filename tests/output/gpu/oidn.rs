//! Open Image Denoise's temporal denoiser with its real weights, on a lit wall whose answer is
//! known.

use orr_gpu::{Device, DeviceDesc};
use orr_output::Oidn;
use tests::gpu::{assert_clean, device, require};
use tests::output::wall::{compare, denoised};

const RENDER: [u32; 2] = [64, 48];
const OUTPUT: [u32; 2] = [128, 96];

fn denoised_by_oidn(device: &Device) -> Vec<f32> {
    let weights = test_util::denoiser::oidn_weights().expect("Bazel names the weights");
    let oidn = Oidn::new(device, &weights).unwrap();
    denoised(device, &oidn, RENDER, OUTPUT, false)
}

#[test]
fn a_noisy_wall_keeps_its_light_as_the_camera_moves() {
    let picture = denoised_by_oidn(device());
    let (mean, error) = compare(OUTPUT, &picture);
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
    assert!(denoised_by_oidn(device()) == denoised_by_oidn(&plain));
    assert_clean();
    assert_eq!(plain.validation_messages(), 0);
}
