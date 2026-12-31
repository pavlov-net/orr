//! Frame generation through orr_output's backend.

use tests::gpu::assert_clean_on;
use tests::output::bar::check_split;
use tests::output::dlss::{dlss, generates_frames};
use tests::output::pan::check_lens;

#[test]
fn generated_images_split_the_step() {
    let (_turn, device, sdk) = dlss();
    if generates_frames(&sdk) {
        check_split(&device, &sdk, sdk.support().max_generated);
        assert_clean_on(&device);
    }
}

/// Frame generation of a lens-distorted pan (`check_lens`).
#[test]
fn distorted_pan_keeps_mid_frame_flip() {
    let (_turn, device, sdk) = dlss();
    if generates_frames(&sdk) {
        check_lens(&device, &sdk, sdk.support().max_generated);
        assert_clean_on(&device);
    }
}
