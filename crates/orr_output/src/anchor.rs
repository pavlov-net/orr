//! View matrices in single precision, whose world is relative to a point near the camera.

use orr_math::{DMat4, DVec3, Quat};
use orr_scene::ViewDesc;

/// View from world, with world relative to `anchor`, for a camera at `position` turned by
/// `rotation`.
pub(crate) fn view_from_world(position: DVec3, rotation: Quat, anchor: DVec3) -> DMat4 {
    DMat4::from_rotation_translation(rotation.as_dquat(), position - anchor).inverse()
}

/// The camera position that a denoiser's world is relative to, from its last history reset.
#[derive(Default)]
pub(crate) struct HistoryAnchor(Option<DVec3>);

impl HistoryAnchor {
    /// View from world for `view`, whose position becomes the anchor on a `reset`.
    pub(crate) fn view_from_world(&mut self, view: &ViewDesc, reset: bool) -> DMat4 {
        if reset {
            self.0 = None;
        }
        let anchor = *self.0.get_or_insert(view.position);
        view_from_world(view.position, view.rotation, anchor)
    }
}
