//! [`Sound`] without the feature `fmod`: there is none.

use std::path::Path;

use orr::scene::SceneId;
use orr::{Frame, Renderer};

use crate::Result;
use crate::play::Clock;
use crate::scene::Scene;
use crate::session::Shot;

const MISSING: &str = "this orr was built without FMOD";

pub(crate) enum Sound {}

impl Sound {
    pub(crate) fn any(scene: &Scene) -> bool {
        if scene.layout.partitions.iter().any(|p| !p.sounds.is_empty()) {
            log::warn!("the scene's sounds don't play: {MISSING}");
        }
        false
    }

    pub(crate) fn live(_: &Scene, _: &mut Renderer) -> Result<Self> {
        Err(MISSING.into())
    }

    pub(crate) fn film(_: &Path, _: &Scene, _: &mut Renderer) -> Result<Self> {
        Err(MISSING.into())
    }

    pub(crate) fn update(
        &mut self,
        _: &mut Frame<'_>,
        _: SceneId,
        _: &Shot<'_>,
        _: Clock,
    ) -> Result<()> {
        match *self {}
    }

    pub(crate) fn mix(&mut self, _: &mut Renderer) -> Result<()> {
        match *self {}
    }

    pub(crate) fn end(self, _: &mut Renderer) {
        match self {}
    }
}
