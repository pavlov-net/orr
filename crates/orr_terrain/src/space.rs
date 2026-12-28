//! Where the space of a field or a ground sits in the world: its origin, a world point near the eye
//! that every position its kernels hold is relative to. Points are the land's (`Chart::land`).

use orr::SceneWriter;
use orr::scene::{GroupKind, GroupWriter, TransformGroupDesc, TransformGroupId};
use orr_math::{DVec3, Vec3Swizzles};

use crate::chart::Here;
use crate::{Chart, Placement, Result};

/// The origin sits on a grid of this many meters, so that every move of it is a distance f32 holds
/// exactly.
pub(crate) const GRID: f64 = 64.0;
/// How far along an axis the eye moves from the origin before the origin follows.
pub(crate) const REACH: f64 = 1.5 * GRID;

/// The origin of a space whose origin is `current` for an eye at `eye`: `current` while the eye is
/// within its reach, else the grid point nearest the eye.
pub(crate) fn origin(current: Option<DVec3>, eye: DVec3) -> DVec3 {
    match current {
        Some(o) if (eye - o).abs().max_element() <= REACH => o,
        _ => (eye / GRID).round() * GRID,
    }
}

/// Where a space with its origin at the land's point `origin` lies in the world.
fn placed(chart: &Chart, origin: DVec3) -> Placement {
    let mut p = Here::new(chart, origin.xz()).placement();
    p.anchor = chart.world(origin.xz(), origin.y);
    p
}

/// A space about the eye, with x and z along its chart's at its origin and y the zenith there, and the
/// transform group of a scene that its entry is placed by.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Space {
    pub(crate) origin: DVec3,
    pub(crate) group: TransformGroupId,
}

impl Space {
    /// A space of `scene` on `chart` for an eye at `eye`.
    pub(crate) fn new(scene: &mut SceneWriter<'_>, chart: &Chart, eye: DVec3) -> Result<Self> {
        let origin = origin(None, eye);
        let placement = placed(chart, origin);
        let group = scene.create_transform_group(&TransformGroupDesc {
            count: 1,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: placement.anchor,
        })?;
        match scene.transforms(group, 0, 1) {
            Ok(rows) => rows[0] = placement.transform.into(),
            Err(e) => {
                scene.remove_transform_group(group);
                return Err(e.into());
            }
        }
        Ok(Self { origin, group })
    }

    /// Moves the space after an eye at `eye`. What lies in it stands still in the world, so its entry
    /// has no motion through that.
    pub(crate) fn follow(
        &mut self,
        scene: &mut SceneWriter<'_>,
        chart: &Chart,
        eye: DVec3,
    ) -> Result<()> {
        let origin = origin(Some(self.origin), eye);
        if origin != self.origin {
            let placement = placed(chart, origin);
            scene.move_transform_group(self.group, placement.anchor)?;
            self.origin = origin;
            scene.transforms_without_motion(self.group, 0, 1)?[0] = placement.transform.into();
        }
        Ok(())
    }
}
