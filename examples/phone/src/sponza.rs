//! Sponza under a sun and `orr_atmosphere`'s sky, set up as the `sponza` example has it.

use orr::math::{Affine3, DVec3, Vec3};
use orr::output::{AutoExposure, Exposure, Gt7Params, LocalExposure, MeterWeights, ViewOutput};
use orr::pack::AssetId;
use orr::scene::{
    DirectionalLight, GroupKind, GroupWriter, InstanceFlags, InstancesDesc, ModelId, MountId,
    SceneDesc, TransformGroupDesc,
};
use orr::{Renderer, SceneWriter};
use orr_atmosphere::Atmosphere;
use orr_atmosphere::presets::solar_disc;

use crate::view::Place;

const MODEL: &str = "Sponza";
/// The scene's lowest vertex, m, where the atmosphere's ground plane sits.
const FLOOR: f64 = -1.012;
/// The direction of the sun, down the court's long axis so it reaches the narrow court's floor.
const SUN: Vec3 = Vec3::new(0.321_394, 0.939_693, -0.116_978);
const METER: MeterWeights = MeterWeights {
    histogram: 0.75,
    dome: 0.0,
    directional: 0.25,
};
const LOCAL_EXPOSURE: LocalExposure = LocalExposure { strength: 0.5 };
const TONEMAP: Gt7Params = Gt7Params {
    blend_ratio: 0.4,
    fade_start: 0.98,
    fade_end: 1.16,
    alpha: 0.25,
    mid_point: 0.7,
    linear_section: 0.3,
    toe_strength: 1.6,
};

/// Sponza's place.
pub(crate) fn place() -> Place {
    Place {
        pack: "Sponza.orr",
        eye: DVec3::new(6.0, 1.0, -0.4),
        at: DVec3::new(-10.0, 2.1, -0.4),
        fov_y: 60_f32.to_radians(),
        atmosphere: Atmosphere::earth(DVec3::new(0.0, FLOOR, 0.0), Vec3::Y),
        sun: sun(),
        scene: SceneDesc {
            global_instances: 1,
            ..SceneDesc::default()
        },
        output: ViewOutput {
            exposure: Exposure::Auto(AutoExposure {
                references: Some(METER),
                ..AutoExposure::default()
            }),
            local_exposure: Some(LOCAL_EXPOSURE),
            gt7: TONEMAP,
            ..ViewOutput::default()
        },
    }
}

fn sun() -> DirectionalLight {
    solar_disc(SUN.normalize())
}

pub(crate) fn model(renderer: &Renderer, mount: MountId) -> ModelId {
    renderer
        .model(mount, AssetId::from_name(MODEL))
        .expect("the scene's model")
}

/// Puts one copy of `model` at the origin.
pub(crate) fn stand(
    w: &mut SceneWriter<'_>,
    model: ModelId,
    rt_range: f32,
) -> Result<(), orr::Error> {
    let group = w.create_transform_group(&TransformGroupDesc {
        count: 1,
        writer: GroupWriter::Cpu,
        kind: GroupKind::Placements,
        anchor: DVec3::ZERO,
    })?;
    w.transforms(group, 0, 1)?[0] = Affine3::IDENTITY.into();
    w.add_instances(&InstancesDesc {
        model,
        copies: 1,
        transforms: group,
        first: 0,
        pose: None,
        material_set: None,
        flags: InstanceFlags::RASTER | InstanceFlags::RAY,
        rt_range,
        animation_range: 0.0,
        user_tag: 0,
    })?;
    Ok(())
}
