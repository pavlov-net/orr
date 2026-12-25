//! UsdGeomCamera prims as layout camera records ([`CameraSource`]), in scene space.
//!
//! Every value converts as the `Camera` class of OpenUSD v26.05's `usdGeom/schema.usda`
//! defines it. A camera looks down its −Z axis with +Y up, whatever the stage's `upAxis`, which
//! is the record's convention. Its distances are in scene units, and lens and filmback
//! properties, `focalLength`, `horizontalAperture` and `verticalAperture`, in tenths of a scene
//! unit (`UsdGeom_CameraUnits`). The schema says nothing of a scale in the camera's transform;
//! Hydra, OpenUSD's own imaging, views the scene through the inverse of the camera's whole world
//! transform and projects by those properties in the camera space that makes
//! (`HdRenderPassState::GetWorldToViewMatrix`, `HdCamera::ComputeProjectionMatrix`), and the
//! record sees what it sees. So each converts as a length along its own camera axis does, by
//! the transform's scale along that axis (the stage's `metersPerUnit` among it):
//! `horizontalAperture` along X, `verticalAperture` along Y, and `focalLength`,
//! `clippingRange`'s near plane and `focusDistance` along Z, the lens and filmback ones at a
//! tenth of that. `fStop` is the record's f-stop, 0 for no depth of field, once the lens
//! opening, which lies in the camera's XY plane, is scaled as X and Y are while the focal length
//! is scaled as Z; an opening that a scale unequal in X and Y makes an ellipse warns and cooks
//! as a round one of its area. The schema states no range for `fStop` or `focusDistance`, and
//! gives no focus plane for a `focusDistance` of 0, its fallback; as Pixar's hdPrman takes them
//! (`HdPrman_CameraContext`), depth of field is on only where both are above 0, and the camera
//! warns where its `fStop` asked for some that its `focusDistance` gives no plane for.
//!
//! A property whose value is blocked takes its schema fallback, as one not authored does.
//!
//! What the record has no term for warns, naming the prim, and the camera cooks without it: an
//! orthographic camera is not cooked; a `clippingRange` far plane, `clippingPlanes`, an aperture
//! offset, a `stereoRole` other than `mono`, `shutter:open` and `shutter:close`, and the exposure
//! attributes other than their fallbacks are left out (the view meters its own exposure); and a
//! camera that moves or changes over time, by its transform, its projection or a property it
//! holds, cooks as it stands at the import's time (a left-out property that changes over time
//! warns as left out). A far plane warns only where the scene can reach past it ([`crate::far`]).
//!
//! A camera the record can't hold is not cooked and warns: one whose transform skews, mirrors or
//! collapses its axes (a scale along axes other than the camera's own, as under a parent's
//! non-uniform scale with the camera turned within it, skews them); one that sees no view, of a
//! `focalLength`, aperture or near plane of 0 or less; and one whose depth of field converts to
//! an f-stop or focus distance of 0 or less. Each is checked as authored and once converted to
//! the record's units, where it can round to 0 or overflow.

use orr_math::{DMat3, DMat4, DQuat, DVec3};
use orr_pack::layout::{CameraFrame, CameraSource};

use crate::far::FarPlane;

use super::read::{self, PrimReader};

/// The properties the record holds, each read at the import's time, with their schema
/// fallbacks.
const HELD: [(&str, &[f64]); 6] = [
    ("focalLength", &[50.0]),
    ("horizontalAperture", &[20.955]),
    ("verticalAperture", &[15.2908]),
    ("clippingRange", &[1.0, FAR_FALLBACK]),
    ("fStop", &[0.0]),
    ("focusDistance", &[0.0]),
];

/// Properties the record has no term for, with their schema fallbacks: a value other than
/// the fallback is left out with a warning.
const LEFT_OUT: [(&str, &[f64]); 9] = [
    ("horizontalApertureOffset", &[0.0]),
    ("verticalApertureOffset", &[0.0]),
    ("shutter:open", &[0.0]),
    ("shutter:close", &[0.0]),
    ("exposure", &[0.0]),
    ("exposure:iso", &[100.0]),
    ("exposure:time", &[1.0]),
    ("exposure:fStop", &[1.0]),
    ("exposure:responsivity", &[1.0]),
];

/// `clippingRange`'s fallback far plane.
const FAR_FALLBACK: f64 = 1_000_000.0;

/// What a float transform stacked from DCC data rounds to: it bounds the cosine between two
/// camera axes, and how far apart two axes' scales are, relative to them, to count as equal.
const EPSILON: f64 = 1e-5;

/// A camera's rotation and the scale its transform's linear part `l` gives each of its own
/// axes, or `None` where `l` skews, mirrors or collapses them, which the record holds no term
/// for.
fn frame(l: DMat3) -> Option<(DQuat, DVec3)> {
    let g = l.transpose() * l;
    let s2 = DVec3::new(g.x_axis.x, g.y_axis.y, g.z_axis.z);
    let s = DVec3::new(s2.x.sqrt(), s2.y.sqrt(), s2.z.sqrt());
    let cosines = [
        (g.y_axis.x, s.x * s.y),
        (g.z_axis.x, s.x * s.z),
        (g.z_axis.y, s.y * s.z),
    ];
    // NaN is neither.
    let square = cosines.iter().all(|&(c, n)| c.abs() <= EPSILON * n);
    if !square || !(s2.min_element() > 0.0 && s2.is_finite()) || l.determinant() < 0.0 {
        return None;
    }
    let rotation = l * DMat3::from_diagonal(s.recip());
    Some((DQuat::from_mat3(&rotation).normalize(), s))
}

/// Held property `name`, its fallback where it resolves to no value.
fn held(r: &PrimReader<'_>, name: &str) -> Result<Vec<f64>, String> {
    let (_, fallback) = HELD.iter().find(|h| h.0 == name).expect("a held property");
    let v = r.numbers(name)?.unwrap_or_else(|| fallback.to_vec());
    match v.len() == fallback.len() {
        true => Ok(v),
        false => Err(format!(
            "{} {name}: not {} numbers",
            r.path(),
            fallback.len()
        )),
    }
}

fn number(r: &PrimReader<'_>, name: &str) -> Result<f64, String> {
    Ok(held(r, name)?[0])
}

/// Camera `r`, whose space `to_scene` takes to scene space, as a record, or `None` for one the
/// record can't hold; `moves` says whether a transform sampled over time moves it. A far plane left
/// out goes to `far_planes`. Each other property left out, and each camera not cooked, is a line of `warnings`.
pub(super) fn camera(
    r: &PrimReader<'_>,
    to_scene: DMat4,
    moves: bool,
    far_planes: &mut Vec<FarPlane>,
    warnings: &mut Vec<String>,
) -> Result<Option<CameraSource>, String> {
    let path = r.path();
    let projection = r.token("projection")?;
    let projection = projection.as_deref().unwrap_or("perspective");
    if projection != "perspective" {
        warnings.push(format!(
            "{path}: a camera of projection {projection} is not cooked; perspective cameras are"
        ));
        return Ok(None);
    }
    let l = DMat3::from_mat4(to_scene);
    let Some((rotation, scale)) = frame(l) else {
        let does = match l.determinant() < 0.0 {
            true => "mirrors",
            false => "skews or collapses",
        };
        warnings.push(format!(
            "{path}: its transform {does} the camera's axes, which is not cooked"
        ));
        return Ok(None);
    };
    let [near, far] = held(r, "clippingRange")?[..] else {
        unreachable!("two numbers");
    };
    let focal_length = number(r, "focalLength")?;
    let aperture = [
        number(r, "horizontalAperture")?,
        number(r, "verticalAperture")?,
    ];
    let (f_stop, focus_distance) = (number(r, "fStop")?, number(r, "focusDistance")?);
    // Lens and filmback properties are in tenths of a scene unit.
    let lens = 0.1 * scale;
    // The lens opening, `focalLength / fStop` across, lies in the camera's XY plane, so it
    // scales by X and Y while the focal length scales by Z: the record's f-stop keeps the
    // opening's size, round with the area of the ellipse a scale unequal in X and Y makes it.
    let opening = (scale.x * scale.y).sqrt();
    // hdPrman's reading: depth of field is on only for an fStop and a focusDistance above 0.
    // NaN is neither.
    let focused = f_stop > 0.0 && focus_distance > 0.0 && (f_stop * focus_distance).is_finite();
    let record_f_stop = match focused {
        true => (f_stop * scale.z / opening) as f32,
        false => 0.0,
    };
    // A focus distance above 0 is kept with no depth of field too; the record has no other.
    let record_focus = match focus_distance > 0.0 && focus_distance.is_finite() {
        true => (focus_distance * scale.z) as f32,
        false => 0.0,
    };
    let record_focal = (focal_length * lens.z) as f32;
    let record_aperture = [(aperture[0] * lens.x) as f32, (aperture[1] * lens.y) as f32];
    let record_near = (near * scale.z) as f32;
    // Each is checked as authored and as converted, which can round to 0 or overflow.
    let positive = |x: f64, y: f32| x > 0.0 && x.is_finite() && y > 0.0 && y.is_finite();
    let sees = positive(focal_length, record_focal)
        && positive(aperture[0], record_aperture[0])
        && positive(aperture[1], record_aperture[1])
        && positive(near, record_near);
    if !sees {
        warnings.push(format!(
            "{path}: a camera of focalLength {focal_length}, apertures {aperture:?} and near \
             plane {near}, in the record's meters focal length {}, apertures {:?} and near \
             plane {}, sees no view and is not cooked",
            record_focal, record_aperture, record_near,
        ));
        return Ok(None);
    }
    if focused && !(positive(f_stop, record_f_stop) && positive(focus_distance, record_focus)) {
        warnings.push(format!(
            "{path}: fStop {f_stop} and focusDistance {focus_distance} are, under its \
             transform's scale {scale}, an f-stop {} and focus distance {} m, which no lens \
             has; the camera is not cooked",
            record_f_stop, record_focus,
        ));
        return Ok(None);
    }
    // A left-out property that varies warns as not cooked, below.
    let mut animated = moves || r.varies("projection")?;
    for (name, _) in HELD {
        animated |= r.varies(name)?;
    }
    if animated {
        warnings.push(format!(
            "{path}: a camera that moves or changes over time cooks as it stands at the \
             import's time"
        ));
    }
    if f_stop > 0.0 && !focused {
        warnings.push(format!(
            "{path}: fStop {f_stop} with focusDistance {focus_distance} has no focus plane; the \
             camera cooks with no depth of field"
        ));
    }
    if focused && (scale.x - scale.y).abs() > EPSILON * opening {
        warnings.push(format!(
            "{path}: its transform's scale {scale} makes the lens opening an ellipse, which \
             cooks as a round one of the same area"
        ));
    }
    if far != FAR_FALLBACK {
        let warning = format!(
            "{path}: clippingRange's far plane {far} is not cooked; the view has none, and the \
             scene can reach past it"
        );
        far_planes.push(FarPlane::new(to_scene, rotation, far * scale.z, warning));
    }
    let planes = r.value("clippingPlanes")?;
    let none = planes.is_none_or(|v| read::numbers(&v).is_some_and(|p| p.is_empty()));
    // Planes that vary are some at some time, whatever they are at the import's.
    if !none || r.varies("clippingPlanes")? {
        warnings.push(format!("{path}: clippingPlanes are not cooked"));
    }
    if let Some(role) = r.token("stereoRole")?.filter(|r| r != "mono") {
        warnings.push(format!(
            "{path}: stereoRole {role} is not cooked; the camera cooks as a mono one"
        ));
    }
    for (name, fallback) in LEFT_OUT {
        // One that varies departs at some time, whatever it is at the import's.
        let departs = r.varies(name)? || r.numbers(name)?.is_some_and(|v| v != fallback);
        if departs {
            warnings.push(format!("{path}: {name} is not cooked"));
        }
    }
    Ok(Some(CameraSource {
        name: path.to_string(),
        position: to_scene.w_axis.truncate(),
        rotation: rotation.as_quat(),
        near: record_near,
        frame: CameraFrame::Film {
            focal_length: record_focal,
            aperture: record_aperture,
            f_stop: record_f_stop,
            focus_distance: record_focus,
        },
    }))
}
