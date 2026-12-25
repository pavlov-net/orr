//! glTF cameras as layout camera records ([`CameraSource`]), in scene space.
//!
//! Each node of the scene that holds a camera is a record named after the node (after its
//! camera where the node has no name, `node N` where neither has; a name an earlier camera took
//! gains ` (node N)`, and ` (node N #K)` from K = 2 where that is taken too), as glTF 2.0's
//! Cameras section defines it: the camera looks down its node's −Z axis with +Y up, which is the
//! record's convention, and a perspective camera's `yfov` is its vertical field of view in
//! radians and `znear` its near plane. The view takes only the rotation and translation of the
//! node's global transform (glTF 2.0's View Matrix), so the node's scale, uniform or not,
//! changes none of the camera's lengths. glTF states no lens, film back or depth of field, so
//! the record is a field of view ([`CameraFrame::Fov`]): `yfov`, and `aspectRatio` where the
//! camera has one; without one the aspect is the output's, as glTF has the viewport give it. A
//! camera is a view, so whether its node is visible says nothing of it.
//!
//! What the record has no term for warns, naming the camera, and the camera cooks without it: a
//! `zfar` is left out (the view has no far plane), which warns only where the scene can reach
//! past it ([`crate::far`]), and a camera an animation moves cooks where it stands at rest. A camera the record can't hold warns and is not cooked: an orthographic
//! one; one whose node transform glTF defines no view for, which has a column of zeros, or
//! columns that once made unit length are no right-handed rotation (a mirror, or a shear, as a
//! rotated camera under a non-uniform scale is); and one whose `yfov`, `znear` or `aspectRatio`
//! is out of the range glTF's schema gives it, or whose `zfar` is not beyond `znear` as glTF
//! requires, which sees no view. A camera whose `type` names a
//! projection it does not hold fails the import, as glTF requires it to.

use gltf::camera::Projection;
use orr_math::{DMat3, DQuat};
use orr_pack::layout::{CameraFrame, CameraSource};
use serde_json::Value;

use crate::far::FarPlane;
use crate::skin::{self, Graph};

/// How close to 1 the determinant of the node's transform, its columns made unit length, is to
/// define a view. glTF says only "close to"; this admits the rounding of f32 rotations, and skews
/// up to about 0.25° ($\det \approx 1 - \theta^2/2$), whose rotation `from_mat3` takes as near as
/// it is.
const EPSILON: f64 = 1e-5;

/// The rotation of the view that a node of global transform `l` (its upper $3 \times 3$) defines,
/// or `None` where glTF 2.0's View Matrix section leaves it undefined: a column of zeros, or a
/// determinant of the column-normalized matrix not close to +1.
fn view_rotation(l: DMat3) -> Option<DQuat> {
    let unit = |c: orr_math::DVec3| (c.length() > 0.0).then(|| c / c.length());
    let r = DMat3::from_cols(unit(l.x_axis)?, unit(l.y_axis)?, unit(l.z_axis)?);
    // NaN is not close to 1.
    ((r.determinant() - 1.0).abs() <= EPSILON).then(|| DQuat::from_mat3(&r).normalize())
}

/// The records of the cameras of the scene `graph` holds, from document `doc` and its `json`, and
/// the far planes those with a `zfar` leave out. Each other property left out, and each camera not cooked, is a line of `warnings`.
pub(super) fn cameras(
    doc: &gltf::Document,
    json: &Value,
    graph: &Graph,
    warnings: &mut Vec<String>,
) -> Result<(Vec<CameraSource>, Vec<FarPlane>), String> {
    let animated = skin::animated(doc, graph);
    let mut out: Vec<CameraSource> = Vec::new();
    let mut far_planes = Vec::new();
    // Every name handed out, the cameras not cooked among them, so each warning names one.
    let mut names: Vec<String> = Vec::new();
    for &n in &graph.order {
        let node = doc.nodes().nth(n).expect("a node of the document");
        let Some(camera) = node.camera() else {
            continue;
        };
        let mut name = match (node.name(), camera.name()) {
            (Some(n), _) if !n.is_empty() => n.to_string(),
            (_, Some(c)) if !c.is_empty() => c.to_string(),
            _ => format!("node {n}"),
        };
        let taken = |name: &str| names.iter().any(|t| t == name);
        if taken(&name) {
            let base = std::mem::take(&mut name);
            name = format!("{base} (node {n})");
            // A node can bear the name the suffix makes; the count after it is the node's own.
            let mut k = 2;
            while taken(&name) {
                name = format!("{base} (node {n} #{k})");
                k += 1;
            }
        }
        names.push(name.clone());
        // `projection` takes the object `type` names to be there, which glTF requires.
        let at = &json["cameras"][camera.index()];
        let ty = at["type"].as_str().unwrap_or_default();
        if !at[ty].is_object() {
            return Err(format!(
                "camera {name}: its type {ty} names a projection the camera does not hold"
            ));
        }
        let Projection::Perspective(p) = camera.projection() else {
            warnings.push(format!(
                "camera {name}: an orthographic camera is not cooked; perspective cameras are"
            ));
            continue;
        };
        let world = graph.world[n];
        let Some(rotation) = view_rotation(DMat3::from_mat4(world)) else {
            warnings.push(format!(
                "camera {name}: its node's transform shears, mirrors or collapses the camera, \
                 which glTF defines no view for; it is not cooked"
            ));
            continue;
        };
        let (yfov, znear) = (f64::from(p.yfov()), f64::from(p.znear()));
        let aspect = p.aspect_ratio().map(f64::from);
        let zfar = p.zfar().map(f64::from);
        // glTF's schema: `yfov`, `znear` and `aspectRatio` are above 0, and `yfov` should be
        // below π; `zfar` must be beyond `znear`. NaN is in no range.
        let positive = |x: f64| x > 0.0 && x.is_finite();
        let sees = positive(yfov)
            && yfov < std::f64::consts::PI
            && positive(znear)
            && aspect.is_none_or(positive)
            && zfar.is_none_or(|f| f > znear);
        if !sees {
            warnings.push(format!(
                "camera {name}: a camera of yfov {yfov}, znear {znear}, zfar {zfar:?} and \
                 aspectRatio {aspect:?} sees no view and is not cooked"
            ));
            continue;
        }
        if skin::chain(&graph.parent, n, None).any(|a| animated[a]) {
            warnings.push(format!(
                "camera {name}: a camera an animation moves cooks where it stands at rest"
            ));
        }
        if let Some(far) = zfar {
            let warning = format!(
                "camera {name}: zfar {far} is not cooked; the view has no far plane, and the scene \
                 can reach past it"
            );
            far_planes.push(FarPlane::new(world, rotation, far, warning));
        }
        out.push(CameraSource {
            name,
            position: world.w_axis.truncate(),
            rotation: rotation.as_quat(),
            near: znear as f32,
            frame: CameraFrame::Fov {
                fov_y: p.yfov(),
                aspect: p.aspect_ratio(),
            },
        });
    }
    Ok((out, far_planes))
}
