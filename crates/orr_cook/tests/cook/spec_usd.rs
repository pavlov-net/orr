//! USD behavior clause by clause. Each row cites the text it holds the importer to:
//! `xformOp.h`, `xformable.h`, `mesh.h`, `primvar.h`, `pointBased.h`, `pointInstancer.h` (PI),
//! `overview.dox` and `schema.usda` in usdGeom, `bindingAPI.h`, `cache.h` and `schemas.dox` in
//! usdSkel, `materialBindingAPI.h` and `connectableAPI.h` in usdShade, `schema.usda` in usdLux,
//! `overview.dox`, `schema.usda`, `parseUtils.cpp` and `rigidBodyAPI.cpp` in usdPhysics, the
//! AOUSD core spec, and `spec_usdpreviewsurface.rst` (PS), all as OpenUSD's `release` branch has
//! them.

use crate::common::splats;
use crate::common::tagged;
use crate::common::tangent_quads;
use crate::common::{ramp, wav};

use std::path::PathBuf;

use orr_cook::{
    ArchiveSpec, AssetSpec, Manifest, NodeSelect, PhysicsSettings, Source, StaticDisplacement,
    Subdivision, UsdSettings,
};
use orr_math::{Affine3, Mat3, Mat4, Quat, Vec3};
use orr_pack::clip::Clip;
use orr_pack::collision::CollisionGeometry;
use orr_pack::groom::{GroomInfo, Influence, Simulation, StrandVertex, Strands};
use orr_pack::instance::{
    InstancePageInfo, decode, motion_interval, motion_rows, motion_transform,
};
use orr_pack::material::{Material, slot, wrap};
use orr_pack::mesh::{MeshInfo, PageView};
use orr_pack::model::ModelInfo;
use orr_pack::names::{Derived, MaterialBase, MaterialName, ModelName, Variant};
use orr_pack::physics::{
    Body, BodyKind, Collider, Drive, Follow, Geometry, Joint, JointKind, Limit, PhysicsInfo, Pose,
    Shape, Surface,
};
use orr_pack::skeleton::{SkeletonInfo, Trs};
use orr_pack::sound::SoundMaterial;
use orr_pack::texture::TextureInfo;
use orr_pack::tiles::TextureTiles;
use orr_pack::{Archive, AssetId, Blob, Class, Target};

const HEAD: &str = r#"#usda 1.0
(
    metersPerUnit = 1
    timeCodesPerSecond = 10
    upAxis = "Y"
)
"#;

/// The mesh attributes of a triangle at (0, 0, 0), (1, 0, 0) and (0, 1, 0).
const TRIANGLE: &str = r#"uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]"#;

fn dir(name: &str) -> PathBuf {
    crate::common::fresh(PathBuf::from("spec_usd").join(name))
}

fn cook_at(d: &std::path::Path, body: &str, settings: UsdSettings) -> orr_cook::Result<Archive> {
    cook_stage(d, HEAD, body, settings)
}

fn cook_stage(
    d: &std::path::Path,
    head: &str,
    body: &str,
    settings: UsdSettings,
) -> orr_cook::Result<Archive> {
    Ok(cook_and_warn(d, head, body, settings)?.0)
}

/// The cook of the stage of `head` and `body`, and its warnings.
fn cook_and_warn(
    d: &std::path::Path,
    head: &str,
    body: &str,
    settings: UsdSettings,
) -> orr_cook::Result<(Archive, Vec<String>)> {
    let path = d.join("stage.usda");
    std::fs::write(&path, format!("{head}\n{body}")).unwrap();
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: "u".into(),
                source: Source::Usd { path, settings },
            }],
        )],
    };
    let mut cooked = orr_cook::cook(&manifest, &Default::default())?;
    let warnings = cooked.report.assets.iter().flat_map(|a| {
        let entries = a.entries.iter().flat_map(|e| &e.warnings);
        a.warnings.iter().chain(entries)
    });
    let warnings = warnings.cloned().collect();
    let archive = Archive::from_memory(cooked.memory.remove(0)).unwrap();
    Ok((archive, warnings))
}

/// Linear Rec.709 `c`, the space of a stage that states none, as the linear Rec.2020 of a cooked
/// material.
fn rec2020(c: [f32; 3]) -> [f32; 3] {
    orr_color::rec709_to_rec2020(c.map(f64::from))
        .as_vec3()
        .to_array()
}

/// A cooked material's linear Rec.2020 `c` in linear Rec.709, where a stage states it.
fn rec709(c: [f32; 3]) -> [f32; 3] {
    let m = orr_color::RgbPrimaries::REC2020.matrix_to(orr_color::RgbPrimaries::REC709);
    (m * orr_math::DVec3::from(c.map(f64::from)))
        .as_vec3()
        .to_array()
}

fn cook(name: &str, body: &str) -> Archive {
    cook_at(&dir(name), body, UsdSettings::default()).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn read(a: &Archive, b: &Blob) -> Vec<u8> {
    let mut v = vec![0; b.raw_len as usize];
    a.read(b, &mut v).unwrap();
    v
}

fn blob(a: &Archive, name: &str, i: usize) -> Vec<u8> {
    let e = a
        .find(AssetId::from_name(name))
        .unwrap_or_else(|| panic!("no entry {name}"));
    read(a, &a.blobs(e)[i])
}

fn has(a: &Archive, name: &str) -> bool {
    a.find(AssetId::from_name(name)).is_some()
}

/// Where model `model`'s mesh space stands in model space: its skeleton's origin. A model the
/// archive lacks has none.
fn model_origin(a: &Archive, model: &str) -> Vec3 {
    if !has(a, model) {
        return Vec3::ZERO;
    }
    let skeleton = ModelInfo::parse(&blob(a, model, 0))
        .unwrap()
        .header
        .skeleton;
    match a.find(skeleton) {
        Some(e) => SkeletonInfo::parse(&read(a, &a.blobs(e)[0]))
            .unwrap()
            .origin
            .as_vec3(),
        None => Vec3::ZERO,
    }
}

/// [`model_origin`] of the model of mesh entry `name`.
fn mesh_origin(a: &Archive, name: &str) -> Vec3 {
    model_origin(a, name.strip_suffix("/mesh").expect("a mesh entry"))
}

/// The skinning matrices of `sk` posed by `pose`, in model space as the mesh helpers give
/// vertices.
fn palette_of(sk: &SkeletonInfo, pose: &[Trs]) -> Vec<Affine3> {
    let n = sk.joint_count();
    let (mut model, mut palette) = (vec![Affine3::IDENTITY; n], vec![Affine3::IDENTITY; n]);
    sk.model_pose(pose, &mut model);
    sk.palette(&model, &mut palette);
    let to_model = Affine3::from_translation(sk.origin.as_vec3());
    let from_model = Affine3::from_translation(-sk.origin.as_vec3());
    palette.iter().map(|&p| to_model * p * from_model).collect()
}

/// Position in model space, normal and uv of every corner of a mesh entry.
fn corners(a: &Archive, name: &str) -> Vec<(Vec3, Vec3, [f32; 2])> {
    corners_of_set(a, name, 0)
}

/// [`corners`] with the uvs of set `set`.
fn corners_of_set(a: &Archive, name: &str, set: usize) -> Vec<(Vec3, Vec3, [f32; 2])> {
    let info = MeshInfo::parse(&blob(a, name, 0)).unwrap();
    let origin = mesh_origin(a, name);
    let mut out = Vec::new();
    for p in &info.pages {
        let mut page = vec![0; p.resident_len as usize];
        orr_pack::mesh::decode_page(&blob(a, name, p.blob as usize), &mut page).unwrap();
        let view = PageView::new(&page, &info.header).unwrap();
        for i in 0..view.cluster_count() {
            let c = view.cluster(i);
            for t in 0..u32::from(c.tri_count) {
                for v in view.triangle(&c, t).map(u32::from) {
                    out.push((
                        Vec3::from(view.position(&c, v)) + origin,
                        Vec3::from(view.normal(&c, v)),
                        view.uv(&c, v, set),
                    ));
                }
            }
        }
    }
    out
}

/// The instance pages, each with the models it places and where.
fn pages(a: &Archive) -> impl Iterator<Item = (InstancePageInfo, Vec<(AssetId, Affine3)>)> {
    let of_class = |e: &&orr_pack::Entry| e.class == Class::InstancePage as u16;
    a.entries().iter().filter(of_class).map(|e| {
        let blobs = a.blobs(e);
        let (head, body) = (read(a, &blobs[0]), read(a, &blobs[1]));
        let info = InstancePageInfo::parse(&head).unwrap();
        let (cell, records) = decode(&head, &body).unwrap();
        let records = records.into_iter().map(|(k, mut at)| {
            at.translation += Vec3::from(cell.map(|c| c as f32)) * 256.0;
            (info.prototypes[usize::from(k)].model, at)
        });
        let records = records.collect();
        (info, records)
    })
}

/// The transforms that place model `model`'s space, in scene space.
fn copies(a: &Archive, model: &str) -> Vec<Mat4> {
    let want = AssetId::from_name(model);
    let from_model = Mat4::from_translation(-model_origin(a, model));
    let placed = pages(a).flat_map(|(_, records)| records);
    placed
        .filter(|(m, _)| *m == want)
        .map(|(_, at)| Mat4::from(at) * from_model)
        .collect()
}

/// Sorted scene positions, rounded to millimeters, that the copies of `model` put its origin at.
fn origins(a: &Archive, model: &str) -> Vec<[i32; 3]> {
    let mut out: Vec<[i32; 3]> = copies(a, model)
        .iter()
        .map(|m| {
            let p = m.transform_point3(Vec3::ZERO);
            p.to_array().map(|x| (x * 1000.0).round() as i32)
        })
        .collect();
    out.sort_unstable();
    out
}

/// `xformOp.h`: "vec[0] = X, vec[1] = Y, vec[2] = Z. The A, B, C in the op name dictate the order
/// in which their corresponding elements are consumed". A `rotateABC` applies A first, so it is
/// the single-axis ops listed C, B, A.
#[test]
fn rotate_abc_reads_angles_by_axis_and_applies_them_in_name_order() {
    for order in ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"] {
        let triple = format!(
            r#"float3 xformOp:rotate{order} = (10, 20, 30)
    uniform token[] xformOpOrder = ["xformOp:rotate{order}"]"#
        );
        let angle = |a: char| 10.0 * ("XYZ".find(a).unwrap() + 1) as f32;
        let axes: Vec<char> = order.chars().rev().collect();
        let singles = format!(
            r#"float xformOp:rotate{a} = {x}
    float xformOp:rotate{b} = {y}
    float xformOp:rotate{c} = {z}
    uniform token[] xformOpOrder = ["xformOp:rotate{a}", "xformOp:rotate{b}", "xformOp:rotate{c}"]"#,
            a = axes[0],
            b = axes[1],
            c = axes[2],
            x = angle(axes[0]),
            y = angle(axes[1]),
            z = angle(axes[2]),
        );
        let got = cook_points(&format!("rotate-{order}"), &triple);
        let want = cook_points(&format!("rotate-{order}-singles"), &singles);
        for (g, w) in got.iter().zip(&want) {
            assert!(g.abs_diff_eq(*w, 1e-4), "{order}: {g} {w}");
        }
    }
}

/// Sorted points of a triangle under `ops`.
fn cook_points(name: &str, ops: &str) -> Vec<Vec3> {
    let a = cook(
        name,
        &format!(
            r#"def Xform "X"
{{
    {ops}
    def Mesh "M"
    {{
        {TRIANGLE}
    }}
}}"#
        ),
    );
    let mut p: Vec<Vec3> = corners(&a, "u/mesh").iter().map(|c| c.0).collect();
    p.sort_by(|a, b| a.to_array().partial_cmp(&b.to_array()).unwrap());
    p
}

/// `xformOp.h` lists the single-axis translate and scale ops; `xformable.h`: "Any entries in
/// xformOpOrder that do not correspond to valid attributes on the xformable prim are skipped".
/// The order puts the last op nearest the geometry, and `!invert!` inverts its op.
#[test]
fn xform_ops_compose_as_listed() {
    let rows: &[(&str, &str, [f32; 3])] = &[
        (
            "translate-x",
            r#"double xformOp:translateX = 2
    uniform token[] xformOpOrder = ["xformOp:translateX"]"#,
            [3.0, 0.0, 0.0],
        ),
        (
            "translate-y",
            r#"double xformOp:translateY = 2
    uniform token[] xformOpOrder = ["xformOp:translateY"]"#,
            [1.0, 2.0, 0.0],
        ),
        (
            "translate-z",
            r#"double xformOp:translateZ = 2
    uniform token[] xformOpOrder = ["xformOp:translateZ"]"#,
            [1.0, 0.0, 2.0],
        ),
        (
            "scale-x",
            r#"float xformOp:scaleX = 3
    uniform token[] xformOpOrder = ["xformOp:scaleX"]"#,
            [3.0, 0.0, 0.0],
        ),
        (
            "scale-y-keeps-x",
            r#"float xformOp:scaleY = 3
    uniform token[] xformOpOrder = ["xformOp:scaleY"]"#,
            [1.0, 0.0, 0.0],
        ),
        (
            "unvalued-op-skipped",
            r#"double3 xformOp:translate = (0, 0, 5)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX:gone"]"#,
            [1.0, 0.0, 5.0],
        ),
        (
            "pivot",
            r#"double3 xformOp:translate:pivot = (1, 0, 0)
    float xformOp:rotateZ = 90
    uniform token[] xformOpOrder = ["xformOp:translate:pivot", "xformOp:rotateZ", "!invert!xformOp:translate:pivot"]"#,
            [1.0, 0.0, 0.0],
        ),
        (
            "ops-before-reset-dropped",
            r#"double3 xformOp:translate = (9, 9, 9)
    float3 xformOp:scale:after = (2, 2, 2)
    uniform token[] xformOpOrder = ["xformOp:translate", "!resetXformStack!", "xformOp:scale:after"]"#,
            [2.0, 0.0, 0.0],
        ),
    ];
    for &(name, ops, want) in rows {
        let want = Vec3::from(want);
        let got = cook_points(&format!("op-{name}"), ops);
        assert!(
            got.iter().any(|p| p.abs_diff_eq(want, 1e-4)),
            "{name}: {want} not in {got:?}"
        );
    }
}

/// `mesh.h`: "If a polygonal mesh specifies neither normals nor primvars:normals, then it should
/// be treated and rendered as faceted". Storm's `_UseSmoothNormals` is false for `none` and
/// `bilinear`; the other schemes smooth their hulls.
#[test]
fn polygonal_meshes_without_normals_are_faceted() {
    for (scheme, faceted) in [("none", true), ("bilinear", true), ("catmullClark", false)] {
        let a = cook(
            &format!("faceted-{scheme}"),
            &format!(
                r#"def Mesh "M"
{{
    uniform token subdivisionScheme = "{scheme}"
    int[] faceVertexCounts = [3, 3]
    int[] faceVertexIndices = [0, 1, 2, 0, 3, 1]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
}}"#
            ),
        );
        let mesh = corners(&a, "u/mesh");
        let face = |n: Vec3| n.abs_diff_eq(Vec3::Z, 1e-2) || n.abs_diff_eq(Vec3::Y, 1e-2);
        assert_eq!(
            mesh.iter().all(|c| face(c.1)),
            faceted,
            "{scheme}: {mesh:?}"
        );
    }
}

/// `mesh.h` declares `interpolateBoundary`, `faceVaryingLinearInterpolation` and
/// `triangleSubdivisionRule` varying, so each reads at the time the stage is read: the cage that
/// samples them shares the rules of the one that states them, as every cage of a model must.
#[test]
fn varying_subdivision_rules_read_at_the_time_read() {
    let cage = |name: &str, rules: &str| {
        format!(
            r#"def Mesh "{name}"
{{
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    {rules}
}}"#
        )
    };
    let stated = r#"token interpolateBoundary = "edgeOnly"
    token faceVaryingLinearInterpolation = "all"
    token triangleSubdivisionRule = "smooth""#;
    let sampled = r#"token interpolateBoundary.timeSamples = { 1: "edgeOnly" }
    token faceVaryingLinearInterpolation.timeSamples = { 1: "all" }
    token triangleSubdivisionRule.timeSamples = { 1: "smooth" }"#;
    let body = format!("{}\n{}", cage("A", stated), cage("B", sampled));
    let settings = UsdSettings {
        subdivision: Subdivision::Cage,
        time: Some(1.0),
        ..Default::default()
    };
    let a = cook_at(&dir("sampled-subd-rules"), &body, settings);
    assert!(a.is_ok_and(|a| has(&a, "u/subd")));
}

/// Settings that cut subdivision surfaces to within 5 mm.
fn refined() -> UsdSettings {
    UsdSettings {
        subdivision: Subdivision::Refined,
        subdivision_error: 0.005,
        ..Default::default()
    }
}

fn cook_refined(d: &std::path::Path, body: &str) -> (Archive, Vec<String>) {
    cook_and_warn(d, HEAD, body, refined()).unwrap()
}

/// `mesh.h`: `catmullClark` is "The default, Catmull-Clark subdivision", and "Normals should not
/// be authored on a subdivision mesh, since subdivision algorithms define their own normals". The
/// surface of a cube with corners at 1 has a corner of the cube at $(9 v + 4 \sum e + \sum f) / 24$
/// over the points around it, 1/2 on each axis, and the middles of its faces farthest out, at
/// 68/81. Its uvs, which are its x and y at every point and join everywhere, stay so under a
/// `faceVaryingLinearInterpolation` of `none`: "No interpolation is linear".
#[test]
fn a_refined_cube_is_its_limit_surface_on_either_winding() {
    let points = Vec::from_fn(8, |i| {
        [0, 1, 2].map(|k| if i >> k & 1 == 1 { 1.0 } else { -1.0f32 })
    });
    let faces: [[u32; 4]; 6] = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    for orientation in ["rightHanded", "leftHanded"] {
        let turned = faces.map(|[a, b, c, d]| match orientation {
            "leftHanded" => [a, d, c, b],
            _ => [a, b, c, d],
        });
        let indices = format!("{:?}", turned.as_flattened());
        let body = format!(
            r#"def Mesh "Cube"
{{
    uniform token orientation = "{orientation}"
    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
    int[] faceVertexIndices = {indices}
    int[] holeIndices = [2]
    token faceVaryingLinearInterpolation = "none"
    point3f[] points = {}
    normal3f[] normals = [(0, 1, 0)] (
        interpolation = "constant"
    )
    texCoord2f[] primvars:st = {} (
        interpolation = "faceVarying"
    )
    int[] primvars:st:indices = {indices}
}}"#,
            usd_list(points.iter().copied()),
            usd_list(points.iter().map(|p| [p[0], p[1]])),
        );
        let (a, warnings) = cook_refined(&dir(&format!("refined-{orientation}")), &body);
        assert!(warnings.is_empty(), "{warnings:?}");
        assert!(!has(&a, "u/subd"));
        let corners = corners(&a, "u/mesh");
        let mut far = [0.0f32; 3];
        for (p, _, uv) in &corners {
            assert!(
                (uv[0] - p.x).abs() < 2e-3 && (uv[1] - (1.0 - p.y)).abs() < 2e-3,
                "{orientation}: uv {uv:?} at {p}"
            );
            far = std::array::from_fn(|k| far[k].max(p[k].abs()));
        }
        assert!(
            far.iter().all(|f| (f - 68.0 / 81.0).abs() < 1e-3),
            "{orientation}: reaches {far:?}"
        );
        for tri in corners.as_chunks::<3>().0 {
            let flat = (tri[1].0 - tri[0].0).cross(tri[2].0 - tri[0].0).normalize();
            assert!(
                tri.iter().all(|c| c.1.dot(flat) > 0.9),
                "{orientation}: {tri:?} faces {flat}"
            );
        }
        let middle = Vec3::NEG_Y * (68.0 / 81.0);
        let near = |to: Vec3| corners.iter().find(|c| c.0.distance(to) < 1e-3);
        assert!(near(middle).is_none(), "{orientation}: the hole is drawn");
        let corner = near(Vec3::splat(0.5)).expect("a corner of the cube");
        assert!(corner.1.dot(Vec3::ONE.normalize()) > 0.9999, "{corner:?}");
    }
}

/// The error is a length in the scene, whatever scales the mesh there, and a collider keeps to it
/// where it is allowed none of its own.
#[test]
fn a_refined_mesh_is_as_fine_as_its_size_in_the_scene_asks() {
    let triangles = |name: &str, unit: f32, size: f32, scale: f32, instanced: bool| {
        let points = Vec::from_fn(4, |i| {
            [(i & 1) as f32, (i >> 1) as f32, (i % 3).min(1) as f32].map(|x| x * size)
        });
        let scales = format!("({scale}, {scale}, {scale})");
        let place = match instanced {
            true => String::new(),
            false => format!(
                r#"float3 xformOp:scale = {scales}
    uniform token[] xformOpOrder = ["xformOp:scale"]"#
            ),
        };
        let sheet = format!(
            r#"def Mesh "Sheet" (
    prepend apiSchemas = ["PhysicsCollisionAPI"]
)
{{
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 3, 2]
    token interpolateBoundary = "edgeOnly"
    point3f[] points = {}
    {place}
}}"#,
            usd_list(points.into_iter())
        );
        let (body, mesh) = match instanced {
            false => (sheet, "u/mesh".into()),
            true => (
                format!(
                    r#"def PointInstancer "I"
{{
    rel prototypes = [</I/Sheet>]
    int[] protoIndices = [0, 0]
    point3f[] positions = [(0, 0, 0), (9, 0, 0)]
    float3[] scales = [(1, 1, 1), {scales}]
{sheet}
}}"#
                ),
                ModelName::source("Sheet").mesh("u"),
            ),
        };
        let head = HEAD.replace("metersPerUnit = 1", &format!("metersPerUnit = {unit}"));
        let settings = UsdSettings {
            physics: PhysicsSettings {
                error: 0.0,
                ..Default::default()
            },
            ..refined()
        };
        let (a, _) = simulated_with(&format!("refined-scale-{name}"), &head, &body, settings);
        let collided = collided(&a, &physics_of(&a, "u").shapes[0]);
        let drawn = corners(&a, &mesh).len() / 3;
        assert_eq!(collided, drawn, "{name}");
        drawn
    };
    let large = triangles("points", 1.0, 8.0, 1.0, false);
    assert_eq!(large, triangles("xform", 1.0, 1.0, 8.0, false));
    assert_eq!(large, triangles("unit", 0.5, 2.0, 8.0, false));
    assert_eq!(large, triangles("instance", 1.0, 1.0, 8.0, true));
    assert!(large > triangles("small", 1.0, 1.0, 1.0, false));
}

/// `schemas.dox`: skinning takes `jointIndices` and `jointWeights` per point, "vertex" primvars,
/// and `primvar.h` gives those "the same basis functions as the surface". Weights that rise with x
/// over the points of a bent strip then rise with x over its surface.
#[test]
fn a_refined_meshs_skin_follows_the_surface() {
    let points: [[f32; 3]; 8] =
        std::array::from_fn(|i| [(i / 2) as f32, [0.0, 1.0, 1.0, 0.0][i / 2], (i % 2) as f32]);
    let weights = usd_list(points.iter().map(|p| [1.0 - p[0] / 3.0, p[0] / 3.0]));
    let weights = weights.replace("), (", ", ").replace(['(', ')'], "");
    let strip = format!(
        r#"uniform token subdivisionScheme = "catmullClark"
        int[] faceVertexCounts = [4, 4, 4]
        int[] faceVertexIndices = [0, 1, 3, 2, 2, 3, 5, 4, 4, 5, 7, 6]
        point3f[] points = {}"#,
        usd_list(points.iter().copied())
    );
    let influences = format!(
        r#"int[] primvars:skel:jointIndices = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1] (
            elementSize = 2
            interpolation = "vertex"
        )
        float[] primvars:skel:jointWeights = {weights} (
            elementSize = 2
            interpolation = "vertex"
        )"#
    );
    let body = skinned("", "")
        .replace(TRIANGLE, &strip)
        .replace(INFLUENCES, &influences);
    let (a, warnings) = cook_refined(&dir("refined-skin"), &body);
    assert!(warnings.is_empty(), "{warnings:?}");
    let name = ModelName::source("Hero").mesh("u");
    let (skin, corners) = (skin_of(&a, &name), corners(&a, &name));
    assert!(corners.len() > 3 * 6, "it is not refined");
    for ((joints, weights), (p, ..)) in skin.iter().zip(&corners) {
        let arm: f32 = (0..4).filter(|&k| joints[k] == 1).map(|k| weights[k]).sum();
        assert!((arm - p.x / 3.0).abs() < 2e-3, "{arm} at {p}");
    }
}

/// `schemas.dox`: a skinned point goes through each joint's `inverse(bind) * jointSkelTransform`,
/// from the skeleton's animation, or else its rest pose. A mesh that the pose makes larger is cut
/// for the size it has there.
#[test]
fn a_refined_mesh_is_as_fine_as_its_pose_asks() {
    const ONE: &str = "((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))";
    let triangles = |name: &str, size: f32, rest: f32, scales: Option<f32>| {
        let sheet = format!(
            r#"int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 3, 2]
        token interpolateBoundary = "edgeOnly"
        point3f[] points = {}"#,
            usd_list(
                [[0.0; 3], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0; 3]]
                    .map(|p| p.map(|x| x * size))
                    .into_iter()
            )
        );
        let arm =
            format!("(({rest}, 0, 0, 0), (0, {rest}, 0, 0), (0, 0, {rest}, 0), (0, 0, 0, 1))");
        let pose = format!("uniform matrix4d[] restTransforms = [{ONE}, {arm}]\n    }}");
        let rig = RIG.strip_suffix('}').unwrap().to_owned() + &pose;
        let animation = scales.map(|s| {
            format!(
                r#"def SkelAnimation "Anim"
    {{
        uniform token[] joints = ["Root/Arm"]
        {TRANSLATIONS}
        {ROTATIONS}
        half3[] scales = [({s}, {s}, {s})]
    }}"#
            )
        });
        let bind = match scales {
            Some(_) => "rel skel:animationSource = </Hero/Anim>",
            None => "",
        };
        let body = skinned(bind, &animation.unwrap_or_default())
            .replace(RIG, &rig)
            .replace(TRIANGLE, &sheet);
        let (a, _) = cook_refined(&dir(&format!("refined-pose-{name}")), &body);
        corners(&a, &ModelName::source("Hero").mesh("u")).len() / 3
    };
    let large = triangles("points", 8.0, 1.0, None);
    assert!(large > triangles("small", 1.0, 1.0, None));
    assert_eq!(large, triangles("rest", 1.0, 8.0, None));
    assert_eq!(large, triangles("animation", 1.0, 1.0, Some(8.0)));
    assert_eq!(large, triangles("over-rest", 1.0, 0.5, Some(8.0)));
}

/// `mesh.h`: "none" of `interpolateBoundary` makes every face at the boundary a hole, which can
/// leave a mesh no surface; a mesh may also have no faces. Neither keeps the rest of the stage from
/// cooking, as a point that is no number does.
#[test]
fn a_mesh_without_a_surface_adds_nothing() {
    let quad = r#"int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 3, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]"#;
    let holes = format!("{quad}\n        token interpolateBoundary = \"none\"");
    let body = |empty: &str| {
        let hero = skinned("", "").replace(TRIANGLE, &holes);
        format!("{hero}\ndef Mesh \"Quad\"\n{{\n{quad}\n}}\ndef Mesh \"M\"\n{{\n{empty}\n}}")
    };
    let (a, _) = cook_refined(&dir("refined-empty"), &body("point3f[] points = []"));
    assert!(!corners(&a, "u/mesh").is_empty());
    let nan = quad.replace("(1, 1, 0)", "(1, nan, 0)");
    let e = cook_at(&dir("refined-nan"), &body(&nan), refined());
    let e = e.err().unwrap().to_string();
    assert!(e.contains("/M: point 3 is not finite"), "{e}");
}

/// `schema.usda`, `subdivisionScheme`: "Loop subdivision; preferred for purely triangular meshes".
/// Loop's rule leaves a tip of an octahedron, whose other neighbors cancel out, at
/// $1/(1 + 32\beta/3)$ of the way from its center, $\beta$ being
/// $(5/8 - (3/8 + \cos(\pi/2)/4)^2)/4$. The renderer's own cut has no such rule.
#[test]
fn a_loop_surface_cooks_as_triangles_alone() {
    let body = r#"def Mesh "M"
{
    uniform token subdivisionScheme = "loop"
    int[] faceVertexCounts = [3, 3, 3, 3, 3, 3, 3, 3]
    int[] faceVertexIndices = [0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5]
    point3f[] points = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
}"#;
    let (a, warnings) = cook_refined(&dir("scheme-loop"), body);
    assert!(warnings.is_empty(), "{warnings:?}");
    let beta = (5.0 / 8.0 - 9.0 / 64.0) / 4.0;
    let tip = 1.0 / (1.0 + 32.0 * beta / 3.0);
    let far = corners(&a, "u/mesh").into_iter().map(|c| c.0.length());
    let far = far.fold(0.0, f32::max);
    assert!((far - tip).abs() < 1e-3, "{far}, not {tip}");

    let settings = UsdSettings {
        subdivision: Subdivision::Cage,
        ..Default::default()
    };
    let e = cook_at(&dir("scheme-loop-cage"), body, settings);
    let e = e.err().unwrap().to_string();
    let says = "/M: subdivision scheme loop; subdivision cages cook as Catmull-Clark";
    assert!(e.contains(says), "{e}");
}

/// `primvar.h`: "Return the Primvar's interpolation, which is UsdGeomTokens->constant if
/// unauthored". `pointBased.h`: the plain `normals` attribute falls back to `vertex`.
#[test]
fn unauthored_interpolation_is_constant_for_primvars_and_vertex_for_normals() {
    let a = cook(
        "interpolation-primvar",
        &format!(
            r#"def Mesh "M"
{{
    {TRIANGLE}
    texCoord2f[] primvars:st = [(0.25, 0.75), (0.5, 0.5), (0.75, 0.25)]
    normal3f[] primvars:normals = [(0, 1, 0), (1, 0, 0), (0, 0, 1)]
}}"#
        ),
    );
    for c in corners(&a, "u/mesh") {
        assert_eq!(c.2, [0.25, 0.25], "st reads its first element, t flipped");
        assert!(c.1.abs_diff_eq(Vec3::Y, 1e-2), "{}", c.1);
    }
    let a = cook(
        "interpolation-normals",
        &format!(
            r#"def Mesh "M"
{{
    {TRIANGLE}
    normal3f[] normals = [(0, 1, 0), (1, 0, 0), (0, 0, 1)]
}}"#
        ),
    );
    let by_point = [
        (Vec3::ZERO, Vec3::Y),
        (Vec3::X, Vec3::X),
        (Vec3::Y, Vec3::Z),
    ];
    for c in corners(&a, "u/mesh") {
        let (_, n) = by_point.iter().find(|p| p.0 == c.0).unwrap();
        assert!(c.1.abs_diff_eq(*n, 1e-2), "{}", c.1);
    }

    // A primvar of no values holds nothing, whatever it would have applied to.
    let a = cook(
        "interpolation-empty",
        &format!(
            r#"def Mesh "M"
{{
    {TRIANGLE}
    texCoord2f[] primvars:st = []
    normal3f[] primvars:normals = []
    normal3f[] normals = [(0, 1, 0), (0, 1, 0), (0, 1, 0)]
}}"#
        ),
    );
    assert!(
        corners(&a, "u/mesh")
            .iter()
            .all(|c| c.1.abs_diff_eq(Vec3::Y, 1e-2))
    );
}

/// A `PointInstancer` at the given attributes, its prototype a triangle child `Protos/P`.
fn instancer(attributes: &str) -> String {
    format!(
        r#"def PointInstancer "I"
{{
    rel prototypes = [</I/Protos/P>]
    {attributes}
    def Scope "Protos"
    {{
        def Mesh "P"
        {{
            {TRIANGLE}
        }}
    }}
}}"#
    )
}

/// A prototype goes by its path where a selected prim has its name, and a bilinear mesh, whose
/// surface is its faces, needs no cage.
#[test]
fn a_prototype_gives_way_to_a_selected_model_of_its_name() {
    let body = format!(
        r#"def Mesh "P"
{{
    uniform token subdivisionScheme = "bilinear"
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
}}

{}"#,
        instancer("int[] protoIndices = [0]\n point3f[] positions = [(0, 0, 0)]")
    );
    let settings = UsdSettings {
        models: vec![NodeSelect { node: "P".into() }],
        subdivision: Subdivision::Cage,
        ..Default::default()
    };
    let a = cook_at(&dir("prototype-name"), &body, settings).unwrap();
    let by_path = ModelName::source("/I/Protos/P");
    assert!(has(&a, &ModelName::source("P").mesh("u")) && has(&a, &by_path.mesh("u")));
}

/// `xformable.h`: `!resetXformStack!` makes a prim "not inherit the parent transformation", so a
/// child of a selected model stands in the world whatever frames the model.
#[test]
fn a_reset_prim_stands_in_the_world_under_a_framed_model() {
    let body = format!(
        r#"def Xform "Frame"
{{
    double3 xformOp:translate = (10, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Mesh "Child"
    {{
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["!resetXformStack!", "xformOp:translate"]
        {TRIANGLE}
    }}
}}"#
    );
    let settings = UsdSettings {
        models: vec![NodeSelect {
            node: "Frame".into(),
        }],
        ..Default::default()
    };
    let a = cook_at(&dir("reset-under-frame"), &body, settings).unwrap();
    // In the frame's space, which stands at 10.
    let lowest = corners(&a, &ModelName::source("Frame").mesh("u"))
        .iter()
        .map(|c| c.0.x)
        .fold(f32::MAX, f32::min);
    assert!((lowest + 9.0).abs() < 1e-3, "{lowest}");
}

/// PI, below: where a copy at the origin turns +x, by each row's orientation attributes.
#[test]
fn orientationsf_wins_unless_its_first_value_is_empty() {
    let turned = "(0.70710678, 0, 0.70710678, 0)";
    let flat = "(1, 0, 0, 0)";
    let start = "int[] protoIndices = [0]\n    point3f[] positions = [(0, 0, 0)]";
    let rows = [
        // PI: "orientationsf will be preferred over orientations if both are authored".
        (
            "both",
            format!("quath[] orientations = [{flat}]\n    quatf[] orientationsf = [{turned}]"),
            Vec3::NEG_Z,
        ),
        // PI: only "if the earliest time sample ... of orientationsf is not empty".
        (
            "empty",
            format!("quath[] orientations = [{turned}]\n    quatf[] orientationsf = []"),
            Vec3::NEG_Z,
        ),
        (
            "empty-first-sample",
            format!(
                "quath[] orientations = [{turned}]
    quatf[] orientationsf.timeSamples = {{ 0: [], 5: [{flat}] }}"
            ),
            Vec3::NEG_Z,
        ),
        (
            "only-f",
            format!("quatf[] orientationsf = [{turned}]"),
            Vec3::NEG_Z,
        ),
    ];
    for (name, attrs, want) in rows {
        let a = cook(
            &format!("orient-{name}"),
            &instancer(&format!("{start}\n    {attrs}")),
        );
        let m = copies(&a, &ModelName::source("P").entry("u"))[0];
        let got = m.transform_vector3(Vec3::X);
        assert!(got.abs_diff_eq(want, 2e-2), "{name}: {got}");
    }
}

/// PI: "Both pruning features' lists of ID's are combined to produce the mask", the ids being
/// `ids` where authored and the index otherwise.
#[test]
fn inactive_and_invisible_ids_both_mask() {
    let positions = "int[] protoIndices = [0, 0, 0]
    point3f[] positions = [(1, 0, 0), (2, 0, 0), (3, 0, 0)]";
    for (name, meta, attrs, want) in [
        ("inactive", "inactiveIds = [ 0 ]", "", vec![2000, 3000]),
        (
            "prepend",
            "prepend inactiveIds = [ 0 ]",
            "",
            vec![2000, 3000],
        ),
        (
            "union",
            "inactiveIds = [ 0 ]",
            "int64[] invisibleIds = [2]",
            vec![2000],
        ),
        (
            "by-ids",
            "inactiveIds = [ 7 ]",
            "int64[] ids = [5, 6, 7]\n    int64[] invisibleIds = [5]",
            vec![2000],
        ),
    ] {
        let body = instancer(&format!("{positions}\n    {attrs}")).replace(
            r#"def PointInstancer "I""#,
            &format!("def PointInstancer \"I\" (\n    {meta}\n)"),
        );
        let a = cook(&format!("mask-{name}"), &body);
        let got: Vec<i32> = origins(&a, &ModelName::source("P").entry("u"))
            .iter()
            .map(|o| o[0])
            .collect();
        assert_eq!(got, want, "{name}");
    }
}

/// PI: "If instance transforms are requested at a time between samples and either of the
/// velocity attributes is authored, then we will not attempt to interpolate samples of positions
/// or orientations". `overview.dox`: velocities that don't line up with positions fall back to
/// standard position computation logic. Ten time codes make a second.
#[test]
fn velocities_extrapolate_from_the_lower_sample_where_they_line_up() {
    let samples = "int[] protoIndices = [0]
    point3f[] positions.timeSamples = { 0: [(0, 0, 0)], 10: [(10, 0, 0)] }";
    let at = |time: f64| UsdSettings {
        time: Some(time),
        ..UsdSettings::default()
    };
    for (name, attrs, time, want) in [
        (
            "aligned",
            "vector3f[] velocities.timeSamples = { 0: [(2, 0, 0)], 10: [(2, 0, 0)] }",
            5.0,
            [1000, 0, 0],
        ),
        (
            "accelerated",
            "vector3f[] velocities.timeSamples = { 0: [(2, 0, 0)], 10: [(2, 0, 0)] }
    vector3f[] accelerations.timeSamples = { 0: [(0, 8, 0)], 10: [(0, 8, 0)] }",
            5.0,
            [1000, 1000, 0],
        ),
        (
            "on-a-sample",
            "vector3f[] velocities.timeSamples = { 0: [(2, 0, 0)], 10: [(2, 0, 0)] }",
            10.0,
            [10000, 0, 0],
        ),
        (
            "misaligned",
            "vector3f[] velocities.timeSamples = { 2: [(2, 0, 0)], 10: [(2, 0, 0)] }",
            5.0,
            [5000, 0, 0],
        ),
        ("unauthored", "", 5.0, [5000, 0, 0]),
    ] {
        let a = cook_at(
            &dir(&format!("velocity-{name}")),
            &instancer(&format!("{samples}\n    {attrs}")),
            at(time),
        )
        .unwrap();
        assert_eq!(
            origins(&a, &ModelName::source("P").entry("u")),
            [want],
            "{name}"
        );
    }

    // `samplingUtils.cpp` `UsdGeom_GetScales`: "we lock the scale to the last authored value
    // without performing any interpolation", and with a rate nothing interpolates.
    let a = cook_at(
        &dir("velocity-scales"),
        &instancer(&format!(
            "{samples}
    vector3f[] velocities.timeSamples = {{ 0: [(2, 0, 0)], 10: [(2, 0, 0)] }}
    float3[] scales.timeSamples = {{ 0: [(1, 1, 1)], 10: [(2, 2, 2)] }}"
        )),
        at(5.0),
    )
    .unwrap();
    let scale = copies(&a, &ModelName::source("P").entry("u"))[0]
        .transform_vector3(Vec3::X)
        .length();
    assert!((scale - 1.0).abs() < 1e-3, "{scale}");

    // Angular velocities turn the lower sample's orientation, in degrees per second, after it.
    let a = cook_at(
        &dir("velocity-angular"),
        &instancer(
            "int[] protoIndices = [0]
    point3f[] positions = [(0, 0, 0)]
    quath[] orientations.timeSamples = { 0: [(1, 0, 0, 0)], 10: [(0, 0, 1, 0)] }
    vector3f[] angularVelocities.timeSamples = { 0: [(0, 180, 0)], 10: [(0, 180, 0)] }",
        ),
        at(5.0),
    )
    .unwrap();
    let got = copies(&a, &ModelName::source("P").entry("u"))[0].transform_vector3(Vec3::X);
    assert!(got.abs_diff_eq(Vec3::NEG_Z, 2e-2), "{got}");
}

/// PI: "We do not ... provide a specific mechanism for identifying prototypes as geometry that
/// should not be drawn ... in their own, local spaces"; only the instancer prunes traversal.
#[test]
fn a_prototype_outside_the_instancer_also_draws_where_it_stands() {
    let a = cook(
        "proto-in-place",
        &format!(
            r#"def Mesh "P"
{{
    {TRIANGLE}
}}

def PointInstancer "I"
{{
    rel prototypes = [</P>]
    int[] protoIndices = [0]
    point3f[] positions = [(0, 5, 0)]
}}"#
        ),
    );
    assert_eq!(
        origins(&a, &ModelName::source("P").entry("u")),
        [[0, 5000, 0]]
    );
    assert_eq!(corners(&a, "u/mesh").len(), 3);
    assert_eq!(corners(&a, &ModelName::source("P").mesh("u")).len(), 3);
}

/// PI: place prototypes "under a prim that is a "class" or "over". "class" is recommended": they
/// aren't drawn in place, but instance.
#[test]
fn prototypes_under_a_class_or_over_cook_only_as_copies() {
    for specifier in ["class", "over"] {
        let a = cook(
            &format!("proto-{specifier}"),
            &format!(
                r#"{specifier} "Protos"
{{
    def Mesh "P"
    {{
        {TRIANGLE}
    }}
}}

def PointInstancer "I"
{{
    rel prototypes = [</Protos/P>]
    int[] protoIndices = [0]
    point3f[] positions = [(0, 5, 0)]
}}"#
            ),
        );
        assert_eq!(
            origins(&a, &ModelName::source("P").entry("u")),
            [[0, 5000, 0]],
            "{specifier}"
        );
        assert!(!has(&a, "u/mesh"), "{specifier} draws in place");
    }
}

/// PI step 1: "Apply (most locally) the authored local to parent transformation for
/// prototypes[protoIndices[i]]". `pointInstancer.cpp` takes `GetLocalTransformation` and ignores
/// its reset flag, and Hydra 2.0's `piPrototypeSceneIndex` keeps the local matrix too; the legacy
/// `UsdImagingDelegate` adapter differs, working from the prim's world transform.
#[test]
fn a_prototype_root_that_resets_the_stack_keeps_only_its_local_transform() {
    let a = cook(
        "proto-reset",
        &format!(
            r#"def Xform "Parent"
{{
    double3 xformOp:translate = (10, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def PointInstancer "I"
    {{
        rel prototypes = [</Parent/I/P>]
        int[] protoIndices = [0]
        point3f[] positions = [(1, 0, 0)]

        def Mesh "P"
        {{
            double3 xformOp:translate = (1, 0, 0)
            uniform token[] xformOpOrder = ["!resetXformStack!", "xformOp:translate"]
            {TRIANGLE}
        }}
    }}
}}"#
        ),
    );
    let m = copies(&a, &ModelName::source("P").entry("u"))[0];
    let got: Vec<Vec3> = corners(&a, &ModelName::source("P").mesh("u"))
        .iter()
        .map(|c| m.transform_point3(c.0))
        .collect();
    // The instancer at 10, its copy at 1, the root's own 1.
    assert!(
        got.iter()
            .any(|p| p.abs_diff_eq(Vec3::new(12.0, 0.0, 0.0), 1e-3)),
        "{got:?}"
    );
}

/// PI: "Any prim in the scenegraph can be targeted as a prototype";
/// `pointInstancerAdapter.cpp` handles "another nested PointInstancer".
#[test]
fn nested_instancers_multiply_their_copies() {
    let a = cook(
        "proto-nested",
        &format!(
            r#"def PointInstancer "Outer"
{{
    rel prototypes = [</Outer/Inner>]
    int[] protoIndices = [0, 0]
    point3f[] positions = [(100, 0, 0), (200, 0, 0)]

    def PointInstancer "Inner"
    {{
        rel prototypes = [</Outer/Inner/P>]
        int[] protoIndices = [0, 0]
        point3f[] positions = [(0, 1, 0), (0, 2, 0)]

        def Mesh "P"
        {{
            {TRIANGLE}
        }}
    }}
}}"#
        ),
    );
    assert_eq!(
        origins(&a, &ModelName::source("P").entry("u")),
        [
            [100000, 1000, 0],
            [100000, 2000, 0],
            [200000, 1000, 0],
            [200000, 2000, 0]
        ]
    );
}

/// A prototype's own subtree decides what it draws, whatever is above it; one with nothing to
/// draw places nothing.
#[test]
fn prototypes_draw_by_their_own_subtree() {
    let a = cook(
        "proto-hidden-scope",
        &format!(
            r#"def Xform "Protos"
{{
    token visibility = "invisible"

    def Mesh "P"
    {{
        {TRIANGLE}
    }}
    def Xform "Empty"
    {{
    }}
}}

def PointInstancer "I"
{{
    rel prototypes = [</Protos/P>, </Protos/Empty>]
    int[] protoIndices = [0, 1]
    point3f[] positions = [(0, 5, 0), (0, 6, 0)]
}}"#
        ),
    );
    assert_eq!(
        origins(&a, &ModelName::source("P").entry("u")),
        [[0, 5000, 0]]
    );
    assert!(copies(&a, &ModelName::source("Empty").entry("u")).is_empty());
}

/// `overview.dox`: "A prim that is Imageable with an authored opinion about its purpose will
/// always have the same effective purpose as its authored value"; a non-Imageable prim's opinion
/// is ignored, and what isn't authored comes from the closest Imageable ancestor. VisibilityAPI
/// `renderVisibility` "controls visibility for geometry with purpose "render"".
#[test]
fn purpose_is_the_nearest_opinion_on_an_imageable_prim() {
    let mesh = |purpose: &str| format!("def Mesh \"M\" {{\n{TRIANGLE}\n{purpose}\n}}");
    let rows = [
        (
            "render-under-guide",
            format!(
                "def Xform \"A\" {{\n token purpose = \"guide\"\n{}\n}}",
                mesh("uniform token purpose = \"render\"")
            ),
            true,
        ),
        (
            "typeless-parent",
            format!("def \"A\" {{\n token purpose = \"proxy\"\n{}\n}}", mesh("")),
            true,
        ),
        (
            "through-typeless",
            format!(
                "def Xform \"A\" {{\n token purpose = \"guide\"\n def \"B\" {{\n{}\n}}\n}}",
                mesh("")
            ),
            false,
        ),
        (
            "typeless-render-under-guide",
            format!(
                "def Xform \"A\" {{\n token purpose = \"guide\"\n def \"B\" {{\n token purpose = \"render\"\n{}\n}}\n}}",
                mesh("")
            ),
            false,
        ),
        (
            "render-visibility",
            format!(
                "def Xform \"A\" (\n prepend apiSchemas = [\"VisibilityAPI\"]\n)\n{{\n uniform token renderVisibility = \"invisible\"\n{}\n}}",
                mesh("uniform token purpose = \"render\"")
            ),
            false,
        ),
        (
            "render-visibility-default-purpose",
            format!(
                "def Xform \"A\" (\n prepend apiSchemas = [\"VisibilityAPI\"]\n)\n{{\n uniform token renderVisibility = \"invisible\"\n{}\n}}",
                mesh("")
            ),
            true,
        ),
    ];
    for (name, body, drawn) in rows {
        // Something else draws, so that a stage with its mesh hidden still cooks.
        let body = format!("{body}\ndef Mesh \"Other\" {{\n{TRIANGLE}\n}}");
        let a = cook(&format!("purpose-{name}"), &body);
        let want = if drawn { 6 } else { 3 };
        assert_eq!(corners(&a, "u/mesh").len(), want, "{name}");
    }
}

/// Joints `Root` and `Root/Arm`, the arm bound at y = 1.
const RIG: &str = r#"def Skeleton "Rig"
    {
        uniform token[] joints = ["Root", "Root/Arm"]
        uniform matrix4d[] bindTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 0, 1))]
    }"#;

const INFLUENCES: &str = r#"int[] primvars:skel:jointIndices = [1] (
            elementSize = 1
            interpolation = "constant"
        )
        float[] primvars:skel:jointWeights = [1] (
            elementSize = 1
            interpolation = "constant"
        )"#;

/// The joints and weights of each triangle corner of `name`.
fn skin_of(a: &Archive, name: &str) -> Vec<([u8; 4], [f32; 4])> {
    let info = MeshInfo::parse(&blob(a, name, 0)).unwrap();
    let mut out = Vec::new();
    for p in &info.pages {
        let mut page = vec![0; p.resident_len as usize];
        orr_pack::mesh::decode_page(&blob(a, name, p.blob as usize), &mut page).unwrap();
        let view = PageView::new(&page, &info.header).unwrap();
        for i in 0..view.cluster_count() {
            let c = view.cluster(i);
            for t in 0..u32::from(c.tri_count) {
                for v in view.triangle(&c, t).map(u32::from) {
                    let (j, w) = (view.joints(&c, v).unwrap(), view.weights(&c, v).unwrap());
                    let codes: u32 = w.iter().map(|w| (w * 65535.0).round() as u32).sum();
                    assert_eq!(codes, 65535, "weights {w:?}");
                    out.push((j, w));
                }
            }
        }
    }
    out
}

/// The joint each triangle corner of `name` binds, by its largest weight.
fn joints_of(a: &Archive, name: &str) -> Vec<u8> {
    let most = |(j, w): ([u8; 4], [f32; 4])| {
        let k = (0..4).max_by(|&a, &b| w[a].total_cmp(&w[b])).unwrap();
        j[k]
    };
    skin_of(a, name).into_iter().map(most).collect()
}

/// `bindingAPI.h`: `skel:joints` "If undefined on a primitive, the primitive inherits the value of
/// the nearest ancestor prim"; `geomBindTransform` "may be authored on the ancestor, to "inherit"
/// down to all the leaf gprims". `cacheImpl.cpp` carries the joint influences down the same way,
/// from prims with `SkelBindingAPI`.
#[test]
fn skinning_properties_inherit_from_binding_ancestors() {
    let group = |api: &str, attributes: &str, mesh: &str| {
        format!(
            r#"def SkelRoot "Hero"
{{
    {RIG}

    def Xform "Group" (
        {api}
    )
    {{
        {attributes}

        def Mesh "Body" (
            prepend apiSchemas = ["SkelBindingAPI"]
        )
        {{
            {TRIANGLE}
            rel skel:skeleton = </Hero/Rig>
            {mesh}
        }}
    }}
}}"#
        )
    };
    let api = "prepend apiSchemas = [\"SkelBindingAPI\"]";

    // Index 1 of the parent's list is the skeleton's joint 0.
    let a = cook(
        "skel-joints",
        &group(
            api,
            r#"uniform token[] skel:joints = ["Root/Arm", "Root"]"#,
            INFLUENCES,
        ),
    );
    assert!(
        joints_of(&a, &ModelName::source("Hero").mesh("u"))
            .iter()
            .all(|&j| j == 0)
    );

    let a = cook(
        "skel-geom-bind",
        &group(
            api,
            "matrix4d primvars:skel:geomBindTransform = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (7, 0, 0, 1))",
            INFLUENCES,
        ),
    );
    assert!(
        corners(&a, &ModelName::source("Hero").mesh("u"))
            .iter()
            .any(|c| c.0.abs_diff_eq(Vec3::new(8.0, 0.0, 0.0), 1e-3))
    );

    let a = cook("skel-influences", &group(api, INFLUENCES, ""));
    assert!(
        has(&a, &ModelName::source("Hero").skeleton("u")),
        "the mesh cooks skinned"
    );
    assert!(
        joints_of(&a, &ModelName::source("Hero").mesh("u"))
            .iter()
            .all(|&j| j == 1)
    );

    // Without the schema the parent's attributes are not bindings.
    let a = cook(
        "skel-joints-no-api",
        &group(
            "",
            r#"uniform token[] skel:joints = ["Root/Arm", "Root"]"#,
            INFLUENCES,
        ),
    );
    assert!(
        joints_of(&a, &ModelName::source("Hero").mesh("u"))
            .iter()
            .all(|&j| j == 1)
    );
}

/// A skinned triangle under `SkelRoot` `Hero` at `root`, with `prims` beside the skeleton.
fn skinned(root: &str, prims: &str) -> String {
    format!(
        r#"def SkelRoot "Hero" (
    prepend apiSchemas = ["SkelBindingAPI"]
)
{{
    {root}
    {RIG}
    {prims}

    def Mesh "Body" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {{
        {TRIANGLE}
        rel skel:skeleton = </Hero/Rig>
        {INFLUENCES}
    }}
}}"#
    )
}

const TRANSLATIONS: &str =
    "float3[] translations.timeSamples = { 0: [(0, 0, 0)], 10: [(1, 0, 0)] }";
const ROTATIONS: &str = "quatf[] rotations = [(1, 0, 0, 0)]";
const SCALES: &str = "half3[] scales = [(1, 1, 1)]";

/// `primvar.h`: unauthored interpolation is constant, so one element binds every point.
#[test]
fn joint_influences_without_interpolation_are_constant() {
    let a = cook(
        "skel-unauthored-interpolation",
        &skinned("", "").replace("interpolation = \"constant\"", ""),
    );
    let joints = joints_of(&a, &ModelName::source("Hero").mesh("u"));
    assert_eq!(joints, [1, 1, 1]);

    // Constant influences of a run per point hold more than one run: `ComputeJointInfluences`
    // gives none, and the mesh cooks static.
    let a = cook(
        "skel-unauthored-interpolation-per-point",
        &skinned("", "")
            .replace("interpolation = \"constant\"", "")
            .replace("= [1] (", "= [1, 1, 1] ("),
    );
    assert!(!has(&a, &ModelName::source("Hero").skeleton("u")));
    assert!(has(&a, "u/mesh"));
}

/// `schemas.dox`: "An animation source is only valid if its translation, rotation, and scale
/// components are all authored, storing arrays size to the same size as the authored joints
/// array."
#[test]
fn an_animation_needs_all_three_components_at_the_joint_count() {
    let wave = |attrs: &str| {
        format!("def SkelAnimation \"Wave\" {{\n uniform token[] joints = [\"Root\"]\n {attrs}\n}}")
    };
    for (name, attrs, clip) in [
        (
            "whole",
            format!("{TRANSLATIONS}\n{ROTATIONS}\n{SCALES}"),
            true,
        ),
        ("no-scales", format!("{TRANSLATIONS}\n{ROTATIONS}"), false),
        ("no-rotations", format!("{TRANSLATIONS}\n{SCALES}"), false),
        (
            "blocked",
            format!("{TRANSLATIONS}\n{ROTATIONS}\nhalf3[] scales = None"),
            false,
        ),
        (
            "short",
            format!("{TRANSLATIONS}\n{ROTATIONS}\nhalf3[] scales = []"),
            false,
        ),
    ] {
        let a = cook(&format!("anim-{name}"), &skinned("", &wave(&attrs)));
        assert_eq!(
            has(&a, &ModelName::source("Hero").clip("u", "Wave")),
            clip,
            "{name}"
        );
    }
}

/// `schemas.dox`: "When a skel:animationSource property is defined, it is "inherited" down
/// namespace, onto any Skeleton primitive beneath it", and a skeleton animates "according to
/// whichever inherited skel:animationSource is defined at the location at which the skel:skeleton
/// is bound". An animation outside the `SkelRoot` shows that the binding was followed.
#[test]
fn an_animation_source_inherits_down_to_the_binding_site() {
    let outside = format!(
        "def SkelAnimation \"Wave\"\n{{\n uniform token[] joints = [\"Root\"]\n {TRANSLATIONS}\n {ROTATIONS}\n {SCALES}\n}}"
    );
    let source = "rel skel:animationSource = </Wave>";
    let above = format!(
        "def Xform \"Above\" (\n prepend apiSchemas = [\"SkelBindingAPI\"]\n)\n{{\n{source}\n{}\n}}",
        skinned("", "")
    );
    for (name, body) in [
        (
            "above-the-root",
            above.replace("</Hero/Rig>", "</Above/Hero/Rig>"),
        ),
        (
            "at-the-binding-parent",
            format!(
                r#"def SkelRoot "Hero"
{{
    {RIG}

    def Xform "Site" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {{
        {source}
        rel skel:skeleton = </Hero/Rig>

        def Mesh "Body" (
            prepend apiSchemas = ["SkelBindingAPI"]
        )
        {{
            {TRIANGLE}
            {INFLUENCES}
        }}
    }}
}}"#
            ),
        ),
    ] {
        let a = cook(&format!("source-{name}"), &format!("{outside}\n{body}"));
        assert!(
            has(&a, &ModelName::source("Hero").clip("u", "Wave")),
            "{name}"
        );
    }
}

/// `schemas.dox`: an animation source "may also be directly nullified by either deactivating the
/// primitive, or by blocking the component attributes".
#[test]
fn a_deactivated_animation_source_nullifies_the_binding() {
    let wave = format!(
        "def SkelAnimation \"Wave\" (\n active = false\n)\n{{\n uniform token[] joints = [\"Root\"]\n {TRANSLATIONS}\n {ROTATIONS}\n {SCALES}\n}}"
    );
    let a = cook(
        "source-inactive",
        &skinned("rel skel:animationSource = </Hero/Wave>", &wave),
    );
    assert!(!has(&a, &ModelName::source("Hero").clip("u", "Wave")));
    assert!(has(&a, &ModelName::source("Hero").skeleton("u")));
}

/// `schemas.dox`: "bindings defined on any primitives that do not have a UsdSkelRoot primitive as
/// one of their ancestors have no meaning, and should be ignored".
#[test]
fn a_skinned_mesh_outside_a_skel_root_is_static() {
    let a = cook(
        "skel-no-root",
        &format!(
            r#"def Xform "Rigless"
{{
    {RIG}

    def Mesh "Body" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {{
        double3 xformOp:translate = (0, 3, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        {TRIANGLE}
        rel skel:skeleton = </Rigless/Rig>
        {INFLUENCES}
    }}
}}"#
        ),
    );
    assert!(
        corners(&a, "u/mesh")
            .iter()
            .any(|c| c.0.abs_diff_eq(Vec3::new(0.0, 4.0, 0.0), 1e-3))
    );
}

/// `cache.h`: population "resolves inherited skel bindings set using the UsdSkelBindingAPI", so
/// a mesh that states its binding without the schema applied binds nothing.
#[test]
fn a_binding_without_skel_binding_api_binds_nothing() {
    let body = skinned("", "").replace("prepend apiSchemas = [\"SkelBindingAPI\"]", "");
    let a = cook("skel-no-binding-api", &body);
    assert!(!has(&a, &ModelName::source("Hero").skeleton("u")));
    assert!(has(&a, "u/mesh"), "the mesh cooks static");
}

/// Materials `A`, `B` and `C`, and the materials a cook of `stage` beside them makes, by path, with
/// `default` for faces bound to none, and its warnings.
fn bound_by(name: &str, stage: &str) -> (Vec<&'static str>, Vec<String>) {
    let surface = |m: &str| {
        format!(
            "def Material \"{m}\"\n{{\n    token outputs:surface.connect = </{m}/S.outputs:surface>\n    \
             def Shader \"S\"\n    {{\n        uniform token info:id = \"UsdPreviewSurface\"\n        \
             token outputs:surface\n    }}\n}}\n"
        )
    };
    let body = format!(
        "{}{}{}{}",
        surface("A"),
        surface("B"),
        surface("C"),
        stage.replace("TRI", TRIANGLE)
    );
    let (a, warnings) = cook_with_warnings(&dir(name), &body, Subdivision::Hull);
    let named = |m: &MaterialBase| has(&a, &MaterialName::new(m.clone()).entry("u"));
    let mut out: Vec<&str> = ["/A", "/B", "/C"]
        .into_iter()
        .filter(|p| named(&MaterialBase::Path((*p).into())))
        .collect();
    if named(&MaterialBase::Default) {
        out.push("default");
    }
    (out, warnings)
}

/// `materialBindingAPI.h`, Bound Material Resolution: a collection binding targets a collection
/// and a material, and binds the material to the collection's members. Each row's material is
/// the one USD 26.05's `ComputeBoundMaterial` gives `/W/M`.
#[test]
fn collection_bindings_bind_their_members() {
    let stage = |collection: &str| {
        r#"def Xform "W" (
    prepend apiSchemas = ["MaterialBindingAPI", "CollectionAPI:c"]
)
{
    COLLECTION
    rel material:binding:collection:c = [</W.collection:c>, </B>]
    def Mesh "M"
    {
        TRI
    }
}"#
        .replace("COLLECTION", collection)
    };
    let rows: &[(&str, &str, &[&str])] = &[
        ("includes", "rel collection:c:includes = </W>", &["/B"]),
        (
            "excludes",
            "rel collection:c:includes = </W>\n    rel collection:c:excludes = </W/M>",
            &["default"],
        ),
        (
            "explicit-only",
            "uniform token collection:c:expansionRule = \"explicitOnly\"\n    \
             rel collection:c:includes = </W>",
            &["default"],
        ),
        (
            "include-root",
            "uniform bool collection:c:includeRoot = 1",
            &["/B"],
        ),
        (
            "expression",
            "uniform pathExpression collection:c:membershipExpression = \"/W/M\"",
            &["/B"],
        ),
        (
            "expression-elsewhere",
            "uniform pathExpression collection:c:membershipExpression = \"/W/N\"",
            &["default"],
        ),
    ];
    for (name, collection, want) in rows {
        let (got, _) = bound_by(&format!("collection-{name}"), &stage(collection));
        assert_eq!(got, *want, "{name}");
    }
}

/// `materialBindingAPI.h`: at one prim a collection binding that holds the prim beats the direct
/// binding; down namespace the nearer binding wins unless the farther one is
/// `strongerThanDescendants`; of several collection bindings on a prim the first in property
/// order wins. Each row's materials are what USD 26.05's `ComputeBoundMaterial` gives.
#[test]
fn collection_bindings_take_their_place_in_resolution() {
    let api = "prepend apiSchemas = [\"MaterialBindingAPI\", \"CollectionAPI:c\"]";
    let ancestor = |strength: &str| {
        format!(
            r#"def Xform "W" (
    {api}
)
{{
    rel collection:c:includes = </W>
    rel material:binding:collection:c = [</W.collection:c>, </B>]{strength}
    def Mesh "M" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        TRI
        rel material:binding = </A>
    }}
}}"#
        )
    };
    let stronger = " (\n        bindMaterialAs = \"strongerThanDescendants\"\n    )";
    let ordered = |names: [&str; 2], order: &str| {
        format!(
            r#"def Xform "W" (
    {api}
)
{{
    {order}
    rel collection:c:includes = </W>
    rel material:binding:collection:{} = [</W.collection:c>, </B>]
    rel material:binding:collection:{} = [</W.collection:c>, </C>]
    def Mesh "M"
    {{
        TRI
    }}
}}"#,
            names[0], names[1]
        )
    };
    let reorder = "reorder properties = [\"material:binding:collection:zeta\", \"material:binding:collection:alpha\"]";
    let rows: Vec<(&str, String, &[&str])> = vec![
        (
            "same-prim",
            format!(
                r#"def Mesh "M" (
    {api}
)
{{
    TRI
    rel collection:c:includes = </M>
    rel material:binding = </A>
    rel material:binding:collection:c = [</M.collection:c>, </B>]
}}"#
            ),
            &["/B"],
        ),
        ("ancestor", ancestor(""), &["/A"]),
        ("stronger-ancestor", ancestor(stronger), &["/B"]),
        (
            "stronger-direct-ancestor",
            format!(
                r#"def Xform "W" (
    prepend apiSchemas = ["MaterialBindingAPI"]
)
{{
    rel material:binding = </A>{stronger}
    def Mesh "M" (
        {api}
    )
    {{
        TRI
        rel collection:c:includes = </W/M>
        rel material:binding:collection:c = [</W/M.collection:c>, </B>]
    }}
}}"#
            ),
            &["/A"],
        ),
        ("by-name", ordered(["zeta", "alpha"], ""), &["/C"]),
        (
            "by-property-order",
            ordered(["alpha", "zeta"], reorder),
            &["/C"],
        ),
        (
            "collection-elsewhere",
            r#"def Scope "Sets" (
    prepend apiSchemas = ["CollectionAPI:c"]
)
{
    rel collection:c:includes = </W/M>
}
def Xform "W" (
    prepend apiSchemas = ["MaterialBindingAPI"]
)
{
    rel material:binding:collection:c = [</Sets.collection:c>, </B>]
    def Mesh "M"
    {
        TRI
    }
}"#
            .to_string(),
            &["/B"],
        ),
    ];
    for (name, body, want) in rows {
        let (got, _) = bound_by(&format!("collection-{name}"), &body);
        assert_eq!(got, want, "{name}");
    }
}

/// A `materialBind` subset is a prim like any other to a collection: one that holds the subset
/// alone binds its faces and leaves the mesh's, and one that holds the mesh holds the subset too.
/// A binding to a collection that is not there or not applied binds nothing, and one to a
/// material that is not there binds the default material, as USD 26.05's `ComputeBoundMaterial`
/// gives them; both warn.
#[test]
fn collection_bindings_reach_subsets_and_warn_of_what_is_missing() {
    let subset = |includes: &str| {
        r#"def Xform "W" (
    prepend apiSchemas = ["MaterialBindingAPI", "CollectionAPI:c"]
)
{
    rel collection:c:includes = INCLUDES
    rel material:binding:collection:c = [</W.collection:c>, </B>]
    def Mesh "M"
    {
        TRI
        def GeomSubset "S"
        {
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices = [0]
        }
    }
}"#
        .replace("INCLUDES", includes)
    };
    assert_eq!(
        bound_by("collection-subset", &subset("</W/M/S>")).0,
        ["/B", "default"]
    );
    assert_eq!(
        bound_by("collection-subset-mesh", &subset("</W/M>")).0,
        ["/B"]
    );

    let bad = |api: &str, targets: &str| {
        r#"def Xform "W" (
    prepend apiSchemas = API
)
{
    rel collection:c:includes = </W>
    rel material:binding = </A>
    rel material:binding:collection:c = TARGETS
    def Mesh "M"
    {
        TRI
    }
}"#
        .replace("API", api)
        .replace("TARGETS", targets)
    };
    let applied = r#"["MaterialBindingAPI", "CollectionAPI:c"]"#;
    for (name, api, targets, want, warning) in [
        (
            "gone",
            applied,
            "[</W.collection:gone>, </B>]",
            &["/A"][..],
            "/W.collection:gone",
        ),
        (
            "unapplied",
            r#"["MaterialBindingAPI"]"#,
            "[</W.collection:c>, </B>]",
            &["/A"],
            "/W.collection:c",
        ),
        (
            "no-material",
            applied,
            "[</W.collection:c>, </Gone>]",
            &["default"],
            "/Gone",
        ),
    ] {
        let (got, warnings) = bound_by(&format!("collection-{name}"), &bad(api, targets));
        assert_eq!(got, want, "{name}");
        assert!(
            warnings.iter().any(|w| w.contains(warning)),
            "{name}: {warnings:?}"
        );
    }
}

/// `materialBindingAPI.h`: a binding's `bindMaterialAs` is `weakerThanDescendants` when not
/// authored, and `strongerThanDescendants` makes an ancestor's binding win over the bindings
/// below it, a `materialBind` subset's among them.
#[test]
fn a_stronger_ancestor_binding_wins_over_its_descendants() {
    let surface = |name: &str| {
        format!(
            r#"def Material "{name}"
{{
    token outputs:surface.connect = </{name}/S.outputs:surface>
    def Shader "S"
    {{
        uniform token info:id = "UsdPreviewSurface"
        token outputs:surface
    }}
}}"#
        )
    };
    let bound = |strength: &str| {
        let body = format!(
            r#"{}
{}
def Xform "A" (
    prepend apiSchemas = ["MaterialBindingAPI"]
)
{{
    rel material:binding = </Outer>{strength}
    def Mesh "M" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        {TRIANGLE}
        rel material:binding = </Inner>
        def GeomSubset "Face" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices = [0]
            rel material:binding = </Inner>
        }}
    }}
}}"#,
            surface("Outer"),
            surface("Inner")
        );
        let a = cook(&format!("binding-{}", strength.is_empty()), &body);
        let named = |p: &str| {
            has(
                &a,
                &MaterialName::new(MaterialBase::Path(p.into())).entry("u"),
            )
        };
        (named("/Outer"), named("/Inner"))
    };
    assert_eq!(bound(""), (false, true));
    let stronger = " (
        bindMaterialAs = \"strongerThanDescendants\"
    )";
    assert_eq!(bound(stronger), (true, false));
}

/// `subset.h`: a `materialBind` subset binds the faces it lists, here on an instanceable mesh,
/// whose subset stands under it as an instance proxy of the referenced source's.
#[test]
fn an_instanceable_meshs_subset_binds_its_faces() {
    let surface = |name: &str| {
        format!(
            r#"def Material "{name}"
{{
    token outputs:surface.connect = </{name}/S.outputs:surface>
    def Shader "S"
    {{
        uniform token info:id = "UsdPreviewSurface"
        token outputs:surface
    }}
}}"#
        )
    };
    let body = format!(
        r#"{}
{}
class Mesh "Source" (
    prepend apiSchemas = ["MaterialBindingAPI"]
)
{{
    {TRIANGLE}
    rel material:binding = </Plain>
    def GeomSubset "S" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token elementType = "face"
        uniform token familyName = "materialBind"
        int[] indices = [0]
        rel material:binding = </Red>
    }}
}}
def Mesh "IM" (
    instanceable = true
    prepend references = </Source>
)
{{
}}"#,
        surface("Plain"),
        surface("Red")
    );
    let a = cook("instanceable-subset", &body);
    let named = |p: &str| {
        has(
            &a,
            &MaterialName::new(MaterialBase::Path(p.into())).entry("u"),
        )
    };
    assert!(named("/Red"));
}

/// A triangle bound to `Material` `M`, whose `UsdPreviewSurface` holds `inputs`, beside `prims`.
fn previewed(inputs: &str, prims: &str, mesh: &str) -> String {
    format!(
        r#"def Mesh "Tri"
{{
    {TRIANGLE}
    rel material:binding = </M>
    {mesh}
}}

def Material "M"
{{
    token outputs:surface.connect = </M/S.outputs:surface>

    def Shader "S"
    {{
        uniform token info:id = "UsdPreviewSurface"
        {inputs}
        token outputs:surface
    }}
    {prims}
}}"#
    )
}

const ST: &str = r#"texCoord2f[] primvars:st = [(0, 0), (1, 0), (0, 1)] (
        interpolation = "vertex"
    )"#;

/// A `UsdUVTexture` `T` reading `tex.png` through a primvar reader `R` of `st`, with `inputs`.
fn texture(name: &str, inputs: &str) -> String {
    format!(
        r#"def Shader "{name}"
    {{
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @tex.png@
        float2 inputs:st.connect = </M/R.outputs:result>
        {inputs}
        float4 outputs:rgba
        float outputs:r
        float outputs:g
        float outputs:a
        float3 outputs:rgb
    }}"#
    )
}

const RAW: &str = r#"token inputs:sourceColorSpace = "raw""#;

const READER: &str = r#"def Shader "R"
    {
        uniform token info:id = "UsdPrimvarReader_float2"
        string inputs:varname = "st"
        float2 outputs:result
    }"#;

fn png(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let img = image::RgbaImage::from_fn(w, h, |x, y| image::Rgba(f(x, y)));
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png).unwrap();
    out.into_inner()
}

fn shaded_with(name: &str, body: &str, image: &[u8]) -> orr_cook::Result<Archive> {
    let d = dir(name);
    std::fs::write(d.join("tex.png"), image).unwrap();
    cook_at(&d, body, UsdSettings::default())
}

fn shaded(name: &str, body: &str, image: &[u8]) -> Archive {
    shaded_with(name, body, image).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn material(a: &Archive) -> Material {
    Material::from_bytes(&blob(
        a,
        &MaterialName::new(MaterialBase::Path("/M".into())).entry("u"),
        0,
    ))
    .unwrap()
}

/// Red texels of mip 0 of a bound BC4 texture.
fn red(a: &Archive, m: &Material, s: usize) -> Vec<f32> {
    let e = a.find(m.textures[s].texture).expect("bound");
    let blobs = a.blobs(e);
    let info = TextureInfo::parse(&read(a, &blobs[0])).unwrap();
    let h = info.header;
    let bytes = info
        .mip_texels(&read(a, &blobs[h.mip_blob(0)]), 0, 0)
        .unwrap();
    let mut out = Vec::new();
    for block in bytes.as_chunks::<8>().0 {
        let mut px = [0u8; 16];
        bcdec_rs::bc4(block, &mut px, 4, false);
        out.extend(px.iter().map(|&v| f32::from(v) / 255.0));
    }
    out
}

fn gradient() -> Vec<u8> {
    png(8, 8, |x, _| [(x * 32) as u8, (x * 32) as u8, 0, 255])
}

/// `UsdColorSpaceAPI` (`pxr/usd/usd/schema.usda`): a color value is in its attribute's own
/// `colorSpace`, else in its prim's or an ancestor's `colorSpace:name`, else in linear Rec.709,
/// and the material holds it in linear Rec.2020.
#[test]
fn shader_colors_convert_from_the_space_they_are_in() {
    use orr_color::RgbPrimaries as P;
    let c = [0.5, 0.25, 0.125];
    let inputs = r#"color3f inputs:diffuseColor = (0.5, 0.25, 0.125) (colorSpace = "lin_ap1_scene")
        color3f inputs:emissiveColor = (0.5, 0.25, 0.125)"#;
    let m = material(&cook("shader-color-spaces", &previewed(inputs, "", "")));
    let want = |p: P| (p.matrix_to(P::REC2020) * orr_math::DVec3::from(c)).as_vec3();
    let close = |got: [f32; 3], want: Vec3| Vec3::from(got).abs_diff_eq(want, 1e-5);
    assert!(close(m.base_color, want(P::ACES_CG)), "{:?}", m.base_color);
    assert!(
        close(m.emission_color, want(P::REC709)),
        "{:?}",
        m.emission_color
    );
}

/// AOUSD core 1.0.1 14.4.2: `colorSpace:name` "will set the source color space for all color
/// attributes" of the prim, which its `displayColor` primvar is. A constant one reads like any
/// shader color; a varying one reaches the vertex color stream in linear Rec.709, where half
/// floats keep what the ACEScg green gamut puts below 0.
#[test]
fn primvar_colors_convert_from_the_space_they_are_in() {
    use orr_color::RgbPrimaries as P;
    let ap1 = |p: P, c: [f64; 3]| (P::ACES_CG.matrix_to(p) * orr_math::DVec3::from(c)).as_vec3();
    let reader = r#"def Shader "C"
    {
        uniform token info:id = "UsdPrimvarReader_float3"
        string inputs:varname = "displayColor"
        float3 outputs:result
    }"#;
    let body = |primvar: &str| {
        previewed(
            "color3f inputs:diffuseColor.connect = </M/C.outputs:result>",
            reader,
            &format!("uniform token colorSpace:name = \"lin_ap1_scene\"\n    {primvar}"),
        )
        .replace(
            "def Mesh \"Tri\"\n{",
            "def Mesh \"Tri\" (\n    prepend apiSchemas = [\"ColorSpaceAPI\"]\n)\n{",
        )
    };

    let c = [0.5, 0.25, 0.125];
    let constant = body("color3f[] primvars:displayColor = [(0.5, 0.25, 0.125)]");
    let base = material(&cook("primvar-space-constant", &constant)).base_color;
    assert!(
        Vec3::from(base).abs_diff_eq(ap1(P::REC2020, c), 1e-5),
        "{base:?}"
    );

    let colors = [[0.5, 0.25, 0.125], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let varying = body(
        "color3f[] primvars:displayColor = [(0.5, 0.25, 0.125), (0, 1, 0), (0, 0, 1)] (
        interpolation = \"vertex\"
    )",
    );
    let got = vertex_colors(&cook("primvar-space-varying", &varying));
    assert_eq!(got.len(), 3);
    for c in colors {
        let want = ap1(P::REC709, c);
        let held = |g: &&[f32; 4]| Vec3::from_slice(&g[..3]).abs_diff_eq(want, 2e-3);
        assert!(got.iter().any(|g| held(&g)), "{want:?} in {got:?}");
    }
    assert!(got.iter().flatten().any(|&x| x < 0.0), "{got:?}");
}

/// UsdUVTexture `scale` multiplies each channel of the texture's value. The material's color
/// tints texels channel by channel in their primaries, so it keeps the scale of each channel where
/// the texels hold the file's channels, and the texels take it where a matrix mixes them.
#[test]
fn a_color_scale_of_each_channel_reads_in_the_files_channels() {
    use orr_color::RgbPrimaries as P;
    let scale = [1.0, 0.5, 0.25];
    let body = |space: &str| {
        let inputs = format!(
            r#"float4 inputs:scale = (1, 0.5, 0.25, 1)
        token inputs:sourceColorSpace = "{space}"
        token inputs:wrapS = "repeat"
        token inputs:wrapT = "repeat""#
        );
        previewed(
            "color3f inputs:diffuseColor.connect = </M/T.outputs:rgb>",
            &format!("{}\n{READER}", texture("T", &inputs)),
            ST,
        )
    };
    let close = |got: [f32; 3], want: [f64; 3]| {
        Vec3::from(got).abs_diff_eq(orr_math::DVec3::from(want).as_vec3(), 1e-5)
    };
    let rec709 = material(&shaded("scale-rec709", &body("sRGB"), &gradient()));
    assert_ne!(rec709.textures[slot::BASE_COLOR].texture, AssetId::NONE);
    let want = P::REC709.matrix_to(P::REC2020) * orr_math::DVec3::from(scale);
    assert!(
        close(rec709.base_color, want.to_array()),
        "{:?}",
        rec709.base_color
    );
    // A uniform image folds into the color.
    let flat = png(4, 4, |_, _| [51, 102, 153, 255]);
    let ap1 = material(&shaded("scale-ap1", &body("lin_ap1_scene"), &flat));
    let texel = orr_math::DVec3::new(0.2, 0.4 * 0.5, 0.6 * 0.25);
    let want = P::ACES_CG.matrix_to(P::REC2020) * texel;
    assert!(
        close(ap1.base_color, want.to_array()),
        "{:?}",
        ap1.base_color
    );
}

/// The binding of `diffuseColor` reading texture `T`, with `inputs` on the texture.
fn diffuse_binding(name: &str, inputs: &str, image: &[u8]) -> orr_pack::material::TextureBinding {
    let body = previewed(
        "color3f inputs:diffuseColor.connect = </M/T.outputs:rgb>",
        &format!("{}\n{READER}", texture("T", inputs)),
        ST,
    );
    material(&shaded(name, &body, image)).textures[slot::BASE_COLOR]
}

/// PS `wrapS`, `wrapT`: `black`, `clamp`, `repeat`, `mirror` and the default `useMetadata`: "If
/// the texture contains no such metadata, then fall back to *black*".
#[test]
fn wrap_modes_reach_the_binding_and_metadata_falls_back_to_black() {
    use orr_pack::material::wrap;
    let cases = [
        ("", [wrap::BORDER; 2]),
        (r#"token inputs:wrapS = "useMetadata""#, [wrap::BORDER; 2]),
        (r#"token inputs:wrapT = "black""#, [wrap::BORDER; 2]),
        (
            r#"token inputs:wrapS = "repeat"
            token inputs:wrapT = "clamp""#,
            [wrap::REPEAT, wrap::CLAMP],
        ),
        (
            r#"token inputs:wrapS = "mirror"
            token inputs:wrapT = "repeat""#,
            [wrap::MIRROR, wrap::REPEAT],
        ),
    ];
    for (i, (inputs, want)) in cases.into_iter().enumerate() {
        let b = diffuse_binding(&format!("wrap-{i}"), inputs, &gradient());
        assert_eq!(b.wrap, want, "{inputs:?}");
    }
}

/// PS `wrapS`: `useMetadata` reads what the texture's metadata states, here the `wrapmodes`
/// attribute the OpenEXR standard defines; a stated mode stands.
#[test]
fn use_metadata_reads_an_openexr_wrapmodes_attribute() {
    use exr::prelude::*;
    use orr_pack::material::wrap;
    let attributes = LayerAttributes {
        wrap_mode_name: Some(Text::from("periodic, mirror")),
        ..LayerAttributes::default()
    };
    let layer = Layer::new(
        (8, 8),
        attributes,
        Encoding::FAST_LOSSLESS,
        SpecificChannels::rgba(|Vec2(x, _): Vec2<usize>| (x as f32 / 8.0, 0.5, 0.25, 1.0)),
    );
    let mut bytes = std::io::Cursor::new(Vec::new());
    Image::from_layer(layer)
        .write()
        .to_buffered(&mut bytes)
        .unwrap();
    let bytes = bytes.into_inner();

    let b = diffuse_binding("wrap-exr", "", &bytes);
    assert_eq!(b.wrap, [wrap::REPEAT, wrap::MIRROR]);
    let b = diffuse_binding("wrap-exr-s", r#"token inputs:wrapS = "clamp""#, &bytes);
    assert_eq!(b.wrap, [wrap::CLAMP, wrap::MIRROR]);
}

/// PS `black`: "transparent black (0.0, 0.0, 0.0, 0.0) outside unit square". Scale and bias
/// follow the read, so a bias is what reads there; an image of one value is that value only
/// inside the square, so it stays a texture; and an alpha the material doesn't read as opacity
/// doesn't cut the surface away there.
#[test]
fn black_reads_transparent_black_through_the_reader() {
    use orr_pack::material::wrap;
    let flat = png(8, 8, |_, _| [64, 64, 64, 255]);
    let b = diffuse_binding("black-flat", "", &flat);
    assert_ne!(b.texture, AssetId::NONE, "the image alone is not the input");
    assert_eq!((b.wrap, b.outside), ([wrap::BORDER; 2], [0.0; 4]));

    let bias = previewed(
        "color3f inputs:diffuseColor.connect = </M/T.outputs:rgb>",
        &format!(
            "{}\n{READER}",
            texture("T", "float4 inputs:bias = (0.25, 0.5, 0.75, 0)")
        ),
        ST,
    );
    let m = material(&shaded("black-bias", &bias, &gradient()));
    let b = m.textures[slot::BASE_COLOR];
    assert_eq!(
        b.wrap,
        [wrap::CONSTANT; 2],
        "no hardware border reads a bias"
    );
    // The field holds what the reader reaches past 1.
    for (c, want) in [0.25, 0.5, 0.75].into_iter().enumerate() {
        let got = rec709(m.base_color)[c] * b.outside[c];
        assert!((got - want).abs() < 1e-5, "channel {c}: {got}");
    }

    let rough = previewed(
        "float inputs:roughness.connect = </M/T.outputs:r>",
        &format!(
            "{}\n{READER}",
            texture(
                "T",
                r#"float4 inputs:scale = (-1, -1, -1, 1)
                float4 inputs:bias = (1, 1, 1, 0)"#
            )
        ),
        ST,
    );
    let m = material(&shaded("black-gloss", &rough, &gradient()));
    let b = m.textures[slot::ROUGHNESS];
    assert_eq!(b.wrap, [wrap::CONSTANT; 2]);
    assert_eq!(b.outside[0], 1.0, "1 - t of a black texel");

    let cut = previewed(
        r#"color3f inputs:diffuseColor.connect = </M/T.outputs:rgb>
        float inputs:opacity = 0.75
        float inputs:opacityThreshold = 0.5"#,
        &format!("{}\n{READER}", texture("T", "")),
        ST,
    );
    let m = material(&shaded("black-opaque", &cut, &gradient()));
    let b = m.textures[slot::BASE_COLOR];
    assert_eq!(b.wrap, [wrap::CONSTANT; 2]);
    assert_eq!(b.outside, [0.0, 0.0, 0.0, 1.0]);
}

/// PS defaults and parameters: `ior` "including the clearcoat if clearcoat > 0";
/// `clearcoatRoughness` 0.01; `specularColor` (0, 0, 0): "This is the color at 0 incidence. Edge
/// color is assumed white." OpenPBR's weight scales the IOR's F0 to the stated one, and the IOR
/// stays for refraction.
#[test]
fn preview_parameters_carry_their_spec_values() {
    let close = |a: f32, b: f32| (a - b).abs() < 1e-4;

    let m = material(&cook("preview-empty", &previewed("", "", "")));
    assert_eq!(m.base_color, [0.18; 3]);
    assert_eq!(m.emission_luminance, 0.0);
    assert_eq!((m.metalness, m.specular_roughness), (0.0, 0.5));
    assert_eq!((m.specular_ior, m.geometry_opacity), (1.5, 1.0));
    assert_eq!((m.alpha_mode, m.coat_weight), (Material::OPAQUE, 0.0));

    let a = cook(
        "preview-coat",
        &previewed(
            "float inputs:clearcoat = 0.5\n float inputs:ior = 1.33",
            "",
            "",
        ),
    );
    let m = material(&a);
    assert!(close(m.coat_ior, 1.33), "{}", m.coat_ior);
    assert!(close(m.coat_roughness, 0.01), "{}", m.coat_roughness);

    let specular = "int inputs:useSpecularWorkflow = 1";
    let a = cook("preview-specular-default", &previewed(specular, "", ""));
    let m = material(&a);
    assert_eq!(m.specular_weight, 0.0, "F0 0 reflects nothing");
    assert_eq!(m.specular_ior, 1.5, "ior stays for refraction");

    let a = cook(
        "preview-specular-gray",
        &previewed(
            &format!("{specular}\n color3f inputs:specularColor = (0.5, 0.5, 0.5)"),
            "",
            "",
        ),
    );
    let m = material(&a);
    assert_eq!(m.specular_color, [1.0; 3]);
    assert!(
        close(m.specular_weight, 0.5 / 0.04),
        "{}",
        m.specular_weight
    );
    assert_eq!(m.specular_ior, 1.5);
}

/// The vertex color stream of the stage's mesh, one entry per vertex.
fn vertex_colors(a: &Archive) -> Vec<[f32; 4]> {
    let e = a.find(AssetId::from_name("u/mesh")).unwrap();
    let blobs = a.blobs(e);
    let read = |b: &Blob| {
        let mut v = vec![0; b.raw_len as usize];
        a.read(b, &mut v).unwrap();
        v
    };
    let info = MeshInfo::parse(&read(&blobs[0])).unwrap();
    let mut out = Vec::new();
    for p in &info.pages {
        let mut page = vec![0; p.resident_len as usize];
        orr_pack::mesh::decode_page(&read(&blobs[p.blob as usize]), &mut page).unwrap();
        let view = PageView::new(&page, &info.header).unwrap();
        for i in 0..view.cluster_count() {
            let c = view.cluster(i);
            out.extend((0..u32::from(c.vertex_count)).map(|v| view.color(&c, v)));
        }
    }
    out
}

/// Karma's `karma:object:dielectricpriority` ranks the lowest number highest and 0 is its default,
/// and `primvar.h`: "constant primvars are inherited". Meshes of one material that differ in it
/// take a copy each.
#[test]
fn a_dielectric_priority_ranks_a_meshs_material() {
    let mesh = |name: &str, rank: &str| {
        format!("def Mesh \"{name}\"\n{{\n{TRIANGLE}\nrel material:binding = </M>\n{rank}\n}}\n")
    };
    let rank = |k: u32| format!("int primvars:karma:object:dielectricpriority = {k}");
    let own = mesh("Own", &rank(1));
    let body = previewed("", "", "")
        + &format!(
            "\ndef Xform \"Ranked\"\n{{\n{}\n{}{own}}}",
            rank(300),
            mesh("Inherits", "")
        );
    let a = cook("dielectric-priority", &body);
    let base = MaterialName::new(MaterialBase::Path("/M".into()));
    let copies = [
        base.clone(),
        base.with(Variant::Primvars(1)),
        base.with(Variant::Primvars(2)),
    ];
    let mut priorities = copies
        .map(|name| Material::from_bytes(&blob(&a, &name.entry("u"), 0)).unwrap())
        .map(|m| m.priority);
    priorities.sort_unstable();
    assert_eq!(priorities, [-300, -1, 0]);
}

/// PS primvar reader: "(potentially) surface-varying data". A varying primvar takes channels of
/// the vertex stream, by its interpolation, and `opacity` under `transparent` reads its complement.
#[test]
fn varying_primvars_read_through_the_vertex_stream() {
    let reader = |name: &str, kind: &str, primvar: &str, output: &str| {
        format!(
            r#"def Shader "{name}"
    {{
        uniform token info:id = "UsdPrimvarReader_{kind}"
        string inputs:varname = "{primvar}"
        {output} outputs:result
    }}"#
        )
    };
    let inputs = "color3f inputs:diffuseColor.connect = </M/C.outputs:result>
        float inputs:opacity.connect = </M/O.outputs:result>";
    let prims = format!(
        "{}\n{}",
        reader("C", "float3", "displayColor", "float3"),
        reader("O", "float", "displayOpacity", "float")
    );
    let mesh = r#"color3f[] primvars:displayColor = [(1, 0, 0), (0, 1, 0), (0, 0, 1)] (
        interpolation = "vertex"
    )
    float[] primvars:displayOpacity = [0.25] (
        interpolation = "uniform"
    )"#;
    let a = cook("reader-varying", &previewed(inputs, &prims, mesh));
    let m = material(&a);
    assert_eq!(m.base_color, [1.0; 3]);
    assert_eq!(m.textures[slot::BASE_COLOR].vertex, 1);
    assert_eq!(m.textures[slot::TRANSMISSION].vertex, 4);
    assert_ne!(m.textures[slot::TRANSMISSION].vertex_complement, 0);
    let colors = vertex_colors(&a);
    assert_eq!(colors.len(), 3);
    assert!(colors.contains(&[1.0, 0.0, 0.0, 0.25]), "{colors:?}");
    assert!(colors.contains(&[0.0, 0.0, 1.0, 0.25]), "{colors:?}");
}

/// PS `UsdPrimvarReader`: "fallback value to be returned if geometry fetch failed", which holds
/// for an element a short array doesn't reach as for a primvar the mesh doesn't have, and opacity
/// reads it as it reads any other value.
#[test]
fn a_short_primvar_reads_the_readers_fallback() {
    let d = dir("reader-short");
    let inputs = "color3f inputs:diffuseColor.connect = </M/C.outputs:result>
        float inputs:opacity.connect = </M/O.outputs:result>";
    let prims = r#"def Shader "C"
    {
        uniform token info:id = "UsdPrimvarReader_float3"
        string inputs:varname = "tint"
        float3 inputs:fallback = (0.5, 0.25, 0.125)
        float3 outputs:result
    }
    def Shader "O"
    {
        uniform token info:id = "UsdPrimvarReader_float"
        string inputs:varname = "see"
        float inputs:fallback = 0.75
        float outputs:result
    }"#;
    let mesh = r#"color3f[] primvars:tint = [(1, 0, 0)] (
        interpolation = "vertex"
    )
    float[] primvars:see = [0.25] (
        interpolation = "vertex"
    )"#;
    let stage = previewed(inputs, prims, mesh);
    let (a, warnings) = cook_with_warnings(&d, &stage, Subdivision::Hull);
    let colors = vertex_colors(&a);
    assert!(colors.contains(&[1.0, 0.0, 0.0, 0.25]), "{colors:?}");
    assert!(colors.contains(&[0.5, 0.25, 0.125, 0.75]), "{colors:?}");
    let says = |name: &str| {
        warnings
            .iter()
            .any(|w| w.contains(name) && w.contains("2 elements"))
    };
    assert!(says("primvar tint") && says("primvar see"), "{warnings:?}");
}

/// `primvar.h` `elementSize`: "how many consecutive elements in the value array should be taken
/// as an atomic element", so a vertex's value starts a whole element on, however wide, and a
/// reader takes the first of it.
#[test]
fn wide_primvars_read_at_their_own_stride() {
    let prims = r#"def Shader "C"
    {
        uniform token info:id = "UsdPrimvarReader_float4"
        string inputs:varname = "wide"
        float4 outputs:result
    }"#;
    let inputs = "color3f inputs:diffuseColor.connect = </M/C.outputs:result>";
    let colors =
        |name: &str, primvar: &str| vertex_colors(&cook(name, &previewed(inputs, prims, primvar)));
    let held = |c: &[[f32; 4]], first: f32| {
        assert!(
            c.contains(&[first, first + 1.0, first + 2.0, first + 3.0]),
            "{c:?}"
        );
    };
    let eight = colors(
        "primvar-eight",
        r#"float[] primvars:wide = [
        0, 1, 2, 3, 4, 5, 6, 7,
        10, 11, 12, 13, 14, 15, 16, 17,
        20, 21, 22, 23, 24, 25, 26, 27
    ] (
        elementSize = 8
        interpolation = "vertex"
    )"#,
    );
    held(&eight, 10.0);
    held(&eight, 20.0);
    // 18 numbers are no whole number of four-wide values.
    let six = colors(
        "primvar-six",
        r#"float[] primvars:wide = [
        0, 1, 2, 3, 4, 5,
        10, 11, 12, 13, 14, 15,
        20, 21, 22, 23, 24, 25
    ] (
        elementSize = 6
        interpolation = "vertex"
    )"#,
    );
    held(&six, 10.0);
    held(&six, 20.0);
    let matrices = colors(
        "primvar-matrix",
        r#"matrix4d[] primvars:wide = [
        ((0, 1, 2, 3), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
        ((10, 11, 12, 13), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
        ((20, 21, 22, 23), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))
    ] (
        interpolation = "vertex"
    )"#,
    );
    held(&matrices, 10.0);
    held(&matrices, 20.0);
}

/// `_ComputeFlattenedHelper`: an index is invalid where `(indices[i] + 1) * elementSize` passes
/// the array, so an array that stops within an element holds the elements before it.
#[test]
fn a_partial_last_element_reads_the_fallback() {
    let d = dir("primvar-ragged");
    let prims = r#"def Shader "C"
    {
        uniform token info:id = "UsdPrimvarReader_float2"
        string inputs:varname = "pair"
        float2 inputs:fallback = (0.5, 0.25)
        float2 outputs:result
    }"#;
    let inputs = "float inputs:roughness.connect = </M/C.outputs:result>";
    let mesh = r#"float[] primvars:pair = [1, 2, 3] (
        elementSize = 2
        interpolation = "vertex"
    )"#;
    let stage = previewed(inputs, prims, mesh);
    let (a, warnings) = cook_with_warnings(&d, &stage, Subdivision::Hull);
    let colors = vertex_colors(&a);
    assert!(colors.contains(&[1.0, 2.0, 1.0, 1.0]), "{colors:?}");
    assert!(colors.contains(&[0.5, 0.25, 1.0, 1.0]), "{colors:?}");
    let says = |w: &&String| w.contains("primvar pair") && w.contains("2 elements");
    assert!(warnings.iter().any(|w| says(&w)), "{warnings:?}");
}

/// OpenPBR `emission_color`: "permitted to have arbitrarily large (positive) components", in a
/// range of `[0, inf)` past what the stream's half floats hold, which then hold them over a power
/// of two the field gives back. Opacity past it stays exact below 1, its range, by a scale of the
/// complement's own.
#[test]
fn primvars_past_half_floats_fold_into_the_field() {
    let reader = |name: &str, kind: &str, primvar: &str, ty: &str| {
        format!(
            r#"def Shader "{name}"
    {{
        uniform token info:id = "UsdPrimvarReader_{kind}"
        string inputs:varname = "{primvar}"
        {ty} outputs:result
    }}"#
        )
    };
    let glow = reader("C", "float3", "glow", "float3");
    let inputs = "color3f inputs:emissiveColor.connect = </M/C.outputs:result>";
    let mesh = |peak: &str| {
        format!(
            r#"color3f[] primvars:glow = [({peak}, 3, 0), (1, 0.5, 0), (0.25, 0.125, 0)] (
        interpolation = "vertex"
    )"#
        )
    };
    let a = cook(
        "primvar-past-half",
        &previewed(inputs, &glow, &mesh("100032")),
    );
    let m = material(&a);
    assert_eq!(m.emission_color, [2.0; 3]);
    let colors = vertex_colors(&a);
    assert!(colors.contains(&[50016.0, 1.5, 0.0, 1.0]), "{colors:?}");
    assert!(colors.contains(&[0.5, 0.25, 0.0, 1.0]), "{colors:?}");
    assert!(colors.contains(&[0.125, 0.0625, 0.0, 1.0]), "{colors:?}");

    let a = cook("primvar-in-half", &previewed(inputs, &glow, &mesh("60000")));
    assert_eq!(material(&a).emission_color, [1.0; 3]);

    let see = reader("O", "float", "see", "float");
    let inputs = "float inputs:opacity.connect = </M/O.outputs:result>";
    let mesh = r#"float[] primvars:see = [0.5, 1, 1000000] (
        interpolation = "vertex"
    )"#;
    let a = cook("primvar-opacity", &previewed(inputs, &see, mesh));
    let m = material(&a);
    assert_eq!(m.transmission_weight, 1.0);
    assert_eq!(m.textures[slot::TRANSMISSION].vertex_complement, 5);
    let colors = vertex_colors(&a);
    assert!(colors.contains(&[0.03125, 1.0, 1.0, 1.0]), "{colors:?}");
}

/// The stream's values are half floats, so a value no power of two brings within them, past an
/// `f32` field's reach, fails the cook rather than becoming infinity.
#[test]
fn a_primvar_past_f32_fails_the_cook() {
    let d = dir("primvar-past-f32");
    let prims = r#"def Shader "C"
    {
        uniform token info:id = "UsdPrimvarReader_float"
        string inputs:varname = "huge"
        float outputs:result
    }"#;
    let inputs = "float inputs:roughness.connect = </M/C.outputs:result>";
    let mesh = r#"double[] primvars:huge = [1e300, 1, 1] (
        interpolation = "vertex"
    )"#;
    let body = previewed(inputs, prims, mesh);
    let err = cook_at(&d, &body, UsdSettings::default()).err();
    assert!(err.is_some_and(|e| e.to_string().contains("vertex")));
}

/// Two readers of one primvar each keep their own `fallback`.
#[test]
fn readers_of_a_primvar_keep_their_fallbacks() {
    let reader = |name: &str, fallback: f32| {
        format!(
            r#"def Shader "{name}"
    {{
        uniform token info:id = "UsdPrimvarReader_float"
        string inputs:varname = "w"
        float inputs:fallback = {fallback}
        float outputs:result
    }}"#
        )
    };
    let inputs = "float inputs:roughness.connect = </M/R.outputs:result>
        float inputs:metallic.connect = </M/N.outputs:result>";
    let prims = format!("{}\n{}", reader("R", 0.5), reader("N", 0.25));
    let mesh = r#"float[] primvars:w = [1] (
        interpolation = "vertex"
    )"#;
    let a = cook("reader-fallbacks", &previewed(inputs, &prims, mesh));
    let m = material(&a);
    assert_eq!(m.textures[slot::METALNESS].vertex, 1);
    assert_eq!(m.textures[slot::ROUGHNESS].vertex, 2);
    let colors = vertex_colors(&a);
    assert!(colors.contains(&[0.25, 0.5, 1.0, 1.0]), "{colors:?}");
}

/// MaterialX `geomcolor`: `index` is the "index of the geometric color", `HwGeomColorNode` reads
/// each from a stream of its own, and `out` defaults to zero. A mesh holds the one.
#[test]
fn geomcolor_past_the_first_reads_zero() {
    let m = |name: &str, index: u8| {
        let prims = format!(
            r#"def Shader "C"
    {{
        uniform token info:id = "ND_geomcolor_color3"
        int inputs:index = {index}
        color3f outputs:out
    }}"#
        );
        let inputs = "color3f inputs:diffuseColor.connect = </M/C.outputs:out>";
        let mesh = r#"color3f[] primvars:displayColor = [(1, 0, 0), (0, 1, 0), (0, 0, 1)] (
        interpolation = "vertex"
    )"#;
        material(&cook(name, &previewed(inputs, &prims, mesh)))
    };
    let first = m("geomcolor-0", 0);
    assert_eq!(first.textures[slot::BASE_COLOR].vertex, 1);
    assert_eq!(first.base_color, [1.0; 3]);
    let other = m("geomcolor-7", 7);
    assert_eq!(other.textures[slot::BASE_COLOR].vertex, 0);
    assert_eq!(other.base_color, [0.0; 3]);
}

/// PS inputs are connectable: `specularColor`, `ior` (for the clearcoat too) and
/// `clearcoatRoughness` read textures. A texture of F0 stays one: OpenPBR's tint reaches 1 at its
/// brightest texel, and with the weight and the IOR's F0 gives back each texel.
#[test]
fn preview_inputs_read_textures_with_slots_of_their_own() {
    let inputs = "int inputs:useSpecularWorkflow = 1
        color3f inputs:specularColor.connect = </M/T.outputs:rgb>
        float inputs:ior.connect = </M/I.outputs:r>
        float inputs:clearcoat = 1
        float inputs:clearcoatRoughness.connect = </M/T.outputs:g>";
    let prims = format!(
        "{}\n{}\n{READER}",
        texture("T", RAW),
        texture(
            "I",
            &format!(
                "{RAW}\n float4 inputs:scale = (2, 2, 2, 1)\n float4 inputs:bias = (1, 1, 1, 0)"
            )
        )
    );
    let m = material(&shaded(
        "preview-textured",
        &previewed(inputs, &prims, ST),
        &gradient(),
    ));
    let bound = |s: usize| m.textures[s].texture != AssetId::NONE;
    assert!(bound(slot::SPECULAR_COLOR));
    assert!(bound(slot::COAT_ROUGHNESS));
    assert!(bound(slot::SPECULAR_IOR) && bound(slot::COAT_IOR));
    let peak = 224.0 / 255.0;
    let tint = m.specular_color[0];
    assert_eq!(m.specular_color, [tint; 3]);
    assert!((tint * peak - 1.0).abs() < 1e-3, "{tint}");
    let inputs = "int inputs:useSpecularWorkflow = 1
        color3f inputs:specularColor.connect = </M/T.outputs:rgb>";
    let prims = format!(
        "{}
{READER}",
        texture("T", RAW)
    );
    let m = material(&shaded(
        "preview-f0-texture",
        &previewed(inputs, &prims, ST),
        &gradient(),
    ));
    let stated = m.specular_weight * 0.04 * m.specular_color[0];
    assert!((stated - 1.0).abs() < 1e-3, "{stated}");
    assert_eq!(m.specular_ior, 1.5);

    // PS `ior`: "including the clearcoat if clearcoat > 0", as it varies over the mesh too.
    let reader = r#"def Shader "I"
    {
        uniform token info:id = "UsdPrimvarReader_float"
        string inputs:varname = "eta"
        float outputs:result
    }"#;
    let inputs = "float inputs:ior.connect = </M/I.outputs:result>
        float inputs:clearcoat = 1";
    let mesh = r#"float[] primvars:eta = [1.25, 1.5, 2] (
        interpolation = "vertex"
    )"#;
    let m = material(&cook(
        "preview-varying-ior",
        &previewed(inputs, reader, mesh),
    ));
    assert_eq!((m.specular_ior, m.coat_ior), (1.0, 1.0));
    assert_eq!(m.textures[slot::SPECULAR_IOR].vertex, 1);
    assert_eq!(m.textures[slot::COAT_IOR].vertex, 1);
}

/// PS `opacityMode`: under the default *transparent* "opacity reduces the contribution of the
/// diffuse lighting component in favor of transparency, while the specular response and emissive
/// component remain at full weight"; *presence* "scales the entire lighting response".
#[test]
fn opacity_mode_picks_transmission_or_coverage() {
    let a = cook(
        "opacity-transparent",
        &previewed("float inputs:opacity = 0.25", "", ""),
    );
    let m = material(&a);
    assert_eq!(m.transmission_weight, 0.75);
    assert_eq!(m.geometry_opacity, 1.0);
    assert_eq!(m.alpha_mode, Material::OPAQUE);
    assert_eq!(m.thin_walled, 1);

    let a = cook(
        "opacity-presence",
        &previewed(
            "float inputs:opacity = 0.25\n token inputs:opacityMode = \"presence\"",
            "",
            "",
        ),
    );
    let m = material(&a);
    assert_eq!(m.transmission_weight, 0.0);
    assert_eq!(m.geometry_opacity, 0.25);
    assert_eq!(m.alpha_mode, Material::BLEND);

    // A texture's opacity inverts into the transmission slot.
    let body = previewed(
        "float inputs:opacity.connect = </M/T.outputs:r>",
        &format!("{}\n{READER}", texture("T", RAW)),
        ST,
    );
    let a = shaded("opacity-textured", &body, &gradient());
    let m = material(&a);
    assert_eq!(m.alpha_mode, Material::OPAQUE);
    assert_ne!(m.textures[slot::TRANSMISSION].texture, AssetId::NONE);
    let t = red(&a, &m, slot::TRANSMISSION);
    assert!((t[0] - 1.0).abs() < 0.02, "texel 0 is opacity 0: {}", t[0]);
    assert!((t[3] - (1.0 - 96.0 / 255.0)).abs() < 0.02, "{}", t[3]);
}

/// PS `occlusion`: "pathtracers will likely choose to ignore it". Its reader's image isn't
/// opened, so one that doesn't decode cooks, and its `scale` means nothing either.
#[test]
fn the_occlusion_input_is_ignored() {
    let body = previewed(
        "float inputs:occlusion.connect = </M/T.outputs:r>",
        &format!(
            "{}\n{READER}",
            texture("T", "float4 inputs:scale = (0.5, 0.5, 0.5, 1)")
        ),
        ST,
    );
    let a = shaded("occlusion", &body, b"not an image");
    let bound = material(&a).textures.map(|t| t.texture);
    assert_eq!(bound, [AssetId::NONE; slot::COUNT]);
}

/// PS `scale` and `bias`: "output = textureValue * scale + bias", on any input.
#[test]
fn a_texture_bias_applies_to_scalar_and_color_inputs() {
    let gloss = r#"token inputs:sourceColorSpace = "raw"
        float4 inputs:scale = (-1, -1, -1, 1)
        float4 inputs:bias = (1, 1, 1, 0)
        token inputs:wrapS = "repeat"
        token inputs:wrapT = "repeat""#;
    let body = previewed(
        "float inputs:roughness.connect = </M/T.outputs:r>",
        &format!("{}\n{READER}", texture("T", gloss)),
        ST,
    );

    let a = shaded("bias-varying", &body, &gradient());
    let m = material(&a);
    assert_eq!(m.specular_roughness, 1.0);
    let t = red(&a, &m, slot::ROUGHNESS);
    assert!((t[0] - 1.0).abs() < 0.02, "{}", t[0]);
    assert!((t[3] - (1.0 - 96.0 / 255.0)).abs() < 0.02, "{}", t[3]);

    let a = shaded("bias-constant", &body, &png(8, 8, |_, _| [64, 64, 64, 255]));
    let m = material(&a);
    assert!((m.specular_roughness - (1.0 - 64.0 / 255.0)).abs() < 1e-3);
    assert_eq!(m.textures[slot::ROUGHNESS].texture, AssetId::NONE);

    let body = previewed(
        "color3f inputs:diffuseColor.connect = </M/T.outputs:rgb>",
        &format!(
            "{}\n{READER}",
            texture(
                "T",
                "token inputs:sourceColorSpace = \"raw\"\n float4 inputs:scale = (0.5, 0.5, 0.5, 1)\n float4 inputs:bias = (0.25, 0, 0.5, 0)\n token inputs:wrapS = \"repeat\"\n token inputs:wrapT = \"repeat\""
            )
        ),
        ST,
    );
    let a = shaded("bias-color", &body, &png(8, 8, |_, _| [255, 255, 255, 255]));
    let m = material(&a);
    for (got, want) in rec709(m.base_color).iter().zip([0.75, 0.5, 1.0]) {
        assert!((got - want).abs() < 1e-3, "{:?}", m.base_color);
    }

    // Emission reaches past what a texel stores.
    let body = previewed(
        "color3f inputs:emissiveColor.connect = </M/T.outputs:rgb>",
        &format!(
            "{}\n{READER}",
            texture(
                "T",
                "token inputs:sourceColorSpace = \"raw\"\n float4 inputs:scale = (4, 4, 4, 1)\n float4 inputs:bias = (1, 1, 1, 0)"
            )
        ),
        ST,
    );
    let a = shaded("bias-past-one", &body, &png(8, 8, |_, _| [255; 4]));
    assert_eq!(material(&a).emission_color, [5.0; 3]);
}

/// USD's text of `v`, one tuple per element.
fn usd_list<const N: usize>(v: impl IntoIterator<Item = [f32; N]>) -> String {
    let tuples: Vec<String> = v
        .into_iter()
        .map(|t| format!("({})", t.map(|x| x.to_string()).join(", ")))
        .collect();
    format!("[{}]", tuples.join(", "))
}

/// `NormalTangentMirrorTest`'s quads as mesh `Q`, its uvs in `st` and `reversed` winding them
/// left-handed, with `mesh` attributes, bound to a normal map whose `Material` holds `material`.
fn framed(name: &str, mesh: &str, material: &str, reversed: bool) -> Vec<(Vec3, [f32; 4])> {
    framed_on("st", name, mesh, material, reversed)
}

/// [`framed`] with the uvs in primvar `uvs`, which the normal map reads.
fn framed_on(
    uvs: &str,
    name: &str,
    mesh: &str,
    material: &str,
    reversed: bool,
) -> Vec<(Vec3, [f32; 4])> {
    let reader = READER.replace("\"st\"", &format!("\"{uvs}\""));
    let (p, n, uv, _, idx) = tangent_quads::arrays();
    let idx: Vec<u32> = idx
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|t| match reversed {
            true => [t[0], t[2], t[1]],
            false => *t,
        })
        .collect();
    let counts = vec!["3"; idx.len() / 3].join(", ");
    let indices = idx
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let (points, normals) = (usd_list(p), usd_list(n));
    let st = usd_list(uv.iter().map(|&[u, v]| [u, 1.0 - v]));
    let orientation = if reversed {
        r#"uniform token orientation = "leftHanded""#
    } else {
        ""
    };
    let normal_map = texture(
        "T",
        &format!(
            "{RAW}\n float4 inputs:scale = (2, 2, 2, 1)\n float4 inputs:bias = (-1, -1, -1, 0)"
        ),
    );
    let body = format!(
        r#"def Mesh "Q"
{{
    uniform token subdivisionScheme = "none"
    {orientation}
    int[] faceVertexCounts = [{counts}]
    int[] faceVertexIndices = [{indices}]
    point3f[] points = {points}
    normal3f[] normals = {normals} (
        interpolation = "vertex"
    )
    texCoord2f[] primvars:{uvs} = {st} (
        interpolation = "vertex"
    )
    rel material:binding = </M>
    {mesh}
}}

def Material "M"
{{
    token outputs:surface.connect = </M/S.outputs:surface>
    {material}

    def Shader "S"
    {{
        uniform token info:id = "UsdPreviewSurface"
        normal3f inputs:normal.connect = </M/T.outputs:rgb>
        token outputs:surface
    }}
    {normal_map}
    {reader}
}}"#
    );
    let d = dir(name);
    let tilted = png(16, 16, |x, y| {
        [96 + (x * 4) as u8, 160 - (y * 4) as u8, 255, 255]
    });
    std::fs::write(d.join("tex.png"), tilted).unwrap();
    let mut settings = UsdSettings::default();
    settings.mesh.tangent_error_max = None;
    let a = cook_at(&d, &body, settings).unwrap_or_else(|e| panic!("{name}: {e}"));
    corner_tangents(&a, "u/mesh")
}

/// Position in model space and tangent of every corner of a mesh entry.
fn corner_tangents(a: &Archive, name: &str) -> Vec<(Vec3, [f32; 4])> {
    let info = MeshInfo::parse(&blob(a, name, 0)).unwrap();
    let origin = mesh_origin(a, name);
    let mut out = Vec::new();
    for p in &info.pages {
        let mut page = vec![0; p.resident_len as usize];
        orr_pack::mesh::decode_page(&blob(a, name, p.blob as usize), &mut page).unwrap();
        let view = PageView::new(&page, &info.header).unwrap();
        for i in 0..view.cluster_count() {
            let c = view.cluster(i);
            for v in 0..u32::from(c.vertex_count) {
                let at = Vec3::from(view.position(&c, v)) + origin;
                out.push((at, view.tangent(&c, v).expect("tangents")));
            }
        }
    }
    out
}

fn assert_tangents(got: &[(Vec3, [f32; 4])], want: impl Fn(Vec3) -> Option<[f32; 4]>) {
    assert!(!got.is_empty());
    for (at, t) in got {
        let want = want(*at).unwrap_or_else(|| panic!("no tangent wanted at {at}"));
        let dir = Vec3::from_slice(&want).normalize();
        assert!(
            Vec3::from_slice(t).dot(dir) > 0.9999 && t[3] == want[3],
            "at {at}: {t:?} want {want:?}"
        );
    }
}

/// The tangent `NormalTangentMirrorTest` stores at `at`, with `place` taking its positions and
/// tangents where the model puts them.
fn published(at: Vec3, place: impl Fn(Vec3) -> Vec3) -> Option<[f32; 4]> {
    let (p, _, _, t, _) = tangent_quads::arrays();
    let k = p
        .iter()
        .position(|&q| place(q.into()).abs_diff_eq(at, 2e-3))?;
    let v = place(Vec3::from_slice(&t[k]));
    Some([v.x, v.y, v.z, t[k][3]])
}

/// PS `frame:stPrimvarName`: "Mikktspace or similar is recommended for consistency". The
/// tangents `NormalTangentMirrorTest` publishes, from uvs USD flips, left-handed winding included.
#[test]
fn unstated_tangents_are_mikktspaces_on_either_winding() {
    let want = |at| published(at, |p| p);
    assert_tangents(&framed("frame-mikk", "", "", false), want);
    assert_tangents(&framed("frame-left", "", "", true), want);
}

/// A mesh's own space holds its tangents, and a transform reaches them as it reaches `points`:
/// a mirror turns them with the surface and negates their sign.
#[test]
fn a_mirroring_transform_negates_the_tangent_sign() {
    let mirrored = r#"double3 xformOp:scale = (-1, 1, 1)
    uniform token[] xformOpOrder = ["xformOp:scale"]"#;
    let flip = |v: Vec3| v * Vec3::new(-1.0, 1.0, 1.0);
    let got = framed("frame-mirror", mirrored, "", false);
    assert_tangents(&got, |at| {
        published(at, flip).map(|[x, y, z, w]| [x, y, z, -w])
    });
}

/// PS `frame:tangentsPrimvarName`, default "tangents", and `frame:binormalsPrimvarName`, default
/// "binormals": the file's frame stands over MikkTSpace, and the binormal gives its handedness.
/// A stage of a two-triangle mesh on `Plain`, whose subset binds faces `faces` to normal-mapped
/// `M`, and a plain triangle `Other` beside it; `M` says `frame` and the mesh holds `mesh`.
fn subset_stage(faces: &str, frame: &str, mesh: &str) -> String {
    let normal_map = texture("T", RAW);
    format!(
        r#"def Mesh "Two"
{{
    uniform token subdivisionScheme = "{mesh}"
    int[] faceVertexCounts = [3, 3]
    int[] faceVertexIndices = [0, 1, 2, 2, 1, 3]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
    texCoord2f[] primvars:st = [(0, 0), (1, 0), (0, 1), (1, 1)] (
        interpolation = "vertex"
    )
    rel material:binding = </Plain>

    def GeomSubset "Mapped"
    {{
        uniform token elementType = "face"
        uniform token familyName = "materialBind"
        int[] indices = [{faces}]
        rel material:binding = </M>
    }}
}}

def Mesh "Other"
{{
    {TRIANGLE}
    rel material:binding = </Plain>
}}

def Material "Plain"
{{
    token outputs:surface.connect = </Plain/S.outputs:surface>

    def Shader "S"
    {{
        uniform token info:id = "UsdPreviewSurface"
        token outputs:surface
    }}
}}

def Material "M"
{{
    token outputs:surface.connect = </M/S.outputs:surface>
    {frame}

    def Shader "S"
    {{
        uniform token info:id = "UsdPreviewSurface"
        normal3f inputs:normal.connect = </M/T.outputs:rgb>
        token outputs:surface
    }}
    {normal_map}
    {READER}
}}"#
    )
}

/// The cook of `stage`, keeping its tangents, and its warnings.
fn cook_with_warnings(
    d: &std::path::Path,
    stage: &str,
    subdivision: Subdivision,
) -> (Archive, Vec<String>) {
    std::fs::write(d.join("tex.png"), png(4, 4, |_, _| [96, 160, 255, 255])).unwrap();
    let mut settings = UsdSettings::default();
    settings.mesh.tangent_error_max = None;
    settings.subdivision = subdivision;
    cook_and_warn(d, HEAD, stage, settings).unwrap()
}

/// A material only a subset binds reads tangents, which every mesh of its model then carries.
#[test]
fn a_subsets_material_gives_its_model_tangents() {
    let d = dir("subset-tangents");
    let (a, _) = cook_with_warnings(&d, &subset_stage("1", "", "none"), Subdivision::Hull);
    assert!(!corner_tangents(&a, "u/mesh").is_empty());
}

/// A frame on uvs a mesh doesn't author warns for a material a face draws with, and only then.
#[test]
fn a_frame_on_unauthored_uvs_warns_for_a_material_a_face_uses() {
    let d = dir("subset-frame-warning");
    let frame = r#"token inputs:frame:stPrimvarName = "elsewhere""#;
    let warned = |faces: &str| {
        let stage = subset_stage(faces, frame, "none");
        let (_, warnings) = cook_with_warnings(&d, &stage, Subdivision::Hull);
        let says = |w: &&String| w.contains("tangents follow elsewhere");
        warnings.iter().filter(says).count()
    };
    assert_eq!(warned("1"), 1);
    assert_eq!(warned(""), 0, "no face draws with it");
}

/// Stated tangents on a cage warn once, however many materials it draws with and whatever else
/// the model holds.
#[test]
fn tangents_on_a_cage_warn_that_they_are_not_read() {
    let d = dir("cage-tangents-warning");
    let stage = subset_stage("1", "", "catmullClark").replace(
        "rel material:binding = </Plain>\n\n    def GeomSubset",
        "vector3f[] primvars:tangents = [(0, 1, 0)] (\n        interpolation = \"constant\"\n    \
         )\n    rel material:binding = </Plain>\n\n    def GeomSubset",
    );
    for subdivision in [Subdivision::Cage, Subdivision::Refined] {
        let (_, warnings) = cook_with_warnings(&d, &stage, subdivision);
        let says = |w: &&String| w.contains("on a subdivision cage is not read");
        assert_eq!(warnings.iter().filter(says).count(), 1, "{warnings:?}");
    }
}

/// A tangent's declared type says how wide it is: four components hold a bitangent sign last,
/// also where their count divides by three.
#[test]
fn four_component_tangents_state_their_sign() {
    for w in [1.0f32, -1.0] {
        let want = |_: Vec3| Some([0.0, 1.0, 0.0, w]);
        let each = vec![format!("(0, 1, 0, {w})"); 12].join(", ");
        for tangents in [
            format!(
                "float4[] primvars:tangents = [(0, 1, 0, {w})] (\n interpolation = \"constant\"\n)"
            ),
            format!("float4[] primvars:tangents = [{each}] (\n interpolation = \"vertex\"\n)"),
            format!(
                "float[] primvars:tangents = [0, 1, 0, {w}] (\n elementSize = 4\n interpolation = \"constant\"\n)"
            ),
        ] {
            assert_tangents(&framed("frame-four", &tangents, "", false), want);
        }
    }
}

#[test]
fn frame_primvars_state_tangents_and_their_handedness() {
    let primvars = |tangents: &str, binormals: &str, y: f32| {
        format!(
            r#"vector3f[] primvars:{tangents} = [(0, 1, 0)] (
        interpolation = "constant"
    )
    vector3f[] primvars:{binormals} = [({y}, 0, 0)] (
        interpolation = "constant"
    )"#
        )
    };
    // The third quad faces -z, where cross(n, t) runs +x.
    let z = |at: Vec3| at.z < -0.005;
    let want = |w: f32| move |at: Vec3| Some([0.0, 1.0, 0.0, if z(at) { -w } else { w }]);
    let got = framed(
        "frame-stated",
        &primvars("tangents", "binormals", -1.0),
        "",
        false,
    );
    assert_tangents(&got, want(1.0));
    let got = framed(
        "frame-left-stated",
        &primvars("tangents", "binormals", 1.0),
        "",
        false,
    );
    assert_tangents(&got, want(-1.0));

    let names = r#"string inputs:frame:tangentsPrimvarName = "t2"
    string inputs:frame:binormalsPrimvarName = "b2""#;
    assert_tangents(
        &framed("frame-named", &primvars("t2", "b2", -1.0), names, false),
        want(1.0),
    );
}

/// PS `frame:stPrimvarName`: "Name of the texture coordinate to be use to calculate the tangent
/// frame".
#[test]
fn the_frames_st_primvar_can_differ_from_the_textures() {
    let (_, _, uv, _, _) = tangent_quads::arrays();
    let st = usd_list(uv.iter().map(|&[u, v]| [1.0 - u, 1.0 - v]));
    let mirrored = format!(
        r#"texCoord2f[] primvars:frame_st = {st} (
        interpolation = "vertex"
    )"#
    );
    let material = r#"string inputs:frame:stPrimvarName = "frame_st""#;
    let got = framed("frame-st", &mirrored, material, false);
    assert_tangents(&got, |at| {
        published(at, |p| p).map(|[x, y, z, w]| [-x, -y, -z, -w])
    });
    // A mesh without the named primvar falls back on the first set.
    let got = framed("frame-st-absent", "", material, false);
    assert_tangents(&got, |at| published(at, |p| p));
    // Unstated on a mesh without the first set, it is the one the normal map reads.
    let got = framed_on("map", "frame-st-map", "", "", false);
    assert_tangents(&got, |at| published(at, |p| p));
}

/// MaterialX `tangent`: "The index of the texcoord space to use to compute the tangent vector",
/// through a `normalmap`'s `tangent` input; by default `Tworld`, index 0, whichever set the image
/// reads.
#[test]
fn a_normalmaps_tangent_node_picks_the_uv_set() {
    let (p, n, uv, _, idx) = tangent_quads::arrays();
    let counts = vec!["3"; idx.len() / 3].join(", ");
    let indices = idx
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let (points, normals) = (usd_list(p), usd_list(n));
    let st = usd_list(uv.iter().map(|&[u, v]| [u, 1.0 - v]));
    let other = usd_list(uv.iter().map(|&[u, v]| [1.0 - u, 1.0 - v]));
    let stage = |tangent: &str, input: &str| {
        format!(
            r#"def Mesh "Q"
{{
    uniform token subdivisionScheme = "none"
    int[] faceVertexCounts = [{counts}]
    int[] faceVertexIndices = [{indices}]
    point3f[] points = {points}
    normal3f[] normals = {normals} (
        interpolation = "vertex"
    )
    texCoord2f[] primvars:st = {st} (
        interpolation = "vertex"
    )
    texCoord2f[] primvars:st1 = {other} (
        interpolation = "vertex"
    )
    rel material:binding = </M>
}}

def Material "M"
{{
    token outputs:mtlx:surface.connect = </M/S.outputs:out>

    def Shader "S"
    {{
        uniform token info:id = "ND_open_pbr_surface_surfaceshader"
        vector3f inputs:geometry_normal.connect = </M/N.outputs:out>
        token outputs:out
    }}
    def Shader "N"
    {{
        uniform token info:id = "ND_normalmap"
        vector3f inputs:in.connect = </M/I.outputs:out>
        {input}
        vector3f outputs:out
    }}
    def Shader "I"
    {{
        uniform token info:id = "ND_image_vector3"
        asset inputs:file = @tex.png@
        vector3f outputs:out
    }}
    {tangent}
}}"#
        )
    };
    let tilted = png(16, 16, |x, y| {
        [96 + (x * 4) as u8, 160 - (y * 4) as u8, 255, 255]
    });
    let run = |name: &str, body: &str| {
        let d = dir(name);
        std::fs::write(d.join("tex.png"), &tilted).unwrap();
        let mut settings = UsdSettings {
            uv1: Some("st1".into()),
            ..UsdSettings::default()
        };
        settings.mesh.tangent_error_max = None;
        let a = cook_at(&d, body, settings).unwrap_or_else(|e| panic!("{name}: {e}"));
        corner_tangents(&a, "u/mesh")
    };
    assert_tangents(&run("mtlx-tworld", &stage("", "")), |at| {
        published(at, |p| p)
    });
    let node = r#"def Shader "T"
    {
        uniform token info:id = "ND_tangent_vector3"
        int inputs:index = 1
        vector3f outputs:out
    }"#;
    let input = "vector3f inputs:tangent.connect = </M/T.outputs:out>";
    assert_tangents(&run("mtlx-tangent", &stage(node, input)), |at| {
        published(at, |p| p).map(|[x, y, z, w]| [-x, -y, -z, -w])
    });
    // Without a primvar for set 1, set 0 stands in for it.
    let d = dir("mtlx-tangent-unset");
    std::fs::write(d.join("tex.png"), &tilted).unwrap();
    let settings = UsdSettings::default();
    let (a, warnings) = cook_and_warn(&d, HEAD, &stage(node, input), settings).unwrap();
    assert_eq!(material(&a).frame_uv, Material::FRAME_UV0);
    assert!(
        warnings.iter().any(|w| w.contains("follow uv set 1")),
        "{warnings:?}"
    );
}

/// PS `normal`: "properly scaled and ready to be consumed as a tangent space normal"; the (2, -1)
/// pair is a must only for 8-bit textures, so half strength and other pairs are authored meaning.
#[test]
fn a_normal_texture_reads_through_any_scale_and_bias() {
    // A red and green of 0.75 and blue of 1.
    let tilted = png(8, 8, |x, _| [191 + (x % 2) as u8, 191, 255, 255]);
    for (name, inputs, want) in [
        (
            "encoded",
            "float4 inputs:scale = (2, 2, 2, 1)\n float4 inputs:bias = (-1, -1, -1, 0)",
            0.5,
        ),
        (
            "half-strength",
            "float4 inputs:scale = (1, 1, 2, 1)\n float4 inputs:bias = (-0.5, -0.5, -1, 0)",
            0.25,
        ),
        (
            "as-stored",
            "float4 inputs:scale = (1, 1, 1, 1)\n float4 inputs:bias = (-0.5, -0.5, 0, 0)",
            0.25,
        ),
    ] {
        let body = previewed(
            "normal3f inputs:normal.connect = </M/T.outputs:rgb>",
            &format!(
                "{}\n{READER}",
                texture(
                    "T",
                    &format!("token inputs:sourceColorSpace = \"raw\"\n {inputs}")
                )
            ),
            ST,
        );
        let a = shaded(&format!("normal-{name}"), &body, &tilted);
        let m = material(&a);
        let x = normal_x(&a, &m);
        // The cook stores unit normals, so the tilt reads against the vector's length.
        let n = Vec3::new(want, want, 1.0).normalize();
        assert!((x - n.x).abs() < 0.03, "{name}: {x} {}", n.x);
    }
}

/// PS's clearcoat lies on the surface's normal, normal map included: OpenPBR's coat reads the
/// same map as its own normal, cooked alike.
#[test]
fn a_preview_coat_shades_on_the_normal_map() {
    let tilted = png(16, 16, |x, y| {
        [96 + (x * 4) as u8, 160 - (y * 4) as u8, 255, 255]
    });
    let body = previewed(
        "normal3f inputs:normal.connect = </M/T.outputs:rgb>
 float inputs:clearcoat = 1",
        &format!(
            "{}
{READER}",
            texture(
                "T",
                "token inputs:sourceColorSpace = \"raw\"
 float4 inputs:scale = (2, 2, 2, 1)
 float4 inputs:bias = (-1, -1, -1, 0)"
            )
        ),
        ST,
    );
    let a = shaded("preview-coat-normal", &body, &tilted);
    let m = material(&a);
    let (base, coat) = (m.textures[slot::NORMAL], m.textures[slot::COAT_NORMAL]);
    assert_ne!(coat.texture, AssetId::NONE);
    assert_eq!((coat.uv_set, coat.wrap), (base.uv_set, base.wrap));
    assert_eq!(
        m.uv_transforms[slot::COAT_NORMAL],
        m.uv_transforms[slot::NORMAL]
    );
    let blobs = |s: usize| {
        let e = a.find(m.textures[s].texture).unwrap();
        a.blobs(e).iter().map(|b| read(&a, b)).collect::<Vec<_>>()
    };
    assert_eq!(
        blobs(slot::COAT_NORMAL),
        blobs(slot::NORMAL),
        "the same texels"
    );
}

/// The mean x of the first texels of a bound normal map.
fn normal_x(a: &Archive, m: &Material) -> f32 {
    let e = a.find(m.textures[slot::NORMAL].texture).expect("bound");
    let blobs = a.blobs(e);
    let info = TextureInfo::parse(&read(a, &blobs[0])).unwrap();
    let h = info.header;
    let bytes = info
        .mip_texels(&read(a, &blobs[h.mip_blob(0)]), 0, 0)
        .unwrap();
    assert_eq!(h.vk_format, orr_pack::texture::vk::BC5_SNORM);
    let mut px = [0u8; 32];
    bcdec_rs::bc5(&bytes[..16], &mut px, 8, true);
    let xy = px.as_chunks::<2>().0;
    let snorm = |v: u8| (f32::from(v.cast_signed()) / 127.0).max(-1.0);
    let sum: f32 = xy
        .iter()
        .map(|t| orr_pack::texture::normal::decode(t.map(snorm))[0])
        .sum();
    sum / xy.len() as f32
}

/// PS `normal` and `displacement` are ordinary inputs: a constant one holds across the surface.
#[test]
fn constant_normal_and_displacement_apply() {
    let a = cook(
        "constant-normal",
        &previewed("normal3f inputs:normal = (0.6, 0, 0.8)", "", ""),
    );
    let m = material(&a);
    assert!((normal_x(&a, &m) - 0.6).abs() < 0.02);

    let a = cook(
        "default-normal",
        &previewed("normal3f inputs:normal = (0, 0, 1)", "", ""),
    );
    assert_eq!(material(&a).textures[slot::NORMAL].texture, AssetId::NONE);

    let a = cook(
        "constant-displacement",
        &previewed("float inputs:displacement = 0.25", "", ""),
    );
    let m = material(&a);
    assert_ne!(m.textures[slot::DISPLACEMENT].texture, AssetId::NONE);
    assert_eq!(m.displacement_offset, 0.25);
    assert_eq!(m.displacement_scale, 0.0);
    assert_eq!((m.displacement_min, m.displacement_max), (0.25, 0.25));
}

/// `body` on a stage in centimeters, with `image` as `tex.png`.
fn cook_centimeters(name: &str, body: &str, image: &[u8]) -> Archive {
    let d = dir(name);
    std::fs::write(d.join("tex.png"), image).unwrap();
    let head = "#usda 1.0\n(\n    metersPerUnit = 0.01\n    upAxis = \"Y\"\n)\n";
    cook_stage(&d, head, body, UsdSettings::default()).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// A triangle bound to a Material `M` of `outputs` and `prims`.
fn mtlx_material(outputs: &str, prims: &str) -> String {
    format!(
        r#"def Mesh "Tri"
{{
    {TRIANGLE}
    {ST}
    rel material:binding = </M>
}}

def Material "M"
{{
    {outputs}
    {prims}
}}"#
    )
}

fn open_pbr(inputs: &str) -> String {
    format!(
        r#"def Shader "S"
    {{
        uniform token info:id = "ND_open_pbr_surface_surfaceshader"
        {inputs}
        token outputs:out
    }}"#
    )
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-6 * b.abs().max(1.0)
}

/// `ND_extract_matrix33` reads a `matrix33` and gives a `vector3`, so its id names its input where
/// other ids name their output, and a `matrix3d` value holds the matrix.
#[test]
fn a_matrix_row_extracts_through_node_definition_ids() {
    let inputs = "float inputs:specular_roughness.connect = </M/E.outputs:out>";
    let prims = format!(
        r#"{}
    def Shader "R"
    {{
        uniform token info:id = "ND_extract_matrix33"
        matrix3d inputs:in = ((1, 2, 3), (0.4, 0.5, 0.6), (7, 8, 9))
        int inputs:index = 1
        vector3f outputs:out
    }}
    def Shader "E"
    {{
        uniform token info:id = "ND_extract_vector3"
        vector3f inputs:in.connect = </M/R.outputs:out>
        int inputs:index = 2
        float outputs:out
    }}"#,
        open_pbr(inputs)
    );
    let surface = "token outputs:mtlx:surface.connect = </M/S.outputs:out>";
    let body = mtlx_material(surface, &prims);
    let m = material(&cook_centimeters("matrix-row", &body, &[]));
    assert!(near(m.specular_roughness, 0.6), "{}", m.specular_roughness);
}

/// A `convert` id names the type it reads and the type it gives, as `ND_convert_color4_color3`,
/// and the type read picks what an unconnected `in` holds: `ND_convert_color3_vector4` reads the
/// color (0, 0, 0), whose fourth channel "is populated with 1".
#[test]
fn a_convert_reads_the_types_its_definition_id_names() {
    let inputs = "color3f inputs:base_color.connect = </M/C.outputs:out>
        float inputs:specular_roughness.connect = </M/E.outputs:out>";
    let prims = format!(
        r#"{}
    def Shader "I"
    {{
        uniform token info:id = "ND_image_color4"
        asset inputs:file = @tex.png@
        color4f outputs:out
    }}
    def Shader "C"
    {{
        uniform token info:id = "ND_convert_color4_color3"
        color4f inputs:in.connect = </M/I.outputs:out>
        color3f outputs:out
    }}
    def Shader "V"
    {{
        uniform token info:id = "ND_convert_color3_vector4"
        float4 outputs:out
    }}
    def Shader "E"
    {{
        uniform token info:id = "ND_extract_vector4"
        float4 inputs:in.connect = </M/V.outputs:out>
        int inputs:index = 3
        float outputs:out
    }}"#,
        open_pbr(inputs)
    );
    let surface = "token outputs:mtlx:surface.connect = </M/S.outputs:out>";
    let body = mtlx_material(surface, &prims);
    let image = png(4, 4, |x, y| [(x * 60) as u8, (y * 60) as u8, 100, 255]);
    let m = material(&cook_centimeters("convert-ids", &body, &image));
    assert_ne!(m.textures[slot::BASE_COLOR].texture, AssetId::NONE);
    assert_eq!(m.specular_roughness, 1.0);
}

/// OpenPBR Metadata: "If no unit is given, the length is assumed to be in centimeters", and
/// `thin_film_thickness` "is always in micrometers". A stage's `metersPerUnit` is the unit of its
/// geometry, not of these parameters.
#[test]
fn open_pbr_lengths_read_in_centimeters_on_any_stage() {
    let surface = "token outputs:mtlx:surface.connect = </M/S.outputs:out>";
    let inputs = "float inputs:transmission_depth = 2
        float inputs:thin_film_weight = 1
        float inputs:thin_film_thickness = 0.5";
    let body = mtlx_material(surface, &open_pbr(inputs));
    for m in [
        material(&cook("meter-stage-lengths", &body)),
        material(&cook_centimeters("stage-lengths", &body, &[])),
    ] {
        assert!(near(m.transmission_depth, 0.02), "{}", m.transmission_depth);
        assert_eq!(m.thin_film_thickness, 500.0);
        assert!(near(m.subsurface_radius, 0.01), "{}", m.subsurface_radius);
    }

    let body = mtlx_material(surface, &open_pbr("float inputs:subsurface_radius = 3"));
    let m = material(&cook("meter-stage-radius", &body));
    assert!(near(m.subsurface_radius, 0.03), "{}", m.subsurface_radius);
}

/// PS `displacement` under the `metrics.h` metric: a height is a length of the mesh's space, in
/// stage units, which the stage's `metersPerUnit` takes to meters with the mesh's points. The
/// material holds stage units, the mesh's section the stage's scale as its frame, and the range
/// the cook measures and declares follows the material's scale and offset.
#[test]
fn displacement_reads_in_the_stage_metric() {
    let a = cook_centimeters(
        "stage-constant-displacement",
        &previewed("float inputs:displacement = 25", "", ""),
        &[],
    );
    let m = material(&a);
    assert!(near(m.displacement_offset, 25.0), "{m:?}");
    assert!(near(m.displacement_min, 25.0) && near(m.displacement_max, 25.0));
    let mesh = MeshInfo::parse(&blob(&a, "u/mesh", 0)).unwrap();
    let [frame] = mesh.frames[..] else {
        panic!("{:?}", mesh.frames)
    };
    let centimeter = Mat3::from_diagonal(Vec3::splat(0.01));
    assert!(
        Mat3::from_cols_array_2d(&frame).abs_diff_eq(centimeter, 1e-7),
        "{frame:?}"
    );

    let gradient = png(4, 1, |x, _| {
        let v = [0, 85, 170, 255][x as usize];
        [v, v, v, 255]
    });
    let remap = "float4 inputs:scale = (40, 40, 40, 1)
        float4 inputs:bias = (-10, -10, -10, 0)";
    let body = previewed(
        "float inputs:displacement.connect = </M/T.outputs:r>",
        &format!("{}\n{READER}", texture("T", remap)),
        ST,
    );
    let m = material(&cook_centimeters("stage-displacement", &body, &gradient));
    // The range widens by under a code so that a height of 0 falls on one.
    let code = |a: f32, b: f32| (a - b).abs() <= 40.0 / 65535.0;
    assert!(code(m.displacement_scale, 40.0), "{m:?}");
    assert!(code(m.displacement_offset, -10.0), "{m:?}");
    assert!(
        code(m.displacement_min, -10.0) && code(m.displacement_max, 30.0),
        "{m:?}"
    );

    let remap = "float4 inputs:scale = (2, 2, 2, 1)
        float4 inputs:bias = (1, 1, 1, 0)";
    let body = mtlx_material(
        "token outputs:mtlx:surface.connect = </M/S.outputs:out>
    token outputs:mtlx:displacement.connect = </M/D.outputs:out>",
        &format!(
            r#"{}
    def Shader "D"
    {{
        uniform token info:id = "ND_displacement_float"
        float inputs:displacement.connect = </M/T.outputs:r>
        float inputs:scale = 10
        token outputs:out
    }}
    {}
    {READER}"#,
            open_pbr(""),
            texture("T", remap),
        ),
    );
    let m = material(&cook_centimeters(
        "stage-mtlx-displacement",
        &body,
        &gradient,
    ));
    assert!(near(m.displacement_scale, 20.0), "{m:?}");
    assert!(near(m.displacement_offset, 10.0), "{m:?}");
}

/// PS `fallback`: "Fallback value used when texture can not be read", default (0, 0, 0, 1), with
/// `output = textureValue * scale + bias`; Storm's accessor applies scale and bias to it as well.
#[test]
fn a_texture_that_can_not_be_read_reads_its_fallback() {
    let unread = |inputs: &str, wired: &str, image: Option<&[u8]>| {
        let d = dir("fallback");
        if let Some(bytes) = image {
            std::fs::write(d.join("tex.png"), bytes).unwrap();
        }
        let prims = format!("{}\n{READER}", texture("T", inputs));
        let body = previewed(wired, &prims, ST);
        material(&cook_at(&d, &body, UsdSettings::default()).unwrap())
    };
    const FALLBACK: &str = "float4 inputs:fallback = (0.25, 0.5, 0.75, 0.125)";
    const DIFFUSE: &str = "color3f inputs:diffuseColor.connect = </M/T.outputs:rgb>";
    const ROUGH: &str = "float inputs:roughness.connect = </M/T.outputs:g>";

    let m = unread(FALLBACK, DIFFUSE, None);
    assert_eq!(m.textures[slot::BASE_COLOR].texture, AssetId::NONE);
    let base = rec709(m.base_color);
    assert!(near(base[0], 0.25) && near(base[2], 0.75), "{m:?}");

    // A file that resolves and doesn't decode can't be read either.
    let m = unread(FALLBACK, ROUGH, Some(b"not an image"));
    assert_eq!(m.textures[slot::ROUGHNESS].texture, AssetId::NONE);
    assert!(near(m.specular_roughness, 0.5), "{m:?}");

    let scaled = format!(
        "{FALLBACK}\nfloat4 inputs:scale = (1, 0.5, 1, 1)\nfloat4 inputs:bias = (0, 0.25, 0, 0)"
    );
    let m = unread(&scaled, ROUGH, None);
    assert!(near(m.specular_roughness, 0.5), "{m:?}");

    // A stated value past 0..1 is no texel, and reaches the scale whole.
    let past = "float4 inputs:fallback = (2, 2, 2, 1)\nfloat4 inputs:scale = (0.25, 0.25, 0.25, 1)";
    let m = unread(past, ROUGH, None);
    assert!(near(m.specular_roughness, 0.5), "{m:?}");
    assert!(near(unread(past, DIFFUSE, None).base_color[0], 0.5));

    // Stated colors aren't encoded, so a source color space leaves them be.
    let srgb = format!(
        r#"{FALLBACK}{}token inputs:sourceColorSpace = "sRGB""#,
        "\n"
    );
    let m = unread(&srgb, DIFFUSE, None);
    assert!(near(rec709(m.base_color)[0], 0.25), "{m:?}");

    let m = unread("", DIFFUSE, None);
    assert_eq!(m.base_color, [0.0; 3], "the fallback's default");
    let m = unread("", "float inputs:metallic.connect = </M/T.outputs:a>", None);
    assert!(near(m.metalness, 1.0), "the default's alpha is 1: {m:?}");

    // `file`'s own default is the empty string.
    let prims = format!(
        r#"def Shader "T"
    {{
        uniform token info:id = "UsdUVTexture"
        {FALLBACK}
        float outputs:g
    }}"#
    );
    let m = material(&cook("fallback-no-file", &previewed(ROUGH, &prims, ST)));
    assert!(near(m.specular_roughness, 0.5), "{m:?}");
}

/// PS `fallback` reads only while the texture can't: the file appearing later cooks it.
#[test]
fn a_fallback_stands_only_until_the_file_appears() {
    let d = dir("fallback-late");
    let prims = format!(
        "{}\n{READER}",
        texture("T", "float4 inputs:fallback = (0, 0.5, 0, 1)")
    );
    let body = previewed(
        "float inputs:roughness.connect = </M/T.outputs:g>",
        &prims,
        ST,
    );
    let path = d.join("stage.usda");
    std::fs::write(&path, format!("{HEAD}\n{body}")).unwrap();
    let out = d.join("out.orr");
    let cook_file = || {
        let manifest = Manifest {
            archives: vec![ArchiveSpec::new(
                Target::File(out.clone()),
                vec![AssetSpec {
                    name: "u".into(),
                    source: Source::Usd {
                        path: path.clone(),
                        settings: UsdSettings::default(),
                    },
                }],
            )],
        };
        orr_cook::cook(&manifest, &Default::default()).unwrap();
        material(&Archive::open(&out).unwrap())
    };
    assert!(near(cook_file().specular_roughness, 0.5));
    let varying = png(8, 8, |x, y| [(x * 32) as u8, (y * 32) as u8, 0, 255]);
    std::fs::write(d.join("tex.png"), varying).unwrap();
    assert_ne!(cook_file().textures[slot::ROUGHNESS].texture, AssetId::NONE);
}

/// A preview surface reading `tex.<UDIM>.png` in `d`, its `inputs` on the texture and `wired` on
/// the surface.
fn udim_stage(inputs: &str, wired: &str) -> String {
    let texture = texture("T", inputs).replace("@tex.png@", "@tex.<UDIM>.png@");
    previewed(wired, &format!("{texture}\n{READER}"), ST)
}

/// The tiles of the set slot `s` binds, as cell and mip 0 size.
fn tiles_of(a: &Archive, m: &Material, s: usize) -> Vec<([u16; 2], [u32; 2])> {
    let e = a.find(m.textures[s].texture).expect("bound");
    assert_eq!(e.class, Class::TextureTiles as u16);
    let set = TextureTiles::parse(&read(a, &a.blobs(e)[0])).unwrap();
    set.tiles
        .iter()
        .map(|t| {
            let e = a.find(t.texture).expect("a tile cooks");
            let h = TextureInfo::parse(&read(a, &a.blobs(e)[0])).unwrap().header;
            ([t.column, t.row], [h.width, h.height])
        })
        .collect()
}

/// PS `file`: "Mari UDIM substitution in *file* values uses the "<UDIM>" token"; the UDIM Tiling
/// Constraints: "a maximum of ten tiles in the U direction", "within the range [1001, 1100]".
/// Tile 1012 is u 1..2, v 1..2, and tiles keep their own sizes. A point on no tile names a file
/// that isn't there, so it reads `fallback`, through `scale` and `bias`.
#[test]
fn a_udim_file_reads_as_tiles_across_st() {
    let d = dir("udim");
    let varying = |w: u32| png(w, w, move |x, y| [(x * 8) as u8, (y * 8) as u8, 0, 255]);
    for (name, size) in [
        ("1001", 8),
        ("1002", 16),
        ("1012", 4),
        ("1101", 8),
        ("1000", 8),
    ] {
        std::fs::write(d.join(format!("tex.{name}.png")), varying(size)).unwrap();
    }
    let inputs = format!(
        "{RAW}\nfloat4 inputs:fallback = (0.25, 0.5, 0.75, 1)\n\
         float4 inputs:scale = (0.5, 0.5, 0.5, 1)\nfloat4 inputs:bias = (0.25, 0, 0, 0)"
    );
    let wired = "float inputs:roughness.connect = </M/T.outputs:r>";
    let body = udim_stage(&inputs, wired);
    let a = cook_at(&d, &body, UsdSettings::default()).unwrap();
    let m = material(&a);
    let got = tiles_of(&a, &m, slot::ROUGHNESS);
    let want = [([0, 0], [8; 2]), ([1, 0], [16; 2]), ([1, 1], [4; 2])];
    assert_eq!(got, want);
    let b = m.textures[slot::ROUGHNESS];
    assert_eq!(b.wrap, [wrap::CLAMP; 2], "no point lies past a tile's edge");
    assert!(near(b.outside[0], 0.375), "{b:?}");

    // A channel of one value on every tile still reads otherwise past them.
    std::fs::remove_file(d.join("tex.1002.png")).unwrap();
    std::fs::remove_file(d.join("tex.1012.png")).unwrap();
    let flat = png(8, 8, |_, _| [128, 128, 128, 255]);
    std::fs::write(d.join("tex.1001.png"), flat).unwrap();
    let a = cook_at(&d, &body, UsdSettings::default()).unwrap();
    assert_eq!(tiles_of(&a, &material(&a), slot::ROUGHNESS).len(), 1);
}

/// PS `fallback`, per tile: a tile that can't be read is a point's file that can't be, and with
/// none left the texture itself can't be.
#[test]
fn a_udim_set_reads_its_fallback_where_tiles_can_not_be_read() {
    let d = dir("udim-unread");
    let good = png(8, 8, |x, y| [(x * 32) as u8, (y * 32) as u8, 0, 255]);
    std::fs::write(d.join("tex.1001.png"), good).unwrap();
    std::fs::write(d.join("tex.1002.png"), b"not an image").unwrap();
    let inputs = format!("{RAW}\nfloat4 inputs:fallback = (0.25, 0.5, 0.75, 1)");
    let wired = "float inputs:roughness.connect = </M/T.outputs:g>";
    let body = udim_stage(&inputs, wired);
    let a = cook_at(&d, &body, UsdSettings::default()).unwrap();
    let m = material(&a);
    assert_eq!(tiles_of(&a, &m, slot::ROUGHNESS), [([0, 0], [8; 2])]);
    assert!(near(m.textures[slot::ROUGHNESS].outside[0], 0.5));

    std::fs::remove_file(d.join("tex.1001.png")).unwrap();
    let m = material(&cook_at(&d, &body, UsdSettings::default()).unwrap());
    assert_eq!(m.textures[slot::ROUGHNESS].texture, AssetId::NONE);
    assert!(near(m.specular_roughness, 0.5), "{m:?}");

    std::fs::remove_file(d.join("tex.1002.png")).unwrap();
    let m = material(&cook_at(&d, &body, UsdSettings::default()).unwrap());
    assert!(near(m.specular_roughness, 0.5), "no tile resolves: {m:?}");
}

/// A tile that appears later is a point's file that now resolves.
#[test]
fn a_udim_tile_appearing_cooks_the_set_again() {
    let d = dir("udim-late");
    let tile = png(8, 8, |x, y| [(x * 32) as u8, (y * 32) as u8, 0, 255]);
    std::fs::write(d.join("tex.1001.png"), &tile).unwrap();
    let body = udim_stage(RAW, "float inputs:roughness.connect = </M/T.outputs:r>");
    let path = d.join("stage.usda");
    std::fs::write(&path, format!("{HEAD}\n{body}")).unwrap();
    let out = d.join("out.orr");
    let tiles = || {
        let manifest = Manifest {
            archives: vec![ArchiveSpec::new(
                Target::File(out.clone()),
                vec![AssetSpec {
                    name: "u".into(),
                    source: Source::Usd {
                        path: path.clone(),
                        settings: UsdSettings::default(),
                    },
                }],
            )],
        };
        orr_cook::cook(&manifest, &Default::default()).unwrap();
        let a = Archive::open(&out).unwrap();
        tiles_of(&a, &material(&a), slot::ROUGHNESS).len()
    };
    assert_eq!(tiles(), 1);
    std::fs::write(d.join("tex.1002.png"), &tile).unwrap();
    assert_eq!(tiles(), 2);
}

/// A $16 \times 16$ grid of quads with `st` running 1/8 to 7/8 from `(s, t)`, under a preview
/// surface with `wired`, whose `T` reads `file` clamped.
fn grid_stage(file: &str, at: [f32; 2], wired: &str) -> String {
    grid_over(file, at, [0.125, 0.75], wired)
}

/// [`grid_stage`] with `st` running `span` from its start, for `span[1]` in all.
fn grid_over(file: &str, [s, t]: [f32; 2], span: [f32; 2], wired: &str) -> String {
    const N: usize = 16;
    let list = |f: &dyn Fn(usize, usize) -> String| {
        let at = (0..=N).flat_map(|y| (0..=N).map(move |x| (x, y)));
        at.map(|(x, y)| f(x, y)).collect::<Vec<_>>().join(", ")
    };
    let points = list(&|x, y| format!("({}, {}, 0)", x as f32 / 16.0, y as f32 / 16.0));
    let st = list(&|x, y| {
        let at = |o: f32, i: usize| o + span[0] + span[1] * i as f32 / N as f32;
        format!("({}, {})", at(s, x), at(t, y))
    });
    let quads = (0..N).flat_map(|y| (0..N).map(move |x| (x, y)));
    let indices = quads.map(|(x, y)| {
        let c = y * (N + 1) + x;
        format!("{}, {}, {}, {}", c, c + 1, c + N + 2, c + N + 1)
    });
    let indices = indices.collect::<Vec<_>>().join(", ");
    let counts = vec!["4"; N * N].join(", ");
    let texture = texture(
        "T",
        &format!("{RAW}\ntoken inputs:wrapS = \"clamp\"\ntoken inputs:wrapT = \"clamp\""),
    )
    .replace("@tex.png@", &format!("@{file}@"));
    format!(
        r#"def Mesh "Grid"
{{
    uniform token subdivisionScheme = "none"
    int[] faceVertexCounts = [{counts}]
    int[] faceVertexIndices = [{indices}]
    point3f[] points = [{points}]
    texCoord2f[] primvars:st = [{st}] (
        interpolation = "vertex"
    )
    rel material:binding = </M>
}}

def Material "M"
{{
    token outputs:surface.connect = </M/S.outputs:surface>

    def Shader "S"
    {{
        uniform token info:id = "UsdPreviewSurface"
        {wired}
        token outputs:surface
    }}
    {texture}
    {READER}
}}
"#
    )
}

/// Every blob of the mesh `stage` cooks.
fn mesh_blobs(d: &std::path::Path, stage: &str) -> Vec<Vec<u8>> {
    let a = cook_at(d, stage, UsdSettings::default()).unwrap();
    let e = a.find(AssetId::from_name("u/mesh")).expect("a mesh");
    a.blobs(e).iter().map(|b| read(&a, b)).collect()
}

/// Rings of alpha, so a grid cell can lie on either side of a cutoff or across it.
fn rings() -> Vec<u8> {
    png(64, 64, |x, y| {
        let (x, y) = (x as f32 - 31.5, y as f32 - 31.5);
        let v = if (x * x + y * y).sqrt() % 16.0 < 8.0 {
            255
        } else {
            0
        };
        [v, v, v, 255]
    })
}

/// A tile reads clamped, so inside it the mesh cook reads what it reads of the same image
/// clamped: micromaps, opaque triangles and all.
#[test]
fn a_mesh_on_one_tile_cooks_as_on_the_same_image() {
    let d = dir("udim-mesh-opacity");
    for file in ["tex.png", "tex.1001.png"] {
        std::fs::write(d.join(file), rings()).unwrap();
    }
    let wired = r#"float inputs:opacity.connect = </M/T.outputs:r>
        float inputs:opacityThreshold = 0.5"#;
    let image = mesh_blobs(&d, &grid_stage("tex.png", [0.0, 0.0], wired));
    let tiled = mesh_blobs(&d, &grid_stage("tex.<UDIM>.png", [0.0, 0.0], wired));
    assert_eq!(image, tiled);
}

const NORMAL: &str = "normal3f inputs:normal.connect = </M/T.outputs:rgb>";

/// The tangent check of a mesh in `stage`.
fn tangent_check(d: &std::path::Path, stage: &str) -> orr_cook::TangentReport {
    let path = d.join("stage.usda");
    std::fs::write(&path, format!("{HEAD}\n{stage}")).unwrap();
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: "u".into(),
                source: Source::Usd {
                    path,
                    settings: UsdSettings::default(),
                },
            }],
        )],
    };
    let cooked = orr_cook::cook(&manifest, &Default::default()).unwrap();
    let mut entries = cooked.report.assets.iter().flat_map(|a| &a.entries);
    let mesh = entries.find_map(|e| e.mesh.clone()).expect("a mesh");
    mesh.tangents.expect("a mesh with tangents")
}

/// A tile's normals weigh in the tangent check as the same image's do.
#[test]
fn the_tangent_check_reads_one_tile_as_the_same_image() {
    let d = dir("udim-mesh-normals");
    let normals = png(32, 32, |x, y| {
        [64 + (x * 4) as u8, 192 - (y * 4) as u8, 255, 255]
    });
    for file in ["tex.png", "tex.1001.png"] {
        std::fs::write(d.join(file), &normals).unwrap();
    }
    let check = |file: &str| tangent_check(&d, &grid_stage(file, [0.0, 0.0], NORMAL));
    let (image, tile) = (check("tex.png"), check("tex.<UDIM>.png"));
    assert!(image.angle_p99.is_some() && image.texels > 0, "{image:?}");
    assert_eq!(
        (image.angle_p99, image.texels, image.derived),
        (tile.angle_p99, tile.texels, tile.derived)
    );
}

/// Tiles weigh by the surface they cover, not their texels: tangents turned from the uvs show
/// only under a tilted normal, here on a small tile that covers half the mesh.
#[test]
fn the_tangent_check_weighs_tiles_by_the_surface_they_cover() {
    let d = dir("udim-mesh-normal-weights");
    let flat = png(512, 512, |_, _| [128, 128, 255, 255]);
    let tilted = png(4, 4, |_, _| [224, 128, 200, 255]);
    std::fs::write(d.join("tex.1001.png"), flat).unwrap();
    std::fs::write(d.join("tex.1002.png"), tilted).unwrap();
    let stage = grid_stage("tex.<UDIM>.png", [0.5, 0.0], NORMAL).replace(
        "rel material:binding",
        "float3[] primvars:tangents = [(0, 1, 0)] (\n        interpolation = \"constant\"\n    )\n    \
         rel material:binding",
    );
    let check = tangent_check(&d, &stage);
    assert!(
        !check.derived && check.angle_p99.unwrap() > 1.0,
        "{check:?}"
    );
}

const HEIGHT: &str = "float inputs:displacement.connect = </M/T.outputs:r>";

/// Settings that bake heights into the mesh.
fn baking() -> UsdSettings {
    let mut s = UsdSettings::default();
    s.mesh.displace_static = Some(StaticDisplacement {
        max_edge: 0.02,
        target_error: 0.0001,
    });
    s
}

/// Neither PS `displacement` ("displacement in the direction of the normal") nor MaterialX's
/// node names a space: a height is a length of the mesh's own space, which scales with it, as
/// Cycles, Karma and RenderMan read it. A transform the cook bakes into the vertices takes the
/// height with them, along the normal of the prim's space: twice as tall under a scale of 2, as
/// tall under a stretch along the surface, and three times under one of 3 across it, whichever way a
/// turn after the stretch faces the surface. A height that states no unit is in the stage's. A copy that scales stays a placement of the model, whose mesh
/// holds the height as stated.
#[test]
fn a_height_is_a_length_of_the_meshs_space() {
    let d = dir("displaced-scales");
    let surface = previewed("float inputs:displacement = 0.25", "", "");
    let material = &surface[surface.find("def Material").unwrap()..];
    let mesh = |name: &str, x: f32, scale: [f32; 3]| {
        format!(
            r#"def Mesh "{name}"
{{
    {TRIANGLE}
    rel material:binding = </M>
    double3 xformOp:translate = ({x}, 0, 0)
    float3 xformOp:scale = ({}, {}, {})
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
}}"#,
            scale[0], scale[1], scale[2]
        )
    };
    let meshes = [
        mesh("Even", 0.0, [2.0; 3]),
        mesh("Along", 10.0, [2.0, 1.0, 1.0]),
        mesh("Across", 20.0, [1.0, 1.0, 3.0]),
    ];
    // The turn takes the mesh's +z normal to -y.
    let turned = format!(
        r#"def Mesh "Turned"
{{
    {TRIANGLE}
    rel material:binding = </M>
    double3 xformOp:translate = (30, 0, 0)
    float xformOp:rotateX = 90
    float3 xformOp:scale = (1, 1, 3)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX", "xformOp:scale"]
}}"#
    );
    let a = cook_at(
        &d,
        &format!("{}\n\n{turned}\n\n{material}", meshes.join("\n\n")),
        baking(),
    )
    .unwrap();
    let points = corners(&a, "u/mesh");
    for (from, want) in [(0.0, 0.5), (10.0, 0.25), (20.0, 0.75)] {
        let on = points
            .iter()
            .filter(|c| (from..from + 5.0).contains(&c.0.x));
        let height = on.map(|c| c.0.z).fold(f32::MIN, f32::max);
        assert!((height - want).abs() < 1e-3, "at {from}: {height}");
    }
    let on = points.iter().filter(|c| (30.0..35.0).contains(&c.0.x));
    let lowest = on.map(|c| c.0.y).fold(f32::MAX, f32::min);
    assert!((lowest + 0.75).abs() < 1e-3, "turned: {lowest}");
    // A height that states no unit is in the stage's, as its points are.
    let centimeters = HEAD.replace("metersPerUnit = 1", "metersPerUnit = 0.01");
    let mut fine = baking();
    fine.mesh.position_step_log2 = -16;
    let a = cook_stage(&d, &centimeters, &surface, fine).unwrap();
    let height = corners(&a, "u/mesh")
        .iter()
        .map(|c| c.0.z)
        .fold(f32::MIN, f32::max);
    assert!((height - 0.0025).abs() < 1e-5, "{height}");

    let copies = format!(
        r#"def PointInstancer "I"
{{
    rel prototypes = [</I/Protos/P>]
    int[] protoIndices = [0, 0]
    point3f[] positions = [(0, 0, 0), (5, 0, 0)]
    float3[] scales = [(1, 1, 1), (2, 2, 2)]
    def Scope "Protos"
    {{
        def Mesh "P"
        {{
            {TRIANGLE}
            rel material:binding = </M>
        }}
    }}
}}

{material}"#
    );
    let a = cook_at(&d, &copies, baking()).unwrap();
    let height = corners(&a, &ModelName::source("P").mesh("u"))
        .iter()
        .map(|c| c.0.z)
        .fold(f32::MIN, f32::max);
    assert!((height - 0.25).abs() < 1e-3, "{height}");
    assert!(!has(
        &a,
        &ModelName::source("P").with(Derived::Baked(0)).mesh("u")
    ));
}

/// A height moves the object's points along the object's normals before its transform takes
/// them, so a crease's shared corner moves as its mean normal does in the prim's space: the
/// ridge of a roof stretched 2 upward rises by twice the height, as the bisector of its faces
/// does, though each face's own move tilts and is shorter.
#[test]
fn a_crease_under_a_stretch_moves_as_its_mean_normal_does() {
    let d = dir("displaced-crease");
    let surface = previewed("float inputs:displacement = 0.25", "", "");
    let material = &surface[surface.find("def Material").unwrap()..];
    let roof = format!(
        r#"def Mesh "Roof"
{{
    uniform token subdivisionScheme = "none"
    int[] faceVertexCounts = [4, 4]
    int[] faceVertexIndices = [0, 1, 2, 3, 1, 4, 5, 2]
    point3f[] points = [(-0.1, 0, 0), (0, 0, 0.1), (0, 0.1, 0.1), (-0.1, 0.1, 0), (0.1, 0, 0), (0.1, 0.1, 0)]
    normal3f[] normals = [(-0.70710677, 0, 0.70710677), (-0.70710677, 0, 0.70710677), (-0.70710677, 0, 0.70710677), (-0.70710677, 0, 0.70710677), (0.70710677, 0, 0.70710677), (0.70710677, 0, 0.70710677), (0.70710677, 0, 0.70710677), (0.70710677, 0, 0.70710677)] (
        interpolation = "faceVarying"
    )
    rel material:binding = </M>
    float3 xformOp:scale = (1, 1, 2)
    uniform token[] xformOpOrder = ["xformOp:scale"]
}}

{material}"#
    );
    let a = cook_at(&d, &roof, baking()).unwrap();
    let ridge = corners(&a, "u/mesh")
        .iter()
        .map(|c| c.0.z)
        .fold(f32::MIN, f32::max);
    assert!((ridge - 0.7).abs() < 1e-3, "{ridge}");
}

/// Nodes `displacement`: "the vector signature allows displacement in tangent/normal space using
/// (dPdu, dPdv, N) coordinates": x along u, y along t, and z along the normal. Each is a length of
/// the prim's space, which a stretch along u doubles in x alone.
#[test]
fn a_vector_displacement_bakes_along_the_uvs_and_the_normal() {
    let d = dir("vector-displacement");
    let outputs = "token outputs:mtlx:surface.connect = </M/S.outputs:out>
    token outputs:mtlx:displacement.connect = </M/D.outputs:out>";
    let prims = format!(
        r#"{}
    def Shader "D"
    {{
        uniform token info:id = "ND_displacement_vector3"
        vector3f inputs:displacement = (0.25, 0.5, 0.125)
        token outputs:out
    }}"#,
        open_pbr("")
    );
    let stage = mtlx_material(outputs, &prims);
    let stretched = stage.replace(
        "rel material:binding = </M>",
        r#"rel material:binding = </M>
    float3 xformOp:scale = (2, 1, 1)
    uniform token[] xformOpOrder = ["xformOp:scale"]"#,
    );
    for (stage, want) in [(stage, [0.25, 0.5, 0.125]), (stretched, [0.5, 0.5, 0.125])] {
        let a = cook_at(&d, &stage, baking()).unwrap();
        let lowest = |axis: usize| {
            let points = corners(&a, "u/mesh");
            points.iter().map(|c| c.0[axis]).fold(f32::MAX, f32::min)
        };
        let moved = Vec3::new(lowest(0), lowest(1), lowest(2));
        assert!(moved.abs_diff_eq(Vec3::from(want), 1e-3), "{moved:?}");
    }
}

/// `Version.cpp` reads a 1.38 `space` of `object`, so directions in the prim's own space, and a
/// default import bakes the prim's transform into one model: the map has to take the turn too, in
/// a copy of the material that a prim standing as it was doesn't need.
#[test]
fn an_object_space_map_turns_with_the_transform_baked_in() {
    let d = dir("object-space-baked");
    std::fs::write(
        d.join("tex.png"),
        png(2, 2, |x, y| [(x * 200) as u8, (y * 200) as u8, 200, 255]),
    )
    .unwrap();
    let surface = "token outputs:mtlx:surface.connect = </M/S.outputs:out>";
    let shader = open_pbr("float3 inputs:geometry_normal.connect = </M/N.outputs:out>");
    let prims = format!(
        r#"{shader}
    def Shader "I"
    {{
        uniform token info:id = "ND_image_vector3"
        asset inputs:file = @tex.png@
        float3 outputs:out
    }}
    def Shader "N"
    {{
        uniform token info:id = "ND_normalmap"
        float3 inputs:in.connect = </M/I.outputs:out>
        string inputs:space = "object"
        float3 outputs:out
    }}"#
    );
    let material = mtlx_material(surface, &prims);
    let material = &material[material.find("def Material").unwrap()..];
    let stage = format!(
        r#"def Xform "Turned"
{{
    double3 xformOp:rotateXYZ = (0, 0, 90)
    uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]

    def Mesh "A"
    {{
        {TRIANGLE}
        {ST}
        rel material:binding = </M>
    }}
}}

def Mesh "B"
{{
    {TRIANGLE}
    {ST}
    rel material:binding = </M>
}}

{material}"#
    );
    let a = cook_at(&d, &stage, UsdSettings::default()).unwrap();
    let model = ModelInfo::parse(&blob(&a, "u", 0)).unwrap();
    let frames: Vec<[[f32; 3]; 3]> = model
        .materials
        .iter()
        .map(|&m| {
            let e = a.find(m).unwrap();
            Material::from_bytes(&read(&a, &a.blobs(e)[0]))
                .unwrap()
                .object_frame
        })
        .collect();
    assert_eq!(frames.len(), 2, "one material as it was, one turned");
    assert!(frames.contains(&[[0.0; 3]; 3]));
    let turned = frames.iter().find(|f| **f != [[0.0; 3]; 3]).unwrap();
    // A quarter turn about z takes x to y: rows (0, -1, 0), (1, 0, 0), (0, 0, 1).
    let near_row = |r: usize, want: [f32; 3]| {
        (0..3).all(|c| (turned[r][c] + f32::from(r == c) - want[c]).abs() < 1e-5)
    };
    assert!(
        near_row(0, [0.0, -1.0, 0.0]) && near_row(1, [1.0, 0.0, 0.0]),
        "{turned:?}"
    );
}

/// Cluster bounds and baked heights read a tile as they read the same image clamped.
#[test]
fn heights_on_one_tile_cook_as_on_the_same_image() {
    let d = dir("udim-mesh-heights");
    for file in ["tex.png", "tex.1001.png"] {
        std::fs::write(d.join(file), rings()).unwrap();
    }
    let cooked = |file: &str, s: UsdSettings| {
        let a = cook_at(&d, &grid_stage(file, [0.0, 0.0], HEIGHT), s).unwrap();
        let e = a.find(AssetId::from_name("u/mesh")).expect("a mesh");
        a.blobs(e).iter().map(|b| read(&a, b)).collect::<Vec<_>>()
    };
    for settings in [UsdSettings::default, baking] {
        assert_eq!(
            cooked("tex.png", settings()),
            cooked("tex.<UDIM>.png", settings())
        );
    }
}

/// A quad over all of a tile has vertices on its edges, which read the tile their triangles lie
/// on and not the cells past them: heights bright at the edges, against a fallback of 0, bake and
/// bound as the same image's do.
#[test]
fn a_quad_over_a_whole_tile_cooks_as_on_the_same_image() {
    let d = dir("udim-mesh-whole-tile");
    let bright = png(64, 64, |x, y| {
        let (x, y) = (x as f32 - 31.5, y as f32 - 31.5);
        let v = if (x * x + y * y).sqrt() < 8.0 { 0 } else { 255 };
        [v, v, v, 255]
    });
    for file in ["tex.png", "tex.1001.png"] {
        std::fs::write(d.join(file), &bright).unwrap();
    }
    let cooked = |file: &str, s: UsdSettings| {
        let stage = grid_over(file, [0.0, 0.0], [0.0, 1.0], HEIGHT);
        let a = cook_at(&d, &stage, s).unwrap();
        let e = a.find(AssetId::from_name("u/mesh")).expect("a mesh");
        a.blobs(e).iter().map(|b| read(&a, b)).collect::<Vec<_>>()
    };
    for settings in [UsdSettings::default, baking] {
        assert!(cooked("tex.png", settings()) == cooked("tex.<UDIM>.png", settings()));
    }
}

/// Tiles of heights 64/255 and 191/255 side by side, past which the fallback reads 0.
fn stepped(name: &str) -> PathBuf {
    let d = dir(name);
    for (file, v) in [("tex.1001.png", 64), ("tex.1002.png", 191)] {
        std::fs::write(d.join(file), png(8, 8, |_, _| [v, v, v, 255])).unwrap();
    }
    d
}

const LOW: f32 = 64.0 / 255.0;
const HIGH: f32 = 191.0 / 255.0;

/// Clusters bound what the tiles under them read, and the fallback past them: a cluster on one
/// tile holds that tile's height alone, where the declared range would hold them all.
#[test]
fn cluster_bounds_follow_the_tiles_under_them() {
    let d = stepped("udim-mesh-bounds");
    let bounds = |at: [f32; 2]| {
        let stage = grid_stage("tex.<UDIM>.png", at, HEIGHT);
        let a = cook_at(&d, &stage, UsdSettings::default()).unwrap();
        let info = MeshInfo::parse(&blob(&a, "u/mesh", 0)).unwrap();
        let half = |b: u16| half::f16::from_bits(b).to_f32();
        let mut out = Vec::new();
        for p in &info.pages {
            let mut page = vec![0; p.resident_len as usize];
            orr_pack::mesh::decode_page(&blob(&a, "u/mesh", p.blob as usize), &mut page).unwrap();
            let view = PageView::new(&page, &info.header).unwrap();
            for i in 0..view.cluster_count() {
                let c = view.cluster(i);
                out.push((half(c.displacement_min), half(c.displacement_max)));
            }
        }
        out
    };
    let near = |a: f32, b: f32| (a - b).abs() < 0.01;
    let across = bounds([0.5, 0.0]);
    assert!(
        across.iter().any(|b| near(b.0, LOW) && near(b.1, LOW)),
        "{across:?}"
    );
    assert!(
        across.iter().any(|b| near(b.0, HIGH) && near(b.1, HIGH)),
        "{across:?}"
    );
    assert!(
        across.iter().any(|b| near(b.0, LOW) && near(b.1, HIGH)),
        "{across:?}"
    );
    assert!(
        across
            .iter()
            .all(|b| b.0 >= LOW - 0.01 && b.1 <= HIGH + 0.01)
    );
    let past = bounds([1.5, 0.0]);
    assert!(
        past.iter().any(|b| near(b.0, 0.0) && near(b.1, HIGH)),
        "{past:?}"
    );
}

/// One vertex on two tiles reads each tile's height from its triangles on that tile. The surface
/// stays closed, baked at their mean and welded at runtime, but it takes a step the tiles disagree
/// on, as across a uv seam.
#[test]
fn heights_differing_across_a_tile_edge_warn() {
    let d = stepped("udim-mesh-seam");
    let stage = grid_stage("tex.<UDIM>.png", [0.5, 0.0], HEIGHT);
    let (_, warnings) = cook_with_warnings(&d, &stage, Subdivision::Hull);
    assert!(
        warnings.iter().any(|w| w.contains("tile edge")),
        "{warnings:?}"
    );
}

/// Baked vertices take the height of the tile under them, and the fallback past the tiles.
#[test]
fn baked_heights_follow_the_tile_under_each_vertex() {
    let d = stepped("udim-mesh-bake");
    let heights = |at: [f32; 2]| {
        let stage = grid_stage("tex.<UDIM>.png", at, HEIGHT);
        let a = cook_at(&d, &stage, baking()).unwrap();
        corners(&a, "u/mesh")
    };
    for (p, _, uv) in heights([0.5, 0.0]) {
        if (uv[0] - 1.0).abs() > 1e-3 {
            let want = if uv[0] < 1.0 { LOW } else { HIGH };
            assert!((p.z - want).abs() < 0.01, "{p} at {uv:?}");
        }
    }
    for (p, _, uv) in heights([1.5, 0.0]) {
        if (uv[0] - 2.0).abs() > 1e-3 {
            let want = if uv[0] < 2.0 { HIGH } else { 0.0 };
            assert!((p.z - want).abs() < 0.01, "{p} at {uv:?}");
        }
    }
}

/// A mesh past every tile reads the fallback, which decides its triangles as one texel would.
#[test]
fn a_mesh_past_a_tile_reads_what_the_set_holds_there() {
    let d = dir("udim-mesh-missing");
    std::fs::write(d.join("tex.1001.png"), rings()).unwrap();
    let alpha_tested = |fallback: f32, at: [f32; 2]| {
        let wired = r#"float inputs:opacity.connect = </M/T.outputs:r>
        float inputs:opacityThreshold = 0.5"#;
        let stage = grid_stage("tex.<UDIM>.png", at, wired).replace(
            r#"token inputs:sourceColorSpace = "raw""#,
            &format!(
                "token inputs:sourceColorSpace = \"raw\"\nfloat4 inputs:fallback = ({fallback}, 0, 0, 1)"
            ),
        );
        let a = cook_at(&d, &stage, UsdSettings::default()).unwrap();
        let info = MeshInfo::parse(&blob(&a, "u/mesh", 0)).unwrap();
        let mut tested = 0;
        for p in &info.pages {
            let mut page = vec![0; p.resident_len as usize];
            orr_pack::mesh::decode_page(&blob(&a, "u/mesh", p.blob as usize), &mut page).unwrap();
            let view = PageView::new(&page, &info.header).unwrap();
            for i in 0..view.cluster_count() {
                let c = view.cluster(i);
                tested += u32::from(c.tri_count - c.alpha_first);
            }
        }
        tested
    };
    assert!(alpha_tested(1.0, [0.0, 0.0]) > 0, "rings cross the cutoff");
    // Tile 1002 has no file: past it the whole mesh reads the fallback.
    assert_eq!(
        alpha_tested(1.0, [1.0, 0.0]),
        0,
        "a passing fallback is opaque"
    );
    assert_eq!(alpha_tested(0.0, [1.0, 0.0]), 512, "a failing one is not");
}

/// Inputs packed into one texture share it tile by tile when they read the same cells, and a set
/// beside an image, or a set of other cells, keeps a texture of its own.
#[test]
fn inputs_share_tiles_only_at_the_same_cells() {
    let d = dir("udim-pack");
    let tile = png(8, 8, |x, y| [(x * 32) as u8, (y * 32) as u8, 0, 255]);
    for name in ["tex.1001", "tex.1002", "other.1001", "plain"] {
        std::fs::write(d.join(format!("{name}.png")), &tile).unwrap();
    }
    let reader =
        |name: &str, file: &str| texture(name, RAW).replace("@tex.png@", &format!("@{file}@"));
    let stage = |rough: &str, metal: &str| {
        let prims = format!("{}\n{}\n{READER}", reader("T", rough), reader("U", metal));
        previewed(
            "float inputs:roughness.connect = </M/T.outputs:r>\n\
             float inputs:metallic.connect = </M/U.outputs:g>",
            &prims,
            ST,
        )
    };
    let cooked = |rough: &str, metal: &str| {
        let body = stage(rough, metal);
        let a = cook_at(&d, &body, UsdSettings::default()).unwrap();
        let m = material(&a);
        let same = m.textures[slot::ROUGHNESS].texture == m.textures[slot::METALNESS].texture;
        (a, m, same)
    };
    let (a, m, same) = cooked("tex.<UDIM>.png", "tex.<UDIM>.png");
    assert!(same, "one set of two channels");
    assert_eq!(tiles_of(&a, &m, slot::ROUGHNESS).len(), 2);
    assert_eq!(m.textures[slot::METALNESS].channels, 1);
    let (a, m, same) = cooked("tex.<UDIM>.png", "other.<UDIM>.png");
    assert!(!same, "other cells");
    assert_eq!(tiles_of(&a, &m, slot::METALNESS).len(), 1);
    let (.., same) = cooked("tex.<UDIM>.png", "plain.png");
    assert!(!same, "a set and an image");
}

/// Where a slot's uv transform sends mesh uv `p`.
fn sampled(m: &Material, s: usize, p: [f32; 2]) -> [f32; 2] {
    let [a, b, c, d, e, f] = m.uv_transforms[s];
    [
        (1.0 + a) * p[0] + b * p[1] + c,
        d * p[0] + (1.0 + e) * p[1] + f,
    ]
}

/// PS `st`: an input with the default (0, 0), usually connected; `UsdPrimvarReader_float2`
/// `fallback`: "fallback value to be returned if geometry fetch failed"; per-reader transforms.
/// Mesh uvs and sampled uvs both count v from the top, st's t from the bottom.
#[test]
fn texture_coordinates_are_per_reader() {
    let base = "color3f inputs:diffuseColor.connect = </M/T.outputs:rgb>";
    let image = gradient();
    let near = |got: [f32; 2], want: [f32; 2]| {
        assert!(
            (got[0] - want[0]).abs() < 1e-5 && (got[1] - want[1]).abs() < 1e-5,
            "{got:?} {want:?}"
        );
    };
    let any = [0.3, 0.7];

    // Unconnected: st (0, 0), the image's bottom left.
    let body = previewed(
        base,
        r#"def Shader "T"
    {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @tex.png@
        float3 outputs:rgb
    }"#,
        ST,
    );
    let m = material(&shaded("st-unconnected", &body, &image));
    near(sampled(&m, slot::BASE_COLOR, any), [0.0, 1.0]);

    // An authored value.
    let body = previewed(
        base,
        r#"def Shader "T"
    {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @tex.png@
        float2 inputs:st = (0.25, 0.75)
        float3 outputs:rgb
    }"#,
        ST,
    );
    let m = material(&shaded("st-value", &body, &image));
    near(sampled(&m, slot::BASE_COLOR, any), [0.25, 0.25]);

    // A mesh without the primvar reads the reader's fallback, and one with it reads it.
    let reader = r#"def Shader "R"
    {
        uniform token info:id = "UsdPrimvarReader_float2"
        string inputs:varname = "st"
        float2 inputs:fallback = (0.5, 0.25)
        float2 outputs:result
    }"#;
    let prims = format!("{}\n{reader}", texture("T", ""));
    let body = previewed(base, &prims, "");
    let m = material(&shaded("st-fallback", &body, &image));
    near(sampled(&m, slot::BASE_COLOR, any), [0.5, 0.75]);
    let body = previewed(base, &prims, ST);
    let m = material(&shaded("st-primvar", &body, &image));
    near(sampled(&m, slot::BASE_COLOR, any), any);

    // An unset `varname` fetches nothing.
    let unnamed = reader.replace("string inputs:varname = \"st\"\n", "");
    let body = previewed(base, &format!("{}\n{unnamed}", texture("T", "")), ST);
    let m = material(&shaded("st-unnamed", &body, &image));
    near(sampled(&m, slot::BASE_COLOR, any), [0.5, 0.75]);

    // A point's normal map cooks, with no uv frame to turn its normal into.
    let body = previewed(
        "normal3f inputs:normal.connect = </M/T.outputs:rgb>",
        r#"def Shader "T"
    {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @tex.png@
        float4 inputs:scale = (2, 2, 2, 1)
        float4 inputs:bias = (-1, -1, -1, 0)
        float3 outputs:rgb
    }"#,
        ST,
    );
    let m = material(&shaded("st-point-normal", &body, &image));
    near(sampled(&m, slot::NORMAL, any), [0.0, 1.0]);

    // Two readers transform independently; t's flip conjugates each one.
    let transform = r#"def Shader "X"
    {
        uniform token info:id = "UsdTransform2d"
        float2 inputs:in.connect = </M/R.outputs:result>
        float2 inputs:scale = (2, 2)
        float inputs:rotation = 90
        float2 inputs:translation = (0.25, 0.5)
        float2 outputs:result
    }"#;
    let second = texture("U", "").replace("</M/R.outputs:result>", "</M/X.outputs:result>");
    let body = previewed(
        &format!("{base}\n float inputs:roughness.connect = </M/U.outputs:r>"),
        &format!("{}\n{second}\n{READER}\n{transform}", texture("T", "")),
        ST,
    );
    let a = shaded("st-two-transforms", &body, &image);
    let m = material(&a);
    near(sampled(&m, slot::BASE_COLOR, any), any);
    // st (0.3, 0.3) scales to (0.6, 0.6), turns to (-0.6, 0.6) and moves to (-0.35, 1.1).
    near(sampled(&m, slot::ROUGHNESS, any), [-0.35, -0.1]);
    // The quarter turn's cosine is 0, where an f32 one shears the doubled axes.
    assert_eq!(
        m.uv_transforms[slot::ROUGHNESS],
        [-1.0, 2.0, -1.75, -2.0, -1.0, 0.5]
    );
    for c in corners(&a, "u/mesh") {
        assert!(
            [[0.0, 1.0], [1.0, 1.0], [0.0, 0.0]].contains(&c.2),
            "the mesh keeps its own uvs: {:?}",
            c.2
        );
    }
}

/// PS `UsdPrimvarReader` and MaterialX `geompropvalue` name any primvar the mesh holds, not only
/// the cook's uv sets: a texture reads each through a set that nothing else of its material reads.
#[test]
fn texture_coordinates_read_any_primvar_a_mesh_holds() {
    let held = [
        ("st", [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        ("ripple", [[0.75, 0.0], [0.75, 0.5], [0.25, 0.0]]),
        ("wave", [[0.5, 0.25], [0.0, 0.25], [0.5, 1.0]]),
    ];
    let mesh = held.map(|(name, uvs)| {
        format!(
            "texCoord2f[] primvars:{name} = {} (interpolation = \"vertex\")",
            usd_list(uvs)
        )
    });
    let mesh = format!(
        "{}\ntexCoord2f[] primvars:still = [(0.25, 0.75)] (interpolation = \"constant\")
         float[] primvars:narrow = [1, 2, 3] (interpolation = \"vertex\")",
        mesh.join("\n")
    );
    let inputs = [
        ("diffuseColor", "color3f", "rgb", slot::BASE_COLOR),
        ("roughness", "float", "r", slot::ROUGHNESS),
        ("metallic", "float", "g", slot::METALNESS),
    ];
    let cook = |node: usize, names: &[&str]| {
        let (id, input) = [
            ("UsdPrimvarReader_float2", "varname"),
            ("ND_geompropvalue_vector2", "geomprop"),
        ][node];
        // It takes tangents.
        let mut surface = "normal3f inputs:normal = (0, 0.6, 0.8)\n".to_string();
        let mut prims = String::new();
        for (name, (field, ty, out, _)) in names.iter().zip(inputs) {
            surface += &format!("{ty} inputs:{field}.connect = </M/T_{field}.outputs:{out}>\n");
            let reader = format!("</M/R_{field}.outputs:result>");
            prims += &texture(&format!("T_{field}"), "").replace("</M/R.outputs:result>", &reader);
            prims += &format!(
                r#"
    def Shader "R_{field}"
    {{
        uniform token info:id = "{id}"
        string inputs:{input} = "{name}"
        float2 outputs:result
    }}
"#
            );
        }
        let name = format!("st-named-{node}-{}", names.join("-"));
        shaded_with(&name, &previewed(&surface, &prims, &mesh), &gradient())
    };
    for node in [0, 1] {
        for names in [
            &["ripple"][..],
            &["st", "ripple"],
            &["ripple", "wave"],
            &["still", "wave", "ripple"],
            &["narrow", "wave", "ripple"],
        ] {
            let a = cook(node, names).unwrap_or_else(|e| panic!("{names:?}: {e}"));
            let m = material(&a);
            if names.contains(&"wave") {
                // Tangents follow `st`, though neither uv set holds it.
                let tangents = corner_tangents(&a, "u/mesh");
                assert!(tangents.iter().all(|(_, t)| t[0] > 0.999), "{tangents:?}");
            }
            for (name, (.., slot)) in names.iter().zip(inputs) {
                let set = usize::from(m.textures[slot].uv_set);
                for (p, _, uv) in corners_of_set(&a, "u/mesh", set) {
                    let point = p.x as usize + 2 * p.y as usize;
                    let values = held.iter().find(|h| h.0 == *name);
                    let still = [0.25, 0.75].map(|x| if *name == "still" { x } else { 0.0 });
                    let [s, t] = values.map_or(still, |h| h.1[point]);
                    let got = sampled(&m, slot, uv);
                    assert!(
                        (got[0] - s).abs() < 1e-4 && (got[1] - (1.0 - t)).abs() < 1e-4,
                        "{names:?} {name} at {p}: {got:?}"
                    );
                }
            }
        }
        let e = cook(node, &["st", "ripple", "wave"]);
        let e = e.err().expect("three primvars in two sets").to_string();
        assert!(
            e.contains("/M") && e.contains("primvars wave besides"),
            "{e}"
        );
    }
}

/// PS lists float, float3, float4 and others among reader instantiations. A primvar that holds
/// one value for the mesh gives that value; a missing one the reader's `fallback`.
#[test]
fn constant_primvar_readers_feed_inputs() {
    let reader = |fallback: &str| {
        format!(
            r#"def Shader "C"
    {{
        uniform token info:id = "UsdPrimvarReader_float3"
        string inputs:varname = "displayColor"
        {fallback}
        float3 outputs:result
    }}"#
        )
    };
    let base = "color3f inputs:diffuseColor.connect = </M/C.outputs:result>";
    let a = cook(
        "reader-constant",
        &previewed(
            base,
            &reader(""),
            "color3f[] primvars:displayColor = [(0.25, 0.5, 0.75)]",
        ),
    );
    assert_eq!(material(&a).base_color, rec2020([0.25, 0.5, 0.75]));

    let a = cook(
        "reader-fallback",
        &previewed(
            base,
            &reader("float3 inputs:fallback = (0.5, 0.5, 0.25)"),
            "",
        ),
    );
    assert_eq!(material(&a).base_color, rec2020([0.5, 0.5, 0.25]));

    // An index picks its element whichever values it leaves out; one that misses them, or a
    // primvar of no numbers, is the fallback.
    let colors = "color3f[] primvars:displayColor = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]";
    for (name, primvar, want) in [
        (
            "indexed",
            format!("{colors}\n int[] primvars:displayColor:indices = [1]"),
            [0.0, 1.0, 0.0],
        ),
        (
            "index-past",
            format!("{colors}\n int[] primvars:displayColor:indices = [7]"),
            [0.5, 0.5, 0.25],
        ),
        (
            "string",
            "string primvars:displayColor = \"red\"".to_string(),
            [0.5, 0.5, 0.25],
        ),
    ] {
        let fallback = reader("float3 inputs:fallback = (0.5, 0.5, 0.25)");
        let a = cook(
            &format!("reader-{name}"),
            &previewed(base, &fallback, &primvar),
        );
        assert_eq!(material(&a).base_color, rec2020(want), "{name}");
    }

    // Two meshes of one material with different values take a material each.
    let body = format!(
        r#"{}

def Mesh "Other"
{{
    {TRIANGLE}
    rel material:binding = </M>
    color3f[] primvars:displayColor = [(1, 0, 0)]
}}"#,
        previewed(
            base,
            &reader(""),
            "color3f[] primvars:displayColor = [(0, 1, 0)]"
        ),
    );
    let a = cook("reader-two-meshes", &body);
    let model = ModelInfo::parse(&blob(&a, "u", 0)).unwrap();
    let colors: Vec<[f32; 3]> = model
        .materials
        .iter()
        .map(|&id| {
            let e = a.find(id).unwrap();
            Material::from_bytes(&read(&a, &a.blobs(e)[0]))
                .unwrap()
                .base_color
        })
        .collect();
    let (red, green) = (rec2020([1.0, 0.0, 0.0]), rec2020([0.0, 1.0, 0.0]));
    assert!(colors.contains(&red) && colors.contains(&green));
}

/// UsdSkel has no events, and the cook reads a clip's from the time samples of `orr:events` on its
/// animation, each the names of the events at its time.
#[test]
fn clips_take_events_from_time_samples() {
    let wave = |events: &str| {
        skinned(
            "",
            &format!(
                "def SkelAnimation \"Wave\" {{\n uniform token[] joints = [\"Root\"]\n {TRANSLATIONS}\n {ROTATIONS}\n {SCALES}\n {events}\n}}"
            ),
        )
    };
    for (kind, samples, want) in [
        (
            "token[]",
            r#"0: [], 5: ["step", "dust"], 10: ["land"]"#,
            &[("step", 0.5), ("dust", 0.5), ("land", 1.0)][..],
        ),
        ("string", r#"2.5: "step""#, &[("step", 0.25)]),
    ] {
        let events = format!("custom {kind} orr:events.timeSamples = {{ {samples} }}");
        let a = cook("clip-events", &wave(&events));
        let clip = posed(&a, &ModelName::source("Hero"), "Wave", 0.0).0;
        let got: Vec<_> = clip.events.iter().map(|e| (&*e.name, e.time)).collect();
        assert_eq!(got, want);
    }

    // Through an arc that moves and stretches time: the sample at 6 moves to 19.
    let d = dir("clip-events-moved");
    let layer = format!(
        "#usda 1.0\n( timeCodesPerSecond = 10 )\ndef SkelAnimation \"Wave\" {{\n uniform token[] joints = [\"Root\"]\n {TRANSLATIONS}\n {ROTATIONS}\n {SCALES}\n custom token orr:events.timeSamples = {{ 3: \"left\", 6: \"right\" }}\n}}"
    );
    std::fs::write(d.join("wave.usda"), layer).unwrap();
    let moved = r#"def "Wave" (references = @./wave.usda@</Wave> (offset = 10; scale = 1.5)) {}"#;
    let a = cook_at(&d, &skinned("", moved), UsdSettings::default()).unwrap();
    let clip = posed(&a, &ModelName::source("Hero"), "Wave", 0.0).0;
    let got: Vec<_> = clip.events.iter().map(|e| (&*e.name, e.time)).collect();
    assert_eq!(got, [("left", 0.45), ("right", 0.9)]);

    for (events, why) in [
        (r#"token[] orr:events = ["step"]"#, "no time samples"),
        (
            r#"token orr:events.timeSamples = { 11: "step" }"#,
            "outside its clip",
        ),
        (
            "float orr:events.timeSamples = { 5: 1 }",
            "not tokens or strings",
        ),
    ] {
        let body = wave(&format!("custom {events}"));
        let Err(e) = cook_at(&dir("clip-events"), &body, UsdSettings::default()) else {
            panic!("cooked {events}");
        };
        assert!(e.to_string().contains(why), "{e}");
    }
}

/// A joint an animation does not list holds its rest transform.
#[test]
fn a_clip_animates_the_joints_it_names() {
    let wave = format!(
        "def SkelAnimation \"Wave\" {{\n uniform token[] joints = [\"Root\"]\n {TRANSLATIONS}\n {ROTATIONS}\n {SCALES}\n}}"
    );
    let a = cook("clip-sparse", &skinned("", &wave));
    let clip = Clip::parse(
        &blob(&a, &ModelName::source("Hero").clip("u", "Wave"), 0),
        &blob(&a, &ModelName::source("Hero").clip("u", "Wave"), 1),
    )
    .unwrap();
    let skeleton =
        SkeletonInfo::parse(&blob(&a, &ModelName::source("Hero").skeleton("u"), 0)).unwrap();
    let mut pose = vec![Trs::IDENTITY; 2];
    clip.sample(clip.header.duration, &mut pose);
    assert!(Vec3::from(pose[0].translation).abs_diff_eq(Vec3::X, 1e-3));
    assert_eq!(pose[1].translation, skeleton.rest[1].translation);
    let q = Quat::from_array(pose[0].rotation);
    assert!(q.angle_between(Quat::IDENTITY) < 1e-3);
}

/// A `UsdPreviewSurface` whose `input` of `kind` reads `output` of `tex.png` as `color_space`,
/// repeating so that a flat image folds into its factor.
fn read_through(input: &str, kind: &str, output: &str, color_space: &str) -> String {
    previewed(
        &format!("{kind} inputs:{input}.connect = </M/T.outputs:{output}>"),
        &format!(
            "{}\n{READER}",
            texture(
                "T",
                &format!(
                    "token inputs:sourceColorSpace = \"{color_space}\"
 token inputs:wrapS = \"repeat\"
 token inputs:wrapT = \"repeat\""
                )
            )
        ),
        ST,
    )
}

/// PS `sourceColorSpace` `auto`: "Check for gamma/color space metadata in the texture file
/// itself; if metadata is indicative of sRGB, mark texture as sRGB. If no relevant metadata is
/// found, mark texture as sRGB if it is either 8-bit and has 3 channels or if it is 8-bit and has
/// 4 channels. Otherwise, do not mark texture as sRGB". The row of 8-bit RGB at gamma 1 is Hio's
/// reading (`stbImage.cpp`), which the text doesn't settle.
#[test]
fn auto_reads_file_metadata_then_channels_and_depth() {
    use png::BitDepth::{Eight, Sixteen};
    use png::ColorType::{Grayscale, Rgb};
    let (linear, srgb) = (128.0 / 255.0, orr_color::srgb_decode(128.0 / 255.0) as f32);
    let wide = [0x80u8, 0x80].repeat(3 * 64);
    let gray = [128u8; 64];
    let hint = tagged::gama(0.45455);
    let hint: &[(&[u8; 4], &[u8])] = &[(b"gAMA", &hint)];
    let one = tagged::gama(1.0);
    let rows: [(&str, Vec<u8>, f32); 6] = [
        ("rgb8", tagged::flat_rgb([128; 3], &[]), srgb),
        (
            "gray8",
            tagged::png((Grayscale, Eight), [8, 8], &gray, None, &[]),
            linear,
        ),
        (
            "rgb16",
            tagged::png((Rgb, Sixteen), [8, 8], &wide, None, &[]),
            linear,
        ),
        (
            "gray8_gamma",
            tagged::png((Grayscale, Eight), [8, 8], &gray, None, hint),
            srgb,
        ),
        (
            "rgb16_gamma",
            tagged::png((Rgb, Sixteen), [8, 8], &wide, None, hint),
            srgb,
        ),
        (
            "rgb8_gamma_1",
            tagged::flat_rgb([128; 3], &[(b"gAMA", &one)]),
            linear,
        ),
    ];
    let body = read_through("diffuseColor", "color3f", "rgb", "auto");
    for (name, image, want) in rows {
        let got = material(&shaded(&format!("auto_{name}"), &body, &image)).base_color[0];
        assert!((got - want).abs() < 2e-3, "{name}: {got}, not {want}");
    }
}

/// PS `sourceColorSpace` marks the file, whatever reads it, which is why its `normal` input asks
/// for `raw`: 188 into `roughness` is 0.503 under `auto` and `sRGB`, 0.737 under `raw`.
#[test]
fn the_color_space_holds_for_every_input_of_the_file() {
    let image = tagged::flat_rgb([188; 3], &[]);
    for (space, want) in [("auto", 0.503), ("sRGB", 0.503), ("raw", 188.0 / 255.0)] {
        let body = read_through("roughness", "float", "r", space);
        let name = format!("scalar_{}", space.to_lowercase());
        let got = material(&shaded(&name, &body, &image)).specular_roughness;
        assert!((got - want).abs() < 2e-3, "{space}: {got}, not {want}");
    }
}

/// `UsdImagingDataSourceAttributeColorSpace` reads a `UsdUVTexture` file by its authored
/// `inputs:sourceColorSpace`, `auto` included, and by the file's `colorSpace` metadata only where
/// that input is unauthored. PS `auto` reads what the image file states: here 8 bits of RGB with
/// no tag, so sRGB.
#[test]
fn file_metadata_stands_in_for_an_unauthored_source_space() {
    let image = tagged::flat_rgb([128; 3], &[]);
    let srgb = orr_color::srgb_decode(128.0 / 255.0) as f32;
    for (space, want) in [("auto", srgb), ("sRGB", srgb), ("", 128.0 / 255.0)] {
        let body = read_through("diffuseColor", "color3f", "rgb", "auto")
            .replace(
                "token inputs:sourceColorSpace = \"auto\"",
                &match space {
                    "" => String::new(),
                    s => format!("token inputs:sourceColorSpace = \"{s}\""),
                },
            )
            .replace(
                "@tex.png@",
                "@tex.png@ (
 colorSpace = \"lin_rec709_scene\"
)",
            );
        let name = format!(
            "metadata_{}",
            if space.is_empty() {
                "unauthored"
            } else {
                space
            }
            .to_lowercase()
        );
        let got = material(&shaded(&name, &body, &image)).base_color[0];
        assert!((got - want).abs() < 2e-3, "{space}: {got}, not {want}");
    }
}

/// AOUSD core 1.0.1 14.4.2: `colorSpace:name` "will set the source color space for all color
/// attributes and color-containing assets in the prim", and 14.4.3: one without a color space of
/// its own searches "up the hierarchy until a prim with ColorSpaceAPI is found". So a material's
/// space reaches the file of a texture inside it whose `sourceColorSpace` is unauthored, as
/// `UsdImagingDataSourceAttributeColorSpace` reads a `UsdUVTexture` file.
#[test]
fn an_inherited_color_space_stands_in_for_an_unauthored_source_space() {
    let image = tagged::flat_rgb([128; 3], &[]);
    let srgb = orr_color::srgb_decode(128.0 / 255.0) as f32;
    let named = "{\n    uniform token colorSpace:name = \"lin_rec709_scene\"";
    let applied = "(\n    prepend apiSchemas = [\"ColorSpaceAPI\"]\n)\n";
    // A prim that names a space without the schema applied names none.
    for (api, want) in [(applied, 128.0 / 255.0), ("", srgb)] {
        let body = read_through("diffuseColor", "color3f", "rgb", "auto")
            .replace("token inputs:sourceColorSpace = \"auto\"", "")
            .replace(
                "def Material \"M\"\n{",
                &format!("def Material \"M\" {api}{named}"),
            );
        let name = format!("inherited_space_{}", api.is_empty());
        let got = material(&shaded(&name, &body, &image)).base_color[0];
        assert!((got - want).abs() < 2e-3, "{api}: {got}, not {want}");
    }
}

/// PS `raw`: "Use texture data as it was read from the texture and do not mark it as using a
/// specific color space." Display P3 stated in a file stands under `auto` alone, `sRGB` naming the
/// space itself.
#[test]
fn raw_takes_nothing_from_the_file() {
    let image = tagged::varying_rgb(&[(b"cICP", &[12, 13, 0, 1])]);
    for (space, want) in [("raw", 0), ("sRGB", 0), ("auto", 1)] {
        let body = read_through("diffuseColor", "color3f", "rgb", space);
        let a = shaded(
            &format!("primaries_{}", space.to_lowercase()),
            &body,
            &image,
        );
        let e = a
            .find(material(&a).textures[slot::BASE_COLOR].texture)
            .unwrap();
        let info = TextureInfo::parse(&read(&a, &a.blobs(e)[0])).unwrap();
        assert_eq!(info.header.primaries, want, "{space}");
    }
}

/// Each corner of mesh entry `name`, in model space, with its cluster's part.
fn part_corners(a: &Archive, name: &str) -> Vec<(u16, Vec3)> {
    let info = MeshInfo::parse(&blob(a, name, 0)).unwrap();
    let origin = mesh_origin(a, name);
    let mut out = Vec::new();
    for p in &info.pages {
        let mut page = vec![0; p.resident_len as usize];
        orr_pack::mesh::decode_page(&blob(a, name, p.blob as usize), &mut page).unwrap();
        let view = PageView::new(&page, &info.header).unwrap();
        for i in 0..view.cluster_count() {
            let c = view.cluster(i);
            for t in 0..u32::from(c.tri_count) {
                for v in view.triangle(&c, t).map(u32::from) {
                    out.push((c.part, Vec3::from(view.position(&c, v)) + origin));
                }
            }
        }
    }
    out
}

/// Clip `clip` of model `model`'s skeleton, and the skeleton's skinning matrices `t` seconds
/// into it.
fn posed(a: &Archive, model: &ModelName, clip: &str, t: f32) -> (Clip, Vec<Affine3>) {
    posed_entries(a, &model.skeleton("u"), &model.clip("u", clip), t)
}

/// [`posed`] by the entry names of the skeleton and the clip.
fn posed_entries(a: &Archive, skeleton: &str, clip: &str, t: f32) -> (Clip, Vec<Affine3>) {
    let sk = SkeletonInfo::parse(&blob(a, skeleton, 0)).unwrap();
    let clip = Clip::parse(&blob(a, clip, 0), &blob(a, clip, 1)).unwrap();
    let mut pose = sk.rest.clone();
    clip.sample(t, &mut pose);
    (clip, palette_of(&sk, &pose))
}

/// `xformOp.h`: time samples of an op interpolate as the op's own value, so a full turn between
/// two samples turns all the way, though the matrices at those samples are equal. What moves
/// leaves the stage's model for one of its own, and a prim sampled at one value holds still.
#[test]
fn a_time_sampled_xform_moves_the_meshes_under_it() {
    let a = cook(
        "xform-samples",
        &format!(
            r#"def Xform "Spin"
{{
    double xformOp:rotateY.timeSamples = {{ 0: 0, 10: 360 }}
    uniform token[] xformOpOrder = ["xformOp:rotateY"]
    def Mesh "M"
    {{
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        {TRIANGLE}
    }}
}}
def Xform "Held"
{{
    double3 xformOp:translate.timeSamples = {{ 0: (0, 5, 0), 10: (0, 5, 0) }}
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def Mesh "M"
    {{
        {TRIANGLE}
    }}
}}"#
        ),
    );
    assert!(!has(&a, "u/skeleton") && !has(&a, &ModelName::source("Held").skeleton("u")));
    let still = corners(&a, "u/mesh");
    assert!(still.len() == 3 && still.iter().all(|c| c.0.y >= 5.0));
    let sk = SkeletonInfo::parse(&blob(&a, &ModelName::source("Spin").skeleton("u"), 0)).unwrap();
    assert_eq!(sk.names, ["", "Spin"]);
    let moved = part_corners(&a, &ModelName::source("Spin").mesh("u"));
    assert!(
        moved.iter().all(|c| c.0 == 1),
        "the renderer poses no part 0"
    );
    let far = moved.iter().find(|c| c.1.x > 1.5).unwrap().1;
    let at = |t: f32| posed(&a, &ModelName::source("Spin"), "xform", t).1[1].transform_point3(far);
    let (clip, _) = posed(&a, &ModelName::source("Spin"), "xform", 0.0);
    assert!((clip.header.duration - 1.0).abs() < 1e-5);
    assert!(
        at(0.25).abs_diff_eq(Vec3::new(0.0, 0.0, -2.0), 1e-2),
        "{}",
        at(0.25)
    );
    assert!(
        at(0.5).abs_diff_eq(Vec3::new(-2.0, 0.0, 0.0), 1e-2),
        "{}",
        at(0.5)
    );
}

/// Clip settings are checked before anything reads them: an endless top rate is the settings'
/// error, not keys between every two samples without end.
#[test]
fn clip_settings_are_checked_before_xforms_are_keyed() {
    let mut settings = UsdSettings::default();
    settings.clips.max_rate = f32::INFINITY;
    let body = format!(
        r#"def Xform "Spin"
{{
    double xformOp:rotateY.timeSamples = {{ 0: 0, 10: 90 }}
    uniform token[] xformOpOrder = ["xformOp:rotateY"]
    def Mesh "M"
    {{
        {TRIANGLE}
    }}
}}"#
    );
    let Err(e) = cook_at(&dir("clip-settings"), &body, settings) else {
        panic!("cooked with an endless clip rate");
    };
    assert!(e.to_string().contains("clip rates"), "{e}");
}

/// The stage holds one timeline, so a rig whose samples start late keeps its place on it, and
/// two rigs of one name part: the second takes its path, which a name never meets.
#[test]
fn xform_clips_keep_time_and_rigs_of_one_name_part() {
    let a = cook(
        "xform-timeline",
        &format!(
            r#"def Xform "Group"
{{
    def Xform "Door"
    {{
        double3 xformOp:translate.timeSamples = {{ 0: (0, 0, 0), 10: (3, 0, 0) }}
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Mesh "M"
        {{
            {TRIANGLE}
        }}
    }}
}}
def Xform "Door"
{{
    double3 xformOp:translate.timeSamples = {{ 5: (0, 0, 0), 10: (3, 0, 0) }}
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def Mesh "M"
    {{
        {TRIANGLE}
    }}
}}"#
        ),
    );
    let top = ModelName::source("/Door");
    let (clip, half) = posed(&a, &top, "xform", 0.5);
    assert!((clip.header.duration - 1.0).abs() < 1e-5);
    let rest = posed(&a, &top, "xform", 0.0).1[1].translation;
    assert!(half[1].translation.abs_diff_eq(rest, 1e-4), "still at half");
    assert!(has(&a, &ModelName::source("Door").skeleton("u")));
}

/// Every clip and animated page of a stage runs on its one timeline, from the first sample of
/// anything that moves: an animation that starts late holds its first pose until its first
/// sample, as USD holds a value, and a page's clock reads the same time as the clips.
#[test]
fn clips_and_pages_run_on_the_stage_timeline() {
    let anim = |name: &str, samples: &str| {
        format!(
            "def SkelAnimation \"{name}\" {{\n uniform token[] joints = [\"Root\"]\n \
             float3[] translations.timeSamples = {{ {samples} }}\n {ROTATIONS}\n {SCALES}\n}}"
        )
    };
    let late = anim("Late", "5: [(0, 0, 0)], 10: [(1, 0, 0)]");
    let early = anim("Early", "-10: [(0, 0, 0)], 0: [(2, 0, 0)]");
    let body = format!(
        "{}\n{}",
        skinned("", &format!("{late}\n{early}")),
        instancing(
            "int[] protoIndices = [0]
    point3f[] positions.timeSamples = { 0: [(0, 0, 0)], 10: [(4, 0, 0)] }"
        )
    );
    let a = cook("stage-timeline", &body);
    // Time codes -10 to 10 at 10 a second.
    let root_at = |clip: &str, t: f32| {
        let name = ModelName::source("Hero").clip("u", clip);
        let clip = Clip::parse(&blob(&a, &name, 0), &blob(&a, &name, 1)).unwrap();
        assert!((clip.header.duration - 2.0).abs() < 1e-5, "{name}");
        let mut pose = vec![Trs::IDENTITY; 2];
        clip.sample(t, &mut pose);
        pose[0].translation[0]
    };
    for (clip, t, want) in [
        ("Late", 0.0, 0.0),
        ("Late", 1.25, 0.0),
        ("Late", 1.75, 0.5),
        ("Late", 2.0, 1.0),
        ("Early", 0.5, 1.0),
        ("Early", 1.5, 2.0),
    ] {
        let x = root_at(clip, t);
        assert!((x - want).abs() < 1e-3, "{clip} at {t} s: {x}, not {want}");
    }
    assert_copies(&a, 0.0, &[[0.0, 0.0, 0.0]]);
    assert_copies(&a, 1.75, &[[3.0, 0.0, 0.0]]);
}

/// The copies a moving instancer places under a turning prim hang from the prim's joint, so the
/// joint's clip holds them as it holds a mesh as far out, and so it holds a surface displaced as
/// far: a turn that bends by a few degrees, between frames, moves all three by millimeters 20 m
/// away.
#[test]
fn copies_and_displacement_reach_as_far_as_a_mesh_from_their_joint() {
    let turn = |name: &str, inside: &str| {
        let body = format!(
            r#"def Xform "Turn"
{{
    double xformOp:rotateY.timeSamples = {{ 0: 0, 3.7: 2, 10: 0 }}
    uniform token[] xformOpOrder = ["xformOp:rotateY"]
    {inside}
}}
def Mesh "Held"
{{
    {TRIANGLE}
}}"#
        );
        let a = cook(name, &body);
        let clip = a
            .entries()
            .iter()
            .find(|e| e.class == Class::Clip as u16 && a.name(e).ends_with("/clip/xform"))
            .unwrap();
        let clip = Clip::parse(&read(&a, &a.blobs(clip)[0]), &read(&a, &a.blobs(clip)[1]));
        clip.unwrap().header.sample_rate
    };
    let mesh = turn(
        "reach-mesh",
        &format!(
            r#"def Mesh "M"
    {{
        double3 xformOp:translate = (20, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        {TRIANGLE}
    }}"#
        ),
    );
    let copies = turn(
        "reach-copies",
        &format!(
            r#"def PointInstancer "Crowd"
    {{
        rel prototypes = [</Turn/Crowd/Proto>]
        int[] protoIndices = [0]
        point3f[] positions.timeSamples = {{ 0: [(20, 0, 0)], 10: [(20, 0, 0.5)] }}
        def Xform "Proto"
        {{
            def Mesh "M"
            {{
                {TRIANGLE}
            }}
        }}
    }}"#
        ),
    );
    // A triangle at the joint, whose surface stands 20 m off along its normal.
    let displaced = turn(
        "reach-displaced",
        &format!(
            r#"def Mesh "M"
    {{
        {TRIANGLE}
        rel material:binding = </Turn/Lifted>
    }}
    def Material "Lifted"
    {{
        token outputs:surface.connect = </Turn/Lifted/S.outputs:surface>
        def Shader "S"
        {{
            uniform token info:id = "UsdPreviewSurface"
            float inputs:displacement = 20
            token outputs:surface
        }}
    }}"#
        ),
    );
    assert!(mesh > 30.0, "{mesh} fps");
    assert_eq!(copies, mesh);
    assert_eq!(displaced, mesh);
}

/// `schemas.dox` poses a skeleton in its prim's space, so a prim above it moves the skin: it
/// takes that prim as a joint, and every prim down to the skeleton.
#[test]
fn an_xform_above_a_skeleton_moves_its_skin() {
    let a = cook(
        "xform-above-skel",
        &format!(
            r#"def Xform "Mover"
{{
    double3 xformOp:translate.timeSamples = {{ 0: (0, 0, 0), 10: (3, 0, 0) }}
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def SkelRoot "Hero"
    {{
        {RIG}
        def Mesh "Body" (
            prepend apiSchemas = ["SkelBindingAPI"]
        )
        {{
            {TRIANGLE}
            rel skel:skeleton = </Mover/Hero/Rig>
            {INFLUENCES}
        }}
    }}
}}"#
        ),
    );
    let sk = SkeletonInfo::parse(&blob(&a, &ModelName::source("Hero").skeleton("u"), 0)).unwrap();
    assert_eq!(sk.names, ["Mover", "Hero", "Rig", "Root", "Arm"]);
    assert_eq!(
        sk.parents[3], 2,
        "a root joint hangs on its skeleton's prim"
    );
    let joint = usize::from(joints_of(&a, &ModelName::source("Hero").mesh("u"))[0]);
    assert_eq!(joint, 4, "joint indices follow the prims above");
    let (_, start) = posed(&a, &ModelName::source("Hero"), "xform", 0.0);
    let (_, end) = posed(&a, &ModelName::source("Hero"), "xform", 1.0);
    for (p, ..) in corners(&a, &ModelName::source("Hero").mesh("u")) {
        let (from, to) = (
            start[joint].transform_point3(p),
            end[joint].transform_point3(p),
        );
        assert!(to.abs_diff_eq(from + Vec3::X * 3.0, 1e-4), "{from} {to}");
    }
}

/// A selection frames a model, and a prim under it that moves leaves it one model with a
/// skeleton: what holds still sits on the still joint, in part 0, which takes no pose.
#[test]
fn a_selected_model_keeps_what_moves_in_it() {
    let settings = UsdSettings {
        models: vec![NodeSelect {
            node: "Frame".into(),
        }],
        ..UsdSettings::default()
    };
    let d = dir("xform-selected");
    let body = format!(
        r#"def Xform "Frame"
{{
    double3 xformOp:translate = (0, 0, 9)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def Mesh "Still"
    {{
        {TRIANGLE}
    }}
    def Xform "Door"
    {{
        double3 xformOp:translate.timeSamples = {{ 0: (2, 0, 0), 10: (4, 0, 0) }}
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Mesh "M"
        {{
            {TRIANGLE}
        }}
    }}
}}"#
    );
    let a = cook_at(&d, &body, settings).unwrap();
    let sk = SkeletonInfo::parse(&blob(&a, &ModelName::source("Frame").skeleton("u"), 0)).unwrap();
    assert_eq!(sk.names, ["", "Door"]);
    let parts = part_corners(&a, &ModelName::source("Frame").mesh("u"));
    assert!(parts.iter().any(|c| c.0 == 0) && parts.iter().any(|c| c.0 == 1));
    assert!(
        parts.iter().all(|c| (c.0 == 1) == (c.1.x >= 2.0)),
        "{parts:?}"
    );
    let (_, end) = posed(&a, &ModelName::source("Frame"), "xform", 1.0);
    let door = parts.iter().find(|c| c.0 == 1).unwrap().1;
    assert!(
        end[1]
            .transform_point3(door)
            .abs_diff_eq(door + Vec3::X * 2.0, 1e-4)
    );
}

/// `bindTransforms` take any invertible transform, whatever its orientation. A bind thin in a
/// turned direction inverts in the cook's double precision, so a point off its plane comes back
/// at rest instead of dropping to the plane.
#[test]
fn a_thin_turned_bind_keeps_the_points_off_its_plane() {
    // 1e-6 along (1, -1, 0), turned on one side or on both, where it shears.
    let (c, thin) = (std::f64::consts::FRAC_1_SQRT_2, 1e-6);
    let (p, q) = ((1.0 + thin) / 2.0, (1.0 - thin) / 2.0);
    let one = format!(
        "(({c}, {c}, 0, 0), ({}, {}, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))",
        -c * thin,
        c * thin
    );
    let both = format!("(({p}, {q}, 0, 0), ({q}, {p}, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))");
    for (name, bind) in [("one", one), ("both", both)] {
        let a = cook(
            &format!("skel-thin-bind-{name}"),
            &format!(
                r#"def SkelRoot "Hero"
{{
    def Skeleton "Rig"
    {{
        uniform token[] joints = ["Root"]
        uniform matrix4d[] bindTransforms = [{bind}]
    }}
    def Mesh "Body" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {{
        {TRIANGLE}
        rel skel:skeleton = </Hero/Rig>
        int[] primvars:skel:jointIndices = [0] (
            elementSize = 1
            interpolation = "constant"
        )
        float[] primvars:skel:jointWeights = [1] (
            elementSize = 1
            interpolation = "constant"
        )
    }}
}}"#
            ),
        );
        let sk =
            SkeletonInfo::parse(&blob(&a, &ModelName::source("Hero").skeleton("u"), 0)).unwrap();
        let palette = palette_of(&sk, &sk.rest);
        let worst = corners(&a, &ModelName::source("Hero").mesh("u"))
            .iter()
            .map(|c| palette[0].transform_point3(c.0).distance(c.0))
            .fold(0.0, f32::max);
        assert!(
            worst < 0.2,
            "{name}: a point lands {worst} m from where it is bound"
        );
    }
}

/// `instancing.dox`: copies of a model "will typically have a different root transform, and
/// different set of joint transforms", sharing all the rest: the "bind state". A skinned prototype
/// is one model and skeleton however many copies place it, with its other meshes on a joint of
/// their own, and a scale that collapses an axis goes to a skeleton while the mesh stays bound.
#[test]
fn a_skinned_prototype_is_a_model_placed_per_copy() {
    let a = cook(
        "skel-prototype",
        &format!(
            r#"def PointInstancer "Crowd"
{{
    rel prototypes = [</Crowd/Hero>]
    int[] protoIndices = [0, 0, 0]
    point3f[] positions = [(1, 0, 0), (2, 0, 0), (3, 0, 0)]
    float3[] scales = [(1, 1, 1), (1, 1, 1), (1, 0, 1)]
    def SkelRoot "Hero"
    {{
        {RIG}
        def Mesh "Body" (
            prepend apiSchemas = ["SkelBindingAPI"]
        )
        {{
            {TRIANGLE}
            rel skel:skeleton = </Crowd/Hero/Rig>
            {INFLUENCES}
        }}
        def Mesh "Prop"
        {{
            double3 xformOp:translate = (5, 0, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            {TRIANGLE}
        }}
    }}
}}"#
        ),
    );
    let sk = SkeletonInfo::parse(&blob(&a, &ModelName::source("Hero").skeleton("u"), 0)).unwrap();
    assert_eq!(sk.names, ["Root", "Arm", ""]);
    assert_eq!(copies(&a, &ModelName::source("Hero").entry("u")).len(), 2);
    let model = ModelInfo::parse(&blob(&a, &ModelName::source("Hero").entry("u"), 0)).unwrap();
    assert_eq!(
        model.header.skeleton,
        AssetId::from_name(&ModelName::source("Hero").skeleton("u"))
    );
    let palette = palette_of(&sk, &sk.rest);
    let mesh = corners(&a, &ModelName::source("Hero").mesh("u"));
    assert_eq!(mesh.len(), 6);
    let joints = joints_of(&a, &ModelName::source("Hero").mesh("u"));
    assert!(joints.contains(&1) && joints.contains(&2), "{joints:?}");
    let prop = mesh.iter().find(|c| c.0.x >= 5.0).expect("the prop").0;
    assert!(palette[2].transform_point3(prop).abs_diff_eq(prop, 1e-5));

    let flat = SkeletonInfo::parse(&blob(
        &a,
        &ModelName::source("Hero")
            .with(Derived::Baked(0))
            .skeleton("u"),
        0,
    ))
    .unwrap();
    assert_eq!(flat.root.matrix3.y_axis.y, 0.0);
    assert_eq!(
        copies(
            &a,
            &ModelName::source("Hero").with(Derived::Baked(0)).entry("u")
        )
        .len(),
        1
    );
    let bound = corners(
        &a,
        &ModelName::source("Hero").with(Derived::Baked(0)).mesh("u"),
    );
    assert!(
        bound.iter().any(|c| c.0.y > 0.5),
        "the mesh keeps its bind pose"
    );
}

/// `schemas.dox`: "Each skel:skeleton binding may be thought of as identifying a Skeleton
/// Instance, animated according to whichever inherited skel:animationSource is defined at the
/// location at which the skel:skeleton is bound", so one root holds as many as it has bindings,
/// of one skeleton or of several.
#[test]
fn each_skeleton_binding_under_a_root_is_a_model() {
    let binding = |prim: &str, skeleton: &str, anim: &str| {
        format!(
            r#"def Xform "{prim}" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {{
        rel skel:skeleton = </Crowd/{skeleton}>
        rel skel:animationSource = </Crowd/{anim}>
        def Mesh "M" (
            prepend apiSchemas = ["SkelBindingAPI"]
        )
        {{
            {TRIANGLE}
            {INFLUENCES}
        }}
    }}"#
        )
    };
    let anim = |name: &str, x: f32| {
        format!(
            r#"def SkelAnimation "{name}"
    {{
        uniform token[] joints = ["Root"]
        float3[] translations.timeSamples = {{ 0: [(0, 0, 0)], 10: [({x}, 0, 0)] }}
        {ROTATIONS}
        half3[] scales = [(1, 1, 1)]
    }}"#
        )
    };
    let a = cook(
        "skel-bindings",
        &format!(
            r#"def SkelRoot "Crowd"
{{
    {RIG}
    {}
    {}
    {}
    {}
    {}
}}"#,
            RIG.replace("\"Rig\"", "\"Other\""),
            anim("Walk", 1.0),
            binding("One", "Rig", "Walk"),
            binding("Two", "Rig", "Walk"),
            binding("Three", "Other", "Walk"),
        ),
    );
    for site in ["One", "Two", "Three"] {
        let model = ModelName::source("Crowd").with(Derived::Binding(site.into()));
        assert!(has(&a, &model.skeleton("u")), "{model}");
        assert!(has(&a, &model.clip("u", "Walk")), "{model}");
        assert_eq!(corners(&a, &model.mesh("u")).len(), 3, "{model}");
    }
    assert!(!has(&a, &ModelName::source("Crowd").skeleton("u")));
}

/// `instancing.dox` asks one bind state of a prototype's copies however they are placed: with
/// every copy flat its mesh still binds its skeleton, and a clip under the root comes with no
/// `skel:animationSource`.
#[test]
fn a_prototype_whose_copies_all_flatten_stays_skinned() {
    let a = cook(
        "skel-prototype-flat",
        &format!(
            r#"def PointInstancer "Crowd"
{{
    rel prototypes = [</Crowd/Hero>]
    int[] protoIndices = [0]
    point3f[] positions = [(1, 0, 0)]
    float3[] scales = [(1, 0, 1)]
    def SkelRoot "Hero"
    {{
        {RIG}
        def SkelAnimation "Walk"
        {{
            uniform token[] joints = ["Root"]
            float3[] translations.timeSamples = {{ 0: [(0, 0, 0)], 10: [(1, 0, 0)] }}
            {ROTATIONS}
            half3[] scales = [(1, 1, 1)]
        }}
        def Mesh "Body" (
            prepend apiSchemas = ["SkelBindingAPI"]
        )
        {{
            {TRIANGLE}
            rel skel:skeleton = </Crowd/Hero/Rig>
            {INFLUENCES}
        }}
    }}
}}"#
        ),
    );
    assert!(has(
        &a,
        &ModelName::source("Hero")
            .with(Derived::Baked(0))
            .clip("u", "Walk")
    ));
    let joints = joints_of(
        &a,
        &ModelName::source("Hero").with(Derived::Baked(0)).mesh("u"),
    );
    assert!(joints.contains(&1), "{joints:?}");
}

/// Sampled xforms move a prim whichever skin stands beside it. Above a prototype's
/// skeleton the still joint undoes the root the prims take, and a mesh under a moving prim beside
/// the skin rides a rig of its own.
#[test]
fn what_moves_in_a_skinned_prototype_moves() {
    let a = cook(
        "skel-prototype-moving",
        &format!(
            r#"def PointInstancer "Crowd"
{{
    rel prototypes = [</Crowd/Hero>]
    int[] protoIndices = [0]
    point3f[] positions = [(1, 0, 0)]
    def SkelRoot "Hero"
    {{
        double3 xformOp:translate = (0, 3, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Xform "Lift"
        {{
            double3 xformOp:translate.timeSamples = {{ 0: (0, 1, 0), 24: (0, 2, 0) }}
            uniform token[] xformOpOrder = ["xformOp:translate"]
            {RIG}
        }}
        def Mesh "Body" (
            prepend apiSchemas = ["SkelBindingAPI"]
        )
        {{
            {TRIANGLE}
            rel skel:skeleton = </Crowd/Hero/Lift/Rig>
            {INFLUENCES}
        }}
        def Mesh "Prop"
        {{
            double3 xformOp:translate = (5, 0, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            {TRIANGLE}
        }}
        def Xform "Door"
        {{
            double3 xformOp:translate.timeSamples = {{ 0: (0, 0, 0), 24: (1, 0, 0) }}
            uniform token[] xformOpOrder = ["xformOp:translate"]
            def Mesh "Leaf"
            {{
                {TRIANGLE}
            }}
        }}
    }}
}}"#
        ),
    );
    let sk = SkeletonInfo::parse(&blob(&a, &ModelName::source("Hero").skeleton("u"), 0)).unwrap();
    let n = sk.joint_count();
    let palette = palette_of(&sk, &sk.rest);
    let prop = Vec3::new(5.0, 3.0, 0.0);
    let held = palette[n - 1].transform_point3(prop);
    assert!(held.abs_diff_eq(prop, 1e-5), "{held}");
    assert_eq!(corners(&a, &ModelName::source("Hero").mesh("u")).len(), 6);
    assert!(has(
        &a,
        &ModelName::source("Hero").with(Derived::Moved).skeleton("u")
    ));
    assert!(has(
        &a,
        &ModelName::source("Hero")
            .with(Derived::Moved)
            .clip("u", "xform")
    ));
    assert_eq!(
        copies(
            &a,
            &ModelName::source("Hero").with(Derived::Moved).entry("u")
        )
        .len(),
        1
    );
}

/// Binding prims that share a name are still instances of their own, and a root drawn in place
/// that is also a prototype keeps both.
#[test]
fn binding_prims_of_one_name_and_a_drawn_prototype_each_keep_a_model() {
    let binding = |prim: &str| {
        format!(
            r#"def Xform "{prim}"
    {{
        def Xform "Geo" (
            prepend apiSchemas = ["SkelBindingAPI"]
        )
        {{
            rel skel:skeleton = </Hero/Rig>
            def Mesh "M" (
                prepend apiSchemas = ["SkelBindingAPI"]
            )
            {{
                {TRIANGLE}
                {INFLUENCES}
            }}
        }}
    }}"#
        )
    };
    let a = cook(
        "skel-binding-names",
        &format!(
            r#"def SkelRoot "Hero"
{{
    {RIG}
    {}
    {}
}}
def PointInstancer "Crowd"
{{
    rel prototypes = [</Hero>]
    int[] protoIndices = [0]
    point3f[] positions = [(1, 0, 0)]
}}"#,
            binding("A"),
            binding("B"),
        ),
    );
    let root = ModelName::source("Hero");
    let prototype = ModelName::source("/Hero");
    let bound = |site: &str| root.with(Derived::Binding(site.into()));
    for model in [bound("A/Geo"), bound("B/Geo"), prototype.clone()] {
        assert!(has(&a, &model.skeleton("u")), "{model}");
    }
    assert_eq!(copies(&a, &prototype.entry("u")).len(), 1);
}

/// `xformOp.h` takes any matrix for `xformOp:transform`, so a shear moves like the rest: a joint
/// holds the matrix at rest and at every key, and its stretch interpolates.
#[test]
fn a_shearing_xform_is_a_joint_local() {
    let a = cook(
        "xform-shear",
        &format!(
            r#"def Xform "Lean"
{{
    matrix4d xformOp:transform.timeSamples = {{
        0: ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
        10: ((1, 0, 0, 0), (2, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
    }}
    uniform token[] xformOpOrder = ["xformOp:transform"]
    def Mesh "M"
    {{
        {TRIANGLE}
    }}
}}"#
        ),
    );
    let (_, end) = posed(&a, &ModelName::WHOLE, "xform", 1.0);
    let (_, middle) = posed(&a, &ModelName::WHOLE, "xform", 0.5);
    let top = Vec3::Y;
    assert!(
        end[1]
            .transform_point3(top)
            .abs_diff_eq(Vec3::new(2.0, 1.0, 0.0), 1e-3)
    );
    assert!(
        middle[1]
            .transform_point3(top)
            .abs_diff_eq(Vec3::new(1.0, 1.0, 0.0), 1e-3)
    );
}

/// A clip's rate answers to a shear as to a turn: a lean that lands between two frames is an
/// error the rate doubles for, though no joint moves and no frame of a joint turns.
#[test]
fn a_sudden_shear_raises_the_clip_rate() {
    let a = cook(
        "xform-sudden-shear",
        &format!(
            r#"def Xform "Lean"
{{
    matrix4d xformOp:transform.timeSamples = {{
        0: ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
        5: ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
        5.2: ((1, 0, 0, 0), (2, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
        10: ((1, 0, 0, 0), (2, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
    }}
    uniform token[] xformOpOrder = ["xformOp:transform"]
    def Mesh "M"
    {{
        {TRIANGLE}
    }}
}}"#
        ),
    );
    let (clip, _) = posed(&a, &ModelName::WHOLE, "xform", 0.0);
    let rate = clip.header.sample_rate;
    assert!(rate > 200.0, "{rate} frames a second");
}

/// `xformOp.h` takes any matrix, but a joint has no place for a projective column.
#[test]
fn a_projective_xform_is_no_joint_local() {
    let body = format!(
        r#"def Xform "Lean"
{{
    matrix4d xformOp:transform.timeSamples = {{
        0: ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
        10: ((1, 0, 0, 0.5), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
    }}
    uniform token[] xformOpOrder = ["xformOp:transform"]
    def Mesh "M"
    {{
        {TRIANGLE}
    }}
}}"#
    );
    let Err(e) = cook_at(&dir("xform-projective"), &body, UsdSettings::default()) else {
        panic!("a projective key cooked");
    };
    assert!(e.to_string().contains("affine"), "{e}");
}

/// `xformResolver.cpp` `GetPrimLocalToCommonSpace` takes "the first" of an instancer's instance
/// transforms: a skinned mesh in a prototype is posed in the space of its first copy, which stands
/// exactly at the skeleton's world pose. What stands above the prototype's root plays no part.
#[test]
fn a_skeleton_outside_a_prototype_is_seen_from_its_first_copy() {
    let a = cook(
        "skel-outside-prototype",
        &format!(
            r#"def SkelRoot "Root"
{{
    {RIG}
    def Xform "Group"
    {{
        double3 xformOp:translate = (0, 0, 7)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Xform "Proto"
        {{
            double3 xformOp:translate = (0, 9, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            def Mesh "Body" (
                prepend apiSchemas = ["SkelBindingAPI"]
            )
            {{
                {TRIANGLE}
                rel skel:skeleton = </Root/Rig>
                {INFLUENCES}
            }}
        }}
    }}
    def PointInstancer "Crowd"
    {{
        rel prototypes = [</Root/Group/Proto>]
        int[] protoIndices = [0]
        point3f[] positions = [(1, 0, 0)]
    }}
}}"#
        ),
    );
    let sk = SkeletonInfo::parse(&blob(&a, &ModelName::source("Proto").skeleton("u"), 0)).unwrap();
    let palette = palette_of(&sk, &sk.rest);
    let joint = usize::from(joints_of(&a, &ModelName::source("Proto").mesh("u"))[0]);
    // The copy stands at x = 1, so the model holds the skeleton's pose 1 m the other way.
    let source = [Vec3::ZERO, Vec3::X, Vec3::Y].map(|p| p - Vec3::X);
    for (p, ..) in corners(&a, &ModelName::source("Proto").mesh("u")) {
        let got = palette[joint].transform_point3(p);
        let hit = source.iter().any(|w| got.abs_diff_eq(*w, 1e-4));
        assert!(hit, "{p} reaches {got}");
    }
    assert_eq!(copies(&a, &ModelName::source("Proto").entry("u")).len(), 1);
}

/// Per skeleton of `a`, where the first corner of its mesh stands at the start and end of its
/// `xform` clip.
fn skinned_travel(a: &Archive) -> Vec<(Vec3, Vec3)> {
    let skeletons = a
        .entries()
        .iter()
        .filter(|e| e.class == Class::Skeleton as u16);
    let models = skeletons.map(|e| a.name(e).trim_end_matches("/skeleton").to_string());
    models
        .map(|model| {
            let joint = usize::from(joints_of(a, &format!("{model}/mesh"))[0]);
            let (skeleton, clip) = (format!("{model}/skeleton"), format!("{model}/clip/xform"));
            let (_, start) = posed_entries(a, &skeleton, &clip, 0.0);
            let (_, end) = posed_entries(a, &skeleton, &clip, 1.0);
            let bound = corners(a, &format!("{model}/mesh"))[0].0;
            (
                start[joint].transform_point3(bound),
                end[joint].transform_point3(bound),
            )
        })
        .collect()
}

/// A skeleton hung from a prototype's moving root stays in the prototype's model, which holds
/// nothing of what stands above the root.
#[test]
fn a_moving_prototype_root_hangs_its_skeleton_in_the_model() {
    let a = cook(
        "prototype-root-moves",
        &format!(
            r#"def Xform "Group"
{{
    double3 xformOp:translate = (0, 0, 7)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def PointInstancer "Crowd"
    {{
        rel prototypes = [</Group/Crowd/Hero>]
        int[] protoIndices = [0]
        point3f[] positions = [(0, 0, 0)]
        def SkelRoot "Hero"
        {{
            double3 xformOp:translate.timeSamples = {{ 0: (0, 0, 0), 10: (0, 3, 0) }}
            uniform token[] xformOpOrder = ["xformOp:translate"]
            {RIG}
            def Mesh "Body" (
                prepend apiSchemas = ["SkelBindingAPI"]
            )
            {{
                {TRIANGLE}
                rel skel:skeleton = </Group/Crowd/Hero/Rig>
                {INFLUENCES}
            }}
        }}
    }}
}}"#
        ),
    );
    let [(from, to)] = skinned_travel(&a)[..] else {
        panic!("one skeleton");
    };
    assert!(from.z.abs() < 1e-4, "{from}");
    assert!(to.abs_diff_eq(from + Vec3::Y * 3.0, 1e-4), "{from} {to}");
}

/// A prim that moves, with an instancer under it placing `body` at x = 1 and 5 from `prototype`.
fn moving_crowd(prototype: &str, body: &str) -> String {
    format!(
        r#"def Xform "Mover"
{{
    double3 xformOp:translate.timeSamples = {{ 0: (0, 0, 0), 10: (0, 3, 0) }}
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def PointInstancer "Crowd"
    {{
        rel prototypes = [<{prototype}>]
        int[] protoIndices = [0, 0]
        point3f[] positions = [(1, 0, 0), (5, 0, 0)]
        {body}
    }}
}}"#
    )
}

/// The skeleton and joint model `model`'s page hangs from, and where its records stand.
fn hung(a: &Archive, model: &str) -> (AssetId, usize, Vec<Vec3>) {
    let want = AssetId::from_name(model);
    let mut found = None;
    let mut at = Vec::new();
    for (info, records) in pages(a) {
        if info.prototypes.iter().all(|p| p.model != want) {
            continue;
        }
        found = Some((info.header.frame_skeleton, info.header.frame_joint as usize));
        at.extend(records.iter().map(|(_, m)| m.translation));
    }
    let (skeleton, joint) = found.unwrap_or_else(|| panic!("no page of {model}"));
    at.sort_by(|a, b| a.x.total_cmp(&b.x));
    (skeleton, joint, at)
}

/// `pointInstancer.h`: instances are placed in the instancer's space, so whatever moves it moves
/// them. They stay copies of one model, on a page that hangs from the joint of the prim above: a
/// palette entry poses them all, and what moves inside the prototype stays the prototype's.
#[test]
fn an_instancer_under_a_moving_prim_hangs_from_its_joint() {
    let body = format!(
        r#"def Xform "Proto"
        {{
            def Mesh "Still"
            {{
                {TRIANGLE}
            }}
            def Xform "Arm"
            {{
                double3 xformOp:translate.timeSamples = {{ 0: (0, 0, 0), 10: (0, 0, 2) }}
                uniform token[] xformOpOrder = ["xformOp:translate"]
                def Mesh "M"
                {{
                    {TRIANGLE}
                }}
            }}
        }}"#
    );
    let stage = format!(
        r#"{}
def Mesh "Ground"
{{
    double3 xformOp:translate = (0, -9, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    {TRIANGLE}
}}"#,
        moving_crowd("/Mover/Crowd/Proto", &body)
    );
    let a = cook("instancer-moved", &stage);
    assert_eq!(
        corners(&a, "u/mesh").len(),
        3,
        "the ground stays where it is"
    );
    let sk = SkeletonInfo::parse(&blob(&a, &ModelName::source("Mover").skeleton("u"), 0)).unwrap();
    assert_eq!(sk.names, ["", "Mover"]);
    let (skeleton, joint, at) = hung(&a, &ModelName::source("Proto").entry("u"));
    assert_eq!(
        skeleton,
        AssetId::from_name(&ModelName::source("Mover").skeleton("u"))
    );
    assert_eq!(joint, 1);
    assert_eq!(at.len(), 2);
    let (_, end) = posed(&a, &ModelName::source("Mover"), "xform", 1.0);
    for (x, p) in [1.0, 5.0].into_iter().zip(at) {
        let got = end[joint].transform_point3(p);
        assert!(got.abs_diff_eq(Vec3::new(x, 3.0, 0.0), 1e-3), "{got}");
    }
    // One mesh for both copies, with its own rig.
    assert!(has(&a, &ModelName::source("Proto").skeleton("u")));
    assert_eq!(
        part_corners(&a, &ModelName::source("Proto").mesh("u")).len(),
        6
    );
}

/// `instancing.dox`: copies share the bind state and take "different set of joint transforms". A
/// moving instancer changes only where they stand: one skinned model and skeleton for all, on a
/// page hung from the prim above, with a palette per copy.
#[test]
fn skinned_copies_under_a_moving_prim_share_their_skeleton() {
    let body = format!(
        r#"def SkelRoot "Hero"
        {{
            {RIG}
            def Mesh "Body" (
                prepend apiSchemas = ["SkelBindingAPI"]
            )
            {{
                {TRIANGLE}
                rel skel:skeleton = </Mover/Crowd/Hero/Rig>
                {INFLUENCES}
            }}
        }}"#
    );
    let a = cook(
        "instancer-moved-skin",
        &moving_crowd("/Mover/Crowd/Hero", &body),
    );
    let skeletons: Vec<&str> = a
        .entries()
        .iter()
        .filter(|e| e.class == Class::Skeleton as u16)
        .map(|e| a.name(e))
        .collect();
    assert_eq!(skeletons.len(), 2, "{skeletons:?}");
    let hero = SkeletonInfo::parse(&blob(&a, &ModelName::source("Hero").skeleton("u"), 0)).unwrap();
    assert_eq!(hero.names, ["Root", "Arm"]);
    let (skeleton, joint, at) = hung(&a, &ModelName::source("Hero").entry("u"));
    assert_eq!(skeleton, AssetId::from_name("u/skeleton"));
    assert_eq!(at.len(), 2);
    let (_, end) = posed(&a, &ModelName::WHOLE, "xform", 1.0);
    let got = end[joint].transform_point3(at[0]);
    assert!(got.abs_diff_eq(at[0] + Vec3::Y * 3.0, 1e-3), "{got}");
}

/// A selection holds no stage, so what moves an instancer outside it has a rig of its own, as the
/// instancer's prototypes have a model whether selected or not.
#[test]
fn a_selection_leaves_a_moving_instancer_its_rig() {
    let body = format!(
        r#"def Xform "Proto"
        {{
            def Mesh "M"
            {{
                {TRIANGLE}
            }}
        }}"#
    );
    let stage = format!(
        r#"{}
def Mesh "Picked"
{{
    {TRIANGLE}
}}"#,
        moving_crowd("/Mover/Crowd/Proto", &body)
    );
    let settings = UsdSettings {
        models: vec![NodeSelect {
            node: "Picked".into(),
        }],
        ..UsdSettings::default()
    };
    let a = cook_at(&dir("instancer-selected"), &stage, settings).unwrap();
    let (skeleton, joint, _) = hung(&a, &ModelName::source("Proto").entry("u"));
    let crowd = ModelName::source("/Mover/Crowd");
    assert_eq!(skeleton, AssetId::from_name(&crowd.skeleton("u")));
    assert_eq!(joint, 1);
}

/// `pointInstancer.h`: "the 64 bit integer ID of the particle". Ids a double cannot tell apart are
/// two instances, and a mask names one of them.
#[test]
fn ids_past_a_double_stay_apart() {
    for (name, mask) in [
        ("attribute", "int64[] invisibleIds = [9007199254740993]"),
        ("metadata", ""),
    ] {
        let stage = instancer(&format!(
            "int[] protoIndices = [0, 0]
    point3f[] positions = [(0, 0, 0), (1, 0, 0)]
    int64[] ids = [9007199254740992, 9007199254740993]
    {mask}"
        ));
        let stage = match name {
            "metadata" => stage.replacen(
                "def PointInstancer \"I\"",
                "def PointInstancer \"I\" (\n    inactiveIds = [ 9007199254740993 ]\n)",
                1,
            ),
            _ => stage,
        };
        let a = cook(&format!("ids-wide-{name}"), &stage);
        assert_eq!(
            copies(&a, &ModelName::source("P").entry("u")).len(),
            1,
            "{name}"
        );
    }
}

/// `samplingUtils.cpp` `_GetAttrForTransforms`: on a sample, alignment is judged on the interval
/// ahead. Positions at 0, 5 and 20 with velocities at 0, 5 and 10 line up behind time 5 but not
/// ahead of it, so at 5 the velocities drop and orientations, with samples at 0 and 10, slerp.
#[test]
fn alignment_on_a_sample_looks_at_the_interval_ahead() {
    let at = UsdSettings {
        time: Some(5.0),
        ..UsdSettings::default()
    };
    let a = cook_at(
        &dir("align-ahead"),
        &instancer(
            "int[] protoIndices = [0]
    point3f[] positions.timeSamples = { 0: [(0, 0, 0)], 5: [(0, 0, 0)], 20: [(0, 0, 0)] }
    vector3f[] velocities.timeSamples = { 0: [(1, 0, 0)], 5: [(1, 0, 0)], 10: [(1, 0, 0)] }
    quath[] orientations.timeSamples = { 0: [(1, 0, 0, 0)], 10: [(0, 0, 0, 1)] }",
        ),
        at,
    )
    .unwrap();
    // Half of a half turn about z: x goes to y.
    let got = copies(&a, &ModelName::source("P").entry("u"))[0].transform_vector3(Vec3::X);
    assert!(got.abs_diff_eq(Vec3::Y, 2e-2), "{got}");
}

/// `pointInstancer.cpp` warns and places nothing where an attribute's length is not the number of
/// instances, and `samplingUtils.cpp` drops a rate of the wrong length with a warning: neither
/// refuses the stage.
#[test]
fn lengths_that_disagree_place_nothing_and_warn() {
    let body = |attributes: &str| instancer(&format!("int[] protoIndices = [0, 0]\n{attributes}"));
    for (name, attributes) in [
        ("positions", "point3f[] positions = [(0, 0, 0)]"),
        (
            "orientations",
            "point3f[] positions = [(0, 0, 0), (1, 0, 0)]
    quath[] orientations = [(1, 0, 0, 0)]",
        ),
        (
            "scales",
            "point3f[] positions = [(0, 0, 0), (1, 0, 0)]
    float3[] scales = [(1, 1, 1)]",
        ),
        (
            "ids",
            "point3f[] positions = [(0, 0, 0), (1, 0, 0)]
    int64[] ids = [7]",
        ),
    ] {
        let d = dir(&format!("length-{name}"));
        let stage = format!(
            "{}\ndef Mesh \"Ground\"\n{{\n    {TRIANGLE}\n}}",
            body(attributes)
        );
        let (a, warnings) = cook_with_warnings(&d, &stage, Subdivision::Hull);
        assert!(
            copies(&a, &ModelName::source("P").entry("u")).is_empty(),
            "{name}"
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.contains(name) && w.contains("1 for 2")),
            "{name}: {warnings:?}"
        );
    }

    // A rate of the wrong length goes, and what it would move stays.
    let d = dir("length-velocities");
    let (a, warnings) = cook_with_warnings(
        &d,
        &body(
            "point3f[] positions.timeSamples = { 0: [(0, 0, 0), (1, 0, 0)], 10: [(0, 0, 0), (1, 0, 0)] }
    vector3f[] velocities.timeSamples = { 0: [(1, 0, 0)], 10: [(1, 0, 0)] }",
        ),
        Subdivision::Hull,
    );
    assert_eq!(copies(&a, &ModelName::source("P").entry("u")).len(), 2);
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("velocities") && w.contains("dropped")),
        "{warnings:?}"
    );
}

/// `overview.dox`: without velocities, "if the timeSamples bracketing a requested sample have the
/// same number of elements, apply linear interpolation between the two samples; otherwise, use the
/// value of the sample with the lower/earlier ordinate".
#[test]
fn samples_of_different_lengths_hold_the_lower() {
    let at = UsdSettings {
        time: Some(5.0),
        ..UsdSettings::default()
    };
    let a = cook_at(
        &dir("length-held"),
        &instancer(
            "int[] protoIndices.timeSamples = { 0: [0], 10: [0, 0] }
    point3f[] positions.timeSamples = { 0: [(1, 0, 0)], 10: [(3, 0, 0), (9, 0, 0)] }",
        ),
        at,
    )
    .unwrap();
    let placed = transforms_at(&a, &ModelName::source("P").entry("u"), 0.5);
    assert_eq!(placed.len(), 1);
    let x = placed[0].transform_point3(Vec3::ZERO).x;
    assert!((x - 1.0).abs() < 1e-3, "{x}");
}

fn instancing(attributes: &str) -> String {
    format!(
        r#"def PointInstancer "Crowd"
{{
    rel prototypes = [</Crowd/Proto>, </Crowd/Other>]
    {attributes}
    def Xform "Proto"
    {{
        def Mesh "M"
        {{
            {TRIANGLE}
        }}
    }}
    def Xform "Other"
    {{
        def Mesh "M"
        {{
            {TRIANGLE}
        }}
    }}
}}"#
    )
}

/// The cells of the animated pages of `model` and how they place its copies `t` seconds in.
fn placed_at(a: &Archive, model: &str, t: f64) -> Vec<([i32; 3], Affine3)> {
    let want = AssetId::from_name(model);
    let mut out = Vec::new();
    for e in a
        .entries()
        .iter()
        .filter(|e| e.class == Class::InstancePage as u16)
    {
        let blobs = a.blobs(e);
        let head = read(a, &blobs[0]);
        let info = InstancePageInfo::parse(&head).unwrap();
        if info.prototypes.iter().all(|p| p.model != want) {
            continue;
        }
        assert!(!info.motion_times.is_empty(), "{model} holds still");
        let h = info.header;
        let windows = (0..h.motion_windows()).map(|w| &blobs[h.motion_blob(w) as usize]);
        let rows: Vec<_> = windows.flat_map(|b| motion_rows(&read(a, b))).collect();
        let (k, dt) = motion_interval(&info.motion_times, t);
        let n = usize::from(h.record_count);
        for row in &rows[k * n..(k + 1) * n] {
            out.extend(motion_transform(&h, row, dt).map(|m| (h.cell, m)));
        }
    }
    out
}

/// How the animated pages of `model` place its copies `t` seconds in, in scene space, sorted.
fn transforms_at(a: &Archive, model: &str, t: f64) -> Vec<Mat4> {
    let in_scene = |(cell, mut m): ([i32; 3], Affine3)| {
        m.translation += Vec3::from(cell.map(|c| c as f32)) * 256.0;
        Mat4::from(m)
    };
    let mut out: Vec<Mat4> = placed_at(a, model, t).into_iter().map(in_scene).collect();
    let at = |m: &Mat4| m.w_axis.to_array();
    out.sort_by(|a, b| at(a).partial_cmp(&at(b)).unwrap());
    out
}

/// The lowest corner of each copy of the triangle in `model`, `t` seconds in.
fn copies_at(a: &Archive, model: &str, t: f64) -> Vec<Vec3> {
    let lowest = |m: &Mat4| {
        [Vec3::ZERO, Vec3::X, Vec3::Y]
            .map(|c| m.transform_point3(c))
            .into_iter()
            .reduce(Vec3::min)
            .unwrap()
    };
    let mut out: Vec<Vec3> = transforms_at(a, model, t).iter().map(lowest).collect();
    out.sort_by(|a, b| a.to_array().partial_cmp(&b.to_array()).unwrap());
    out
}

#[track_caller]
fn assert_copies(a: &Archive, t: f64, want: &[[f32; 3]]) {
    let got = copies_at(a, &ModelName::source("Proto").entry("u"), t);
    assert_eq!(got.len(), want.len(), "at {t} s: {got:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(g.abs_diff_eq(Vec3::from(*w), 2e-3), "at {t} s: {got:?}");
    }
}

/// `overview.dox`: without velocities, "if the timeSamples bracketing a requested sample have the
/// same number of elements, apply linear interpolation". Copies move on a page of one model.
#[test]
fn sampled_positions_orientations_and_scales_move_their_copies() {
    let a = cook(
        "instances-sampled",
        &instancing(
            r#"int[] protoIndices = [0, 0]
    point3f[] positions.timeSamples = { 0: [(0, 0, 0), (4, 0, 0)], 10: [(0, 2, 0), (4, 0, 2)] }
    quath[] orientations.timeSamples = { 0: [(1, 0, 0, 0), (1, 0, 0, 0)], 10: [(0.70710678, 0, 0, 0.70710678), (1, 0, 0, 0)] }
    float3[] scales.timeSamples = { 0: [(1, 1, 1), (1, 1, 1)], 10: [(1, 1, 1), (2, 2, 2)] }"#,
        ),
    );
    assert_copies(&a, 0.0, &[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]]);
    let turned = -std::f32::consts::FRAC_1_SQRT_2;
    assert_copies(&a, 0.5, &[[turned, 1.0, 0.0], [4.0, 0.0, 1.0]]);
    let end = transforms_at(&a, &ModelName::source("Proto").entry("u"), 1.0);
    let scaled = end[1].determinant();
    assert!((scaled - 8.0).abs() < 1e-3, "{scaled}");
    assert!(!has(&a, "u/skeleton"));
}

/// Far from the instancer's origin, what a copy moves by stays as fine as near it: an f32 of the
/// position there steps by 0.25.
#[test]
fn moving_copies_keep_their_precision_far_from_the_instancer() {
    let a = cook(
        "instances-far",
        &instancing(
            r#"int[] protoIndices = [0]
    point3f[] positions.timeSamples = { 0: [(3000000, 0, 0)], 10: [(3000000.5, 0, 0)] }"#,
        ),
    );
    let (cell, m) = placed_at(&a, &ModelName::source("Proto").entry("u"), 0.25)[0];
    let x = f64::from(cell[0]) * 256.0 + f64::from(m.translation.x);
    assert!((x - 3000000.125).abs() < 1e-3, "{x}");
}

/// `pointInstancer.h` leaves scales free, and a scale of 0 flattens a copy or takes it away. An
/// instance needs a transform that inverts, so a flat one stays where it can, at no visible size.
#[test]
fn scales_through_zero_flatten_and_hide_their_copies() {
    let a = cook(
        "instances-flat",
        &instancing(
            r#"int[] protoIndices = [0, 0]
    point3f[] positions = [(0, 0, 0), (5, 0, 0)]
    float3[] scales.timeSamples = { 0: [(1, 1, 1), (1, 1, 1)], 10: [(1, 0, 1), (0, 0, 0)] }"#,
        ),
    );
    assert_eq!(
        transforms_at(&a, &ModelName::source("Proto").entry("u"), 0.5).len(),
        2
    );
    let at = transforms_at(&a, &ModelName::source("Proto").entry("u"), 1.0);
    assert_eq!(at.len(), 1);
    assert!(at[0].determinant() != 0.0);
    assert!(at[0].inverse().is_finite());
}

/// A sample that holds the same value throughout moves nothing, so the copies stay as they were.
#[test]
fn samples_that_hold_still_stay_on_pages() {
    let a = cook(
        "instances-held",
        &instancing(
            r#"int[] protoIndices = [0]
    point3f[] positions.timeSamples = { 0: [(1, 0, 0)], 10: [(1, 0, 0)] }"#,
        ),
    );
    assert_eq!(
        origins(&a, &ModelName::source("Proto").entry("u")),
        [[1000, 0, 0]]
    );
    let page = a
        .entries()
        .iter()
        .find(|e| e.class == Class::InstancePage as u16);
    let head = read(&a, &a.blobs(page.unwrap())[0]);
    assert!(
        InstancePageInfo::parse(&head)
            .unwrap()
            .motion_times
            .is_empty()
    );
}

/// `overview.dox`: with velocities whose samples line up with those of positions, "use the lower
/// velocities timeSample and the lower points timeSample", and `pointInstancer.h`: "we will not
/// attempt to interpolate samples of positions". Their sampling apart, "fall back to standard
/// position computation logic".
#[test]
fn velocities_carry_positions_from_the_lower_sample() {
    let carried = cook(
        "instances-velocities",
        &instancing(
            r#"int[] protoIndices = [0]
    point3f[] positions.timeSamples = { 0: [(0, 0, 0)], 10: [(9, 0, 0)] }
    vector3f[] velocities.timeSamples = { 0: [(1, 0, 0)], 10: [(1, 0, 0)] }"#,
        ),
    );
    assert_copies(&carried, 0.5, &[[0.5, 0.0, 0.0]]);
    assert_copies(&carried, 1.0, &[[9.0, 0.0, 0.0]]);
    let apart = cook(
        "instances-velocities-apart",
        &instancing(
            r#"int[] protoIndices = [0]
    point3f[] positions.timeSamples = { 0: [(0, 0, 0)], 10: [(9, 0, 0)] }
    vector3f[] velocities.timeSamples = { 0: [(1, 0, 0)], 5: [(1, 0, 0)] }"#,
        ),
    );
    assert_copies(&apart, 0.5, &[[4.5, 0.0, 0.0]]);
    let spun = cook(
        "instances-spin",
        &instancing(
            r#"int[] protoIndices = [0]
    point3f[] positions.timeSamples = { 0: [(0, 0, 0)], 10: [(0, 0, 0)] }
    quath[] orientations.timeSamples = { 0: [(1, 0, 0, 0)], 10: [(1, 0, 0, 0)] }
    vector3f[] angularVelocities.timeSamples = { 0: [(0, 0, 270)], 10: [(0, 0, 270)] }"#,
        ),
    );
    let x = transforms_at(&spun, &ModelName::source("Proto").entry("u"), 0.5)[0]
        .transform_vector3(Vec3::X);
    let want = Vec3::new(135f32.to_radians().cos(), 135f32.to_radians().sin(), 0.0);
    assert!(x.abs_diff_eq(want, 1e-2), "{x}");
}

/// A sample of something else splits a rate's interval, and the quadratic and the spin go on
/// through it. `pointInstancer.h`: with a rate, values come from the lower sample, so scales step
/// though they would interpolate alone, and so do orientations whose own rate was dropped.
#[test]
fn a_rate_runs_through_samples_and_holds_the_rest() {
    let a = cook(
        "instances-rekeyed",
        &instancing(
            r#"int[] protoIndices = [0]
    point3f[] positions.timeSamples = { 0: [(0, 0, 0)], 10: [(9, 0, 0)] }
    vector3f[] velocities.timeSamples = { 0: [(1, 0, 0)], 10: [(0, 0, 0)] }
    vector3f[] accelerations.timeSamples = { 0: [(2, 0, 0)], 10: [(0, 0, 0)] }
    quath[] orientations.timeSamples = { 0: [(1, 0, 0, 0)], 10: [(0, 0, 0, 1)] }
    vector3f[] angularVelocities.timeSamples = { 0: [(0, 0, 90)], 5: [(0, 0, 90)] }
    float3[] scales.timeSamples = { 0: [(1, 1, 1)], 4: [(2, 2, 2)], 10: [(3, 3, 3)] }"#,
        ),
    );
    let at = |t: f32| transforms_at(&a, &ModelName::source("Proto").entry("u"), f64::from(t))[0];
    for t in [0.2f32, 0.39, 0.4, 0.75] {
        let x = at(t).transform_point3(Vec3::ZERO).x;
        let want = t + t * t;
        assert!((x - want).abs() < 1e-4, "at {t} s: {x}, not {want}");
    }
    assert!(
        at(0.39)
            .transform_vector3(Vec3::X)
            .abs_diff_eq(Vec3::X, 1e-5)
    );
    assert!(
        at(0.4)
            .transform_vector3(Vec3::X)
            .abs_diff_eq(Vec3::X * 2.0, 1e-5)
    );
    assert!(
        at(0.75)
            .transform_vector3(Vec3::X)
            .abs_diff_eq(Vec3::X * 2.0, 1e-5)
    );
}

/// `pointInstancer.h`: positions before and after their samples come from the first and last, and
/// a rate there "extrapolates". Without one they stand still at the end.
#[test]
fn past_their_samples_rates_extrapolate_and_values_clamp() {
    let a = cook(
        "instances-open-ends",
        &instancing(
            r#"int[] protoIndices = [0]
    point3f[] positions.timeSamples = { 10: [(0, 0, 0)] }
    vector3f[] velocities.timeSamples = { 10: [(1, 0, 0)] }"#,
        ),
    );
    assert_copies(&a, -2.0, &[[-2.0, 0.0, 0.0]]);
    assert_copies(&a, 3.0, &[[3.0, 0.0, 0.0]]);
    let b = cook(
        "instances-clamped",
        &instancing(
            r#"int[] protoIndices = [0]
    point3f[] positions.timeSamples = { 10: [(0, 0, 0)], 20: [(4, 0, 0)] }"#,
        ),
    );
    assert_copies(&b, -2.0, &[[0.0, 0.0, 0.0]]);
    assert_copies(&b, 0.5, &[[2.0, 0.0, 0.0]]);
    assert_copies(&b, 7.0, &[[4.0, 0.0, 0.0]]);
}

/// `pointInstancer.h`: `ids` give "the 64 bit integer ID of the particle at each index, at each
/// point in time", and an index "will be taken over by a new particle": it is the index that
/// interpolates. `overview.dox`: samples of different lengths hold the lower one.
#[test]
fn ids_follow_instances_that_are_born_and_die() {
    let a = cook(
        "instances-ids",
        &instancing(
            r#"int[] protoIndices.timeSamples = { 0: [0, 0], 10: [0], 20: [0, 0] }
    int64[] ids.timeSamples = { 0: [1, 2], 10: [2], 20: [2, 3] }
    point3f[] positions.timeSamples = { 0: [(0, 0, 0), (5, 0, 0)], 10: [(5, 2, 0)], 20: [(5, 4, 0), (9, 0, 0)] }"#,
        ),
    );
    assert_copies(&a, 0.0, &[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]);
    assert_copies(&a, 0.95, &[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]);
    assert_copies(&a, 1.0, &[[5.0, 2.0, 0.0]]);
    assert_copies(&a, 1.95, &[[5.0, 2.0, 0.0]]);
    assert_copies(&a, 2.0, &[[5.0, 4.0, 0.0], [9.0, 0.0, 0.0]]);
}

/// `pointInstancer.h`: "The second masking feature encodes a list of IDs in a time-varying
/// Int64Array-valued UsdAttribute", so an instance hides by the sample as well. `protoIndices`
/// steps too, and a sample that does not match in length holds no instances.
#[test]
fn what_steps_changes_a_copy_at_its_sample() {
    let a = cook(
        "instances-invisible",
        &instancing(
            r#"int[] protoIndices = [0, 0]
    point3f[] positions = [(0, 0, 0), (5, 0, 0)]
    int64[] invisibleIds.timeSamples = { 0: [], 10: [1] }"#,
        ),
    );
    assert_copies(&a, 0.0, &[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]);
    assert_copies(&a, 1.0, &[[0.0, 0.0, 0.0]]);
    let b = cook(
        "instances-prototypes",
        &instancing(
            r#"int[] protoIndices.timeSamples = { 0: [0, 0], 10: [1, 0], 20: [1, 0, 0] }
    point3f[] positions.timeSamples = { 0: [(0, 0, 0), (5, 0, 0)], 10: [(0, 2, 0), (5, 2, 0)], 20: [(0, 2, 0), (5, 2, 0)], 30: [(0, 2, 0), (5, 2, 0), (7, 0, 0)] }"#,
        ),
    );
    assert_copies(&b, 0.5, &[[0.0, 1.0, 0.0], [5.0, 1.0, 0.0]]);
    assert_copies(&b, 1.0, &[[5.0, 2.0, 0.0]]);
    assert_eq!(
        copies_at(&b, &ModelName::source("Other").entry("u"), 0.5),
        []
    );
    assert_eq!(
        copies_at(&b, &ModelName::source("Other").entry("u"), 1.5),
        [Vec3::new(0.0, 2.0, 0.0)]
    );
    assert_copies(&b, 2.5, &[]);
    assert_eq!(
        copies_at(&b, &ModelName::source("Other").entry("u"), 2.5),
        []
    );
    assert_copies(&b, 3.0, &[[5.0, 2.0, 0.0], [7.0, 0.0, 0.0]]);
}

/// `pointInstancer.h`: "instances are placed in the instancer's space": a prim moving above and
/// the instances' own samples compose, the one as the page's joint and the other as its rows. An
/// instancer in a prototype of moving instances stands in the copies the time read found.
#[test]
fn moving_instances_hang_from_what_moves_them() {
    let body = format!(
        r#"point3f[] positions.timeSamples = {{ 0: [(1, 0, 0), (5, 0, 0)], 10: [(1, 2, 0), (5, 2, 0)] }}
        def Xform "Proto"
        {{
            def Mesh "M"
            {{
                {TRIANGLE}
            }}
        }}"#
    );
    let stage = moving_crowd("/Mover/Crowd/Proto", &body)
        .replace("point3f[] positions = [(1, 0, 0), (5, 0, 0)]\n", "\n");
    let a = cook("instances-moving-hung", &stage);
    let (skeleton, joint, _) = hung(&a, &ModelName::source("Proto").entry("u"));
    assert_eq!(skeleton, AssetId::from_name("u/skeleton"));
    assert_eq!(joint, 1);
    // The rows stand in the joint's bind space: the joint adds what the prim above moved.
    let (_, end) = posed(&a, &ModelName::WHOLE, "xform", 1.0);
    let at = transforms_at(&a, &ModelName::source("Proto").entry("u"), 1.0);
    let got = end[joint].transform_point3(at[0].transform_point3(Vec3::ZERO));
    assert!(got.abs_diff_eq(Vec3::new(1.0, 5.0, 0.0), 1e-3), "{got}");
}

/// 20 000 instances are that many records of one shared model, however a page splits them, and
/// each record keeps its own rows.
#[test]
fn many_moving_copies_stay_records_of_one_model() {
    let n = 20_000;
    let spot = |i: usize, y: usize| format!("({}, {y}, {})", i % 200 * 3, i / 200 * 3);
    let list = |y: usize| Vec::from_fn(n, |i| spot(i, y)).join(", ");
    let a = cook(
        "instances-many",
        &instancing(&format!(
            r#"int[] protoIndices = [{}]
    point3f[] positions.timeSamples = {{ 0: [{}], 10: [{}] }}"#,
            vec!["0"; n].join(", "),
            list(0),
            list(4),
        )),
    );
    assert!(!has(&a, "u/skeleton"));
    let models = a
        .entries()
        .iter()
        .filter(|e| e.class == Class::Model as u16);
    assert_eq!(models.count(), 2, "one per prototype");
    let at = transforms_at(&a, &ModelName::source("Proto").entry("u"), 0.5);
    assert_eq!(at.len(), n);
    let mut got: Vec<[i32; 3]> = at
        .iter()
        .map(|m| m.w_axis.truncate().to_array().map(|x| x.round() as i32))
        .collect();
    let mut want: Vec<[i32; 3]> = (0..n as i32)
        .map(|i| [i % 200 * 3, 2, i / 200 * 3])
        .collect();
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want);
}

/// `pointInstancer.cpp`, `_GetPrototypePathsForInstanceTransforms`: an index outside the prototypes
/// fails that call alone, at that time. USD defines no non-finite value, and a copy can't hold
/// one, so it is that instance alone that is skipped. Neither stops the cook.
#[test]
fn a_bad_sample_loses_its_instances_there_and_nothing_else() {
    let d = dir("instances-bad-samples");
    let (moving, warnings) = cook_with_warnings(
        &d,
        &instancing(
            r#"int[] protoIndices.timeSamples = { 0: [0, 0], 10: [0, 5], 20: [0, 0] }
    point3f[] positions = [(0, 0, 0), (5, 0, 0)]"#,
        ),
        Subdivision::Hull,
    );
    assert_copies(&moving, 0.5, &[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]);
    assert_copies(&moving, 1.5, &[]);
    assert_copies(&moving, 2.5, &[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]);
    let told = warnings.iter().filter(|w| w.contains("protoIndex 5"));
    assert_eq!(told.count(), 1, "{warnings:?}");
    let (still, warnings) = cook_with_warnings(
        &d,
        &instancing(
            r#"int[] protoIndices = [0, 5]
    point3f[] positions = [(0, 0, 0), (5, 0, 0)]"#,
        ),
        Subdivision::Hull,
    );
    assert_eq!(
        origins(&still, &ModelName::source("Proto").entry("u")),
        Vec::<[i32; 3]>::new()
    );
    assert!(warnings.iter().any(|w| w.contains("protoIndex 5")));
    let (spent, warnings) = cook_with_warnings(
        &d,
        &instancing(
            r#"int[] protoIndices = [0, 0]
    point3f[] positions.timeSamples = { 0: [(0, 0, 0), (5, 0, 0)], 10: [(0, 2, 0), (inf, 0, 0)], 20: [(0, 2, 0), (5, 0, 0)] }"#,
        ),
        Subdivision::Hull,
    );
    assert_copies(&spent, 0.5, &[[0.0, 1.0, 0.0]]);
    assert_copies(&spent, 2.0, &[[0.0, 2.0, 0.0], [5.0, 0.0, 0.0]]);
    let told = warnings
        .iter()
        .filter(|w| w.contains("instance 1 is not finite"));
    assert_eq!(told.count(), 1, "{warnings:?}");
    let (held, warnings) = cook_with_warnings(
        &d,
        &instancing(
            r#"int[] protoIndices = [0, 0]
    point3f[] positions = [(1, 0, 0), (inf, 0, 0)]"#,
        ),
        Subdivision::Hull,
    );
    assert_eq!(
        origins(&held, &ModelName::source("Proto").entry("u")),
        [[1000, 0, 0]]
    );
    assert!(warnings.iter().any(|w| w.contains("not finite")));
}

/// usdLux `schema.usda`: `MeshLightAPI` applies `LightAPI` and overrides `light:materialSyncMode`
/// to `materialGlowTintsLight` (`LightAPI`'s own fallback is `noMaterialResponse`), under which
/// "all primary and secondary rays see the emissive/glow response as dictated by the bound
/// Material while the base color seen by light rays (which is then modulated by all of the other
/// LightAPI controls) is the multiplication of the color feeding the emission/glow input of the
/// Material [...] with the scalar or pattern input to *inputs:color*". A mesh light whose terms
/// multiply the glow by 1 is its material as it is, with no light record; one that shows light
/// rays anything else fails by name, as the scene's emitters show light rays what other rays see.
#[test]
fn a_mesh_light_cooks_where_light_rays_see_the_glow_of_its_material() {
    use orr_pack::layout::LayoutInfo;
    let stage = |api: &str, bound: bool, inputs: &str| {
        let binding = if bound {
            "rel material:binding = </M>"
        } else {
            ""
        };
        let apis = match api {
            "" => r#""MaterialBindingAPI""#.to_string(),
            api => format!(r#""MaterialBindingAPI", "{api}""#),
        };
        format!(
            r#"def Mesh "Tri" (
    prepend apiSchemas = [{apis}]
)
{{
    {TRIANGLE}
    {binding}
    {inputs}
}}

def Material "M"
{{
    token outputs:surface.connect = </M/S.outputs:surface>

    def Shader "S"
    {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:emissiveColor = (0.5, 1, 2)
        token outputs:surface
    }}
}}"#
        )
    };
    let unlit = cook("mesh-light-unlit", &stage("", true, ""));
    let glow = blob(
        &unlit,
        &MaterialName::new(MaterialBase::Path("/M".into())).entry("u"),
        0,
    );
    for (name, api, bound, inputs) in [
        ("fallbacks", "MeshLightAPI", true, ""),
        (
            "exposure-undoes-intensity",
            "MeshLightAPI",
            true,
            "float inputs:intensity = 2\n    float inputs:exposure = -1",
        ),
        // "the default value of 6500 will always result in white".
        (
            "white-temperature",
            "MeshLightAPI",
            true,
            "bool inputs:enableColorTemperature = 1",
        ),
    ] {
        let a = cook(&format!("mesh-light-{name}"), &stage(api, bound, inputs));
        let m = MaterialName::new(MaterialBase::Path("/M".into())).entry("u");
        assert_eq!(blob(&a, &m, 0), glow, "{name}");
        let layout = LayoutInfo::parse(&blob(&a, &orr_pack::names::layout("u"), 0)).unwrap();
        let lights = layout
            .partitions
            .iter()
            .map(|p| p.lights.len())
            .sum::<usize>();
        assert_eq!(lights, 0, "{name}");
    }
    // A material that doesn't glow tints nothing: light rays see the 0 every other ray sees.
    let dark = stage("MeshLightAPI", true, "float inputs:intensity = 5")
        .replace("color3f inputs:emissiveColor = (0.5, 1, 2)", "");
    let a = cook("mesh-light-dark", &dark);
    let layout = LayoutInfo::parse(&blob(&a, &orr_pack::names::layout("u"), 0)).unwrap();
    assert!(layout.partitions.iter().all(|p| p.lights.is_empty()));
    for (name, api, bound, inputs, says) in [
        (
            "intensity",
            "MeshLightAPI",
            true,
            "float inputs:intensity = 2",
            "multiplies its material's glow",
        ),
        (
            "color",
            "MeshLightAPI",
            true,
            "color3f inputs:color = (1, 0.5, 1)",
            "multiplies its material's glow",
        ),
        (
            "normalize",
            "MeshLightAPI",
            true,
            "bool inputs:normalize = 1",
            "inputs:normalize",
        ),
        (
            "independent",
            "MeshLightAPI",
            true,
            "uniform token light:materialSyncMode = \"independent\"",
            "light:materialSyncMode independent",
        ),
        (
            "light-api",
            "LightAPI",
            true,
            "",
            "light:materialSyncMode noMaterialResponse",
        ),
        ("unbound", "MeshLightAPI", false, "", "no Material binds"),
    ] {
        let d = dir(&format!("mesh-light-{name}"));
        let Err(e) = cook_at(&d, &stage(api, bound, inputs), UsdSettings::default()) else {
            panic!("{name}: cooked");
        };
        let e = e.to_string();
        assert!(e.contains("/Tri") && e.contains(says), "{name}: {e}");
    }
}

/// A drawn `Volume` warns by name, as no layout record places a volume or gives it a medium; an
/// invisible one is not drawn.
#[test]
fn a_drawn_volume_warns_that_it_is_not_cooked() {
    let stage = format!(
        r#"def Mesh "Tri"
{{
    {TRIANGLE}
}}

def Volume "Smoke"
{{
    rel field:density = </Smoke/Density>

    def OpenVDBAsset "Density"
    {{
        asset filePath = @smoke.vdb@
        token fieldName = "density"
    }}
}}

def Volume "Hidden"
{{
    token visibility = "invisible"
}}"#
    );
    let (_, warnings) = cook_with_warnings(&dir("volume-warns"), &stage, Subdivision::Hull);
    let told = |p: &str| {
        warnings
            .iter()
            .any(|w| w.contains(p) && w.contains("Volume"))
    };
    assert!(told("/Smoke") && !told("/Hidden"), "{warnings:?}");
}

/// The strands of groom entry `name`, its sections, and the materials of model `model`, which has
/// it.
fn groom(a: &Archive, name: &str) -> (GroomInfo, Strands) {
    let info = GroomInfo::parse(&blob(a, name, 0)).unwrap();
    let strands = Strands::parse(&info, &blob(a, name, 1)).unwrap();
    (info, strands)
}

/// What moves the strands of groom entry `name`.
fn simulation(a: &Archive, name: &str) -> Simulation {
    Simulation::parse(&blob(a, name, 2)).unwrap()
}

/// Each strand's position and radius per vertex.
fn strands(s: &Strands) -> Vec<Vec<[f32; 4]>> {
    let ranges = s.strands.windows(2).map(|w| w[0] as usize..w[1] as usize);
    let of = |v: &StrandVertex| Vec3::from(v.position).extend(v.radius).to_array();
    ranges
        .map(|r| s.vertices[r].iter().map(of).collect())
        .collect()
}

/// `BasisCurves` prim `Hair` of `counts` curves with these points and `attributes`.
fn curves(counts: &str, points: &[[f32; 3]], attributes: &str) -> String {
    format!(
        r#"def BasisCurves "Hair"
{{
    int[] curveVertexCounts = {counts}
    point3f[] points = {}
    {attributes}
}}"#,
        usd_list(points.iter().copied())
    )
}

/// A width of 0.1 along every curve.
const THICK: &str = r#"float[] widths = [0.1] (interpolation = "constant")"#;

/// Points that turn enough for a segment to take many pieces.
const BENT: [[f32; 3]; 7] = [
    [0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.5],
    [1.0, 0.0, 1.0],
    [2.0, -1.0, 1.0],
    [3.0, 0.0, 0.0],
    [3.0, 2.0, -1.0],
];

/// `schema.usda` of usdGeom, `BasisCurves`: "The first segment of a cubic (nonperiodic) curve is
/// always defined by its first four points. The vstep is the increment used to determine what
/// vertex indices define the next segment", "For periodic curves, at least one of the curve's
/// initial vertices are repeated to close the curve", and a pinned curve has the phantom points
/// "P[-1] = 2 * P[0] - P[1]" and "P[n] = 2 * P[n-1] - P[n-2]". Strands stay within `strand_error`
/// of what those segments' basis matrices give.
#[test]
fn a_curves_basis_and_wrap_decide_its_segments() {
    type Basis = [[f32; 4]; 4];
    // Rows of t^3, t^2, t and 1.
    let sixth = |m: Basis, by: f32| m.map(|r| r.map(|x| x / by));
    let bezier: Basis = [
        [-1.0, 3.0, -3.0, 1.0],
        [3.0, -6.0, 3.0, 0.0],
        [-3.0, 3.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ];
    let bspline = sixth(
        [
            [-1.0, 3.0, -3.0, 1.0],
            [3.0, -6.0, 3.0, 0.0],
            [-3.0, 0.0, 3.0, 0.0],
            [1.0, 4.0, 1.0, 0.0],
        ],
        6.0,
    );
    let catmull_rom = sixth(
        [
            [-1.0, 3.0, -3.0, 1.0],
            [2.0, -5.0, 4.0, -1.0],
            [-1.0, 0.0, 1.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
        ],
        2.0,
    );
    let p = BENT.map(Vec3::from);
    let phantom = |a: usize, b: usize| p[a] * 2.0 - p[b];
    let run = |ix: &[usize]| ix.iter().map(|&i| p[i]).collect::<Vec<_>>();
    let pinned = |n: usize| {
        let mut all = vec![phantom(0, 1)];
        all.extend(&p[..n]);
        all.push(phantom(n - 1, n - 2));
        all
    };
    let whole = [0, 1, 2, 3, 4, 5, 6];
    // Each case's control points unpacked, their step and the points it is given.
    let cases = [
        ("bezier", "nonperiodic", &bezier, run(&whole), 3, 7),
        ("bezier", "pinned", &bezier, run(&whole), 3, 7),
        (
            "bezier",
            "periodic",
            &bezier,
            run(&[0, 1, 2, 3, 4, 5, 0]),
            3,
            6,
        ),
        ("bspline", "nonperiodic", &bspline, run(&whole), 1, 7),
        ("bspline", "pinned", &bspline, pinned(7), 1, 7),
        ("bspline", "pinned", &bspline, pinned(3), 1, 3),
        (
            "bspline",
            "periodic",
            &bspline,
            run(&[0, 1, 2, 3, 4, 0, 1, 2]),
            1,
            5,
        ),
        ("catmullRom", "nonperiodic", &catmull_rom, run(&whole), 1, 7),
        ("catmullRom", "pinned", &catmull_rom, pinned(7), 1, 7),
        ("catmullRom", "pinned", &catmull_rom, pinned(2), 1, 2),
    ];
    for (basis, wrap, matrix, controls, step, points) in cases {
        let what = format!("{basis}-{wrap}-{points}");
        let mut counts = Vec::new();
        for error in [1e-2f32, 1e-4] {
            let stage = curves(
                &format!("[{points}]"),
                &BENT[..points],
                &format!(
                    r#"uniform token basis = "{basis}"
    uniform token wrap = "{wrap}"
    {THICK}"#
                ),
            );
            let settings = UsdSettings {
                strand_error: f64::from(error),
                ..UsdSettings::default()
            };
            let a = cook_at(&dir(&format!("curves-{what}")), &stage, settings).unwrap();
            let (_, held) = groom(&a, "u/groom");
            let held = strands(&held);
            assert_eq!(held.len(), 1, "{what}");
            let line: Vec<Vec3> = held[0].iter().map(|v| Vec3::from_slice(v)).collect();
            assert!(held[0].iter().all(|v| v[3] == 0.05), "{what}: {held:?}");
            counts.push(line.len());

            let mut exact = Vec::new();
            for s in 0..(controls.len() - 4) / step + 1 {
                let c = &controls[s * step..s * step + 4];
                for i in 0..=64 {
                    let t = i as f32 / 64.0;
                    let powers = [t * t * t, t * t, t, 1.0];
                    let w = |k: usize| (0..4).map(|r| powers[r] * matrix[r][k]).sum::<f32>();
                    exact.push((0..4).map(|k| c[k] * w(k)).sum::<Vec3>());
                }
            }
            let ends = [
                (line[0], exact[0]),
                (line[line.len() - 1], exact[exact.len() - 1]),
            ];
            for (got, want) in ends {
                assert!(got.distance(want) < 1e-5, "{what}: {got} is not {want}");
            }
            let to_piece = |at: Vec3, a: Vec3, b: Vec3| {
                let t = (at - a).dot(b - a) / (b - a).length_squared().max(1e-12);
                at.distance(a.lerp(b, t.clamp(0.0, 1.0)))
            };
            for at in exact {
                let pieces = line.windows(2).map(|w| to_piece(at, w[0], w[1]));
                let off = pieces.fold(f32::MAX, f32::min);
                assert!(
                    off < error * 1.01 + 1e-6,
                    "{what}: {at} stands off by {off}"
                );
            }
        }
        // A hundredth of the distance takes ten times the pieces, and a straight curve one.
        let ratio = (counts[1] - 1) as f32 / (counts[0] - 1) as f32;
        let want = if points == 2 { 1.0..=1.0 } else { 5.0..=10.0 };
        assert!(want.contains(&ratio), "{what}: {counts:?} points");
    }

    let straight = |wrap: &str| {
        let attributes = format!(
            r#"uniform token type = "linear"
    uniform token wrap = "{wrap}"
    {THICK}"#
        );
        let a = cook(
            &format!("curves-linear-{wrap}"),
            &curves("[4, 3]", &BENT, &attributes),
        );
        let held = strands(&groom(&a, "u/groom").1);
        let mut lengths: Vec<usize> = held.iter().map(Vec::len).collect();
        lengths.sort_unstable();
        lengths
    };
    assert_eq!(straight("nonperiodic"), [3, 4]);
    assert_eq!(straight("periodic"), [4, 5]);
}

/// `schema.usda` of usdGeom: "Curves with only widths defined are imaged as tubes with radius
/// 'width / 2'", "If 'widths' and 'primvars:widths' are both specified, the latter has
/// precedence", and "Per vertex data should be the same size as the number of vertices in your
/// curve", interpolated by the basis, where `varying` data are linear across segments and hold
/// `segmentCounts[i] + 1` values of a curve, `segmentCounts[i]` of a periodic one.
/// `ComputeVaryingDataSize` counts none for the segments that pinning adds.
#[test]
fn widths_interpolate_as_their_primvar_does() {
    let radii = |name: &str, counts: &str, attributes: &str| {
        let a = cook(name, &curves(counts, &BENT, attributes));
        let held = strands(&groom(&a, "u/groom").1);
        let mut held: Vec<Vec<f32>> = held
            .into_iter()
            .map(|s| s.into_iter().map(|v| v[3]).collect())
            .collect();
        held.sort_by(|a, b| a.partial_cmp(b).unwrap());
        held
    };
    let widths = |values: &str, interpolation: &str| {
        format!("float[] widths = {values} (interpolation = \"{interpolation}\")")
    };
    let linear = "uniform token type = \"linear\"";
    let constant = widths("[0.5]", "constant");
    let held = radii("widths-constant", "[7]", &format!("{linear}\n{constant}"));
    assert_eq!(held, [[0.25; 7]]);
    let uniform = widths("[0.5, 1]", "uniform");
    let held = radii("widths-uniform", "[3, 4]", &format!("{linear}\n{uniform}"));
    assert_eq!(held, [vec![0.25; 3], vec![0.5; 4]]);
    let vertex = widths("[1, 2, 3, 4, 5, 6, 0]", "vertex");
    let held = radii("widths-vertex", "[3, 4]", &format!("{linear}\n{vertex}"));
    assert_eq!(held, [vec![0.5, 1.0, 1.5], vec![2.0, 2.5, 3.0, 0.0]]);
    let both = format!("{linear}\n{constant}\nfloat[] primvars:widths = [2]");
    assert_eq!(radii("widths-primvar", "[7]", &both), [[1.0; 7]]);

    let ends = |name: &str, basis: &str, wrap: &str, counts: &str, values: &str| {
        let attributes = format!(
            "uniform token basis = \"{basis}\"\nuniform token wrap = \"{wrap}\"\n{}",
            widths(values, "varying")
        );
        let held = radii(name, counts, &attributes);
        assert_eq!(held.len(), 1, "{name}");
        let peak = held[0].iter().copied().fold(0.0, f32::max);
        [held[0][0], peak, held[0][held[0].len() - 1]]
    };
    // Two segments of a Bézier curve, whose ends hold these widths.
    let bezier = ends(
        "widths-varying",
        "bezier",
        "nonperiodic",
        "[7]",
        "[2, 6, 4]",
    );
    assert_eq!(bezier, [1.0, 3.0, 2.0]);
    let closed = ends("widths-closed", "bezier", "periodic", "[6]", "[2, 6]");
    assert_eq!(closed, [1.0, 3.0, 1.0]);
    // A pinned curve of 7 points has 6 segments, 2 of them between phantom points.
    let pinned = |name: &str, values: &str| ends(name, "bspline", "pinned", "[7]", values);
    let all = pinned("widths-pinned", "[2, 4, 6, 8, 6, 4, 2]");
    assert_eq!(all, [1.0, 4.0, 1.0]);
    let without = pinned("widths-pinned-sized", "[4, 6, 8, 6, 2]");
    assert_eq!(without, [2.0, 4.0, 1.0]);

    // The transform of a prim scales its curves' widths with them.
    let scaled = format!(
        "{linear}\n{constant}\ndouble3 xformOp:scale = (2, 2, 2)\n\
         uniform token[] xformOpOrder = [\"xformOp:scale\"]"
    );
    assert_eq!(radii("widths-scaled", "[7]", &scaled), [[0.5; 7]]);

    // A basis that passes through its points overshoots them, and nothing is thinner than 0.
    let cubic = "uniform token basis = \"catmullRom\"\nuniform token wrap = \"pinned\"";
    let spiked = |values: &str| format!("{cubic}\n{}", widths(values, "vertex"));
    let held = radii("widths-overshoot", "[7]", &spiked("[0, 0, 0, 4, 0, 0, 0]"));
    let ends = [held[0][0], held[0][held[0].len() - 1]];
    assert_eq!(ends, [0.0; 2]);
    assert!(held[0].iter().all(|&r| r >= 0.0), "{held:?}");
    assert!(held[0].contains(&2.0), "{held:?}");
    let below = curves("[7]", &BENT, &spiked("[1, 1, 1, -1, 1, 1, 1]"));
    let e = cook_at(&dir("widths-below"), &below, UsdSettings::default());
    let e = e.err().expect("a width below 0").to_string();
    assert!(e.contains("/Hair") && e.contains("a width of -1"), "{e}");
}

/// Curves of no width along them draw nothing, and what cooks as something else, or as nothing,
/// warns.
#[test]
fn curves_that_do_not_cook_as_authored_warn() {
    let told = |name: &str, stage: &str| {
        let stage = format!("def Mesh \"Tri\"\n{{\n    {TRIANGLE}\n}}\n{stage}");
        cook_and_warn(&dir(name), HEAD, &stage, UsdSettings::default()).unwrap()
    };
    let says = |warnings: &[String], what: &str| {
        let of_hair = warnings.iter().filter(|w| w.contains("/Hair"));
        assert_eq!(
            of_hair.filter(|w| w.contains(what)).count(),
            usize::from(!what.is_empty()),
            "{what}: {warnings:?}"
        );
    };
    let (a, warnings) = told("curves-no-widths", &curves("[7]", &BENT, ""));
    assert!(!has(&a, "u/groom"));
    says(&warnings, "without widths");

    // Only guides need no width.
    let halves = |attributes: &str| {
        let linear = "uniform token type = \"linear\"";
        let marked = "int[] primvars:groom_guide = [0, 1] (interpolation = \"uniform\")";
        curves(
            "[3, 4]",
            &BENT,
            &format!("{linear}\n{marked}\n{attributes}"),
        )
    };
    let (a, warnings) = told("curves-guides-bare", &halves(""));
    assert!(groom(&a, "u/groom").1.vertices.is_empty());
    let guides = simulation(&a, "u/groom").guides;
    let tips: Vec<[f32; 3]> = guides.vertices.iter().map(|v| v.position).collect();
    assert_eq!(tips, BENT[3..]);
    says(&warnings, "without widths");
    let none = "float[] widths = [0.1, 0] (interpolation = \"uniform\")";
    let (a, warnings) = told("curves-guides-thin", &halves(none));
    assert_eq!(strands(&groom(&a, "u/groom").1).len(), 1);
    assert_eq!(simulation(&a, "u/groom").guides.vertices.len(), 4);
    says(&warnings, "");

    let normals = format!("normal3f[] normals = [(0, 0, 1)]\n{THICK}");
    let (a, warnings) = told("curves-normals", &curves("[7]", &BENT, &normals));
    assert!(has(&a, "u/groom"));
    says(&warnings, "ribbons");

    // "(curveVertexCounts[i] - 4) % vstep == 0"
    let (a, warnings) = told("curves-counts", &curves("[4, 3]", &BENT, THICK));
    assert_eq!(groom(&a, "u/groom").0.header.strands.count, 2);
    says(&warnings, "1 curves");

    let uneven = format!(
        "{THICK}\ndouble3 xformOp:scale = (1, 2, 1)\n\
         uniform token[] xformOpOrder = [\"xformOp:scale\"]"
    );
    let (_, warnings) = told("curves-uneven", &curves("[7]", &BENT, &uneven));
    says(&warnings, "unevenly");

    let subset = format!("{THICK}\ndef GeomSubset \"Part\"\n{{\n    int[] indices = [0]\n}}");
    let (a, warnings) = told("curves-subset", &curves("[7]", &BENT, &subset));
    assert!(has(&a, "u/groom"));
    says(&warnings, "GeomSubsets");

    let bald = "float[] widths = [0, 0, 0, 0, 0, 0, 0]";
    let (a, warnings) = told("curves-bald", &curves("[7]", &BENT, bald));
    assert!(!has(&a, "u/groom"));
    says(&warnings, "");

    for ty in ["NurbsCurves", "HermiteCurves"] {
        let stage = curves("[7]", &BENT, THICK).replace("BasisCurves", ty);
        let (a, warnings) = told(&format!("curves-{ty}"), &stage);
        assert!(!has(&a, "u/groom"));
        says(&warnings, ty);
    }

    let short = curves("[7, 7]", &BENT, THICK);
    let e = cook_at(&dir("curves-short"), &short, UsdSettings::default());
    let e = e.err().expect("two curves of one's points").to_string();
    assert!(e.contains("/Hair") && e.contains("14 points"), "{e}");
}

/// Curves cook beside a model's meshes with the material they bind, uvs from the top left and
/// what the material reads of the vertex color stream, and those that `primvars:groom_guide`
/// marks (`schema.usda` of Unreal's groom schemas) in sections of their own, which no one draws.
#[test]
fn curves_take_materials_uvs_colors_and_guides() {
    let reader = r#"def Shader "C"
    {
        uniform token info:id = "UsdPrimvarReader_float3"
        string inputs:varname = "displayColor"
        float3 outputs:result
    }"#;
    let hair = |name: &str, attributes: &str| {
        let points = [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        curves(
            "[2, 2]",
            &points,
            &format!("uniform token type = \"linear\"\n{attributes}"),
        )
        .replace("Hair", name)
    };
    let colored = hair(
        "Hair",
        &format!(
            r#"{THICK}
    rel material:binding = </M>
    texCoord2f[] primvars:st = [(0.25, 0), (0.5, 1)] (interpolation = "uniform")
    int[] primvars:groom_guide = [0, 1] (interpolation = "uniform")
    color3f[] primvars:displayColor = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)] (
        interpolation = "vertex"
    )"#
        ),
    );
    let plain = hair("Plain", THICK);
    // The mesh holds what the curves do of the primvar, so they share a material.
    let painted = "color3f[] primvars:displayColor = [(1, 1, 1), (1, 1, 1), (1, 1, 1)] (
        interpolation = \"vertex\"
    )";
    let inputs = "color3f inputs:diffuseColor.connect = </M/C.outputs:result>";
    let stage = format!("{}\n{colored}\n{plain}", previewed(inputs, reader, painted));
    let a = cook("curves-materials", &stage);
    let model = ModelInfo::parse(&blob(&a, "u", 0)).unwrap();
    assert_eq!(model.header.groom, AssetId::from_name("u/groom"));
    assert_ne!(model.header.mesh, AssetId::NONE);

    let (info, held) = groom(&a, "u/groom");
    let strands: Vec<u32> = info.sections.iter().map(|s| s.strands.count).collect();
    assert_eq!(strands, [1, 2]);
    // The mesh's section comes first.
    let bound = AssetId::from_name(&MaterialName::new(MaterialBase::Path("/M".into())).entry("u"));
    let default = AssetId::from_name(&MaterialName::new(MaterialBase::Default).entry("u"));
    assert_eq!(model.materials.len(), 3);
    let of = |section: usize| (model.materials[1 + section], section);
    let (of_hair, of_plain) = match of(0).0 == bound {
        true => (0, 1),
        false => (1, 0),
    };
    assert_eq!(of(of_hair).0, bound);
    assert_eq!(of(of_plain).0, default);

    assert!(!info.header.per_vertex(info.header.uvs));
    let strand = info.sections[of_hair].strands.first as usize;
    assert_eq!(held.uvs[strand], [0.25, 1.0]);
    let guides = simulation(&a, "u/groom").guides;
    let tips: Vec<[f32; 3]> = guides.vertices.iter().map(|v| v.position).collect();
    assert_eq!(tips, [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]);
    let color = |v: u32| held.colors[v as usize].map(|h| half::f16::from_bits(h).to_f32());
    let red = rec2020([1.0, 0.0, 0.0]);
    let first = color(info.sections[of_hair].vertices.first);
    let near = |a: [f32; 4], b: [f32; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-3);
    assert!(
        near(first, red) || near(first, [1.0, 0.0, 0.0]),
        "{first:?}"
    );
    assert_eq!(color(info.sections[of_plain].vertices.first), [1.0; 4]);

    // Only what is drawn bounds the model.
    assert!(info.header.bounds.max[0] >= 1.05 && info.header.bounds.max[0] < 1.0501);
    let on = hair(
        "Hair",
        &format!(
            "{THICK}\ntexCoord2f[] primvars:st = [(0, 0), (0, 1), (1, 0), (1, 1)] (interpolation = \"vertex\")"
        ),
    );
    let (info, held) = groom(&cook("curves-uvs", &on), "u/groom");
    assert!(info.header.per_vertex(info.header.uvs));
    assert_eq!(held.uvs, [[0.0, 1.0], [0.0, 0.0], [1.0, 1.0], [1.0, 0.0]]);

    // A texture's coordinates are any primvar, which takes a mesh's second set and the only one
    // of curves.
    let ripple = "texCoord2f[] primvars:ripple = [(0.25, 0), (0.5, 1), (0.75, 0)]";
    let on = hair(
        "Hair",
        &format!(
            "{THICK}\nrel material:binding = </M>\n\
             texCoord2f[] primvars:ripple = [(0.25, 0), (0.5, 1)] (interpolation = \"uniform\")"
        ),
    );
    let prims = format!(
        "{}\n{}",
        texture("T", ""),
        READER.replace("\"st\"", "\"ripple\"")
    );
    let mesh = format!("{ripple} (interpolation = \"vertex\")");
    let inputs = "color3f inputs:diffuseColor.connect = </M/T.outputs:rgb>
        normal3f inputs:normal = (0, 0.6, 0.8)";
    let stage = format!("{}\n{on}", previewed(inputs, &prims, &mesh));
    let a = shaded("curves-named-uvs", &stage, &gradient());
    assert_eq!(groom(&a, "u/groom").1.uvs, [[0.25, 1.0], [0.5, 0.0]]);
    let model = ModelInfo::parse(&blob(&a, "u", 0)).unwrap();
    let sets = model.materials.iter().map(|&m| {
        let m = Material::from_bytes(&read(&a, &a.blobs(a.find(m).unwrap())[0])).unwrap();
        m.textures[slot::BASE_COLOR].uv_set
    });
    assert_eq!(sets.collect::<Vec<_>>(), [1, 0]);

    // Curves have no room for a second one, which reads the first.
    let prims = format!("{prims}\n{}", texture("U", "").replace("/R.", "/Q."));
    let prims = format!("{prims}\n{}", READER.replace("\"R\"", "\"Q\""));
    let inputs = format!("{inputs}\nfloat inputs:roughness.connect = </M/U.outputs:r>");
    let d = dir("curves-two-uvs");
    std::fs::write(d.join("tex.png"), gradient()).unwrap();
    let body = format!("{}\n{}", previewed(&inputs, &prims, &mesh), on).replace(
        "primvars:ripple = [(0.25, 0), (0.5, 1)]",
        "primvars:st = [(0.25, 0), (0.5, 1)] (interpolation = \"uniform\")
             texCoord2f[] primvars:ripple = [(0.75, 0), (1, 1)]",
    );
    let (a, warnings) = cook_and_warn(&d, HEAD, &body, UsdSettings::default()).unwrap();
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("primvars ripple besides st")),
        "{warnings:?}"
    );
    assert_eq!(groom(&a, "u/groom").1.uvs, [[0.25, 1.0], [0.5, 0.0]]);
}

/// Curves take a MaterialX `chiang_hair_bsdf` through the `surface` that `outputs:mtlx:surface`
/// reads, its color from a primvar. It scatters light about a curve's direction, which a mesh
/// bound to it lacks.
#[test]
fn curves_take_a_hair_bsdf_that_meshes_cannot() {
    let shader = |name: &str, id: &str, inputs: &str, output: &str| {
        format!(
            r#"def Shader "{name}"
    {{
        uniform token info:id = "{id}"
        {inputs}
        {output}
    }}
    "#
        )
    };
    let shaders = [
        shader(
            "S",
            "ND_surface",
            "token inputs:bsdf.connect = </M/H.outputs:out>",
            "token outputs:out",
        ),
        shader(
            "H",
            "ND_chiang_hair_bsdf",
            "vector3f inputs:absorption_coefficient.connect = </M/A.outputs:absorption>
        float2 inputs:roughness_TT.connect = </M/R.outputs:roughness_TT>",
            "token outputs:out",
        ),
        shader(
            "R",
            "ND_chiang_hair_roughness",
            "float inputs:azimuthal = 1",
            "float2 outputs:roughness_TT",
        ),
        shader(
            "A",
            "ND_chiang_hair_absorption_from_color",
            "color3f inputs:color.connect = </M/C.outputs:out>",
            "vector3f outputs:absorption",
        ),
        shader("C", "ND_geomcolor_color3", "", "color3f outputs:out"),
    ];
    let material = format!(
        "def Material \"M\"\n{{\n    token outputs:mtlx:surface.connect = </M/S.outputs:out>\n    {}\n}}",
        shaders.concat()
    );
    let binds = "rel material:binding = </M>";
    let painted = format!(
        r#"{THICK}
    {binds}
    color3f[] primvars:displayColor = [(0.5, 0.25, 0.125)] (interpolation = "constant")"#
    );
    let a = cook(
        "curves-bsdf",
        &format!("{}\n{material}", curves("[7]", &BENT, &painted)),
    );
    let name = MaterialName::new(MaterialBase::Path("/M".into())).entry("u");
    let m = Material::from_bytes(&blob(&a, &name, 0)).unwrap();
    assert_eq!(m.hair, 1);
    let color = rec2020([0.5, 0.25, 0.125]);
    assert!((0..3).all(|k| (m.base_color[k] - color[k]).abs() < 1e-5));
    assert!((m.strands.roughness_tt[1] - 6.831).abs() < 1e-3);

    let mesh = format!("def Mesh \"Tri\"\n{{\n    {TRIANGLE}\n    {binds}\n}}\n{material}");
    let e = cook_at(&dir("mesh-of-hair"), &mesh, UsdSettings::default());
    let e = e.err().expect("a mesh of hair").to_string();
    assert!(e.contains("/Tri") && e.contains("hair"), "{e}");
}

/// `schemas.dox` of usdSkel skins the points of any point-based prim, and a sampled xform moves
/// curves as it moves meshes: a groom of either takes the joints that pose it. An instancer
/// places curves as it does meshes.
#[test]
fn curves_follow_skeletons_and_instancers() {
    let hair = |api: &str, attributes: &str| {
        let points = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let attributes = format!("uniform token type = \"linear\"\n{THICK}\n{attributes}");
        curves("[2]", &points, &attributes).replace("\"Hair\"", &format!("\"Hair\" {api}"))
    };
    let bound = hair(
        r#"(prepend apiSchemas = ["SkelBindingAPI"])"#,
        &format!("rel skel:skeleton = </Hero/Rig>\n{INFLUENCES}"),
    );
    let still = hair("", "").replace("\"Hair\"", "\"Still\"");
    let hero = ModelName::source("Hero").with(Derived::Binding("Hair".into()));
    let a = cook("curves-skinned", &skinned("", &format!("{bound}\n{still}")));
    let (_, held) = groom(&a, &hero.groom("u"));
    let joints: Vec<([u16; 4], [u16; 4])> =
        held.skin.iter().map(|s| (s.joints, s.weights)).collect();
    assert_eq!(joints, [([1; 4], [65535, 0, 0, 0])]);
    let model = ModelInfo::parse(&blob(&a, &hero.entry("u"), 0)).unwrap();
    assert_ne!(model.header.skeleton, AssetId::NONE);
    // What binds nothing stands still, with the rest of the stage.
    let (_, held) = groom(&a, "u/groom");
    assert!(held.skin.is_empty());

    let moving = r#"double3 xformOp:translate.timeSamples = { 0: (0, 0, 0), 10: (3, 0, 0) }
        uniform token[] xformOpOrder = ["xformOp:translate"]"#;
    let a = cook("curves-moving", &hair("", moving));
    let info = ModelInfo::parse(&blob(&a, "u", 0)).unwrap();
    assert_eq!(info.header.mesh, AssetId::NONE);
    let sk = a.find(info.header.skeleton).expect("a rig");
    let sk = SkeletonInfo::parse(&read(&a, &a.blobs(sk)[0])).unwrap();
    let (_, held) = groom(&a, "u/groom");
    let mut pose = sk.rest.clone();
    let joint = usize::from(held.skin[0].joints[0]);
    pose[joint].translation[0] += 2.0;
    let (mut model, mut palette) = (
        vec![Affine3::IDENTITY; pose.len()],
        vec![Affine3::IDENTITY; pose.len()],
    );
    sk.model_pose(&pose, &mut model);
    sk.palette(&model, &mut palette);
    let tip = held.posed(&palette)[1];
    let tip = Vec3::from(tip) + sk.origin.as_vec3();
    assert!(tip.distance(Vec3::new(2.0, 1.0, 0.0)) < 1e-5, "{tip}");

    let stage = format!(
        r#"def PointInstancer "Lawn"
{{
    rel prototypes = [</Lawn/Hair>]
    int[] protoIndices = [0, 0]
    point3f[] positions = [(1, 0, 0), (4, 0, 0)]
    {}
}}"#,
        hair("", "")
    );
    let a = cook("curves-instanced", &stage);
    let blade = ModelName::source("Hair");
    assert_eq!(groom(&a, &blade.groom("u")).1.vertices.len(), 2);
    assert_eq!(origins(&a, &blade.entry("u")), [[1000, 0, 0], [4000, 0, 0]]);
}

/// Unreal's `GroomBindingAPI` binds the groom that `unreal:groomBinding:groom` targets to a mesh:
/// each strand follows the mesh where it is nearest to its root, by the joints that pose it there.
#[test]
fn a_bound_groom_follows_the_mesh_it_grows_on() {
    // Strands a quarter and three quarters of the way over the quad, 2 above it.
    let groom_at = |attributes: &str| {
        let points = [
            [0.25, 1.0, 0.5],
            [0.25, 2.0, 0.5],
            [0.75, 1.0, 0.5],
            [0.75, 2.0, 0.5],
        ];
        let hair = curves(
            "[2, 2]",
            &points,
            &format!("uniform token type = \"linear\"\n{THICK}\n{attributes}"),
        );
        format!(
            r#"def Xform "Groom" (prepend apiSchemas = ["GroomAPI"])
{{
    double3 xformOp:translate = (0, 1, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    {hair}
}}"#
        )
    };
    let quad = r#"uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 3, 2, 1]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]"#;
    let binds = "rel unreal:groomBinding:groom = </Groom>";

    // The skeletal root binds the groom, which stands outside it, for its first mesh.
    let head = format!(
        r#"def SkelRoot "Hero" (
    prepend apiSchemas = ["SkelBindingAPI", "GroomBindingAPI"]
)
{{
    {binds}
    {RIG}
    def Mesh "Head" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {{
        {quad}
        rel skel:skeleton = </Hero/Rig>
        int[] primvars:skel:jointIndices = [0, 1, 1, 0] (
            elementSize = 1
            interpolation = "vertex"
        )
        float[] primvars:skel:jointWeights = [1, 1, 1, 1] (
            elementSize = 1
            interpolation = "vertex"
        )
    }}
}}"#
    );
    let hero = ModelName::source("Hero");
    let a = cook("groom-bound-skin", &format!("{head}\n{}", groom_at("")));
    let origin = model_origin(&a, &hero.entry("u"));
    let (_, held) = groom(&a, &hero.groom("u"));
    let near = |s: &Influence, want: [f32; 2]| {
        let of = |j: u16| {
            let each = s.joints.iter().zip(&s.weights).filter(|p| *p.0 == j);
            each.map(|p| orr_pack::mesh::unorm16(*p.1)).sum::<f32>()
        };
        (0..2).all(|j| (of(j) - want[usize::from(j)]).abs() < 1e-4)
    };
    // An influence per strand, since each follows its root.
    assert_eq!(held.skin.len(), 2);
    for (strand, want) in held.skin.iter().zip([[0.75, 0.25], [0.25, 0.75]]) {
        assert!(near(strand, want), "{strand:?}");
    }
    let tip = Vec3::from(held.vertices[1].position) + origin;
    assert!(tip.distance(Vec3::new(0.25, 3.0, 0.5)) < 1e-5, "{tip}");

    // A mesh that an xform moves takes the strands along, and one that stands still has no joints.
    let mesh = |attributes: &str| {
        format!(
            r#"def Mesh "Head" (prepend apiSchemas = ["GroomBindingAPI"])
{{
    {binds}
    {quad}
    {attributes}
}}
{}"#,
            groom_at("")
        )
    };
    let moving = r#"double3 xformOp:translate.timeSamples = { 0: (0, 0, 0), 10: (3, 0, 0) }
        uniform token[] xformOpOrder = ["xformOp:translate"]"#;
    let a = cook("groom-bound-moving", &mesh(moving));
    let (_, held) = groom(&a, "u/groom");
    let [a_strand, another] = held.skin[..] else {
        panic!("{:?}", held.skin);
    };
    assert_eq!(a_strand, another);
    assert_eq!(a_strand.weights, [u16::MAX, 0, 0, 0]);
    // The strands follow it where nothing draws it too.
    let hidden = format!("{moving}\ntoken visibility = \"invisible\"");
    let a = cook("groom-bound-hidden", &mesh(&hidden));
    assert_eq!(groom(&a, "u/groom").1.skin, held.skin);
    let a = cook("groom-bound-still", &mesh(""));
    assert!(groom(&a, "u/groom").1.skin.is_empty());

    // Unreal reads the binding of a groom that `GroomAPI` marks.
    let unmarked = mesh("").replace(
        r#""Groom" (prepend apiSchemas = ["GroomAPI"])"#,
        "\"Groom\"",
    );
    let (_, warnings) = cook_and_warn(
        &dir("groom-bound-unmarked"),
        HEAD,
        &unmarked,
        UsdSettings::default(),
    )
    .unwrap();
    assert!(
        warnings.iter().any(|w| w.contains("GroomAPI")),
        "{warnings:?}"
    );

    // A mesh that cooks into a model of its own takes no strands along.
    let settings = UsdSettings {
        models: ["Head", "Groom"]
            .map(|node| NodeSelect { node: node.into() })
            .to_vec(),
        ..Default::default()
    };
    let simulated = moving.replacen(
        "double3",
        "bool physics:rigidBodyEnabled = 1\n        double3",
        1,
    );
    let bodied = mesh(&simulated).replace(
        "[\"GroomBindingAPI\"]",
        "[\"GroomBindingAPI\", \"PhysicsRigidBodyAPI\"]",
    );
    for (name, stage) in [("moving", mesh(moving)), ("body", bodied)] {
        let at = dir(&format!("groom-bound-apart-{name}"));
        let (a, warnings) = cook_and_warn(&at, HEAD, &stage, settings.clone()).unwrap();
        let apart = |w: &&String| w.contains("/Groom/Hair") && w.contains("not in its model");
        assert_eq!(warnings.iter().filter(apart).count(), 1, "{warnings:?}");
        let alone = ModelName::source("Groom").groom("u");
        assert!(groom(&a, &alone).1.skin.is_empty());
        let entry = a.find(AssetId::from_name(&alone)).unwrap();
        assert_eq!(a.blobs(entry).len(), 2);
    }

    let bare = mesh(moving)
        .replace("[4]", "[]")
        .replace("[0, 3, 2, 1]", "[]");
    let e = cook_at(&dir("groom-bound-bare"), &bare, UsdSettings::default());
    let e = e.err().expect("a scalp without faces").to_string();
    assert!(e.contains("/Head") && e.contains("no faces"), "{e}");
}

/// A stage in centimeters and grams with Z up, for what converts.
const PHYSICS_HEAD: &str = r#"#usda 1.0
(
    kilogramsPerUnit = 0.001
    metersPerUnit = 0.01
    timeCodesPerSecond = 10
    upAxis = "Z"
)
"#;

/// The triangle mesh attributes of the box from `low` to `high`, wound counterclockwise from
/// outside.
fn box_mesh(low: [f32; 3], high: [f32; 3]) -> String {
    let end = |k: usize, i: usize| if k >> i & 1 == 0 { low[i] } else { high[i] };
    let at = |k| [end(k, 0), end(k, 1), end(k, 2)];
    format!(
        r#"uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5]
        point3f[] points = {}"#,
        usd_list((0..8).map(at))
    )
}

/// The physics entry of `model`, or of the source where it is `u`.
fn physics_of(a: &Archive, model: &str) -> PhysicsInfo {
    PhysicsInfo::parse(&blob(a, &orr_pack::names::physics(model), 0)).unwrap()
}

/// The source's physics entry, and the warnings, of a cook of `head` and `body`.
fn simulated(name: &str, head: &str, body: &str) -> (PhysicsInfo, Vec<String>) {
    let (a, warnings) = simulated_with(name, head, body, UsdSettings::default());
    (physics_of(&a, "u"), warnings)
}

fn simulated_with(
    name: &str,
    head: &str,
    body: &str,
    settings: UsdSettings,
) -> (Archive, Vec<String>) {
    let cooked = cook_and_warn(&dir(name), head, body, settings);
    cooked.unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// The record of the prim at `path`.
fn body_at<'a>(p: &'a PhysicsInfo, path: &str) -> &'a Body {
    let found = p.bodies.iter().find(|b| b.name == path);
    found.unwrap_or_else(|| panic!("no body {path}: {:?}", p.bodies))
}

fn shape_at<'a>(p: &'a PhysicsInfo, path: &str) -> &'a Shape {
    let found = p.shapes.iter().find(|s| s.name == path);
    found.unwrap_or_else(|| panic!("no shape {path}: {:?}", p.shapes))
}

fn joint_at<'a>(p: &'a PhysicsInfo, path: &str) -> &'a Joint {
    let found = p.joints.iter().find(|j| j.name == path);
    found.unwrap_or_else(|| panic!("no joint {path}: {:?}", p.joints))
}

/// `a` and `b` agree to a part in 10⁵, or to 10⁻⁵ near 0.
#[track_caller]
fn agree<const N: usize>(a: impl Into<[f32; N]>, b: impl Into<[f32; N]>) {
    let (a, b) = (a.into(), b.into());
    let fits = |(&a, &b): (&f32, &f32)| a == b || (a - b).abs() <= 1e-5 * b.abs().max(1.0);
    assert!(a.iter().zip(&b).all(fits), "{a:?} is not {b:?}");
}

/// `pose` stands at `position` and turns +X to `x` and +Y to `y`.
#[track_caller]
fn stands(pose: &Pose, position: [f32; 3], x: Vec3, y: Vec3) {
    agree(pose.position.as_vec3(), position);
    agree(pose.rotation * Vec3::X, x);
    agree(pose.rotation * Vec3::Y, y);
}

/// The collision geometry a shape names.
fn geometry_of(a: &Archive, s: &Shape) -> CollisionGeometry {
    let Geometry::Mesh { geometry, .. } = s.geometry else {
        panic!("{s:?}");
    };
    let e = a.find(geometry).expect("its geometry is in the archive");
    CollisionGeometry::parse(&read(a, &a.blobs(e)[0])).unwrap()
}

/// How many triangles `s` collides as.
fn collided(a: &Archive, s: &Shape) -> usize {
    match geometry_of(a, s) {
        CollisionGeometry::Triangles { triangles, .. } => triangles.len(),
        _ => panic!("not triangles"),
    }
}

/// `schema.usda`, PhysicsScene: a zero `gravityDirection` "is a request to use the negative
/// upAxis" and a negative `gravityMagnitude`, as its fallback is, one "to use a value equivalent
/// to earth gravity regardless of the metersPerUnit scaling"; and RigidBodyAPI: "Linear velocity in the
/// same space as the node's xform", in distance/second, and `angularVelocity` in degrees/second.
#[test]
fn physics_values_come_in_meters_kilograms_radians_and_y_up() {
    let (p, warnings) = simulated(
        "physics-units",
        PHYSICS_HEAD,
        r#"
def PhysicsScene "Earth"
{
}

def PhysicsScene "Side"
{
    vector3f physics:gravityDirection = (0, 2, 0)
    float physics:gravityMagnitude = 300
}

def PhysicsScene "Across"
{
    vector3f physics:gravityDirection = (1, 0, 0)
    float physics:gravityMagnitude = -1
}

def Xform "Turned"
{
    float xformOp:rotateZ = 90
    float3 xformOp:scale = (2, 2, 2)
    uniform token[] xformOpOrder = ["xformOp:rotateZ", "xformOp:scale"]

    def Cube "Box" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
    )
    {
        double size = 50
        double3 xformOp:translate = (100, 0, 150)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel physics:simulationOwner = </Side>
        bool physics:startsAsleep = 1
        vector3f physics:velocity = (10, 0, 0)
        vector3f physics:angularVelocity = (0, 0, 180)
    }
}
"#,
    );
    assert!(warnings.is_empty(), "{warnings:?}");
    let gravity: Vec<_> = p.worlds.iter().map(|w| (&*w.name, w.gravity)).collect();
    assert_eq!(gravity[0].0, "/Earth");
    agree(gravity[0].1, [0.0, -9.81, 0.0]);
    // +Y of the stage is -Z.
    agree(gravity[1].1, [0.0, 0.0, -3.0]);
    agree(gravity[2].1, [9.81, 0.0, 0.0]);
    let b = body_at(&p, "/Turned/Box");
    assert_eq!((b.kind, b.world), (BodyKind::Dynamic, Some(1)));
    assert!(b.starts_asleep);
    // (100, 0, 150) doubled and turned a quarter about Z is (0, 200, 300).
    stands(&b.pose, [0.0, 3.0, -2.0], Vec3::NEG_Z, Vec3::NEG_X);
    agree(b.linear_velocity, [0.0, 0.0, -0.2]);
    agree(b.angular_velocity, [0.0, std::f32::consts::PI, 0.0]);
    // A meter each way at 1000 kg/m³.
    agree([b.mass], [1000.0]);
    agree(b.inertia, [1000.0 / 6.0; 3]);
}

/// `overview.dox`, Collision Shapes, over the UsdGeom types it names and the rules of
/// `parseUtils.cpp` for their size, never negative, and scale: a box takes each axis's, a round
/// shape the larger across it.
#[test]
fn each_collider_type_is_its_shape_at_its_scale() {
    use Geometry as G;
    let half = Vec3::new(1.0, 2.0, 3.0);
    let across = Vec3::splat(2.0);
    let capsule = |half_height, bottom, top| G::Capsule {
        half_height,
        bottom,
        top,
    };
    let cylinder = |half_height, bottom, top| G::Cylinder {
        half_height,
        bottom,
        top,
    };
    for (name, ty, attributes, scale, wants, up) in [
        (
            "cube",
            "Cube",
            "",
            half,
            G::Box { half_extents: half },
            Vec3::Y,
        ),
        (
            "sphere",
            "Sphere",
            "double radius = 0.5",
            across,
            G::Sphere { radius: 1.0 },
            Vec3::Y,
        ),
        (
            "sphere-negative",
            "Sphere",
            "double radius = -2",
            Vec3::ONE,
            G::Sphere { radius: 2.0 },
            Vec3::Y,
        ),
        (
            "cylinder-negative",
            "Cylinder",
            "double height = -4\n double radius = -3",
            Vec3::ONE,
            cylinder(2.0, 3.0, 3.0),
            Vec3::Z,
        ),
        (
            "capsule",
            "Capsule",
            "double height = 3\n double radius = 0.5",
            across,
            capsule(3.0, 1.0, 1.0),
            Vec3::Z,
        ),
        (
            "capsule-ends",
            "Capsule_1",
            "uniform token axis = \"X\"\n double height = 2\n double radiusBottom = 0.25\n double radiusTop = 0.5",
            Vec3::new(3.0, 2.0, 2.0),
            capsule(3.0, 0.5, 1.0),
            Vec3::X,
        ),
        (
            "cylinder",
            "Cylinder",
            "uniform token axis = \"Y\"",
            Vec3::new(1.0, 2.0, 1.0),
            cylinder(2.0, 1.0, 1.0),
            Vec3::Y,
        ),
        (
            "cylinder-ends",
            "Cylinder_1",
            "double radiusBottom = 2\n double radiusTop = 1",
            Vec3::ONE,
            cylinder(1.0, 2.0, 1.0),
            Vec3::Z,
        ),
        (
            "cone",
            "Cone",
            "",
            Vec3::ONE,
            cylinder(1.0, 1.0, 0.0),
            Vec3::Z,
        ),
        (
            "plane",
            "Plane",
            "uniform token axis = \"X\"",
            Vec3::ONE,
            G::Plane,
            Vec3::X,
        ),
    ] {
        // Mirrored, the shape's own x runs the other way.
        for mirror in [1.0, -1.0] {
            let [x, y, z] = scale.to_array();
            let (p, warnings) = simulated(
                &format!("collider-{name}-{mirror}"),
                HEAD,
                &format!(
                    r#"def {ty} "C" (
    prepend apiSchemas = ["PhysicsCollisionAPI"]
)
{{
    {attributes}
    double3 xformOp:translate = (1, 2, 3)
    float3 xformOp:scale = ({}, {y}, {z})
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
}}"#,
                    x * mirror
                ),
            );
            assert!(warnings.is_empty(), "{name}: {warnings:?}");
            let s = shape_at(&p, "/C");
            assert_eq!((s.body, s.follow), (None, None), "{name}");
            agree(s.pose.position.as_vec3(), [1.0, 2.0, 3.0]);
            // A capsule's or cylinder's bottom and top trade places where up points down.
            let flipped = mirror < 0.0 && up == Vec3::X;
            let turned = s.pose.rotation * Vec3::Y;
            let same = (turned - up).length() < 1e-5;
            let swapped = match wants {
                G::Capsule {
                    half_height,
                    bottom,
                    top,
                } => capsule(half_height, top, bottom),
                G::Cylinder {
                    half_height,
                    bottom,
                    top,
                } => cylinder(half_height, top, bottom),
                other => other,
            };
            let ok = match flipped {
                false => same && s.geometry == wants,
                true if same => s.geometry == swapped && wants != G::Plane,
                true => (turned + up).length() < 1e-5 && s.geometry == wants,
            };
            assert!(ok, "{name} {mirror}: {s:?}");
        }
    }
    let (p, warnings) = simulated(
        "collider-points",
        HEAD,
        r#"def Points "C" (
    prepend apiSchemas = ["PhysicsCollisionAPI"]
)
{
    point3f[] points = [(0, 0, 0), (4, 0, 0)]
    float[] widths = [1, 3]
    float3 xformOp:scale = (2, 2, 2)
    uniform token[] xformOpOrder = ["xformOp:scale"]
}"#,
    );
    assert!(warnings.is_empty(), "{warnings:?}");
    let spheres: Vec<_> = p
        .shapes
        .iter()
        .map(|s| (s.pose.position.x, s.geometry))
        .collect();
    let sphere = |radius| G::Sphere { radius };
    assert_eq!(spheres, [(0.0, sphere(1.0)), (8.0, sphere(3.0))]);
    // A sheared plane is one still, across what its Y and Z go to.
    let (p, warnings) = simulated(
        "collider-sheared-plane",
        HEAD,
        r#"def Plane "C" (
    prepend apiSchemas = ["PhysicsCollisionAPI"]
)
{
    uniform token axis = "X"
    matrix4d xformOp:transform = ((1, 0, 0, 0), (0.5, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    uniform token[] xformOpOrder = ["xformOp:transform"]
}"#,
    );
    assert!(warnings.is_empty(), "{warnings:?}");
    let up = shape_at(&p, "/C").pose.rotation * Vec3::Y;
    agree(up, Vec3::new(1.0, -0.5, 0.0).normalize());
}

/// A mesh with a subdivision surface that no cage makes collides as its faces, and one without
/// faces, or whose faces are no mesh, with nothing.
#[test]
fn a_collider_without_a_limit_surface_collides_as_its_faces() {
    let edge = r#"int[] faceVertexCounts = [3, 2]
    int[] faceVertexIndices = [0, 1, 2, 0, 1]"#;
    for (name, scheme, faces, says, shapes) in [
        ("edge", "catmullClark", edge, "control faces", 1),
        ("none", "catmullClark", "", "has no extent", 0),
        (
            "broken",
            "none",
            "int[] faceVertexCounts = [3]",
            "has no shape",
            0,
        ),
    ] {
        let settings = UsdSettings {
            subdivision: Subdivision::Refined,
            ..Default::default()
        };
        let (a, warnings) = simulated_with(
            &format!("no-limit-{name}"),
            HEAD,
            &format!(
                r#"def Sphere "Floor" (
    prepend apiSchemas = ["PhysicsCollisionAPI"]
)
{{
}}

def Mesh "M" (
    prepend apiSchemas = ["PhysicsCollisionAPI"]
)
{{
    uniform token purpose = "guide"
    uniform token subdivisionScheme = "{scheme}"
    {faces}
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
}}"#
            ),
            settings,
        );
        assert!(
            matches!(&warnings[..], [w] if w.starts_with("/M: ") && w.contains(says)),
            "{name}: {warnings:?}"
        );
        let p = physics_of(&a, "u");
        assert_eq!(p.shapes.len(), 1 + shapes, "{name}");
    }
}

/// `schema.usda`, `physics:approximation` of `none`: "The mesh geometry is used directly as a
/// collider without any approximation". For a subdivision mesh that is its surface, but for the
/// error the settings allow a collider.
#[test]
fn a_subdivision_mesh_collides_as_its_surface() {
    let body = r#"def Mesh "M" (
    prepend apiSchemas = ["PhysicsCollisionAPI"]
)
{
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 3, 2]
    token interpolateBoundary = "edgeOnly"
    point3f[] points = [(0, 0, 0), (4, 0, 4), (0, 4, 4), (4, 4, 0)]
}"#;
    let count = |error: f32| {
        let settings = UsdSettings {
            physics: PhysicsSettings {
                error,
                ..Default::default()
            },
            ..refined()
        };
        let (a, _) = simulated_with(&format!("collides-refined-{error}"), HEAD, body, settings);
        collided(&a, shape_at(&physics_of(&a, "u"), "/M"))
    };
    let (exact, coarse) = (count(0.0), count(0.02));
    assert!((3..exact).contains(&coarse), "{coarse} of {exact}");
}

/// `schema.usda`, MeshCollisionAPI: what `physics:approximation` takes for a mesh, one that isn't
/// drawn too, as "collision meshes may be specified explicitly" with `purpose` `guide`
/// (`overview.dox`).
#[test]
fn a_mesh_collides_as_its_approximation_says() {
    let mesh = box_mesh([-1.0, 0.0, -1.0], [1.0, 4.0, 1.0]);
    // The box with a dent in its top, a point its hull has no use for and one its parts share.
    let dented = mesh
        .replace("[4, 4, 4, 4, 4, 4]", "[4, 4, 4, 3, 3, 3, 3, 4, 4]")
        .replace("2, 6, 7, 3,", "2, 6, 8, 6, 7, 8, 7, 3, 8, 3, 2, 8,")
        .replace(")]", "), (0, 2, 0)]");
    // Coarse, as any decomposition cuts through the dent.
    let settings = UsdSettings {
        physics: PhysicsSettings {
            concavity: 0.2,
            ..Default::default()
        },
        ..Default::default()
    };
    for approximation in [
        "none",
        "convexHull",
        "convexDecomposition",
        "boundingSphere",
        "boundingCube",
        "meshSimplification",
    ] {
        let (a, warnings) = simulated_with(
            &format!("approximation-{approximation}"),
            HEAD,
            &format!(
                r#"def Mesh "M" (
    prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
)
{{
    uniform token purpose = "guide"
    uniform token physics:approximation = "{approximation}"
    float3 xformOp:scale = (1, 0.5, 1)
    uniform token[] xformOpOrder = ["xformOp:scale"]
    {dented}
}}"#
            ),
            settings.clone(),
        );
        let p = physics_of(&a, "u");
        let s = shape_at(&p, "/M");
        assert_eq!(warnings, [""; 0], "{approximation}");
        // Drawn nowhere, it is no model.
        assert!(!has(&a, "u"), "{approximation}");
        match approximation {
            "none" | "meshSimplification" => {
                let CollisionGeometry::Triangles {
                    points,
                    triangles,
                    slots,
                } = geometry_of(&a, s)
                else {
                    panic!("{approximation}: not triangles");
                };
                assert_eq!((points.len(), triangles.len()), (9, 14), "{approximation}");
                assert!(slots.iter().all(|&m| m == 0) && s.materials == [None]);
                let top = points.iter().map(|p| p[1]).fold(0.0, f32::max);
                agree([top], [2.0]);
            }
            "convexHull" | "convexDecomposition" => {
                let CollisionGeometry::Hulls(hulls) = geometry_of(&a, s) else {
                    panic!("{approximation}: not hulls");
                };
                let whole = approximation == "convexHull";
                assert_eq!(hulls.len() == 1, whole, "{approximation}");
                // The corners of the top that a hull reaches: all of them only over the dent.
                let top = |h: &Vec<[f32; 3]>| {
                    let corner = |p: &&[f32; 3]| p.iter().map(|v| v.abs()).eq([1.0, 2.0, 1.0]);
                    h.iter().filter(corner).count()
                };
                assert_eq!(hulls.iter().any(|h| top(h) == 4), whole);
                assert!(hulls.iter().map(top).sum::<usize>() >= 4);
            }
            "boundingSphere" => {
                agree(s.pose.position.as_vec3(), [0.0, 1.0, 0.0]);
                assert!(
                    matches!(s.geometry, Geometry::Sphere { radius } if (radius - 3f32.sqrt()).abs() < 1e-4),
                    "{s:?}"
                );
            }
            _ => {
                agree(s.pose.position.as_vec3(), [0.0, 1.0, 0.0]);
                assert!(
                    matches!(s.geometry, Geometry::Box { half_extents } if (half_extents - 1.0).abs().max_element() < 1e-4),
                    "{s:?}"
                );
            }
        }
    }
}

/// `overview.dox`, Physics Materials: a collider takes the material bound for the `physics`
/// purpose, else for all purposes, and "it is possible to have multiple materials on a single
/// mesh" with a `GeomSubset` each. What a collider looks like says how it sounds, if its physics
/// material doesn't.
#[test]
fn a_mesh_takes_a_physics_material_per_subset() {
    let material = |name: &str, friction: f32, more: &str| {
        format!(
            r#"def Material "{name}" (
    prepend apiSchemas = ["PhysicsMaterialAPI"]
)
{{
    float physics:staticFriction = {friction}
    float physics:dynamicFriction = 0.25
    float physics:restitution = 0.5
    {more}
}}
"#
        )
    };
    let (a, warnings) = simulated_with(
        "physics-materials",
        HEAD,
        &format!(
            r#"{}{}def Material "Look"
{{
    token outputs:surface.connect = </Look/Surface.outputs:surface>
    def Shader "Surface"
    {{
        uniform token info:id = "UsdPreviewSurface"
        float inputs:metallic = 1
        token outputs:surface
    }}
}}

def Mesh "M" (
    prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
)
{{
    rel material:binding = </Look>
    rel material:binding:physics = </Ice>
    {}

    def GeomSubset "Top" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token elementType = "face"
        uniform token familyName = "materialBind"
        int[] indices = [3]
        rel material:binding:physics = </Mud>
    }}
}}

def Sphere "Bare" (
    prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
)
{{
    rel material:binding = </Look>
}}

def Mesh "Hull" (
    prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "MaterialBindingAPI"]
)
{{
    rel material:binding = </Look>
    uniform token physics:approximation = "convexHull"
    {TRIANGLE}

    def GeomSubset "All" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token elementType = "face"
        uniform token familyName = "materialBind"
        int[] indices = [0]
        rel material:binding:physics = </Mud>
    }}
}}

def Mesh "Rink" (
    prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
)
{{
    rel material:binding = </Ice>
    {TRIANGLE}
}}"#,
            material("Ice", -1.0, ""),
            material("Mud", 2.0, "token orr:sound = \"soil\""),
            box_mesh([0.0; 3], [1.0; 3]),
        ),
        UsdSettings::default(),
    );
    // Of a friction below 0.
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].starts_with("/Ice"), "{warnings:?}");
    let p = physics_of(&a, "u");
    let mesh = shape_at(&p, "/M");
    let CollisionGeometry::Triangles {
        points,
        triangles,
        slots,
    } = geometry_of(&a, mesh)
    else {
        panic!("not triangles");
    };
    for (t, &slot) in triangles.iter().zip(&slots) {
        let top = t.iter().all(|&k| points[k as usize][1] == 1.0);
        let m = &p.materials[mesh.materials[usize::from(slot)].unwrap() as usize];
        assert_eq!(m.name, if top { "/Mud" } else { "/Ice" });
        let surface = Surface {
            static_friction: if top { 2.0 } else { 0.0 },
            dynamic_friction: 0.25,
            restitution: 0.5,
        };
        assert_eq!(m.surface, Some(surface));
        let sound = if top {
            SoundMaterial::Soil
        } else {
            SoundMaterial::Metal
        };
        assert_eq!(m.sound, sound);
    }
    let only = |path| {
        let [Some(m)] = shape_at(&p, path).materials[..] else {
            panic!("{path}: no material");
        };
        let m = &p.materials[m as usize];
        (m.name.as_str(), m.surface.is_some(), m.sound)
    };
    assert_eq!(only("/Bare"), ("/Look", false, SoundMaterial::Metal));
    // A hull has one, of those that say how it rubs if any does.
    assert_eq!(only("/Hull"), ("/Mud", true, SoundMaterial::Soil));
    assert_eq!(only("/Rink"), ("/Ice", true, SoundMaterial::Ice));
}

/// A surface for a renderer that the cook doesn't read is not no surface: the material fails, with
/// its physics as without.
#[test]
fn a_physics_material_with_a_surface_no_one_reads_fails() {
    for physics in ["", "prepend apiSchemas = [\"PhysicsMaterialAPI\"]"] {
        let stage = format!(
            r#"def Mesh "M" (
    prepend apiSchemas = ["MaterialBindingAPI"]
)
{{
    rel material:binding = </Metal>
    {TRIANGLE}
}}

def Material "Metal" (
    {physics}
)
{{
    token outputs:mdl:surface.connect = </Metal/S.outputs:out>
    def Shader "S"
    {{
        token outputs:out
    }}
}}"#
        );
        let cooked = cook_at(&dir("physics-mdl"), &stage, UsdSettings::default());
        let error = cooked.err().expect("no surface to read").to_string();
        assert!(error.contains("has no surface output"), "{error}");
    }
}

/// `overview.dox`, Mass Properties, and `ComputeMassProperties`: each row's mass, center of mass
/// and moments are the ones USD 26.11's gives the body, in the stage's units. Where that divides
/// by the volume of a flat collider, the mass is spread over its area.
#[test]
fn mass_follows_the_order_of_what_states_it() {
    let cube = |name: &str, apis: &str, at: [f32; 3], attributes: &str| {
        format!(
            r#"def Cube "{name}" (
        prepend apiSchemas = ["PhysicsCollisionAPI"{apis}]
    )
    {{
        double size = 1
        double3 xformOp:translate = ({}, {}, {})
        uniform token[] xformOpOrder = ["xformOp:translate"]
        {attributes}
    }}
"#,
            at[0], at[1], at[2]
        )
    };
    let mass_api = ", \"PhysicsMassAPI\"";
    let plain = cube("A", "", [0.0; 3], "");
    let apart = cube("A", "", [-1.0, 0.0, 0.0], "") + &cube("B", "", [1.0, 0.0, 0.0], "");
    let heavy = cube("A", mass_api, [1.0, 0.0, 0.0], "float physics:mass = 3")
        + &cube("B", mass_api, [-1.0, 0.0, 0.0], "float physics:density = 9");
    let bound = cube(
        "A",
        ", \"MaterialBindingAPI\"",
        [0.0; 3],
        "rel material:binding:physics = </Dense>",
    );
    // A meter wide and, scaled, two high.
    let card = |states: &str| {
        format!(
            r#"def Mesh "Card" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysicsMassAPI"]
    )
    {{
        uniform token physics:approximation = "convexHull"
        {states}
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(5, 0, 0), (6, 0, 0), (6, 1, 0), (5, 1, 0)]
    }}"#
        )
    };
    let quarter = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    let whole = Quat::IDENTITY;
    let thin = |mass: f32| [mass * 5.0 / 12.0, mass / 6.0, mass * 5.0 / 12.0];
    for (name, body, colliders, mass, center, moments, axes) in [
        (
            "default-density",
            "",
            plain.clone(),
            2000.0,
            [0.0; 3],
            thin(2000.0),
            whole,
        ),
        (
            "body-density",
            "float physics:density = 5",
            bound.clone(),
            10.0,
            [0.0; 3],
            thin(10.0),
            whole,
        ),
        (
            "material-density",
            "",
            bound,
            14.0,
            [0.0; 3],
            thin(14.0),
            whole,
        ),
        (
            "two",
            "",
            apart.clone(),
            4000.0,
            [0.0; 3],
            [1666.6666, 4666.6665, 5666.6665],
            whole,
        ),
        (
            "collider-mass",
            "float physics:density = 5",
            heavy.clone(),
            21.0,
            [-0.71428573, 0.0, 0.0],
            [8.75, 13.785713, 19.035713],
            whole,
        ),
        (
            "body-mass",
            "float physics:mass = 8",
            heavy.clone(),
            8.0,
            [-0.71428573, 0.0, 0.0],
            [3.3333335, 5.2517004, 7.2517004],
            whole,
        ),
        (
            "body-center",
            "float physics:mass = 8\n point3f physics:centerOfMass = (0, 1, 0)",
            apart,
            8.0,
            [0.0, 2.0, 0.0],
            [35.333332, 9.333333, 43.333336],
            whole,
        ),
        (
            "body-inertia",
            "float3 physics:diagonalInertia = (1, 2, 3)\n quatf physics:principalAxes = (0.70710677, 0, 0, 0.70710677)",
            heavy.clone(),
            21.0,
            [-0.71428573, 0.0, 0.0],
            [1.0, 2.0, 3.0],
            quarter,
        ),
        // Nothing turns without effort about one axis.
        (
            "no-moment",
            "float3 physics:diagonalInertia = (0, 2, 3)\n quatf physics:principalAxes = (0.70710677, 0, 0, 0.70710677)",
            heavy,
            21.0,
            [-0.71428573, 0.0, 0.0],
            [8.75, 13.785713, 19.035713],
            whole,
        ),
        (
            "collider-inertia",
            "",
            cube(
                "A",
                mass_api,
                [2.0, 0.0, 0.0],
                "float physics:mass = 3\n float3 physics:diagonalInertia = (1, 2, 3)\n point3f physics:centerOfMass = (0, 0, 1)",
            ),
            3.0,
            [2.0, 0.0, 1.0],
            [1.0, 2.0, 3.0],
            whole,
        ),
        (
            "flat-collider",
            "",
            format!(
                r#"{plain}def Mesh "Flat" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {{
        uniform token physics:approximation = "convexHull"
        {TRIANGLE}
    }}"#
            ),
            2000.0,
            [0.0; 3],
            thin(2000.0),
            whole,
        ),
        (
            "card-mass",
            "",
            card("float physics:mass = 12"),
            12.0,
            [5.5, 1.0, 0.0],
            [4.0, 1.0, 5.0],
            whole,
        ),
        (
            "body-of-a-card",
            "float physics:mass = 12",
            card(""),
            12.0,
            [5.5, 1.0, 0.0],
            [4.0, 1.0, 5.0],
            whole,
        ),
        (
            "no-volume",
            "float physics:mass = 4\n float3 physics:diagonalInertia = (1, 2, 3)",
            String::new(),
            4.0,
            [0.0; 3],
            [1.0, 2.0, 3.0],
            whole,
        ),
    ] {
        let stage = format!(
            r#"def Material "Dense" (
    prepend apiSchemas = ["PhysicsMaterialAPI"]
)
{{
    float physics:density = 7
}}

def Xform "Body" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    float3 xformOp:scale = (1, 2, 1)
    uniform token[] xformOpOrder = ["xformOp:scale"]
    {body}
    {colliders}
}}"#
        );
        let (p, warnings) = simulated(&format!("mass-{name}"), HEAD, &stage);
        assert_eq!(
            warnings.len(),
            usize::from(name == "no-moment"),
            "{name}: {warnings:?}"
        );
        let b = body_at(&p, "/Body");
        agree([b.mass], [mass]);
        agree(b.center_of_mass, center);
        agree(b.inertia, moments);
        assert!(
            b.inertia_rotation.angle_between(axes) < 1e-3,
            "{name}: {b:?}"
        );
    }
}

/// A stage of two bodies and a wall with `joints`: `A` at (0, 0, 100) scaled by `scale`, `B` a
/// meter along X, and `Wall`, a collider of no body, in centimeters, grams and Z up.
fn jointed(name: &str, scale: [f32; 3], joints: &str) -> (PhysicsInfo, Vec<String>) {
    let [x, y, z] = scale;
    simulated(
        name,
        PHYSICS_HEAD,
        &format!(
            r#"def Xform "A" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{{
    double3 xformOp:translate = (0, 0, 100)
    float3 xformOp:scale = ({x}, {y}, {z})
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]

    def Cube "Box" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {{
    }}

    def Xform "Hand"
    {{
        double3 xformOp:translate = (0, 0, 5)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}
}}

def Cube "B" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
)
{{
    double3 xformOp:translate = (100, 0, 100)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}}

def Cube "Wall" (
    prepend apiSchemas = ["PhysicsCollisionAPI"]
)
{{
    double3 xformOp:translate = (0, 0, -100)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}}

{joints}"#
        ),
    )
}

/// Where side `k` of `j` stands in the entry's space.
fn anchor(p: &PhysicsInfo, j: &Joint, k: usize) -> Pose {
    let own = j.frames[k];
    let Some(b) = j.bodies[k] else { return own };
    let body = p.bodies[b as usize].pose;
    Pose {
        position: body.position + body.rotation.as_dquat() * own.position,
        rotation: body.rotation * own.rotation,
    }
}

/// `overview.dox`, Jointed Bodies: a frame is a place and turn in the space of the prim a
/// side names, scale included, or in the world's where it names none; the body that moves is the
/// nearest at or above that prim.
#[test]
fn joint_frames_stand_on_the_prims_they_name() {
    let (p, warnings) = jointed(
        "joint-frames",
        [2.0, 2.0, 2.0],
        r#"def PhysicsRevoluteJoint "Hinge"
{
    uniform token physics:axis = "Z"
    rel physics:body0 = </A/Hand>
    rel physics:body1 = </B>
    point3f physics:localPos0 = (25, 0, 0)
    point3f physics:localPos1 = (-50, 0, 10)
}

def PhysicsFixedJoint "Nail"
{
    rel physics:body1 = </A>
    point3f physics:localPos0 = (0, 0, 100)
}

def PhysicsJoint "Off"
{
    rel physics:body0 = </A>
    bool physics:jointEnabled = 0
}
"#,
    );
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(p.joints.len(), 2);
    let hinge = joint_at(&p, "/Hinge");
    assert_eq!(hinge.bodies, [Some(0), Some(1)]);
    // (25, 0, 5) of A, doubled.
    agree(hinge.frames[0].position.as_vec3(), [0.5, 0.0, 0.1]);
    for k in 0..2 {
        let at = anchor(&p, hinge, k);
        agree(at.position.as_vec3(), [0.5, 1.1, 0.0]);
        // The axis, +Z of the stage.
        agree(at.rotation * Vec3::X, Vec3::Y);
    }
    let nail = joint_at(&p, "/Nail");
    assert_eq!((nail.bodies, nail.collides), ([None, Some(0)], false));
    let [world, body] = [0, 1].map(|k| anchor(&p, nail, k));
    agree(world.position.as_vec3(), [0.0, 1.0, 0.0]);
    agree(body.position.as_vec3(), [0.0, 1.0, 0.0]);
    assert!(world.rotation.angle_between(body.rotation) < 1e-3);
}

/// What a joint kind holds, limits then drives, in the order of its fields.
fn numbers(kind: &JointKind) -> Vec<f32> {
    let limit = |l: &Limit| vec![l.low, l.high];
    let drive = |d: &Option<Drive>| match d {
        None => Vec::new(),
        Some(d) => vec![
            f32::from(u8::from(d.acceleration)),
            d.target_position,
            d.target_velocity,
            d.stiffness,
            d.damping,
            d.max_force,
        ],
    };
    match kind {
        JointKind::Fixed => Vec::new(),
        JointKind::Revolute { limit: l, drive: d }
        | JointKind::Prismatic { limit: l, drive: d } => [limit(l), drive(d)].concat(),
        JointKind::Spherical { cone } => cone.to_vec(),
        JointKind::Distance { limit: l } => limit(l),
        JointKind::SixAxis {
            linear,
            angular,
            distance,
        } => {
            let axes = linear.iter().chain(angular);
            let each = axes.flat_map(|a| [limit(&a.limit), drive(&a.drive)].concat());
            each.chain(limit(distance)).collect()
        }
    }
}

/// `schema.usda`, the joints, PhysicsLimitAPI and PhysicsDriveAPI: which way each is free, limits
/// of an infinite end, of the 2^127 that stands for one and with the low end over the high, which
/// locks an axis, and drives in the units their documentation states.
#[test]
fn joint_limits_and_drives_convert_to_si() {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};
    let inf = f32::INFINITY;
    let degree = 180.0 / PI;
    let free = [-inf, inf];
    let drive = |name: &str, kind: &str| {
        format!(
            r#"uniform token drive:{name}:physics:type = "{kind}"
    float drive:{name}:physics:targetPosition = 90
    float drive:{name}:physics:targetVelocity = 180
    float drive:{name}:physics:stiffness = 2
    float drive:{name}:physics:damping = 3
    float drive:{name}:physics:maxForce = 4"#
        )
    };
    let limits = |name: &str, low: &str, high: &str| {
        format!(
            "float limit:{name}:physics:low = {low}\n float limit:{name}:physics:high = {high}\n"
        )
    };
    let ends = |low: &str, high: &str| {
        format!("float physics:lowerLimit = {low}\n float physics:upperLimit = {high}\n")
    };
    for (name, ty, apis, attributes, wants) in [
        ("fixed", "Fixed", "", String::new(), vec![]),
        (
            "revolute",
            "Revolute",
            "\"PhysicsDriveAPI:angular\"",
            ends("-90", "45") + &drive("angular", "force"),
            // kg·m² for each g·cm², and a radian for each degree.
            vec![
                -FRAC_PI_2,
                FRAC_PI_4,
                0.0,
                FRAC_PI_2,
                PI,
                2e-7 * degree,
                3e-7 * degree,
                4e-7,
            ],
        ),
        (
            "revolute-free",
            "Revolute",
            "",
            String::new(),
            free.to_vec(),
        ),
        (
            "revolute-locked",
            "Revolute",
            "",
            ends("10", "-10"),
            vec![0.0, 0.0],
        ),
        (
            "prismatic",
            "Prismatic",
            "\"PhysicsDriveAPI:linear\"",
            ends("-10", "1.7014118346046923e38") + &drive("linear", "force"),
            vec![-0.1, inf, 0.0, 0.9, 1.8, 2e-3, 3e-3, 4e-5],
        ),
        (
            "prismatic-acceleration",
            "Prismatic",
            "\"PhysicsDriveAPI:linear\"",
            drive("linear", "acceleration"),
            vec![-inf, inf, 1.0, 0.9, 1.8, 2.0, 3.0, 4e-5],
        ),
        (
            "spherical",
            "Spherical",
            "",
            "float physics:coneAngle0Limit = 45".into(),
            vec![FRAC_PI_4, inf],
        ),
        (
            "distance",
            "Distance",
            "",
            "float physics:minDistance = 10".into(),
            vec![0.1, inf],
        ),
        (
            "six-axis",
            "",
            "\"PhysicsLimitAPI:transX\", \"PhysicsLimitAPI:rotZ\", \"PhysicsLimitAPI:distance\", \"PhysicsDriveAPI:rotX\"",
            limits("transX", "1", "-1")
                + &limits("rotZ", "-90", "90")
                + &limits("distance", "0", "100")
                + &drive("rotX", "acceleration"),
            [
                &[0.0, 0.0][..],
                &free,
                &free,
                &free,
                &[1.0, FRAC_PI_2, PI, 2.0, 3.0, 4e-7],
                &free,
                &[-FRAC_PI_2, FRAC_PI_2],
                &[0.0, 1.0],
            ]
            .concat(),
        ),
    ] {
        let (p, warnings) = jointed(
            &format!("joint-{name}"),
            [1.0; 3],
            &format!(
                r#"def Physics{ty}Joint "J" (
    prepend apiSchemas = [{apis}]
)
{{
    rel physics:body0 = </A>
    rel physics:body1 = </B>
    float physics:breakForce = 5
    float physics:breakTorque = 7
    {attributes}
}}"#
            ),
        );
        assert!(warnings.is_empty(), "{name}: {warnings:?}");
        let j = joint_at(&p, "/J");
        let got = numbers(&j.kind);
        let fits = |(&a, &b): (&f32, &f32)| a == b || (a - b).abs() <= 1e-5 * b.abs();
        assert!(
            got.len() == wants.len() && got.iter().zip(&wants).all(fits),
            "{name}: {got:?}, not {wants:?}"
        );
        assert!((j.break_force / 5e-5 - 1.0).abs() < 1e-5, "{name}: {j:?}");
        assert!((j.break_torque / 7e-7 - 1.0).abs() < 1e-5, "{name}: {j:?}");
    }
}

/// A mirror runs a joint's slide backwards in the world: 0 to 10 along the X of `A`, scaled by
/// -1 there, is 0 to -10 of the stage's, whichever way the record's own axis points.
#[test]
fn a_slide_on_a_mirrored_body_goes_the_way_its_prim_does() {
    for (name, x) in [("slide", 1.0), ("slide-mirrored", -1.0)] {
        let (p, _) = jointed(
            name,
            [x, 1.0, 1.0],
            r#"def PhysicsPrismaticJoint "J"
{
    rel physics:body0 = </A>
    rel physics:body1 = </B>
    float physics:lowerLimit = 0
    float physics:upperLimit = 10
}"#,
        );
        let j = joint_at(&p, "/J");
        let along = (anchor(&p, j, 0).rotation * Vec3::X).x;
        let mut reached = [numbers(&j.kind)[0] * along, numbers(&j.kind)[1] * along];
        reached.sort_by(f32::total_cmp);
        agree(reached, if x > 0.0 { [0.0, 0.1] } else { [-0.1, 0.0] });
    }
}

/// `schema.usda`, PhysicsJoint: `collisionEnabled` "determines if the jointed subtrees should
/// collide or not", for a collider of no body as well, and the sides a joint can't hold warn.
#[test]
fn a_joint_keeps_what_it_holds_from_colliding() {
    let joint = |name: &str, a: &str, b: &str, more: &str| {
        let side = |k: usize, path: &str| match path {
            "" => String::new(),
            path => format!("rel physics:body{k} = <{path}>"),
        };
        format!(
            "def PhysicsFixedJoint \"{name}\"\n{{\n    {}\n    {}\n    {more}\n}}\n",
            side(0, a),
            side(1, b)
        )
    };
    let on = "bool physics:collisionEnabled = 1";
    let (p, warnings) = jointed(
        "joint-collision",
        [1.0; 3],
        &[
            joint("Touching", "/A", "/B", on),
            joint("Apart", "/B", "/A", ""),
            joint("Hung", "/Wall", "/A", ""),
            joint("Self", "/A", "/A/Hand", ""),
            joint("Still", "/Wall", "", ""),
            joint("Gone", "/A", "/Nowhere", ""),
        ]
        .concat(),
    );
    let names: Vec<_> = p.joints.iter().map(|j| (&*j.name, j.collides)).collect();
    assert_eq!(
        names,
        [("/Touching", true), ("/Apart", false), ("/Hung", false)]
    );
    let wall = p.shapes.iter().position(|s| s.name == "/Wall").unwrap() as u32;
    let held_to: Vec<_> = p.joints.iter().map(|j| &j.held_to[..]).collect();
    assert_eq!(held_to, [&[][..], &[], &[wall]]);
    assert!(p.excluded.is_empty(), "{:?}", p.excluded);
    for path in ["/Self", "/Still", "/Gone"] {
        assert!(
            warnings.iter().any(|w| w.starts_with(path)),
            "{path}: {warnings:?}"
        );
    }
    assert_eq!(warnings.len(), 3, "{warnings:?}");
}

/// `schema.usda`, PhysicsCollisionGroup: what a group filters, `invertFilteredGroups`, "all
/// groups except" those, and `mergeGroup`, whose groups act as one. Shapes in no group collide
/// with all.
#[test]
fn collision_groups_filter_the_shapes_in_them() {
    let shapes: String = ["A", "B", "C", "D", "Free"]
        .iter()
        .map(|n| {
            format!(
                "def Cube \"{n}\" (\n    prepend apiSchemas = [\"PhysicsCollisionAPI\"]\n)\n{{\n}}\n"
            )
        })
        .collect();
    let group = |name: &str, member: &str, attributes: &str| {
        format!(
            r#"def PhysicsCollisionGroup "{name}"
{{
    rel collection:colliders:includes = </{member}>
    {attributes}
}}
"#
        )
    };
    let groups = [
        group("GA", "A", "rel physics:filteredGroups = </GB>"),
        group("GB", "B", "string physics:mergeGroup = \"m\""),
        group("GC", "C", "string physics:mergeGroup = \"m\""),
        group(
            "GD",
            "D",
            "bool physics:invertFilteredGroups = 1\n rel physics:filteredGroups = </GA>",
        ),
    ]
    .concat();
    let (p, warnings) = simulated("collision-groups", HEAD, &(shapes + &groups));
    assert!(warnings.is_empty(), "{warnings:?}");
    let filter = |n: &str| shape_at(&p, &format!("/{n}")).filter;
    let mut passes = Vec::new();
    let names = ["A", "B", "C", "D", "Free"];
    for (i, a) in names.iter().enumerate() {
        for b in &names[i..] {
            let hits = p.filters_collide(filter(a), filter(b));
            assert_eq!(hits, p.filters_collide(filter(b), filter(a)));
            if !hits {
                passes.push(format!("{a}{b}"));
            }
        }
    }
    assert_eq!(passes, ["AB", "AC", "BD", "CD", "DD"]);
    let of = |n: &str| &p.filters[filter(n) as usize].groups;
    let own = of("A").iter().map(|&g| &*p.groups[g as usize]);
    assert_eq!(own.collect::<Vec<_>>(), ["/GA"]);
    assert!(of("Free").is_empty());
}

/// `schema.usda`, PhysicsFilteredPairsAPI: "fine-grained filtering" between bodies, colliders and
/// articulations, which take every body their joints connect.
#[test]
fn filtered_pairs_name_bodies_shapes_and_articulations() {
    let body = |name: &str, more: &str| {
        format!(
            r#"def Cube "{name}" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"{more}
}}
"#
        )
    };
    let filtered = |target: &str| {
        format!(
            ", \"PhysicsFilteredPairsAPI\"]\n)\n{{\n    rel physics:filteredPairs = </{target}>"
        )
    };
    let stage = [
        body("One", &filtered("Two")),
        body("Two", "]\n)\n{"),
        body("Hip", "]\n)\n{"),
        body("Knee", "]\n)\n{"),
        body("Loose", "]\n)\n{"),
        r#"def Cube "Floor" (
    prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsFilteredPairsAPI"]
)
{
    rel physics:filteredPairs = </Leg>
}

def Scope "Leg" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def PhysicsFixedJoint "J"
    {
        rel physics:body0 = </Hip>
        rel physics:body1 = </Knee>
    }

    def PhysicsFixedJoint "Loop"
    {
        rel physics:body0 = </Knee>
        rel physics:body1 = </Loose>
        bool physics:excludeFromArticulation = 1
    }
}
"#
        .into(),
    ]
    .concat();
    let (p, _) = simulated("filtered-pairs", HEAD, &stage);
    let body = |n: &str| Collider::Body(p.bodies.iter().position(|b| b.name == n).unwrap() as u32);
    let floor = p.shapes.iter().position(|s| s.name == "/Floor").unwrap() as u32;
    let floor = Collider::Shape(floor);
    assert_eq!(
        p.excluded,
        [
            [body("/One"), body("/Two")],
            [body("/Hip"), floor],
            [body("/Knee"), floor],
        ]
    );
}

/// Where the low and high corners of the mesh of model `model` stand in the space `placement`
/// takes the model's to.
fn corners_of(a: &Archive, model: &str, placement: impl Fn(Vec3) -> Vec3) -> [Vec3; 2] {
    // `corners` gives them from the skeleton's origin on, which the model's entry has at 0.
    let origin = model_origin(a, model);
    let points = corners(a, &format!("{model}/mesh"));
    let points = points.iter().map(|c| placement(c.0 - origin));
    points.fold([Vec3::MAX, Vec3::MIN], |[lo, hi], p| [lo.min(p), hi.max(p)])
}

/// Body `path` of `p` holds one copy of `model`, whose mesh it takes to between `low` and `high`
/// of the entry's space.
#[track_caller]
fn carries(a: &Archive, p: &PhysicsInfo, path: &str, model: &str, low: [f32; 3], high: [f32; 3]) {
    let b = body_at(p, path);
    let id = AssetId::from_name(model);
    let mut held = b.models.iter().filter(|m| m.model == id);
    let (Some(m), None) = (held.next(), held.next()) else {
        panic!("{path} holds {:?}, not {model}, {id:?}", b.models);
    };
    let [lo, hi] = corners_of(a, model, |v| {
        b.pose.position.as_vec3() + b.pose.rotation * m.placement.transform_point3(v)
    });
    agree(lo, low);
    agree(hi, high);
}

/// The pages of the rest sources of `p` show each model where its body starts, and nothing else.
#[track_caller]
fn rests(a: &Archive, p: &PhysicsInfo) {
    let mut held = Vec::new();
    for b in &p.bodies {
        let pose = Affine3::from_rotation_translation(b.pose.rotation, b.pose.position.as_vec3());
        held.extend(b.models.iter().map(|m| (m.model, pose * m.placement)));
    }
    for (info, records) in pages(a) {
        for (model, at) in records {
            let i = held
                .iter()
                .position(|h| h.0 == model && h.1.abs_diff_eq(at, 2e-3));
            let rest = p.rest_sources.contains(&info.header.source);
            assert_eq!(i.is_some(), rest, "{model:?} at {at:?}");
            i.map(|i| held.swap_remove(i));
        }
    }
    assert!(held.is_empty(), "no page places {held:?}");
}

/// `overview.dox`, Rigid Bodies: a body moves "that prim and its subtree", up to a body
/// below it, which "will be considered ... separately"; with `rigidBodyEnabled` off a prim is no
/// body and its colliders are its parent's. Each body's meshes are a model of their own, with
/// what a clip moves among them, which instance pages place where the body starts.
#[test]
fn each_body_carries_what_moves_with_it() {
    let (a, warnings) = simulated_with(
        "bodies",
        HEAD,
        &format!(
            r#"def Mesh "Ground"
{{
    {TRIANGLE}
}}

def Xform "Cart" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{{
    double3 xformOp:translate = (10, 0, 0)
    float xformOp:rotateY = 90
    float3 xformOp:scale = (2, 2, 2)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateY", "xformOp:scale"]

    def Mesh "Hull"
    {{
        double3 xformOp:translate = (0, 1, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        {TRIANGLE}
    }}

    def Cube "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {{
        uniform token purpose = "guide"
    }}

    def Xform "Wheel" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {{
        bool physics:startsAsleep = 1
        double3 xformOp:translate = (0, 0, 3)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Mesh "Tire"
        {{
            {TRIANGLE}
        }}

        def Sphere "Collider" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {{
            uniform token purpose = "guide"
        }}
    }}

    def Xform "Off" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {{
        bool physics:rigidBodyEnabled = 0

        def Sphere "Knob" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {{
        }}
    }}
}}

def Sphere "Door" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
)
{{
    bool physics:kinematicEnabled = 1
}}

def Sphere "Fan" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
)
{{
    double3 xformOp:translate = (0, 0, 9)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Mesh "Blade"
    {{
        double3 xformOp:translate.timeSamples = {{ 0: (0, 0, 0), 10: (0, 1, 0) }}
        uniform token[] xformOpOrder = ["xformOp:translate"]
        {TRIANGLE}
    }}
}}

def Sphere "Post" (
    prepend apiSchemas = ["PhysicsCollisionAPI"]
)
{{
}}

def Sphere "Air" (
    prepend apiSchemas = ["PhysicsCollisionAPI"]
)
{{
    bool physics:collisionEnabled = 0
}}
"#
        ),
        UsdSettings::default(),
    );
    assert!(warnings.is_empty(), "{warnings:?}");
    let p = physics_of(&a, "u");
    let bodies: Vec<_> = p
        .bodies
        .iter()
        .map(|b| (&*b.name, b.kind, b.starts_asleep))
        .collect();
    assert_eq!(
        bodies,
        [
            ("/Cart", BodyKind::Dynamic, false),
            ("/Cart/Wheel", BodyKind::Dynamic, true),
            ("/Door", BodyKind::Kinematic, false),
            ("/Fan", BodyKind::Dynamic, false),
        ]
    );
    let shapes: Vec<_> = p.shapes.iter().map(|s| (&*s.name, s.body)).collect();
    assert_eq!(
        shapes,
        [
            ("/Cart/Collider", Some(0)),
            ("/Cart/Wheel/Collider", Some(1)),
            ("/Cart/Off/Knob", Some(0)),
            ("/Door", Some(2)),
            ("/Fan", Some(3)),
            ("/Post", None),
        ]
    );
    // +X of the cart is the stage's -Z.
    stands(&p.bodies[0].pose, [10.0, 0.0, 0.0], Vec3::NEG_Z, Vec3::Y);
    stands(&p.bodies[1].pose, [16.0, 0.0, 0.0], Vec3::NEG_Z, Vec3::Y);
    let (cart, wheel) = ("u/model/Cart", "u/model/Wheel");
    carries(&a, &p, "/Cart", cart, [10.0, 2.0, -2.0], [10.0, 4.0, 0.0]);
    carries(
        &a,
        &p,
        "/Cart/Wheel",
        wheel,
        [16.0, 0.0, -2.0],
        [16.0, 2.0, 0.0],
    );
    assert!(p.bodies[2].models.is_empty());
    // Its blades turn by its own clip.
    assert!(has(&a, "u/model/Fan/clip/xform"));
    carries(
        &a,
        &p,
        "/Fan",
        "u/model/Fan",
        [0.0, 0.0, 9.0],
        [1.0, 1.0, 9.0],
    );
    rests(&a, &p);
}

/// `overview.dox`, Interaction with UsdGeomPointInstancer: each instance simulates the bodies of
/// its prototype, a hidden instance none, and one below a body moves with it. A prototype's own
/// physics is in an entry of its model.
#[test]
fn each_copy_of_an_instancer_simulates_its_prototype() {
    let (a, warnings) = simulated_with(
        "physics-instancer",
        HEAD,
        &format!(
            r#"def PointInstancer "Crowd"
{{
    rel prototypes = [</Crowd/Proto>]
    int[] protoIndices = [0, 0, 0]
    point3f[] positions = [(0, 0, 0), (5, 0, 0), (9, 0, 0)]
    float3[] scales = [(1, 1, 1), (2, 2, 2), (1, 1, 1)]
    int64[] invisibleIds = [2]

    def Xform "Proto"
    {{
        def Mesh "Stand" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {{
            {TRIANGLE}
        }}

        def Xform "Crate" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI"]
        )
        {{
            double3 xformOp:translate = (0, 3, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]

            def Mesh "Side"
            {{
                {TRIANGLE}
            }}

            def Cube "Collider" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            )
            {{
                uniform token purpose = "guide"
            }}
        }}

        def PhysicsFixedJoint "Glue"
        {{
            rel physics:body0 = </Crowd/Proto/Crate>
            rel physics:body1 = </Crowd/Proto/Stand>
            point3f physics:localPos0 = (0, -3, 0)
        }}
    }}
}}

def Xform "Truck" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{{
    double3 xformOp:translate = (0, 0, 20)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def PointInstancer "Load"
    {{
        rel prototypes = [</Truck/Load/Can>]
        int[] protoIndices = [0]
        point3f[] positions = [(0, 1, 0)]

        def Mesh "Can" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
        )
        {{
            uniform token physics:approximation = "boundingSphere"
            {TRIANGLE}
        }}
    }}
}}

def PointInstancer "Ghosts"
{{
    uniform token purpose = "guide"
    rel prototypes = [</Ghosts/Ball>]
    int[] protoIndices = [0]
    point3f[] positions = [(0, 0, 7)]

    def Sphere "Ball" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
    )
    {{
    }}
}}
"#
        ),
        UsdSettings::default(),
    );
    assert!(warnings.is_empty(), "{warnings:?}");
    let p = physics_of(&a, "u");
    let names: Vec<_> = p.bodies.iter().map(|b| &*b.name).collect();
    assert_eq!(
        names,
        ["/Truck", "/Crowd[0]/Crate", "/Crowd[1]/Crate", "/Ghosts[0]"]
    );
    let shapes: Vec<_> = p.shapes.iter().map(|s| (&*s.name, s.body)).collect();
    assert_eq!(
        shapes,
        [
            ("/Crowd[0]/Stand", None),
            ("/Crowd[0]/Crate/Collider", Some(1)),
            ("/Crowd[1]/Stand", None),
            ("/Crowd[1]/Crate/Collider", Some(2)),
            ("/Truck/Load[0]", Some(0)),
            ("/Ghosts[0]", Some(3)),
        ]
    );
    // A second copy at twice the size weighs eight times as much.
    agree([p.bodies[1].mass, p.bodies[2].mass], [8000.0, 64000.0]);
    let crate_ = "u/model/Proto/body/Crate";
    carries(
        &a,
        &p,
        "/Crowd[0]/Crate",
        crate_,
        [0.0, 3.0, 0.0],
        [1.0, 4.0, 0.0],
    );
    carries(
        &a,
        &p,
        "/Crowd[1]/Crate",
        crate_,
        [5.0, 6.0, 0.0],
        [7.0, 8.0, 0.0],
    );
    carries(
        &a,
        &p,
        "/Truck",
        "u/model/Can",
        [0.0, 1.0, 20.0],
        [1.0, 2.0, 20.0],
    );
    let glue = joint_at(&p, "/Crowd[1]/Glue");
    assert_eq!(glue.bodies, [Some(2), None]);
    for k in 0..2 {
        agree(anchor(&p, glue, k).position.as_vec3(), [5.0, 0.0, 0.0]);
    }
    rests(&a, &p);

    let own = physics_of(&a, "u/model/Proto");
    let body = body_at(&own, "/Crowd/Proto/Crate");
    stands(&body.pose, [0.0, 3.0, 0.0], Vec3::X, Vec3::Y);
    carries(
        &a,
        &own,
        "/Crowd/Proto/Crate",
        crate_,
        [0.0, 3.0, 0.0],
        [1.0, 4.0, 0.0],
    );
    let shapes: Vec<_> = own.shapes.iter().map(|s| (&*s.name, s.body)).collect();
    assert_eq!(
        shapes,
        [
            ("/Crowd/Proto/Stand", None),
            ("/Crowd/Proto/Crate/Collider", Some(0))
        ]
    );
    assert_eq!(own.joints.len(), 1);
}

/// A selected prim's physics cooks into an entry of its model, in the space the model has, with
/// the joints that hold nothing outside it.
#[test]
fn a_selected_prim_has_its_own_physics() {
    let settings = UsdSettings {
        models: vec![NodeSelect {
            node: "Doll".into(),
        }],
        ..Default::default()
    };
    let (a, _) = simulated_with(
        "physics-selected",
        HEAD,
        &format!(
            r#"def Xform "Room"
{{
    double3 xformOp:translate = (100, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Xform "Doll"
    {{
        double3 xformOp:translate = (10, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Mesh "Base" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {{
            {TRIANGLE}
        }}

        def Mesh "Head" (
            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
        )
        {{
            uniform token physics:approximation = "convexHull"
            double3 xformOp:translate = (0, 2, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            {TRIANGLE}
        }}

        def PhysicsSphericalJoint "Neck"
        {{
            rel physics:body0 = </Room/Doll/Head>
            rel physics:body1 = </Room/Doll/Base>
        }}

        def PhysicsDistanceJoint "Leash"
        {{
            rel physics:body0 = </Room/Doll/Head>
            rel physics:body1 = </Room/Owner>
        }}
    }}

    def Sphere "Owner" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
    )
    {{
    }}
}}
"#
        ),
        settings,
    );
    let head = "u/model/Doll/body/Head";
    for (model, x) in [("u/model/Doll", 0.0), ("u", 110.0)] {
        let p = physics_of(&a, model);
        let names: Vec<_> = p.bodies.iter().map(|b| &*b.name).collect();
        assert_eq!(names, ["/Room/Doll/Head"], "{model}");
        carries(
            &a,
            &p,
            "/Room/Doll/Head",
            head,
            [x, 2.0, 0.0],
            [x + 1.0, 3.0, 0.0],
        );
        stands(
            &shape_at(&p, "/Room/Doll/Base").pose,
            [x, 0.0, 0.0],
            Vec3::X,
            Vec3::Y,
        );
        let joints: Vec<_> = p.joints.iter().map(|j| &*j.name).collect();
        assert_eq!(joints, ["/Room/Doll/Neck"], "{model}");
    }
    rests(&a, &physics_of(&a, "u"));
}

/// Where what follows a joint by `f` stands in its entry's space, `clip.1` seconds into the clip
/// `clip.0` of the skeleton, or in the skeleton's rest pose.
fn followed(a: &Archive, f: &Follow, clip: Option<(&str, f32)>) -> Affine3 {
    let e = a.find(f.skeleton).expect("its skeleton is in the archive");
    let sk = SkeletonInfo::parse(&read(a, &a.blobs(e)[0])).unwrap();
    let mut pose = sk.rest.clone();
    if let Some((clip, t)) = clip {
        let clip = a.name(e).replace("/skeleton", &format!("/clip/{clip}"));
        let clip = Clip::parse(&blob(a, &clip, 0), &blob(a, &clip, 1)).unwrap();
        clip.sample(t, &mut pose);
    }
    let mut joints = vec![Affine3::IDENTITY; sk.joint_count()];
    sk.model_pose(&pose, &mut joints);
    let placement = Affine3::from_mat3_translation(f.linear, f.position.as_vec3());
    placement * joints[f.joint as usize] * f.offset
}

/// Attributes that bind a prim to joint `joint` of the skeleton above it, whole.
fn on_joint(joint: u32) -> String {
    INFLUENCES.replace("jointIndices = [1]", &format!("jointIndices = [{joint}]"))
}

/// A skeletal root `Hero` whose shin hangs from its hip, 1 m up, and is bent forward at rest, with
/// `prims` beside its skin.
fn hero(prims: &str) -> String {
    let skin = on_joint(0);
    format!(
        r#"def SkelRoot "Hero" (
    prepend apiSchemas = ["SkelBindingAPI"]
)
{{
    double3 xformOp:translate = (200, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    rel skel:skeleton = </Hero/Rig>
    rel skel:animationSource = </Hero/Kick>

    def Skeleton "Rig"
    {{
        uniform token[] joints = ["Hip", "Hip/Knee"]
        uniform matrix4d[] bindTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 100, 1))]
        uniform matrix4d[] restTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), ((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 100, 1))]
    }}

    def SkelAnimation "Kick"
    {{
        uniform token[] joints = ["Hip", "Hip/Knee"]
        float3[] translations.timeSamples = {{ 0: [(0, 0, 0), (0, 0, 100)], 10: [(0, 100, 0), (0, 0, 100)] }}
        quatf[] rotations = [(1, 0, 0, 0), (1, 0, 0, 0)]
        half3[] scales = [(1, 1, 1), (1, 1, 1)]
    }}

    def Mesh "Skin" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {{
        {TRIANGLE}
        {skin}
    }}
    {prims}
}}"#
    )
}

/// `schemas.dox`, Rigid Deformations: influences of constant interpolation "apply the same way to
/// all points", so one joint of full weight moves a collider as a whole. `skel:geomBindTransform`
/// says where the prim is at bind time, and UsdSkel's skinning goes by the skeleton's transform, not
/// by the prim's own. A body is where such a collider of it is, by the xforms between them, and
/// starts in the skeleton's rest pose, however the clips move it.
#[test]
fn a_body_stands_for_the_joint_its_collider_binds() {
    let knee = on_joint(1);
    let limb = |name: &str, attributes: &str| {
        format!(
            r#"def Xform "{name}" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {{
        {attributes}
        double3 xformOp:translate = (0, 700, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Capsule "Bone" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "SkelBindingAPI"]
        )
        {{
            uniform token purpose = "guide"
            uniform token axis = "Z"
            double height = 50
            double radius = 10
            double3 xformOp:translate = (0, 0, 30)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            matrix4d primvars:skel:geomBindTransform = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 150, 1))
            {knee}
        }}

        def Mesh "Boot"
        {{
            float3 xformOp:scale = (100, 100, 100)
            uniform token[] xformOpOrder = ["xformOp:scale"]
            {TRIANGLE}
        }}
    }}"#
        )
    };
    let whole = INFLUENCES
        .replace("elementSize = 1", "elementSize = 2")
        .replace("[1]", "[1, 0, 1, 0, 1, 0]")
        .replace("constant", "vertex");
    let prims = [
        limb("Shin", ""),
        limb("Calf", "bool physics:kinematicEnabled = 1"),
        format!(
            r#"def Cube "Guard" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "SkelBindingAPI"]
    )
    {{
        double3 xformOp:translate = (0, 700, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        {knee}
    }}
    def Mesh "Plate" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "SkelBindingAPI"]
    )
    {{
        {TRIANGLE}
        {whole}
    }}"#
        ),
    ]
    .concat();
    let (a, warnings) = simulated_with(
        "physics-ragdoll",
        PHYSICS_HEAD,
        &hero(&prims),
        UsdSettings::default(),
    );
    assert!(warnings.is_empty(), "{warnings:?}");
    let p = physics_of(&a, "u");
    let shin = body_at(&p, "/Hero/Shin");
    let calf = body_at(&p, "/Hero/Calf");
    assert_eq!(
        [shin.kind, calf.kind],
        [BodyKind::Dynamic, BodyKind::Kinematic]
    );
    let [guard, plate] = ["/Hero/Guard", "/Hero/Plate"].map(|path| shape_at(&p, path));
    for (pose, follow, rest, kicked) in [
        (shin.pose, shin.follow, [2.0, 1.0, 0.2], [2.0, 1.2, -1.0]),
        (calf.pose, calf.follow, [2.0, 1.0, 0.2], [2.0, 1.2, -1.0]),
        // Its origin is at the hip in the bind pose.
        (guard.pose, guard.follow, [2.0, 1.0, -1.0], [2.0, 0.0, -1.0]),
        (plate.pose, plate.follow, [2.0, 1.0, -1.0], [2.0, 0.0, -1.0]),
    ] {
        // The knee's bend and the stage's up axis cancel out.
        stands(&pose, rest, Vec3::X, Vec3::Y);
        let follow = follow.expect("it follows the knee");
        agree(followed(&a, &follow, None).translation, rest);
        let end = followed(&a, &follow, Some(("Kick", 1.0)));
        assert!(end.translation.abs_diff_eq(kicked.into(), 2e-3), "{end}");
        assert!(end.matrix3.x_axis.normalize().abs_diff_eq(Vec3::X, 2e-3));
        assert!(end.matrix3.y_axis.normalize().abs_diff_eq(-Vec3::Z, 2e-3));
    }
    let bone = shape_at(&p, "/Hero/Shin/Bone");
    assert_eq!(bone.follow, None);
    agree(bone.pose.position.as_vec3(), [0.0, 0.0, 0.3]);
    // Drawn meshes that no joint moves go with their body.
    for name in ["Shin", "Calf"] {
        carries(
            &a,
            &p,
            &format!("/Hero/{name}"),
            &format!("u/model/{name}"),
            [2.0, 1.0, 0.2],
            [3.0, 2.0, 0.2],
        );
    }
    rests(&a, &p);

    // An xform that moves the root moves the skeleton, and its bodies only with that.
    let still = "xformOp:translate = (200, 0, 0)";
    let moving = "xformOp:translate.timeSamples = { 0: (200, 0, 0), 10: (300, 0, 0) }";
    let stage = hero(&prims).replace(still, moving);
    let (a, warnings) = simulated_with(
        "physics-ragdoll-moving",
        PHYSICS_HEAD,
        &stage,
        UsdSettings::default(),
    );
    assert!(warnings.is_empty(), "{warnings:?}");
    let p = physics_of(&a, "u");
    for name in ["Shin", "Calf"] {
        let body = body_at(&p, &format!("/Hero/{name}"));
        let follow = body.follow.expect("it follows the knee");
        agree(followed(&a, &follow, None).translation, [2.0, 1.0, 0.2]);
        carries(
            &a,
            &p,
            &format!("/Hero/{name}"),
            &format!("u/model/{name}"),
            [2.0, 1.0, 0.2],
            [3.0, 2.0, 0.2],
        );
    }
}

/// Each copy of a skeletal root has its own ragdoll, on the skeleton that the copies share. So does
/// the entry of a model.
#[test]
fn copies_of_a_skeletal_root_have_bodies_on_its_joints() {
    let knee = on_joint(1);
    let limb = format!(
        r#"def Cube "Shin" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI", "SkelBindingAPI"]
    )
    {{
        uniform token purpose = "guide"
        matrix4d primvars:skel:geomBindTransform = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 150, 1))
        {knee}
    }}"#
    );
    // Each body with its place, and that its joint puts it there.
    let on_joints = |a: &Archive, model: &str, expected: &[(&str, [f32; 3])]| {
        let p = physics_of(a, model);
        let names: Vec<_> = p.bodies.iter().map(|b| &*b.name).collect();
        let paths: Vec<_> = expected.iter().map(|&(path, _)| path).collect();
        assert_eq!(names, paths, "{model}");
        for (body, &(_, at)) in p.bodies.iter().zip(expected) {
            agree(body.pose.position.as_vec3(), at);
            let follow = body.follow.expect("it stands for the knee");
            agree(followed(a, &follow, None).translation, at);
        }
    };
    let within = |parent: &str, name: &str| {
        hero(&limb)
            .replace("</Hero", &format!("<{parent}/{name}"))
            .replace("\"Hero\"", &format!("\"{name}\""))
    };

    let crowd = format!(
        r#"def PointInstancer "Crowd"
{{
    rel prototypes = [</Crowd/Hero>]
    int[] protoIndices = [0, 0]
    point3f[] positions = [(0, 0, 0), (0, 0, 700)]
    float3[] scales = [(1, 1, 1), (2, 2, 2)]
    {}
}}"#,
        within("/Crowd", "Hero")
    );
    let (a, warnings) = simulated_with(
        "ragdoll-copies",
        PHYSICS_HEAD,
        &crowd,
        UsdSettings::default(),
    );
    assert!(warnings.is_empty(), "{warnings:?}");
    let copies = [
        ("/Crowd[0]/Shin", [2.0, 1.0, 0.5]),
        ("/Crowd[1]/Shin", [4.0, 9.0, 1.0]),
    ];
    on_joints(&a, "u", &copies);
    on_joints(&a, "u/model/Hero", &[("/Crowd/Hero/Shin", [2.0, 1.0, 0.5])]);

    // The one that stands on the stage has a skeleton of its own.
    let both = format!(
        r#"def Xform "World"
{{
    double3 xformOp:translate = (0, 0, 300)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    {}
}}
def PointInstancer "Crowd"
{{
    rel prototypes = [</World/Hero>]
    int[] protoIndices = [0]
    point3f[] positions = [(0, 0, 700)]
}}"#,
        within("/World", "Hero")
    );
    let (a, warnings) = simulated_with("ragdoll-both", PHYSICS_HEAD, &both, UsdSettings::default());
    assert!(warnings.is_empty(), "{warnings:?}");
    let places = [
        ("/World/Hero/Shin", [2.0, 4.0, 0.5]),
        ("/Crowd[0]/Shin", [2.0, 8.0, 0.5]),
    ];
    on_joints(&a, "u", &places);
    let p = physics_of(&a, "u");
    let skeletons = places.map(|(path, _)| body_at(&p, path).follow.unwrap().skeleton);
    assert_ne!(skeletons[0], skeletons[1]);

    let room = format!(
        r#"def Xform "Room"
{{
    double3 xformOp:translate = (0, 0, 300)
    double xformOp:rotateZ = 90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]
    {}
}}"#,
        within("/Room", "Doll")
    );
    let settings = UsdSettings {
        models: vec![NodeSelect {
            node: "Doll".into(),
        }],
        ..Default::default()
    };
    let (a, warnings) = simulated_with("ragdoll-selected", PHYSICS_HEAD, &room, settings);
    assert!(warnings.is_empty(), "{warnings:?}");
    on_joints(&a, "u", &[("/Room/Doll/Shin", [0.5, 4.0, -2.0])]);
    on_joints(&a, "u/model/Doll", &[("/Room/Doll/Shin", [0.0, 1.0, 0.5])]);
}

/// What physics can't put on one joint stays where its xform puts it, which is said.
#[test]
fn colliders_that_no_joint_moves_whole_warn() {
    let cube = |name: &str, attributes: &str| {
        format!(
            r#"def Cube "{name}" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "SkelBindingAPI"]
    )
    {{
        double3 xformOp:translate = (0, 700, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        {attributes}
    }}"#
        )
    };
    let two = INFLUENCES
        .replace("elementSize = 1", "elementSize = 2")
        .replace("jointIndices = [1]", "jointIndices = [0, 1]")
        .replace("jointWeights = [1]", "jointWeights = [0.5, 0.5]");
    let none = on_joint(1).replace("jointWeights = [1]", "jointWeights = [0]");
    let hidden = format!(
        "{}\n def Skeleton \"Other\"\n{{\n uniform token[] joints = [\"A\"]\n}}",
        cube(
            "P",
            &format!("rel skel:skeleton = </Hero/Other>\n{}", on_joint(0))
        )
    );
    let body = format!(
        "def Xform \"P\" (\n    prepend apiSchemas = [\"PhysicsRigidBodyAPI\"]\n)\n{{\n{}\n{}\n}}",
        cube("A", &on_joint(1)),
        cube("B", &on_joint(0)),
    );
    let flat = |stage: String| {
        let rest = "((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 100, 1))]\n    }";
        assert!(stage.contains(rest));
        stage.replace(rest, &rest.replace("(0, 0, 1, 0)", "(0, 0, 0, 0)"))
    };
    let carried = |stage: String| {
        let api = "prepend apiSchemas = [\"SkelBindingAPI\"]";
        stage.replacen(api, &api.replace("[", "[\"PhysicsRigidBodyAPI\", "), 1)
    };
    for (name, stage, says) in [
        ("several", hero(&cube("P", &two)), "binds several joints"),
        ("weightless", hero(&cube("P", &none)), "weights sum to"),
        ("hidden", hero(&hidden), "skins no mesh that is drawn"),
        (
            "flat",
            flat(hero(&cube("P", &on_joint(1)))),
            "collapses an axis",
        ),
        ("body", hero(&body), "bind different joints"),
        (
            "carried",
            carried(hero(&cube("P", &on_joint(1)))),
            "that a body carries",
        ),
    ] {
        let (a, warnings) = simulated_with(
            &format!("ragdoll-{name}"),
            PHYSICS_HEAD,
            &stage,
            UsdSettings::default(),
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.starts_with("/Hero/P") && w.contains(says)),
            "{name}: {warnings:?}"
        );
        let p = physics_of(&a, "u");
        let follow = match name {
            "body" => body_at(&p, "/Hero/P").follow,
            _ => shape_at(&p, "/Hero/P").follow,
        };
        assert_eq!(follow.is_some(), name == "body", "{name}");
    }

    // One joint can't move it with both the skeleton and the instance.
    let crowd = format!(
        r#"def PointInstancer "Crowd"
{{
    double3 xformOp:translate.timeSamples = {{ 0: (0, 0, 0), 10: (0, 100, 0) }}
    uniform token[] xformOpOrder = ["xformOp:translate"]
    rel prototypes = [</Crowd/Hero>]
    int[] protoIndices = [0]
    point3f[] positions = [(0, 0, 0)]
    {}
}}"#,
        hero(&cube("P", &on_joint(1))).replace("</Hero", "</Crowd/Hero")
    );
    let (a, warnings) = simulated_with(
        "ragdoll-instance",
        PHYSICS_HEAD,
        &crowd,
        UsdSettings::default(),
    );
    assert!(
        warnings
            .iter()
            .any(|w| w.starts_with("/Crowd/Hero/P") && w.contains("an instance that moves too")),
        "{warnings:?}"
    );
    let follow = shape_at(&physics_of(&a, "u"), "/Crowd[0]/P").follow;
    let follow = follow.expect("it moves with the instance");
    agree(followed(&a, &follow, None).translation, [2.0, 0.0, -7.0]);
}

/// `overview.dox`, Animation of Kinematic Bodies: "a kinematic body's motion ... will be
/// determined by its animated transform", and so is a collider's of no body. At any time each
/// stands where the clip of the joint it follows has it.
#[test]
fn a_kinematic_body_follows_its_animated_xform() {
    let kinematic = "bool physics:kinematicEnabled = 1";
    let (a, warnings) = simulated_with(
        "physics-animated",
        PHYSICS_HEAD,
        &format!(
            r#"def Xform "Spin"
{{
    double3 xformOp:translate = (0, 0, 200)
    double xformOp:rotateZ.timeSamples = {{ 0: 0, 10: 90 }}
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]

    def Xform "Arm" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {{
        {kinematic}
        double3 xformOp:translate = (300, 0, 0)
        float3 xformOp:scale = (100, 100, 100)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]

        def Mesh "Bar" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {{
            {TRIANGLE}
        }}
    }}

    def Cube "Bump" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {{
        double3 xformOp:translate = (0, 400, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}
}}

def Sphere "Lift" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
)
{{
    {kinematic}
    double3 xformOp:translate.timeSamples = {{ 0: (0, 0, 0), 10: (0, 0, 800) }}
    uniform token[] xformOpOrder = ["xformOp:translate"]
}}

def Sphere "Ball" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
)
{{
    double3 xformOp:translate = (900, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}}
"#
        ),
        UsdSettings::default(),
    );
    assert!(warnings.is_empty(), "{warnings:?}");
    let p = physics_of(&a, "u");
    let at = |f: &Follow, t: f32| -> (Vec3, Vec3) {
        let own = followed(&a, f, Some(("xform", t)));
        (own.translation, own.matrix3.x_axis.normalize())
    };
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let turned = Vec3::new(half, 0.0, -half);
    for (follow, t, position, x) in [
        (
            body_at(&p, "/Spin/Arm").follow,
            0.0,
            [3.0, 2.0, 0.0],
            Vec3::X,
        ),
        (
            body_at(&p, "/Spin/Arm").follow,
            0.5,
            [3.0 * half, 2.0, -3.0 * half],
            turned,
        ),
        (
            shape_at(&p, "/Spin/Bump").follow,
            0.5,
            [-4.0 * half, 2.0, -4.0 * half],
            turned,
        ),
        (body_at(&p, "/Lift").follow, 0.25, [0.0, 2.0, 0.0], Vec3::X),
    ] {
        let (start, along) = at(&follow.expect("it follows a joint"), t);
        assert!(
            start.abs_diff_eq(position.into(), 2e-3),
            "{start} at {t} s, not {position:?}"
        );
        assert!(along.abs_diff_eq(x, 2e-3), "{along} at {t} s, not {x}");
    }
    let still = [
        body_at(&p, "/Ball").follow,
        shape_at(&p, "/Spin/Arm/Bar").follow,
    ];
    assert_eq!(still, [None, None]);
    // The clip moves what it shows, so no body holds it.
    assert!(p.bodies.iter().all(|b| b.models.is_empty()));
}

/// The copies an instancer places on an animated body are drawn where the clip moves the
/// instancer, and collide where they start, which is said.
#[test]
fn an_instancer_that_moves_against_its_body_warns() {
    let (p, warnings) = simulated(
        "physics-swinging-instancer",
        HEAD,
        r#"def Xform "Lift" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    bool physics:kinematicEnabled = 1
    double3 xformOp:translate.timeSamples = { 0: (0, 0, 0), 10: (0, 8, 0) }
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Xform "Swing"
    {
        double xformOp:rotateY.timeSamples = { 0: 0, 10: 90 }
        uniform token[] xformOpOrder = ["xformOp:rotateY"]

        def PointInstancer "Set"
        {
            int[] protoIndices = [0]
            point3f[] positions = [(1, 0, 0)]
            rel prototypes = </Lift/Swing/Set/Bolt>

            def Sphere "Bolt" (
                prepend apiSchemas = ["PhysicsCollisionAPI"]
            )
            {
            }
        }
    }
}"#,
    );
    let says =
        |w: &String| w.starts_with("/Lift/Swing/Set/Bolt: ") && w.contains("moves it against");
    assert!(warnings.iter().any(says), "{warnings:?}");
    assert_eq!((p.bodies.len(), p.shapes.len()), (1, 1));
    agree(p.shapes[0].pose.position.as_vec3(), [1.0, 0.0, 0.0]);
}

/// What an engine can't run, or a record can't hold, is said and left out, or taken as the
/// nearest that can.
#[test]
fn what_no_engine_runs_warns() {
    let prim = |ty: &str, apis: &str, attributes: &str| {
        format!("def {ty} \"P\" (\n    prepend apiSchemas = [{apis}]\n)\n{{\n    {attributes}\n}}")
    };
    let collider = "\"PhysicsCollisionAPI\"";
    let body = "\"PhysicsRigidBodyAPI\", \"PhysicsCollisionAPI\"";
    let meshed = "\"PhysicsCollisionAPI\", \"PhysicsMeshCollisionAPI\"";
    let falling = "\"PhysicsRigidBodyAPI\", \"PhysicsCollisionAPI\", \"PhysicsMeshCollisionAPI\"";
    let sheared =
        "matrix4d xformOp:transform = ((1, 0, 0, 0), (0.5, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    uniform token[] xformOpOrder = [\"xformOp:transform\"]";
    let scaled = |s: &str| {
        format!("float3 xformOp:scale = {s}\n uniform token[] xformOpOrder = [\"xformOp:scale\"]")
    };
    for (name, stage, says, shapes) in [
        ("plane", prim("Plane", body, ""), "endless plane", 0),
        (
            "teapot",
            prim("Xform", collider, ""),
            "no collision shape",
            0,
        ),
        ("shear", prim("Cube", collider, sheared), "is sheared", 1),
        (
            "uneven",
            prim("Sphere", collider, &scaled("(1, 2, 1)")),
            "scaled unevenly",
            1,
        ),
        (
            "collapsed",
            prim("Sphere", collider, &scaled("(1, 0, 1)")),
            "collapses an axis",
            0,
        ),
        (
            "empty",
            prim("Sphere", collider, "double radius = 0"),
            "has no extent",
            0,
        ),
        (
            "dynamic-mesh",
            prim("Mesh", falling, &box_mesh([0.0; 3], [1.0; 3])),
            "triangle mesh on a dynamic body",
            1,
        ),
        (
            "approximation",
            prim(
                "Mesh",
                meshed,
                &format!("uniform token physics:approximation = \"sdf\"\n {TRIANGLE}"),
            ),
            "sdf is no approximation",
            1,
        ),
        (
            "dynamic-samples",
            prim(
                "Sphere",
                body,
                "double3 xformOp:translate.timeSamples = { 0: (0, 0, 0), 10: (1, 0, 0) }
    uniform token[] xformOpOrder = [\"xformOp:translate\"]",
            ),
            "time samples",
            1,
        ),
        (
            "sampled-value",
            prim(
                "Sphere",
                body,
                "vector3f physics:velocity.timeSamples = { 0: (0, 0, 0), 10: (1, 0, 0) }",
            ),
            "changes over time",
            1,
        ),
    ] {
        let floor =
            "def Sphere \"Floor\" (\n    prepend apiSchemas = [\"PhysicsCollisionAPI\"]\n)\n{\n}\n";
        let stage = format!("{floor}{stage}");
        let (p, warnings) = simulated(&format!("warns-{name}"), HEAD, &stage);
        assert!(
            warnings
                .iter()
                .any(|w| w.starts_with("/P: ") && w.contains(says)),
            "{name}: {warnings:?}"
        );
        assert_eq!(p.shapes.len(), 1 + shapes, "{name}");
    }
}

/// A stage of no physics, and one cooked without it, has no physics entry, and what a body
/// carries then cooks with the rest of the stage.
#[test]
fn only_physics_makes_a_physics_entry() {
    let body = format!(
        "def Mesh \"M\" (\n    prepend apiSchemas = [\"PhysicsRigidBodyAPI\", \"PhysicsCollisionAPI\"]\n)\n{{\n    {TRIANGLE}\n}}"
    );
    let off = UsdSettings {
        physics: PhysicsSettings {
            cook: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let plain = body.replace("\"PhysicsRigidBodyAPI\", \"PhysicsCollisionAPI\"", "");
    let cooks = [
        simulated_with("physics-off", HEAD, &body, off).0,
        simulated_with("physics-none", HEAD, &plain, UsdSettings::default()).0,
    ];
    let [off, none] = cooks.each_ref().map(|a| {
        assert!(has(a, "u/mesh") && !has(a, "u/physics"));
        a.entries().iter().map(|e| e.id).collect::<Vec<_>>()
    });
    assert_eq!(off, none);
}

/// `usdVol/schema.usda` by clause: the splats a `ParticleField` holds.
#[test]
fn particle_fields_cook_as_their_schema_says() {
    use orr_pack::splats::{Splat, Splats};
    const SPLAT: &str = "ParticleField3DGaussianSplat";
    const APPLIED: &str = r#"(prepend apiSchemas = ["ParticleFieldPositionAttributeAPI",
"ParticleFieldKernelGaussianEllipsoidAPI"])"#;
    const PLAIN: Splat = Splat {
        position: [0.0; 3],
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0; 3],
        opacity: 1.0,
        color: [0.5; 3],
    };
    let two = |splat: Splat| {
        let position = [1.0, 0.0, 0.0];
        [splat, Splat { position, ..splat }]
    };
    let gray = two(PLAIN);
    let red = two(Splat {
        color: [0.5 + 0.282_094_79, 0.5, 0.5],
        ..PLAIN
    });
    let positions = "point3f[] positions = [(0, 0, 0), (1, 0, 0)]";
    let harmonics = "uniform int radiance:sphericalHarmonicsDegree = 0
        float3[] radiance:sphericalHarmonicsCoefficients = [(1, 0, 0), (1, 0, 0)]";
    let metadata = |space: &str| format!("{} (colorSpace = \"{space}\")", harmonics);
    // By clause: the type, its metadata, its attributes, what cooks and whether it is linear, and
    // what warns.
    type Row<'a> = (
        &'a str,
        &'a str,
        &'a str,
        String,
        Option<([Splat; 2], u32)>,
        &'a str,
    );
    let rows: Vec<Row<'_>> = vec![
        (
            "defaults: no rotation, unit scale, opaque, gray of 0.5",
            SPLAT,
            "",
            positions.into(),
            Some((gray, 0)),
            "",
        ),
        (
            "half attributes hold the data where no float one does",
            SPLAT,
            "",
            "point3h[] positionsh = [(0, 0, 0), (1, 0, 0)]
            quath[] orientationsh = [(0, 0, 1, 0), (0, 0, 1, 0)]
            half3[] scalesh = [(1, 2, 0.5), (1, 2, 0.5)]
            half[] opacitiesh = [0.5, 0.5]
            uniform int radiance:sphericalHarmonicsDegree = 0
            half3[] radiance:sphericalHarmonicsCoefficientsh = [(1, 0, 0), (1, 0, 0)]"
                .into(),
            Some((
                two(Splat {
                    rotation: [0.0, 1.0, 0.0, 0.0],
                    scale: [1.0, 2.0, 0.5],
                    opacity: 0.5,
                    ..red[0]
                }),
                0,
            )),
            "",
        ),
        (
            "consumers should prefer the float version; data that is too long is truncated",
            SPLAT,
            "",
            format!(
                "{positions}
            point3h[] positionsh = [(7, 7, 7)]
            float[] opacities = [0.5, 0.5, 0.25]
            half[] opacitiesh = [1, 1]"
            ),
            Some((
                two(Splat {
                    opacity: 0.5,
                    ..PLAIN
                }),
                0,
            )),
            "",
        ),
        (
            "data that is too short is ignored; the degree is 3 where unauthored",
            SPLAT,
            "",
            format!(
                "{positions}
            float3[] radiance:sphericalHarmonicsCoefficients = [(1, 0, 0), (1, 0, 0)]"
            ),
            Some((gray, 0)),
            "2 elements where the splats need 32",
        ),
        (
            "colors without a color space are sRGB",
            SPLAT,
            "",
            format!("{positions}\n{harmonics}"),
            Some((red, 0)),
            "",
        ),
        (
            "colorSpace metadata",
            SPLAT,
            "",
            format!("{positions}\n{}", metadata("lin_rec709_scene")),
            Some((red, 1)),
            "",
        ),
        (
            "UsdColorSpaceAPI",
            SPLAT,
            r#"(prepend apiSchemas = ["ColorSpaceAPI"])"#,
            format!(
                "uniform token colorSpace:name = \"lin_rec709_scene\"\n{positions}\n{harmonics}"
            ),
            Some((red, 1)),
            "",
        ),
        (
            "a space the splats can't state",
            SPLAT,
            "",
            format!("{positions}\n{}", metadata("lin_ap1_scene")),
            None,
            "color space lin_ap1_scene",
        ),
        (
            "ParticleField: a concrete type that schemas are applied to",
            "ParticleField",
            APPLIED,
            positions.into(),
            Some((gray, 0)),
            "",
        ),
        (
            "ParticleFieldKernelGaussianSurfletAPI is another kernel",
            "ParticleField",
            r#"(prepend apiSchemas = ["ParticleFieldPositionAttributeAPI",
"ParticleFieldKernelGaussianSurfletAPI"])"#,
            positions.into(),
            None,
            "are not cooked without",
        ),
        (
            "no positions: no particles",
            SPLAT,
            "",
            "float[] opacities = [1]".into(),
            None,
            "",
        ),
    ];
    for (i, (clause, ty, schemas, attributes, want, warning)) in rows.into_iter().enumerate() {
        let body = format!(
            "def {ty} \"F\" {schemas} {{\n{attributes}\n}}\ndef Mesh \"M\" {{ {TRIANGLE} }}"
        );
        let d = dir(&format!("particles-{i}"));
        let (a, warnings) = cook_and_warn(&d, HEAD, &body, UsdSettings::default())
            .unwrap_or_else(|e| panic!("{clause}: {e}"));
        match warning {
            "" => assert!(warnings.is_empty(), "{clause}: {warnings:?}"),
            what => assert!(
                matches!(&warnings[..], [w] if w.contains(what)),
                "{clause}: {warnings:?}"
            ),
        }
        let want = want.map(|(splats, linear)| {
            let mut out = Splats::new(0, linear == 1);
            splats.iter().for_each(|s| out.push(s, &[]));
            splats::Field::from(out)
        });
        assert_eq!(splats::field(&a, "u", "/F"), want, "{clause}");
    }
}

/// Every copy of a field is placed: where its prim stands in the scene, once per instance of a
/// prototype that holds it, and not where it isn't drawn.
#[test]
fn prims_and_instances_place_splats() {
    let field = |name: &str, x: f32, more: &str| {
        format!(
            r#"def ParticleField3DGaussianSplat "{name}" {{
            point3f[] positions = [(0, 0, 0)]
            {more}
            double3 xformOp:translate = ({x}, 0, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }}"#
        )
    };
    let body = format!(
        r#"{}
{}
{}
def PointInstancer "I" {{
    rel prototypes = </I/P>
    int[] protoIndices = [0, 0]
    point3f[] positions = [(0, 1, 0), (0, 2, 0)]
    def Xform "P" {{
        {}
    }}
}}"#,
        field("A", 3.0, ""),
        field("Other", 1.0, ""),
        field("Hidden", 4.0, r#"token visibility = "invisible""#),
        field("B", 5.0, ""),
    );
    let placed = |a: &Archive| -> Vec<_> {
        let placed = splats::placed(a, "u");
        let copies = placed.iter().map(|p| (p.field, p.position.to_array()));
        copies.collect()
    };
    let id = |path| AssetId::from_name(&orr_pack::names::splats("u", path));
    let a = cook("placed-splats", &body);
    let all = [
        (id("/Other"), [1.0, 0.0, 0.0]),
        (id("/A"), [3.0, 0.0, 0.0]),
        (id("/I/P/B"), [5.0, 1.0, 0.0]),
        (id("/I/P/B"), [5.0, 2.0, 0.0]),
    ];
    let mut found = placed(&a);
    found.sort_by_key(|p| (p.1[0] as u32, p.1[1] as u32));
    assert_eq!(found, all);
    assert!(splats::field(&a, "u", "/Hidden").is_none());

    // A selected prim may hold nothing but splats, and what no instancer places and no selected prim
    // holds is left out, as meshes are.
    let selected = UsdSettings {
        models: vec![NodeSelect { node: "A".into() }],
        ..UsdSettings::default()
    };
    let a = cook_at(&dir("selected-splats"), &body, selected).unwrap();
    assert_eq!(placed(&a), all[1..]);

    // Under a prim that grows from nothing, a field stands where the time read puts it: nowhere.
    let grows = format!(
        r#"def Xform "Grows" {{
    double3 xformOp:scale.timeSamples = {{ 0: (0, 0, 0), 24: (1, 1, 1) }}
    uniform token[] xformOpOrder = ["xformOp:scale"]
    {body}
}}"#
    );
    let grows = grows.replace("</I/P>", "</Grows/I/P>");
    let a = cook(
        "growing-splats",
        &format!("{grows}\n{}", field("Still", 2.0, "")),
    );
    assert_eq!(placed(&a), [(id("/Still"), [2.0, 0.0, 0.0])]);
}

/// `SpatialAudio` (usdMedia's schema.usda): `playbackMode` says when a sound starts and stops and
/// whether it repeats, "it is expected that the audio will instead be played from `endTime` to
/// `startTime`" where the end is first, a `nonSpatial` one has no place, and `mediaOffset` and
/// `gain` are "in seconds" and 0 or more. What is hidden doesn't sound, and every copy of an
/// instancer does. Here 0 s is the stage's first time code, 10.
#[test]
fn spatial_audio_cooks_to_when_and_where_it_sounds() {
    use orr_pack::layout::{LayoutInfo, PlacedSound};
    let d = dir("spatial-audio");
    std::fs::write(d.join("a.wav"), wav(16, 1, &ramp(4000), b"")).unwrap();
    std::fs::write(d.join("b.m4a"), b"\0\0\0\x20ftypM4A ").unwrap();
    let head = HEAD.replace("(\n", "(\n    startTimeCode = 10\n    endTimeCode = 70\n");
    let sound = |name: &str, body: &str| {
        format!(
            "def SpatialAudio \"{name}\"\n{{\n    uniform asset filePath = @a.wav@\n    {body}\n}}\n"
        )
    };
    let times = "uniform timecode startTime = 20\n    uniform timecode endTime = 50";
    let mode = |m: &str| format!("uniform token playbackMode = \"{m}\"\n    {times}");
    let body = [
        format!("def Mesh \"Tri\"\n{{\n    {TRIANGLE}\n}}\n"),
        sound("Once", times),
        sound("OnceToEnd", &mode("onceFromStartToEnd")),
        sound("Loop", &mode("loopFromStart")),
        sound("LoopToEnd", &mode("loopFromStartToEnd")),
        sound("LoopStage", &mode("loopFromStage")),
        sound(
            "Backward",
            "uniform token playbackMode = \"onceFromStartToEnd\"\n    uniform timecode startTime = 50\n    uniform timecode endTime = 20",
        ),
        sound(
            "Flat",
            "uniform token auralMode = \"nonSpatial\"\n    double gain = 0.5\n    uniform double mediaOffset = 1.5",
        ),
        sound("Negative", "double gain = -1\n    uniform double mediaOffset = -2"),
        sound("Hidden", "token visibility = \"invisible\""),
        sound("Guide", "uniform token purpose = \"guide\""),
        "def SpatialAudio \"Refused\"\n{\n    uniform asset filePath = @b.m4a@\n}\n".into(),
        "def SpatialAudio \"Empty\"\n{\n}\n".into(),
        sound(
            "Moving",
            "double3 xformOp:translate.timeSamples = { 10: (1, 0, 0), 20: (2, 0, 0) }\n    uniform token[] xformOpOrder = [\"xformOp:translate\"]",
        ),
        format!(
            "def PointInstancer \"I\"\n{{\n    rel prototypes = </I/P>\n    int[] protoIndices = [0, 0]\n    point3f[] positions = [(5, 0, 0), (0, 6, 0)]\n\n    def Xform \"P\"\n    {{\n    {}    }}\n}}\n",
            sound(
                "Bee",
                "double3 xformOp:translate = (0, 0, 1)\n    uniform token[] xformOpOrder = [\"xformOp:translate\"]"
            )
        ),
        // A cart that rolls, with a mesh that its clip moves too.
        format!(
            "def Xform \"Cart\"\n{{\n    double3 xformOp:translate.timeSamples = {{ 10: (0, 0, 7), 20: (0, 0, 9) }}\n    uniform token[] xformOpOrder = [\"xformOp:translate\"]\n\n    def PointInstancer \"I\"\n    {{\n    rel prototypes = </Cart/I/P>\n    int[] protoIndices = [0]\n    point3f[] positions = [(3, 0, 0)]\n\n    def Xform \"P\"\n    {{\n    def Mesh \"Tri\"\n    {{\n    {TRIANGLE}\n    }}\n\n    {}    }}\n    }}\n}}\n",
            sound("Bell", "")
        ),
    ]
    .join("\n");
    let (a, warnings) = cook_and_warn(&d, &head, &body, UsdSettings::default()).unwrap();
    let layout = LayoutInfo::parse(&blob(&a, &orr_pack::names::layout("u"), 0)).unwrap();
    let sounds: Vec<&PlacedSound> = layout.partitions.iter().flat_map(|p| &p.sounds).collect();
    let named = |name: &str| -> Vec<&PlacedSound> {
        sounds.iter().filter(|s| s.name == name).copied().collect()
    };
    for (name, start, stop, looped) in [
        ("/Once", 1.0, None, false),
        ("/OnceToEnd", 1.0, Some(4.0), false),
        ("/Loop", 1.0, Some(6.0), true),
        ("/LoopToEnd", 1.0, Some(4.0), true),
        ("/LoopStage", 0.0, Some(6.0), true),
        ("/Backward", 1.0, Some(4.0), false),
    ] {
        let [s] = named(name)[..] else {
            panic!("{name}: {sounds:?}")
        };
        assert_eq!((s.start, s.stop, s.looped), (start, stop, looped), "{name}");
        assert_eq!((s.gain, s.skip), (1.0, 0.0), "{name}");
        assert_eq!(s.position, Some(orr_math::DVec3::ZERO), "{name}");
        let file = a.find(s.sound).expect("the sound's file");
        assert_eq!(Class::from_u16(file.class), Some(Class::Sound), "{name}");
    }
    let flat = named("/Flat")[0];
    assert_eq!((flat.position, flat.gain, flat.skip), (None, 0.5, 1.5));
    let negative = named("/Negative")[0];
    assert_eq!((negative.gain, negative.skip), (0.0, 0.0));
    let mut bees: Vec<_> = named("/I/P/Bee")
        .iter()
        .filter_map(|s| s.position)
        .collect();
    bees.sort_by(|a, b| a.x.total_cmp(&b.x));
    let at = orr_math::DVec3::new;
    assert_eq!(bees, [at(0.0, 6.0, 1.0), at(5.0, 0.0, 1.0)]);
    assert_eq!(named("/Moving").len(), 1);
    assert_eq!(named("/Cart/I/P/Bell")[0].position, Some(at(3.0, 0.0, 7.0)));
    assert_eq!(sounds.len(), 12, "{sounds:?}");
    for (prim, says) in [
        ("/Refused", "M4A"),
        ("/Empty", "without a file"),
        ("/Moving", "moves over time"),
        ("/Cart/I/P/Bell", "moves over time"),
        ("/Negative mediaOffset", "negative"),
    ] {
        let found = warnings.iter().filter(|w| w.starts_with(prim));
        assert!(
            found.clone().count() == 1 && found.clone().all(|w| w.contains(says)),
            "{warnings:?}"
        );
    }
    assert_eq!(warnings.len(), 5, "{warnings:?}");

    // A stage of sounds alone cooks, and a blocked `gain` is the schema's 1.
    let d = dir("spatial-audio-alone");
    std::fs::write(d.join("a.wav"), wav(16, 1, &ramp(4000), b"")).unwrap();
    let a = cook_at(
        &d,
        &sound("S", "double gain = None"),
        UsdSettings::default(),
    )
    .unwrap();
    let layout = LayoutInfo::parse(&blob(&a, &orr_pack::names::layout("u"), 0)).unwrap();
    assert_eq!(layout.partitions[0].sounds[0].gain, 1.0);

    let missing = "def SpatialAudio \"S\"\n{\n    uniform asset filePath = @no.wav@\n}\n";
    let e = cook_at(
        &dir("spatial-audio-missing"),
        missing,
        UsdSettings::default(),
    );
    let e = e.err().expect("a missing file fails").to_string();
    assert!(e.contains("/S") && e.contains("no.wav"), "{e}");
}
