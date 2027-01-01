//! USD and MaterialX import: a composed stage with a point instancer, a subdivision cage, a
//! skinned mesh and OpenPBR materials; a tree that cooks alike from glTF and USD; MaterialX
//! documents and the nodes they may not use.

use crate::common::float_ktx2;
use crate::common::glb;
use crate::common::texels;

use std::path::{Path, PathBuf};

use crate::common::fresh;
use float_ktx2::float_ktx2;
use glb::Glb;
use orr_cook::{
    ArchiveSpec, AssetSpec, GltfSettings, LodMode, Manifest, MeshSettings, Source, TextureRules,
    UsdSettings, VariantSelection,
};
use orr_math::{DMat3, DMat4, DQuat, DVec3, DVec4, Quat};
use orr_pack::clip::Clip;
use orr_pack::material::{Material, slot};
use orr_pack::mesh::{MeshHeader, MeshInfo, PageView};
use orr_pack::model::ModelInfo;
use orr_pack::names::{Derived, MaterialBase, MaterialName, ModelName};
use orr_pack::skeleton::{SkeletonInfo, Trs};
use orr_pack::{Archive, AssetId, Class, Entry, Target};

fn cook_one(source: Source) -> orr_cook::Result<(Archive, orr_cook::CookReport)> {
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: "u".into(),
                source,
            }],
        )],
    };
    let mut cooked = orr_cook::cook(&manifest, &Default::default())?;
    let a = Archive::from_memory(cooked.memory.remove(0)).unwrap();
    for e in a.entries() {
        a.verify(e).unwrap();
    }
    Ok((a, cooked.report))
}

fn usd(path: &Path, settings: UsdSettings) -> orr_cook::Result<(Archive, orr_cook::CookReport)> {
    cook_one(Source::Usd {
        path: path.into(),
        settings,
    })
}

fn blob(a: &Archive, name: &str, i: usize) -> Vec<u8> {
    let e = a
        .find(AssetId::from_name(name))
        .unwrap_or_else(|| panic!("no entry {name}"));
    entry_blob(a, e, i)
}

fn entry_blob(a: &Archive, e: &Entry, i: usize) -> Vec<u8> {
    let b = &a.blobs(e)[i];
    let mut v = vec![0; b.raw_len as usize];
    a.read(b, &mut v).unwrap();
    v
}

fn material(a: &Archive, name: &str) -> Material {
    Material::from_bytes(&blob(a, name, 0)).unwrap()
}

/// Corner positions and uvs of one triangle.
type Triangle = ([[f32; 3]; 3], [[f32; 2]; 3]);

/// Every triangle of a mesh entry.
fn triangles(a: &Archive, name: &str) -> (MeshInfo, Vec<Triangle>) {
    triangles_of_set(a, name, 0)
}

/// [`triangles`] with the uvs of set `set`.
fn triangles_of_set(a: &Archive, name: &str, set: usize) -> (MeshInfo, Vec<Triangle>) {
    let info = MeshInfo::parse(&blob(a, name, 0)).unwrap();
    let mut out = Vec::new();
    for p in &info.pages {
        let mut page = vec![0; p.resident_len as usize];
        orr_pack::mesh::decode_page(&blob(a, name, p.blob as usize), &mut page).unwrap();
        let view = PageView::new(&page, &info.header).unwrap();
        for i in 0..view.cluster_count() {
            let c = view.cluster(i);
            for t in 0..u32::from(c.tri_count) {
                let tri = view.triangle(&c, t).map(u32::from);
                out.push((
                    tri.map(|v| view.position(&c, v)),
                    tri.map(|v| view.uv(&c, v, set)),
                ));
            }
        }
    }
    (info, out)
}

/// Triangle positions as bits, corners rotated so the smallest comes first, sorted.
fn triangle_set(a: &Archive, name: &str) -> Vec<[[u32; 3]; 3]> {
    let mut out: Vec<_> = triangles(a, name)
        .1
        .iter()
        .map(|(p, _)| {
            let b = p.map(|v| v.map(f32::to_bits));
            let r = (0..3).min_by_key(|&i| b[i]).unwrap();
            [b[r], b[(r + 1) % 3], b[(r + 2) % 3]]
        })
        .collect();
    out.sort_unstable();
    out
}

fn png(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let img = image::RgbaImage::from_fn(w, h, |x, y| image::Rgba(f(x, y)));
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png).unwrap();
    out.into_inner()
}

const STAGE: &str = r#"#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Z"
    metersPerUnit = 0.01
    startTimeCode = 0
    endTimeCode = 10
    timeCodesPerSecond = 10
)

def Xform "World"
{
    def Mesh "Cage" (
        variants = {
            string size = "small"
        }
        prepend variantSets = "size"
    )
    {
        uniform token subdivisionScheme = "catmullClark"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (
            interpolation = "vertex"
        )
        rel material:binding = </World/Looks/Bark>
        variantSet "size" = {
            "small" {
                point3f[] points = [(0, 0, 0), (100, 0, 0), (100, 100, 0), (0, 100, 0)]
            }
            "large" {
                point3f[] points = [(0, 0, 0), (200, 0, 0), (200, 200, 0), (0, 200, 0)]
            }
        }
    }

    def PointInstancer "Forest"
    {
        double3 xformOp:translate = (500, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel prototypes = [</World/Forest/Protos/Tree>]
        int[] protoIndices = [0, 0, 0]
        point3f[] positions = [(0, 0, 0), (100, 200, 0), (-300, 50, 0)]
        quath[] orientations = [(1, 0, 0, 0), (0.7071068, 0, 0, 0.7071068), (0.9238795, 0, 0.3826834, 0)]
        float3[] scales = [(1, 1, 1), (2, 2, 2), (1, 1, 1.5)]
        int64[] ids = [10, 11, 12]
        int64[] invisibleIds = [11]

        def Scope "Protos"
        {
            def Xform "Tree" (
                prepend payload = @tree.usda@</Tree>
            )
            {
            }
        }
    }

    def SkelRoot "Hero"
    {
        def Skeleton "Rig"
        {
            uniform token[] joints = ["Root", "Root/Arm"]
            uniform matrix4d[] bindTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 100, 1))]
            uniform matrix4d[] restTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 100, 1))]

            def SkelAnimation "Wave"
            {
                uniform token[] joints = ["Root/Arm"]
                float3[] translations.timeSamples = {
                    0: [(0, 0, 100)],
                    10: [(0, 0, 100)],
                }
                quatf[] rotations.timeSamples = {
                    0: [(1, 0, 0, 0)],
                    10: [(0.7071068, 0.7071068, 0, 0)],
                }
                half3[] scales.timeSamples = {
                    0: [(1, 1, 1)],
                    10: [(1, 1, 1)],
                }
            }
        }

        def Mesh "Body" (
            prepend apiSchemas = ["SkelBindingAPI"]
        )
        {
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 0, 0), (10, 0, 0), (0, 0, 200)]
            int[] primvars:skel:jointIndices = [0, 0, 1] (
                elementSize = 1
                interpolation = "vertex"
            )
            float[] primvars:skel:jointWeights = [1, 1, 1] (
                elementSize = 1
                interpolation = "vertex"
            )
            rel skel:skeleton = </World/Hero/Rig>
            rel material:binding = </World/Looks/Skin>
        }
    }

    def Scope "Looks"
    {
        def Material "Bark"
        {
            token outputs:mtlx:surface.connect = </World/Looks/Bark/Surface.outputs:out>

            def Shader "Surface"
            {
                uniform token info:id = "ND_open_pbr_surface_surfaceshader"
                color3f inputs:base_color.connect = </World/Looks/Bark/Graph.outputs:color>
                float inputs:specular_roughness = 0.7
                float inputs:thin_film_weight = 1
                float inputs:thin_film_thickness = 0.4
                token outputs:out
            }

            def NodeGraph "Graph"
            {
                color3f outputs:color.connect = </World/Looks/Bark/Graph/Image.outputs:out>

                def Shader "Image"
                {
                    uniform token info:id = "ND_image_color3"
                    asset inputs:file = @bark.png@ (
                        colorSpace = "srgb_texture"
                    )
                    string inputs:uaddressmode = "clamp"
                    float2 inputs:texcoord.connect = </World/Looks/Bark/Graph/Place.outputs:out>
                    color3f outputs:out
                }

                def Shader "Place"
                {
                    uniform token info:id = "ND_place2d_vector2"
                    float2 inputs:texcoord.connect = </World/Looks/Bark/Graph/St.outputs:out>
                    float2 inputs:scale = (2, 2)
                    float2 outputs:out
                }

                def Shader "St"
                {
                    uniform token info:id = "ND_geompropvalue_vector2"
                    string inputs:geomprop = "st"
                    float2 outputs:out
                }
            }
        }

        def Material "Skin"
        {
            token outputs:surface.connect = </World/Looks/Skin/Surface.outputs:surface>

            def Shader "Surface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.5, 0.25, 0.125)
                float inputs:roughness = 0.4
                token outputs:surface
            }
        }
    }
}
"#;

const TREE: &str = r#"#usda 1.0
(
    defaultPrim = "Tree"
)

def Xform "Tree"
{
    def Mesh "Trunk"
    {
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (10, 0, 0), (0, 0, 300)]
        normal3f[] normals = [(0, -1, 0), (0, -1, 0), (0, -1, 0)] (
            interpolation = "vertex"
        )
    }
}
"#;

/// The scene-space placements (translation, rotation, scale) of the fixture's instancer,
/// from the values openusd reads: `/World/Forest` at stage translation (500, 0, 0), its
/// visible instances' positions, orientations and scales.
fn openusd_placements(stage: &Path) -> Vec<(DVec3, DQuat, DVec3)> {
    use openusd::{gf, usd};
    let stage = usd::Stage::open(stage.to_str().unwrap()).unwrap();
    let prim = stage.prim("/World/Forest").unwrap();
    let get = |name: &str| prim.attribute(name);
    let positions: Vec<gf::Vec3f> = get("positions").get().unwrap().unwrap();
    let orientations: Vec<gf::Quath> = get("orientations").get().unwrap().unwrap();
    let scales: Vec<gf::Vec3f> = get("scales").get().unwrap().unwrap();
    let ids: Vec<i64> = get("ids").get().unwrap().unwrap();
    let invisible: Vec<i64> = get("invisibleIds").get().unwrap().unwrap();
    let r = stage_to_scene();
    // Rotations conjugated by the axis change; the unit scale cancels.
    let axis = DQuat::from_mat4(&DMat4::from_cols(
        DVec4::X,
        DVec4::NEG_Z,
        DVec4::Y,
        DVec4::W,
    ));
    (0..positions.len())
        .filter(|&i| !invisible.contains(&ids[i]))
        .map(|i| {
            let p = positions[i];
            let t = r.transform_point3(
                DVec3::new(500.0, 0.0, 0.0) + DVec3::new(p.x.into(), p.y.into(), p.z.into()),
            );
            let o = orientations[i];
            let q = DQuat::from_xyzw(o.x.to_f64(), o.y.to_f64(), o.z.to_f64(), o.w.to_f64())
                .normalize();
            let s = scales[i];
            let s = DVec3::new(s.x.into(), s.z.into(), s.y.into());
            (t, axis * q * axis.inverse(), s)
        })
        .collect()
}

/// Scene space from the fixture stage's space: Z up to Y up, centimeters to meters.
fn stage_to_scene() -> DMat4 {
    DMat4::from_scale(DVec3::splat(0.01))
        * DMat4::from_cols(DVec4::X, DVec4::NEG_Z, DVec4::Y, DVec4::W)
}

#[test]
fn composed_stage_cooks_instancer_cage_skin_and_openpbr() {
    let d = fresh("usd-stage");
    std::fs::write(d.join("stage.usda"), STAGE).unwrap();
    std::fs::write(d.join("tree.usda"), TREE).unwrap();
    std::fs::write(
        d.join("bark.png"),
        png(8, 8, |x, y| [(x * 32) as u8, (y * 32) as u8, 128, 255]),
    )
    .unwrap();
    let settings = UsdSettings {
        variants: vec![VariantSelection {
            prim: "/World/Cage".into(),
            set: "size".into(),
            selection: "large".into(),
        }],
        ..UsdSettings::default()
    };
    let (a, report) = usd(&d.join("stage.usda"), settings).unwrap();

    // The payload and the texture are inputs of the source.
    let inputs = &report.assets[0].inputs;
    for f in ["stage.usda", "tree.usda", "bark.png"] {
        assert!(
            inputs.iter().any(|p| p.ends_with(f)),
            "{f} is not among {inputs:?}"
        );
    }

    // The cage cooks as its hull, at the selected variant's size, in meters and Y up, with v
    // flipped to a top-left origin.
    let (info, tris) = triangles(&a, "u/mesh");
    assert_eq!(tris.len(), 2);
    assert_eq!(info.header.bounds.min, [0.0, 0.0, -2.0]);
    assert_eq!(info.header.bounds.max, [2.0, 0.0, 0.0]);
    let mut uvs: Vec<[u32; 2]> = tris
        .iter()
        .flat_map(|t| t.1)
        .map(|uv| uv.map(|x| (x * 1000.0).round() as u32))
        .collect();
    uvs.sort_unstable();
    uvs.dedup();
    assert_eq!(uvs, [[0, 0], [0, 1000], [1000, 0], [1000, 1000]]);
    let bark = material(
        &a,
        &MaterialName::new(MaterialBase::Path("/World/Looks/Bark".into())).entry("u"),
    );
    // The place2d scale halves st about the bottom-left origin, which is v = 1 here.
    assert_eq!(
        bark.uv_transforms[slot::BASE_COLOR],
        [-0.5, 0.0, 0.0, 0.0, -0.5, 0.5]
    );
    assert_eq!(bark.specular_roughness, 0.7);
    assert_eq!(bark.base_color, [1.0; 3]);
    assert!((bark.thin_film_thickness - 400.0).abs() < 1e-3);
    let bound = bark.textures[slot::BASE_COLOR].texture;
    assert_eq!(
        bound,
        AssetId::from_name(
            &MaterialName::new(MaterialBase::Path("/World/Looks/Bark".into()))
                .texture("u", "base_color")
        )
    );
    let model = ModelInfo::parse(&blob(&a, "u", 0)).unwrap();
    assert_eq!(
        model.materials,
        [AssetId::from_name(
            &MaterialName::new(MaterialBase::Path("/World/Looks/Bark".into())).entry("u")
        )]
    );

    // The prototype is a model of its own; the visible instances are its placements.
    let (tree, _) = triangles(&a, &ModelName::source("Tree").mesh("u"));
    let close = |a: [f32; 3], b: [f32; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-3);
    assert!(
        close(tree.header.bounds.max, [0.1, 3.0, 0.0]),
        "{:?}",
        tree.header.bounds
    );
    let want = openusd_placements(&d.join("stage.usda"));
    let tree = AssetId::from_name(&ModelName::source("Tree").entry("u"));
    let whole = AssetId::from_name(&ModelName::WHOLE.entry("u"));
    let mut placed = Vec::new();
    let mut stage = Vec::new();
    for e in a
        .entries()
        .iter()
        .filter(|e| e.class == Class::InstancePage as u16)
    {
        assert!(a.name(e).starts_with("u/instances/"));
        let (head, bytes) = (entry_blob(&a, e, 0), entry_blob(&a, e, 1));
        let info = orr_pack::instance::InstancePageInfo::parse(&head).unwrap();
        let h = info.header;
        let half_step = DVec3::from(h.step.map(|s| f64::from(s) / 2.0));
        let (cell, records) = orr_pack::instance::decode(&head, &bytes).unwrap();
        for (proto, m) in records {
            let p = m.translation.as_dvec3() + DVec3::from(cell.map(f64::from)) * 256.0;
            let model = info.prototypes[usize::from(proto)].model;
            if model == whole {
                stage.push((p, m.matrix3));
                continue;
            }
            assert_eq!(model, tree);
            let axes = [0, 1, 2].map(|c| m.matrix3.col(c).as_dvec3());
            placed.push((p, axes, half_step));
        }
    }
    // What no instancer places stands once where the stage puts it, at the origin.
    assert_eq!(stage, [(DVec3::ZERO, orr_math::Mat3::IDENTITY)]);
    assert_eq!(placed.len(), 2, "the invisible id is dropped");
    assert_eq!(want.len(), 2);
    for (t, q, s) in want {
        let (p, axes, half_step) = placed
            .iter()
            .min_by(|a, b| a.0.distance(t).total_cmp(&b.0.distance(t)))
            .unwrap();
        let slack = DVec3::splat(1e-6);
        assert!(
            ((*p - t).abs() - *half_step - slack).max_element() <= 0.0,
            "{p} {t}"
        );
        let got = DQuat::from_mat3(&DMat3::from_cols(
            axes[0].normalize(),
            axes[1].normalize(),
            axes[2].normalize(),
        ));
        // The instance encoder's bound: smallest-three codes of 10 bits per component.
        assert!(got.angle_between(q).to_degrees() <= 0.17, "{got} {q}");
        for (axis, want) in axes.iter().zip(s.to_array()) {
            assert!((axis.length() / want - 1.0).abs() < 0.002, "{axis} {s}");
        }
    }

    // The skinned mesh is its SkelRoot's model, in bind space, with the skeleton and clip.
    let hero = ModelInfo::parse(&blob(&a, &ModelName::source("Hero").entry("u"), 0)).unwrap();
    assert_eq!(
        hero.header.skeleton,
        AssetId::from_name(&ModelName::source("Hero").skeleton("u"))
    );
    let (_, body) = triangles(&a, &ModelName::source("Hero").mesh("u"));
    let mut corners: Vec<[i32; 3]> = body
        .iter()
        .flat_map(|t| t.0)
        .map(|p| p.map(|x| (x * 1000.0).round() as i32))
        .collect();
    corners.sort_unstable();
    assert_eq!(corners, [[0, 0, 0], [0, 2000, 0], [100, 0, 0]]);
    let skin = material(
        &a,
        &MaterialName::new(MaterialBase::Path("/World/Looks/Skin".into())).entry("u"),
    );
    assert_eq!(skin.base_color, rec2020([0.5, 0.25, 0.125]));
    assert_eq!(skin.specular_roughness, 0.4);
    let skeleton =
        SkeletonInfo::parse(&blob(&a, &ModelName::source("Hero").skeleton("u"), 0)).unwrap();
    assert_eq!(skeleton.names, ["Root", "Arm"]);
    let clip = Clip::parse(
        &blob(&a, &ModelName::source("Hero").clip("u", "Wave"), 0),
        &blob(&a, &ModelName::source("Hero").clip("u", "Wave"), 1),
    )
    .unwrap();
    assert!((clip.header.duration - 1.0).abs() < 1e-6);
    let mut pose = vec![Trs::IDENTITY; 2];
    clip.sample(1.0, &mut pose);
    // The arm turns 90 degrees about stage x, which is scene x, and sits 1 m up scene y.
    let q = Quat::from_array(pose[1].rotation);
    let want = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    assert!(q.angle_between(want).to_degrees() < 0.1, "{q}");
    assert!(
        close(pose[1].translation, [0.0, 0.0, 100.0]),
        "{:?}",
        pose[1].translation
    );
    let mut model = vec![orr_math::Affine3::IDENTITY; 2];
    skeleton.model_pose(&pose, &mut model);
    let root = orr_math::Mat4::from(model[0])
        .to_scale_rotation_translation()
        .1;
    assert!(
        root.angle_between(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
            .to_degrees()
            < 0.1
    );
}

/// A prototype at the stage root has no parent to frame it, and scene space is that frame:
/// the stage's units and axes must enter once. Z up in centimeters shows them.
#[test]
fn a_prototype_at_the_stage_root_lands_where_the_stage_says() {
    use orr_math::{IVec3, Mat4, Vec3};
    let d = fresh("usd-root-prototype");
    let path = d.join("stage.usda");
    std::fs::write(
        &path,
        r#"#usda 1.0
(
    metersPerUnit = 0.01
    upAxis = "Z"
)

def Mesh "Proto"
{
    double3 xformOp:translate = (100, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (100, 0, 0), (0, 100, 0)]
    uniform token subdivisionScheme = "none"
}

def Xform "World"
{
    double3 xformOp:translate = (0, 200, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def PointInstancer "Copies"
    {
        rel prototypes = [</Proto>]
        int[] protoIndices = [0]
        point3f[] positions = [(0, 0, 300)]
    }
}
"#,
    )
    .unwrap();
    let (a, _) = usd(&path, UsdSettings::default()).unwrap();
    let proto = AssetId::from_name(&ModelName::source("Proto").entry("u"));
    let mut copies = Vec::new();
    for page in a
        .entries()
        .iter()
        .filter(|e| e.class == Class::InstancePage as u16)
    {
        let (head, body) = (entry_blob(&a, page, 0), entry_blob(&a, page, 1));
        let info = orr_pack::instance::InstancePageInfo::parse(&head).unwrap();
        let (cell, records) = orr_pack::instance::decode(&head, &body).unwrap();
        for (p, mut m) in records {
            if info.prototypes[usize::from(p)].model == proto {
                m.translation += IVec3::from(cell).as_vec3() * 256.0;
                copies.push(m);
            }
        }
    }
    let [placed] = copies[..] else {
        panic!("{copies:?}");
    };
    let placed = Mat4::from(placed);
    let corners = triangles(&a, &ModelName::source("Proto").mesh("u")).1[0].0;
    for p in [Vec3::ZERO, Vec3::X * 100.0, Vec3::Y * 100.0] {
        // Stage offsets of the mesh, the instancer's parent and the copy; then meters, Y up.
        let s = (p + Vec3::new(100.0, 200.0, 300.0)) / 100.0;
        let want = Vec3::new(s.x, s.z, -s.y);
        assert!(
            corners
                .iter()
                .any(|&c| placed.transform_point3(c.into()).abs_diff_eq(want, 1e-3)),
            "{want} not reached"
        );
    }
}

const BIND_IDENTITY: &str = "((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))";
const BIND_FLAT: &str = "((2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 0, 0), (0, 0, 0, 1))";
const BIND_ARM: &str = "((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 0, 1))";

/// Joints `Root` and `Root/Arm`, with `Root` animated; `rest` is the `restTransforms` line.
fn rig(binds: [&str; 2], rest: &str) -> String {
    let [root, arm] = binds;
    format!(
        r#"uniform token[] joints = ["Root", "Root/Arm"]
        uniform matrix4d[] bindTransforms = [{root}, {arm}]
        {rest}

        def SkelAnimation "Slide"
        {{
            uniform token[] joints = ["Root"]
            float3[] translations.timeSamples = {{
                0: [(0, 0, 0)],
                10: [(1, 0, 0)],
            }}
            quatf[] rotations = [(1, 0, 0, 0)]
            half3[] scales = [(1, 1, 1)]
        }}"#
    )
}

const SECOND_JOINT: &str = "[1, 1, 1]";

/// Cooks a triangle whose points take joint indices `indices`, weighted 1: `xform` holds the
/// `SkelRoot`'s transform attributes, `skeleton` the skeleton's and `mesh` more of the mesh's.
fn bound_triangle(
    name: &str,
    xform: &str,
    skeleton: &str,
    indices: &str,
    mesh: &str,
) -> orr_cook::Result<(Archive, orr_cook::CookReport)> {
    let path = fresh(name).join("stage.usda");
    std::fs::write(
        &path,
        format!(
            r#"#usda 1.0
(
    metersPerUnit = 1
    timeCodesPerSecond = 10
    upAxis = "Y"
)

def SkelRoot "Hero"
{{
    {xform}

    def Skeleton "Rig"
    {{
        {skeleton}
    }}

    def Mesh "Body" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {{
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 1)]
        int[] primvars:skel:jointIndices = {indices} (
            elementSize = 1
            interpolation = "vertex"
        )
        float[] primvars:skel:jointWeights = [1, 1, 1] (
            elementSize = 1
            interpolation = "vertex"
        )
        rel skel:skeleton = </Hero/Rig>
        {mesh}
    }}
}}
"#
        ),
    )
    .unwrap();
    usd(&path, UsdSettings::default())
}

/// Skinned points land where UsdSkel puts them, `world * joint * inverse bind * point`, with
/// the pseudo-inverse of a bind that has no inverse, and a skeleton world transform that no
/// joint could hold.
#[test]
fn bound_vertices_land_where_the_stage_puts_them() {
    use orr_math::{Affine3, Mat3, Mat4, Vec3};
    let rest =
        |root: &str, arm: &str| format!("uniform matrix4d[] restTransforms = [{root}, {arm}]");
    let authored = rest(BIND_IDENTITY, BIND_ARM);
    let landed = "((2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 0, 0), (1, 0, 0, 1))";
    let sheared = "((1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 0, 0), (0, 0, 0, 1))";
    let turned = "((0.70710678, 0.70710678, 0, 0), (-0.70710678, 0.70710678, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))";
    let turned_arm = "((0.70710678, 0.70710678, 0, 0), (-0.70710678, 0.70710678, 0, 0), (0, 0, 1, 0), (-0.70710678, 0.70710678, 0, 1))";
    let scale = |x, y, z| Mat4::from_scale(Vec3::new(x, y, z));
    let up = Mat4::from_translation(Vec3::Y);
    let half = scale(0.5, 0.5, 0.0);
    let moved = r#"double3 xformOp:translate = (0, 0, 3)
    uniform token[] xformOpOrder = ["xformOp:translate"]"#;
    let squashed = r#"double3 xformOp:scale = (2, 2, 0)
    uniform token[] xformOpOrder = ["xformOp:scale"]"#;
    let stretched = r#"double3 xformOp:scale = (1, 2, 3)
    uniform token[] xformOpOrder = ["xformOp:scale"]"#;
    let third = Vec3::splat(1.0 / 3.0);
    let sheared_inverse = Mat4::from_mat3(Mat3::from_cols(
        third * Vec3::new(2.0, -1.0, 1.0),
        third * Vec3::new(-1.0, 2.0, 1.0),
        Vec3::ZERO,
    ));
    for (name, binds, rest, xform, want) in [
        (
            "usd-bind-landed",
            [BIND_IDENTITY, landed],
            rest(BIND_IDENTITY, landed),
            "",
            scale(1.0, 1.0, 0.0),
        ),
        (
            "usd-bind-arm",
            [BIND_IDENTITY, BIND_FLAT],
            authored.clone(),
            "",
            up * half,
        ),
        (
            "usd-bind-parent",
            [BIND_FLAT, BIND_ARM],
            String::new(),
            "",
            scale(1.0, 1.0, 0.0),
        ),
        (
            "usd-bind-sheared",
            [BIND_IDENTITY, sheared],
            rest(BIND_IDENTITY, BIND_IDENTITY),
            "",
            sheared_inverse,
        ),
        (
            "usd-bind-moved",
            [BIND_IDENTITY, BIND_FLAT],
            authored.clone(),
            moved,
            Mat4::from_translation(Vec3::Z * 3.0) * up * half,
        ),
        (
            "usd-bind-squashed",
            [BIND_IDENTITY, BIND_ARM],
            authored,
            squashed,
            scale(2.0, 2.0, 0.0),
        ),
        (
            "usd-bind-stretched",
            [turned, turned_arm],
            rest(turned, BIND_ARM),
            stretched,
            scale(1.0, 2.0, 3.0),
        ),
    ] {
        let (a, _) = bound_triangle(name, xform, &rig(binds, &rest), SECOND_JOINT, "").unwrap();
        // One second of linear motion needs nothing past the starting rate.
        let slide = Clip::parse(
            &blob(&a, &ModelName::source("Hero").clip("u", "Slide"), 0),
            &blob(&a, &ModelName::source("Hero").clip("u", "Slide"), 1),
        )
        .unwrap();
        assert_eq!(slide.header.frame_count, 31, "{name}");
        let sk =
            SkeletonInfo::parse(&blob(&a, &ModelName::source("Hero").skeleton("u"), 0)).unwrap();
        let (mut model, mut palette) = (vec![Affine3::IDENTITY; 2], vec![Affine3::IDENTITY; 2]);
        sk.model_pose(&sk.rest, &mut model);
        sk.palette(&model, &mut palette);
        // The mesh and its palettes stand in the skeleton's space, at its origin.
        let posed = triangles(&a, &ModelName::source("Hero").mesh("u")).1[0]
            .0
            .map(|p| palette[1].transform_point3(p.into()) + sk.origin.as_vec3());
        for p in [Vec3::ZERO, Vec3::X, Vec3::new(0.0, 1.0, 1.0)] {
            let w = want.transform_point3(p);
            assert!(
                posed.iter().any(|g| g.abs_diff_eq(w, 1e-3)),
                "{name}: {w} not among {posed:?}"
            );
        }
    }
}

/// A joint's parent is its nearest listed ancestor, an animated scale of zero leaves the
/// authored rotation in place, and an authored mirror stays on its axis.
#[test]
fn a_clip_keeps_a_zero_scale_keys_rotation_on_a_joint_past_a_gap() {
    use orr_math::Vec3;
    let skeleton = format!(
        r#"uniform token[] joints = ["Root", "Root/Gap/Arm"]
        uniform matrix4d[] bindTransforms = [{BIND_IDENTITY}, {BIND_ARM}]
        uniform matrix4d[] restTransforms = [{BIND_IDENTITY}, ((-1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 0, 1))]

        def SkelAnimation "Vanish"
        {{
            uniform token[] joints = ["Root/Gap/Arm"]
            float3[] translations = [(0, 1, 0)]
            quatf[] rotations.timeSamples = {{
                0: [(0.7071068, 0.7071068, 0, 0)],
                10: [(0.7071068, 0.7071068, 0, 0)],
            }}
            float3[] scales.timeSamples = {{
                0: [(-1, 1, 1)],
                10: [(0, 0, 0)],
            }}
        }}"#
    );
    let (a, _) = bound_triangle("usd-zero-scale", "", &skeleton, SECOND_JOINT, "").unwrap();
    let sk = SkeletonInfo::parse(&blob(&a, &ModelName::source("Hero").skeleton("u"), 0)).unwrap();
    assert_eq!(sk.parents[1], 0);
    assert_eq!(sk.rest[1].scale, [-1.0, 1.0, 1.0]);
    let clip = Clip::parse(
        &blob(&a, &ModelName::source("Hero").clip("u", "Vanish"), 0),
        &blob(&a, &ModelName::source("Hero").clip("u", "Vanish"), 1),
    )
    .unwrap();
    let want = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let mut pose = vec![Trs::IDENTITY; 2];
    for (t, scale) in [(0.0, [-1.0, 1.0, 1.0]), (1.0, [0.0; 3])] {
        clip.sample(t, &mut pose);
        let q = Quat::from_array(pose[1].rotation);
        assert!(q.angle_between(want).to_degrees() < 0.1, "{t}: {q}");
        assert!(
            Vec3::from(pose[1].scale).abs_diff_eq(scale.into(), 1e-5),
            "{t}: {:?}",
            pose[1].scale
        );
    }
}

/// OpenUSD fails a skin on a joint index outside the skeleton, and reads a
/// `geomBindTransform` that is not a matrix as unset. An xform op of the wrong size and a
/// skeleton with no finite world transform fail.
#[test]
fn bad_skin_attributes_read_as_openusd_reads_them() {
    use orr_math::Vec3;
    let skeleton = rig([BIND_IDENTITY, BIND_ARM], "");
    let e = bound_triangle("usd-negative-joint", "", &skeleton, "[-1, 1, 1]", "")
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("joint index -1"), "{e}");
    for attribute in [
        "double[] primvars:skel:geomBindTransform = [1, 2, 3]",
        "token primvars:skel:geomBindTransform = \"none\"",
    ] {
        let (a, _) =
            bound_triangle("usd-typed-bind", "", &skeleton, SECOND_JOINT, attribute).unwrap();
        let corners = triangles(&a, &ModelName::source("Hero").mesh("u")).1[0].0;
        assert!(
            corners
                .iter()
                .any(|&c| Vec3::from(c).abs_diff_eq(Vec3::X, 1e-3))
        );
    }
    for (xform, want) in [
        (
            r#"double xformOp:translate = 1
    uniform token[] xformOpOrder = ["xformOp:translate"]"#,
            "xform op translate",
        ),
        (
            r#"double3 xformOp:scale = (0, 1, 1)
    uniform token[] xformOpOrder = ["!invert!xformOp:scale"]"#,
            "not finite",
        ),
    ] {
        let e = bound_triangle("usd-bad-xform", xform, &skeleton, SECOND_JOINT, "")
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains(want), "{e}");
    }
}

/// A rigged stage of `joints` joints in a chain, each a meter above its parent: mesh `Body`'s
/// triangles take joint indices `body` per point (weights `weights`), `Leaf` binds the last
/// joint rigidly with constant interpolation, and `Base` binds no skeleton.
fn rigid_tree(name: &str, joints: usize, body: &str, weights: &str) -> PathBuf {
    let path = fresh(name).join("stage.usda");
    let names: Vec<String> = (0..joints)
        .map(|j| {
            (0..=j)
                .map(|k| format!("J{k}"))
                .collect::<Vec<_>>()
                .join("/")
        })
        .collect();
    let quoted: Vec<String> = names.iter().map(|n| format!("\"{n}\"")).collect();
    let binds: Vec<String> = (0..joints)
        .map(|j| format!("((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, {j}, 0, 1))"))
        .collect();
    let last = &names[joints - 1];
    let top = joints - 1;
    std::fs::write(
        &path,
        format!(
            r#"#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)

def SkelRoot "Tree" (
    prepend apiSchemas = ["SkelBindingAPI"]
)
{{
    rel skel:skeleton = </Tree/Rig>

    def Skeleton "Rig"
    {{
        uniform token[] joints = [{joints}]
        uniform matrix4d[] bindTransforms = [{binds}]
    }}

    def Mesh "Body" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {{
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [3, 3]
        int[] faceVertexIndices = [0, 1, 2, 3, 4, 5]
        point3f[] points = [(0, 1, 0), (1, 1, 0), (0, 1, 1), (0, 2, 0), (1, 2, 0), (0, 2, 1)]
        int[] primvars:skel:jointIndices = {body} (
            elementSize = 2
            interpolation = "vertex"
        )
        float[] primvars:skel:jointWeights = {weights} (
            elementSize = 2
            interpolation = "vertex"
        )
    }}

    def Mesh "Leaf" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {{
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, {top}, 0), (0, {top}, 1), (1, {top}, 1)]
        uniform token[] skel:joints = ["{last}"]
        int[] primvars:skel:jointIndices = [0] (
            elementSize = 1
            interpolation = "constant"
        )
        float[] primvars:skel:jointWeights = [1] (
            elementSize = 1
            interpolation = "constant"
        )
    }}

    def Mesh "Base"
    {{
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (-1, 0, 0), (0, 0, -1)]
    }}
}}
"#,
            joints = quoted.join(", "),
            binds = binds.join(", "),
        ),
    )
    .unwrap();
    path
}

/// Per mesh cluster of mesh `name`, its part and its triangles.
fn mesh_clusters(a: &Archive, name: &str) -> Vec<(u16, u32)> {
    let info = MeshInfo::parse(&blob(a, name, 0)).unwrap();
    let mut out = Vec::new();
    for p in &info.pages {
        let mut page = vec![0; p.resident_len as usize];
        orr_pack::mesh::decode_page(&blob(a, name, p.blob as usize), &mut page).unwrap();
        let view = PageView::new(&page, &info.header).unwrap();
        out.extend((0..view.cluster_count()).map(|i| {
            let c = view.cluster(i);
            (c.part, u32::from(c.tri_count))
        }));
    }
    out
}

/// The triangles of each of the first `parts` parts of mesh `name`, over its levels.
fn part_triangles(a: &Archive, name: &str, parts: usize) -> Vec<u32> {
    let mut out = vec![0; parts];
    for (part, tris) in mesh_clusters(a, name) {
        out[usize::from(part)] += tris;
    }
    out
}

/// With `parts_from_skin`, a `SkelRoot` whose points each follow one joint cooks as rigid
/// parts, one per skeleton joint after a still joint 0, pivoted at the joints' bind positions;
/// a point's second influence of weight 0 counts for nothing, and a constant binding puts the
/// whole mesh on its joint. A skeleton past the 256 joints a skin can name cooks, and a point
/// that blends two joints fails.
#[test]
fn rigidly_bound_skel_roots_cook_as_rigid_parts() {
    use orr_pack::mesh::MeshHeader;
    use orr_pack::skeleton::NO_PARENT;
    let settings = UsdSettings {
        parts_from_skin: true,
        ..Default::default()
    };
    let one = "[1, 0, 1, 2, 1, 0, 2, 1, 2, 1, 2, 0]";
    let weights = "[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]";
    let path = rigid_tree("usd-rigid-skin", 3, one, weights);
    let (a, _) = usd(&path, settings.clone()).unwrap();
    let mesh = ModelName::source("Tree").mesh("u");
    let info = MeshInfo::parse(&blob(&a, &mesh, 0)).unwrap();
    assert_eq!(info.header.attributes & MeshHeader::SKIN, 0);
    let parts: Vec<_> = info.parts.iter().map(|p| (p.pivot, p.joint)).collect();
    assert_eq!(
        parts,
        [
            ([0.0; 3], 0),
            ([0.0; 3], 1),
            ([0.0, 1.0, 0.0], 2),
            ([0.0, 2.0, 0.0], 3)
        ]
    );
    // Body's two triangles on J1 and J2, Leaf on J2; Base binds nothing, so it cooks with the
    // rest of the stage.
    assert_eq!(part_triangles(&a, &mesh, 4), [0, 0, 1, 2]);
    let model = ModelInfo::parse(&blob(&a, &ModelName::source("Tree").entry("u"), 0)).unwrap();
    let skeleton_name = ModelName::source("Tree").skeleton("u");
    assert_eq!(model.header.skeleton, AssetId::from_name(&skeleton_name));
    let skeleton = SkeletonInfo::parse(&blob(&a, &skeleton_name, 0)).unwrap();
    assert_eq!(skeleton.names, ["", "J0", "J1", "J2"]);
    assert_eq!(skeleton.parents, [NO_PARENT, NO_PARENT, 1, 2]);

    // A chain of 300 joints, its last joint's part 300.
    let path = rigid_tree("usd-rigid-skin-many", 300, one, weights);
    let (a, _) = usd(&path, settings.clone()).unwrap();
    let info = MeshInfo::parse(&blob(&a, &mesh, 0)).unwrap();
    assert_eq!(info.parts.len(), 301);
    assert_eq!(info.parts[300].pivot, [0.0, 299.0, 0.0]);
    assert_eq!(part_triangles(&a, &mesh, 301)[300], 1);

    let blended = "[1, 0, 1, 2, 1, 0, 2, 1, 2, 1, 2, 0]";
    let path = rigid_tree(
        "usd-rigid-skin-blend",
        3,
        blended,
        "[1, 0, 1, 0, 0.5, 0.5, 1, 0, 1, 0, 1, 0]",
    );
    let e = usd(&path, settings).err().unwrap().to_string();
    assert!(e.contains("point 2 follows more than one joint"), "{e}");
}

/// A tree laid out as Unreal's skeletal Nanite assemblies are: a `NaniteAssemblyRootAPI` root
/// holding the wood's `SkelRoot` and a leaf instancer that binds each instance to a joint with
/// `NaniteAssemblySkelBindingAPI`, its prototype a `SkelRoot` of one joint, bound rigidly.
fn assembly_tree(name: &str, names: &str, bind: &str, size: usize, weights: &str) -> PathBuf {
    let path = fresh(name).join("stage.usda");
    std::fs::write(
        &path,
        format!(
            r#"#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "Oak" (
    prepend apiSchemas = ["NaniteAssemblyRootAPI"]
)
{{
    uniform token unreal:naniteAssembly:meshType = "skeletalMesh"
    rel unreal:naniteAssembly:skeleton = </Oak/Wood/Rig>

    def SkelRoot "Wood" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {{
        rel skel:skeleton = </Oak/Wood/Rig>

        def Skeleton "Rig"
        {{
            uniform token[] joints = ["Trunk", "Trunk/Branch"]
            uniform token[] jointNames = {names}
            uniform matrix4d[] bindTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 0, 1))]
        }}

        def Mesh "Bark" (
            prepend apiSchemas = ["SkelBindingAPI"]
        )
        {{
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
            int[] primvars:skel:jointIndices = [0] (
                elementSize = 1
                interpolation = "constant"
            )
            float[] primvars:skel:jointWeights = [1] (
                elementSize = 1
                interpolation = "constant"
            )
        }}
    }}

    def PointInstancer "Leaves" (
        prepend apiSchemas = ["NaniteAssemblySkelBindingAPI"]
    )
    {{
        double3 xformOp:translate = (0, 0, 2)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel prototypes = [</Oak/Leaves/Protos/Leaf>]
        int[] protoIndices = [0, 0, 0]
        point3f[] positions = [(0, 1, 0), (0, 2, 0), (0, 30, 0)]
        int64[] invisibleIds = [2]
        uniform token[] primvars:unreal:naniteAssembly:bindJoints = {bind} (
            elementSize = {size}
            interpolation = "varying"
        )
        float[] primvars:unreal:naniteAssembly:bindJointWeights = {weights} (
            elementSize = {size}
            interpolation = "varying"
        )

        def Scope "Protos"
        {{
            def SkelRoot "Leaf" (
                prepend apiSchemas = ["SkelBindingAPI"]
            )
            {{
                double3 xformOp:translate = (1, 0, 0)
                uniform token[] xformOpOrder = ["xformOp:translate"]
                rel skel:skeleton = </Oak/Leaves/Protos/Leaf/Rig>

                def Skeleton "Rig"
                {{
                    uniform token[] joints = ["Root"]
                    uniform matrix4d[] bindTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 1))]
                }}

                def Mesh "Blade" (
                    prepend apiSchemas = ["SkelBindingAPI"]
                )
                {{
                    int[] primvars:skel:jointIndices = [0] (
                        elementSize = 1
                        interpolation = "constant"
                    )
                    float[] primvars:skel:jointWeights = [1] (
                        elementSize = 1
                        interpolation = "constant"
                    )
                    uniform token subdivisionScheme = "none"
                    int[] faceVertexCounts = [3, 3]
                    int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
                    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
                }}
            }}
        }}
    }}
}}
"#
        ),
    )
    .unwrap();
    path
}

/// With `parts_from_skin`, the instances of a leaf instancer that binds each to a joint of its
/// Nanite assembly's skeleton join the wood's model as rigid parts on those joints, at their
/// instance transforms with their prototype's own: a joint is named from `jointNames`, else by
/// its path, and an instance `invisibleIds` hides cooks nowhere. An unknown joint, a name two
/// joints share, or an instance that blends two joints fails.
#[test]
fn joint_bound_instances_join_their_assembly_as_rigid_parts() {
    let settings = UsdSettings {
        parts_from_skin: true,
        ..Default::default()
    };
    let names = r#"["trunk", "branch"]"#;
    let path = assembly_tree(
        "usd-assembly",
        names,
        r#"["branch", "Trunk", "branch"]"#,
        1,
        "[1, 1, 1]",
    );
    let (a, _) = usd(&path, settings.clone()).unwrap();
    let mesh = ModelName::source("Wood").mesh("u");
    let info = MeshInfo::parse(&blob(&a, &mesh, 0)).unwrap();
    let parts: Vec<_> = info.parts.iter().map(|p| (p.pivot, p.joint)).collect();
    assert_eq!(parts, [([0.0; 3], 0), ([0.0; 3], 1), ([0.0, 1.0, 0.0], 2)]);
    // Bark on the trunk. The leaves are one shape mesh of the leaf's triangles in its
    // prototype's space, and an element per leaf on its joint places it: the first on the
    // branch by name, the second a meter higher on the trunk by path. A level past the one
    // cooked holds the bark and both leaves merged into the body, at its error, for copies whose
    // elements find no room in the PTLAS.
    assert_eq!(part_triangles(&a, &mesh, 3), [5, 1, 0]);
    assert_eq!((info.levels.len(), info.header.merge_level), (2, 1));
    assert_eq!(info.levels[1].error, info.levels[0].error);
    assert_eq!(info.shapes.len(), 1);
    let shape = a
        .entries()
        .iter()
        .find(|e| e.id == info.shapes[0].mesh)
        .expect("the shape mesh is in the pack");
    let shape = a.name(shape).to_owned();
    let shape_info = MeshInfo::parse(&blob(&a, &shape, 0)).unwrap();
    assert_ne!(shape_info.header.attributes & MeshHeader::SHAPE, 0);
    assert_eq!(shape_info.levels.len(), 1);
    assert_eq!(info.shape_sections.len(), shape_info.sections.len());
    let clusters = mesh_clusters(&a, &shape);
    assert_eq!(clusters.iter().map(|&(_, t)| t).sum::<u32>(), 2);
    let placed: Vec<_> = info
        .elements
        .iter()
        .map(|e| (e.shape, e.part, e.scale, e.placement.rows))
        .collect();
    let [(0, 2, 1.0, first), (0, 1, 1.0, second)] = placed[..] else {
        panic!("{placed:?}");
    };
    for r in 0..3 {
        assert_eq!(first[r][..3], second[r][..3], "{placed:?}");
        let up = if r == 1 { 1.0 } else { 0.0 };
        assert_eq!(second[r][3] - first[r][3], up, "{placed:?}");
    }
    let bound = |a: &Archive, mesh: &str| {
        let info = MeshInfo::parse(&blob(a, mesh, 0)).unwrap();
        let parts: Vec<u32> = info.elements.iter().map(|e| e.part).collect();
        (part_triangles(a, mesh, 3), parts)
    };
    // The leaves stand at the instancer's (0, 0, 2), each instance's height and the
    // prototype's (1, 0, 0); the hidden one at height 30 is not there.
    assert_eq!(info.header.bounds.min, [0.0, 0.0, 0.0]);
    assert_eq!(info.header.bounds.max, [2.0, 3.0, 3.0]);
    // The instancer places no copies of its own.
    let leaf = AssetId::from_name(&ModelName::source("Leaf").mesh("u"));
    assert!(
        a.entries().iter().all(|e| e.id != leaf),
        "the prototype cooked"
    );

    // A leaf whose every point holds the same influence, per point, skins as the constant
    // binding of it; points that differ are not rigid.
    let text = std::fs::read_to_string(&path).unwrap();
    let constant = r#"int[] primvars:skel:jointIndices = [0] (
                        elementSize = 1
                        interpolation = "constant"
                    )
                    float[] primvars:skel:jointWeights = [1] (
                        elementSize = 1
                        interpolation = "constant"
                    )"#;
    assert!(text.contains(constant));
    let per_point = |weights: &str| {
        constant
            .replace("[0]", "[0, 0, 0, 0]")
            .replace("[1]", weights)
            .replace("\"constant\"", "\"vertex\"")
    };
    let path = fresh("usd-assembly-per-point").join("stage.usda");
    std::fs::write(&path, text.replace(constant, &per_point("[1, 1, 1, 1]"))).unwrap();
    let (b, _) = usd(&path, settings.clone()).unwrap();
    assert_eq!(blob(&b, &mesh, 0), blob(&a, &mesh, 0));
    // Leaves with tangents placed at different scales are copies of one shape mesh too.
    let points = "point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]";
    let tangents = "vector3f[] primvars:tangents = [(1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0)] (
                        interpolation = \"vertex\"
                    )";
    let positions = "point3f[] positions = [(0, 1, 0), (0, 2, 0), (0, 30, 0)]";
    let scales = "float3[] scales = [(1, 1, 1), (0.75, 0.75, 0.75), (1, 1, 1)]";
    assert!(text.contains(points) && text.contains(positions));
    let scaled = text
        .replace(points, &format!("{points}\n{tangents}"))
        .replace(positions, &format!("{positions}\n{scales}"));
    let path = fresh("usd-assembly-scaled").join("stage.usda");
    std::fs::write(&path, scaled).unwrap();
    let (b, _) = usd(&path, settings.clone()).unwrap();
    let info = MeshInfo::parse(&blob(&b, &mesh, 0)).unwrap();
    let placed: Vec<_> = (info.elements.iter())
        .map(|e| (e.shape, e.part, e.scale))
        .collect();
    assert_eq!(placed, [(0, 2, 1.0), (0, 1, 0.75)]);
    // Two trees whose skeletal roots share a name each take their root's path.
    let (head, oak) = text.split_at(text.find("def Xform \"Oak\"").unwrap());
    let other = oak.replace("Oak", "Elm");
    let path = fresh("usd-assembly-two-trees").join("stage.usda");
    std::fs::write(&path, format!("{head}{oak}\n{other}")).unwrap();
    let (b, _) = usd(&path, settings.clone()).unwrap();
    for tree in ["/Oak/Wood", "/Elm/Wood"] {
        let mesh = ModelName::source(tree).mesh("u");
        assert_eq!(bound(&b, &mesh), (vec![5, 1, 0], vec![2, 1]), "{tree}");
    }
    let path = fresh("usd-assembly-per-point-differ").join("stage.usda");
    std::fs::write(&path, text.replace(constant, &per_point("[1, 1, 1, 0.5]"))).unwrap();
    let e = usd(&path, settings.clone()).err().unwrap().to_string();
    assert!(e.contains("skins other than rigidly at rest"), "{e}");

    let path = assembly_tree(
        "usd-assembly-unknown",
        names,
        r#"["branch", "Twig", "branch"]"#,
        1,
        "[1, 1, 1]",
    );
    let e = usd(&path, settings.clone()).err().unwrap().to_string();
    assert!(e.contains("instance 1 binds Twig, no joint"), "{e}");

    let path = assembly_tree(
        "usd-assembly-blend",
        names,
        r#"["branch", "trunk", "branch", "trunk", "branch", "trunk"]"#,
        2,
        "[1, 0, 0.5, 0.5, 1, 0]",
    );
    let e = usd(&path, settings.clone()).err().unwrap().to_string();
    assert!(e.contains("instance 1 binds more than one joint"), "{e}");

    // A joint listed twice, weighed equally, is one joint.
    let path = assembly_tree(
        "usd-assembly-repeated",
        names,
        r#"["branch", "branch", "Trunk", "Trunk", "branch", "branch"]"#,
        2,
        "[0.5, 0.5, 0.5, 0.5, 0.5, 0.5]",
    );
    let (a, _) = usd(&path, settings.clone()).unwrap();
    assert_eq!(bound(&a, &mesh), (vec![5, 1, 0], vec![2, 1]));

    // Under a static mesh assembly the instances bind nothing and are placed as copies.
    let text = std::fs::read_to_string(&path).unwrap();
    let path = fresh("usd-assembly-static").join("stage.usda");
    std::fs::write(&path, text.replace("\"skeletalMesh\"", "\"staticMesh\"")).unwrap();
    let (a, report) = usd(&path, settings.clone()).unwrap();
    let warned = report.assets[0].warnings.iter();
    assert!(
        warned.clone().any(|w| w.contains("a static mesh assembly")),
        "{:?}",
        report.assets[0].warnings
    );
    assert!(a.entries().iter().any(|e| e.id == leaf), "no leaf copies");

    // Names two joints share bind nothing, though they skin as before without bindings.
    let twice = r#"["wood", "wood"]"#;
    let path = assembly_tree(
        "usd-assembly-twice",
        twice,
        r#"["wood", "Trunk", "wood"]"#,
        1,
        "[1, 1, 1]",
    );
    let e = usd(&path, settings.clone()).err().unwrap().to_string();
    assert!(
        e.contains("two joints of its skeleton are named wood"),
        "{e}"
    );
    usd(&path, UsdSettings::default()).unwrap();

    // An assembly copied whole by another instancer would need its parts posed per copy.
    let path = assembly_tree(
        "usd-assembly-nested",
        names,
        r#"["branch", "Trunk", "branch"]"#,
        1,
        "[1, 1, 1]",
    );
    let text = std::fs::read_to_string(&path).unwrap();
    let (head, oak) = text.split_at(text.find("def Xform \"Oak\"").unwrap());
    let oak = oak.replace("</Oak/", "</Forest/Protos/Oak/");
    let nested = format!(
        "{head}def PointInstancer \"Forest\"
{{
    rel prototypes = [</Forest/Protos/Oak>]
    int[] protoIndices = [0, 0]
    point3f[] positions = [(0, 0, 0), (10, 0, 0)]

    def Scope \"Protos\"
    {{
{oak}
    }}
}}
"
    );
    std::fs::write(&path, nested).unwrap();
    let e = usd(&path, settings).err().unwrap().to_string();
    assert!(e.contains("in another instancer's prototype"), "{e}");
}

/// A `Material`'s `orr:sound` states what sound takes it to be made of, else SimReady's label of its
/// base does before its name.
#[test]
fn usd_materials_settle_their_sound() {
    let material = |name: &str, attributes: &str| {
        format!(
            r#"
def Mesh "On{name}" (
    prepend apiSchemas = ["MaterialBindingAPI"]
)
{{
    uniform token subdivisionScheme = "none"
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    rel material:binding = </{name}>
}}

def Material "{name}"
{{
    {attributes}
    token outputs:surface.connect = </{name}/S.outputs:surface>
    def Shader "S"
    {{
        uniform token info:id = "UsdPreviewSurface"
        token outputs:surface
    }}
}}
"#
        )
    };
    let path = fresh("usd-sounds").join("stage.usda");
    let label = r#"token omni:simready:nonvisual:base = "oxidized_steel""#;
    let body = [
        material(
            "Carpet",
            &format!("{label}\n    token orr:sound = \"snow\""),
        ),
        material("Brick", label),
        material("OakPlank", ""),
        material("Plain", ""),
    ];
    let cook = |body: &str| {
        std::fs::write(&path, format!("#usda 1.0\n{body}")).unwrap();
        usd(&path, UsdSettings::default())
    };
    let error = cook(&material("Carpet", "int orr:sound = 3"))
        .err()
        .unwrap();
    assert!(error.to_string().contains("orr:sound"), "{error}");
    let (_, report) = cook(&body.concat()).unwrap();
    let sound = |name: &str| {
        let base = MaterialBase::Path(format!("/{name}"));
        let name = MaterialName::new(base).entry("u");
        let mut entries = report.assets[0].entries.iter();
        entries.find(|e| e.name == name).unwrap().sound.unwrap()
    };
    assert_eq!(
        ["Carpet", "Brick", "OakPlank", "Plain"].map(sound),
        ["snow", "metal", "wood", "unknown"]
    );
}

/// A USD material whose color picks by a `facingratio` through `ND_ifgreater_color3` cooks a
/// front and a back, as its `.mtlx` form does. A boolean `ifgreater` is true on the face that
/// takes `in1`: on thin walls, the surface's class, the front's holds for both. A back that reads
/// a primvar its front doesn't fails.
#[test]
fn usd_facing_picks_cook_front_and_back() {
    let stage = |name: &str, front: &str, back: &str| {
        let d = fresh(name);
        let path = d.join("stage.usda");
        std::fs::write(
            &path,
            format!(
                r#"#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)

def Mesh "Leaf" (
    prepend apiSchemas = ["MaterialBindingAPI"]
)
{{
    uniform token subdivisionScheme = "none"
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    color3f[] primvars:tint = [(1, 0, 0), (0, 1, 0), (0, 0, 1)] (
        interpolation = "vertex"
    )
    float[] primvars:w = [0.25, 0.5, 0.75] (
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
        color3f inputs:base_color.connect = </M/P.outputs:out>
        float inputs:base_weight.connect = </M/BW.outputs:out>
        bool inputs:geometry_thin_walled.connect = </M/T.outputs:out>
        token outputs:out
    }}
    def Shader "R"
    {{
        uniform token info:id = "ND_facingratio_float"
        bool inputs:faceforward = 0
        float outputs:out
    }}
    def Shader "P"
    {{
        uniform token info:id = "ND_ifgreater_color3"
        float inputs:value1.connect = </M/R.outputs:out>
        {front}
        {back}
        color3f outputs:out
    }}
    def Shader "T"
    {{
        uniform token info:id = "ND_ifgreater_boolean"
        float inputs:value1.connect = </M/R.outputs:out>
        bool outputs:out
    }}
    def Shader "BW"
    {{
        uniform token info:id = "ND_ifgreater_float"
        float inputs:value1.connect = </M/R.outputs:out>
        float inputs:in1.connect = </M/W.outputs:out>
        float inputs:in2 = 1
        float outputs:out
    }}
    def Shader "W"
    {{
        uniform token info:id = "ND_geompropvalue_float"
        string inputs:geomprop = "w"
        float outputs:out
    }}
    def Shader "Tint"
    {{
        uniform token info:id = "ND_geompropvalue_color3"
        string inputs:geomprop = "tint"
        color3f outputs:out
    }}
}}
"#
            ),
        )
        .unwrap();
        path
    };
    let constant = "color3f inputs:in1 = (0.25, 0.5, 0.125)";
    let path = stage(
        "usd-facing",
        constant,
        "color3f inputs:in2 = (0.5, 0.25, 0.75)",
    );
    let (a, report) = usd(&path, UsdSettings::default()).unwrap();
    // Thin walls are the surface's class, which the front sets for both faces.
    let warnings = &report.assets[0].warnings;
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].contains("so it takes the front's"),
        "{warnings:?}"
    );
    let name = MaterialName::new(MaterialBase::Path("/M".into())).entry("u");
    let front = material(&a, &name);
    let e = a.find(front.back).expect("the back's material");
    let mut v = vec![0; a.blobs(e)[0].raw_len as usize];
    a.read(&a.blobs(e)[0], &mut v).unwrap();
    let back = Material::from_bytes(&v).unwrap();
    assert_eq!(front.double_sided, 1);
    assert_eq!(front.base_color, rec2020([0.25, 0.5, 0.125]));
    assert_eq!(back.base_color, rec2020([0.5, 0.25, 0.75]));
    assert_eq!((front.thin_walled, back.thin_walled), (1, 1));

    // The back reads the tint where the front put it, after the `w` only the front reads.
    let tint = "color3f inputs:in1.connect = </M/Tint.outputs:out>";
    let path = stage("usd-facing-front-reads", tint, &tint.replace("in1", "in2"));
    let (a, _) = usd(&path, UsdSettings::default()).unwrap();
    let front = material(&a, &name);
    let e = a.find(front.back).expect("the back's material");
    let mut v = vec![0; a.blobs(e)[0].raw_len as usize];
    a.read(&a.blobs(e)[0], &mut v).unwrap();
    let back = Material::from_bytes(&v).unwrap();
    let base = slot::BASE_COLOR;
    assert_ne!(front.textures[base].vertex, 0);
    assert_eq!(front.textures[base].vertex, back.textures[base].vertex);

    let path = stage(
        "usd-facing-back-reads",
        constant,
        "color3f inputs:in2.connect = </M/Tint.outputs:out>",
    );
    let e = usd(&path, UsdSettings::default())
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.contains("its back reads primvars other than its front does"),
        "{e}"
    );
}

/// Only an animation bound to a leaf prototype's skeleton poses it: an unbound `SkelAnimation`
/// beside it leaves the leaves at rest, and a bound one fails, since joint-bound instances take
/// no clips. An `animationSource` above the prototype binds it too, as `UsdSkelCache` inherits
/// it onto the `Skeleton` through any ancestor.
#[test]
fn joint_bound_prototypes_take_only_their_bound_animation() {
    let settings = UsdSettings {
        parts_from_skin: true,
        ..Default::default()
    };
    let leaf = r#"rel skel:skeleton = </Oak/Leaves/Protos/Leaf/Rig>"#;
    let anim = r#"
                def SkelAnimation "Sway"
                {
                    uniform token[] joints = ["Root"]
                    quatf[] rotations.timeSamples = { 0: [(1, 0, 0, 0)], 1: [(0.7071068, 0, 0, 0.7071068)] }
                }"#;
    let stage = |name: &str, root: &str, at_leaf: &str| {
        let path = assembly_tree(
            name,
            r#"["trunk", "branch"]"#,
            r#"["branch", "Trunk", "branch"]"#,
            1,
            "[1, 1, 1]",
        );
        let text = std::fs::read_to_string(&path).unwrap();
        let text = text.replacen(
            "    uniform token unreal:naniteAssembly:meshType",
            &format!("    {root}\n    uniform token unreal:naniteAssembly:meshType"),
            1,
        );
        let text = text.replacen(leaf, &format!("{leaf}\n                {at_leaf}{anim}"), 1);
        std::fs::write(&path, text).unwrap();
        path
    };
    let bound = r#"rel skel:animationSource = </Oak/Leaves/Protos/Leaf/Sway>"#;
    let path = stage("usd-assembly-unbound-anim", "", "");
    usd(&path, settings.clone()).unwrap();
    // `SkelBindingAPI` on the assembly root, above the leaf's skeletal root, binds it too.
    let above = r#"rel skel:animationSource = </Oak/Leaves/Protos/Leaf/Sway>"#;
    let path = stage("usd-assembly-anim-above", above, "");
    let text = std::fs::read_to_string(&path).unwrap();
    let text = text.replacen(
        r#"def Xform "Oak" (
    prepend apiSchemas = ["NaniteAssemblyRootAPI"]"#,
        r#"def Xform "Oak" (
    prepend apiSchemas = ["NaniteAssemblyRootAPI", "SkelBindingAPI"]"#,
        1,
    );
    std::fs::write(&path, text).unwrap();
    let e = usd(&path, settings.clone()).err().unwrap().to_string();
    assert!(e.contains("bound to an animation"), "{e}");
    let path = stage("usd-assembly-bound-anim", "", bound);
    let e = usd(&path, settings).err().unwrap().to_string();
    assert!(e.contains("bound to an animation"), "{e}");
}

/// Sheared copies are instances of their prototype: the instancer's uneven scale over each
/// copy's rotation shears it, differently per copy, and nothing bakes.
#[test]
fn an_instancer_keeps_sheared_copies_on_one_model() {
    use orr_math::{Mat4, Vec3};
    let d = fresh("usd-sheared");
    let path = d.join("stage.usda");
    std::fs::write(
        &path,
        r#"#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "World"
{
    def PointInstancer "Sheared"
    {
        double3 xformOp:scale = (2, 1, 1)
        uniform token[] xformOpOrder = ["xformOp:scale"]
        rel prototypes = [</World/Sheared/Protos/Tile>]
        int[] protoIndices = [0, 0]
        point3f[] positions = [(0, 0, 0), (4, 0, 0)]
        quath[] orientations = [(0.9238795, 0, 0, 0.3826834), (0.9238795, 0, 0.3826834, 0)]
        def Scope "Protos"
        {
            def Mesh "Tile"
            {
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
                point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 1)]
                uniform token subdivisionScheme = "none"
            }
        }
    }
}
"#,
    )
    .unwrap();
    let (a, _) = usd(&path, UsdSettings::default()).unwrap();
    assert!(
        a.find(AssetId::from_name(&ModelName::source("Tile").mesh("u")))
            .is_some()
    );
    assert!(
        a.find(AssetId::from_name(
            &ModelName::source("Tile").with(Derived::Baked(0)).entry("u")
        ))
        .is_none()
    );
    let page = a
        .entries()
        .iter()
        .find(|e| e.class == Class::InstancePage as u16)
        .unwrap();
    let (head, body) = (entry_blob(&a, page, 0), entry_blob(&a, page, 1));
    let (_, records) = orr_pack::instance::decode(&head, &body).unwrap();
    let got: Vec<Mat4> = records.map(|(_, m)| m.into()).collect();
    let stretch = Vec3::new(2.0, 1.0, 1.0);
    let turn = |axis: Vec3| Quat::from_axis_angle(axis, std::f32::consts::FRAC_PI_4);
    for (q, x) in [(turn(Vec3::Z), 0.0), (turn(Vec3::Y), 8.0)] {
        let want =
            Mat4::from_translation(Vec3::X * x) * Mat4::from_scale(stretch) * Mat4::from_quat(q);
        assert!(
            got.iter().any(|m| m.abs_diff_eq(want, 1e-3)),
            "{want:?} not among {got:?}"
        );
    }
}

/// Copies an instance transform cannot hold bake their surface, whether the instancer's
/// scales or the instancer itself flatten them, and keep the surface's normal.
#[test]
fn an_instancer_bakes_collapsed_copies() {
    let d = fresh("usd-collapsed");
    let path = d.join("stage.usda");
    let tile = |name: &str| {
        format!(
            r#"def Scope "Protos"
        {{
            def Mesh "{name}"
            {{
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
                point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 1)]
                normal3f[] normals = [(0, 0, -1), (0, 0, -1), (0, 0, -1)] (interpolation = "vertex")
                uniform token subdivisionScheme = "none"
            }}
        }}"#
        )
    };
    let (a, b) = (tile("Kept"), tile("Flat"));
    std::fs::write(
        &path,
        format!(
            r#"#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "World"
{{
    def PointInstancer "Scaled"
    {{
        rel prototypes = [</World/Scaled/Protos/Kept>]
        int[] protoIndices = [0, 0, 0]
        point3f[] positions = [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
        float3[] scales = [(1, 1, 1), (2, 2, 0), (0, 0, 0)]
        {a}
    }}

    def PointInstancer "Squashed"
    {{
        double3 xformOp:scale = (2, 2, 0)
        uniform token[] xformOpOrder = ["xformOp:scale"]
        rel prototypes = [</World/Squashed/Protos/Flat>]
        int[] protoIndices = [0]
        point3f[] positions = [(0, 0, 0)]
        {b}
    }}
}}
"#
        ),
    )
    .unwrap();
    let (a, _) = usd(&path, UsdSettings::default()).unwrap();
    assert!(
        a.find(AssetId::from_name(&ModelName::source("Kept").mesh("u")))
            .is_some()
    );
    assert!(
        a.find(AssetId::from_name(
            &ModelName::source("Kept").with(Derived::Baked(1)).mesh("u")
        ))
        .is_some()
    );
    assert!(
        a.find(AssetId::from_name(&ModelName::source("Flat").mesh("u")))
            .is_none()
    );
    let two = 2.0f32.to_bits();
    let flat = [[0, 0, 0], [two, 0, 0], [0, two, 0]];
    for mesh in [
        &ModelName::source("Kept").with(Derived::Baked(0)).mesh("u"),
        &ModelName::source("Flat").with(Derived::Baked(0)).mesh("u"),
    ] {
        assert_eq!(triangle_set(&a, mesh), [flat], "{mesh}");
        let info = MeshInfo::parse(&blob(&a, mesh, 0)).unwrap();
        let p = &info.pages[0];
        let mut page = vec![0; p.resident_len as usize];
        orr_pack::mesh::decode_page(&blob(&a, mesh, p.blob as usize), &mut page).unwrap();
        let view = PageView::new(&page, &info.header).unwrap();
        let n = view.normal(&view.cluster(0), 0);
        assert!(n[2] < -0.99, "{mesh}: {n:?}");
    }
}

/// One tree written as glTF and as USD: a square trunk of four quads and two crossed leaf
/// cards, a bark material with a normal map and an alpha-tested leaf material.
fn tree_pair(d: &Path) -> (PathBuf, PathBuf) {
    let (mut p, mut n, mut uv) = (Vec::new(), Vec::new(), Vec::new());
    let (mut trunk, mut leaves) = (Vec::new(), Vec::new());
    let mut quad = |corners: [[f32; 3]; 4], normal: [f32; 3], out: &mut Vec<u32>| {
        let base = p.len() as u32;
        for (c, t) in corners
            .iter()
            .zip([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
        {
            p.push(*c);
            n.push(normal);
            uv.push(t);
        }
        out.extend([base, base + 1, base + 2, base + 3]);
    };
    let r = 0.125f32;
    let sides = [
        (
            [[-r, 0.0, r], [r, 0.0, r], [r, 2.0, r], [-r, 2.0, r]],
            [0.0, 0.0, 1.0],
        ),
        (
            [[r, 0.0, r], [r, 0.0, -r], [r, 2.0, -r], [r, 2.0, r]],
            [1.0, 0.0, 0.0],
        ),
        (
            [[r, 0.0, -r], [-r, 0.0, -r], [-r, 2.0, -r], [r, 2.0, -r]],
            [0.0, 0.0, -1.0],
        ),
        (
            [[-r, 0.0, -r], [-r, 0.0, r], [-r, 2.0, r], [-r, 2.0, -r]],
            [-1.0, 0.0, 0.0],
        ),
    ];
    for (c, nrm) in sides {
        quad(c, nrm, &mut trunk);
    }
    quad(
        [
            [-1.0, 1.5, 0.0],
            [1.0, 1.5, 0.0],
            [1.0, 3.0, 0.0],
            [-1.0, 3.0, 0.0],
        ],
        [0.0, 0.0, 1.0],
        &mut leaves,
    );
    quad(
        [
            [0.0, 1.5, 1.0],
            [0.0, 1.5, -1.0],
            [0.0, 3.0, -1.0],
            [0.0, 3.0, 1.0],
        ],
        [1.0, 0.0, 0.0],
        &mut leaves,
    );
    std::fs::write(
        d.join("bark.png"),
        png(16, 16, |x, y| [(x * 16) as u8, 90, (y * 16) as u8, 255]),
    )
    .unwrap();
    std::fs::write(
        d.join("bark_n.png"),
        png(16, 16, |x, y| {
            [128 + (x * 4) as u8, 128 - (y * 4) as u8, 240, 255]
        }),
    )
    .unwrap();
    std::fs::write(
        d.join("leaf.png"),
        png(16, 16, |x, y| {
            let inside = (x as i32 - 8).pow(2) + (y as i32 - 8).pow(2) < 40;
            [40, 120 + (y * 4) as u8, 30, if inside { 255 } else { 0 }]
        }),
    )
    .unwrap();

    // glTF: triangles as the USD importer cuts each quad (a b c d into d a b, b c d).
    let tris = |q: &[u32]| -> Vec<u32> {
        q.as_chunks::<4>()
            .0
            .iter()
            .flat_map(|c| [c[3], c[0], c[1], c[1], c[2], c[3]])
            .collect()
    };
    let mut g = Glb::default();
    let pa = g.floats(&p, "VEC3");
    let na = g.floats(&n, "VEC3");
    let ta = g.floats(&uv, "VEC2");
    let ia = g.indices(&tris(&trunk));
    let la = g.indices(&tris(&leaves));
    let gltf = d.join("tree.glb");
    g.write(
        &gltf,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[
 {{"attributes":{{"POSITION":{pa},"NORMAL":{na},"TEXCOORD_0":{ta}}},"indices":{ia},"material":0}},
 {{"attributes":{{"POSITION":{pa},"NORMAL":{na},"TEXCOORD_0":{ta}}},"indices":{la},"material":1}}]}}],
"materials":[
 {{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}},"metallicFactor":0,"roughnessFactor":0.875}},"normalTexture":{{"index":1}}}},
 {{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":2}},"metallicFactor":0,"roughnessFactor":0.625}},"alphaMode":"MASK","alphaCutoff":0.5,"doubleSided":true}}],
"textures":[{{"source":0}},{{"source":1}},{{"source":2}}],
"images":[{{"uri":"bark.png"}},{{"uri":"bark_n.png"}},{{"uri":"leaf.png"}}]"#
        ),
    );

    // USD: the same points and normals, st with v from the bottom.
    let list = |v: &[[f32; 3]]| {
        v.iter()
            .map(|a| format!("({:?}, {:?}, {:?})", a[0], a[1], a[2]))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let st = uv
        .iter()
        .map(|t| format!("({:?}, {:?})", t[0], 1.0 - t[1]))
        .collect::<Vec<_>>()
        .join(", ");
    let ints = |v: &[u32]| v.iter().map(u32::to_string).collect::<Vec<_>>().join(", ");
    let mesh = |name: &str, idx: &[u32], material: &str, double: bool| {
        format!(
            r#"    def Mesh "{name}"
    {{
        uniform token subdivisionScheme = "none"
        uniform bool doubleSided = {double}
        int[] faceVertexCounts = [{counts}]
        int[] faceVertexIndices = [{idx}]
        point3f[] points = [{points}]
        normal3f[] normals = [{normals}] (
            interpolation = "vertex"
        )
        texCoord2f[] primvars:st = [{st}] (
            interpolation = "vertex"
        )
        rel material:binding = </Tree/Looks/{material}>
    }}
"#,
            counts = vec!["4"; idx.len() / 4].join(", "),
            idx = ints(idx),
            points = list(&p),
            normals = list(&n),
        )
    };
    let texture = |material: &str, name: &str, file: &str, extra: &str| {
        format!(
            r#"            def Shader "{name}"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @{file}@
                float2 inputs:st.connect = </Tree/Looks/{material}/St.outputs:result>
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
{extra}                float3 outputs:rgb
                float outputs:a
            }}
"#
        )
    };
    let st_reader = r#"            def Shader "St"
            {
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }
"#;
    let usd_text = format!(
        r#"#usda 1.0
(
    defaultPrim = "Tree"
    upAxis = "Y"
    metersPerUnit = 1
)

def Xform "Tree"
{{
{trunk}{leaves}
    def Scope "Looks"
    {{
        def Material "Bark"
        {{
            token outputs:surface.connect = </Tree/Looks/Bark/Surface.outputs:surface>
            def Shader "Surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </Tree/Looks/Bark/Color.outputs:rgb>
                normal3f inputs:normal.connect = </Tree/Looks/Bark/Normal.outputs:rgb>
                float inputs:metallic = 0
                float inputs:roughness = 0.875
                token outputs:surface
            }}
{color}{normal}{st_reader}        }}

        def Material "Leaf"
        {{
            token outputs:surface.connect = </Tree/Looks/Leaf/Surface.outputs:surface>
            def Shader "Surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </Tree/Looks/Leaf/Color.outputs:rgb>
                float inputs:opacity.connect = </Tree/Looks/Leaf/Color.outputs:a>
                float inputs:opacityThreshold = 0.5
                float inputs:metallic = 0
                float inputs:roughness = 0.625
                token outputs:surface
            }}
{leaf}{st_reader}        }}
    }}
}}
"#,
        trunk = mesh("Trunk", &trunk, "Bark", false),
        leaves = mesh("Leaves", &leaves, "Leaf", true),
        color = texture("Bark", "Color", "bark.png", ""),
        normal = texture(
            "Bark",
            "Normal",
            "bark_n.png",
            "                token inputs:sourceColorSpace = \"raw\"\n                float4 inputs:scale = (2, 2, 2, 1)\n                float4 inputs:bias = (-1, -1, -1, 0)\n",
        ),
        leaf = texture("Leaf", "Color", "leaf.png", ""),
    );
    let usd = d.join("tree.usda");
    std::fs::write(&usd, usd_text).unwrap();
    (gltf, usd)
}

/// Fields of two materials match, texture bindings by slot use and cooked contents.
fn assert_same_materials(ga: &Archive, g: &Material, ua: &Archive, u: &Material) {
    let content = |a: &Archive, id: AssetId| a.find(id).map(|e| e.content_hash);
    for s in 0..g.textures.len() {
        let (gb, ub) = (g.textures[s], u.textures[s]);
        assert_eq!(
            gb.texture == AssetId::NONE,
            ub.texture == AssetId::NONE,
            "slot {s}"
        );
        assert_eq!(
            (gb.channels, gb.uv_set),
            (ub.channels, ub.uv_set),
            "slot {s}"
        );
        assert_eq!(
            content(ga, gb.texture),
            content(ua, ub.texture),
            "slot {s} texels"
        );
    }
    assert_eq!(g.tangent_set(), u.tangent_set());
    let strip = |m: &Material| Material {
        textures: bytemuck::Zeroable::zeroed(),
        frame_uv: 0,
        ..*m
    };
    assert_eq!(strip(g), strip(u));
}

/// `UsdUVTexture` scale and bias state how a normal map is encoded, for any image: the same
/// vectors cook to the same texture from values as stored, at `0.5 v + 0.5`, or flipped. They
/// repeat: black past the edges reads as a different vector under each.
#[test]
fn usd_normals_decode_by_their_scale_and_bias() {
    let d = fresh("usd-normal-decode");
    let x = |px: u32| if px < 8 { 0.6f32 } else { -0.6 };
    let cases = [
        ("(1, 1, 1, 1)", "(0, 0, 0, 0)", 1.0, 0.0),
        ("(2, 2, 2, 1)", "(-1, -1, -1, 0)", 0.5, 0.5),
        ("(-1, 1, 1, 1)", "(0, 0, 0, 0)", -1.0, 0.0),
    ];
    let cooked = cases.map(|(scale, bias, k, c)| {
        let format = ctt::TargetFormat::Uncompressed(ctt::Format::R32G32B32A32_SFLOAT);
        let file = float_ktx2(16, 16, format, false, |px, _| {
            [k * x(px) + c, c, 0.8 * k.abs() + c, 1.0]
        });
        std::fs::write(d.join("n.ktx2"), file).unwrap();
        let path = d.join("n.usda");
        std::fs::write(
            &path,
            format!(
                r#"#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1
)

def Xform "World"
{{
    def Mesh "Quad"
    {{
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
        normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)] (
            interpolation = "vertex"
        )
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (
            interpolation = "vertex"
        )
        rel material:binding = </World/Looks/M>
    }}

    def Scope "Looks"
    {{
        def Material "M"
        {{
            token outputs:surface.connect = </World/Looks/M/Surface.outputs:surface>
            def Shader "Surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                normal3f inputs:normal.connect = </World/Looks/M/Normal.outputs:rgb>
                token outputs:surface
            }}
            def Shader "Normal"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @n.ktx2@
                float2 inputs:st.connect = </World/Looks/M/St.outputs:result>
                float4 inputs:scale = {scale}
                float4 inputs:bias = {bias}
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float3 outputs:rgb
            }}
            def Shader "St"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }}
        }}
    }}
}}
"#
            ),
        )
        .unwrap();
        let (a, _) = usd(&path, UsdSettings::default()).unwrap();
        let m = material(
            &a,
            &MaterialName::new(MaterialBase::Path("/World/Looks/M".into())).entry("u"),
        );
        a.find(m.textures[slot::NORMAL].texture)
            .unwrap()
            .content_hash
    });
    assert_eq!(cooked[0], cooked[1]);
    assert_eq!(cooked[0], cooked[2]);
}

/// USD states no tangents, so a mesh reading a normal map gets MikkTSpace's, here along u.
#[test]
fn usd_meshes_with_normal_maps_compute_tangents() {
    let d = fresh("usd-tangents");
    std::fs::write(d.join("n.png"), png(4, 4, |_, _| [128, 128, 255, 255])).unwrap();
    let path = d.join("quad.usda");
    std::fs::write(
        &path,
        r#"#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1
)

def Xform "World"
{
    def Mesh "Quad"
    {
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
        normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)] (
            interpolation = "vertex"
        )
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (
            interpolation = "vertex"
        )
        rel material:binding = </World/Looks/M>
    }

    def Scope "Looks"
    {
        def Material "M"
        {
            token outputs:surface.connect = </World/Looks/M/Surface.outputs:surface>
            def Shader "Surface"
            {
                uniform token info:id = "UsdPreviewSurface"
                normal3f inputs:normal.connect = </World/Looks/M/Normal.outputs:rgb>
                token outputs:surface
            }
            def Shader "Normal"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @n.png@
                float2 inputs:st.connect = </World/Looks/M/St.outputs:result>
                float4 inputs:scale = (2, 2, 2, 1)
                float4 inputs:bias = (-1, -1, -1, 0)
                float3 outputs:rgb
            }
            def Shader "St"
            {
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }
        }
    }
}
"#,
    )
    .unwrap();
    let settings = UsdSettings {
        mesh: MeshSettings {
            tangent_error_max: None,
            ..MeshSettings::default()
        },
        ..UsdSettings::default()
    };
    let (a, _) = usd(&path, settings).unwrap();
    let info = MeshInfo::parse(&blob(&a, "u/mesh", 0)).unwrap();
    for p in &info.pages {
        let mut page = vec![0; p.resident_len as usize];
        orr_pack::mesh::decode_page(&blob(&a, "u/mesh", p.blob as usize), &mut page).unwrap();
        let view = PageView::new(&page, &info.header).unwrap();
        for i in 0..view.cluster_count() {
            let c = view.cluster(i);
            for v in 0..u32::from(c.vertex_count) {
                assert!(view.tangent(&c, v).unwrap()[0] > 0.999);
            }
        }
    }
}

fn level_zero() -> MeshSettings {
    MeshSettings {
        lod: LodMode::Discrete { errors: Vec::new() },
        ..MeshSettings::default()
    }
}

/// Cooks a glTF tree and its USD export; their meshes and materials match.
fn assert_cooks_alike(gltf: &Path, usd_path: &Path) {
    let (ga, _) = cook_one(Source::Gltf {
        path: gltf.into(),
        settings: GltfSettings {
            mesh: level_zero(),
            ..GltfSettings::default()
        },
    })
    .unwrap();
    let (ua, _) = usd(
        usd_path,
        UsdSettings {
            mesh: level_zero(),
            ..UsdSettings::default()
        },
    )
    .unwrap();
    assert_eq!(triangle_set(&ga, "u/mesh"), triangle_set(&ua, "u/mesh"));
    let materials = |a: &Archive| {
        let m = ModelInfo::parse(&blob(a, "u", 0)).unwrap();
        m.materials
            .iter()
            .map(|id| {
                Material::from_bytes(&{
                    let e = a.find(*id).unwrap();
                    let b = &a.blobs(e)[0];
                    let mut v = vec![0; b.raw_len as usize];
                    a.read(b, &mut v).unwrap();
                    v
                })
                .unwrap()
            })
            .collect::<Vec<_>>()
    };
    let (gm, um) = (materials(&ga), materials(&ua));
    assert_eq!(gm.len(), um.len());
    for (g, u) in gm.iter().zip(&um) {
        assert_same_materials(&ga, g, &ua, u);
    }
}

#[test]
fn a_tree_cooks_alike_from_gltf_and_usd() {
    let d = fresh("usd-tree");
    let (gltf, usd_path) = tree_pair(&d);
    assert_cooks_alike(&gltf, &usd_path);

    // Packaged with its textures, the stage cooks the same.
    let usdz = d.join("tree.usdz");
    let mut w = openusd::usdz::ArchiveWriter::create(&usdz).unwrap();
    for f in ["tree.usda", "bark.png", "bark_n.png", "leaf.png"] {
        w.add_layer(f, &std::fs::read(d.join(f)).unwrap()).unwrap();
    }
    w.finish().unwrap();
    assert_cooks_alike(&gltf, &usdz);
}

#[test]
fn unchanged_stages_link_and_changed_textures_recook() {
    let d = fresh("usd-incremental");
    let (_, usd_path) = tree_pair(&d);
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::File(d.join("tree.orr")),
            vec![AssetSpec {
                name: "u".into(),
                source: Source::Usd {
                    path: usd_path,
                    settings: UsdSettings::default(),
                },
            }],
        )],
    };
    let cook = || {
        orr_cook::cook(&manifest, &Default::default())
            .unwrap()
            .report
    };
    assert!(cook().archives[0].written);
    assert!(!cook().archives[0].written);
    std::fs::write(
        d.join("leaf.png"),
        png(16, 16, |x, _| [40, 200, 30, if x < 8 { 255 } else { 0 }]),
    )
    .unwrap();
    assert!(cook().archives[0].written);
}

const MTLX: &str = r#"<?xml version="1.0"?>
<materialx version="1.39" colorspace="lin_rec709" fileprefix="tex/">
  <nodegraph name="NG_wood">
    <input name="tint" type="color3" value="0.5, 0.25, 0.125"/>
    <constant name="tinted" type="color3">
      <input name="value" type="color3" interfacename="tint"/>
    </constant>
    <image name="rough" type="float">
      <input name="file" type="filename" value="orm.png"/>
    </image>
    <image name="orm" type="color3">
      <input name="file" type="filename" value="orm.png"/>
    </image>
    <extract name="metal" type="float">
      <input name="in" type="color3" nodename="orm"/>
      <input name="index" type="integer" value="2"/>
    </extract>
    <output name="color_out" type="color3" nodename="tinted"/>
    <output name="rough_out" type="float" nodename="rough"/>
    <output name="metal_out" type="float" nodename="metal"/>
  </nodegraph>
  <open_pbr_surface name="SR_wood" type="surfaceshader">
    <input name="base_color" type="color3" nodegraph="NG_wood" output="color_out"/>
    <input name="specular_roughness" type="float" nodegraph="NG_wood" output="rough_out"/>
    <input name="base_metalness" type="float" nodegraph="NG_wood" output="metal_out"/>
    <input name="coat_weight" type="float" value="0.25"/>
    <input name="geometry_thin_walled" type="boolean" value="true"/>
  </open_pbr_surface>
  <surfacematerial name="M_wood" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="SR_wood"/>
  </surfacematerial>
  <noise3d name="noise" type="color3"/>
  <open_pbr_surface name="SR_noisy" type="surfaceshader">
    <input name="base_color" type="color3" nodename="noise"/>
  </open_pbr_surface>
  <surfacematerial name="M_noisy" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="SR_noisy"/>
  </surfacematerial>
</materialx>
"#;

fn materialx(path: &Path, material: &str) -> orr_cook::Result<(Archive, orr_cook::CookReport)> {
    cook_one(Source::MaterialX {
        path: path.into(),
        material: material.into(),
        textures: TextureRules::default(),
    })
}

#[test]
fn materialx_documents_map_one_material() {
    let d = fresh("mtlx");
    std::fs::create_dir_all(d.join("tex")).unwrap();
    std::fs::write(
        d.join("tex/orm.png"),
        png(8, 8, |x, y| [(x * 32) as u8, 255, (y * 32) as u8, 255]),
    )
    .unwrap();
    let doc = d.join("wood.mtlx");
    std::fs::write(&doc, MTLX).unwrap();
    let (a, _) = materialx(&doc, "M_wood").unwrap();
    let m = material(&a, "u");
    assert_eq!(m.base_color, rec2020([0.5, 0.25, 0.125]));
    assert_eq!(m.coat_weight, 0.25);
    assert_eq!(m.thin_walled, 1);
    // Roughness (red) and metalness (blue) of one image share one two-channel texture.
    let packed = AssetId::from_name("u/texture/roughness_metalness");
    assert_eq!(m.textures[slot::ROUGHNESS].texture, packed);
    assert_eq!(m.textures[slot::METALNESS].texture, packed);
    assert_eq!(m.textures[slot::ROUGHNESS].channels, 0);
    assert_eq!(m.textures[slot::METALNESS].channels, 1);
    assert_eq!((m.specular_roughness, m.metalness), (1.0, 1.0));

    let e = match materialx(&doc, "M_noisy") {
        Ok(_) => panic!("a noise node cooks"),
        Err(e) => e.to_string(),
    };
    assert!(e.contains("noise (noise3d)"), "{e}");
}

const CAGE: &str = r#"#usda 1.0
(
    upAxis = "Z"
    metersPerUnit = 0.01
)

def Xform "World"
{
    def Mesh "Box"
    {
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5]
        point3f[] points = [(-100, -100, -100), (100, -100, -100), (-100, 100, -100), (100, 100, -100), (-100, -100, 100), (100, -100, 100), (-100, 100, 100), (100, 100, 100)]
        int[] creaseIndices = [0, 1, 3]
        int[] creaseLengths = [3]
        float[] creaseSharpnesses = [2]
        int[] cornerIndices = [7]
        float[] cornerSharpnesses = [10]
        int[] holeIndices = [5]
        token interpolateBoundary = "edgeOnly"
        token faceVaryingLinearInterpolation = "boundaries"
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5)] (
            interpolation = "faceVarying"
        )
        int[] primvars:st:indices = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 4, 0, 1, 2, 3]
        rel material:binding = </World/Looks/A>

        def GeomSubset "Front"
        {
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices = [0, 1]
            rel material:binding = </World/Looks/B>
        }
    }

    def Mesh "Floor"
    {
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-300, -300, -200), (300, -300, -200), (300, 300, -200), (-300, 300, -200)]
        rel material:binding = </World/Looks/A>
    }

    def Scope "Looks"
    {
        def Material "A"
        {
            token outputs:surface.connect = </World/Looks/A/S.outputs:surface>
            def Shader "S"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (1, 0, 0)
                token outputs:surface
            }
        }
        def Material "B"
        {
            token outputs:surface.connect = </World/Looks/B/S.outputs:surface>
            def Shader "S"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0, 0, 1)
                token outputs:surface
            }
        }
    }
}
"#;

/// A left-handed 2 by 2 grid whose faces read primvars of each interpolation through the vertex
/// color stream: `M` a vertex color and a face-varying fade, `N` a varying color.
const PAINTED_CAGE: &str = r#"#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)

def Mesh "Grid" (
    prepend apiSchemas = ["MaterialBindingAPI"]
)
{
    uniform token orientation = "leftHanded"
    int[] faceVertexCounts = [4, 4, 4, 4]
    int[] faceVertexIndices = [0, 1, 4, 3, 1, 2, 5, 4, 3, 4, 7, 6, 4, 5, 8, 7]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 0, 1), (1, 0.5, 1), (2, 0, 1), (0, 0, 2), (1, 0, 2), (2, 0, 2)]
    color3f[] primvars:paint = [(0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 1, 1), (1, 1, 0), (1, 0, 1), (0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5)] (
        interpolation = "vertex"
    )
    float[] primvars:fade = [0.25, 0.5, 0.75, 1] (
        interpolation = "faceVarying"
    )
    int[] primvars:fade:indices = [0, 1, 1, 0, 1, 2, 2, 1, 3, 3, 2, 2, 3, 2, 2, 3]
    color3f[] primvars:tint = [(1, 0, 0), (0, 0, 0), (0, 1, 0), (0, 0, 0), (0, 0, 1), (0, 0, 0), (1, 1, 0), (0, 0, 0), (0, 1, 1)] (
        interpolation = "varying"
    )
    rel material:binding = </Looks/M>

    def GeomSubset "Right" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        uniform token elementType = "face"
        uniform token familyName = "materialBind"
        int[] indices = [1, 3]
        rel material:binding = </Looks/N>
    }
}

def Scope "Looks"
{
    def Material "M"
    {
        token outputs:surface.connect = </Looks/M/S.outputs:surface>
        def Shader "S"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Looks/M/Paint.outputs:result>
            float inputs:opacity.connect = </Looks/M/Fade.outputs:result>
            token outputs:surface
        }
        def Shader "Paint"
        {
            uniform token info:id = "UsdPrimvarReader_float3"
            string inputs:varname = "paint"
            float3 outputs:result
        }
        def Shader "Fade"
        {
            uniform token info:id = "UsdPrimvarReader_float"
            string inputs:varname = "fade"
            float outputs:result
        }
    }
    def Material "N"
    {
        token outputs:surface.connect = </Looks/N/S.outputs:surface>
        def Shader "S"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Looks/N/Tint.outputs:result>
            token outputs:surface
        }
        def Shader "Tint"
        {
            uniform token info:id = "UsdPrimvarReader_float3"
            string inputs:varname = "tint"
            float3 outputs:result
        }
    }
}
"#;

/// Three meshes of a model, two quads each, whose uv sets each state their own interpolation.
const SET_CAGE: &str = r#"#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)

def Mesh "Curved"
{
    int[] faceVertexCounts = [4, 4]
    int[] faceVertexIndices = [0, 1, 4, 3, 1, 2, 5, 4]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 0, 1), (1, 0, 1), (2, 0, 1)]
    texCoord2f[] primvars:st = [(0, 0), (0.5, 0.25), (1, 0), (0, 1), (0.5, 0.75), (1, 1)] (
        interpolation = "vertex"
    )
    texCoord2f[] primvars:st1 = [(0.25, 0.25), (0.75, 0.75)] (
        interpolation = "uniform"
    )
}

def Mesh "Flat"
{
    int[] faceVertexCounts = [4, 4]
    int[] faceVertexIndices = [0, 1, 4, 3, 1, 2, 5, 4]
    point3f[] points = [(0, 0, 3), (1, 0, 3), (2, 0, 3), (0, 0, 4), (1, 0, 4), (2, 0, 4)]
    texCoord2f[] primvars:st = [(0, 0), (0.5, 0.25), (1, 0), (0, 1), (0.5, 0.75), (1, 1)] (
        interpolation = "varying"
    )
    texCoord2f[] primvars:st1 = [(0.5, 0.25)] (
        interpolation = "constant"
    )
}

def Mesh "Bare"
{
    int[] faceVertexCounts = [4, 4]
    int[] faceVertexIndices = [0, 1, 4, 3, 1, 2, 5, 4]
    point3f[] points = [(0, 0, 6), (1, 0, 6), (2, 0, 6), (0, 0, 7), (1, 0, 7), (2, 0, 7)]
}
"#;

/// A ptex face and its limit position, uv and color at one point.
type LimitSample = (u32, [f32; 3], Option<[f32; 2]>, [f32; 4]);

/// Both uv sets of every face of a subdivision cage entry on a $3 \times 3$ grid.
fn uv_samples(a: &Archive, name: &str) -> Vec<(u32, [[f32; 2]; 2])> {
    use orr_pack::subd::{Page, SubdInfo};
    let info = SubdInfo::parse(&blob(a, name, 0)).unwrap();
    let mut out = Vec::new();
    for p in &info.pages {
        let page = Page::parse(&blob(a, name, p.blob as usize)).unwrap();
        let values = page.value_points(&info.values);
        for (f, face) in page.faces.iter().enumerate() {
            for u in [0.0, 0.5, 1.0] {
                for v in [0.0, 0.5, 1.0] {
                    let uv = |set| page.limit_uv(f, u, v, set, &values).unwrap();
                    out.push((face.ptex, [uv(0), uv(1)]));
                }
            }
        }
    }
    out.sort_by_key(|s| s.0);
    out
}

/// Faces of one mesh whose materials read different primvars as coordinates each hold their own in
/// uv set 1, as triangles and as a cage.
#[test]
fn faces_of_a_mesh_hold_the_uvs_their_materials_name() {
    let material = |name: &str| {
        format!(
            r#"def Material "{name}"
{{
    token outputs:surface.connect = </{name}/S.outputs:surface>
    def Shader "S"
    {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor.connect = </{name}/T.outputs:rgb>
        token outputs:surface
    }}
    def Shader "T"
    {{
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @tex.png@
        float2 inputs:st.connect = </{name}/R.outputs:result>
        float3 outputs:rgb
    }}
    def Shader "R"
    {{
        uniform token info:id = "UsdPrimvarReader_float2"
        string inputs:varname = "{name}"
        float2 outputs:result
    }}
}}
"#
        )
    };
    let stage = format!(
        r#"#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)

def Mesh "Quads" (
    prepend apiSchemas = ["MaterialBindingAPI"]
)
{{
    int[] faceVertexCounts = [4, 4]
    int[] faceVertexIndices = [0, 3, 4, 1, 1, 4, 5, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 0, 1), (1, 0, 1), (2, 0, 1)]
    texCoord2f[] primvars:ripple = [(0.125, 0.25), (0.375, 0.5)] (
        interpolation = "uniform"
    )
    texCoord2f[] primvars:wave = [(0.625, 0.25), (0.875, 0.5)] (
        interpolation = "uniform"
    )
    rel material:binding = </ripple>

    def GeomSubset "Second" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token elementType = "face"
        uniform token familyName = "materialBind"
        int[] indices = [1]
        rel material:binding = </wave>
    }}
}}

{}{}"#,
        material("ripple"),
        material("wave")
    );
    let d = fresh("usd-named-uvs");
    std::fs::write(
        d.join("tex.png"),
        png(4, 4, |x, _| [x as u8 * 60, 0, 0, 255]),
    )
    .unwrap();
    std::fs::write(d.join("quads.usda"), stage).unwrap();
    let cook = |subdivision| {
        let settings = UsdSettings {
            subdivision,
            ..UsdSettings::default()
        };
        let (a, report) = usd(&d.join("quads.usda"), settings).unwrap();
        assert!(report.assets[0].warnings.is_empty(), "{report:?}");
        a
    };
    let near = |got: [f32; 2], second: bool| {
        let want = [[0.125f32, 0.75], [0.875, 0.5]][usize::from(second)];
        assert!(
            (0..2).all(|k| (got[k] - want[k]).abs() < 1e-4),
            "{second}: {got:?}"
        );
    };
    let cage = uv_samples(&cook(orr_cook::Subdivision::Cage), "u/subd");
    assert_eq!(cage.len(), 2 * 9);
    for (face, [_, uv]) in cage {
        near(uv, face == 1);
    }
    for subdivision in [orr_cook::Subdivision::Hull, orr_cook::Subdivision::Refined] {
        let (info, triangles) = triangles_of_set(&cook(subdivision), "u/mesh", 1);
        assert_eq!(triangles.len(), 4, "it is flat");
        let middle = info.header.bounds.max[0].midpoint(info.header.bounds.min[0]);
        for (p, uvs) in triangles {
            let x = p.iter().map(|p| p[0]).sum::<f32>() / 3.0;
            uvs.into_iter().for_each(|uv| near(uv, x > middle));
        }
    }
}

#[test]
fn a_cages_uv_sets_cook_by_each_meshs_interpolation() {
    use orr_cook::{CageInput, CageUv, CageValues, FaceVarying, Subdivision};
    use orr_math::{Vec2, Vec3};
    let d = fresh("usd-cage-uvs");
    std::fs::write(d.join("cage.usda"), SET_CAGE).unwrap();
    let settings = UsdSettings {
        subdivision: Subdivision::Cage,
        uv1: Some("st1".into()),
        ..UsdSettings::default()
    };
    let (a, report) = usd(&d.join("cage.usda"), settings).unwrap();
    assert!(report.assets[0].warnings.is_empty(), "{report:?}");

    let top_left = |[u, v]: [f32; 2]| Vec2::new(u, 1.0 - v);
    let st = [
        [0.0, 0.0],
        [0.5, 0.25],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.5, 0.75],
        [1.0, 1.0],
    ]
    .map(top_left);
    let mut cage = CageInput::default();
    for z in [0.0, 3.0, 6.0] {
        let first = cage.positions.len() as u32;
        for (dz, x) in [
            (0.0, 0.0),
            (0.0, 1.0),
            (0.0, 2.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (1.0, 2.0),
        ] {
            cage.positions.push(Vec3::new(x, 0.0, z + dz));
        }
        cage.face_counts.extend([4, 4]);
        cage.face_indices
            .extend([0, 1, 4, 3, 1, 2, 5, 4].map(|k| first + k));
    }
    let of_second = |values: Vec<Vec2>, indices: Vec<u32>| FaceVarying {
        values: [vec![Vec2::ZERO], values].concat(),
        indices: [vec![0; 8], indices, vec![0; 8]].concat(),
    };
    let mut on_points = st.to_vec();
    on_points.resize(18, Vec2::ZERO);
    let corners = vec![1, 2, 5, 4, 2, 3, 6, 5];
    let uniform = [[0.25, 0.25], [0.75, 0.75]].map(top_left).to_vec();
    cage.uvs = vec![
        CageUv {
            values: CageValues::Vertex(on_points),
            set: 0,
            faces: vec![0, 1],
        },
        CageUv {
            values: CageValues::Linear(of_second(st.to_vec(), corners)),
            set: 0,
            faces: vec![2, 3],
        },
        CageUv {
            values: CageValues::Linear(FaceVarying {
                values: [vec![Vec2::ZERO], uniform].concat(),
                indices: [vec![1; 4], vec![2; 4], vec![0; 16]].concat(),
            }),
            set: 1,
            faces: vec![0, 1],
        },
        CageUv {
            values: CageValues::Linear(of_second(vec![top_left([0.5, 0.25])], vec![1; 8])),
            set: 1,
            faces: vec![2, 3],
        },
    ];
    let (b, _) = cook_one(Source::Subd {
        cage,
        materials: vec![material(&a, "u/material/default")],
        settings: Default::default(),
    })
    .unwrap();
    let (usd, built) = (uv_samples(&a, "u/subd"), uv_samples(&b, "u/subd"));
    assert_eq!(usd.len(), 6 * 9);
    for (x, y) in usd.iter().zip(&built) {
        assert_eq!(x.0, y.0);
        let e = (0..2).flat_map(|s| (0..2).map(move |k| (s, k)));
        let e = e.fold(0.0f32, |m, (s, k)| m.max((x.1[s][k] - y.1[s][k]).abs()));
        assert!(e < 1e-6, "{x:?} {y:?}");
    }
    // The curved mesh's points smooth off their control values; the flat mesh's are bilinear.
    let middle = |face: u32| usd.iter().filter(|s| s.0 == face).nth(4).unwrap().1[0];
    let (curved, flat) = (middle(0), middle(2));
    assert_ne!(curved, flat);
    assert!(
        usd.iter()
            .filter(|s| s.0 >= 4)
            .all(|s| s.1 == [[0.0; 2]; 2])
    );
}

/// The limit positions, uvs and colors of every face of a subdivision cage entry on a $3 \times 3$
/// grid.
fn limit_samples(a: &Archive, name: &str) -> Vec<LimitSample> {
    use orr_pack::subd::{Page, SubdInfo};
    let info = SubdInfo::parse(&blob(a, name, 0)).unwrap();
    let mut out = Vec::new();
    for p in &info.pages {
        let page = Page::parse(&blob(a, name, p.blob as usize)).unwrap();
        let (points, values) = (page.points(&info.points), page.value_points(&info.values));
        for (f, face) in page.faces.iter().enumerate() {
            for u in [0.0, 0.5, 1.0] {
                for v in [0.0, 0.5, 1.0] {
                    let l = page.limit(f, u, v, &points).unwrap();
                    let uv = page.limit_uv(f, u, v, 0, &values);
                    let color = page.limit_color(f, u, v, &values).unwrap();
                    out.push((face.ptex, l.position, uv, color));
                }
            }
        }
    }
    out.sort_by_key(|s| s.0);
    out
}

#[test]
fn usd_cages_cook_the_surface_of_the_same_cage_built_in_memory() {
    use orr_cook::{
        Boundary, CageInput, CageUv, CageValues, Corner, Crease, FaceVarying, Subdivision, UvLinear,
    };
    use orr_math::{Vec2, Vec3};
    let d = fresh("usd-cage");
    std::fs::write(d.join("cage.usda"), CAGE).unwrap();
    let settings = UsdSettings {
        subdivision: Subdivision::Cage,
        ..UsdSettings::default()
    };
    let (a, _) = usd(&d.join("cage.usda"), settings).unwrap();

    // One model: the floor's mesh, then the box's cage, their sections in that order.
    let model = ModelInfo::parse(&blob(&a, "u", 0)).unwrap();
    assert_eq!(model.header.mesh, AssetId::from_name("u/mesh"));
    assert_eq!(model.header.subd, AssetId::from_name("u/subd"));
    let (la, lb) = (
        AssetId::from_name(
            &MaterialName::new(MaterialBase::Path("/World/Looks/A".into())).entry("u"),
        ),
        AssetId::from_name(
            &MaterialName::new(MaterialBase::Path("/World/Looks/B".into())).entry("u"),
        ),
    );
    assert_eq!(model.materials, [la, la, lb]);

    // The same cage in scene space (Y up, meters), uvs with v flipped.
    let points = [-1.0f32, 1.0];
    let positions = Vec::from_fn(8, |i| {
        let p = [points[i & 1], points[(i >> 1) & 1], points[(i >> 2) & 1]];
        Vec3::new(p[0], p[2], -p[1])
    });
    let st = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]];
    let corners: [u32; 24] = [
        0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5,
    ];
    let mut uv_indices = [0, 1, 2, 3].repeat(6);
    uv_indices[19] = 4;
    let cage = CageInput {
        positions,
        face_counts: vec![4; 6],
        face_indices: corners.to_vec(),
        face_sections: vec![1, 1, 0, 0, 0, 0],
        creases: vec![
            Crease {
                edge: [0, 1],
                sharpness: 2.0,
            },
            Crease {
                edge: [1, 3],
                sharpness: 2.0,
            },
        ],
        corners: vec![Corner {
            point: 7,
            sharpness: 10.0,
        }],
        holes: vec![5],
        uvs: vec![CageUv {
            values: CageValues::FaceVarying(FaceVarying {
                values: st.iter().map(|&[u, v]| Vec2::new(u, 1.0 - v)).collect(),
                indices: uv_indices,
            }),
            set: 0,
            faces: Vec::new(),
        }],
        colors: Vec::new(),
        left_handed: false,
        boundary: Boundary::Edges,
        uv_linear: UvLinear::Boundaries,
        smooth_triangles: false,
    };
    let (b, _) = cook_one(Source::Subd {
        cage,
        materials: vec![
            material(
                &a,
                &MaterialName::new(MaterialBase::Path("/World/Looks/A".into())).entry("u"),
            ),
            material(
                &a,
                &MaterialName::new(MaterialBase::Path("/World/Looks/B".into())).entry("u"),
            ),
        ],
        settings: Default::default(),
    })
    .unwrap();
    let (usd, built) = (limit_samples(&a, "u/subd"), limit_samples(&b, "u/subd"));
    assert_eq!(usd.len(), 5 * 9, "the hole cooks no face");
    for (x, y) in usd.iter().zip(&built) {
        assert_eq!(x.0, y.0);
        assert!(
            (0..3).all(|k| (x.1[k] - y.1[k]).abs() < 1e-6),
            "{x:?} {y:?}"
        );
        let (p, q) = (x.2.unwrap(), y.2.unwrap());
        assert!((0..2).all(|k| (p[k] - q[k]).abs() < 1e-6), "{x:?} {y:?}");
    }
}

/// Each primvar lands in the channels its reader took, under the rule its interpolation asks
/// for, on the faces that read it, in the order the flipped faces hold their corners.
#[test]
fn usd_cages_carry_primvars_by_their_interpolation_as_the_same_cage_built_in_memory() {
    use orr_cook::{CageColor, CageInput, CageValues, FaceVarying, Subdivision};
    use orr_math::{Vec3, Vec4};
    let d = fresh("usd-cage-colors");
    std::fs::write(d.join("cage.usda"), PAINTED_CAGE).unwrap();
    let settings = UsdSettings {
        subdivision: Subdivision::Cage,
        ..UsdSettings::default()
    };
    let (a, report) = usd(&d.join("cage.usda"), settings).unwrap();
    assert!(report.assets[0].warnings.is_empty(), "{report:?}");

    let rgb = |c: [f32; 3]| Vec4::new(c[0], c[1], c[2], 0.0);
    let paint = [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
    ];
    let black = [0.0; 3];
    let tint = [
        [1.0, 0.0, 0.0],
        black,
        [0.0, 1.0, 0.0],
        black,
        [0.0, 0.0, 1.0],
        black,
        [1.0, 1.0, 0.0],
        black,
        [0.0, 1.0, 1.0],
    ];
    let corners = vec![0, 1, 4, 3, 1, 2, 5, 4, 3, 4, 7, 6, 4, 5, 8, 7];
    let fade = [0.25, 0.5, 0.75, 1.0].map(|f| Vec4::new(0.0, 0.0, 0.0, f));
    let cage = CageInput {
        positions: Vec::from_fn(9, |i| {
            let y = if i == 4 { 0.5 } else { 0.0 };
            Vec3::new((i % 3) as f32, y, (i / 3) as f32)
        }),
        face_counts: vec![4; 4],
        face_indices: corners.clone(),
        face_sections: vec![0, 1, 0, 1],
        colors: vec![
            CageColor {
                values: CageValues::Vertex(paint.map(rgb).to_vec()),
                channels: 0b0111,
                faces: vec![0, 2],
            },
            CageColor {
                values: CageValues::FaceVarying(FaceVarying {
                    values: fade.to_vec(),
                    indices: vec![0, 1, 1, 0, 1, 2, 2, 1, 3, 3, 2, 2, 3, 2, 2, 3],
                }),
                channels: 0b1000,
                faces: vec![0, 2],
            },
            CageColor {
                values: CageValues::Linear(FaceVarying {
                    values: tint.map(rgb).to_vec(),
                    indices: corners,
                }),
                channels: 0b0111,
                faces: vec![1, 3],
            },
        ],
        left_handed: true,
        ..CageInput::default()
    };
    let (b, _) = cook_one(Source::Subd {
        cage,
        materials: vec![
            material(
                &a,
                &MaterialName::new(MaterialBase::Path("/Looks/M".into())).entry("u"),
            ),
            material(
                &a,
                &MaterialName::new(MaterialBase::Path("/Looks/N".into())).entry("u"),
            ),
        ],
        settings: Default::default(),
    })
    .unwrap();
    let (usd, built) = (limit_samples(&a, "u/subd"), limit_samples(&b, "u/subd"));
    assert_eq!(usd.len(), 4 * 9);
    for (x, y) in usd.iter().zip(&built) {
        assert_eq!(x.0, y.0);
        assert!(
            (0..4).all(|k| (x.3[k] - y.3[k]).abs() < 1e-6),
            "{x:?} {y:?}"
        );
    }
    // The faces of `M` read all four channels and those of `N` read 1 in the fourth.
    assert!(usd.iter().any(|s| s.3[3] == 1.0));
    assert!(usd.iter().any(|s| s.3[3] < 0.9));
}

/// Two collections that overlap make four partitions, each on pages of its own: what neither
/// holds, what one holds, the other, and both. An instancer's copies follow the instancer's
/// membership, and a group carries its prim's attributes with their types. A moving prim heads
/// a rig in each partition whose meshes it moves, each listed as posed under a name of its
/// own, and copies hung from it are on pages the consumer places. With a selection, each
/// selected model stands once where its prim does, on its prim's partition's pages.
#[test]
fn collections_split_a_stage_into_partitions() {
    use orr_cook::{GroupSpec, NodeSelect};
    use orr_math::{IVec3, Mat4, Vec3};
    use orr_pack::instance::InstancePageInfo;
    use orr_pack::layout::{AttributeValue, LayoutInfo};
    use orr_pack::names::{self, ModelBase};

    let d = fresh("usd-collections");
    let path = d.join("stage.usda");
    let tri = |name: &str, x: i32| {
        format!(
            r#"    def Mesh "{name}"
    {{
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [({x}, 0, 0), ({x}, 1, 0), ({x}, 0, 1)]
        uniform token subdivisionScheme = "none"
    }}
"#
        )
    };
    let stage = format!(
        r#"#usda 1.0
(
    metersPerUnit = 0.01
    upAxis = "Z"
)

class "Protos"
{{
{flame}}}

def Xform "World"
{{
{base}{night}{candle}
    def Xform "Both"
    {{
        double3 xformOp:translate = (0, 20, 7)
        uniform token[] xformOpOrder = ["xformOp:translate"]
{both}    }}

    def PointInstancer "Flames"
    {{
        rel prototypes = [</Protos/Flame>]
        int[] protoIndices = [0, 0]
        point3f[] positions = [(10, 0, 0), (20, 0, 0)]
    }}

    def Xform "Spinner"
    {{
        double3 xformOp:translate.timeSamples = {{ 0: (0, 0, 0), 10: (0, 5, 0) }}
        uniform token[] xformOpOrder = ["xformOp:translate"]
{day}{lamp}
        def PointInstancer "Sparks"
        {{
            rel prototypes = [</Protos/Flame>]
            int[] protoIndices = [0, 0, 0]
            point3f[] positions = [(0, 1, 0), (0, 2, 0), (0, 3, 0)]
        }}
    }}
}}

def Scope "Layers"
{{
    def Scope "Night" (
        prepend apiSchemas = ["CollectionAPI:members"]
    )
    {{
        rel collection:members:includes = [</World/Night>, </World/Both>, </World/Spinner/Lamp>]
        token dataLayer:initialState = "activated"
        int dataLayer:order = 2
        token[] dataLayer:tags = ["street", "lamp"]
        int2 dataLayer:cell = (3, -4)
        float other = 1
    }}

    def Scope "Candles" (
        prepend apiSchemas = ["CollectionAPI:members"]
    )
    {{
        rel collection:members:includes = [
            </World/Candle>, </World/Both>, </World/Flames>, </World/Spinner/Sparks>
        ]
    }}
}}
"#,
        flame = tri("Flame", 0),
        base = tri("Base", 1),
        night = tri("Night", 2),
        candle = tri("Candle", 3),
        both = tri("Shape", 4),
        day = tri("Day", 5),
        lamp = tri("Lamp", 6),
    );
    std::fs::write(&path, stage).unwrap();
    let group = |prim: &str, attributes: &[&str]| GroupSpec {
        prim: prim.into(),
        collection: "members".into(),
        attributes: attributes.iter().map(|&a| a.into()).collect(),
    };
    let settings = UsdSettings {
        groups: vec![
            group("/Layers/Night", &["dataLayer"]),
            group("/Layers/Candles", &[]),
        ],
        ..UsdSettings::default()
    };
    let (a, _) = usd(&path, settings.clone()).unwrap();
    let info = LayoutInfo::parse(&blob(&a, &names::layout("u"), 0)).unwrap();

    let names: Vec<&str> = info.groups.iter().map(|g| g.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "/Layers/Night.collection:members",
            "/Layers/Candles.collection:members"
        ]
    );
    let night: Vec<(&str, &AttributeValue)> = info.groups[0]
        .attributes
        .iter()
        .map(|at| (at.name.as_str(), &at.value))
        .collect();
    assert_eq!(night.len(), 4, "only the named namespace: {night:?}");
    assert!(night.contains(&(
        "dataLayer:initialState",
        &AttributeValue::Token("activated".into())
    )));
    assert!(night.contains(&("dataLayer:order", &AttributeValue::Int(2))));
    assert!(night.contains(&(
        "dataLayer:tags",
        &AttributeValue::TokenArray(vec!["street".into(), "lamp".into()])
    )));
    assert!(night.contains(&("dataLayer:cell", &AttributeValue::Int2([3, -4]))));
    assert!(info.groups[1].attributes.is_empty());

    // Per partition, by its groups: the models its sources' pages place, with their copies.
    let model = |p: Option<u32>| match p {
        None => AssetId::from_name(&ModelName::WHOLE.entry("u")),
        Some(p) => AssetId::from_name(&ModelName::new(ModelBase::Partition(p)).entry("u")),
    };
    let flame = AssetId::from_name(&ModelName::source("Flame").entry("u"));
    let pages: Vec<(AssetId, InstancePageInfo)> = a
        .entries()
        .iter()
        .filter(|e| e.class == Class::InstancePage as u16)
        .map(|e| {
            (
                e.id,
                InstancePageInfo::parse(&entry_blob(&a, e, 0)).unwrap(),
            )
        })
        .collect();
    let mut seen_pages = Vec::new();
    let mut by_groups = std::collections::BTreeMap::new();
    let mut hung = Vec::new();
    let spinner = ModelName::source("Spinner");
    for (p, part) in info.partitions.iter().enumerate() {
        let mut placed: Vec<(AssetId, u16)> = Vec::new();
        for (id, info) in &pages {
            let plain = part.sources.contains(&info.header.source);
            if plain || part.posed_sources.contains(&info.header.source) {
                seen_pages.push(*id);
            }
            if plain {
                assert_eq!(info.header.frame_skeleton, AssetId::NONE);
                placed.extend(info.prototypes.iter().map(|q| (q.model, q.records)));
            } else if part.posed_sources.contains(&info.header.source) {
                let rig = spinner.with(Derived::Partition(p as u32)).skeleton("u");
                assert_eq!(info.header.frame_skeleton, AssetId::from_name(&rig));
                hung.extend(
                    info.prototypes
                        .iter()
                        .map(|q| (part.groups.clone(), q.model, q.records)),
                );
            }
        }
        placed.sort();
        let whole = model((p != 0).then_some(p as u32));
        let rig = match p {
            0 => spinner.clone(),
            p => spinner.with(Derived::Partition(p as u32)),
        };
        let posed = vec![AssetId::from_name(&rig.entry("u"))];
        let moved = matches!(part.groups.as_slice(), [] | [0]);
        assert_eq!(
            part.posed,
            if moved { posed } else { Vec::new() },
            "{:?}",
            part.groups
        );
        by_groups.insert(part.groups.clone(), (whole, placed));
    }
    assert_eq!(
        hung,
        [(vec![1], flame, 3)],
        "copies hung from the rig are posed"
    );
    let only = |m: AssetId| vec![(m, 1)];
    let (whole, placed) = &by_groups[&vec![]];
    assert_eq!(placed, &only(*whole));
    assert_eq!(*whole, model(None));
    assert_eq!(by_groups[&vec![0]].1, only(by_groups[&vec![0]].0));
    assert_eq!(by_groups[&vec![0, 1]].1, only(by_groups[&vec![0, 1]].0));
    let (candles, placed) = &by_groups[&vec![1]];
    let mut want = vec![(*candles, 1), (flame, 2)];
    want.sort();
    assert_eq!(
        placed, &want,
        "the instancer's copies follow its membership"
    );
    assert_eq!(by_groups.len(), 4);

    let mut all: Vec<AssetId> = pages.iter().map(|p| p.0).collect();
    all.sort();
    seen_pages.sort();
    assert_eq!(seen_pages, all, "every page in exactly one partition");

    let select = |node: &str| NodeSelect { node: node.into() };
    let selecting = UsdSettings {
        models: vec![select("Both"), select("Spinner")],
        ..settings
    };
    let (a, _) = usd(&path, selecting).unwrap();
    let info = LayoutInfo::parse(&blob(&a, &names::layout("u"), 0)).unwrap();
    let both = ModelName::source("Both");
    let ids = [both.clone(), spinner].map(|m| AssetId::from_name(&m.entry("u")));
    // Per copy of a selected model: its partition's groups, whether its page is posed, the
    // skeleton it hangs from and where it stands.
    let mut copies = Vec::new();
    for page in a
        .entries()
        .iter()
        .filter(|e| e.class == Class::InstancePage as u16)
    {
        let (head, body) = (entry_blob(&a, page, 0), entry_blob(&a, page, 1));
        let page = InstancePageInfo::parse(&head).unwrap();
        let source = page.header.source;
        let part = info
            .partitions
            .iter()
            .find(|p| p.sources.contains(&source) || p.posed_sources.contains(&source));
        let part = part.expect("every page in a partition");
        let (cell, records) = orr_pack::instance::decode(&head, &body).unwrap();
        for (k, mut m) in records {
            let model = page.prototypes[usize::from(k)].model;
            if let Some(i) = ids.iter().position(|&id| id == model) {
                m.translation += IVec3::from(cell).as_vec3() * 256.0;
                let posed = part.posed_sources.contains(&source);
                let frame = page.header.frame_skeleton;
                copies.push((i, part.groups.clone(), posed, frame, Mat4::from(m)));
            }
        }
    }
    copies.sort_by_key(|c| c.0);
    let [
        (0, groups, false, AssetId::NONE, placed),
        (1, hung, true, frame, _),
    ] = &copies[..]
    else {
        panic!("one copy of each selected model: {copies:?}");
    };
    assert_eq!(groups, &[0, 1], "Both stands in what both groups hold");
    assert_eq!(hung, &Vec::<u32>::new());
    let rig = ModelName::source("/World/Spinner").skeleton("u");
    assert_eq!(
        *frame,
        AssetId::from_name(&rig),
        "Spinner hangs from its own xform's rig"
    );
    let corners = triangles(&a, &both.mesh("u")).1[0].0;
    for p in [Vec3::ZERO, Vec3::Y, Vec3::Z] {
        // The mesh's points, then Both's offset; then meters, Y up.
        let s = (p + Vec3::new(4.0, 0.0, 0.0) + Vec3::new(0.0, 20.0, 7.0)) / 100.0;
        let want = Vec3::new(s.x, s.z, -s.y);
        assert!(
            corners
                .iter()
                .any(|&c| placed.transform_point3(c.into()).abs_diff_eq(want, 1e-3)),
            "{want} not reached: {:?}",
            corners.map(|c| placed.transform_point3(c.into()))
        );
    }
}

/// UsdLux lights cook into their partitions' layout records in scene space, each value as the
/// UsdLux schema (OpenUSD v26.05 `usdLux/schema.usda`) defines it: luminance
/// $\mathit{intensity} \cdot 2^{\mathit{exposure}} \cdot \mathit{color}$, divided under `normalize`
/// by the world-space area (a sphere's $4\pi r^2$, a rect's
/// $\mathit{width} \times \mathit{height}$) or a distant light's $\pi \sin^2 \theta_\mathrm{max}$;
/// a sphere emits that luminance over its disc $\pi r^2$; lights emit along their −Z axis; a
/// DistantLight's `angle` is a diameter in degrees; `ShapingAPI` takes its fallbacks where applied;
/// a normalized sphere of radius 0 is the point every larger one is from afar; `colorTemperature`
/// is white at 6500 K; ShadowAPI's `shadow:enable` turns shadows off. Colors convert to linear
/// Rec.2020 from the space `UsdColorSpaceAPI` resolves for them (`pxr/usd/usd/schema.usda`): an
/// attribute's own `colorSpace` over its prim's or an ancestor's `colorSpace:name`. Invisible
/// lights are not cooked, a light in a group lands in its partition, and a prototype's light lands
/// once per copy.
#[test]
fn usd_lights_cook_into_layout_records_as_usdlux_defines_them() {
    use orr_color::RgbPrimaries;
    use orr_cook::GroupSpec;
    use orr_math::Vec3;
    use orr_pack::layout::{LayoutInfo, LightSource, ShapingSource};
    use orr_pack::names;
    use std::f64::consts::PI;

    let d = fresh("usd-lights");
    let path = d.join("stage.usda");
    let light = |ty: &str, name: &str, at: [i32; 3], api: &str, body: &str| {
        format!(
            r#"        def {ty} "{name}" (
            prepend apiSchemas = [{api}]
        )
        {{
            double3 xformOp:translate = ({}, {}, {})
            uniform token[] xformOpOrder = ["xformOp:translate"]
{body}        }}
"#,
            at[0], at[1], at[2]
        )
    };
    let lights = [
        light(
            "DistantLight",
            "Sun",
            [0, 0, 0],
            "",
            "            float inputs:angle = 2\n            float inputs:intensity = 1000\n            \
             float inputs:exposure = 1\n            bool inputs:normalize = 1\n            \
             color3f inputs:color = (1, 0.9, 0.8)\n",
        ),
        light(
            "DistantLight",
            "Moon",
            [0, 0, 0],
            "",
            "            float inputs:angle = 1\n            float inputs:intensity = 3\n",
        ),
        light(
            "SphereLight",
            "Spot",
            [10, 20, 30],
            r#""ShapingAPI""#,
            "            float inputs:radius = 10\n            float inputs:intensity = 400\n            \
             bool inputs:normalize = 1\n            \
             color3f inputs:color = (1, 0.5, 0.25) (colorSpace = \"lin_rec709_scene\")\n            \
             float inputs:shaping:cone:angle = 40\n            float inputs:shaping:cone:softness = 1.5\n            \
             float inputs:shaping:focus = 2\n            color3f inputs:shaping:focusTint = (0.1, 0.2, 0.3)\n",
        ),
        light(
            "SphereLight",
            "Bulb",
            [-40, 0, 0],
            r#""ShadowAPI""#,
            "            float inputs:radius = 20\n            float inputs:intensity = 5\n            \
             float inputs:exposure = -1\n            bool inputs:shadow:enable = 0\n            \
             bool inputs:enableColorTemperature = 1\n",
        ),
        light(
            "SphereLight",
            "Pin",
            [0, 60, 0],
            r#""ShapingAPI""#,
            "            float inputs:radius = 5\n            float inputs:intensity = 12\n            \
             bool inputs:normalize = 1\n            bool treatAsPoint = 1\n            \
             float inputs:shaping:focus = -3\n",
        ),
        light(
            "SphereLight",
            "Dot",
            [0, 0, 90],
            "",
            "            float inputs:radius = 0\n            float inputs:intensity = 7\n",
        ),
        light(
            "SphereLight",
            "Spark",
            [0, 0, 95],
            "",
            "            float inputs:radius = 0\n            float inputs:intensity = 8\n            \
             bool inputs:normalize = 1\n",
        ),
        light(
            "RectLight",
            "Panel",
            [5, 5, 5],
            "",
            "            float inputs:width = 40\n            float inputs:height = 20\n            \
             float inputs:intensity = 50\n            bool inputs:normalize = 1\n",
        ),
        light(
            "SphereLight",
            "Hidden",
            [0, 0, 0],
            "",
            "            token visibility = \"invisible\"\n",
        ),
        light("SphereLight", "Lamp", [1, 2, 3], "", ""),
    ]
    .concat();
    let stage = format!(
        r#"#usda 1.0
(
    metersPerUnit = 0.01
    upAxis = "Z"
)

class "Protos"
{{
    def Xform "Lantern"
    {{
        def Mesh "Body"
        {{
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 0, 0), (0, 1, 0), (0, 0, 1)]
            uniform token subdivisionScheme = "none"
        }}

        def SphereLight "Flame"
        {{
            double3 xformOp:translate = (0, 0, 10)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            float inputs:radius = 1
            float inputs:intensity = 4
        }}
    }}
}}

def Xform "World"
{{
    def Mesh "Floor"
    {{
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        uniform token subdivisionScheme = "none"
    }}

    def Xform "Rig" (
        prepend apiSchemas = ["ColorSpaceAPI"]
    )
    {{
        uniform token colorSpace:name = "lin_ap1_scene"
        double3 xformOp:translate = (100, -50, 200)
        double3 xformOp:rotateXYZ = (30, 0, 90)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
{lights}    }}

    def PointInstancer "Lanterns"
    {{
        rel prototypes = [</Protos/Lantern>]
        int[] protoIndices = [0, 0]
        point3f[] positions = [(0, 0, 0), (100, 0, 0)]
    }}
}}

def Scope "Night" (
    prepend apiSchemas = ["CollectionAPI:members"]
)
{{
    rel collection:members:includes = [</World/Rig/Lamp>]
}}
"#
    );
    std::fs::write(&path, stage).unwrap();
    let settings = UsdSettings {
        groups: vec![GroupSpec {
            prim: "/Night".into(),
            collection: "members".into(),
            attributes: Vec::new(),
        }],
        ..UsdSettings::default()
    };
    let (a, _) = usd(&path, settings).unwrap();
    let info = LayoutInfo::parse(&blob(&a, &names::layout("u"), 0)).unwrap();

    // Stage space to scene space, with the rig's transform for its lights.
    let s = stage_to_scene();
    let rig = s
        * DMat4::from_translation(DVec3::new(100.0, -50.0, 200.0))
        * DMat4::from_rotation_z(90f64.to_radians())
        * DMat4::from_rotation_x(30f64.to_radians());
    let at = |p: [f64; 3]| rig.transform_point3(DVec3::from_array(p));
    let axis = rig.transform_vector3(DVec3::NEG_Z).normalize().as_vec3();
    // The rig's lights are in ACEScg, and the spot's color in linear Rec.709.
    let rec2020 = |from: RgbPrimaries| from.matrix_to(RgbPrimaries::REC2020);
    let (ap1, rec709) = (
        rec2020(RgbPrimaries::ACES_CG),
        rec2020(RgbPrimaries::REC709),
    );
    let rgb = |c: [f64; 3], k: f64| (ap1 * DVec3::from_array(c) * k).as_vec3();
    let deg = |x: f64| x.to_radians() as f32;
    let shaped = |cone: f64, softness: f32, focus: f32, tint: Vec3| ShapingSource {
        axis,
        cone_angle: deg(cone),
        cone_softness: softness,
        focus,
        focus_tint: tint,
    };
    let lantern = |x: f64| LightSource::Sphere {
        position: s.transform_point3(DVec3::new(x, 0.0, 10.0)),
        radius: 0.01,
        intensity: rgb([1.0; 3], 4.0 * PI * 0.01f64.powi(2)),
        shaping: None,
        shadows: true,
    };
    let want = vec![
        // 2^1 x 1000 lux with normalize, over a 1 deg angular radius.
        LightSource::Directional {
            direction_to_light: -axis,
            illuminance: rgb([1.0, 0.9, 0.8], 2000.0),
            angular_radius: deg(1.0),
        },
        // Without normalize, 3 nits over the disc: 3 π sin²(0.5 deg) lux.
        LightSource::Directional {
            direction_to_light: -axis,
            illuminance: rgb([1.0; 3], 3.0 * PI * 0.5f64.to_radians().sin().powi(2)),
            angular_radius: deg(0.5),
        },
        // 400 nits over its area 4π (0.1 m)², seen over its disc π (0.1 m)²; softness clamps.
        LightSource::Sphere {
            position: at([10.0, 20.0, 30.0]),
            radius: 0.1,
            intensity: (rec709
                * DVec3::new(1.0, 0.5, 0.25)
                * (400.0 / (4.0 * PI * 0.01) * PI * 0.01))
                .as_vec3(),
            shaping: Some(shaped(40.0, 1.0, 2.0, rgb([0.1, 0.2, 0.3], 1.0))),
            shadows: true,
        },
        // Surfaces cast no shadow from it, and its fallback colorTemperature, 6500 K, is white.
        LightSource::Sphere {
            position: at([-40.0, 0.0, 0.0]),
            radius: 0.2,
            intensity: rgb([1.0; 3], 5.0 * 0.5 * PI * 0.04),
            shaping: None,
            shadows: false,
        },
        // The sphere it stands for, 12 nits over 4π (0.05 m)² seen over π (0.05 m)²; the
        // fallback cone, and a negative focus ignored.
        LightSource::Point {
            position: at([0.0, 60.0, 0.0]),
            intensity: rgb([1.0; 3], 12.0 / 4.0),
            shaping: Some(shaped(90.0, 0.0, 0.0, Vec3::ZERO)),
            shadows: true,
        },
        // A sphere of no area emits nothing without normalize.
        LightSource::Point {
            position: at([0.0, 0.0, 90.0]),
            intensity: Vec3::ZERO,
            shaping: None,
            shadows: true,
        },
        // Normalized, the quarter of its emission every larger sphere gives.
        LightSource::Point {
            position: at([0.0, 0.0, 95.0]),
            intensity: rgb([1.0; 3], 8.0 / 4.0),
            shaping: None,
            shadows: true,
        },
    ];
    // Each light is named by its prim path; the copies a point instancer places of a
    // prototype's light share the prototype light's.
    let names: Vec<&str> = info.partitions[0]
        .lights
        .iter()
        .map(|l| l.name.as_str())
        .collect();
    let rig_lights = [
        "Sun", "Moon", "Spot", "Bulb", "Pin", "Dot", "Spark", "Panel",
    ];
    let want_names: Vec<String> = rig_lights
        .iter()
        .map(|n| format!("/World/Rig/{n}"))
        .chain(std::iter::repeat_n("/Protos/Lantern/Flame".to_owned(), 2))
        .collect();
    assert_eq!(names, want_names);
    let lights: Vec<LightSource> = info.partitions[0].lights.iter().map(|l| l.light).collect();
    assert_eq!(lights.len(), want.len() + 3, "{lights:#?}");
    let close = |a: Vec3, b: Vec3| close(a, b);
    for (got, want) in lights.iter().zip(&want) {
        assert!(
            same_light(got, want),
            "{got:#?}
want {want:#?}"
        );
    }
    // A 40 x 20 cm rect, 50 nits over its 0.08 m², emitting along its −Z axis.
    let LightSource::Rect {
        center,
        edge_x,
        edge_y,
        luminance,
        shaping: None,
        shadows: true,
    } = lights[want.len()]
    else {
        panic!("a rect: {:?}", lights[want.len()]);
    };
    assert!(center.abs_diff_eq(at([5.0, 5.0, 5.0]), 1e-9));
    let x = rig.transform_vector3(DVec3::new(40.0, 0.0, 0.0)).as_vec3();
    assert!(close(edge_x, x), "{edge_x} {x}");
    assert!((edge_y.length() - 0.2).abs() < 1e-6);
    assert!(edge_y.dot(x).abs() < 1e-6);
    assert!(close(edge_x.cross(edge_y).normalize(), axis));
    assert!(close(luminance, Vec3::splat(50.0 / 0.08)));
    // Each copy of the lantern places its flame.
    for (got, x) in lights[want.len() + 1..].iter().zip([0.0, 100.0]) {
        let want = lantern(x);
        assert!(
            same_light(got, &want),
            "{got:#?}
want {want:#?}"
        );
    }
    // The lamp is in the group's partition, at its fallback intensity of 1 nit over a radius of
    // 0.5 cm.
    let night = info.partitions.iter().find(|p| p.groups == [0]).unwrap();
    assert_eq!(
        night.lights.len(),
        1,
        "one lamp in the group: {:?}",
        night.lights
    );
    assert_eq!(night.lights[0].name, "/World/Rig/Lamp");
    let [
        LightSource::Sphere {
            position,
            radius,
            intensity,
            shaping: None,
            shadows: true,
        },
    ] = [night.lights[0].light]
    else {
        panic!("one lamp in the group: {:?}", night.lights);
    };
    assert!(position.abs_diff_eq(at([1.0, 2.0, 3.0]), 1e-9));
    assert!((radius - 0.005).abs() < 1e-9);
    assert!(close(
        intensity,
        Vec3::splat((PI * 0.005f64.powi(2)) as f32)
    ));
}

/// Linear Rec.709 `c`, the space a stage or document states, as the linear Rec.2020 of a cooked
/// material.
fn rec2020(c: [f32; 3]) -> [f32; 3] {
    orr_color::rec709_to_rec2020(c.map(f64::from))
        .as_vec3()
        .to_array()
}

fn close(a: orr_math::Vec3, b: orr_math::Vec3) -> bool {
    a.abs_diff_eq(b, 1e-5 * b.length().max(1.0))
}

fn same_light(got: &orr_pack::layout::LightSource, want: &orr_pack::layout::LightSource) -> bool {
    use orr_pack::layout::LightSource as L;
    match (got, want) {
        (
            L::Directional {
                direction_to_light: d,
                illuminance: e,
                angular_radius: r,
            },
            L::Directional {
                direction_to_light: wd,
                illuminance: we,
                angular_radius: wr,
            },
        ) => close(*d, *wd) && close(*e, *we) && (r - wr).abs() < 1e-6,
        (
            L::Sphere {
                position: p,
                radius: r,
                intensity: i,
                shaping: s,
                shadows: h,
            },
            L::Sphere {
                position: wp,
                radius: wr,
                intensity: wi,
                shaping: ws,
                shadows: wh,
            },
        ) => {
            p.abs_diff_eq(*wp, 1e-9)
                && (r - wr).abs() < 1e-6
                && close(*i, *wi)
                && same_shaping(s, ws)
                && h == wh
        }
        (
            L::Point {
                position: p,
                intensity: i,
                shaping: s,
                shadows: h,
            },
            L::Point {
                position: wp,
                intensity: wi,
                shaping: ws,
                shadows: wh,
            },
        ) => p.abs_diff_eq(*wp, 1e-9) && close(*i, *wi) && same_shaping(s, ws) && h == wh,
        _ => false,
    }
}

fn same_shaping(
    a: &Option<orr_pack::layout::ShapingSource>,
    b: &Option<orr_pack::layout::ShapingSource>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.axis.abs_diff_eq(b.axis, 1e-6)
                && (a.cone_angle - b.cone_angle).abs() < 1e-6
                && a.cone_softness == b.cone_softness
                && a.focus == b.focus
                && a.focus_tint.abs_diff_eq(b.focus_tint, 1e-7)
        }
        _ => false,
    }
}

/// UsdGeomCamera prims cook into their partitions' layout records as `usdGeom/schema.usda`
/// (OpenUSD v26.05) defines them: a camera looks down its −Z axis with +Y up whatever the
/// stage's `upAxis`; `clippingRange` and `focusDistance` are in scene units and `focalLength`
/// and the apertures in tenths of one (`UsdGeom_CameraUnits`), so the field of view is the same
/// at any `metersPerUnit` while the lengths follow it. A scale above a camera scales each length
/// along the camera's axis it lies on, as Hydra's view through the camera's world transform
/// does: the apertures along X and Y, the focal length, near plane and focus along Z.
/// Unauthored and blocked properties take the schema's fallbacks, and an `fStop` with no
/// `focusDistance` is no depth of field. An orthographic camera, one that sees no view and one
/// whose axes a scale skews or mirrors are not cooked, and they, a far plane other than the
/// fallback and the unfocused `fStop` warn.
#[test]
fn usd_cameras_cook_into_layout_records_as_usdgeom_defines_them() {
    use orr_pack::layout::{CameraFrame, CameraSource, LayoutInfo};
    use orr_pack::names;

    let stage = |meters_per_unit: f64, up: &str| {
        format!(
            r#"#usda 1.0
(
    metersPerUnit = {meters_per_unit}
    upAxis = "{up}"
)

def Xform "World"
{{
    def Mesh "Floor"
    {{
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        uniform token subdivisionScheme = "none"
    }}

    def Camera "Shot"
    {{
        double3 xformOp:translate = (10, 20, 30)
        double3 xformOp:rotateXYZ = (90, 0, 30)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
        float focalLength = 35
        float horizontalAperture = 36
        float verticalAperture = 24
        float2 clippingRange = (5, 1000000)
        float fStop = 2.8
        float focusDistance = 400
    }}

    def Camera "Default"
    {{
        float fStop = None
    }}

    def Camera "Blind"
    {{
        float focalLength = 0
    }}

    def Xform "Doubled"
    {{
        double3 xformOp:scale = (2, 2, 2)
        uniform token[] xformOpOrder = ["xformOp:scale"]

        def Camera "Far"
        {{
            float2 clippingRange = (1, 500)
            float focusDistance = 10
        }}
    }}

    def Camera "Plan"
    {{
        token projection = "orthographic"
    }}

    def Xform "Squashed"
    {{
        double3 xformOp:scale = (2, 1, 3)
        uniform token[] xformOpOrder = ["xformOp:scale"]

        def Camera "Wide"
        {{
            float fStop = 2.8
            float focusDistance = 10
        }}
    }}

    def Xform "Skewed"
    {{
        double3 xformOp:scale = (1, 3, 1)
        uniform token[] xformOpOrder = ["xformOp:scale"]

        def Camera "Turned"
        {{
            double xformOp:rotateZ = 30
            uniform token[] xformOpOrder = ["xformOp:rotateZ"]
        }}
    }}

    def Xform "Mirrored"
    {{
        double3 xformOp:scale = (-1, 1, 1)
        uniform token[] xformOpOrder = ["xformOp:scale"]

        def Camera "Flip"
        {{
        }}
    }}

    def Camera "Unfocused"
    {{
        float fStop = 2.8
    }}
}}
"#
        )
    };
    for (meters_per_unit, up) in [(0.01, "Z"), (1.0, "Y")] {
        let d = fresh(format!("usd-cameras-{up}"));
        let path = d.join("stage.usda");
        std::fs::write(&path, stage(meters_per_unit, up)).unwrap();
        let (a, report) = usd(&path, UsdSettings::default()).unwrap();
        let info = LayoutInfo::parse(&blob(&a, &names::layout("u"), 0)).unwrap();
        let cameras = &info.partitions[0].cameras;

        // Stage space to scene space: meters, Y up.
        let axes = match up {
            "Z" => DMat4::from_cols(DVec4::X, DVec4::NEG_Z, DVec4::Y, DVec4::W),
            _ => DMat4::IDENTITY,
        };
        let to_scene = DMat4::from_scale(DVec3::splat(meters_per_unit)) * axes;
        let shot = to_scene
            * DMat4::from_translation(DVec3::new(10.0, 20.0, 30.0))
            * DMat4::from_rotation_z(30f64.to_radians())
            * DMat4::from_rotation_x(90f64.to_radians());
        let rotation = |m: DMat4| {
            let l = DMat3::from_mat4(m);
            DQuat::from_mat3(&(l * (1.0 / l.x_axis.length()))).as_quat()
        };
        // A tenth of a scene unit, in meters.
        let lens = 0.1 * meters_per_unit;
        let want = [
            CameraSource {
                name: "/World/Shot".into(),
                position: shot.w_axis.truncate(),
                rotation: rotation(shot),
                near: (5.0 * meters_per_unit) as f32,
                frame: CameraFrame::Film {
                    focal_length: (35.0 * lens) as f32,
                    aperture: [(36.0 * lens) as f32, (24.0 * lens) as f32],
                    f_stop: 2.8,
                    focus_distance: (400.0 * meters_per_unit) as f32,
                },
            },
            // The fallbacks: 50 for the focal length, the 35 mm projector aperture, a near plane
            // of 1, and no depth of field.
            CameraSource {
                name: "/World/Default".into(),
                position: DVec3::ZERO,
                rotation: rotation(to_scene),
                near: meters_per_unit as f32,
                frame: CameraFrame::Film {
                    focal_length: (50.0 * lens) as f32,
                    aperture: [(20.955 * lens) as f32, (15.2908 * lens) as f32],
                    f_stop: 0.0,
                    focus_distance: 0.0,
                },
            },
            CameraSource {
                name: "/World/Doubled/Far".into(),
                position: DVec3::ZERO,
                rotation: rotation(to_scene),
                near: (2.0 * meters_per_unit) as f32,
                frame: CameraFrame::Film {
                    focal_length: (50.0 * 2.0 * lens) as f32,
                    aperture: [(20.955 * 2.0 * lens) as f32, (15.2908 * 2.0 * lens) as f32],
                    f_stop: 0.0,
                    focus_distance: (20.0 * meters_per_unit) as f32,
                },
            },
            // Twice as wide a film back, and three times the focal length, near plane and focus:
            // the view Hydra sees through the squashed transform. The lens opening scales as X
            // and Y do, by √2 in area, while the focal length triples.
            CameraSource {
                name: "/World/Squashed/Wide".into(),
                position: DVec3::ZERO,
                rotation: rotation(to_scene),
                near: (3.0 * meters_per_unit) as f32,
                frame: CameraFrame::Film {
                    focal_length: (50.0 * 3.0 * lens) as f32,
                    aperture: [(20.955 * 2.0 * lens) as f32, (15.2908 * lens) as f32],
                    f_stop: (2.8 * 3.0 / 2f64.sqrt()) as f32,
                    focus_distance: (30.0 * meters_per_unit) as f32,
                },
            },
            // An fStop with no focus plane is no depth of field, as hdPrman takes it.
            CameraSource {
                name: "/World/Unfocused".into(),
                position: DVec3::ZERO,
                rotation: rotation(to_scene),
                near: meters_per_unit as f32,
                frame: CameraFrame::Film {
                    focal_length: (50.0 * lens) as f32,
                    aperture: [(20.955 * lens) as f32, (15.2908 * lens) as f32],
                    f_stop: 0.0,
                    focus_distance: 0.0,
                },
            },
        ];
        assert_eq!(cameras.len(), want.len(), "{cameras:?}");
        for (c, w) in cameras.iter().zip(&want) {
            let close = |a: f32, b: f32| (a - b).abs() <= 1e-6 * b.abs().max(1.0);
            let film = |c: &CameraSource| match c.frame {
                CameraFrame::Film {
                    focal_length,
                    aperture,
                    f_stop,
                    focus_distance,
                } => [
                    focal_length,
                    aperture[0],
                    aperture[1],
                    f_stop,
                    focus_distance,
                ],
                CameraFrame::Fov { .. } => panic!("{} is no film back", c.name),
            };
            assert!(
                c.name == w.name
                    && c.position.abs_diff_eq(w.position, 1e-9)
                    && c.rotation.abs_diff_eq(w.rotation, 1e-6)
                    && close(c.near, w.near)
                    && film(c).iter().zip(film(w)).all(|(&a, b)| close(a, b)),
                "{c:?}\nwant {w:?}"
            );
        }
        // The shot's 24 / 35 film back and focal length see the same angle at any scale.
        let fov_y = cameras[0].frame.fov_y();
        assert!(
            (fov_y - 2.0 * (12f32 / 35.0).atan()).abs() < 1e-6,
            "{fov_y}"
        );
        let warnings = &report.assets[0].warnings;
        for (prim, says) in [
            ("/World/Plan", "projection orthographic"),
            ("/World/Blind", "sees no view"),
            ("/World/Doubled/Far", "far plane 500"),
            ("/World/Skewed/Turned", "skews"),
            ("/World/Mirrored/Flip", "mirrors"),
            ("/World/Unfocused", "no focus plane"),
            ("/World/Squashed/Wide", "ellipse"),
        ] {
            assert!(
                warnings
                    .iter()
                    .any(|w| w.starts_with(prim) && w.contains(says)),
                "no warning for {prim} that says {says}: {warnings:?}"
            );
        }
    }
}

/// A light input whose samples change over time fails the import by name, as a light's record
/// holds one value; samples that all hold one value cook.
#[test]
fn time_sampled_light_inputs_fail_by_name() {
    let d = fresh("usd-light-samples");
    let path = d.join("stage.usda");
    let stage = |samples: &str| {
        format!(
            r#"#usda 1.0
(
    metersPerUnit = 0.01
    upAxis = "Z"
)

def Xform "World"
{{
    def Mesh "Floor"
    {{
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        uniform token subdivisionScheme = "none"
    }}

    def SphereLight "Lamp"
    {{
        float inputs:intensity.timeSamples = {{ {samples} }}
    }}
}}
"#
        )
    };
    std::fs::write(&path, stage("0: 5, 10: 5")).unwrap();
    usd(&path, UsdSettings::default()).unwrap();
    std::fs::write(&path, stage("0: 5, 10: 50")).unwrap();
    let Err(error) = usd(&path, UsdSettings::default()) else {
        panic!("an intensity that changes over time cooked");
    };
    let error = error.to_string();
    assert!(
        error.contains("/World/Lamp inputs:intensity") && error.contains("sampled over time"),
        "{error}"
    );
}

/// A stage of `up` with the prims `domes` beside a mesh.
fn dome_stage(up: &str, domes: &str) -> String {
    format!(
        r#"#usda 1.0
(
    metersPerUnit = 0.01
    upAxis = "{up}"
)

def Xform "World"
{{
    def Mesh "Floor"
    {{
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        uniform token subdivisionScheme = "none"
    }}

{domes}
}}
"#
    )
}

/// A dome prim's name, type and own properties, and the turn from the dome's space to the scene's.
type DomePrim = (&'static str, &'static str, &'static str, DMat3);

/// Cooks a stage of `up` whose `domes` share one lit texture in `space`, a `colorSpace` metadatum
/// or nothing, after a dome without one. Each is an environment of its own, whose light adds to
/// the others': their texture as an environment map that a scene direction finds through the
/// record's rotation, where the OpenEXR latlong text the schema quotes puts it, times
/// $\mathit{intensity} \cdot 2^{\mathit{exposure}} \cdot \mathit{color}$. Latitude 0 looks along +Z
/// at longitude 0 and +X at $\pi/2$; the left column is longitude $+\pi$ and the top row latitude
/// $+\pi/2$, +Y. A texture several domes read cooks once, its texels in `primaries`.
fn check_domes(up: &str, domes: &[DomePrim], space: &str, primaries: orr_color::Primaries) {
    use orr_pack::layout::LayoutInfo;
    use orr_pack::names;
    use orr_pack::texture::{octahedral, vk};
    use std::f64::consts::PI;

    // Column quarters red, green, blue, white; the top eighth of rows yellow.
    let (w, h) = (64u32, 32u32);
    let texel = |x: u32, y: u32| -> [f32; 3] {
        if y < h / 8 {
            return [4.0, 4.0, 0.0];
        }
        match 4 * x / w {
            0 => [4.0, 0.0, 0.0],
            1 => [0.0, 4.0, 0.0],
            2 => [0.0, 0.0, 4.0],
            _ => [1.0, 1.0, 1.0],
        }
    };
    // The dome's own direction at latitude `lat`, longitude `lon`, and the column it reads.
    let exr =
        |lat: f64, lon: f64| DVec3::new(lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos());
    let quarters = [0.125, 0.375, 0.625, 0.875];
    let mut prims = String::from(
        "    def DomeLight \"Fill\"\n    {\n        float inputs:intensity = 3\n    }",
    );
    for (name, ty, properties, _) in domes {
        prims += &format!(
            r#"
    def {ty} "{name}"
    {{
        asset inputs:texture:file = @sky.hdr@{space}
        float inputs:intensity = 2
        float inputs:exposure = 1
        color3f inputs:color = (1, 0.5, 1)
        {properties}
    }}"#
        );
    }
    let d = fresh(format!("usd-domes-{up}"));
    write_hdr(&d.join("sky.hdr"), w, h, texel);
    let path = d.join("stage.usda");
    std::fs::write(&path, dome_stage(up, &prims)).unwrap();
    let (a, _) = usd(&path, UsdSettings::default()).unwrap();
    let info = LayoutInfo::parse(&blob(&a, &names::layout("u"), 0)).unwrap();
    let [fill, environments @ ..] = &info.partitions[0].environments[..] else {
        panic!("no environments");
    };
    assert_eq!(fill.texture, None);
    assert!(
        (fill.color - orr_math::Vec3::splat(3.0))
            .abs()
            .max_element()
            < 1e-5,
        "{}",
        fill.color
    );
    assert_eq!(environments.len(), domes.len());
    let map_name = names::environment("u", 0);
    assert!(
        a.find(AssetId::from_name(&names::environment("u", 1)))
            .is_none()
    );
    let (tex, levels) = texels::mips(&a, &map_name);
    assert_eq!(tex.header.primaries, primaries.id());
    let n = tex.header.width;
    assert_eq!(n, 1024);
    let map = texels::decode(vk::BC6H_UFLOAT, n, n, &levels[0][0]);
    let want_color = orr_color::rec709_to_rec2020(DVec3::new(1.0, 0.5, 1.0)) * 4.0;
    for (e, (name, _, _, to_scene)) in environments.iter().zip(domes) {
        assert_eq!(e.texture, Some(AssetId::from_name(&map_name)), "{name}");
        assert!(
            (e.color.as_dvec3() - want_color).abs().max_element() < 1e-5,
            "{name}: color {} for {want_color}",
            e.color
        );
        let rotation = e.rotation.as_dquat();
        let seen = |dome_dir: DVec3| {
            let scene = (*to_scene * dome_dir).normalize();
            let m = (rotation * scene).as_vec3().to_array();
            let [s, t] = octahedral::from_dir(m);
            let at = |c: f32| ((c * n as f32) as u32).min(n - 1);
            map[(at(t) * n + at(s)) as usize]
        };
        for (q, &u) in quarters.iter().enumerate() {
            let lon = PI - 2.0 * PI * u;
            let want = texel((u * f64::from(w)) as u32, h / 2);
            let got = seen(exr(0.0, lon));
            for c in 0..3 {
                assert!(
                    (got[c] - want[c]).abs() <= 0.05 * want[c].max(1.0),
                    "{name}: quarter {q} reads {got:?} for {want:?}"
                );
            }
        }
        let got = seen(exr(80f64.to_radians(), 0.3));
        assert!(
            got[0] > 3.0 && got[1] > 3.0 && got[2] < 0.5,
            "{name}: the top pole reads {got:?}"
        );
    }
}

/// UsdLux `DomeLight` and `DomeLight_1` cook into the layout's environments, turned by their
/// transforms ([`check_domes`]).
#[test]
fn usd_domes_cook_into_layout_environments_as_usdlux_defines_them() {
    let turn = "double xformOp:rotateY = 90
        uniform token[] xformOpOrder = [\"xformOp:rotateY\"]";
    let turned = DMat3::from_rotation_y(std::f64::consts::FRAC_PI_2);
    let domes = [
        ("Sky", "DomeLight", "", DMat3::IDENTITY),
        ("Turned", "DomeLight", turn, turned),
        ("Pole", "DomeLight_1", "", DMat3::IDENTITY),
    ];
    check_domes("Y", &domes, "", orr_color::Primaries::Rec709);
}

/// `DomeLight_1`'s `poleAxis` "scene" turns the dome alone to a Z-up stage's +Z, its longitude 0
/// to −Y; a `DomeLight` keeps +Y. The texture is in the space `UsdColorSpaceAPI` resolves for it.
#[test]
fn a_dome_in_a_z_up_stage_stands_on_its_pole_axis() {
    // Stage space to scene space, Y up.
    let z_up = DMat3::from_cols(DVec3::X, DVec3::NEG_Z, DVec3::Y);
    let on_z = z_up * DMat3::from_rotation_x(std::f64::consts::FRAC_PI_2);
    let pole_y = "uniform token poleAxis = \"Y\"";
    let domes = [
        ("Sky", "DomeLight", "", z_up),
        ("Pole", "DomeLight_1", "", on_z),
        ("PoleY", "DomeLight_1", pole_y, z_up),
    ];
    let space = " (colorSpace = \"lin_rec2020_scene\")";
    check_domes("Z", &domes, space, orr_color::Primaries::Rec2020);
}

/// What an environment's record has no term for fails, by name.
#[test]
fn a_dome_no_environment_can_state_fails_by_name() {
    let d = fresh("usd-domes-refused");
    write_hdr(&d.join("sky.hdr"), 4, 2, |_, _| [1.0; 3]);
    let path = d.join("stage.usda");
    for (dome, says) in [
        (
            "    def DomeLight \"Sky\"\n    {\n        token inputs:texture:format = \"angular\"\n    }",
            "/World/Sky: inputs:texture:format angular",
        ),
        (
            "    def DomeLight \"Sky\"\n    {\n        float inputs:diffuse = 0.5\n    }",
            "/World/Sky: inputs:diffuse",
        ),
        (
            "    def DomeLight \"Sky\"\n    {\n        double3 xformOp:scale = (-1, 1, 1)\n        \
             uniform token[] xformOpOrder = [\"xformOp:scale\"]\n    }",
            "/World/Sky: its transform mirrors",
        ),
        (
            "    def DomeLight \"Sky\"\n    {\n        asset inputs:texture:file = @sky.hdr@ \
             (colorSpace = \"no_such_space\")\n    }",
            "color space no_such_space",
        ),
        (
            "    def DomeLight \"Sky\"\n    {\n        asset inputs:texture:file = @gone.hdr@\n    }",
            "gone.hdr",
        ),
    ] {
        std::fs::write(&path, dome_stage("Y", dome)).unwrap();
        let Err(error) = usd(&path, UsdSettings::default()) else {
            panic!("{says}: cooked");
        };
        let error = error.to_string();
        assert!(error.contains(says), "{error}");
    }
}

fn write_hdr(path: &Path, w: u32, h: u32, f: impl Fn(u32, u32) -> [f32; 3]) {
    let px: Vec<image::Rgb<f32>> = (0..w * h).map(|i| image::Rgb(f(i % w, i / w))).collect();
    let file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    image::codecs::hdr::HdrEncoder::new(file)
        .encode(&px, w as usize, h as usize)
        .unwrap();
}
