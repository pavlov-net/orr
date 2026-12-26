//! One field of splats as `KHR_gaussian_splatting`, as gltfpack compresses it, and as USD's
//! `ParticleField3DGaussianSplat` cooks to the same entry and placement.

use std::path::PathBuf;

use orr_cook::{ArchiveSpec, AssetSpec, GltfSettings, Manifest, Source, UsdSettings};
use orr_math::{DVec3, Mat3};
use orr_pack::splats::{Splat, Splats};
use orr_pack::{Archive, Target};

use crate::common::fresh;
use crate::common::glb::{F32, Glb, I16};
use crate::common::splats::{Field, field, placed};

const DEGREE: usize = 2;

/// The numbers of a splat as both formats store them.
struct Stored {
    position: [f32; 3],
    rotation: [f32; 4],
    scale: [f32; 3],
    opacity: f32,
    coefficients: [[f32; 3]; (DEGREE + 1) * (DEGREE + 1)],
}

fn stored() -> [Stored; 4] {
    let coefficients = |s: f32| std::array::from_fn(|k| [s, k as f32 / 8.0, -s * k as f32 / 16.0]);
    let splat = |position, rotation, scale, opacity, s| Stored {
        position,
        rotation,
        scale,
        opacity,
        coefficients: coefficients(s),
    };
    [
        splat([0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0, 0.5, 0.25], 1.0, 0.5),
        splat(
            [8.0, 0.0, 0.0],
            [0.5, -0.5, 0.1, 0.7],
            [0.125, 2.0, 0.0],
            0.5,
            1.0,
        ),
        splat(
            [3.0, 1.0, 2.0],
            [0.0, 0.6, 0.0, -0.8],
            [0.5; 3],
            0.75,
            -0.25,
        ),
        // Too faint for a ray to meet.
        splat(
            [2.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0; 3],
            0.0078125,
            1.0,
        ),
    ]
    .map(|mut s| {
        let length = s.rotation.iter().map(|x| x * x).sum::<f32>().sqrt();
        s.rotation = s.rotation.map(|x| x / length);
        s
    })
}

/// What it cooks to: the splats along the Morton curve, without the faint one.
fn expected() -> Field {
    let mut out = Splats::new(DEGREE as u32, false);
    let stored = stored();
    for s in [&stored[0], &stored[2], &stored[1]] {
        let splat = Splat {
            position: s.position,
            rotation: s.rotation,
            scale: s.scale,
            opacity: s.opacity,
            color: s.coefficients[0].map(|c| 0.5 + 0.282_094_79 * c),
        };
        out.push(&splat, &s.coefficients[1..]);
    }
    out.into()
}

fn cook(source: Source) -> Archive {
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: "s".into(),
                source,
            }],
        )],
    };
    let mut cooked = orr_cook::cook(&manifest, &Default::default()).unwrap();
    for asset in &cooked.report.assets {
        assert_eq!(asset.warnings, [""; 0]);
    }
    Archive::from_memory(cooked.memory.remove(0)).unwrap()
}

/// Adds rows of floats, through meshoptimizer's exponential filter where `packed`.
fn floats<const N: usize>(g: &mut Glb, rows: &[[f32; N]], ty: &str, packed: bool) -> usize {
    if !packed {
        return g.floats(rows, ty);
    }
    let mut out = vec![[0u32; N]; rows.len()];
    // SAFETY: `out` holds as many rows of `4 * N` bytes as `rows`.
    unsafe {
        meshopt::ffi::meshopt_encodeFilterExp(
            out.as_mut_ptr().cast(),
            rows.len(),
            4 * N,
            24,
            rows.as_ptr().cast(),
            meshopt::ffi::meshopt_EncodeExpMode_meshopt_EncodeExpSeparate,
        );
    }
    let bytes = bytemuck::cast_slice(&out);
    let view = g.filtered_view(bytes, 4 * N, ("ATTRIBUTES", "EXPONENTIAL"), true);
    let bounds = r#","min":[0,0,0],"max":[8,1,2]"#;
    let bounds = if ty == "VEC3" { bounds } else { "" };
    g.accessor(view, F32, rows.len(), ty, bounds)
}

fn gltf(packed: bool) -> Source {
    let stored = stored();
    let mut g = Glb::default();
    let positions = floats(
        &mut g,
        &stored.each_ref().map(|s| s.position),
        "VEC3",
        packed,
    );
    let rotations = stored.each_ref().map(|s| s.rotation);
    let rotations = if packed {
        let mut out = [[0i16; 4]; 4];
        // SAFETY: `out` holds as many quaternions of 8 bytes as `rotations`.
        unsafe {
            meshopt::ffi::meshopt_encodeFilterQuat(
                out.as_mut_ptr().cast(),
                4,
                8,
                16,
                rotations.as_ptr().cast(),
            );
        }
        let bytes = bytemuck::cast_slice(&out);
        let view = g.filtered_view(bytes, 8, ("ATTRIBUTES", "QUATERNION"), true);
        g.accessor(view, I16, 4, "VEC4", r#","normalized":true"#)
    } else {
        g.floats(&rotations, "VEC4")
    };
    let scales = floats(&mut g, &stored.each_ref().map(|s| s.scale), "VEC3", packed);
    let opacities = floats(
        &mut g,
        &stored.each_ref().map(|s| [s.opacity]),
        "SCALAR",
        packed,
    );
    let mut attributes = format!(
        r#""POSITION":{positions},"KHR_gaussian_splatting:ROTATION":{rotations},
"KHR_gaussian_splatting:SCALE":{scales},"KHR_gaussian_splatting:OPACITY":{opacities}"#
    );
    let named = (0..=DEGREE).flat_map(|l| (0..=2 * l).map(move |n| (l, n)));
    for (k, (l, n)) in named.enumerate() {
        let rows = stored.each_ref().map(|s| s.coefficients[k]);
        let a = floats(&mut g, &rows, "VEC3", packed);
        attributes += &format!(r#","KHR_gaussian_splatting:SH_DEGREE_{l}_COEF_{n}":{a}"#);
    }
    let path = fresh(format!("splats-gltf-{packed}")).join("field.glb");
    g.write(
        &path,
        &format!(
            r#""extensionsUsed":["KHR_gaussian_splatting"],"extensionsRequired":["KHR_gaussian_splatting"],
"scene":0,"scenes":[{{"nodes":[0]}}],
"nodes":[{{"mesh":0,"translation":[1,2,3],"scale":[2,2,2]}}],
"meshes":[{{"primitives":[{{"mode":0,"attributes":{{{attributes}}},"extensions":{{
"KHR_gaussian_splatting":{{"kernel":"ellipse","colorSpace":"srgb_rec709_display"}}}}}}]}}]"#
        ),
    );
    Source::Gltf {
        path,
        settings: GltfSettings::default(),
    }
}

fn usd() -> Source {
    fn tuples<const N: usize>(rows: impl IntoIterator<Item = [f32; N]>) -> String {
        let tuple = |r: [f32; N]| format!("({})", r.map(|x| format!("{x:?}")).join(", "));
        let rows: Vec<_> = rows.into_iter().map(tuple).collect();
        rows.join(", ")
    }
    let stored = stored();
    let positions = tuples(stored.each_ref().map(|s| s.position));
    let orientations = tuples(stored.each_ref().map(|s| {
        let [x, y, z, w] = s.rotation;
        [w, x, y, z]
    }));
    let scales = tuples(stored.each_ref().map(|s| s.scale));
    let opacities = stored.each_ref().map(|s| s.opacity);
    let coefficients = tuples(stored.iter().flat_map(|s| s.coefficients));
    let path: PathBuf = fresh("splats-usd").join("field.usda");
    let stage = format!(
        r#"#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def ParticleField3DGaussianSplat "Field"
{{
    point3f[] positions = [{positions}]
    quatf[] orientations = [{orientations}]
    float3[] scales = [{scales}]
    float[] opacities = {opacities:?}
    uniform int radiance:sphericalHarmonicsDegree = {DEGREE}
    float3[] radiance:sphericalHarmonicsCoefficients = [{coefficients}]
    double3 xformOp:translate = (1, 2, 3)
    float3 xformOp:scale = (2, 2, 2)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
}}
"#
    );
    std::fs::write(&path, stage).unwrap();
    Source::Usd {
        path,
        settings: UsdSettings::default(),
    }
}

#[test]
fn both_formats_cook_a_field_to_the_same_splats() {
    let expected = expected();
    for (source, name, packed) in [
        (gltf(false), "0_0", false),
        (gltf(true), "0_0", true),
        (usd(), "/Field", false),
    ] {
        let a = cook(source);
        let mut cooked = field(&a, "s", name).expect("a field");
        if packed {
            // The filter rounds rotations, which the bounds follow.
            for (got, want) in cooked.records.iter_mut().zip(&expected.records) {
                assert!(got.axes().angle_between(want.axes()) < 1e-3);
                got.rotation = want.rotation;
            }
            cooked.header.bounds = expected.header.bounds;
        }
        assert_eq!(cooked, expected, "{name}");
        let [at] = placed(&a, "s")[..] else {
            panic!("one copy");
        };
        assert_eq!(at.position, DVec3::new(1.0, 2.0, 3.0));
        assert_eq!(at.linear, Mat3::from_diagonal(orr_math::Vec3::splat(2.0)));
    }
}
