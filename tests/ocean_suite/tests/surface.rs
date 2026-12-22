//! The water's surface through orr's tessellator and the queries, against the cascade's
//! displacement texture read back: every generated vertex sits where the surface point that
//! rests at its uv is, this frame and last, and a query finds the surface above its point.

use ocean_suite::{Rig, linked, read};
use orr_math::{Affine3, DVec3, Vec2, Vec3};
use orr_ocean::{Cascade, Ocean, OceanPatches, OceanQueries, Spectrum};
use orr_scene::testing::{assert_clean, device, read_buffer};
use orr_scene::{
    GroupKind, GroupWriter, MaterialGpu, ProducerBatch, ProducerId, TransformGroupDesc,
    material_flags,
};
use orr_shaders::bytemuck::Zeroable;

const WATER: ProducerId = ProducerId(0);
const SIZE: usize = 32;
/// m across a texel: wider than any patch, so every read is of level 0.
const TEXEL: f32 = 128.0;
const CHOPPINESS: f32 = 1.0;

/// The displacement texture's texel at `(x, z)`, wrapped.
fn texel(d: &[f32], x: i64, z: i64) -> [f32; 4] {
    let wrap = |v: i64| v.rem_euclid(SIZE as i64) as usize;
    let i = 4 * (wrap(z) * SIZE + wrap(x));
    [d[i], d[i + 1], d[i + 2], d[i + 3]]
}

/// How far the surface point that rests at `xz` is from there, from level 0 of displacement
/// texture `d`.
fn offset(d: &[f32], xz: Vec2) -> Vec3 {
    let p = xz / TEXEL;
    let base = p.floor();
    let f = p - base;
    let (x, z) = (base.x as i64, base.y as i64);
    let at = |dx, dz| Vec3::from_slice(&texel(d, x + dx, z + dz)[..3]);
    let v = at(0, 0)
        .lerp(at(1, 0), f.x)
        .lerp(at(0, 1).lerp(at(1, 1), f.x), f.y);
    v * Vec3::new(CHOPPINESS, 1.0, CHOPPINESS)
}

/// The most two neighboring texels of `d` differ by, over its first three channels.
fn steepest(d: &[f32]) -> f32 {
    let mut top = 0.0f32;
    for z in 0..SIZE as i64 {
        for x in 0..SIZE as i64 {
            for (dx, dz) in [(1, 0), (0, 1)] {
                for c in 0..3 {
                    top = top.max((texel(d, x, z)[c] - texel(d, x + dx, z + dz)[c]).abs());
                }
            }
        }
    }
    top
}

#[test]
fn generated_vertices_and_queries_sit_on_the_cascades_surface() {
    let ocean = Ocean {
        spectrum: Spectrum {
            // Waves a few hundred m long, which the texels hold.
            wind_speed: 20.0,
            wind_direction: 0.4,
            ..Spectrum::default()
        },
        cascades: vec![Cascade {
            size: SIZE as u32,
            tile: TEXEL * SIZE as f32,
            band: [0.0, f32::INFINITY],
        }],
        choppiness: CHOPPINESS,
        ..Ocean::default()
    };
    let mut rig = Rig::new(&ocean);
    let patches = OceanPatches::new(device(), 16.0, 2).unwrap();
    let mut queries = OceanQueries::new(device(), 64).unwrap();
    let points: Vec<Vec2> = (0..64)
        .map(|i| Vec2::new((i % 8) as f32 * 37.0 - 90.0, (i / 8) as f32 * 29.0 + 11.0))
        .collect();
    let eye = Vec3::new(5.0, 60.0, -3.0);
    let data = rig.ocean.data().0;
    let reach = rig.ocean.reach();
    let scene = rig.scene;

    let mut before = Vec::new();
    let mut now = Vec::new();
    let mut view = None;
    for frame in 0..4 {
        before = now;
        let frames = rig.frames;
        view = rig.frame_with(
            0.5,
            Some(eye),
            &mut |f| {
                if frame > 0 {
                    return;
                }
                let mut m = MaterialGpu::zeroed();
                m.base_color = [0.5; 3];
                m.base_weight = 1.0;
                m.flags = material_flags::DOUBLE_SIDED;
                m.surface = u32::from(linked::surface::OCEAN);
                m.data = data;
                let material = f.materials().create(&m).unwrap();
                let mut w = f.scene(scene).unwrap();
                let group = w
                    .create_transform_group(&TransformGroupDesc {
                        count: 1,
                        writer: GroupWriter::Cpu,
                        kind: GroupKind::Placements,
                        anchor: DVec3::ZERO,
                    })
                    .unwrap();
                w.transforms(group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
                let materials = [material];
                let desc = patches.desc(
                    reach,
                    linked::displacement::OCEAN,
                    &materials,
                    (group, 0),
                    32_768,
                    32_768 * 78,
                );
                w.set_producer(WATER, Some(&desc)).unwrap();
            },
            &mut |cx, ocean| {
                patches.record(cx, WATER, Vec2::new(eye.x, eye.z)).unwrap();
                queries
                    .record(device(), cx, ocean, u64::from(frames), &points)
                    .unwrap();
            },
        );
        now = read(rig.ocean.textures(0)[0], 0, 4);
    }
    let view = view.unwrap();

    let root = read_buffer(view.scene, 1)[0];
    let entry = u64::from(
        rig.scenes
            .producer_entry(rig.scene, WATER)
            .unwrap()
            .unwrap(),
    );
    let b: ProducerBatch = read_buffer(root.batches.offset(entry), 1)[0];
    let [clusters, vertices] = read_buffer(b.cluster_count.cast::<[u32; 2]>(), 1)[0];
    assert!(
        clusters <= b.max_clusters && vertices <= b.max_vertices,
        "the batch holds what the tessellator diced: {clusters} clusters of {}, {vertices} vertices of {}",
        b.max_clusters,
        b.max_vertices
    );
    assert!(
        vertices > 500,
        "the patches were diced: {vertices} vertices"
    );
    let positions: Vec<[f32; 3]> = read_buffer(b.positions.cast(), u64::from(vertices));
    let previous: Vec<[f32; 3]> = read_buffer(b.previous.cast(), u64::from(vertices));
    let attrs: Vec<[u32; 3]> = read_buffer(b.attrs.cast(), u64::from(vertices));

    // Hardware filtering weighs texels in steps of 1/256.
    let tolerance = steepest(&now).max(steepest(&before)) / 128.0;
    assert!(tolerance > 1e-3, "the sea is not flat");
    for ((p, q), a) in positions.iter().zip(&previous).zip(&attrs) {
        let rest = Vec2::new(f32::from_bits(a[1]), f32::from_bits(a[2]));
        let flat = Vec3::new(rest.x, 0.0, rest.y);
        for (name, got, d) in [("position", p, &now), ("previous position", q, &before)] {
            let want = flat + offset(d, rest);
            assert!(
                (Vec3::from(*got) - want).abs().max_element() <= tolerance,
                "{name} of the vertex resting at {rest}: {got:?}, want {want}"
            );
        }
    }

    let taken = queries.take(u64::from(rig.frames - 1));
    let last = taken.last().expect("the last frame's query");
    assert_eq!(last.frame, u64::from(rig.frames - 1));
    for (point, s) in last.points.iter().zip(&last.samples) {
        let rest = Vec2::from(s.rest);
        let want = offset(&now, rest);
        let moved = offset(&before, rest);
        // The fixed-point steps close in on the surface point above the query.
        assert!(
            (rest + Vec2::from(s.displacement) - *point)
                .abs()
                .max_element()
                <= 2.0 * tolerance,
            "the sample at {point} is of the point resting at {rest}, displaced by {:?}",
            s.displacement
        );
        assert!((s.height - want.y).abs() <= tolerance, "height at {point}");
        let velocity = (want - moved) / 0.5;
        assert!(
            (Vec3::from(s.velocity) - velocity).abs().max_element() <= 4.0 * tolerance,
            "velocity at {point}: {:?}, want {velocity}",
            s.velocity
        );
        assert!(s.normal[1] > 0.5 && (Vec3::from(s.normal).length() - 1.0).abs() < 1e-4);
    }
    assert_clean();
}
