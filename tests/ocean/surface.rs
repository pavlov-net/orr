//! The water's surface through orr's tessellator and the queries, against the cascade's
//! displacement texture read back and blended in f64: every generated vertex sits on the planet
//! where the surface point that rests at its uv is, this frame and last, though the viewer has
//! moved between them, and a query finds the surface above its point.

use orr_math::{DVec2, DVec3, Vec2, Vec3};
use orr_scene::testing::{assert_clean, device, read_buffer};
use orr_scene::{
    GroupKind, GroupWriter, MaterialGpu, ProducerBatch, ProducerId, TransformGroupDesc,
    TransformGroupId, material_flags,
};
use orr_shaders::bytemuck::Zeroable;
use orr_terrain::ocean::{Cascade, Ocean, OceanPatches, OceanQueries, Spectrum};
use orr_terrain::{Chart, Placement};
use tests::ocean::{Rig, linked, read};

const WATER: ProducerId = ProducerId(0);
const SIZE: usize = 32;
/// m across a texel: wider than any patch near the viewer, so reads there are of level 0.
const TEXEL: f64 = 128.0;
const TILE: f64 = TEXEL * SIZE as f64;
const CHOPPINESS: f64 = 1.0;
const SEED: u32 = 7;
/// m.
const HEIGHT: f64 = 60.0;

/// The displacement texture's texel at `(x, z)`, wrapped.
fn texel(d: &[f32], x: i64, z: i64) -> [f32; 4] {
    let wrap = |v: i64| v.rem_euclid(SIZE as i64) as usize;
    let i = 4 * (wrap(z) * SIZE + wrap(x));
    [d[i], d[i + 1], d[i + 2], d[i + 3]]
}

fn pcg(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Level 0 of displacement texture `d` at `p` texels.
fn filtered(d: &[f32], p: DVec2) -> DVec3 {
    let base = p.floor();
    let f = p - base;
    let at = |dx: i64, dz: i64| {
        Vec3::from_slice(&texel(d, base.x as i64 + dx, base.y as i64 + dz)[..3]).as_dvec3()
    };
    at(0, 0)
        .lerp(at(1, 0), f.x)
        .lerp(at(0, 1).lerp(at(1, 1), f.x), f.y)
}

/// How far the surface point that rests at chart point `at` is from there, m of the chart: the
/// tile from a random offset at each corner of the lattice triangle around it, by the corners'
/// barycentric weights less a fifth, squared, and scaled so that their squares sum to 1.
fn offset(d: &[f32], at: DVec2) -> DVec3 {
    let corner =
        |i: i64, j: i64| DVec2::new(i as f64 + 0.5 * j as f64, 0.75f64.sqrt() * j as f64) * TILE;
    let j = (at.y / (0.75f64.sqrt() * TILE)).floor();
    let i = (at.x / TILE - 0.5 * at.y / (0.75f64.sqrt() * TILE)).floor();
    let (i, j) = (i as i64, j as i64);
    let area = |a: DVec2, b: DVec2, c: DVec2| (b - a).perp_dot(c - a);
    let (mut sum, mut squares) = (DVec3::ZERO, 0.0);
    for t in [
        [(i, j), (i + 1, j), (i, j + 1)],
        [(i + 1, j), (i + 1, j + 1), (i, j + 1)],
    ] {
        let [a, b, c] = t.map(|(i, j)| corner(i, j));
        let whole = area(a, b, c);
        let weights = [area(at, b, c), area(a, at, c), area(a, b, at)].map(|w| w / whole);
        if weights.iter().any(|&w| w < 0.0) || squares > 0.0 {
            continue;
        }
        for ((i, j), w) in t.into_iter().zip(weights) {
            let w = (w - 0.2).max(0.0).powi(2);
            let seed = pcg(SEED ^ pcg((TILE as f32).to_bits()));
            let h = pcg(i as u32 ^ pcg(j as u32 ^ seed));
            let shift = DVec2::new(f64::from(h & 0xffff), f64::from(h >> 16)) / 65536.0;
            sum += filtered(d, at / TEXEL + shift * SIZE as f64) * w;
            squares += w * w;
        }
    }
    sum / squares.sqrt() * DVec3::new(CHOPPINESS, 1.0, CHOPPINESS)
}

/// The most two neighboring texels of `d` differ by, over its first three channels.
fn steepest(d: &[f32]) -> f64 {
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
    f64::from(top)
}

fn placed(p: &Placement, at: [f32; 3]) -> DVec3 {
    p.anchor + p.transform.transform_point3(Vec3::from(at)).as_dvec3()
}

#[test]
fn generated_vertices_and_queries_sit_on_the_cascades_surface() {
    let chart = Chart::sphere(DVec3::ZERO, 6.36e6);
    let ocean = Ocean {
        spectrum: Spectrum {
            // Waves a few hundred m long, which the texels hold.
            wind_speed: 20.0,
            wind_direction: 0.4,
            seed: SEED,
            ..Spectrum::default()
        },
        cascades: vec![Cascade {
            size: SIZE as u32,
            tile: TILE as f32,
            band: [0.0, f32::INFINITY],
        }],
        choppiness: CHOPPINESS as f32,
        chart,
        ..Ocean::default()
    };
    let mut rig = Rig::new(&ocean);
    let mut patches = OceanPatches::new(device(), rig.pipelines, 4.0, 16).unwrap();
    let mut queries = OceanQueries::new(rig.pipelines, 64);
    // Hundreds of km from the chart's origin.
    let under = DVec2::new(310_000.0, -205_000.0);
    let points: Vec<DVec2> = (0..64)
        .map(|i| {
            under
                + DVec2::new(
                    f64::from(i % 8) * 37.0 - 90.0,
                    f64::from(i / 8) * 29.0 + 11.0,
                )
        })
        .collect();
    let scene = rig.scene;

    let mut before = Vec::new();
    let mut now = Vec::new();
    let mut view = None;
    let mut group: Option<TransformGroupId> = None;
    let mut placements = Vec::new();
    for frame in 0..4 {
        before = now;
        let frames = rig.frames;
        let eye = chart.world(under + DVec2::new(40.0, -23.0) * f64::from(frame), HEIGHT);
        let placement = patches.follow(&mut rig.ocean, eye);
        placements.push(placement);
        view = rig.frame_with(
            0.5,
            Some(eye),
            &mut |f, ocean| {
                let materials = (frame == 0).then(|| {
                    let mut m = MaterialGpu::zeroed();
                    m.base_color = [0.5; 3];
                    m.base_weight = 1.0;
                    m.flags = material_flags::DOUBLE_SIDED;
                    m.surface = u32::from(linked::surface::OCEAN);
                    m.data = ocean.data().0;
                    [f.materials().create(&m).unwrap()]
                });
                let mut w = f.scene(scene).unwrap();
                let group = *group.get_or_insert_with(|| {
                    w.create_transform_group(&TransformGroupDesc {
                        count: 1,
                        writer: GroupWriter::Cpu,
                        kind: GroupKind::Placements,
                        anchor: placement.anchor,
                    })
                    .unwrap()
                });
                w.move_transform_group(group, placement.anchor).unwrap();
                w.transforms(group, 0, 1).unwrap()[0] = placement.transform.into();
                if let Some(materials) = materials {
                    let desc = patches.desc(
                        ocean,
                        linked::displacement::OCEAN,
                        &materials,
                        (group, 0),
                        8192,
                    );
                    w.set_producer(WATER, Some(&desc)).unwrap();
                }
            },
            &mut |cx, ocean| {
                patches.record(cx, ocean, WATER).unwrap();
                queries
                    .record(device(), cx, ocean, u64::from(frames), &points)
                    .unwrap();
            },
        );
        now = read(rig.ocean.textures(0)[0], 0, 4);
    }
    let view = view.unwrap();
    let [.., last, here] = placements[..] else {
        unreachable!()
    };
    assert_ne!(last.anchor, here.anchor, "the water's center moved");

    let root = read_buffer(view.scene, 1)[0];
    let entry = u64::from(
        rig.renderer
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
    let positions: Vec<[f32; 3]> = read_buffer(b.positions.cast(), u64::from(vertices));
    let previous: Vec<[f32; 3]> = read_buffer(b.previous.cast(), u64::from(vertices));
    let attrs: Vec<[u32; 3]> = read_buffer(b.attrs.cast(), u64::from(vertices));

    // Hardware filtering weighs texels in steps of 1/256, from two places at most points.
    let tolerance = steepest(&now).max(steepest(&before)) / 128.0;
    assert!(tolerance > 1e-3, "the sea is not flat");
    let (center, _) = chart.locate(here.anchor);
    let surface = |d: &[f32], at: DVec2| {
        let [x, up, z] = chart.axes(at);
        let o = offset(d, at) * chart.scale(at);
        chart.world(at, 0.0) + x * o.x + up * o.y + z * o.z
    };
    let mut near = 0;
    let mut farthest = 0.0f64;
    for ((p, q), a) in positions.iter().zip(&previous).zip(&attrs) {
        let rest = Vec2::new(f32::from_bits(a[1]), f32::from_bits(a[2])).as_dvec2();
        farthest = farthest.max(rest.length());
        // Farther out the segments between vertices pass a texel, and what they read is coarser.
        if rest.length() > 250.0 {
            continue;
        }
        near += 1;
        let at = center + rest;
        for (name, got, placement, d) in [
            ("position", p, &here, &now),
            ("previous position", q, &last, &before),
        ] {
            let (got, want) = (placed(placement, *got), surface(d, at));
            assert!(
                (got - want).abs().max_element() <= tolerance,
                "{name} of the vertex resting at {rest}: {got}, want {want}"
            );
        }
    }
    assert!(near > 500, "the patches were diced: {near} vertices");
    let horizon = (2.0 * chart.radius * HEIGHT).sqrt();
    assert!(farthest > horizon, "the water ends at {farthest} m");

    let taken = queries.take(u64::from(rig.frames - 1));
    let last = taken.last().expect("the last frame's query");
    assert_eq!(last.frame, u64::from(rig.frames - 1));
    for (point, s) in last.points.iter().zip(&last.samples) {
        let rest = Vec2::from(s.rest).as_dvec2();
        let want = offset(&now, *point + rest);
        let moved = offset(&before, *point + rest);
        let scale = chart.scale(*point);
        // The fixed-point steps close in on the surface point above the query.
        assert!(
            (rest + Vec2::from(s.displacement).as_dvec2())
                .abs()
                .max_element()
                <= 2.0 * tolerance,
            "the sample at {point} is of the point resting {rest} from it, displaced by {:?}",
            s.displacement
        );
        assert!(
            (f64::from(s.height) - want.y * scale).abs() <= tolerance,
            "height at {point}"
        );
        let velocity = (want - moved) * scale / 0.5;
        assert!(
            (Vec3::from(s.velocity).as_dvec3() - velocity)
                .abs()
                .max_element()
                <= 4.0 * tolerance,
            "velocity at {point}: {:?}, want {velocity}",
            s.velocity
        );
        assert!(s.normal[1] > 0.5 && (Vec3::from(s.normal).length() - 1.0).abs() < 1e-4);
    }
    assert_clean();
}
