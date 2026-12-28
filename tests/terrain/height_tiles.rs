//! orr_terrain's tiles of heights on the GPU against the land they are of.

use orr::{FrameDesc, Renderer};
use orr_gpu::{Hazards, MemoryKind, QueueKind, Stages};
use orr_math::{DQuat, DVec2, DVec3};
use orr_scene::SceneDesc;
use orr_scene::testing::{assert_clean, device, renderer_desc, wait};
use orr_terrain::Chart;
use orr_terrain::ground::HeightTiles;
use orr_terrain::tiles::{Domain, Elevation, Relief, Selection, Tile, TileLand, View};
use tests::scene::{pipeline, time};
use tests::terrain::shaders::tile_points::{self, Root};

use super::upload;

const DOMAIN: Domain = Domain {
    origin: DVec2::new(1_200_000.0, -3_400_000.0),
    unit: 2.0,
    root: 4,
};
const POINTS: u32 = 1 << 14;
/// The land's waves along a direction, m long and high: hills, and gullies that only the finest tiles
/// show.
const HILLS: (DVec2, f64, f64) = (DVec2::new(0.8, 0.6), 3000.0, 200.0);
const GULLIES: (DVec2, f64, f64) = (DVec2::new(-0.6, 0.8), 48.0, 1.0);

/// The height of `wave` at map point `at`, and its rise per m along the map's x and y.
fn wave((along, length, height): (DVec2, f64, f64), at: DVec2) -> (f64, DVec2) {
    let k = std::f64::consts::TAU / length;
    let (s, c) = (k * along.dot(at - DOMAIN.origin)).sin_cos();
    (height * s, along * (height * k * c))
}

fn read(from: [i64; 2], size: [usize; 2], texel: i64) -> Elevation {
    let middle = |a: i64, i: usize| a as f64 + (i as f64 + 0.5) * texel as f64;
    let heights = (0..size[0] * size[1])
        .map(|i| {
            let at = DOMAIN.at(middle(from[0], i % size[0]), middle(from[1], i / size[0]));
            (wave(HILLS, at).0 + wave(GULLIES, at).0) as f32
        })
        .collect();
    Elevation { size, heights }
}

/// Thousands of km from the world's zero, at steps from finer than the land's heights to far coarser, on
/// every tile of a view that needs few of them, the surface is the land's, without the gullies where they
/// are finer than the step, and says how steep those are. There is no edge where tiles meet: the
/// surface is off by no more there.
#[test]
fn tiles_read_as_one_land_at_every_step() {
    let d = device();
    let mut r = Renderer::new(d, renderer_desc()).unwrap();
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let chart = Chart::default();
    let wide = DOMAIN.unit * f64::from(512 << DOMAIN.root);
    let under = DOMAIN.origin + DVec2::new(0.4, -0.45) * wide;
    let eye = DVec3::new(under.x, 1500.0, -under.y);
    let view = View {
        eye,
        rotation: DQuat::from_rotation_x(-0.5),
        fov_y: 0.9,
        extent: [960, 540],
    };
    let land = |_: Tile| {
        Some(TileLand {
            levels: 0..=DOMAIN.root,
            heights: -201.0..=201.0,
        })
    };
    let options = Selection {
        texels_per_pixel: 1.0,
        finest: 0,
        unseen: 8.0,
    };
    let selected = DOMAIN.select(&chart, &[view], &options, &land);
    let frames = renderer_desc().frames_in_flight;
    let mut tiles = HeightTiles::new(d, DOMAIN, 128, frames).unwrap();
    let missing = tiles.missing(&selected);
    let finest = missing.iter().filter(|t| t.level == 0).count();
    assert!(
        missing.len() < 128 && finest > 4,
        "{} tiles, {finest}",
        missing.len()
    );
    for &tile in &missing {
        let finer = tile.level.min(3);
        tiles
            .load(
                d,
                tile,
                &Relief::of_tile(&DOMAIN, &chart, tile, finer, &read),
            )
            .unwrap();
    }
    assert!(tiles.missing(&selected).is_empty());
    let list = [scene];
    let mut f = r
        .begin_frame(FrameDesc {
            time: time(1),
            scenes: &list,
            display: None,
        })
        .unwrap();
    let block = upload(&[tiles.write(f.id())]);
    f.update_scenes(&mut |cx| tiles.record(cx).unwrap())
        .unwrap();
    wait(f.end().unwrap());

    // The heights over a point lie as far apart as the finest tile there has them.
    let texel = |at: DVec2| {
        let [x, y] = [at.x - DOMAIN.origin.x, DOMAIN.origin.y - at.y].map(|c| c / DOMAIN.unit);
        let tile = |level: u32| Tile {
            level,
            x: (x as u32) >> (9 + level),
            y: (y as u32) >> (9 + level),
        };
        let level = (0..=DOMAIN.root).find(|&l| missing.contains(&tile(l)));
        DOMAIN.texel(level.unwrap())
    };
    let origin = [eye.x as i32 - 77, 128, eye.z as i32 + 33, 0];
    let points: Vec<[f32; 4]> = (0..POINTS)
        .map(|i| {
            let [a, b] = [0.754_877_7_f64, 0.569_840_3].map(|r| (f64::from(i) * r).fract() - 0.5);
            // Closer together near the eye.
            let out = 0.35 * wide * (f64::from(i) / f64::from(POINTS)).powi(3);
            let step = 1.0 * 1.0007_f64.powi(i as i32 % 9000);
            [
                (2.0 * a * out) as f32,
                (2.0 * b * out) as f32,
                step as f32,
                0.0,
            ]
        })
        .collect();
    let given = upload(&points);
    let out = d
        .gpu_malloc::<[f32; 4]>(MemoryKind::Readback, u64::from(POINTS), "surface")
        .unwrap();
    let root = upload(&[Root {
        tiles: block.gpu(),
        points: given.gpu(),
        out: out.gpu(),
        origin,
        count: POINTS,
        _pad0: 0,
    }]);
    let p = pipeline(&tile_points::MODULE, "main");
    let render = d.queue(QueueKind::Render).unwrap();
    let mut list = render.command_list().unwrap();
    list.dispatch(&p, root.gpu(), [POINTS / 64, 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    wait(render.submit(vec![list], &[]).unwrap());

    let (mut shown, mut hidden) = (0, 0);
    for (p, seen) in points.iter().zip(out.as_slice().unwrap()) {
        let [x, z] = [0, 1].map(|k| f64::from(p[k]) + f64::from(origin[2 * k]));
        let at = DVec2::new(x, -z);
        let step = f64::from(p[2]).max(texel(at));
        let (hills, rise) = wave(HILLS, at);
        let (gullies, steep) = wave(GULLIES, at);
        let height = f64::from(seen[0]) + f64::from(origin[1]);
        let slope = DVec2::new(seen[1].into(), -f64::from(seen[2]));
        let k = std::f64::consts::TAU / GULLIES.1;
        let whole = 0.5 * (GULLIES.2 * k).powi(2);
        // A spline over means a texel apart lowers a wave by about a fourth of its phase over a texel,
        // squared.
        let lost = |length: f64| (0.3 * (std::f64::consts::TAU * step / length).powi(2)).min(1.0);
        let (off, off_slope) = (lost(HILLS.1) * HILLS.2, lost(HILLS.1) * 0.42);
        let gullies_off = lost(GULLIES.1) * GULLIES.2;
        let want = hills + if step < 16.0 { gullies } else { 0.0 };
        assert!(
            (height - want).abs() < 0.02 + off + gullies_off,
            "at {p:?}, {step} m: {height}, want {want}"
        );
        if step < 2.5 {
            shown += 1;
            assert!((slope - rise - steep).length() < 0.05, "at {p:?}: {slope}");
        } else if step > 48.0 {
            hidden += 1;
            assert!(
                (slope - rise).length() < 0.02 + off_slope,
                "at {p:?}, {step} m: {slope}, want {rise}"
            );
            assert!(
                (f64::from(seen[3]) / whole - 1.0).abs() < 0.2,
                "at {p:?}, {step} m: slopes stray by {}, want {whole}",
                seen[3]
            );
        }
    }
    assert!(shown > 100 && hidden > 100, "{shown}, {hidden}");
    drop((tiles, block, given, root));
    drop(r);
    assert_clean();
}
