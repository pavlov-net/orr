//! orr_terrain's height map on the GPU against the same surface on the CPU.

use orr_gpu::{Hazards, MemoryKind, QueueKind, Stages};
use orr_math::{DVec2, IVec2};
use orr_scene::testing::{assert_clean, device, wait};
use orr_terrain::ground::{HeightGrid, HeightMap};
use tests::scene::pipeline;
use tests::terrain::shaders::height_points::{self, Root};

use super::upload;

/// A power of two for whole workgroups.
const POINTS: u32 = 1024;
/// m: half the side of the squares whose heights are bounded.
const SQUARE: f32 = 1.5;

/// What slopes are compared with, `height_points.slang`'s.
const TILT: DVec2 = DVec2::new(0.3, -0.7);

/// How far the slopes of the squares that lie `side` by `side` in rows of `slopes`, each one's mean and
/// mean square, stray from [`TILT`] at `at`, in their own widths from the corner: mixed between their
/// middles, and level past the edges.
fn strays(slopes: &[(DVec2, f64)], side: usize, at: DVec2) -> f64 {
    let below = (at - 0.5).floor();
    let t = at - 0.5 - below;
    let mut sum = 0.0;
    for (dx, dz) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let along = |d: i64, t: f64| if d == 1 { t } else { 1.0 - t };
        let cell = [below.x as i64 + dx, below.y as i64 + dz];
        let inside = cell.iter().all(|c| (0..side as i64).contains(c));
        let (mean, square) = if inside {
            slopes[cell[1] as usize * side + cell[0] as usize]
        } else {
            (DVec2::ZERO, 0.0)
        };
        let share = along(dx, t.x) * along(dz, t.y);
        sum += share * (square - 2.0 * mean.dot(TILT) + TILT.length_squared());
    }
    sum
}

/// Thousands of km from the world's origin and past the map's edges, the GPU reads the surface that
/// the CPU gives, and of each coarser level that of its heights' means, with how far the slopes of the
/// finest surface under it stray from one. Its span of heights over a
/// square holds at points all over it, and is no wider than the heights about the square.
#[test]
fn a_height_map_reads_the_same_surface_as_the_cpu_at_every_level() {
    let grid = HeightGrid {
        corner: IVec2::new(-6_000_000, 5_000_003),
        size: 150.0,
        side: 64,
    };
    let side = grid.side as usize;
    let heights: Vec<f32> = (0..side * side)
        .map(|i| 40.0 * ((i * 7919 % 4093) as f32 / 4093.0) + (i % side) as f32)
        .collect();

    let d = device();
    let map = HeightMap::new(d, grid).unwrap();
    let block = upload(&[map.gpu()]);
    let rows = upload(&heights);
    let p = pipeline(&height_points::MODULE, "main");
    let render = d.queue(QueueKind::Render).unwrap();
    let mut list = render.command_list().unwrap();
    let filling = map.fill(d, &mut list, rows.gpu()).unwrap();

    // The origin near the map's middle, as near an eye there.
    let origin = [grid.corner.x + 70, 1200, grid.corner.y + 90, 0];
    let mut runs = Vec::new();
    for level in 0..4 {
        let step = (grid.size / f64::from(grid.side)) as f32 * (1 << level) as f32;
        let points: Vec<[f32; 4]> = (0..POINTS)
            .map(|i| {
                let [a, b] = [0.754_877_7_f64, 0.569_840_3].map(|r| (f64::from(i) * r).fract());
                [
                    (180.0 * a - 85.0) as f32,
                    (180.0 * b - 105.0) as f32,
                    step,
                    SQUARE,
                ]
            })
            .collect();
        let points = upload(&points);
        let out = d
            .gpu_malloc::<[f32; 4]>(MemoryKind::Readback, u64::from(POINTS), "surface")
            .unwrap();
        let spans = d
            .gpu_malloc::<[f32; 2]>(MemoryKind::Readback, u64::from(POINTS), "spans")
            .unwrap();
        let root = upload(&[Root {
            map: block.gpu(),
            points: points.gpu(),
            out: out.gpu(),
            spans: spans.gpu(),
            origin,
        }]);
        list.dispatch(&p, root.gpu(), [POINTS / 64, 1, 1]);
        runs.push((points, out, spans, root));
    }
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    wait(render.submit(vec![list], &[]).unwrap());
    drop(filling);

    // How many cells each way from the middle of a square its span reads.
    let cell = grid.size / f64::from(grid.side);
    let around = (f64::from(SQUARE) / cell).ceil() as i64 + 2;
    let (points, _, spans, _) = &runs[0];
    for (p, &[low, high]) in (points.as_slice().unwrap().iter()).zip(spans.as_slice().unwrap()) {
        let [low, high] = [low, high].map(|h| f64::from(h) + f64::from(origin[1]));
        let at = |axis: usize| f64::from(p[axis]) + f64::from(origin[2 * axis]);
        for k in 0..25 {
            let [x, z] = [(0, k % 5), (1, k / 5)]
                .map(|(axis, step)| at(axis) + f64::from(SQUARE) * (f64::from(step) / 2.0 - 1.0));
            let height = grid.surface(&heights, x, z).0;
            assert!(
                (low - 1e-3..=high + 1e-3).contains(&height),
                "{height} by {p:?}, outside {low} to {high}"
            );
        }
        let [x, z] = [(0, grid.corner.x), (1, grid.corner.y)]
            .map(|(axis, corner)| ((at(axis) - f64::from(corner)) / cell).floor() as i64);
        let near: Vec<f64> = (-around..=around)
            .flat_map(|dz| (-around..=around).map(move |dx| (x + dx, z + dz)))
            .map(|(x, z)| {
                let [x, z] = [x, z].map(|c| c.clamp(0, side as i64 - 1) as usize);
                f64::from(heights[z * side + x])
            })
            .collect();
        let widest = near.iter().fold(f64::MIN, |m, &h| m.max(h))
            - near.iter().fold(f64::MAX, |m, &h| m.min(h));
        assert!(high - low <= widest + 1e-3, "{low} to {high} by {p:?}");
    }

    let mut slopes: Vec<_> = (0..side * side)
        .map(|i| {
            let [x, z] = [(i % side, grid.corner.x), (i / side, grid.corner.y)]
                .map(|(k, corner)| (k as f64 + 0.5) * cell + f64::from(corner));
            let slope = grid.surface(&heights, x, z).1;
            (slope, slope.length_squared())
        })
        .collect();
    let steepest = slopes.iter().fold(1.0f64, |m, s| m.max(s.1));
    let (mut grid, mut heights) = (grid, heights);
    for (level, (points, out, ..)) in runs.iter().enumerate() {
        for (p, seen) in points
            .as_slice()
            .unwrap()
            .iter()
            .zip(out.as_slice().unwrap())
        {
            let [x, z] = [0, 1].map(|k| f64::from(p[k]) + f64::from(origin[2 * k]));
            let (height, slope) = grid.surface(&heights, x, z);
            let off = f64::from(seen[0]) + f64::from(origin[1]) - height;
            assert!(off.abs() < 1e-3, "level {level} at {p:?}: {off} m off");
            let off = (DVec2::new(seen[1].into(), seen[2].into()) - slope).length();
            assert!(off < 1e-3, "level {level} at {p:?}: its slope is {off} off");
            let at = DVec2::new(x, z) - grid.corner.as_dvec2();
            // The finest shows every slope there is.
            let want = if level == 0 {
                0.0
            } else {
                strays(
                    &slopes,
                    grid.side as usize,
                    at * f64::from(grid.side) / grid.size,
                )
            };
            let got = f64::from(seen[3]);
            // Halves hold a square to a 2048th.
            assert!(
                (got - want).abs() < 2e-3 * steepest,
                "level {level} at {p:?}: slopes stray by {got}, want {want}"
            );
        }
        let (fine, wide) = (heights, grid.side as usize);
        grid.side /= 2;
        let half = grid.side as usize;
        slopes = (0..half * half)
            .map(|i| {
                let first = 2 * (i / half * wide + i % half);
                let four = [0, 1, wide, wide + 1].map(|k| slopes[first + k]);
                let mean = four.iter().map(|s| s.0).sum::<DVec2>() / 4.0;
                (mean, four.iter().map(|s| s.1).sum::<f64>() / 4.0)
            })
            .collect();
        heights = (0..half * half)
            .map(|i| {
                let first = 2 * (i / half * wide + i % half);
                [0, 1, wide, wide + 1]
                    .map(|k| fine[first + k])
                    .iter()
                    .sum::<f32>()
                    / 4.0
            })
            .collect();
    }
    drop((map, runs, block, rows));
    assert_clean();
}
