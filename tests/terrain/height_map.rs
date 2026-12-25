//! orr_terrain's height map on the GPU against the same surface on the CPU.

use orr_gpu::{Allocation, Hazards, MemoryKind, QueueKind, Stages};
use orr_math::{DVec2, IVec2};
use orr_scene::testing::{assert_clean, device, wait};
use orr_terrain::ground::{HeightGrid, HeightMap};
use tests::scene::pipeline;
use tests::terrain::shaders::height_points::{self, Root};

/// A power of two for whole workgroups.
const POINTS: u32 = 1024;
/// m: half the side of the squares whose slopes are bounded.
const SQUARE: f32 = 1.5;

fn upload<T: bytemuck::Pod>(data: &[T]) -> Allocation<T> {
    let mut a = (device().gpu_malloc(MemoryKind::Upload, data.len() as u64, "upload")).unwrap();
    a.as_mut_slice().unwrap().copy_from_slice(data);
    a
}

/// Thousands of km from the world's origin and past the map's edges, the GPU reads the surface that
/// the CPU gives, and of each coarser level that of its heights' means. Its bound on the slope over
/// a square holds at points all over it.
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
        let root = upload(&[Root {
            map: block.gpu(),
            points: points.gpu(),
            out: out.gpu(),
            _pad: 0,
            origin,
        }]);
        list.dispatch(&p, root.gpu(), [POINTS / 64, 1, 1]);
        runs.push((points, out, root));
    }
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    wait(render.submit(vec![list], &[]).unwrap());
    drop(filling);

    // No slope of the map is more than the greatest steps between its heights both ways.
    let step = |i: usize, next: usize| (heights[next] - heights[i]).abs();
    let along = |i: usize| (i % side + 1 < side).then(|| step(i, i + 1));
    let most = [
        (0..side * side).filter_map(along).fold(0.0, f32::max),
        (0..side * (side - 1)).fold(0.0, |m, i| step(i, i + side).max(m)),
    ];
    let most = f64::from(most[0].hypot(most[1])) * f64::from(grid.side) / grid.size;
    let (points, out, _) = &runs[0];
    for (p, seen) in (points.as_slice().unwrap().iter()).zip(out.as_slice().unwrap()) {
        let bound = f64::from(seen[3]);
        assert!(bound <= 1.0001 * most, "{bound} at {p:?}, of {most}");
        for k in 0..25 {
            let [x, z] = [(0, k % 5), (1, k / 5)].map(|(axis, step)| {
                let off = f64::from(SQUARE) * (f64::from(step) / 2.0 - 1.0);
                f64::from(p[axis]) + off + f64::from(origin[2 * axis])
            });
            let slope = grid.surface(&heights, x, z).1.length();
            assert!(slope <= bound + 1e-3, "{slope} by {p:?}, over {bound}");
        }
    }

    let (mut grid, mut heights) = (grid, heights);
    for (level, (points, out, _)) in runs.iter().enumerate() {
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
        }
        let (fine, wide) = (heights, grid.side as usize);
        grid.side /= 2;
        let half = grid.side as usize;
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
