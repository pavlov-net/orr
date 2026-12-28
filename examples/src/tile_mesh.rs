//! One triangulation over tiles of any levels: right triangles split at the middle of their
//! longest side (Lindstrom et al., [Real-Time, Continuous Level of Detail Rendering of Height
//! Fields](https://doi.org/10.1145/237170.237217), 1996). A vertex enters with the vertices its
//! triangles hang from, so no edge ever meets the middle of another and the surface has no
//! cracks, within a tile or between tiles.

use orr::math::{DVec2, DVec3, Vec2, Vec3, Vec4};
use orr_terrain::tiles::{Domain, GUTTER, MAP_TEXELS, Map, Relief, TILE_TEXELS, Tile};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

/// Where texel corner `i` of a tile's maps lies in 0..1.
fn map_uv(i: f64) -> f32 {
    ((i + f64::from(GUTTER)) / f64::from(MAP_TEXELS)) as f32
}

const _: () = assert!(TILE_TEXELS.is_power_of_two());

/// How closely [`mesh`] follows the terrain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshOptions {
    /// How far the mesh may pass above or below the ground at a vertex it leaves out, in texels
    /// of the tile there.
    pub error: f64,
    /// The closest vertices, texels of their tile, a power of two. The mesh reaches them along
    /// the shore, which it follows wherever it would put ground on the wrong side of sea level.
    pub closest: u32,
    /// The least height of ground, m: it keeps low ground clear of the sea's surface.
    pub least_height: f64,
    /// How fast the sea floor falls away at the shore, m per m, on its way to the depths given
    /// for it a gutter's width out.
    pub shelf: f64,
    /// Whether the mesh keeps its [`closest`](Self::closest) vertices along the edges that no
    /// tile lies beside, for ground from elsewhere to meet.
    pub rim: bool,
}

impl Default for MeshOptions {
    fn default() -> Self {
        Self {
            error: 0.5,
            closest: 2,
            least_height: 1.0,
            shelf: 0.05,
            rim: false,
        }
    }
}

/// A tile's triangles, counterclockwise seen from above.
#[derive(Clone, Debug, PartialEq)]
pub struct TileMesh {
    /// The tile whose maps its uvs read.
    pub tile: Tile,
    /// The world point positions are from, in whole meters.
    pub origin: DVec3,
    /// Multiples of [`Self::step`], which neighbors share, so their borders agree exactly.
    pub positions: Vec<Vec3>,
    /// The zenith at each vertex: the maps hold the whole slope.
    pub normals: Vec<Vec3>,
    /// Along the map's east, and the sign 1.
    pub tangents: Vec<Vec4>,
    /// Into the tile's maps.
    pub uvs: Vec<Vec2>,
    /// Three to a triangle.
    pub indices: Vec<u32>,
    /// The grid of the positions, m.
    pub step: f64,
}

type Vertex = [i64; 2];

/// Meshes `tiles`, which don't overlap, over their `grounds`, each from [`MeshOptions::ground`],
/// one mesh to a tile. Where there are no tiles there are no triangles.
pub fn mesh(
    domain: &Domain,
    map: &impl Map,
    tiles: &[Tile],
    grounds: &[Vec<f32>],
    options: &MeshOptions,
) -> Vec<TileMesh> {
    assert_eq!(tiles.len(), grounds.len());
    assert!(options.closest.is_power_of_two());
    let index: FxHashMap<Tile, usize> = tiles.iter().enumerate().map(|(i, &t)| (t, i)).collect();
    let grounds: Vec<Ground> = tiles
        .par_iter()
        .zip(grounds)
        .map(|(&t, g)| Ground::new(t, g))
        .collect();
    let find = |x: f64, y: f64| {
        (0..=domain.root).find_map(|level| {
            let size = f64::from(TILE_TEXELS) * f64::from(1u32 << level);
            let [x, y] = [x, y].map(|c| c.div_euclid(size));
            (x >= 0.0 && y >= 0.0)
                .then_some(Tile {
                    level,
                    x: x as u32,
                    y: y as u32,
                })
                .and_then(|t| index.get(&t).copied())
        })
    };
    let wanted: Vec<Vec<Vertex>> = grounds
        .par_iter()
        .map(|g| {
            let mut wanted = g.wanted(domain, map.radius(), options);
            if options.rim {
                let [west, north, size] = g.tile.rect();
                let step = i64::from(options.closest) << g.tile.level;
                for along in (0..=size).step_by(step as usize) {
                    // Half a unit beyond each side, beside the vertex.
                    let beside = (along as f64).clamp(0.5, size as f64 - 0.5);
                    for (v, out) in [
                        ([along, 0], [beside, -0.5]),
                        ([along, size], [beside, size as f64 + 0.5]),
                        ([0, along], [-0.5, beside]),
                        ([size, along], [size as f64 + 0.5, beside]),
                    ] {
                        if find(west as f64 + out[0], north as f64 + out[1]).is_none() {
                            wanted.push([west + v[0], north + v[1]]);
                        }
                    }
                }
            }
            wanted
        })
        .collect();
    let whole = i64::from(TILE_TEXELS) << domain.root;
    let mut active = FxHashSet::default();
    let mut stack: Vec<Vertex> = wanted.into_iter().flatten().collect();
    while let Some(v) = stack.pop() {
        if v.iter().any(|&c| c < 0 || c > whole) || !active.insert(v) {
            continue;
        }
        stack.extend(parents(v, whole));
    }

    let widest = tiles.iter().map(|t| t.rect()[2]).max().unwrap_or(1) as f64 * domain.unit;
    // A tile's vertices lie within its width of its origin, at whole steps that f32 holds.
    let step = (widest.log2().ceil() - 23.0).exp2().max(1.0 / 64.0);
    let mut triangles: Vec<Vec<[Vertex; 3]>> = vec![Vec::new(); tiles.len()];
    // Apex, then the ends of the longest side, clockwise with y down: counterclockwise above.
    let mut stack = vec![
        [[whole, 0], [0, 0], [whole, whole]],
        [[0, whole], [whole, whole], [0, 0]],
    ];
    while let Some([apex, a, b]) = stack.pop() {
        let ends = [0, 1].map(|i| a[i] + b[i]);
        let m = ends.map(|c| c / 2);
        // A side of one unit has its middle between vertices.
        if ends.iter().all(|c| c % 2 == 0) && active.contains(&m) {
            stack.extend([[m, apex, a], [m, b, apex]]);
            continue;
        }
        let middle = [0, 1].map(|i| (apex[i] + a[i] + b[i]) as f64 / 3.0);
        if let Some(t) = find(middle[0], middle[1]) {
            triangles[t].push([apex, a, b]);
        }
    }

    // A vertex is where the coarsest tile around it puts it.
    let height = |[x, y]: Vertex| {
        [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]]
            .into_iter()
            .filter_map(|[i, j]| find(x as f64 + i, y as f64 + j))
            .max_by_key(|&t| tiles[t])
            .map(|t| grounds[t].height([x, y]))
            .expect("a vertex touches its triangle's tile")
    };
    triangles
        .par_iter()
        .zip(tiles)
        .map(|(triangles, &tile)| {
            let [west, north, size] = tile.rect();
            let middle = [west, north].map(|c| (c + size / 2) as f64);
            let origin = map.position(domain.at(middle[0], middle[1]), 0.0).round();
            let mut out = TileMesh {
                tile,
                origin,
                positions: Vec::new(),
                normals: Vec::new(),
                tangents: Vec::new(),
                uvs: Vec::new(),
                indices: Vec::with_capacity(3 * triangles.len()),
                step,
            };
            let mut seen = FxHashMap::default();
            for &v in triangles.iter().flatten() {
                let i = *seen.entry(v).or_insert_with(|| {
                    let at = domain.at(v[0] as f64, v[1] as f64);
                    let p = map.position(at, height(v));
                    let up = map.up(p);
                    let ahead = map.position(at + DVec2::X * 64.0, 0.0) - map.position(at, 0.0);
                    let east = (ahead - up * ahead.dot(up)).normalize();
                    // The grid is the world's, not the tile's, so that neighbors round alike.
                    let p = (p / step).round() * step - origin;
                    out.positions.push(p.as_vec3());
                    out.normals.push(up.as_vec3());
                    out.tangents.push(east.as_vec3().extend(1.0));
                    let texel = (1i64 << tile.level) as f64;
                    out.uvs.push(Vec2::new(
                        map_uv((v[0] - west) as f64 / texel),
                        map_uv((v[1] - north) as f64 / texel),
                    ));
                    out.positions.len() as u32 - 1
                });
                out.indices.push(i);
            }
            out
        })
        .collect()
}

/// The vertices that the triangles split at `v` were made by splitting at: the apexes of the
/// triangles whose longest side `v` halves.
fn parents([x, y]: Vertex, whole: i64) -> impl Iterator<Item = Vertex> {
    let low = |c: i64| {
        if c == 0 {
            whole
        } else {
            1 << c.trailing_zeros()
        }
    };
    let s = low(x).min(low(y));
    let around = if s == whole {
        Vec::new()
    } else if low(x) == low(y) {
        // The middle of a square of width 2 s, split along the diagonal between the corners
        // whose places in the grid of such squares add up to an even number.
        let even = ((x - s) / (2 * s) + (y - s) / (2 * s)) % 2 == 0;
        if even {
            vec![[x + s, y - s], [x - s, y + s]]
        } else {
            vec![[x - s, y - s], [x + s, y + s]]
        }
    } else if low(x) == s {
        vec![[x, y - s], [x, y + s]]
    } else {
        vec![[x - s, y], [x + s, y]]
    };
    // The whole square's corners are there from the start.
    around
        .into_iter()
        .filter(move |v| v.iter().any(|c| c % whole != 0))
}

impl MeshOptions {
    /// The heights to [`mesh`] at `relief`'s texels, which are `texel` m wide: the ground's, and
    /// the sea floor's where there is none, which `floor` gives in m for a texel's index. The
    /// floor stays under the sea by at least [`Self::least_height`].
    pub fn ground(&self, relief: &Relief, texel: f64, floor: impl Fn(usize) -> f64) -> Vec<f32> {
        let away = distance_to_ground(relief);
        let height = |(t, (&h, away)): (usize, (&f32, f32))| {
            if h.is_nan() {
                let away = f64::from(away);
                let shore = -away * texel * self.shelf;
                let floor = floor(t).min(-self.least_height);
                (shore + (floor - shore) * away / f64::from(GUTTER)) as f32
            } else if h < 0.0 {
                h
            } else {
                h.max(self.least_height as f32)
            }
        };
        let heights = relief.heights.iter().zip(away);
        heights.enumerate().map(height).collect()
    }
}

/// A tile's heights at its texels' corners, over ground and the sea floor.
struct Ground {
    tile: Tile,
    /// From the first corner inside the tile's maps, [`Self::ACROSS`] a side.
    heights: Vec<f32>,
}

impl Ground {
    /// Corners with four texels around them.
    const ACROSS: usize = MAP_TEXELS as usize - 1;

    fn new(tile: Tile, texels: &[f32]) -> Self {
        let size = MAP_TEXELS as usize;
        assert_eq!(texels.len(), size * size);
        let heights = (0..Self::ACROSS * Self::ACROSS)
            .map(|i| {
                let (x, y) = (i % Self::ACROSS, i / Self::ACROSS);
                let at = |x: usize, y: usize| texels[y * size + x];
                (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1)) / 4.0
            })
            .collect();
        Self { tile, heights }
    }

    fn height(&self, [x, y]: Vertex) -> f64 {
        let [west, north, _] = self.tile.rect();
        let corner =
            |c: i64, from: i64| ((c - from) >> self.tile.level) as usize + GUTTER as usize - 1;
        f64::from(self.heights[corner(y, north) * Self::ACROSS + corner(x, west)])
    }

    /// The tile's vertices that the mesh would miss by more than the options allow, and its
    /// middle, which keeps every triangle within one tile.
    fn wanted(&self, domain: &Domain, radius: f64, options: &MeshOptions) -> Vec<Vertex> {
        let [west, north, size] = self.tile.rect();
        let texel = 1i64 << self.tile.level;
        let allowed = options.error * domain.texel(self.tile.level);
        let mut out = vec![[west + size / 2, north + size / 2]];
        let mut s = i64::from(options.closest) * texel;
        while s < size {
            for j in 0..=size / s {
                for i in 0..=size / s {
                    if i % 2 == 0 && j % 2 == 0 {
                        continue;
                    }
                    let [x, y] = [west + i * s, north + j * s];
                    let ends = if i % 2 == 1 && j % 2 == 1 {
                        // Between the corners `parents` doesn't name.
                        if ((x - s) / (2 * s) + (y - s) / (2 * s)) % 2 == 0 {
                            [[x - s, y - s], [x + s, y + s]]
                        } else {
                            [[x + s, y - s], [x - s, y + s]]
                        }
                    } else if i % 2 == 1 {
                        [[x - s, y], [x + s, y]]
                    } else {
                        [[x, y - s], [x, y + s]]
                    };
                    let [a, b] = ends.map(|v| self.height(v));
                    let half = 0.5
                        * domain.unit
                        * ((ends[1][0] - ends[0][0]) as f64)
                            .hypot((ends[1][1] - ends[0][1]) as f64);
                    // A straight side sinks below the sphere it spans.
                    let side = 0.5 * (a + b) - half * half / (2.0 * radius);
                    let h = self.height([x, y]);
                    if (h - side).abs() > allowed || (h > 0.0) != (side > 0.0) {
                        out.push([x, y]);
                    }
                }
            }
            s *= 2;
        }
        out
    }
}

/// How far each texel without ground is from ground, in texels, up to a gutter's width: by
/// steps along and across the grid, as a chamfer of 1 and the square root of 2.
fn distance_to_ground(relief: &Relief) -> Vec<f32> {
    use std::f32::consts::SQRT_2;
    let size = relief.size;
    let far = GUTTER as f32;
    let mut d: Vec<f32> = relief
        .heights
        .iter()
        .map(|h| if h.is_nan() { far } else { 0.0 })
        .collect();
    let mut pass = |order: &mut dyn Iterator<Item = usize>, sign: isize| {
        for t in order {
            let (x, y) = ((t % size) as isize, (t / size) as isize);
            for (dx, dy, step) in [
                (-1, 0, 1.0),
                (0, -1, 1.0),
                (-1, -1, SQRT_2),
                (1, -1, SQRT_2),
            ] {
                let (x, y) = (x + sign * dx, y + sign * dy);
                let inside = 0..size as isize;
                if inside.contains(&x) && inside.contains(&y) {
                    d[t] = d[t].min(d[y as usize * size + x as usize] + step);
                }
            }
        }
    };
    pass(&mut (0..size * size), 1);
    pass(&mut (0..size * size).rev(), -1);
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    use orr_terrain::Chart;

    use crate::planet;

    const BALL: Chart = Chart::sphere(DVec3::ZERO, planet::RADIUS);

    fn domain() -> Domain {
        Domain {
            origin: DVec2::new(-8000.0, 9000.0),
            unit: 1.0,
            root: 5,
        }
    }

    /// Ridges of several widths, partly below sea level, m.
    fn hill(at: DVec2) -> f64 {
        let wave = |x: f64, y: f64, width: f64, height: f64| {
            height * (at.dot(DVec2::new(x, y)) * std::f64::consts::TAU / width).sin()
        };
        150.0
            + wave(0.8, 0.6, 9000.0, 420.0)
            + wave(-0.6, 0.8, 2100.0, 90.0)
            + wave(0.28, 0.96, 330.0, 9.0)
            + wave(1.0, 0.0, 61.0, 0.8)
    }

    #[test]
    fn tiles_of_any_level_share_their_borders() {
        // A coarse tile beside finer ones, two levels apart in places, over hills that run into
        // the sea.
        let d = domain();
        let t = |level, x, y| Tile { level, x, y };
        let mut tiles = vec![t(4, 0, 0), t(4, 0, 1), t(4, 1, 1)];
        tiles.extend([t(3, 2, 0), t(3, 2, 1), t(3, 3, 1)]);
        tiles.extend([t(2, 6, 0), t(2, 7, 0), t(2, 6, 1), t(2, 7, 1)]);
        let across = MAP_TEXELS as usize;
        let options = MeshOptions {
            closest: 4,
            ..MeshOptions::default()
        };
        let grounds: Vec<Vec<f32>> = tiles
            .par_iter()
            .map(|&t| {
                let [west, north, _] = t.rect();
                let texel = d.texel(t.level);
                let at = |corner: i64, i: usize| {
                    corner as f64 + (i as f64 + 0.5 - f64::from(GUTTER)) * texel
                };
                let heights = (0..across * across).map(|i| {
                    let h = hill(d.at(at(west, i % across), at(north, i / across)));
                    if h > 0.0 { h as f32 } else { f32::NAN }
                });
                let relief = Relief {
                    size: across,
                    heights: heights.collect(),
                    slopes: Vec::new(),
                    cover: Vec::new(),
                };
                options.ground(&relief, texel, |_| -300.0)
            })
            .collect();
        let meshes = mesh(&d, &BALL, &tiles, &grounds, &options);

        // Every edge is shared by two triangles that run it opposite ways, or lies on the
        // square's border; and every triangle faces up.
        let mut edges: FxHashMap<[[i64; 3]; 2], i32> = FxHashMap::default();
        let mut count = 0;
        for m in &meshes {
            count += m.indices.len() / 3;
            let world = |i: u32| m.positions[i as usize].as_dvec3() + m.origin;
            for c in m.indices.chunks(3) {
                let p = [c[0], c[1], c[2]].map(world);
                let n = (p[1] - p[0]).cross(p[2] - p[0]);
                assert!(n.dot(Map::up(&BALL, p[0])) > 0.0, "a triangle faces down");
                let key = p.map(|p| (p / m.step).round().to_array().map(|c| c as i64));
                for i in 0..3 {
                    *edges.entry([key[i], key[(i + 1) % 3]]).or_default() += 1;
                }
            }
        }
        let open = edges
            .iter()
            .filter(|&(&[a, b], &n)| {
                assert_eq!(n, 1, "an edge runs the same way twice");
                !edges.contains_key(&[b, a])
            })
            .count();
        let whole = f64::from(512 << 5);
        let border = |[x, y]: [f64; 2]| [x, y].iter().any(|&c| c == 0.0 || c == whole);
        // Vertices on the border, as many as the edges between them.
        let mut on_border = FxHashSet::default();
        for m in &meshes {
            let [west, north, _] = m.tile.rect();
            let texel = (1i64 << m.tile.level) as f64;
            for uv in &m.uvs {
                let at = |uv: f32, from: i64| {
                    let texels = f64::from(uv) * f64::from(MAP_TEXELS) - f64::from(GUTTER);
                    from as f64 + (texels * texel).round()
                };
                let v = [at(uv.x, west), at(uv.y, north)];
                if border(v) {
                    on_border.insert(v.map(|c| c as i64));
                }
            }
        }
        assert_eq!(open, on_border.len(), "an edge inside the square is open");
        let full: usize = tiles.len() * 2 * (TILE_TEXELS / options.closest).pow(2) as usize;
        assert!(count * 5 < full, "{count} triangles of {full} is not few");
    }

    #[test]
    fn a_rim_keeps_every_vertex_beside_a_hole() {
        // The coarser level's, then the closest that vertices can lie.
        rim(3, 2);
        rim(0, 1);
    }

    fn rim(level: u32, closest: u32) {
        let d = domain();
        let hole = Tile { level, x: 1, y: 1 };
        let tiles: Vec<Tile> = (0..16)
            .map(|i| Tile {
                level,
                x: i % 4,
                y: i / 4,
            })
            .filter(|&t| t != hole)
            .collect();
        let flat = vec![vec![100.0; (MAP_TEXELS as usize).pow(2)]; tiles.len()];
        let options = MeshOptions {
            closest,
            rim: true,
            ..MeshOptions::default()
        };
        let [west, north, size] = hole.rect();
        let step = i64::from(closest) << level;
        let mut kept = FxHashSet::default();
        for m in mesh(&d, &BALL, &tiles, &flat, &options) {
            let [x, y, _] = m.tile.rect();
            let texel = f64::from(1u32 << level);
            for uv in &m.uvs {
                let at = |uv: f32, from: i64| {
                    let texels = f64::from(uv) * f64::from(MAP_TEXELS) - f64::from(GUTTER);
                    from + (texels * texel).round() as i64
                };
                kept.insert([at(uv.x, x), at(uv.y, y)]);
            }
        }
        for along in (0..=size).step_by(step as usize) {
            for v in [[along, 0], [along, size], [0, along], [size, along]] {
                assert!(kept.contains(&[west + v[0], north + v[1]]), "{v:?}");
            }
        }
    }
}
