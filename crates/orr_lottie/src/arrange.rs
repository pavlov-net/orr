//! Lines on the grid: those near a point, and their cuts where they meet.

use orr::math::DVec2;
use rustc_hash::{FxHashMap, FxHashSet};

/// Points nearer to each other than this many grid units are one. Cutting moves a point by up
/// to a unit each time, so two cuts of one crossing differ by a few.
pub(crate) const WELD: f64 = 16.0;

/// Squares across the longest line's extent, which bounds how many a line lies in.
const SQUARES: f64 = 128.0;

type Line = [DVec2; 2];

/// Lines by the squares they come near.
pub(crate) struct Near {
    square: f64,
    lines: Vec<Line>,
    by_square: FxHashMap<[i64; 2], Vec<u32>>,
}

impl Near {
    /// Finds lines up to `reach` away.
    pub(crate) fn new(lines: Vec<Line>, reach: f64) -> Self {
        let longest = lines
            .iter()
            .map(|[a, b]| (b - a).abs().max_element())
            .fold(0.0, f64::max);
        let square = reach.max(longest / SQUARES);
        let mut by_square: FxHashMap<[i64; 2], Vec<u32>> = FxHashMap::default();
        let index = |v: f64| (v / square).floor() as i64;
        for (i, &[a, b]) in lines.iter().enumerate() {
            let (a, b) = if a.x <= b.x { (a, b) } else { (b, a) };
            for x in index(a.x - reach)..=index(b.x + reach) {
                // The part of the line within reach of the column.
                let at = |edge: f64| {
                    if a.x == b.x {
                        None
                    } else {
                        Some(a.lerp(b, ((edge - a.x) / (b.x - a.x)).clamp(0.0, 1.0)).y)
                    }
                };
                let from = at(x as f64 * square - reach).unwrap_or(a.y);
                let to = at((x + 1) as f64 * square + reach).unwrap_or(b.y);
                for y in index(from.min(to) - reach)..=index(from.max(to) + reach) {
                    by_square.entry([x, y]).or_default().push(i as u32);
                }
            }
        }
        Self {
            square,
            lines,
            by_square,
        }
    }

    /// The lines that may be within reach of `p`.
    fn around(&self, p: DVec2) -> &[u32] {
        let square = (p / self.square).floor();
        self.by_square
            .get(&[square.x as i64, square.y as i64])
            .map_or(&[], Vec::as_slice)
    }

    /// The distance from `p` to the nearest line, infinite where none is within reach.
    pub(crate) fn distance(&self, p: DVec2) -> f64 {
        self.around(p)
            .iter()
            .map(|&i| {
                let [a, b] = self.lines[i as usize];
                p.distance(a.lerp(b, along(p, [a, b]).clamp(0.0, 1.0)))
            })
            .fold(f64::INFINITY, f64::min)
    }
}

/// How far along a line the point nearest to `p` is, 0 at its start and 1 at its end.
fn along(p: DVec2, [a, b]: Line) -> f64 {
    (p - a).dot(b - a) / (b - a).length_squared()
}

/// Points, and lines between them that meet nowhere else.
#[derive(Default)]
pub(crate) struct Arrangement {
    pub(crate) points: Vec<DVec2>,
    by_square: FxHashMap<[i64; 2], Vec<u32>>,
    /// Each from its lower index.
    pub(crate) lines: Vec<[u32; 2]>,
}

impl Arrangement {
    /// Cuts closed outlines where they cross or touch.
    pub(crate) fn new<'a>(outlines: impl Iterator<Item = &'a [DVec2]>) -> Self {
        let mut s = Self::default();
        let mut lines = FxHashSet::default();
        for outline in outlines {
            let points: Vec<u32> = outline.iter().map(|&p| s.point(p)).collect();
            for (i, &b) in points.iter().enumerate() {
                let a = points[(i + points.len() - 1) % points.len()];
                add(&mut lines, a, b);
            }
        }
        s.lines = lines.into_iter().collect();
        s.lines.sort_unstable();
        // A cut moves its line by up to the welding distance, onto others it didn't meet.
        while s.cut() {}
        s
    }

    /// The point at `p`, or the one it is welded to.
    fn point(&mut self, p: DVec2) -> u32 {
        let square = (p / WELD).floor();
        let square = [square.x as i64, square.y as i64];
        for (dx, dy) in (-1..=1).flat_map(|dx| (-1..=1).map(move |dy| (dx, dy))) {
            let near = self.by_square.get(&[square[0] + dx, square[1] + dy]);
            for &i in near.into_iter().flatten() {
                if p.distance_squared(self.points[i as usize]) < WELD * WELD {
                    return i;
                }
            }
        }
        let i = self.points.len() as u32;
        self.points.push(p);
        self.by_square.entry(square).or_default().push(i);
        i
    }

    /// Cuts every line at the points on it and at its crossings, and says whether there were
    /// any.
    fn cut(&mut self) -> bool {
        let ends = |[a, b]: [u32; 2]| [self.points[a as usize], self.points[b as usize]];
        let near = Near::new(self.lines.iter().map(|&l| ends(l)).collect(), WELD);
        let mut cuts: Vec<(u32, u32)> = Vec::new();
        for (i, &p) in self.points.iter().enumerate() {
            for &l in near.around(p) {
                let line = near.lines[l as usize];
                let t = along(p, line);
                if !self.lines[l as usize].contains(&(i as u32))
                    && (0.0..=1.0).contains(&t)
                    && p.distance_squared(line[0].lerp(line[1], t)) < WELD * WELD
                {
                    cuts.push((l, i as u32));
                }
            }
        }
        let mut crossings = Vec::new();
        for list in near.by_square.values() {
            for (i, &l) in list.iter().enumerate() {
                for &m in &list[i + 1..] {
                    let ([a, b], [c, d]) = (self.lines[l as usize], self.lines[m as usize]);
                    if a == c || a == d || b == c || b == d {
                        continue;
                    }
                    let ([a, b], [c, d]) = (near.lines[l as usize], near.lines[m as usize]);
                    let side = |p: DVec2, q: DVec2, r: DVec2| (q - p).perp_dot(r - p);
                    let (sc, sd) = (side(a, b, c), side(a, b, d));
                    let (sa, sb) = (side(c, d, a), side(c, d, b));
                    if (sc > 0.0) != (sd > 0.0) && (sa > 0.0) != (sb > 0.0) {
                        crossings.push(([l.min(m), l.max(m)], c.lerp(d, sc / (sc - sd))));
                    }
                }
            }
        }
        // The squares come in no fixed order, and the points made do.
        crossings.sort_by_key(|c| c.0);
        crossings.dedup_by_key(|c| c.0);
        for ([l, m], p) in crossings {
            let i = self.point(p);
            cuts.extend([(l, i), (m, i)]);
        }
        cuts.retain(|&(l, i)| !self.lines[l as usize].contains(&i));
        if cuts.is_empty() {
            return false;
        }
        let place =
            |&(l, i): &(u32, u32)| (l, along(self.points[i as usize], near.lines[l as usize]));
        cuts.sort_by(|a, b| {
            let (a, b) = (place(a), place(b));
            a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))
        });
        let mut lines = FxHashSet::default();
        let mut cuts = cuts.into_iter().peekable();
        for (l, &[start, end]) in self.lines.iter().enumerate() {
            let mut from = start;
            while let Some((_, i)) = cuts.next_if(|c| c.0 == l as u32) {
                add(&mut lines, from, i);
                from = i;
            }
            add(&mut lines, from, end);
        }
        self.lines = lines.into_iter().collect();
        self.lines.sort_unstable();
        true
    }
}

fn add(lines: &mut FxHashSet<[u32; 2]>, a: u32, b: u32) {
    if a != b {
        lines.insert([a.min(b), a.max(b)]);
    }
}
