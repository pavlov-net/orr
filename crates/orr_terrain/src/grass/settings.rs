//! What a field draws and traces, and the sizes that follow from it.

use crate::shaders::grass::bands::{CAST_NEAR, CHORD_WIDTH, TUFT_BLADE_AREA, WIDEN_MAX};
use crate::shaders::grass::blades::{
    BLADE_LENGTH, CASTER_SLICE_CHORD, CASTER_SLICE_EXACT, CELL_COUNT, CELLS, CHORD_BLOCK,
    CHORD_THINNING, CHORD_THINNING_AGAIN, FULL_STEPS, SLICE, TUFT_REACH,
};
use crate::shaders::grass::palette::DRYNESS_HEIGHT_MAX;

/// The side of a tile, m.
pub(crate) const TILE: f32 = 8.0;
/// A full blade's one-sided area over its widest width times its height: the tapered, bent
/// ribbon of `blade_point`, mean over the blades' leans.
const BLADE_AREA_PER_WIDTH_HEIGHT: f32 = 0.744;
/// The largest height variance a palette entry may have.
pub(crate) const HEIGHT_VARIANCE_MAX: f32 = 0.9;

/// What a field draws and what of it rays trace. Fixed for the life of a
/// [`Grass`](super::Grass): the field's memory is sized from it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrassSettings {
    /// Candidate blades per m^2: what stands within `full` m of the eye where the site's
    /// cover is 1.
    pub density: f32,
    /// Every candidate is drawn nearer the eye than this; past it the share drawn falls
    /// linearly to a quarter at `tuft_start`, each blade wider to hold the ground the dropped
    /// ones covered.
    pub full: f32,
    /// Past this tufts take the blades' place, one by one and each by its own distance: seven arms
    /// around a root, standing for several blades, thinning linearly to `tuft_far` at `range`.
    pub tuft_start: f32,
    /// Past this only tufts are drawn: at most `range`, as blades don't shrink toward it. The farther
    /// it lies from `tuft_start`, the less the change shows as the eye moves.
    pub tuft_full: f32,
    /// Past this tufts shrink in height, to none at `range`.
    pub height_fade: f32,
    /// No blade is drawn past this. The field's tiles reach this far from the eye.
    pub range: f32,
    /// Tufts per m^2 at `range` where the site's cover is 1.
    pub tuft_far: f32,
    /// The blades rays trace as they are drawn, at most: the cells nearest the eye, as far as
    /// this many reach short of `tuft_start`.
    pub exact_blades: u32,
    /// Past this the blades traced thin out at random, to none at `cast_range`.
    pub cast_fade: f32,
    /// No blade past this is traced; 0 traces none. Within it rays trace every blade the
    /// cover grows, whatever the draw's bands keep.
    pub cast_range: f32,
    /// The chords that stand for the other drawn blades in that range, at most: one for as
    /// many of a cell's blades as keeps their number under it. A chord widens for the blades it
    /// stands for only so far; what more they would shade comes from the look of the stand
    /// about them, so fewer chords leave less of the grass's own shadows.
    pub chords: u32,
    /// Both ranges count a blade outside the view farther than it is, so most of what is
    /// traced lies where the camera looks: the half angle of the cone around the view's
    /// direction, on the ground plane, within which a blade counts at its distance.
    pub cast_cone: f32,
    /// How many times its distance a blade directly behind the eye counts at for those two
    /// ranges, with blades between there and the cone in between; 1 counts every direction
    /// alike.
    pub cast_stretch: f32,
    /// A blade's height in m, shortest and tallest, before its palette entry, the ground's
    /// dryness and the site's cover scale it.
    pub height: [f32; 2],
    /// How tightly blades gather in tufts of up to 14, 0 to 1, where they do
    /// least and where they do most: 0 spreads them evenly, as on a lawn. The ground wanders
    /// between the two over `tuft_wander` m.
    pub tuftedness: [f32; 2],
    /// See `tuftedness`.
    pub tuft_wander: f32,
    /// How much of a blade's height and tint its whole tuft shares, 0 to 1.
    pub tuft_likeness: f32,
    /// A blade's width in m where it is widest, of the narrowest and of the widest.
    pub width: [f32; 2],
    /// The most the site's `Cover.height` scales a blade.
    pub cover_height_max: f32,
    /// The drawn candidates whose height and cover the field keeps from frame to frame, at most, at
    /// 12 bytes each. It asks the site again for those past them in every frame, and for every pixel
    /// that shows one. 0 keeps none, which suits a site that only reads a texture or two.
    pub kept_blades: u32,
}

impl Default for GrassSettings {
    fn default() -> Self {
        Self {
            density: 500.0,
            full: 40.0,
            tuft_start: 50.0,
            tuft_full: 60.0,
            height_fade: 55.0,
            range: 160.0,
            tuft_far: 3.0,
            exact_blades: 16_384,
            cast_fade: 35.0,
            cast_range: 50.0,
            chords: 131_072,
            cast_cone: 1.05,
            cast_stretch: 3.0,
            height: [0.16, 0.33],
            tuftedness: [0.1, 0.9],
            tuft_wander: 3.0,
            tuft_likeness: 0.6,
            width: [0.006, 0.0115],
            cover_height_max: 1.0,
            kept_blades: 1 << 21,
        }
    }
}

/// How the field moves and thins, free to change between frames
/// ([`Grass::look`](super::Grass::look)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// How far the strongest wind slides a blade's tip, in m per m of its height. The blade keeps
    /// its length.
    pub sway: f32,
    /// The wind that slides it half as far, m/s, as the scene's [`Wind`](orr::scene::Wind) gives
    /// it.
    pub stiffness: f32,
    /// Seconds a blade takes to swing there and back by itself.
    pub sway_period: f32,
    /// The size in m of the clumps that blades stand or fail in where the cover is partial.
    pub clump_size: f32,
    /// How much of a blade's chance to stand follows those clumps, 0 to 1: 0 thins the field
    /// blade by blade, 1 cuts hard-edged clumps.
    pub clumpiness: f32,
    /// How much light crosses a blade, over how much it reflects: what makes grass glow with
    /// the sun behind it. 0 for none.
    pub translucency: f32,
    /// The color of the ground between the blades on the whole, linear Rec.2020: what it throws
    /// up at blades too far off for rays to meet them.
    pub soil: [f32; 3],
    /// Whether rays see the blades within the cast range. Off, rays see none, and every blade
    /// takes the look of the stand about it, as those past the range do.
    pub traced: bool,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            sway: 0.8,
            stiffness: 8.0,
            sway_period: 4.0,
            clump_size: 5.0,
            clumpiness: 0.0,
            translucency: 0.6,
            soil: [0.2, 0.15, 0.1],
            traced: true,
        }
    }
}

/// What rays trace of a field, as the kernels read it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Traced {
    /// Cells nearer, by `cast_distance`, trace the blades they draw.
    pub(crate) exact: f32,
    /// No blade past this, by `cast_distance`, is traced.
    pub(crate) range: f32,
    /// The chords' budget term (`chord_keep`).
    pub(crate) budget: f32,
    /// `Field.cast_cone` and `Field.cast_stretch`.
    pub(crate) cone: f32,
    pub(crate) stretch: f32,
}

impl Traced {
    /// `blades.slang` `chord_keep`.
    fn chord_keep(&self, cast: f32) -> f32 {
        let beyond = (cast - self.exact).max(0.0);
        if beyond <= 0.0 {
            return 1.0;
        }
        let ramp = (beyond / (self.range - self.exact).max(1e-3)).clamp(0.0, 1.0);
        let thinning = (1.0 - CHORD_THINNING * ramp) * (1.0 - CHORD_THINNING_AGAIN * ramp);
        thinning * (1.0 - (-self.budget / (beyond * beyond)).exp())
    }

    /// `blades.slang` `chord_stride`.
    fn chord_stride(&self, cast: f32, ranks: u32) -> u32 {
        ((1.0 / self.chord_keep(cast).max(1e-6)).round() as u32).clamp(1, ranks.max(1))
    }

    /// `bands.slang` `cast_distance` of a point `d` m from the eye whose direction makes an
    /// angle of cosine `cos` with the view's.
    fn distance(&self, d: f32, cos: f32) -> f32 {
        d + (d - CAST_NEAR).max(0.0) * self.more(cos)
    }

    fn more(&self, cos: f32) -> f32 {
        (self.stretch - 1.0) * (self.cone - cos).max(0.0) / (self.cone + 1.0)
    }

    /// How far from the eye that distance is `reach`, in that direction.
    fn radius(&self, reach: f32, cos: f32) -> f32 {
        let more = self.more(cos);
        reach.min((reach + CAST_NEAR * more) / (1.0 + more))
    }

    /// `blades.slang` `cast_slope`.
    fn slope(&self) -> f32 {
        self.stretch + (self.stretch - 1.0) / (self.cone + 1.0)
    }
}

/// What a blade hides of a plane, over its height times its width, on average over the shapes blades
/// take and the ways they face, and less for how tufts bunch them.
const HIDES: f32 = 0.36;

impl GrassSettings {
    /// Whether a field can be made with these settings ([`Grass::new`](super::Grass::new)
    /// checks them): finite, ordered bands and sizes that its lists can name.
    pub fn check(&self) -> crate::Result<()> {
        let s = self;
        let sized = s.density > 0.0
            && s.full > 0.0
            && s.full <= s.tuft_start
            && s.tuft_start <= s.tuft_full
            && s.tuft_full <= s.range
            && (0.0..s.range).contains(&s.height_fade)
            && s.tuft_far >= 0.0
            && s.cast_fade <= s.cast_range
            && s.cover_height_max > 0.0
            && (0.0..=std::f32::consts::PI).contains(&s.cast_cone)
            && s.height[0] <= s.height[1]
            && 0.0 <= s.tuftedness[0]
            && s.tuftedness[0] <= s.tuftedness[1]
            && s.tuftedness[1] <= 1.0
            && s.tuft_wander > 0.0
            && (0.0..=1.0).contains(&s.tuft_likeness)
            && s.width[0] <= s.width[1]
            && [
                s.density,
                s.full,
                s.tuft_start,
                s.tuft_full,
                s.height_fade,
                s.range,
                s.tuft_far,
                s.cast_fade,
                s.cast_range,
                s.cast_cone,
                s.cast_stretch,
                s.tuft_wander,
                s.height[0],
                s.height[1],
                s.width[0],
                s.width[1],
                s.cover_height_max,
            ]
            .iter()
            .all(|v| v.is_finite());
        // The window is twice this many tiles and one a side, and an item names its tile in 16
        // bits.
        let fits = ((s.range + s.reach()) / TILE).ceil() <= 127.0;
        if !(sized && fits) {
            return Err(crate::Error::Input(
                "the settings need a finite density, ranges and a cover height above 0, a full band no farther than the tufts' start, a tufts' start no farther than where only tufts are drawn, that no farther than the range, a height fade from 0 to short of the range, a cast fade no farther than the cast range, tufts and a sway of at least 0, a cast cone from 0 to short of a half turn, height and width from smaller to larger, tufts from 0 to 1 that wander over more than 0 m, and a range an item's 16 bits can name the tiles of",
            ));
        }
        if s.strata().pow(2) * CELL_COUNT > 1 << 14 {
            return Err(crate::Error::Input(
                "the density is too large: an item names its slice in 14 bits",
            ));
        }
        Ok(())
    }

    /// The share of the candidates that stand as tufts at `range`.
    pub(crate) fn tuft_far_share(&self) -> f32 {
        (self.tuft_far / self.density).min(1.0)
    }

    /// The mean one-sided area in m^2 of a candidate blade, before the site's cover, its
    /// palette entry and the ground's dryness scale it. A field grown to hold a leaf area
    /// at full cover takes that area over this as its `density`.
    pub fn mean_blade_area(&self) -> f32 {
        let mean = |[lo, hi]: [f32; 2]| 0.5 * (lo + hi);
        BLADE_AREA_PER_WIDTH_HEIGHT * mean(self.width) * mean(self.height)
    }

    /// The mean height in m of a candidate blade, before its palette entry and the cover scale it.
    pub(crate) fn mean_height(&self) -> f32 {
        0.5 * (self.height[0] + self.height[1])
    }

    /// m^2 per m of the blades' height: what the candidates over a m^2 hide of a plane,
    /// whichever way it faces.
    pub(crate) fn depth_per_height(&self) -> f32 {
        HIDES * self.density * 0.5 * (self.width[0] + self.width[1])
    }

    /// Candidate blades per cell.
    pub(crate) fn ranks(&self) -> u32 {
        let cell = TILE / CELLS as f32;
        (self.density * cell * cell).round().max(1.0) as u32
    }

    /// `Field.strata`: the squares a side that a cell's blades stand in, enough that one
    /// square's ranks fit an exact caster item.
    pub(crate) fn strata(&self) -> u32 {
        let squares = self.ranks().div_ceil(CASTER_SLICE_EXACT);
        (1..).find(|side| side * side >= squares).unwrap_or(1)
    }

    /// `Field.strata_step`: coprime to the strata's squares and near the golden share of
    /// them, so consecutive ranks stand in squares far apart.
    pub(crate) fn strata_step(&self) -> u32 {
        let count = self.strata().pow(2);
        let gcd = |mut a: u32, mut b: u32| {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let near = ((count as f32 * 0.618).round() as u32).max(1);
        (near..).find(|&step| gcd(step, count) == 1).unwrap_or(1)
    }

    /// The tiles per side of the field's window: every tile with a blade in range of an eye
    /// anywhere in the tile at its middle.
    pub(crate) fn tiles(&self) -> u32 {
        2 * ((self.range + self.reach()) / TILE).ceil() as u32 + 1
    }

    /// The tallest a blade stands under any palette table.
    pub(crate) fn height_bound(&self) -> f32 {
        self.height_most(HEIGHT_VARIANCE_MAX)
    }

    /// The tallest a blade stands under a palette table whose largest height variance is
    /// `variance` (`Field.height_max`).
    pub(crate) fn height_most(&self, variance: f32) -> f32 {
        self.height[1] * self.cover_height_max * DRYNESS_HEIGHT_MAX * (1.0 + variance)
    }

    /// How far a tile's box reaches past its square, at most (`blade_reach_max`): a blade's
    /// arc and the widest chord.
    pub(crate) fn reach(&self) -> f32 {
        self.height_bound() * BLADE_LENGTH + 0.5 * self.width[1] * WIDEN_MAX * CHORD_WIDTH
    }

    /// How far from the cells a tuft belongs to a blade of it may root (`Field.tuft_stray`).
    pub(crate) fn stray(&self) -> f32 {
        TUFT_REACH * self.tuftedness[1] * TILE / (CELLS * self.strata()) as f32
    }

    /// The shape of the distance what rays trace is measured by (`bands.slang`
    /// `cast_distance`): the cosine of [`Self::cast_cone`], and the stretch directly behind. A
    /// cone whose cosine is -1, as it already is in f32 short of a half turn, holds every
    /// direction: it stretches none, where its cosine plus 1 would divide the stretch by 0.
    fn cast_shape(&self) -> [f32; 2] {
        let cone = self.cast_cone.cos();
        if cone <= -1.0 {
            return [1.0, 1.0];
        }
        [cone, self.cast_stretch.max(1.0)]
    }

    /// What the kernels read: the reach of the exact cells and the chords' budget term, fitted
    /// to their budgets with every blade in reach standing.
    pub(crate) fn traced(&self) -> Traced {
        /// The budget term of chords that no budget limits, and the smallest one tried.
        const UNBOUNDED: f32 = 1.0e6;
        const LEAST: f32 = 1.0 / 4096.0;
        let [cone, stretch] = self.cast_shape();
        let mut t = Traced {
            exact: 0.0,
            range: 0.0,
            budget: UNBOUNDED,
            cone,
            stretch,
        };
        if self.cast_range > 0.0 {
            t.range = self.cast_range;
            // The reach whose blades fit the budget: their number grows with it.
            let (mut lo, mut hi) = (0.0, self.tuft_start.min(self.cast_range));
            for _ in 0..24 {
                let mid = 0.5 * (lo + hi);
                if self.traced_within(&t, mid, false) <= f64::from(self.exact_blades) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            t.exact = lo;
            // The largest budget term whose chords fit theirs, by halves of its log. Chords
            // within the exact cells' reach stand for one blade each, whatever the term.
            let exact = self.traced_within(&t, t.exact, true);
            let chords = |t: &Traced| self.traced_within(t, t.range, true) - exact;
            if chords(&t) > f64::from(self.chords) {
                let (mut lo, mut hi) = (LEAST.log2(), UNBOUNDED.log2());
                for _ in 0..32 {
                    let mid = 0.5 * (lo + hi);
                    t.budget = mid.exp2();
                    if chords(&t) <= f64::from(self.chords) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                t.budget = lo.exp2();
            }
        }
        t
    }

    /// The blades traced within `reach` m of the eye by `cast_distance`, on flat ground at
    /// full cover: all of them to `cast_fade`, thinning to none at `cast_range`
    /// (`blade_traced`), or with `chords` the chords that stand for them (`chord_stride`).
    fn traced_within(&self, t: &Traced, reach: f32, chords: bool) -> f64 {
        const ANGLES: u32 = 256;
        const STEP: f32 = 0.125;
        let mut blades = 0.0;
        for a in 0..ANGLES {
            let angle = (a as f32 + 0.5) / ANGLES as f32 * std::f32::consts::TAU;
            let cos = angle.cos();
            let radius = t.radius(reach, cos);
            let rings = (radius / STEP).ceil() as u32;
            for k in 0..rings {
                let r = (k as f32 + 0.5) * radius / rings as f32;
                let area = r * (radius / rings as f32) * std::f32::consts::TAU / ANGLES as f32;
                let cast = t.distance(r, cos);
                let mut share = cast_share(self.cast_fade, self.cast_range, cast);
                if chords {
                    share /= t.chord_stride(cast, self.ranks()) as f32;
                }
                blades += f64::from(self.density * share * area);
            }
        }
        blades
    }

    /// A bound on `bands.slang` `band_keep_most` from the nearest distance alone. It never grows with
    /// that distance, so an eye on the ground lists the most.
    fn keep(&self, tufts: bool, distance: f32) -> f32 {
        if distance >= self.range {
            return 0.0;
        }
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t.clamp(0.0, 1.0);
        if tufts {
            let near = (1.0 / (TUFT_BLADE_AREA * WIDEN_MAX)).max(self.tuft_far_share());
            let t = (distance - self.tuft_start) / (self.range - self.tuft_start).max(1e-3);
            return lerp(near, self.tuft_far_share(), t);
        }
        let t = (distance - self.full) / (self.tuft_start - self.full).max(1e-3);
        let taken = (distance - self.tuft_start) / (self.tuft_full - self.tuft_start).max(1e-3);
        lerp(1.0, 1.0 / WIDEN_MAX, t) * (1.0 - taken.clamp(0.0, 1.0))
    }
}

/// `blades.slang` `chord_square_cells`.
fn chord_square_cells(chords: u32) -> u32 {
    match chords {
        17.. => 1,
        5.. => 4,
        _ => 16,
    }
}

/// `bands.slang` `cast_share`.
fn cast_share(fade: f32, range: f32, cast: f32) -> f32 {
    let t = ((cast - fade) / (range - fade).max(1e-3)).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// What a frame lists at most, with the eye where it lists the most.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capacity {
    /// Draw items.
    pub items: u32,
    /// Caster items: the clusters rays trace.
    pub caster_items: u32,
    /// Vertices of those clusters.
    pub vertices: u32,
    /// Blades drawn.
    pub blades: u64,
}

/// What the lists and the batch hold at most, whichever way the eye looks. `None` where a list
/// would hold more than its u32 count can say.
pub(crate) fn capacity(s: &GrassSettings, t: &Traced) -> Option<Capacity> {
    // `cast_distance` counts the most looking along the ground where its cone is narrow, and
    // looking straight down, which leaves every direction a quarter turn off, where it is wide.
    let (along, down) = (listed(s, t, 1.0), listed(s, t, 0.0));
    // Short bands leave most of the blades to the tiles that touch the eye: one, or four about a corner.
    let half = 0.5 * TILE;
    let drawn = [[0.0, 0.0], [half, 0.0], [half, half]].map(|eye| drawn_ranks(s, eye));
    let drawn = drawn.into_iter().max().unwrap_or(0);
    // The eye off the center of a tile, and turned, shifts which tiles and squares count.
    let grow = |n: u64| match n {
        0 => Some(0),
        _ => u32::try_from(n + n / 8 + u64::from(s.tiles())).ok(),
    };
    Some(Capacity {
        items: grow(drawn * u64::from(CELL_COUNT / SLICE))?,
        caster_items: grow(along.caster_items.max(down.caster_items))?,
        vertices: grow(along.vertices.max(down.vertices))?,
        blades: drawn * u64::from(CELL_COUNT),
    })
}

/// The ranks of blades and of tufts that the kernels' draw items cover over all the tiles at full cover,
/// from an eye at `eye` from the middle of the window.
fn drawn_ranks(s: &GrassSettings, eye: [f32; 2]) -> u64 {
    let ranks = s.ranks();
    let kept = |tufts, d| ((s.keep(tufts, d) * ranks as f32).ceil() as u32).min(ranks);
    (0..s.tiles().pow(2))
        .map(|tile| {
            let d = tile_distance(s, tile, eye);
            u64::from(kept(false, d) + kept(true, d))
        })
        .sum()
}

/// How far tile `tile`, with what its blades reach past it, is from an eye at `eye` from the middle of
/// the window on the ground plane.
fn tile_distance(s: &GrassSettings, tile: u32, eye: [f32; 2]) -> f32 {
    let (tiles, reach) = (s.tiles(), s.reach());
    let gap = |place: u32, eye: f32| {
        let lo = (place as f32 - tiles as f32 / 2.0) * TILE - eye;
        (lo.max(-lo - TILE) - reach).max(0.0)
    };
    gap(tile % tiles, eye[0]).hypot(gap(tile / tiles, eye[1]))
}

/// What rays trace of a frame's grass.
struct Listed {
    caster_items: u64,
    vertices: u64,
}

/// The kernels' sums over the tiles at full cover, from the eye at the middle of the window, where the
/// most tiles are near. `ahead` is the length of the view's direction on the ground plane: 1, or 0
/// for an eye that looks straight down.
fn listed(s: &GrassSettings, t: &Traced, ahead: f32) -> Listed {
    let (tiles, ranks) = (s.tiles(), s.ranks());
    let center = tiles as f32 * TILE / 2.0;
    // `cast_distance` of the point at (x, z) from the first tile's corner, looking along x.
    let cast = |x: f32, z: f32| {
        let (dx, dz) = (x - center, z - center);
        let d = dx.hypot(dz);
        t.distance(d, if d > 0.0 { ahead * dx / d } else { 1.0 })
    };
    let cell = TILE / CELLS as f32;
    let (mut caster_items, mut vertices) = (0_u64, 0_u64);
    for tile in 0..tiles * tiles {
        let lo = [(tile % tiles) as f32 * TILE, (tile / tiles) as f32 * TILE];
        let d = tile_distance(s, tile, [0.0; 2]);
        if d >= t.range {
            continue;
        }
        // Rays trace every rank the cover leaves, whatever the draw keeps. Per block of 4 x 4
        // cells, the cells that trace their blades as drawn.
        let mut exact = [0_u32; (CELL_COUNT / CHORD_BLOCK) as usize];
        if d < t.exact {
            for i in 0..CELL_COUNT {
                let (x, z) = (i % CELLS, i / CELLS);
                let at = |lo: f32, k: u32| lo + (k as f32 + 0.5) * cell;
                if cast(at(lo[0], x), at(lo[1], z)) < t.exact {
                    exact[(z / 4 * 4 + x / 4) as usize] += 1;
                }
            }
        }
        let exact_cells: u32 = exact.iter().sum();
        caster_items += u64::from(exact_cells * s.strata().pow(2).min(ranks));
        vertices += u64::from(exact_cells * ranks * (2 * FULL_STEPS + 1));
        // A block's blades stand within half its diagonal, and their tufts' stray, of its center.
        let block_reach = (2.0 * cell * std::f32::consts::SQRT_2 + s.stray()) * t.slope();
        for b in 0..CELL_COUNT / CHORD_BLOCK {
            let at = |lo: f32, k: u32| lo + (k as f32 + 0.5) * 4.0 * cell;
            let d = cast(at(lo[0], b % 4), at(lo[1], b / 4));
            // A block of exact cells has no chords.
            if exact[b as usize] == CHORD_BLOCK || d - block_reach >= t.range {
                continue;
            }
            let chords = ranks.div_ceil(t.chord_stride(d, ranks));
            let cells = chord_square_cells(chords);
            let run = CASTER_SLICE_CHORD / cells;
            caster_items += u64::from(CHORD_BLOCK / cells * chords.div_ceil(run));
            vertices += u64::from(CHORD_BLOCK * chords * 3);
        }
    }
    Listed {
        caster_items,
        vertices,
    }
}
