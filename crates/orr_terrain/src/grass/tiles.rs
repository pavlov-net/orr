//! Which patches stand around the eye, and the copies that place them.

use std::ops::RangeInclusive;

use orr::SceneWriter;
use orr::scene::{InstanceFlags, InstanceRange, InstancesDesc, ModelId, TransformGroupId};
use orr_math::{DVec2, IVec2, Vec2};
use orr_shaders::bytemuck::Zeroable;

use super::levels::{Bend, LEVELS, Reach, size};
use super::patches::Patch;
use super::settings::{ROW, SPACING};
use crate::Result;
use crate::shaders::grass::bends::{BEND_CELL, Ground};
use crate::shaders::grass::blades::{PIECES, Tile};

/// How far in m the eye moves before the tiles are chosen again.
const STEP: f64 = 0.25;
/// The side of a cell of ground, m.
pub(crate) const CELL: f64 = BEND_CELL as f64;
/// How much sooner patches hand over to bigger ones at each try, where the tiles run out.
const COARSER: f32 = 1.1;
/// The share of the tiles below which they hand over later again.
const ROOM: f32 = 0.75;

/// The middle of the tile of `level` at `place` in the world: every other row is moved along by
/// half the spacing.
pub(crate) fn middle(level: u32, place: IVec2) -> DVec2 {
    let along = f64::from(place.x) + 0.5 * f64::from(place.y & 1);
    let step = DVec2::new(f64::from(SPACING), f64::from(ROW));
    DVec2::new(along, f64::from(place.y)) * step * f64::from(size(level))
}

/// The tiles of `level` whose middles lie in `cell`, by z and then x. A middle on a border is the
/// farther cell's.
fn in_cell(level: u32, cell: IVec2) -> impl Iterator<Item = IVec2> {
    let step = DVec2::new(f64::from(SPACING), f64::from(ROW)) * f64::from(size(level));
    let lo = cell.as_dvec2() * CELL / step;
    let hi = (cell + 1).as_dvec2() * CELL / step;
    (lo.y.ceil() as i32..hi.y.ceil() as i32).flat_map(move |z| {
        let along = 0.5 * f64::from(z & 1);
        let first = (lo.x - along).ceil() as i32;
        (first..(hi.x - along).ceil() as i32).map(move |x| IVec2::new(x, z))
    })
}

/// The most tiles of `level` within `range` of an eye, wherever it is: a rectangle of a spacing by
/// a row about each middle lies within the range and half its diagonal, and none overlap.
fn most_tiles(level: u32, range: f32) -> u32 {
    let (along, row) = (SPACING * size(level), ROW * size(level));
    let reach = range + 0.5 * along.hypot(row);
    (std::f32::consts::PI * reach.powi(2) / (along * row)).ceil() as u32
}

/// A patch the scene holds copies of, one per piece.
struct Placed {
    level: u32,
    place: IVec2,
    /// Its turn in radians.
    turn: f32,
    /// The share of its blades that stands.
    share: f32,
    slot: u32,
    copies: Vec<InstanceRange>,
}

/// A cell of ground and the patches whose middles lie in it.
struct Cell {
    /// Where it lies, in cells.
    at: IVec2,
    /// What the ground about its first corner asks for, as last measured.
    bend: Bend,
    /// Whether any grass grows in it.
    grown: bool,
    /// The level that stands alone in it with all its blades, as its tiles were last chosen.
    whole: Option<u32>,
    tiles: Vec<Placed>,
}

impl Cell {
    fn at(at: IVec2) -> Self {
        Self {
            at,
            bend: Bend::NONE,
            grown: true,
            whole: None,
            tiles: Vec::new(),
        }
    }
}

/// The tiles about the eye and their copies.
pub(crate) struct Tiles {
    /// By level, variant and piece.
    models: Vec<Vec<[ModelId; PIECES as usize]>>,
    /// The tiles' slots that may enter.
    free: Vec<u32>,
    most: u32,
    /// How much sooner than the reach asked patches hand over, so that the tiles suffice.
    strain: f32,
    /// The cells to each side of the eye's.
    half: i32,
    /// The window of cells about the eye, each at its place modulo the window's side.
    cells: Vec<Cell>,
    /// The eye and the reach the tiles were chosen for.
    chosen: Option<(DVec2, Reach)>,
    /// Whether the ground was measured to be other than it was when they were.
    moved: bool,
    /// The cells to measure next, once every one was: a walk over the window.
    walk: usize,
    /// The cells nobody measured yet, the nearest last.
    unmeasured: Vec<IVec2>,
}

impl Tiles {
    /// No tiles yet, for the patches `models` within `range` of the eye, at most `most` at once or
    /// as many as cover the range with the biggest.
    pub(crate) fn new(range: f32, most: u32, models: Vec<Vec<[ModelId; PIECES as usize]>>) -> Self {
        let most = most.max(most_tiles(LEVELS - 1, range));
        let half = (f64::from(range) / CELL).ceil() as i32 + 1;
        let side = 2 * half + 1;
        Self {
            models,
            free: (0..most).rev().collect(),
            most,
            strain: 1.0,
            half,
            // No cell of the first window is where these say.
            cells: (0..side * side).map(|_| Cell::at(IVec2::MIN)).collect(),
            chosen: None,
            moved: false,
            walk: 0,
            unmeasured: Vec::new(),
        }
    }

    /// The transforms the tiles take, at most.
    pub(crate) fn transforms(&self) -> u32 {
        PIECES * self.most
    }

    /// The tiles that stand at once, at most.
    pub(crate) fn most(&self) -> u32 {
        self.most
    }

    /// The tiles that stand now.
    pub(crate) fn len(&self) -> usize {
        self.most as usize - self.free.len()
    }

    fn index(&self, cell: IVec2) -> usize {
        let side = 2 * self.half + 1;
        let at = cell.rem_euclid(IVec2::splat(side));
        (at.y * side + at.x) as usize
    }

    /// The bends at the corners of `cell`, by z and then x; none where the window ends.
    fn bends(&self, cell: IVec2) -> [Bend; 4] {
        [IVec2::ZERO, IVec2::X, IVec2::Y, IVec2::ONE].map(|corner| {
            let at = cell + corner;
            let c = &self.cells[self.index(at)];
            if c.at == at { c.bend } else { Bend::NONE }
        })
    }

    /// Up to `most` cells of ground to measure: ones that no one measured yet, the nearest
    /// first, and once there are none a few of the others, since ground changes.
    pub(crate) fn to_measure(&mut self, most: usize) -> Vec<IVec2> {
        let mut ask = Vec::new();
        while ask.len() < most
            && let Some(cell) = self.unmeasured.pop()
        {
            if self.cells[self.index(cell)].at == cell {
                ask.push(cell);
            }
        }
        if ask.is_empty() && self.chosen.is_some() {
            for _ in 0..most / 8 {
                ask.push(self.cells[self.walk].at);
                self.walk = (self.walk + 1) % self.cells.len();
            }
        }
        ask
    }

    /// Takes what was measured of `cell`, unless the window has moved on from it.
    pub(crate) fn measured(&mut self, cell: IVec2, ground: &Ground) {
        let i = self.index(cell);
        let c = &mut self.cells[i];
        let (bend, grown) = (Bend::new(ground.off), ground.cover > 0.0);
        if c.at == cell && (c.bend, c.grown) != (bend, grown) {
            (c.bend, c.grown) = (bend, grown);
            self.moved = true;
        }
    }

    /// Moves the window of cells to the one about `eye`.
    fn center(&mut self, scene: &mut SceneWriter<'_>, eye: DVec2) {
        let about = (eye / CELL).floor().as_ivec2();
        let mut entered = Vec::new();
        for z in -self.half..=self.half {
            for x in -self.half..=self.half {
                let at = about + IVec2::new(x, z);
                let i = self.index(at);
                if self.cells[i].at != at {
                    let left = std::mem::replace(&mut self.cells[i], Cell::at(at));
                    for tile in left.tiles {
                        self.drop_tile(scene, tile);
                    }
                    entered.push(at);
                }
            }
        }
        if entered.is_empty() {
            return;
        }
        self.unmeasured.extend(entered);
        self.unmeasured
            .sort_by_key(|&c| std::cmp::Reverse((c - about).length_squared()));
    }

    fn drop_tile(&mut self, scene: &mut SceneWriter<'_>, tile: Placed) {
        for copy in tile.copies {
            scene.remove(copy);
        }
        self.free.push(tile.slot);
    }

    /// The levels that may stand in `cell`, and whether one does, alone and with all its blades.
    fn levels(&self, cell: IVec2, eye: DVec2, reach: &Reach) -> (RangeInclusive<u32>, bool) {
        let lo = cell.as_dvec2() * CELL;
        let near = eye.clamp(lo, lo + CELL).distance(eye) as f32;
        let far = (lo + 0.5 * CELL - eye).abs() + 0.5 * CELL;
        let far = far.length() as f32;
        let [most, least] = Bend::span(self.bends(cell));
        let levels = [reach.level(near, most), reach.level(far, least)];
        let range = levels[0].floor() as u32..=levels[1].ceil() as u32;
        let alone = range.start() == range.end() && reach.standing(far) == 1.0;
        (range, alone)
    }

    /// The tiles of `levels` that stand in the cell of index `i`, each with its share, by level
    /// and place.
    fn wanted(
        &self,
        i: usize,
        levels: RangeInclusive<u32>,
        eye: DVec2,
        reach: &Reach,
    ) -> Vec<(u32, IVec2, f32)> {
        let cell = self.cells[i].at;
        if !self.cells[i].grown {
            return Vec::new();
        }
        let bends = self.bends(cell);
        let mut out = Vec::new();
        for level in levels {
            for place in in_cell(level, cell) {
                let at = middle(level, place);
                let distance = at.distance(eye) as f32;
                let within = (at / CELL - cell.as_dvec2()).as_vec2();
                let here = reach.level(distance, Bend::across(bends, within));
                let share = Reach::share(here, level) * reach.standing(distance);
                if share > 0.0 {
                    out.push((level, place, share));
                }
            }
        }
        out
    }

    /// Brings the scene's copies to the tiles about `eye`, world x and z, placed by `group`.
    pub(crate) fn select(
        &mut self,
        scene: &mut SceneWriter<'_>,
        eye: DVec2,
        reach: Reach,
        group: TransformGroupId,
    ) -> Result<()> {
        let still = self
            .chosen
            .is_some_and(|(at, r)| at.distance(eye) < STEP && r == reach);
        if still && !self.moved {
            return Ok(());
        }
        self.center(scene, eye);
        let mut strained = self.strain;
        if (self.len() as f32) < ROOM * self.most as f32 {
            strained = (strained / COARSER).max(1.0);
        }
        let changed = loop {
            let reach = Reach {
                near: reach.near / strained,
                ..reach
            };
            let mut tiles = 0;
            let mut changed = Vec::new();
            for i in 0..self.cells.len() {
                let c = &self.cells[i];
                let (levels, alone) = self.levels(c.at, eye, &reach);
                let whole = alone.then_some(*levels.start());
                if whole.is_some() && whole == c.whole && c.grown != c.tiles.is_empty() {
                    tiles += c.tiles.len();
                } else {
                    let wanted = self.wanted(i, levels, eye, &reach);
                    tiles += wanted.len();
                    changed.push((i, whole, wanted));
                }
            }
            if tiles <= self.most as usize {
                break changed;
            }
            strained *= COARSER;
        };
        self.strain = strained;
        // The slots of the tiles that leave go to ones that enter in the same frame.
        for (i, whole, wanted) in &changed {
            self.cells[*i].whole = *whole;
            for mut tile in std::mem::take(&mut self.cells[*i].tiles) {
                match wanted.binary_search_by_key(&(tile.level, tile.place.y, tile.place.x), key) {
                    Ok(at) => {
                        tile.share = wanted[at].2;
                        self.cells[*i].tiles.push(tile);
                    }
                    Err(_) => self.drop_tile(scene, tile),
                }
            }
        }
        for (i, _, wanted) in changed {
            let mut stand = std::mem::take(&mut self.cells[i].tiles)
                .into_iter()
                .peekable();
            let mut tiles = Vec::with_capacity(wanted.len());
            let mut failed = None;
            for (level, place, share) in wanted {
                if let Some(tile) = stand.next_if(|t| (t.level, t.place) == (level, place)) {
                    tiles.push(tile);
                } else if failed.is_none() {
                    match self.place(scene, level, place, share, group) {
                        Ok(tile) => tiles.push(tile),
                        Err(e) => failed = Some(e),
                    }
                }
            }
            self.cells[i].tiles = tiles;
            if let Some(e) = failed {
                self.chosen = None;
                self.cells[i].whole = None;
                return Err(e);
            }
        }
        self.chosen = Some((eye, reach));
        self.moved = false;
        Ok(())
    }

    fn place(
        &mut self,
        scene: &mut SceneWriter<'_>,
        level: u32,
        place: IVec2,
        share: f32,
        group: TransformGroupId,
    ) -> Result<Placed> {
        let patch = Patch::at(level, middle(level, place));
        let slot = *self.free.last().expect("the tiles wanted fit");
        let mut copies = Vec::with_capacity(PIECES as usize);
        for (k, model) in (0..).zip(self.models[level as usize][patch.variant as usize]) {
            let copy = scene.add_instances(&InstancesDesc {
                model,
                copies: 1,
                transforms: group,
                first: PIECES * slot + k,
                pose: None,
                material_set: None,
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                rt_range: f32::MAX,
                animation_range: 0.0,
                user_tag: slot,
            });
            match copy {
                Ok(copy) => copies.push(copy),
                Err(e) => {
                    for copy in copies {
                        scene.remove(copy);
                    }
                    return Err(e.into());
                }
            }
        }
        self.free.pop();
        Ok(Placed {
            level,
            place,
            turn: patch.turn,
            share,
            slot,
            copies,
        })
    }

    /// Writes the tiles for the kernels by their slots, from the world point `origin`, whose
    /// blades are rooted up to `reach` by level from their middles.
    pub(crate) fn write(&self, out: &mut [Tile], origin: DVec2, reach: &[f32]) {
        out.fill(Tile::zeroed());
        for t in self.cells.iter().flat_map(|c| &c.tiles) {
            let at: Vec2 = (middle(t.level, t.place) - origin).as_vec2();
            out[t.slot as usize] = Tile {
                x: at.x,
                z: at.y,
                turn: t.turn,
                size: size(t.level),
                reach: reach[t.level as usize],
                share: t.share,
            };
        }
    }

    /// Takes every copy out of the scene.
    pub(crate) fn clear(&mut self, scene: &mut SceneWriter<'_>) {
        for i in 0..self.cells.len() {
            self.cells[i].whole = None;
            for tile in std::mem::take(&mut self.cells[i].tiles) {
                self.drop_tile(scene, tile);
            }
        }
        self.chosen = None;
    }
}

fn key(&(level, place, _): &(u32, IVec2, f32)) -> (u32, i32, i32) {
    (level, place.y, place.x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every tile belongs to one cell, and no more are in range of an eye than there are slots
    /// for with the biggest patches.
    #[test]
    fn cells_hold_each_tile_once() {
        for level in 0..LEVELS {
            let range = 6.0 * CELL;
            let eye = DVec2::new(3.0e6 + 5.37, -7.61);
            let about = (eye / CELL).floor().as_ivec2();
            let mut found = Vec::new();
            for z in -8..=8 {
                for x in -8..=8 {
                    found.extend(in_cell(level, about + IVec2::new(x, z)));
                }
            }
            found.retain(|&p| middle(level, p).distance(eye) <= range);
            assert!(found.len() <= most_tiles(level, range as f32) as usize);
            found.sort_by_key(|p| (p.y, p.x));
            let step = DVec2::new(f64::from(SPACING), f64::from(ROW)) * f64::from(size(level));
            let lo = ((eye - range) / step).floor().as_ivec2() - 1;
            let hi = ((eye + range) / step).ceil().as_ivec2();
            let all: Vec<IVec2> = (lo.y..=hi.y)
                .flat_map(|z| (lo.x..=hi.x).map(move |x| IVec2::new(x, z)))
                .filter(|&p| middle(level, p).distance(eye) <= range)
                .collect();
            assert_eq!(found, all, "level {level}");
        }
    }
}
