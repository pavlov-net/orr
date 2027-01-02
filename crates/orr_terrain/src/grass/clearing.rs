//! Clearings: where the consumer keeps grass off, and the tables the kernels read them from.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use orr::gpu::{Allocation, Device, GpuPtr, MemoryKind};
use orr::scene::SceneCompute;
use orr_math::{DVec2, DVec3, IVec2, Vec2, Vec3Swizzles};
use orr_shaders::bytemuck::Zeroable;

use super::settings::TILE;
use crate::gpu;
use crate::shaders::grass::clearing;
use crate::{Error, Result};

/// The side of a tile of the field's lattice, in m. Tile `(i, j)` is the square from
/// `(i, j) * TILE_SIZE` in world x and z.
pub const TILE_SIZE: f64 = TILE as f64;
/// Clearings a tile holds at most.
pub const TILE_CLEARINGS: usize = clearing::TILE_CLEARINGS as usize;
/// The most an outline wobbles, as a share of its distance from the clearing's center.
pub const EDGE_NOISE_MAX: f32 = 0.5;
/// A profile sample above any blade: it caps nothing.
pub const NO_HEIGHT_CAP: f32 = 1e30;
/// Tiles one frame's kernels take new clearings for; the rest wait a frame.
const TILES_PER_FRAME: usize = 64;
/// Floats one copy of the profile table carries.
const PROFILE_CHUNK: usize = 256;

/// The tile of the field's lattice that holds the world point (x, z).
pub fn tile_of(xz: DVec2) -> IVec2 {
    (xz / TILE_SIZE).floor().as_ivec2()
}

/// Grass height caps on a polar grid about a clearing's center, such as the underside of a
/// shrub's foliage. Register profiles with [`Grass::set_profiles`](super::Grass::set_profiles)
/// and lay one about a clearing with [`Clearing::with_profile`].
///
/// Ring `i` lies `i / (rings - 1)` of `radius` from the center and sector `j` at
/// `j / sectors` of a turn from the profile's +x toward its +z. A sample is the height above
/// the clearing's profile origin that grass tops may reach there. A blade's cap is the
/// bilinear blend of the four samples around it, less the blade's own ground above the
/// origin, and rises to the blade's height across one ring step past the outer ring. A
/// sample above the blade, such as [`NO_HEIGHT_CAP`], leaves it its height; where all four
/// samples lie at the blade's ground the grass is cleared.
#[derive(Clone, Debug, PartialEq)]
pub struct ClearingProfile {
    /// Distance of the outer ring from the center, in the profile's units.
    pub radius: f32,
    /// At least 2.
    pub rings: u32,
    /// At least 1; 1 makes the profile the same in every direction.
    pub sectors: u32,
    /// `heights[ring * sectors + sector]`, in the profile's units.
    pub heights: Vec<f32>,
}

/// A registered profile. Registering profiles again makes earlier ids name other profiles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProfileId {
    /// The table the profile was registered in, in 16 bits, above its row in it.
    row: u32,
    /// Where the profile has let go: one ring step past its outer ring.
    relaxed: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Laid {
    profile: ProfileId,
    origin: f64,
    turns: f32,
    radius_scale: f32,
    height_scale: f32,
    noise: f32,
}

/// A disc where grass is kept off: bare within `radius` of its center, returning across the
/// `fade` band past it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clearing {
    center: DVec2,
    radius: f32,
    fade: f32,
    edge_noise: f32,
    laid: Option<Laid>,
}

impl Clearing {
    /// A clearing about the world point `center` (x, z) with a bare core of `radius` m and a
    /// band of `fade` m that grass returns across.
    pub fn new(center: DVec2, radius: f32, fade: f32) -> Self {
        Self {
            center,
            radius,
            // The band's two ends differ, so the step across it is defined.
            fade: fade.max(1e-4),
            edge_noise: 0.0,
            laid: None,
        }
    }

    /// The clearing with its outline wobbling by up to `amount` of its distance from the
    /// center, at most [`EDGE_NOISE_MAX`], so it does not read as a circle.
    pub fn with_edge_noise(mut self, amount: f32) -> Self {
        self.edge_noise = amount.clamp(0.0, EDGE_NOISE_MAX);
        self
    }

    /// The clearing capping grass height by `profile` laid about its center. The profile's
    /// samples are heights above the world height `origin`, such as the ground at a shrub's
    /// stem, times `height_scale`; its +x lies along the world direction `x_axis` (x, z) and
    /// its radii are times `radius_scale`.
    pub fn with_profile(
        mut self,
        profile: ProfileId,
        origin: f64,
        x_axis: Vec2,
        radius_scale: f32,
        height_scale: f32,
    ) -> Self {
        let axis = x_axis.try_normalize().unwrap_or(Vec2::X);
        self.laid = Some(Laid {
            profile,
            origin,
            turns: axis.y.atan2(axis.x) / std::f32::consts::TAU,
            radius_scale,
            height_scale,
            noise: self.laid.map_or(0.0, |l| l.noise),
        });
        self
    }

    /// The clearing with its profile's outline wobbling by up to `amount` of its distance
    /// from the center, at most [`EDGE_NOISE_MAX`]. Does nothing without a profile.
    pub fn with_profile_noise(mut self, amount: f32) -> Self {
        if let Some(laid) = &mut self.laid {
            laid.noise = amount.clamp(0.0, EDGE_NOISE_MAX);
        }
        self
    }

    /// The clearing's center, world x and z.
    pub fn center(&self) -> DVec2 {
        self.center
    }

    /// The radius past which the clearing changes nothing: the farther of its fade band's
    /// end and its profile's, each as far out as its wobble can carry it.
    pub fn reach(&self) -> f32 {
        let widen = |r: f32, noise: f32| r / (1.0 - noise);
        let profile = self
            .laid
            .map_or(0.0, |l| widen(l.profile.relaxed * l.radius_scale, l.noise));
        widen(self.radius + self.fade, self.edge_noise).max(profile)
    }

    /// The tiles the clearing reaches: the ones to hand it to in
    /// [`Grass::set_clearings`](super::Grass::set_clearings).
    pub fn tiles(&self) -> impl Iterator<Item = IVec2> + use<> {
        let (center, reach) = (self.center, f64::from(self.reach()));
        let (lo, hi) = (tile_of(center - reach), tile_of(center + reach));
        (lo.y..=hi.y)
            .flat_map(move |z| (lo.x..=hi.x).map(move |x| IVec2::new(x, z)))
            .filter(move |tile| {
                let corner = tile.as_dvec2() * TILE_SIZE;
                let nearest = center.clamp(corner, corner + TILE_SIZE);
                nearest.distance_squared(center) < reach * reach
            })
    }

    /// The clearing as the kernels read it from the slot of `tile`.
    fn record(&self, tile: IVec2) -> gpu::Clearing {
        let center = (self.center - tile.as_dvec2() * TILE_SIZE).as_vec2();
        let bits = self.center.x.to_bits() ^ self.center.y.to_bits().rotate_left(29);
        let laid = self.laid;
        gpu::Clearing {
            center: center.to_array(),
            radius: self.radius,
            fade: self.fade,
            reach: self.reach(),
            edge_noise: self.edge_noise,
            profile_noise: laid.map_or(0.0, |l| l.noise),
            seed: (bits ^ (bits >> 32)) as u32,
            profile: laid.map_or(0, |l| l.profile.row),
            relaxed: laid.map_or(0.0, |l| l.profile.relaxed * l.radius_scale),
            turns: laid.map_or(0.0, |l| l.turns),
            origin: laid.map_or(0.0, |l| l.origin as f32),
            scale: laid.map_or(0.0, |l| l.height_scale),
        }
    }
}

/// The window of tiles a frame's kernels read: `side` tiles a side from `first`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Window {
    pub(crate) first: IVec2,
    pub(crate) side: u32,
}

impl Window {
    /// The window of `2 * half + 1` tiles a side around the tile that holds `eye`.
    pub(crate) fn about(eye: DVec3, half: u32) -> Self {
        Self {
            first: tile_of(eye.xz()) - IVec2::splat(half as i32),
            side: 2 * half + 1,
        }
    }

    fn holds(&self, tile: IVec2) -> bool {
        let at = tile - self.first;
        at.cmpge(IVec2::ZERO).all() && at.cmplt(IVec2::splat(self.side as i32)).all()
    }

    fn tiles(self) -> impl Iterator<Item = IVec2> {
        let side = self.side as i32;
        (0..side * side).map(move |i| self.first + IVec2::new(i % side, i / side))
    }

    /// The tile in the window's middle: the eye's.
    fn middle(&self) -> IVec2 {
        self.first + IVec2::splat(self.side as i32 / 2)
    }
}

/// Where [`Clearings::flush`] writes: a slot of the tile table, or `count` floats of the
/// profile table from float `first`.
pub(crate) trait Upload {
    /// Sets `flag` if the writes never run.
    fn when_lost(&mut self, flag: &Arc<AtomicBool>);
    fn tile(&mut self, slot: u32, record: &gpu::ClearingTile) -> Result<()>;
    fn profiles(&mut self, first: u32, chunk: &[f32; PROFILE_CHUNK], count: usize) -> Result<()>;
}

/// The profile table: `count` rows of `stride` floats, each its ring count, its sector count
/// and then its samples ring by ring.
#[derive(Default)]
struct ProfileTable {
    rows: Vec<f32>,
    count: u32,
    stride: u32,
    /// Which registration this is, in 16 bits.
    table: u32,
}

/// The consumer's clearings by tile, the profile table, and what of both the GPU holds.
///
/// The GPU table is a square of slots that a world tile reaches by its place modulo the
/// side, so the window's tiles each have their own and a slot's tile changes as the window
/// moves. A slot names the tile it holds, and the kernels take a slot that names another
/// tile as empty, so only tiles with clearings are ever written.
pub(crate) struct Clearings {
    side: u32,
    tiles: HashMap<IVec2, Vec<Clearing>>,
    /// The tile each slot names on the GPU, once this frame's writes have run.
    held: Vec<Option<IVec2>>,
    /// What the last frame wrote: the slots with the tile each named before and names now, and
    /// whether the profile table; and whether that frame was lost.
    wrote: Vec<(u32, Option<IVec2>, IVec2)>,
    wrote_rows: bool,
    lost: Arc<AtomicBool>,
    /// Tiles whose clearings changed, or that entered the window, since their slot was
    /// written.
    stale: VecDeque<IVec2>,
    queued: HashSet<IVec2>,
    window: Option<Window>,
    /// The profile table the frames read, and whether the GPU's copy is behind it.
    profiles: ProfileTable,
    rows_stale: bool,
    /// A table registered since the last frame began, for the next to take.
    registered: Option<ProfileTable>,
    /// Profile tables registered so far, in 16 bits: the next one's name.
    registrations: u32,
    profile_capacity: u32,
}

impl Clearings {
    /// Tables for a window of `window_side` tiles a side and a profile table of at most
    /// `profile_capacity` floats.
    pub(crate) fn new(window_side: u32, profile_capacity: u32) -> Self {
        let side = window_side.next_power_of_two();
        Self {
            side,
            tiles: HashMap::new(),
            held: vec![None; (side * side) as usize],
            wrote: Vec::new(),
            wrote_rows: false,
            lost: Arc::default(),
            stale: VecDeque::new(),
            queued: HashSet::new(),
            window: None,
            profiles: ProfileTable::default(),
            rows_stale: false,
            registered: None,
            registrations: 0,
            profile_capacity,
        }
    }

    /// Whether the GPU's tables hold every clearing and profile set so far.
    pub(crate) fn settled(&self) -> bool {
        self.stale.is_empty()
            && !self.rows_stale
            && self.registered.is_none()
            && !self.lost.load(Ordering::Relaxed)
    }

    /// Slots per side of the GPU table, a power of two.
    pub(crate) fn side(&self) -> u32 {
        self.side
    }

    /// Starts a frame, which reads the profile table registered last: its writes put the
    /// table on the GPU. Returns the table's rows, the floats of one, and which table it is.
    /// The kernels cap nothing by a clearing laid with another table's profile, so a tile
    /// whose clearings have yet to be set again, or to reach the GPU, reads no wrong profile.
    pub(crate) fn begin_frame(&mut self) -> (u32, u32, u32) {
        if let Some(table) = self.registered.take() {
            self.profiles = table;
            self.rows_stale = true;
        }
        (
            self.profiles.count,
            self.profiles.stride,
            self.profiles.table,
        )
    }

    fn slot(&self, tile: IVec2) -> u32 {
        let mask = self.side - 1;
        (tile.y as u32 & mask) * self.side + (tile.x as u32 & mask)
    }

    fn queue(&mut self, tile: IVec2) {
        if self.queued.insert(tile) {
            self.stale.push_back(tile);
        }
    }

    /// Replaces the clearings of `tile` with the first [`TILE_CLEARINGS`] of `clearings`
    /// and returns how many it left out.
    pub(crate) fn set(&mut self, tile: IVec2, clearings: &[Clearing]) -> usize {
        let kept = &clearings[..clearings.len().min(TILE_CLEARINGS)];
        let left_out = clearings.len() - kept.len();
        let changed = match self.tiles.get(&tile) {
            Some(old) => old.as_slice() != kept,
            None => !kept.is_empty(),
        };
        if !changed {
            return left_out;
        }
        if kept.is_empty() {
            self.tiles.remove(&tile);
        } else {
            self.tiles.insert(tile, kept.to_vec());
        }
        self.queue(tile);
        left_out
    }

    /// Replaces the profile table and returns the profiles' ids, in order.
    pub(crate) fn set_profiles(&mut self, profiles: &[ClearingProfile]) -> Result<Vec<ProfileId>> {
        for p in profiles {
            if p.rings < 2 || p.sectors < 1 || p.heights.len() != (p.rings * p.sectors) as usize {
                return Err(Error::Input(
                    "a clearing profile has at least 2 rings and 1 sector, and rings * sectors heights",
                ));
            }
        }
        let stride = 2 + profiles.iter().map(|p| p.heights.len()).max().unwrap_or(0);
        if profiles.len() > 1 << 16 || stride * profiles.len() > self.profile_capacity as usize {
            return Err(Error::Capacity {
                what: "clearing profile samples",
                capacity: self.profile_capacity,
            });
        }
        self.registrations = (self.registrations + 1) & 0xffff;
        let table = self.registrations;
        let mut rows = vec![0.0; stride * profiles.len()];
        let ids = profiles
            .iter()
            .zip(rows.chunks_exact_mut(stride))
            .enumerate()
            .map(|(row, (p, out))| {
                out[0] = p.rings as f32;
                out[1] = p.sectors as f32;
                out[2..2 + p.heights.len()].copy_from_slice(&p.heights);
                ProfileId {
                    row: table << 16 | row as u32,
                    relaxed: p.radius * p.rings as f32 / (p.rings - 1) as f32,
                }
            })
            .collect();
        self.registered = Some(ProfileTable {
            rows,
            count: profiles.len() as u32,
            stride: stride as u32,
            table,
        });
        Ok(ids)
    }

    /// Moves the window: the tiles that enter it with clearings their slot does not hold
    /// are due a write.
    pub(crate) fn move_window(&mut self, window: Window) {
        let old = self.window.replace(window);
        if old == Some(window) {
            return;
        }
        for tile in window.tiles() {
            if old.is_none_or(|o| !o.holds(tile))
                && self.tiles.contains_key(&tile)
                && self.held[self.slot(tile) as usize] != Some(tile)
            {
                self.queue(tile);
            }
        }
    }

    /// Writes what is due: the profile table, then the slots of stale tiles, as many as a
    /// frame takes, the ones in the window first, nearest the eye. A tile outside the window is
    /// written only to replace what its slot still holds of it, and a tile without clearings only
    /// to empty such a slot. No slot is written twice: a frame's copies land in any order, and the
    /// tiles in the window, which share none, take theirs before a tile outside it is asked.
    pub(crate) fn flush(&mut self, to: &mut impl Upload) -> Result<()> {
        if self.lost.swap(false, Ordering::Relaxed) {
            self.rows_stale |= self.wrote_rows;
            for (slot, before, tile) in std::mem::take(&mut self.wrote) {
                self.held[slot as usize] = before;
                // What the slot still names may have changed since too.
                before.into_iter().for_each(|b| self.queue(b));
                self.queue(tile);
            }
        }
        self.wrote.clear();
        self.wrote_rows = self.rows_stale;
        to.when_lost(&self.lost);
        if self.rows_stale {
            for (i, chunk) in self.profiles.rows.chunks(PROFILE_CHUNK).enumerate() {
                let mut block = [0.0; PROFILE_CHUNK];
                block[..chunk.len()].copy_from_slice(chunk);
                to.profiles((i * PROFILE_CHUNK) as u32, &block, chunk.len())?;
            }
            self.rows_stale = false;
        }
        let Some(window) = self.window else {
            return Ok(());
        };
        let middle = window.middle().as_i64vec2();
        self.stale.make_contiguous().sort_by_key(|&tile| {
            let far = (tile.as_i64vec2() - middle).length_squared();
            (!window.holds(tile), far)
        });
        let mut written = 0;
        while written < TILES_PER_FRAME {
            let Some(&tile) = self.stale.front() else {
                break;
            };
            let slot = self.slot(tile);
            let held = self.held[slot as usize] == Some(tile);
            let clearings = self.tiles.get(&tile);
            if held || (window.holds(tile) && clearings.is_some()) {
                let mut record = gpu::ClearingTile {
                    tile_x: tile.x,
                    tile_z: tile.y,
                    ..gpu::ClearingTile::zeroed()
                };
                for (out, c) in record.discs.iter_mut().zip(clearings.into_iter().flatten()) {
                    *out = c.record(tile);
                    record.count += 1;
                }
                to.tile(slot, &record)?;
                let before = self.held[slot as usize].replace(tile);
                self.wrote.push((slot, before, tile));
                written += 1;
            }
            self.stale.pop_front();
            self.queued.remove(&tile);
        }
        Ok(())
    }
}

/// The tables on the GPU.
pub(crate) struct Tables {
    pub(crate) tiles: Allocation<gpu::ClearingTile>,
    pub(crate) profiles: Allocation<f32>,
}

impl Tables {
    /// Tables of `side` x `side` slots and `profile_capacity` floats, every slot empty.
    pub(crate) fn new(gpu: &Device, side: u32, profile_capacity: u32) -> Result<Self> {
        let mut tiles = gpu.gpu_malloc::<gpu::ClearingTile>(
            MemoryKind::Upload,
            u64::from(side * side),
            "grass clearings",
        )?;
        tiles
            .as_mut_slice()
            .expect("upload memory is mapped")
            .fill(gpu::ClearingTile::zeroed());
        let profiles = gpu.gpu_malloc::<f32>(
            MemoryKind::Upload,
            u64::from(profile_capacity.max(1)),
            "grass clearing profiles",
        )?;
        Ok(Self { tiles, profiles })
    }
}

/// Writes through the upload window of the frame `cx` records, in its command order, so a
/// frame still in flight reads the tables as they were when it was recorded.
pub(crate) struct FrameUpload<'c, 'a, 'q> {
    pub(crate) cx: &'c mut SceneCompute<'a, 'q>,
    pub(crate) tiles: GpuPtr<gpu::ClearingTile>,
    pub(crate) profiles: GpuPtr<f32>,
    pub(crate) copies: u32,
}

impl Upload for FrameUpload<'_, '_, '_> {
    fn tile(&mut self, slot: u32, record: &gpu::ClearingTile) -> Result<()> {
        let src = self.cx.put(record)?;
        let dst = self.tiles.offset(u64::from(slot));
        self.cx.cmd.copy(
            dst.cast(),
            src.cast(),
            size_of::<gpu::ClearingTile>() as u64,
        );
        self.copies += 1;
        Ok(())
    }

    fn when_lost(&mut self, flag: &Arc<AtomicBool>) {
        self.cx.cmd.when_lost(flag);
    }

    fn profiles(&mut self, first: u32, chunk: &[f32; PROFILE_CHUNK], count: usize) -> Result<()> {
        let src = self.cx.put(chunk)?;
        let dst = self.profiles.offset(u64::from(first));
        self.cx
            .cmd
            .copy(dst.cast(), src.cast(), (count * size_of::<f32>()) as u64);
        self.copies += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space;

    /// The tiles written, and the flag to set if the writes never run.
    #[derive(Default)]
    struct Log(Vec<(u32, IVec2, u32)>, Arc<AtomicBool>);

    impl Upload for Log {
        fn when_lost(&mut self, flag: &Arc<AtomicBool>) {
            self.1 = Arc::clone(flag);
        }

        fn tile(&mut self, slot: u32, record: &gpu::ClearingTile) -> Result<()> {
            self.0
                .push((slot, IVec2::new(record.tile_x, record.tile_z), record.count));
            Ok(())
        }

        fn profiles(&mut self, _: u32, _: &[f32; PROFILE_CHUNK], _: usize) -> Result<()> {
            Ok(())
        }
    }

    fn window(x: i32, z: i32) -> Window {
        Window {
            first: IVec2::new(x, z),
            side: 4,
        }
    }

    /// Far from the world's zero, where f32 no longer holds a millimeter, the eye stays near its
    /// space's origin as it travels, the window's first corner is an exact f32 in that space, and the
    /// window's middle tile is the one under the eye.
    #[test]
    fn the_window_follows_the_eye_exactly() {
        let half = 13;
        let mut current = None;
        let mut eye = DVec3::new(3.0e7 + 1.3, 412.7, -2.0e7 - 6.1);
        let mut origins = 0;
        for _ in 0..400 {
            let o = space::origin(current, eye);
            origins += u32::from(current != Some(o));
            current = Some(o);
            assert!((eye - o).abs().max_element() <= space::REACH);
            let w = Window::about(eye, half);
            let corner = w.first.as_dvec2() * TILE_SIZE - o.xz();
            assert_eq!(corner.as_vec2().as_dvec2(), corner);
            let under = corner + o.xz() + f64::from(half) * TILE_SIZE;
            assert!((eye.xz() - under).min_element() >= 0.0);
            assert!((eye.xz() - under).max_element() < TILE_SIZE);
            eye += DVec3::new(0.9, 0.05, -0.7);
        }
        assert!(origins > 2);
    }

    /// A slot never keeps clearings its tile no longer has: a tile emptied while outside
    /// the window is written empty if its slot still names it, and a tile that shares the
    /// slot takes it over when it enters, in one write also where both fall in one frame.
    #[test]
    fn slots_follow_the_window_and_the_consumer() {
        let mut c = Clearings::new(4, 0);
        let disc = Clearing::new(DVec2::new(1.0, 1.0), 0.5, 0.2);
        let (near, far) = (IVec2::new(0, 0), IVec2::new(4, 0));
        assert_eq!(c.slot(near), c.slot(far));
        c.set(near, &[disc]);
        c.set(far, &[disc, disc]);
        c.move_window(window(0, 0));
        let mut log = Log::default();
        c.flush(&mut log).unwrap();
        assert_eq!(log.0, [(0, near, 1)]);

        // `far` enters and takes the slot; `near` is outside and holds nothing to replace.
        c.move_window(window(1, 0));
        c.set(near, &[]);
        let mut log = Log::default();
        c.flush(&mut log).unwrap();
        assert_eq!(log.0, [(0, far, 2)]);

        // Emptied outside the window while its slot names it: the slot is written empty,
        // so `far` reads as bare of clearings when the window returns.
        c.move_window(window(-3, 0));
        c.set(far, &[]);
        let mut log = Log::default();
        c.flush(&mut log).unwrap();
        assert_eq!(log.0, [(0, far, 0)]);
        c.move_window(window(1, 0));
        let mut log = Log::default();
        c.flush(&mut log).unwrap();
        assert!(log.0.is_empty());

        c.move_window(window(0, 0));
        c.set(near, &[disc]);
        c.flush(&mut Log::default()).unwrap();
        c.set(near, &[]);
        c.set(far, &[disc]);
        c.move_window(window(1, 0));
        let mut log = Log::default();
        c.flush(&mut log).unwrap();
        assert_eq!(log.0, [(0, far, 1)]);
    }

    /// What a lost frame wrote is written again where it is still due.
    #[test]
    fn a_lost_frames_clearings_are_written_again() {
        let mut c = Clearings::new(4, 64);
        let disc = Clearing::new(DVec2::new(1.0, 1.0), 0.5, 0.2);
        let (near, far) = (IVec2::new(0, 0), IVec2::new(4, 0));
        let flush = |c: &mut Clearings, lost: bool| {
            c.begin_frame();
            let mut log = Log::default();
            c.flush(&mut log).unwrap();
            log.1.store(lost, Ordering::Relaxed);
            log.0
        };
        c.set(near, &[disc]);
        c.set(far, &[disc, disc]);
        c.move_window(window(0, 0));
        assert_eq!(flush(&mut c, true), [(0, near, 1)]);
        assert!(!c.settled());
        assert_eq!(flush(&mut c, false), [(0, near, 1)]);
        assert!(c.settled());

        // The slot `far` took in the lost frame still holds `near`, which that frame emptied.
        c.move_window(window(1, 0));
        c.set(near, &[]);
        assert_eq!(flush(&mut c, true), [(0, far, 2)]);
        c.move_window(window(0, 0));
        assert_eq!(flush(&mut c, false), [(0, near, 0)]);
        assert!(c.settled());
    }

    /// A clearing is handed to every tile its reach touches and to no other, and its
    /// record's center is relative to the tile that holds it.
    #[test]
    fn a_clearing_reaches_its_tiles() {
        let c = Clearing::new(DVec2::new(-0.25, 20.0), 0.5, 0.25).with_edge_noise(0.5);
        assert_eq!(c.reach(), 1.5);
        let tiles: Vec<_> = c.tiles().collect();
        assert_eq!(tiles, [IVec2::new(-1, 2), IVec2::new(0, 2)]);
        let record = c.record(IVec2::new(0, 2));
        assert_eq!(record.center, [-0.25, 4.0]);
        let far = Clearing::new(DVec2::new(1.0e7 + 3.0, -1.0e7 - 5.0), 0.5, 0.25);
        let tile = tile_of(far.center());
        assert_eq!(far.record(tile).center, [3.0, 3.0]);
    }
}
