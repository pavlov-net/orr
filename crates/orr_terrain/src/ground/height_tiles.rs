//! The tiles of a land too large for one height map, on the GPU.

use std::collections::HashSet;

use orr::gpu::{
    Allocation, ComputePipeline, Device, Hazards, MemoryKind, ShaderStage, SpecData, Stages,
};
use orr::scene::SceneCompute;
use orr_math::{DVec2, IVec2};
use orr_shaders::bytemuck::Zeroable;

use crate::gpu::HeightTiles as HeightTilesGpu;
use crate::shaders::ground::height_tiles::{TILE_LEVELS, TILE_RIM, TILE_ROW, TILE_SIDE};
use crate::shaders::ground::tile_fill::{self, GROUP};
use crate::tiles::{Domain, GUTTER, Relief, TILE_TEXELS, Tile};
use crate::{Error, Result, pcg};

const _: () = assert!(TILE_SIDE == TILE_TEXELS && TILE_RIM <= GUTTER);

/// Heights in a tile as they lie in memory.
const HEIGHTS: u64 = TILE_ROW as u64 * TILE_ROW as u64;

/// A place for a tile.
#[derive(Clone, Copy, Default)]
struct Slot {
    tile: Option<Tile>,
    /// The last [`HeightTiles::missing`] that asked for it.
    wanted: u64,
}

/// A tile that waits to be put into its slot.
struct Loaded {
    slot: u32,
    rows: Allocation<[f32; 4]>,
}

/// The tiles of a [`Domain`] on the GPU, for a land to read by `tiles_surface` and `tiles_strays` of
/// `orr_terrain`'s Slang API, as fine as the views that picked them need and with no edge between
/// them: every coarser tile over one is there too, and the surface goes over from one level to the next
/// by the step it is read at.
///
/// Each frame an application picks tiles with [`Domain::select`], asks [`missing`](Self::missing) which
/// of them to read, hands those it has read to [`load`](Self::load), and puts [`write`](Self::write)'s
/// block in the record its land reads. Until a tile is there the next coarser shows. Maps of its own,
/// such as of what covers the land, may lie by the same slots, which `tile_point` gives.
pub struct HeightTiles {
    domain: Domain,
    slots: Vec<Slot>,
    /// How often `missing` has been asked.
    asked: u64,
    heights: Allocation<f32>,
    slopes: Allocation<[u32; 2]>,
    /// One per frame in flight and one more.
    tables: Allocation<[u32; 2]>,
    /// The last [`write`](Self::write)'s block.
    block: HeightTilesGpu,
    fill: ComputePipeline,
    loaded: Vec<Loaded>,
    /// What the frames in flight put in their slots, by how many frames ago.
    filled: Vec<Vec<Loaded>>,
}

impl HeightTiles {
    /// Room for `capacity` tiles of `domain`, whose corner lies on whole m.
    pub fn new(gpu: &Device, domain: Domain, capacity: u32, frames_in_flight: u32) -> Result<Self> {
        if domain.root >= TILE_LEVELS {
            return Err(Error::Input("a land has at most 15 levels of tiles"));
        }
        if !(domain.unit.is_finite() && domain.unit > 0.0) {
            return Err(Error::Input("a land's heights are more than 0 m apart"));
        }
        if domain.origin.fract() != DVec2::ZERO
            || domain.origin.abs().max_element() > f64::from(i32::MAX)
        {
            return Err(Error::Input("a land's tiles start at a whole m"));
        }
        if capacity == 0 {
            return Err(Error::Input("a land has room for a tile at least"));
        }
        let count = u64::from(capacity) * HEIGHTS;
        let device = MemoryKind::DeviceLocal;
        let entries = u64::from(entries(capacity)) * (u64::from(frames_in_flight) + 1);
        let stage = ShaderStage::new(gpu, &tile_fill::MODULE, "main", SpecData::default())?;
        Ok(Self {
            domain,
            slots: vec![Slot::default(); capacity as usize],
            asked: 0,
            heights: gpu.gpu_malloc(device, count, "land heights")?,
            slopes: gpu.gpu_malloc(device, count, "land slopes")?,
            tables: gpu.gpu_malloc(MemoryKind::Upload, entries, "land tiles")?,
            block: HeightTilesGpu::zeroed(),
            fill: gpu.create_compute_pipeline(&stage, "land tile fill")?,
            loaded: Vec::new(),
            filled: (0..=frames_in_flight).map(|_| Vec::new()).collect(),
        })
    }

    /// The domain whose tiles they are.
    pub fn domain(&self) -> &Domain {
        &self.domain
    }

    /// The tiles of `selected` and the coarser ones over them that are not there, the coarsest first:
    /// what to read and [`load`](Self::load) next. Those that are there stay while room lasts.
    pub fn missing(&mut self, selected: &[Tile]) -> Vec<Tile> {
        let mut wanted = HashSet::new();
        let mut out = Vec::new();
        for &tile in selected {
            let mut tile = tile;
            while wanted.insert(tile) {
                out.push(tile);
                if tile.level == self.domain.root {
                    break;
                }
                tile = tile.parent();
            }
        }
        self.asked += 1;
        let mut there = HashSet::new();
        for slot in &mut self.slots {
            if let Some(tile) = slot.tile
                && wanted.contains(&tile)
            {
                slot.wanted = self.asked;
                there.insert(tile);
            }
        }
        out.retain(|t| !there.contains(t));
        out.sort_unstable_by(|a, b| b.level.cmp(&a.level).then(a.cmp(b)));
        out
    }

    /// Puts `tile`, whose [`Relief::of_tile`] is `relief`, among those there from the next
    /// [`write`](Self::write) on, in place of the one that [`missing`](Self::missing) was asked for
    /// longest ago, and returns its slot. Heights without ground count as sea level. Load the coarser
    /// tiles over it first.
    ///
    /// Fails where every slot holds a tile of the last ones asked for.
    pub fn load(&mut self, gpu: &Device, tile: Tile, relief: &Relief) -> Result<u32> {
        let there = |t: Tile| self.slots.iter().position(|s| s.tile == Some(t));
        if tile.level < self.domain.root && there(tile.parent()).is_none() {
            return Err(Error::Input("a tile's coarser one is loaded before it"));
        }
        // What stands finer under a tile needs it, and was asked for no later than it was.
        let oldest = |i: &usize| {
            let s = self.slots[*i];
            (s.wanted, s.tile.map_or(0, |t| t.level + 1))
        };
        let slot = there(tile)
            .or_else(|| {
                (0..self.slots.len())
                    .min_by_key(oldest)
                    .filter(|&i| self.slots[i].tile.is_none() || self.slots[i].wanted < self.asked)
            })
            .ok_or(Error::Capacity {
                what: "tiles of a land",
                capacity: self.slots.len() as u32,
            })?;
        let mut rows = gpu.gpu_malloc(MemoryKind::Upload, HEIGHTS, "land tile")?;
        let to = rows.as_mut_slice().expect("upload memory is mapped");
        let skipped = (GUTTER - TILE_RIM) as usize;
        for (i, to) in to.iter_mut().enumerate() {
            let [x, y] = [i % TILE_ROW as usize, i / TILE_ROW as usize].map(|c| c + skipped);
            let h = relief.height(x, y);
            // The map's y runs north, against z.
            let [east, north, square] = relief.slopes[y * relief.size + x];
            *to = [if h.is_nan() { 0.0 } else { h }, east, -north, square];
        }
        self.slots[slot] = Slot {
            tile: Some(tile),
            wanted: self.asked,
        };
        let slot = slot as u32;
        self.loaded.retain(|l| l.slot != slot);
        self.loaded.push(Loaded { slot, rows });
        Ok(slot)
    }

    /// The block for the land's record of frame `frame`, after the frame's [`load`](Self::load)s.
    pub fn write(&mut self, frame: u64) -> HeightTilesGpu {
        let entries = entries(self.slots.len() as u32);
        let first = frame % self.filled.len() as u64 * u64::from(entries);
        let table = &mut self.tables.as_mut_slice().expect("upload memory is mapped")
            [first as usize..][..entries as usize];
        table.fill([0; 2]);
        for (i, slot) in self.slots.iter().enumerate() {
            let Some(tile) = slot.tile else { continue };
            let key = (tile.level + 1) << 28 | tile.y << 14 | tile.x;
            let mut at = pcg(key) & (entries - 1);
            while table[at as usize][0] != 0 {
                at = (at + 1) & (entries - 1);
            }
            table[at as usize] = [key, i as u32];
        }
        let per_m = self.domain.unit.recip();
        let corner: IVec2 = DVec2::new(self.domain.origin.x, -self.domain.origin.y).as_ivec2();
        self.block = HeightTilesGpu {
            heights: self.heights.gpu(),
            slopes: self.slopes.gpu().cast(),
            table: self.tables.gpu().offset(first).cast(),
            rate: (per_m * 2.0_f64.powi(32)).round() as u64,
            corner_x: corner.x,
            corner_z: corner.y,
            per_meter: per_m as f32,
            levels: self.domain.root + 1,
            mask: entries - 1,
            _pad: 0,
        };
        self.block
    }

    /// Puts what was loaded into its slots, during the scene compute of the frame whose
    /// [`write`](Self::write) came last, before anything reads the land.
    pub fn record(&mut self, cx: &mut SceneCompute<'_, '_>) -> Result<()> {
        // The oldest frame's work is done: one more frame than are in flight has begun.
        self.filled.rotate_right(1);
        self.filled[0] = std::mem::take(&mut self.loaded);
        if self.filled[0].is_empty() {
            return Ok(());
        }
        let tiles = cx.put(&self.block)?;
        cx.cmd.begin_pass("land tiles", false);
        cx.cmd
            .barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        for l in &self.filled[0] {
            let root = cx.put_root(&tile_fill::Root {
                tiles,
                rows: l.rows.gpu().cast(),
                slot: l.slot,
                _pad0: 0,
                _pad1: 0,
            })?;
            let groups = TILE_ROW.div_ceil(GROUP);
            cx.cmd.dispatch(&self.fill, root, [groups, groups, 1]);
        }
        cx.cmd
            .barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        cx.cmd.end_pass();
        Ok(())
    }

    /// Bytes of its heights, slopes and tables.
    pub fn bytes(&self) -> u64 {
        self.heights.size() + self.slopes.size() + self.tables.size()
    }
}

/// Entries of the table of `capacity` tiles: at most half of them are taken.
fn entries(capacity: u32) -> u32 {
    (2 * capacity).next_power_of_two()
}
