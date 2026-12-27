//! What covers the terrain: the kind of ground and the density of its vegetation, from the pack's
//! masks by the sample's rules.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use exr::meta::MetaData;
use exr::prelude::{FlatSamples, read_first_flat_layer_from_file};
use orr_examples::shaders::forest_land::{
    CELL_DAMAGED, CELL_DIRTY, CELL_WET, KIND_BITS, KIND_GROUND, KIND_HIGH_VEGETATION,
    KIND_LOW_VEGETATION, KIND_MEDIUM_VEGETATION, KIND_ROAD, KIND_ROCK, KIND_SHORE, KIND_SNOW,
};

use rayon::prelude::*;

use crate::config::Config;

/// Texels of the pack's masks and height map to an edge.
const MAPS: usize = 8192;
/// Cells of the cover and heights of the ground to an edge: every other texel of the maps.
pub(crate) const SIDE: usize = MAPS / 2;
/// A slope over which ground is rock, 60 degrees.
const ROCK_SLOPE: f32 = 1.732;
/// Square meters that steep ground covers at least to be rock.
const ROCK_AREA: f64 = 4.0;

/// A kind of ground.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum Kind {
    Ground = KIND_GROUND as u8,
    LowVegetation = KIND_LOW_VEGETATION as u8,
    MediumVegetation = KIND_MEDIUM_VEGETATION as u8,
    HighVegetation = KIND_HIGH_VEGETATION as u8,
    Road = KIND_ROAD as u8,
    Snow = KIND_SNOW as u8,
    Shore = KIND_SHORE as u8,
    Rock = KIND_ROCK as u8,
}

impl Kind {
    const ALL: [Self; 8] = [
        Self::Ground,
        Self::LowVegetation,
        Self::MediumVegetation,
        Self::HighVegetation,
        Self::Road,
        Self::Snow,
        Self::Shore,
        Self::Rock,
    ];

    /// The kind of a cell's first byte.
    fn of(cell: u8) -> Self {
        Self::ALL[usize::from(cell & KIND)]
    }

    /// The kind the pack calls `name`.
    pub(crate) fn named(name: &str) -> Self {
        match name {
            "ground" => Self::Ground,
            "lowVegetation" => Self::LowVegetation,
            "mediumVegetation" => Self::MediumVegetation,
            "highVegetation" => Self::HighVegetation,
            "road" => Self::Road,
            "snow" => Self::Snow,
            "shore" => Self::Shore,
            "rock" => Self::Rock,
            _ => panic!("no kind of ground {name}"),
        }
    }
}

/// What a channel of an attribute mask marks where it is over a half.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mask {
    Kind(Kind),
    Wet,
    Damaged,
    Dirty,
}

impl Mask {
    pub(crate) fn named(name: &str) -> Self {
        match name {
            "wet" => Self::Wet,
            "damaged" => Self::Damaged,
            "dirty" => Self::Dirty,
            "snow" | "shore" => panic!("the ground has no layer of {name}"),
            kind => Self::Kind(Kind::named(kind)),
        }
    }
}

/// A place on the terrain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Place {
    pub(crate) kind: Kind,
    pub(crate) wet: bool,
    /// How densely high, medium and low vegetation grows, 0 to 1.
    pub(crate) density: [f32; 3],
}

impl Place {
    fn of([kind, density @ ..]: [u8; 4]) -> Self {
        Self {
            kind: Kind::of(kind),
            wet: kind & WET != 0,
            density: density.map(|d| f32::from(d) / 255.0),
        }
    }
}

/// The bits of a cell's first byte that are its kind, and the others, set where the ground is so.
const KIND: u8 = KIND_BITS as u8;
const DAMAGED: u8 = CELL_DAMAGED as u8;
const DIRTY: u8 = CELL_DIRTY as u8;
const WET: u8 = CELL_WET as u8;

/// The cover of a square centered on the origin.
pub(crate) struct Cover {
    /// m
    size: f64,
    /// Per cell, x first, its kind with what marks it and the three densities.
    cells: Vec<[u8; 4]>,
}

/// Runs `row` for every row of `out`, `width` values wide, on all threads.
pub(crate) fn rows<T: Send>(out: &mut [T], width: usize, row: impl Fn(usize, &mut [T]) + Sync) {
    let all = out.par_chunks_mut(width).enumerate();
    all.for_each(|(i, r)| row(i, r));
}

/// Calls `row` with every row of the 16-bit PNG `path`, in order, as big-endian bytes.
fn png_rows(path: &Path, channels: usize, mut row: impl FnMut(usize, &[u8])) {
    let fail = |e: &dyn std::fmt::Display| -> ! { panic!("{}: {e}", path.display()) };
    let file = File::open(path).unwrap_or_else(|e| fail(&e));
    let decoder = png::Decoder::new(BufReader::with_capacity(1 << 20, file));
    let mut reader = decoder.read_info().unwrap_or_else(|e| fail(&e));
    let info = reader.info();
    let shape = (info.width as usize, info.height as usize);
    if shape != (MAPS, MAPS)
        || info.bit_depth != png::BitDepth::Sixteen
        || info.color_type.samples() != channels
        || info.interlaced
    {
        fail(&format!(
            "{shape:?} {:?} {:?}, interlaced: {}",
            info.bit_depth, info.color_type, info.interlaced
        ));
    }
    let mut y = 0;
    while let Some(r) = reader.next_row().unwrap_or_else(|e| fail(&e)) {
        row(y, r.data());
        y += 1;
    }
}

/// The terrain's heights in meters over its lowest point, a row per texel along z, smoothed by the
/// 5 x 5 median the sample takes.
pub(crate) fn heights(config: &Config) -> Vec<f32> {
    let path = &config.heights;
    let fail = |e: exr::error::Error| -> ! { panic!("{}: {e}", path.display()) };
    let about = MetaData::read_from_file(path, false).unwrap_or_else(|e| fail(e));
    for header in &about.headers {
        let size = (header.layer_size.x(), header.layer_size.y());
        assert_eq!(size, (MAPS, MAPS), "{}", path.display());
    }
    let image = read_first_flat_layer_from_file(path).unwrap_or_else(|e| fail(e));
    let channel = image.layer_data.channel_data.list.into_iter().next();
    let Some(FlatSamples::F32(mut raw)) = channel.map(|c| c.sample_data) else {
        panic!("{}: its first channel is no f32", path.display());
    };
    let low = raw.iter().copied().fold(f32::INFINITY, f32::min);
    raw.iter_mut().for_each(|h| *h -= low);
    let mut out = vec![0.0; raw.len()];
    rows(&mut out, MAPS, |y, row| {
        for (x, h) in row.iter_mut().enumerate() {
            let mut near = [0.0; 25];
            for (i, n) in near.iter_mut().enumerate() {
                let x = (x + i % 5).saturating_sub(2).min(MAPS - 1);
                let y = (y + i / 5).saturating_sub(2).min(MAPS - 1);
                *n = raw[y * MAPS + x];
            }
            *h = *near.select_nth_unstable_by(12, f32::total_cmp).1;
        }
    });
    out
}

/// Turns the texels of `kinds` steeper than [`ROCK_SLOPE`] into rock, where they are neither
/// authored ground, snow nor road and cover [`ROCK_AREA`] together with the rock around them.
fn rockify(kinds: &mut [u8], heights: &[f32], texel: f64) {
    let mut rock = vec![false; kinds.len()];
    let around = |i: usize| {
        let (x, y) = ((i % MAPS) as isize, (i / MAPS) as isize);
        let at = move |k: isize| (x + k % 3 - 1, y + k / 3 - 1, k % 2 == 0);
        let side = 0..MAPS as isize;
        (0..9)
            .filter(|&k| k != 4)
            .map(at)
            .filter(move |(x, y, _)| side.contains(x) && side.contains(y))
            .map(|(x, y, diagonal)| (y as usize * MAPS + x as usize, diagonal))
    };
    let read = &*kinds;
    rows(&mut rock, MAPS, |y, row| {
        for (x, rock) in row.iter_mut().enumerate() {
            let i = y * MAPS + x;
            *rock = match Kind::of(read[i]) {
                Kind::Rock => true,
                Kind::Ground | Kind::Snow | Kind::Road => false,
                _ => around(i).any(|(j, diagonal)| {
                    let reach = texel * if diagonal { 2f64.sqrt() } else { 1.0 };
                    (heights[i] - heights[j]).abs() > ROCK_SLOPE * reach as f32
                }),
            };
        }
    });
    let least = ((ROCK_AREA / (texel * texel)).ceil() as usize).max(4);
    let mut seen = vec![false; kinds.len()];
    let mut open = Vec::new();
    for i in 0..kinds.len() {
        if !rock[i] || seen[i] {
            continue;
        }
        let mut patch = Vec::new();
        seen[i] = true;
        open.push(i);
        while let Some(i) = open.pop() {
            patch.push(i);
            for (j, _) in around(i) {
                if rock[j] && !seen[j] {
                    seen[j] = true;
                    open.push(j);
                }
            }
        }
        if patch.len() >= least {
            for i in patch {
                kinds[i] = Kind::Rock as u8 | kinds[i] & !KIND;
            }
        }
    }
}

impl Cover {
    /// Reads the masks over the terrain of these [`heights`].
    pub(crate) fn read(config: &Config, heights: &[f32]) -> Self {
        // Per texel the density, and whether its map holds anything there, in turn.
        let densities = std::thread::scope(|s| {
            let maps = config.densities.each_ref().map(|path| {
                s.spawn(|| {
                    let mut out = Vec::with_capacity(MAPS * MAPS);
                    png_rows(path, 1, |_, row| {
                        let texels = row.as_chunks::<2>().0.iter();
                        out.extend(texels.map(|&t| (t[0], t != [0, 0])));
                    });
                    out
                })
            });
            maps.map(|m| m.join().expect("a density map"))
        });
        let grows = [
            Kind::HighVegetation,
            Kind::MediumVegetation,
            Kind::LowVegetation,
        ];
        let mut kinds: Vec<u8> = (0..MAPS * MAPS)
            .map(|i| {
                let grown = densities.iter().position(|d| d[i].1);
                // What none of the maps marks is forest too, as in the sample.
                grows[grown.unwrap_or(0)] as u8
            })
            .collect();
        for (path, marks) in &config.attributes {
            png_rows(path, 3, |y, row| {
                let row = row.as_chunks::<6>().0;
                for (kind, t) in kinds[y * MAPS..].iter_mut().zip(row) {
                    // Of the kinds a texel is marked as, a road lies over rock.
                    let mut marked = None;
                    for (c, mark) in marks.iter().enumerate() {
                        if t[2 * c] < 128 {
                            continue;
                        }
                        match mark {
                            Some(Mask::Kind(Kind::Rock)) => marked = marked.or(Some(Kind::Rock)),
                            Some(Mask::Kind(k)) => marked = Some(*k),
                            Some(Mask::Wet) => *kind |= WET,
                            Some(Mask::Damaged) => *kind |= DAMAGED,
                            Some(Mask::Dirty) => *kind |= DIRTY,
                            None => {}
                        }
                    }
                    if let Some(k) = marked {
                        *kind = k as u8 | *kind & !KIND;
                    }
                }
            });
        }
        rockify(&mut kinds, heights, config.size / MAPS as f64);
        let cells = (0..SIDE * SIDE).map(|i| {
            let i = i / SIDE * 2 * MAPS + i % SIDE * 2;
            let [high, medium, low] = densities.each_ref().map(|d| d[i].0);
            [kinds[i], high, medium, low]
        });
        Self {
            size: config.size,
            cells: cells.collect(),
        }
    }

    pub(crate) fn from_bytes(size: f64, bytes: &[u8]) -> Self {
        Self {
            size,
            cells: bytes.as_chunks::<4>().0.to_vec(),
        }
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        self.cells.as_flattened()
    }

    /// m, a cell's edge.
    pub(crate) fn cell(&self) -> f64 {
        self.size / SIDE as f64
    }

    /// Every cell's middle, x and z, and what lies there.
    pub(crate) fn cells(&self) -> impl Iterator<Item = (f64, f64, Place)> {
        let at = |i: usize| (i as f64 + 0.5) * self.cell() - 0.5 * self.size;
        let cells = self.cells.iter().enumerate();
        cells.map(move |(i, &c)| (at(i % SIDE), at(i / SIDE), Place::of(c)))
    }

    /// The cover at (`x`, `z`), or none off the terrain.
    pub(crate) fn at(&self, x: f64, z: f64) -> Option<Place> {
        let cell = |v: f64| ((v / self.size + 0.5) * SIDE as f64).floor();
        let (x, z) = (cell(x), cell(z));
        let side = 0.0..SIDE as f64;
        if !side.contains(&x) || !side.contains(&z) {
            return None;
        }
        Some(Place::of(self.cells[z as usize * SIDE + x as usize]))
    }
}
