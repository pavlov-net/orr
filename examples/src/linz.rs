//! New Zealand's open elevation and satellite imagery, published by Toitū Te Whenua Land
//! Information New Zealand (LINZ) as cloud-optimized GeoTIFFs in public buckets. Tiles are read on
//! demand and kept under `.tools/linz/`. A product that shows them shows [`ATTRIBUTION`].

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::io::Cursor;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::time::Duration;

/// What the data's licenses ask a product to show: LINZ's statement for elevation and imagery with
/// each set's licensor, the contour heights' producer, and the Copernicus notice for modified
/// Sentinel data.
pub const ATTRIBUTION: &str = "\
    New Zealand LiDAR 1m DEM and New Zealand Contour-Interpolated 8m DEM (originally created by \
    Geographx), modified: sourced from the LINZ Data Service and licensed by Toitū Te Whenua Land \
    Information New Zealand, for re-use under the Creative Commons Attribution 4.0 International \
    licence (https://creativecommons.org/licenses/by/4.0/). \
    New Zealand 10m Satellite Imagery (2025-2026), modified: sourced from the LINZ Data Service \
    and licensed by Planet, for re-use under the Creative Commons Attribution 4.0 International \
    licence. Contains modified Copernicus Sentinel data 2025-2026.";

/// Requests that run at once.
const CONNECTIONS: usize = 8;

/// The most bytes one request asks for, so an interrupted run loses little.
const REQUEST_BYTES: u64 = 8 << 20;

/// Texels along a tile's edge.
const TILE: i64 = 512;

/// A sheet's extent east and south, m.
const SHEET: [i64; 2] = [24_000, 36_000];

const GRID: Projected = Linz::GRID_CORNER;

/// The elevation sets' value for no data.
const NO_DATA: f32 = -9999.0;

/// A point of NZTM2000 (EPSG:2193), the transverse Mercator projection of New Zealand's data, m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projected {
    pub east: f64,
    pub north: f64,
}

/// NZTM2000's central meridian, degrees.
const MERIDIAN: f64 = 173.0;
const FALSE_EAST: f64 = 1_600_000.0;
const FALSE_NORTH: f64 = 10_000_000.0;
/// GRS80's flattening.
const F: f64 = 1.0 / 298.257_222_101;
/// GRS80's third flattening.
const N: f64 = F / (2.0 - F);
/// The radius of the sphere with GRS80's meridian length, by the projection's scale on the
/// central meridian.
const RECTIFYING: f64 =
    0.9996 * 6_378_137.0 / (1.0 + N) * (1.0 + N * N / 4.0 + N * N * N * N / 64.0);

/// The harmonics' amplitudes in a Krüger series, from each one's coefficients of `N` to `N^4`.
/// The terms left out come to micrometers.
fn harmonics(series: [[f64; 4]; 4]) -> [f64; 4] {
    series.map(|c| N * (c[0] + N * (c[1] + N * (c[2] + N * c[3]))))
}

/// `z + sum(c[j] sin(2 (j + 1) z))` of the complex `z`.
fn krueger([re, im]: [f64; 2], c: [f64; 4]) -> [f64; 2] {
    let (mut x, mut y) = (re, im);
    for (j, c) in (1..).zip(c) {
        let k = 2.0 * f64::from(j);
        x += c * (k * re).sin() * (k * im).cosh();
        y += c * (k * re).cos() * (k * im).sinh();
    }
    [x, y]
}

impl Projected {
    /// The point at a latitude and longitude on GRS80, degrees.
    pub fn from_geodetic(latitude: f64, longitude: f64) -> Self {
        let forward = harmonics([
            [1.0 / 2.0, -2.0 / 3.0, 5.0 / 16.0, 41.0 / 180.0],
            [0.0, 13.0 / 48.0, -3.0 / 5.0, 557.0 / 1440.0],
            [0.0, 0.0, 61.0 / 240.0, -103.0 / 140.0],
            [0.0, 0.0, 0.0, 49_561.0 / 161_280.0],
        ]);
        let e = (F * (2.0 - F)).sqrt();
        let sin = latitude.to_radians().sin();
        // The tangent of the conformal latitude.
        let t = (sin.atanh() - e * (e * sin).atanh()).sinh();
        let (sin, cos) = (longitude - MERIDIAN).to_radians().sin_cos();
        let sphere = [t.atan2(cos), (sin / t.hypot(cos)).asinh()];
        let [north, east] = krueger(sphere, forward);
        Self {
            east: FALSE_EAST + RECTIFYING * east,
            north: FALSE_NORTH + RECTIFYING * north,
        }
    }

    /// The point's latitude and longitude on GRS80, degrees.
    pub fn geodetic(self) -> [f64; 2] {
        let inverse = harmonics([
            [-1.0 / 2.0, 2.0 / 3.0, -37.0 / 96.0, 1.0 / 360.0],
            [0.0, -1.0 / 48.0, -1.0 / 15.0, 437.0 / 1440.0],
            [0.0, 0.0, -17.0 / 480.0, 37.0 / 840.0],
            [0.0, 0.0, 0.0, -4397.0 / 161_280.0],
        ]);
        let from_conformal = harmonics([
            [2.0, -2.0 / 3.0, -2.0, 116.0 / 45.0],
            [0.0, 7.0 / 3.0, -8.0 / 5.0, -227.0 / 45.0],
            [0.0, 0.0, 56.0 / 15.0, -136.0 / 35.0],
            [0.0, 0.0, 0.0, 4279.0 / 630.0],
        ]);
        let north = (self.north - FALSE_NORTH) / RECTIFYING;
        let east = (self.east - FALSE_EAST) / RECTIFYING;
        let [north, east] = krueger([north, east], inverse);
        let conformal = (north.sin() / east.cosh()).asin();
        let [latitude, _] = krueger([conformal, 0.0], from_conformal);
        let longitude = east.sinh().atan2(north.cos());
        [latitude.to_degrees(), MERIDIAN + longitude.to_degrees()]
    }
}

/// A rectangle of NZTM2000 between its southwest and northeast corners.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: Projected,
    pub max: Projected,
}

/// Samples at the centers of a grid's texels.
#[derive(Clone, Debug, PartialEq)]
pub struct Raster<T> {
    /// The southwest corner.
    pub min: Projected,
    /// A texel's edge, m.
    pub texel: f64,
    /// Columns and rows.
    pub size: [u32; 2],
    /// Rows from north to south, each from west to east.
    pub data: Vec<T>,
}

/// One of the published mosaics.
struct Set {
    /// Its directory in the cache.
    name: &'static str,
    bucket: &'static str,
    prefix: &'static str,
    /// The finest texel, m.
    texel: i64,
    /// Resolutions whose texels divide a sheet, each half the last. The coarser overviews don't,
    /// so their texels aren't the size they stand for.
    levels: usize,
    /// Bytes from a file's start that hold the directories of every sheet.
    directories: u64,
    /// TIFF's code for how tiles are compressed.
    compression: u64,
}

/// Bare earth measured by LiDAR.
const LIDAR: Set = Set {
    name: "lidar",
    bucket: "nz-elevation",
    prefix: "new-zealand/new-zealand/dem_1m/2193/",
    texel: 1,
    levels: 6,
    directories: 64 << 10,
    compression: 34_887,
};

/// Heights interpolated from the 20 m contours of the topographic maps.
const CONTOUR: Set = Set {
    name: "contour",
    bucket: "nz-elevation",
    prefix: "new-zealand/new-zealand-contour/dem_8m/2193/",
    texel: 8,
    levels: 3,
    directories: 8 << 10,
    compression: 34_887,
};

const IMAGERY: Set = Set {
    name: "imagery",
    bucket: "nz-imagery",
    prefix: "new-zealand/new-zealand_2025-2026_10m/rgb/2193/",
    texel: 10,
    levels: 4,
    directories: 8 << 10,
    compression: 50_001,
};

/// A sheet's column and row in the grid of sheets.
type Cell = [i64; 2];

/// The cell of a sheet by its Topo50 name: two letters for the row, southward from `AS` without
/// `BI`, `BO` and `CI`, and two digits for the column.
fn sheet_cell(name: &str) -> Cell {
    let (row, column) = name.split_at(2);
    let letters = |s: &str| {
        s.bytes()
            .fold(0, |n, b| n * 26 + i64::from(b) - i64::from(b'A'))
    };
    let skipped = ["BI", "BO", "CI"].iter().filter(|s| **s < row).count() as i64;
    let column = column.parse().unwrap_or_else(|e| panic!("{name}: {e}"));
    [column, letters(row) - letters("AS") - skipped]
}

/// A file of a set.
struct Sheet {
    name: String,
    etag: String,
    bytes: u64,
    /// The resolutions, finest first.
    levels: OnceLock<Vec<Level>>,
}

/// One resolution of a sheet.
struct Level {
    /// Tiles in a row.
    columns: i64,
    /// Each tile's place in the file, row by row. Tiles without data are empty.
    tiles: Vec<Range<u64>>,
}

/// The little-endian classic TIFF directories in `file`, a file's start, for the first `count`
/// images of the sheet in `cell`.
fn directories(file: &[u8], set: &Set, count: usize, cell: Cell) -> Vec<Level> {
    let u16_at = |at: usize| u16::from_le_bytes(file[at..at + 2].try_into().expect("two bytes"));
    let u32_at = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().expect("four bytes"));
    let f64_at = |at: usize| f64::from_le_bytes(file[at..at + 8].try_into().expect("eight bytes"));
    assert_eq!(&file[..4], b"II*\0", "a little-endian TIFF");
    let mut next = u32_at(4) as usize;
    (0..count)
        .map(|level| {
            let entries = usize::from(u16_at(next));
            // A tag's type, count and where its values start.
            let field = |tag: u16| {
                let at = (0..entries)
                    .map(|i| next + 2 + 12 * i)
                    .find(|&at| u16_at(at) == tag)
                    .unwrap_or_else(|| panic!("tag {tag}"));
                let (kind, count) = (u16_at(at + 2), u32_at(at + 4) as usize);
                let bytes = count
                    * match kind {
                        3 => 2,
                        4 => 4,
                        12 => 8,
                        _ => panic!("tag {tag} of type {kind}"),
                    };
                let start = if bytes <= 4 {
                    at + 8
                } else {
                    u32_at(at + 8) as usize
                };
                (kind, count, start)
            };
            let integers = |tag| -> Vec<u64> {
                let (kind, count, start) = field(tag);
                (0..count)
                    .map(|i| match kind {
                        3 => u16_at(start + 2 * i).into(),
                        _ => u32_at(start + 4 * i).into(),
                    })
                    .collect()
            };
            let texel = set.texel << level;
            let size = SHEET.map(|s| s / texel);
            assert_eq!(
                [256, 257, 322, 323, 259].map(|tag| integers(tag)[0]),
                [size[0], size[1], TILE, TILE, set.compression as i64].map(|v| v as u64),
                "the size, tiles and compression of texels of {texel} m"
            );
            if level == 0 {
                let doubles = |tag, n| (0..n).map(|i| f64_at(field(tag).2 + 8 * i)).collect();
                let scale: Vec<f64> = doubles(33_550, 2);
                let tie: Vec<f64> = doubles(33_922, 5);
                let [east, north] = [
                    GRID.east + (cell[0] * SHEET[0]) as f64,
                    GRID.north - (cell[1] * SHEET[1]) as f64,
                ];
                assert_eq!(scale, [texel as f64; 2], "texels");
                assert_eq!(tie, [0.0, 0.0, 0.0, east, north], "the northwest corner");
            }
            let tiles = integers(324)
                .into_iter()
                .zip(integers(325))
                .map(|(start, bytes)| start..start + bytes)
                .collect();
            next = u32_at(next + 2 + 12 * entries) as usize;
            Level {
                columns: (size[0] + TILE - 1) / TILE,
                tiles,
            }
        })
        .collect()
}

/// A file's tile at one of its resolutions.
#[derive(Clone, Copy)]
struct Tile<'a> {
    set: &'static Set,
    sheet: &'a Sheet,
    level: usize,
    index: usize,
}

impl Tile<'_> {
    /// Its place in the file.
    fn range(&self) -> Range<u64> {
        self.sheet.levels.get().expect("read directories")[self.level].tiles[self.index].clone()
    }

    fn path(&self, cache: &Path) -> PathBuf {
        let name = format!("{}-{}", self.level, self.index);
        self.sheet.dir(cache, self.set).join(name)
    }
}

impl Sheet {
    /// Where the cache keeps this edition of the file.
    fn dir(&self, cache: &Path, set: &Set) -> PathBuf {
        cache
            .join(set.name)
            .join(format!("{}-{}", self.name, self.etag))
    }
}

/// Columns and rows of the grid of texels of some size whose northwest corner is [`GRID`]'s.
#[derive(Clone, Debug, PartialEq)]
struct Window {
    x: Range<i64>,
    y: Range<i64>,
}

impl Window {
    /// The texels of `texel` m in `bounds`, whose edges must lie on theirs.
    fn new(bounds: Bounds, texel: i64) -> Self {
        let texels = |meters: f64| {
            let n = meters / texel as f64;
            assert_eq!(n, n.round(), "{bounds:?} lies between texels of {texel} m");
            n as i64
        };
        Self {
            x: texels(bounds.min.east - GRID.east)..texels(bounds.max.east - GRID.east),
            y: texels(GRID.north - bounds.max.north)..texels(GRID.north - bounds.min.north),
        }
    }

    fn width(&self) -> usize {
        (self.x.end - self.x.start) as usize
    }

    fn height(&self) -> usize {
        (self.y.end - self.y.start) as usize
    }

    /// The texels `times` as large that this window and its neighbors lie in.
    fn around(&self, times: i64) -> Self {
        let out = |r: &Range<i64>| {
            (r.start - 1).div_euclid(times)..(r.end + 1 + times - 1).div_euclid(times)
        };
        Self {
            x: out(&self.x),
            y: out(&self.y),
        }
    }

    /// The whole cells a correction fades over whose texels, of `texel` m, it depends on in this
    /// window, and how often a cell halves down to a texel. A texel reads the cells of twice its
    /// size next to it, those the ones next to them, and so on: in all, under two of the last.
    fn reach(&self, texel: i64) -> (Self, u32) {
        let fade = if texel < CONTOUR.texel {
            CONTOUR.texel
        } else {
            FADE
        };
        let cell = fade / texel;
        let out = |r: &Range<i64>| {
            (r.start.div_euclid(cell) - 2) * cell..((r.end + cell - 1).div_euclid(cell) + 2) * cell
        };
        let reach = Self {
            x: out(&self.x),
            y: out(&self.y),
        };
        (reach, cell.ilog2())
    }

    fn raster<T>(&self, texel: i64, data: Vec<T>) -> Raster<T> {
        Raster {
            min: Projected {
                east: GRID.east + (self.x.start * texel) as f64,
                north: GRID.north - (self.y.end * texel) as f64,
            },
            texel: texel as f64,
            size: [self.width(), self.height()].map(|n| n as u32),
            data,
        }
    }
}

/// A texel's edge as the whole meters each published one has.
fn whole_texel(texel: f64) -> i64 {
    assert_eq!(texel, texel.round(), "no texels of {texel} m");
    texel as i64
}

/// The distance over which LiDAR corrects the contours beside it, m. Their difference keeps under a
/// third of its correlation past it, so carrying it farther would add as much error as it takes.
const FADE: i64 = 512;

/// The parts `range` has in each block of `size`, with the block's index.
fn blocks(range: &Range<i64>, size: i64) -> impl Iterator<Item = (i64, Range<i64>)> + use<> {
    let range = range.clone();
    (range.start.div_euclid(size)..(range.end + size - 1).div_euclid(size)).map(move |i| {
        let block = i * size..(i + 1) * size;
        (i, range.start.max(block.start)..range.end.min(block.end))
    })
}

/// The published data, read through a cache on disk. It can be used from several threads.
pub struct Linz {
    cache: PathBuf,
    agent: ureq::Agent,
    /// Requests that can still start.
    slots: Mutex<usize>,
    freed: Condvar,
    /// Files some thread is downloading.
    claimed: Mutex<BTreeSet<PathBuf>>,
    settled: Condvar,
    lidar: Files,
    contour: Files,
    imagery: Files,
}

/// The files a set publishes.
struct Files {
    set: &'static Set,
    sheets: HashMap<Cell, Sheet>,
}

/// What to read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Request {
    /// [`Linz::elevation`]'s arguments.
    Elevation(Bounds, f64),
    /// [`Linz::imagery`]'s arguments.
    Imagery(Bounds, f64),
}

impl Files {
    fn none(set: &'static Set) -> Self {
        Self {
            set,
            sheets: HashMap::new(),
        }
    }
}

/// A grid of heights, NaN where there are none.
struct Grid {
    width: usize,
    data: Vec<f32>,
}

impl Grid {
    fn new(width: usize, data: Vec<f32>) -> Self {
        Self { width, data }
    }

    /// The height `x` and `y` texels from the northwest corner, bilinear between the centers of
    /// the texels around it that have one, and NaN in a texel that has none.
    fn at(&self, x: f64, y: f64) -> f32 {
        let height = self.data.len() / self.width;
        let texel = |x: usize, y: usize| self.data[y * self.width + x];
        if texel(x as usize, y as usize).is_nan() {
            return f32::NAN;
        }
        // The two texels along an edge of `size` around `v`, with their weights.
        let pair = |v: f64, size: usize| {
            let v = (v - 0.5).clamp(0.0, (size - 1) as f64);
            let first = v as usize;
            let next = (first + 1).min(size - 1);
            [(first, 1.0 - v.fract()), (next, v.fract())]
        };
        let (mut sum, mut weights) = (0.0, 0.0);
        for (y, by) in pair(y, height) {
            for (x, bx) in pair(x, self.width) {
                let h = texel(x, y);
                if !h.is_nan() {
                    sum += bx * by * f64::from(h);
                    weights += bx * by;
                }
            }
        }
        (sum / weights) as f32
    }

    /// The grid with its gaps filled: from the means over cells of twice the size, whose own gaps
    /// are filled the same way, `halvings` times, and with zero past the last.
    fn spread(mut self, halvings: u32) -> Self {
        if halvings == 0 {
            for v in &mut self.data {
                if v.is_nan() {
                    *v = 0.0;
                }
            }
            return self;
        }
        let rows: Vec<_> = self.data.chunks_exact(self.width).collect();
        let means = rows
            .as_chunks()
            .0
            .iter()
            .flat_map(|[a, b]| a.as_chunks().0.iter().zip(b.as_chunks().0))
            .map(|(&[a, b], &[c, d])| {
                let held = [a, b, c, d].into_iter().filter(|v| !v.is_nan());
                let (sum, n) = held.fold((0.0, 0.0), |(sum, n), v| (sum + v, n + 1.0));
                sum / n
            })
            .collect();
        let coarse = Self::new(self.width / 2, means).spread(halvings - 1);
        for (i, v) in self.data.iter_mut().enumerate().filter(|(_, v)| v.is_nan()) {
            let [x, y] = [i % self.width, i / self.width].map(|n| (n as f64 + 0.5) / 2.0);
            *v = coarse.at(x, y);
        }
        self
    }
}

/// Locks `m`. A thread that panicked with it locked left its value whole.
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .user_agent("tile-client/1.0")
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(30)))
        .build()
        .new_agent()
}

/// The body of a successful response to `request`, tried again when the server is overloaded or
/// the connection fails, or the status of one that isn't.
pub(crate) fn get(
    what: &str,
    request: impl Fn() -> ureq::RequestBuilder<ureq::typestate::WithoutBody>,
) -> Result<Vec<u8>, u16> {
    let mut wait = Duration::from_secs(1);
    loop {
        let body = request().call().and_then(|mut response| {
            let limit = 2 * REQUEST_BYTES;
            let body = response
                .body_mut()
                .with_config()
                .limit(limit)
                .read_to_vec()?;
            Ok((response.status().as_u16(), body))
        });
        let why = match body {
            Ok((200 | 206, body)) => return Ok(body),
            Ok((status @ (429 | 500 | 503), _)) => format!("HTTP {status}"),
            Err(
                e @ (ureq::Error::Io(_) | ureq::Error::Timeout(_) | ureq::Error::ConnectionFailed),
            ) => e.to_string(),
            Ok((status, _)) => return Err(status),
            Err(e) => panic!("{what}: {e}"),
        };
        assert!(wait.as_secs() < 32, "{what}: {why}");
        log::warn!("{what}: {why}, trying again in {} s", wait.as_secs());
        std::thread::sleep(wait);
        wait *= 2;
    }
}

/// Writes `bytes` to `path` so that the file is there whole or not at all.
pub(crate) fn write_whole(path: &Path, bytes: &[u8]) {
    static WRITES: AtomicU64 = AtomicU64::new(0);
    let n = WRITES.fetch_add(1, Ordering::Relaxed);
    let dir = path.parent().expect("a file in the cache");
    let temporary = dir.join(format!("{}-{n}.tmp", std::process::id()));
    std::fs::create_dir_all(dir)
        .and_then(|()| std::fs::write(&temporary, bytes))
        .and_then(|()| std::fs::rename(&temporary, path))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

/// Calls `f` with each of `items`, up to `at_once` together.
pub(crate) fn each<T: Sync>(at_once: usize, items: &[T], f: impl Fn(&T) + Sync) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..at_once.min(items.len()) {
            s.spawn(|| {
                while let Some(item) = items.get(next.fetch_add(1, Ordering::Relaxed)) {
                    f(item);
                }
            });
        }
    });
}

impl Linz {
    /// A corner of the sheets and, for each size of texel, of a texel: the northwest one of the
    /// grid the sheets lie in.
    pub const GRID_CORNER: Projected = Projected {
        east: 988_000.0,
        north: 6_234_000.0,
    };

    /// Opens the cache in the repository's `.tools/linz/`, and lists the published files if it
    /// doesn't have the lists. It stays with the editions it listed until `.tools/linz/` is
    /// removed.
    pub fn open() -> Self {
        Self::open_in(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.tools/linz"))
    }

    fn open_in(cache: PathBuf) -> Self {
        let mut linz = Self {
            cache,
            agent: agent(),
            slots: Mutex::new(CONNECTIONS),
            freed: Condvar::new(),
            claimed: Mutex::default(),
            settled: Condvar::new(),
            lidar: Files::none(&LIDAR),
            contour: Files::none(&CONTOUR),
            imagery: Files::none(&IMAGERY),
        };
        linz.lidar.sheets = linz.list(&LIDAR);
        linz.contour.sheets = linz.list(&CONTOUR);
        linz.imagery.sheets = linz.list(&IMAGERY);
        linz
    }

    /// Heights of the ground without its plants and buildings, m from about mean sea level, NaN
    /// where there are none, by texels of 1, 2, 4, 8, 16 or 32 m between edges that lie on theirs.
    ///
    /// LiDAR gives them where it was flown, and the contours of the topographic maps elsewhere,
    /// moved to meet the LiDAR where the two border. The open sea has none, but LiDAR holds a
    /// strip of it along the coast, as the water stood during the flight: up to a few meters
    /// above or below zero.
    pub fn elevation(&self, bounds: Bounds, texel: f64) -> Raster<f32> {
        let texel = whole_texel(texel);
        let window = Window::new(bounds, texel);
        let lidar = self.heights(&self.lidar, texel, &window);
        let heights = if lidar.iter().any(|h| h.is_nan()) {
            self.filled(texel, &window).data
        } else {
            lidar
        };
        window.raster(texel, heights)
    }

    /// Satellite imagery as sRGB with alpha, by texels of 10, 20, 40 or 80 m between edges that
    /// lie on theirs. Alpha is 255 where there is imagery and 0 where there is none, far out at
    /// sea.
    pub fn imagery(&self, bounds: Bounds, texel: f64) -> Raster<[u8; 4]> {
        let texel = whole_texel(texel);
        let window = Window::new(bounds, texel);
        let colors = self.mosaic(&self.imagery, texel, &window, [0; 4], decode_colors);
        window.raster(texel, colors)
    }

    /// The most bytes of tiles that `requests` would download now. Contours count wherever LiDAR
    /// could lack heights, which only its tiles tell. Reads the files' directories, which are
    /// downloaded if the cache lacks them.
    pub fn missing_bytes(&self, requests: &[Request]) -> u64 {
        let mut missing = BTreeMap::new();
        for request in requests {
            let tiles = match *request {
                Request::Imagery(bounds, texel) => {
                    let texel = whole_texel(texel);
                    self.tiles(&self.imagery, texel, &Window::new(bounds, texel))
                }
                Request::Elevation(bounds, texel) => {
                    let texel = whole_texel(texel);
                    let window = Window::new(bounds, texel);
                    let (mut reach, _) = window.reach(texel);
                    let mut tiles = self.tiles(&self.lidar, texel, &reach);
                    if texel < CONTOUR.texel {
                        let coarse = CONTOUR.texel;
                        (reach, _) = reach.around(coarse / texel).reach(coarse);
                        tiles.extend(self.tiles(&self.lidar, coarse, &reach));
                    }
                    tiles.extend(self.tiles(&self.contour, texel.max(CONTOUR.texel), &reach));
                    tiles
                }
            };
            for (tile, ..) in tiles {
                let path = tile.path(&self.cache);
                if !path.exists() {
                    let range = tile.range();
                    missing.insert(path, range.end - range.start);
                }
            }
        }
        missing.into_values().sum()
    }

    /// LiDAR's heights in `window` with its gaps filled from the contours, which are off by meters
    /// and would meet it in a cliff. The gaps take the contours plus a correction: the difference
    /// between the two at the gap's edge, spread by [`Grid::spread`] so that it fades out over
    /// [`FADE`]. Texels finer than the contours' correct the filled heights of those the same way,
    /// over one of them. A texel's height depends on what lies near it and not on the window.
    fn filled(&self, texel: i64, window: &Window) -> Grid {
        let (reach, halvings) = window.reach(texel);
        let mut heights = if texel < CONTOUR.texel {
            let times = CONTOUR.texel / texel;
            let around = reach.around(times);
            let coarse = self.filled(CONTOUR.texel, &around);
            let at = |i: i64, start: i64| (i as f64 + 0.5) / times as f64 - start as f64;
            reach
                .y
                .clone()
                .flat_map(|y| reach.x.clone().map(move |x| (x, y)))
                .map(|(x, y)| coarse.at(at(x, around.x.start), at(y, around.y.start)))
                .collect()
        } else {
            self.heights(&self.contour, texel, &reach)
        };
        let lidar = self.heights(&self.lidar, texel, &reach);
        let difference = lidar.iter().zip(&heights).map(|(l, c)| l - c).collect();
        let correction = Grid::new(reach.width(), difference).spread(halvings);
        for ((h, l), c) in heights.iter_mut().zip(&lidar).zip(&correction.data) {
            *h = if l.is_nan() { *h + c } else { *l };
        }
        let left = (window.x.start - reach.x.start) as usize;
        let top = (window.y.start - reach.y.start) as usize;
        let rows = heights
            .chunks_exact(reach.width())
            .skip(top)
            .take(window.height());
        let inside = rows.flat_map(|row| &row[left..left + window.width()]);
        Grid::new(window.width(), inside.copied().collect())
    }

    /// The set's files, from the cache or else the bucket.
    fn list(&self, set: &Set) -> HashMap<Cell, Sheet> {
        let path = self.cache.join(format!("{}.txt", set.name));
        if !path.exists() {
            write_whole(&path, self.list_bucket(set).as_bytes());
        }
        let list =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        list.lines()
            .map(|line| {
                let mut fields = line.split(' ');
                let mut field = || fields.next().expect("a name, an etag and a size");
                let sheet = Sheet {
                    name: field().to_owned(),
                    etag: field().to_owned(),
                    bytes: field().parse().expect("a size"),
                    levels: OnceLock::new(),
                };
                (sheet_cell(&sheet.name), sheet)
            })
            .collect()
    }

    /// The name, etag and size of each of the set's files, one to a line.
    fn list_bucket(&self, set: &Set) -> String {
        let url = format!("https://{}.s3.ap-southeast-2.amazonaws.com/", set.bucket);
        let mut list = String::new();
        let mut last = String::new();
        loop {
            let page = self.get(&url, || {
                self.agent
                    .get(&url)
                    .query("list-type", "2")
                    .query("prefix", set.prefix)
                    .query("start-after", &last)
            });
            let page = String::from_utf8(page).expect("a list in UTF-8");
            let within = |text: &str, tag: &str| {
                let (_, rest) = text.split_once(&format!("<{tag}>")).expect(tag);
                rest.split_once('<').expect(tag).0.to_owned()
            };
            for object in page.split("<Contents>").skip(1) {
                last = within(object, "Key");
                if let Some(name) = last[set.prefix.len()..].strip_suffix(".tiff") {
                    let etag = within(object, "ETag").replace("&quot;", "");
                    writeln!(list, "{name} {etag} {}", within(object, "Size")).expect("a string");
                }
            }
            if within(&page, "IsTruncated") == "false" {
                return list;
            }
        }
    }

    /// [`get`], in one of the [`CONNECTIONS`].
    fn get(
        &self,
        what: &str,
        request: impl Fn() -> ureq::RequestBuilder<ureq::typestate::WithoutBody>,
    ) -> Vec<u8> {
        let mut slots = lock(&self.slots);
        while *slots == 0 {
            slots = self
                .freed
                .wait(slots)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *slots -= 1;
        drop(slots);
        let _slot = OnDrop(|| {
            *lock(&self.slots) += 1;
            self.freed.notify_one();
        });
        get(what, request).unwrap_or_else(|status| match status {
            412 => panic!(
                "{what} has a new edition: remove {} to read it",
                self.cache.display()
            ),
            _ => panic!("{what}: HTTP {status}"),
        })
    }

    /// Bytes of one of the set's files.
    fn get_range(&self, set: &Set, sheet: &Sheet, range: Range<u64>) -> Vec<u8> {
        let url = format!(
            "https://{}.s3.ap-southeast-2.amazonaws.com/{}{}.tiff",
            set.bucket, set.prefix, sheet.name
        );
        let body = self.get(&url, || {
            self.agent
                .get(&url)
                .header("Range", format!("bytes={}-{}", range.start, range.end - 1))
                .header("If-Match", format!("\"{}\"", sheet.etag))
        });
        assert_eq!(body.len() as u64, range.end - range.start, "{url}");
        body
    }

    /// Reads the directories of `sheets`.
    fn read_directories(&self, set: &Set, sheets: &[(Cell, &Sheet)]) {
        let unread: Vec<_> = sheets
            .iter()
            .filter(|(_, s)| s.levels.get().is_none())
            .collect();
        each(CONNECTIONS, &unread, |&&(cell, sheet)| {
            sheet.levels.get_or_init(|| {
                let path = sheet.dir(&self.cache, set).join("directories");
                if !path.exists() {
                    let bytes = set.directories.min(sheet.bytes);
                    write_whole(&path, &self.get_range(set, sheet, 0..bytes));
                }
                let file =
                    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                directories(&file, set, set.levels, cell)
            });
        });
    }

    /// The tiles with data that `window` of texels of `texel` m meets, with the part of the
    /// window each covers and the tile's own column and row of the part's northwest texel.
    fn tiles<'a>(
        &self,
        files: &'a Files,
        texel: i64,
        window: &Window,
    ) -> Vec<(Tile<'a>, Window, [usize; 2])> {
        let set = files.set;
        let level = (0..set.levels)
            .find(|l| set.texel << l == texel)
            .unwrap_or_else(|| panic!("no texels of {texel} m"));
        let size = SHEET.map(|s| s / texel);
        let parts: Vec<_> = blocks(&window.y, size[1])
            .flat_map(|(row, y)| {
                blocks(&window.x, size[0]).map(move |(column, x)| ([column, row], x, y.clone()))
            })
            .filter_map(|(cell, x, y)| Some((cell, files.sheets.get(&cell)?, x, y)))
            .collect();
        let sheets: Vec<_> = parts
            .iter()
            .map(|&(cell, sheet, ..)| (cell, sheet))
            .collect();
        self.read_directories(set, &sheets);
        let mut tiles = Vec::new();
        for (cell, sheet, x, y) in parts {
            let columns = sheet.levels.get().expect("read directories")[level].columns;
            let corner = [cell[0] * size[0], cell[1] * size[1]];
            for (row, y) in blocks(&(y.start - corner[1]..y.end - corner[1]), TILE) {
                for (column, x) in blocks(&(x.start - corner[0]..x.end - corner[0]), TILE) {
                    let tile = Tile {
                        set,
                        sheet,
                        level,
                        index: (row * columns + column) as usize,
                    };
                    if tile.range().is_empty() {
                        continue;
                    }
                    let within = [x.start - column * TILE, y.start - row * TILE];
                    let part = Window {
                        x: x.start + corner[0]..x.end + corner[0],
                        y: y.start + corner[1]..y.end + corner[1],
                    };
                    tiles.push((tile, part, within.map(|n| n as usize)));
                }
            }
        }
        tiles
    }

    /// Downloads those of `tiles` that the cache lacks.
    fn fetch(&self, tiles: &[Tile<'_>]) {
        loop {
            let mut claimed = lock(&self.claimed);
            let missing: Vec<_> = tiles
                .iter()
                .map(|t| (t.path(&self.cache), *t))
                .filter(|(path, _)| !path.exists())
                .collect();
            if missing.is_empty() {
                return;
            }
            let mine: Vec<_> = missing
                .into_iter()
                .filter(|(path, _)| claimed.insert(path.clone()))
                .collect();
            if mine.is_empty() {
                drop(self.settled.wait(claimed));
                continue;
            }
            drop(claimed);
            let _claim = OnDrop(|| {
                let mut claimed = lock(&self.claimed);
                for (path, _) in &mine {
                    claimed.remove(path);
                }
                self.settled.notify_all();
            });
            self.download(&mine);
        }
    }

    /// Downloads `tiles` to their paths, neighbors in a file with one request.
    fn download(&self, tiles: &[(PathBuf, Tile<'_>)]) {
        // GDAL writes a tile's size before it and its last bytes again after it.
        const BETWEEN: u64 = 8;
        let mut files: BTreeMap<(&str, &str), Vec<_>> = BTreeMap::new();
        for (path, tile) in tiles {
            let file = files.entry((tile.set.name, &tile.sheet.name)).or_default();
            file.push((tile.range(), path, tile));
        }
        let mut requests: Vec<Vec<_>> = Vec::new();
        for mut file in files.into_values() {
            file.sort_by_key(|(range, ..)| range.start);
            let mut request: Vec<(Range<u64>, _, _)> = Vec::new();
            for tile in file {
                if let (Some(first), Some(last)) = (request.first(), request.last())
                    && (tile.0.start > last.0.end + BETWEEN
                        || tile.0.end - first.0.start > REQUEST_BYTES)
                {
                    requests.push(std::mem::take(&mut request));
                }
                request.push(tile);
            }
            requests.push(request);
        }
        let bytes: u64 = tiles
            .iter()
            .map(|(_, t)| t.range())
            .map(|r| r.end - r.start)
            .sum();
        log::info!(
            "fetching {} tiles, {:.1} MB",
            tiles.len(),
            bytes as f64 / 1e6
        );
        each(CONNECTIONS, &requests, |request| {
            let (first, _, tile) = &request[0];
            let end = request[request.len() - 1].0.end;
            let body = self.get_range(tile.set, tile.sheet, first.start..end);
            for (range, path, _) in request {
                let at = |offset| (offset - first.start) as usize;
                write_whole(path, &body[at(range.start)..at(range.end)]);
            }
        });
    }

    /// The texels of `texel` m in `window`, `empty` where it has none.
    fn mosaic<T: Copy>(
        &self,
        files: &Files,
        texel: i64,
        window: &Window,
        empty: T,
        decode: impl Fn(&[u8]) -> Vec<T>,
    ) -> Vec<T> {
        let tiles = self.tiles(files, texel, window);
        self.fetch(&tiles.iter().map(|(tile, ..)| *tile).collect::<Vec<_>>());
        let mut data = vec![empty; window.width() * window.height()];
        for (tile, part, [left, top]) in tiles {
            let path = tile.path(&self.cache);
            let file = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let texels = decode(&file);
            let from = (part.x.start - window.x.start) as usize;
            for (row, y) in part.y.clone().enumerate() {
                let to = (y - window.y.start) as usize * window.width() + from;
                let of = (top + row) * TILE as usize + left;
                data[to..to + part.width()].copy_from_slice(&texels[of..of + part.width()]);
            }
        }
        data
    }

    /// The set's heights, NaN where it has none.
    fn heights(&self, files: &Files, texel: i64, window: &Window) -> Vec<f32> {
        self.mosaic(files, texel, window, f32::NAN, decode_heights)
    }
}

/// Runs its function when it drops, however the scope ends.
struct OnDrop<F: FnMut()>(F);

impl<F: FnMut()> Drop for OnDrop<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

/// A LERC tile's heights, NaN where it has none.
fn decode_heights(file: &[u8]) -> Vec<f32> {
    let tile = lerc::decode_slice::<f32>(file).unwrap_or_else(|e| panic!("heights: {e}"));
    let mut heights = tile.pixels;
    for (i, h) in heights.iter_mut().enumerate() {
        if *h == NO_DATA || !tile.mask.is_valid(i) {
            *h = f32::NAN;
        }
    }
    heights
}

/// A WebP tile's texels.
fn decode_colors(file: &[u8]) -> Vec<[u8; 4]> {
    let mut decoder =
        image_webp::WebPDecoder::new(Cursor::new(file)).unwrap_or_else(|e| panic!("imagery: {e}"));
    let bytes = decoder.output_buffer_size().expect("a tile's size");
    let mut texels = vec![0; bytes];
    decoder
        .read_image(&mut texels)
        .unwrap_or_else(|e| panic!("imagery: {e}"));
    if decoder.has_alpha() {
        texels.as_chunks().0.to_vec()
    } else {
        // WebP drops the alpha of an opaque tile.
        texels
            .as_chunks()
            .0
            .iter()
            .map(|&[r, g, b]| [r, g, b, 255])
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fetch::TempDir;

    #[test]
    fn projection_meets_published_points_and_returns() {
        let dms = |d: f64, m: f64, s: f64| d + m / 60.0 + s / 3600.0;
        // LINZ's test points for NZTM2000, given to a centimeter, then PROJ's far from the
        // central meridian, given to a micrometer.
        for (latitude, longitude, east, north, error) in [
            (
                -dms(41.0, 43.0, 44.6973),
                dms(172.0, 29.0, 58.2847),
                1_558_376.32,
                5_380_181.71,
                0.006,
            ),
            (
                -dms(44.0, 40.0, 24.6238),
                dms(167.0, 55.0, 26.6376),
                1_197_666.98,
                5_040_771.40,
                0.006,
            ),
            (-34.4, 172.7, 1_572_426.136_726, 6_193_450.584_365, 1e-6),
            (-47.2, 167.5, 1_183_471.314_880, 4_757_919.732_477, 1e-6),
            (-38.0, 178.5, 2_083_065.887_412, 5_779_885.741_117, 1e-6),
        ] {
            let p = Projected::from_geodetic(latitude, longitude);
            assert!((p.east - east).abs() < error, "{p:?}");
            assert!((p.north - north).abs() < error, "{p:?}");
            let [lat, lon] = p.geodetic();
            // 1e-10 degrees are 11 micrometers.
            assert!((lat - latitude).abs() < 1e-10, "{lat} is not {latitude}");
            assert!((lon - longitude).abs() < 1e-10, "{lon} is not {longitude}");
        }
    }

    /// One field of a TIFF directory: its tag, its type and its values' bytes.
    type Field = (u16, u16, Vec<u8>);

    /// The start of one of `set`'s files, whose tiles all hold a byte.
    fn file_start(set: &Set, [column, row]: Cell) -> Vec<u8> {
        let longs = |v: &[i64]| v.iter().flat_map(|&v| (v as u32).to_le_bytes()).collect();
        let doubles = |v: &[f64]| v.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut file = b"II*\0\x08\0\0\0".to_vec();
        for level in 0..set.levels {
            let size = SHEET.map(|s| s / (set.texel << level));
            let tiles = size.iter().map(|s| (s + 511) / 512).product::<i64>() as usize;
            let mut fields: Vec<Field> = vec![
                (256, 4, longs(&[size[0]])),
                (257, 4, longs(&[size[1]])),
                (259, 4, longs(&[set.compression as i64])),
                (322, 4, longs(&[TILE])),
                (323, 4, longs(&[TILE])),
                (324, 4, longs(&vec![1 << 20; tiles])),
                (325, 4, longs(&vec![1; tiles])),
            ];
            if level == 0 {
                let corner = [
                    988_000.0 + 24_000.0 * column as f64,
                    6_234_000.0 - 36_000.0 * row as f64,
                ];
                let tie = [0.0, 0.0, 0.0, corner[0], corner[1], 0.0];
                fields.push((
                    33_550,
                    12,
                    doubles(&[set.texel as f64, set.texel as f64, 0.0]),
                ));
                fields.push((33_922, 12, doubles(&tie)));
            }
            let mut values = file.len() + 2 + 12 * fields.len() + 4;
            let mut after = Vec::new();
            file.extend((fields.len() as u16).to_le_bytes());
            for (tag, kind, bytes) in fields {
                file.extend(tag.to_le_bytes());
                file.extend(kind.to_le_bytes());
                let count = bytes.len() / if kind == 12 { 8 } else { 4 };
                file.extend((count as u32).to_le_bytes());
                if bytes.len() == 4 {
                    file.extend(bytes);
                } else {
                    file.extend((values as u32).to_le_bytes());
                    values += bytes.len();
                    after.extend(bytes);
                }
            }
            file.extend((values as u32).to_le_bytes());
            file.extend(after);
        }
        file
    }

    /// Fills the cache with the tiles of `texel` m that hold `f` by east and north in `bounds`.
    fn publish(
        linz: &Linz,
        files: &Files,
        texel: i64,
        bounds: Bounds,
        f: impl Fn(f64, f64) -> f32,
    ) {
        let columns = SHEET[0] / texel;
        for (tile, part, [left, top]) in linz.tiles(files, texel, &Window::new(bounds, texel)) {
            // A tile past the sheet's edge holds nothing there.
            let start = [part.x.start - left as i64, part.y.start - top as i64];
            let edge = (start[0].div_euclid(columns) + 1) * columns;
            let at = |i: i64| {
                let [x, y] = [start[0] + i % TILE, start[1] + i / TILE];
                if x >= edge {
                    return NO_DATA;
                }
                let [x, y] = [x, y].map(|n| (n as f64 + 0.5) * texel as f64);
                f(988_000.0 + x, 6_234_000.0 - y)
            };
            let heights: Vec<f32> = (0..TILE * TILE).map(at).collect();
            let blob = lerc::encode_slice(512, 512, &heights, lerc::Precision::Lossless);
            write_whole(&tile.path(&linz.cache), &blob.expect("a tile"));
        }
    }

    fn bounds(west: f64, south: f64, east: f64, north: f64) -> Bounds {
        Bounds {
            min: Projected {
                east: west,
                north: south,
            },
            max: Projected { east, north },
        }
    }

    /// Two sheets side by side with LiDAR west of a line in the second, and contours 10 m above it
    /// up to a shore.
    #[test]
    fn mosaics_meet_and_do_not_depend_on_the_window() {
        const SEAM: f64 = 1_662_000.0;
        const SHORE: f64 = 1_664_000.0;
        let dir = TempDir::new("orr-linz");
        for set in [&LIDAR, &CONTOUR, &IMAGERY] {
            let mut list = String::new();
            for (name, cell) in [("BT27", [27, 25]), ("BT28", [28, 25])] {
                writeln!(list, "{name} edition 1").expect("a string");
                let path = dir
                    .0
                    .join(set.name)
                    .join(format!("{name}-edition/directories"));
                write_whole(&path, &file_start(set, cell));
            }
            write_whole(&dir.0.join(format!("{}.txt", set.name)), list.as_bytes());
        }
        let linz = Linz::open_in(dir.0.clone());
        // BT27's northwest corner is 1636000 east, 5334000 north.
        let ground = |e: f64, n: f64| ((e - 1_636_000.0) * 0.02 + (5_334_000.0 - n) * 0.05) as f32;
        let lidar = |e: f64, n: f64| if e < SEAM { ground(e, n) } else { NO_DATA };
        let contour = |e: f64, n: f64| {
            if e < SHORE {
                ground(e, n) + 10.0
            } else {
                NO_DATA
            }
        };
        let all = bounds(1_657_952.0, 5_320_016.0, 1_666_528.0, 5_324_976.0);
        for texel in [4, 8, 32] {
            publish(&linz, &linz.lidar, texel, all, lidar);
        }
        for texel in [8, 32] {
            publish(&linz, &linz.contour, texel, all, contour);
        }

        for texel in [4.0, 8.0, 32.0] {
            let window = bounds(1_659_968.0, 5_321_904.0, 1_664_512.0, 5_323_024.0);
            let whole = linz.elevation(window, texel);
            let columns = whole.size[0] as usize;
            for (i, &h) in whole.data.iter().enumerate() {
                let e = whole.min.east + ((i % columns) as f64 + 0.5) * texel;
                let north = whole.min.north + f64::from(whole.size[1]) * texel;
                let n = north - ((i / columns) as f64 + 0.5) * texel;
                if e > SHORE {
                    assert!(h.is_nan(), "{h} at {e} {n}");
                    continue;
                }
                let above = h - ground(e, n);
                let (low, high) = if e < SEAM {
                    (0.0, 0.0)
                } else if e < SEAM + 2.0 * texel {
                    (0.0, 1.0)
                } else if e > SEAM + 1024.0 && e < SHORE - 8.0 {
                    (10.0, 10.0)
                } else {
                    (0.0, 10.0)
                };
                assert!(
                    above > low - 0.3 && above < high + 0.3,
                    "{above} at {e} {n}"
                );
            }

            // A window that begins elsewhere gives the same bits.
            let inside = Bounds {
                min: Projected {
                    east: window.min.east + 40.0 * 32.0 + 3.0 * texel,
                    north: window.min.north + 5.0 * texel,
                },
                max: Projected {
                    east: window.max.east - 7.0 * texel,
                    north: window.max.north - 11.0 * texel,
                },
            };
            let part = linz.elevation(inside, texel);
            let left = columns - 7 - part.size[0] as usize;
            for (row, heights) in part.data.chunks_exact(part.size[0] as usize).enumerate() {
                let from = (row + 11) * columns + left;
                let same = &whole.data[from..from + heights.len()];
                assert!(
                    heights
                        .iter()
                        .zip(same)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }

    /// The highest point of the Inland Kaikoura Range and the end of the Kaikoura Peninsula.
    #[test]
    #[ignore = "reads the published files"]
    fn landmarks_are_where_they_should_be() {
        let linz = Linz::open();
        let peak = Projected::from_geodetic(-41.996, 173.663);
        let around = bounds(1_651_712.0, 5_347_344.0, 1_657_856.0, 5_353_488.0);
        let heights = linz.elevation(around, 16.0);
        let (i, height) = heights
            .data
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("heights");
        let [x, y] = [i % 384, i / 384].map(|n| (n as f64 + 0.5) * 16.0);
        let [east, north] = [around.min.east + x, around.max.north - y];
        assert!(
            (east - peak.east).hypot(north - peak.north) < 60.0,
            "{east} {north}"
        );
        assert!((2875.0..2890.0).contains(height), "{height}");

        let land = Projected::from_geodetic(-42.42, 173.70);
        let color = |east: f64| {
            let at = |v: f64, grid: f64| ((v - grid) / 40.0).floor() * 40.0 + grid;
            let min = Projected {
                east: at(east, GRID.east),
                north: at(land.north, GRID.north),
            };
            let max = Projected {
                east: min.east + 40.0,
                north: min.north + 40.0,
            };
            linz.imagery(Bounds { min, max }, 40.0).data[0]
        };
        let [r, g, b, a] = color(land.east);
        assert!(
            a == 255 && g > b && g > r,
            "the peninsula's grass is {r} {g} {b} {a}"
        );
        let [r, g, b, a] = color(land.east + 8000.0);
        assert!(a == 255 && b > g && g > r, "the sea is {r} {g} {b} {a}");
        assert_eq!(color(land.east + 40_000.0), [0; 4]);
    }
}
