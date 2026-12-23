//! Depths of the sea floor from the GEBCO_2026 Grid, a public-domain grid of the whole planet's
//! heights every 15 arc seconds. The degrees a scene needs are read on demand through the
//! archive's OPeNDAP service and kept under `.tools/gebco/`. A product that shows them shows
//! [`ATTRIBUTION`].

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::linz::{agent, each, get, write_whole};

/// How GEBCO asks to be credited.
pub const ATTRIBUTION: &str = "\
    GEBCO Bathymetric Compilation Group 2026 (2026). The GEBCO_2026 Grid - a continuous terrain \
    model for oceans and land at 15 arc-second intervals. doi:10.5285/4f68d5c7-45eb-f999-e063-\
    7086abc036fa";

const URL: &str = "https://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2026/\
    ice_surface_elevation/netcdf/GEBCO_2026.nc.dods";

/// Requests that run at once: the service refuses many.
const CONNECTIONS: usize = 2;

/// Cells across a degree.
const CELLS: i64 = 240;
/// Bytes the service sends for a degree's square: a 16-bit integer takes four.
const DEGREE_BYTES: u64 = 4 * (CELLS * CELLS) as u64;

/// A cell's row north from the south pole and column east from 180° west.
type Cell = [i64; 2];

/// The cells whose middles surround a point, and their shares of it.
fn around([latitude, longitude]: [f64; 2]) -> [(Cell, f64); 4] {
    let [y, x] = [latitude + 90.0, longitude + 180.0].map(|d| d * CELLS as f64 - 0.5);
    let [row, column] = [y, x].map(|c| c.floor() as i64);
    let [v, u] = [y - y.floor(), x - x.floor()];
    let cell = |j: i64, i: i64| [row + j, (column + i).rem_euclid(360 * CELLS)];
    [
        (cell(0, 0), (1.0 - v) * (1.0 - u)),
        (cell(0, 1), (1.0 - v) * u),
        (cell(1, 0), v * (1.0 - u)),
        (cell(1, 1), v * u),
    ]
}

/// The square degree `cell` is in.
fn degree(cell: Cell) -> Cell {
    cell.map(|c| c / CELLS)
}

/// The square degrees around some points.
pub struct Gebco {
    degrees: HashMap<Cell, Vec<i16>>,
}

impl Gebco {
    /// Reads what [`Self::height`] needs at `points`, latitudes and longitudes in degrees.
    pub fn around(points: impl ParallelIterator<Item = [f64; 2]>) -> Self {
        let cache = Path::new(env!("CARGO_MANIFEST_DIR")).join("../.tools/gebco/2026");
        let degrees: BTreeSet<Cell> = points
            .fold(BTreeSet::new, |mut set, p| {
                set.extend(around(p).map(|(cell, _)| degree(cell)));
                set
            })
            .reduce(BTreeSet::new, |mut a, b| {
                a.extend(b);
                a
            });
        let path = |[row, column]: Cell| -> PathBuf { cache.join(format!("{row}-{column}.i16")) };
        let missing: Vec<Cell> = degrees
            .iter()
            .copied()
            .filter(|&d| !path(d).exists())
            .collect();
        if !missing.is_empty() {
            log::info!(
                "{} of {} square degrees of sea floor, {:.0} MB, to download",
                missing.len(),
                degrees.len(),
                (missing.len() as u64 * DEGREE_BYTES) as f64 / 1e6
            );
            let agent = agent();
            each(CONNECTIONS, &missing, |&d| {
                let [rows, columns] = d.map(|d| {
                    let first = d * CELLS;
                    format!("%5B{first}:1:{}%5D", first + CELLS - 1)
                });
                let url = format!("{URL}?elevation.elevation{rows}{columns}");
                let body = get(&url, || agent.get(&url))
                    .unwrap_or_else(|status| panic!("{url}: HTTP {status}"));
                write_whole(&path(d), &heights(&body));
            });
        }
        let degrees = degrees
            .into_iter()
            .map(|d| {
                let path = path(d);
                let file =
                    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                let heights = file
                    .as_chunks()
                    .0
                    .iter()
                    .map(|&b| i16::from_le_bytes(b))
                    .collect();
                (d, heights)
            })
            .collect();
        Self { degrees }
    }

    /// The height of the ground or the sea floor at one of the points this was read for, m from
    /// about mean sea level.
    pub fn height(&self, point: [f64; 2]) -> f64 {
        around(point)
            .into_iter()
            .map(|(cell, share)| {
                let [row, column] = cell.map(|c| c % CELLS);
                share * f64::from(self.degrees[&degree(cell)][(row * CELLS + column) as usize])
            })
            .sum()
    }
}

/// The heights in a DAP2 response, as little-endian 16-bit integers. After its text come their
/// count, twice, and the heights as big-endian 32-bit integers.
fn heights(body: &[u8]) -> Vec<u8> {
    const MARK: &[u8] = b"\nData:\n";
    let start = body
        .windows(MARK.len())
        .position(|w| w == MARK)
        .expect("a DAP2 response");
    let words = body[start + MARK.len()..].as_chunks().0;
    let count = (CELLS * CELLS) as u32;
    assert_eq!(words.len(), count as usize + 2, "a square degree");
    assert_eq!([words[0], words[1]].map(u32::from_be_bytes), [count; 2]);
    words[2..]
        .iter()
        .flat_map(|&w| {
            i16::try_from(i32::from_be_bytes(w))
                .expect("a 16-bit height")
                .to_le_bytes()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "downloads two square degrees"]
    fn landmarks_are_where_they_should_be() {
        // The Kaikōura Canyon's head, the Chatham Rise and Aoraki.
        let points = [[-42.55, 173.75], [-43.5, 178.5], [-43.595, 170.142]];
        let g = Gebco::around(points.into_par_iter());
        let [canyon, rise, peak] = points.map(|p| g.height(p));
        assert!((-1600.0..-500.0).contains(&canyon), "{canyon}");
        assert!((-600.0..-200.0).contains(&rise), "{rise}");
        assert!((3000.0..3760.0).contains(&peak), "{peak}");
    }
}
