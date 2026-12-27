//! Which part levels a foliage model's cards keep, and the error its cards stand in at, as van
//! Antwerpen et al., "Real-time Path Tracing of Massive Dynamic Foliage" (HPG 2026) §7 chooses
//! them, by NVIDIA's code for the search and the levels (`plant_lod_bake.cpp`: `LodSolver`,
//! `runBackwardDpForPlant`, `searchOptimalSmallWorldError`; vk_forest_ray_tracing, Apache 2.0):
//! copies planted at a density stand in rings about the camera, each ring taking the level its
//! distance allows, and the levels are those that make the estimated bytes of every copy in view
//! least.

use orr_pack::mesh::MAX_MOTION_LEVELS;

use super::motion::Schedule;
use crate::par::prelude::*;

// The byte constants are fitted to orr's structures, as the paper fits its own: the device's
// build sizes of partitioned TLAS, CLAS, cluster BLAS and 2-state micromaps on NVIDIA's driver,
// and the resident page bytes of a cooked foliage model's cards model.

/// Bytes per copy of a part: its instance in the partitioned TLAS.
const ELEMENT_BYTES: f64 = 242.0;
/// Bytes per cluster besides its triangles: its CLAS's own and its page record.
const CLUSTER_BYTES: f64 = 540.0;
/// Bytes per kept triangle in its cluster: its share of the CLAS, and of the page's vertices and
/// triangles.
const KEPT_TRIANGLE_BYTES: f64 = 76.0;
/// Bytes per card triangle likewise, in a CLAS that takes micromaps, with three vertices of its
/// own.
const CARD_TRIANGLE_BYTES: f64 = 121.0;
/// Bytes per cluster in a cluster BLAS, and per cluster BLAS.
const CBLAS_CLUSTER_BYTES: f64 = 44.0;
const CBLAS_HEADER_BYTES: f64 = 1167.0;
/// Kept triangles per full cluster, on average: the cook's clusters fill short of their limit.
const KEPT_PER_CLUSTER: f64 = 80.0;
/// Card triangles per cluster, on average over a cards model: a joint's cards of one card set are
/// few.
const CARDS_PER_CLUSTER: f64 = 9.0;
/// Micromap bytes per shading fragment, on average: its opacity states in the page and in the
/// built micromap, its share of a record block, and its two records where it has them.
const FRAGMENT_BYTES: f64 = 6.34;
/// Micromap bytes per card besides its fragments: the built micromap's per-triangle bytes, the
/// page's micromap and card entries, and the cluster's micromap index.
const MICROMAP_HEADER_BYTES: f64 = 38.0;
/// The radius that stands for an unbounded one.
const UNBOUNDED_RADIUS: f64 = 1.0e9;

/// Bytes of a cluster and of its place in one level's cluster BLAS.
const PLACED_CLUSTER_BYTES: f64 = CLUSTER_BYTES + CBLAS_CLUSTER_BYTES;
/// Bytes of a kept triangle where a copy places it, with its share of a cluster of average fill
/// (`c₂` of the paper's `B_tri = c₂·n_t·n_i`): a chunk is priced before the clusters its
/// triangles fall in are known.
pub(crate) const KEPT_BYTES: f64 = KEPT_TRIANGLE_BYTES + PLACED_CLUSTER_BYTES / KEPT_PER_CLUSTER;
/// Bytes of a card triangle where a copy places it, likewise (`c₀` of the paper's
/// `B_omm = c₀·n_i + c₁·A·ρ`).
pub(crate) const CARD_BYTES: f64 = CARD_TRIANGLE_BYTES + PLACED_CLUSTER_BYTES / CARDS_PER_CLUSTER;

/// Bytes of the micromap of a card of `fragments` shading fragments, which every copy of the card
/// shares (the paper's `c₁·A·ρ`).
pub(crate) fn micromap_bytes(fragments: f64) -> f64 {
    MICROMAP_HEADER_BYTES + fragments * FRAGMENT_BYTES
}

/// What a pixel budget means: the reference view's height and vertical field of view.
#[derive(Copy, Clone, Debug)]
pub(crate) struct View {
    pub(crate) height: f64,
    pub(crate) fov: f64,
}

impl View {
    /// Distance per meter of error at which an error spans `pixels` (`getLodDistanceFactor`).
    pub(crate) fn factor(&self, pixels: f64) -> f64 {
        self.height / (2.0 * (self.fov / 2.0).tan() * pixels)
    }
}

/// The pixel budgets levels are chosen by.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Budgets {
    pub(crate) view: View,
    /// Geometric error.
    pub(crate) geometry: f64,
    /// Motion a merge loses.
    pub(crate) motion: f64,
}

impl Budgets {
    fn geometry_distance(&self, error: f64) -> f64 {
        error * self.view.factor(self.geometry)
    }

    fn motion_distance(&self, arc: f64) -> f64 {
        arc * self.view.factor(self.motion)
    }
}

/// One point of the merge schedule a level may start at: the motion lost so far and the parts
/// or joints copies place by then.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Record {
    pub(crate) arc: f64,
    /// Merges applied.
    pub(crate) merges: usize,
    pub(crate) elements: u32,
}

/// The records of schedule `s` of a model whose source traces `source` instances a copy: the
/// source; every joint that moves a part; then each merge; then the whole model frozen.
pub(crate) fn records(source: u32, s: &Schedule) -> Vec<Record> {
    let mut out = vec![
        Record {
            arc: 0.0,
            merges: 0,
            elements: source,
        },
        Record {
            arc: 0.0,
            merges: 0,
            elements: s.element_joints,
        },
    ];
    for (i, step) in s.steps.iter().enumerate() {
        out.push(Record {
            arc: step.arc,
            merges: i + 1,
            elements: step.element_joints,
        });
    }
    out.push(Record {
        arc: s.frozen_arc,
        merges: s.steps.len(),
        elements: 0,
    });
    out
}

/// Card triangles, kept triangles and the clusters that hold them.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct Triangles {
    pub(crate) cards: u64,
    pub(crate) kept: u64,
    pub(crate) clusters: u64,
}

impl Triangles {
    /// One joint's `kept` triangles and its cards, `cards` per card set, as the cook cuts them: a
    /// cluster holds cards of one set, at most `limit`.
    pub(crate) fn of(kept: u64, cards: impl IntoIterator<Item = u64>, limit: u64) -> Self {
        let mut out = Self {
            cards: 0,
            kept,
            clusters: (kept as f64 / KEPT_PER_CLUSTER).ceil() as u64,
        };
        for n in cards {
            out.cards += n;
            out.clusters += n.div_ceil(limit);
        }
        out
    }

    /// Their bytes but for cluster BLAS.
    fn bytes(&self) -> f64 {
        self.cards as f64 * CARD_TRIANGLE_BYTES
            + self.kept as f64 * KEPT_TRIANGLE_BYTES
            + self.clusters as f64 * CLUSTER_BYTES
    }

    /// Their bytes in a model of one part level, but for the cluster BLAS's headers.
    pub(crate) fn placed_bytes(&self) -> f64 {
        self.bytes() + self.clusters as f64 * CBLAS_CLUSTER_BYTES
    }
}

/// The cards model at one error: per joint the triangles it moves, which every part level shares,
/// its micromaps' bytes, those of cards that share one counted once, and the geometric error it
/// shows (0 where nothing simplified or carded).
pub(crate) struct Cards {
    pub(crate) joints: Vec<Triangles>,
    pub(crate) micromaps: f64,
    pub(crate) error: f64,
}

impl Cards {
    /// The bytes of its clusters.
    fn clusters(&self) -> f64 {
        self.joints.iter().map(Triangles::bytes).sum()
    }

    /// The bytes it holds whatever its levels.
    pub(crate) fn bytes(&self) -> f64 {
        self.clusters() + self.micromaps
    }
}

/// Bytes a level at a record holds: its clusters and its cluster BLAS, one per joint that moves a
/// part.
#[derive(Copy, Clone, Debug, Default)]
struct Sizes {
    clusters: f64,
    cblas: f64,
}

#[derive(Copy, Clone, Debug)]
struct Entry {
    memory: f64,
    instances: f64,
    cblas: f64,
    clusters: f64,
    next: usize,
}

/// The chosen levels: the records they start at (the source's first, the proxy's last, the last
/// merge's) and the bytes they come to.
#[derive(Clone, Debug)]
pub(crate) struct Plan {
    pub(crate) records: Vec<usize>,
    pub(crate) bytes: f64,
}

fn disc(radius: f64) -> f64 {
    let r = if radius.is_finite() {
        radius.max(0.0)
    } else {
        UNBOUNDED_RADIUS
    };
    r * r * std::f64::consts::PI
}

/// Per record, the bytes of a level of `cards` starting there, for a skeleton with `parents`.
fn sizes(parents: &[u16], schedule: &Schedule, records: &[Record], cards: &Cards) -> Vec<Sizes> {
    let clusters = cards.clusters();
    let mut placed: Vec<u64> = cards.joints.iter().map(|t| t.clusters).collect();
    placed.resize(parents.len(), 0);
    let total = placed.iter().sum::<u64>() as f64;
    // Each record goes on from the merges of the one before: the joints with clusters, those
    // merged, and the steps done.
    let mut occupied = placed.iter().filter(|&&n| n > 0).count();
    let mut merged = vec![false; parents.len()];
    let mut done = 0;
    records
        .iter()
        .enumerate()
        .map(|(k, r)| {
            if k == 0 {
                return Sizes::default();
            }
            for step in &schedule.steps[done..r.merges] {
                let j = usize::from(step.joint);
                merged[j] = true;
                let mut into = usize::from(parents[j]);
                while merged[into] {
                    into = usize::from(parents[into]);
                }
                let moved = std::mem::take(&mut placed[j]);
                if moved > 0 && placed[into] > 0 {
                    occupied -= 1;
                }
                placed[into] += moved;
            }
            done = r.merges;
            Sizes {
                clusters,
                cblas: total * CBLAS_CLUSTER_BYTES + occupied as f64 * CBLAS_HEADER_BYTES,
            }
        })
        .collect()
}

/// The levels that make the bytes of copies planted `density` per square meter least, the
/// cards standing in from the distance their error allows and the proxy from where both its
/// error, `proxy_error`, and the last merge's arc do. The whole model frozen, the last record, is
/// no level: it only says where copies stop swaying. The cards' micromaps count once whatever the
/// levels, as the sample adds its run's micromap arrays to its total outside its levels' cost. The
/// cards model takes at most [`MAX_MOTION_LEVELS`] part levels, and no more than the schedule has.
pub(crate) fn solve(
    parents: &[u16],
    schedule: &Schedule,
    records: &[Record],
    cards: &Cards,
    proxy_error: f64,
    density: f64,
    budgets: &Budgets,
) -> Plan {
    let n = records.len() - 1;
    // Per record, the levels that may follow it: the cards model's, then the proxy.
    let depth = MAX_MOTION_LEVELS.min(n - 1) + 1;
    let records = &records[..n];
    let sizes = sizes(parents, schedule, records, cards);
    let geometry_start = budgets.geometry_distance(cards.error);
    let final_end = budgets
        .geometry_distance(proxy_error)
        .max(budgets.motion_distance(records[n - 1].arc));
    let ring = |k: usize| disc(budgets.motion_distance(records[k].arc).max(geometry_start));
    let hero = disc(budgets.motion_distance(records[0].arc));
    let last = disc(final_end.max(geometry_start));
    let empty = Entry {
        memory: f64::MAX,
        instances: f64::MAX,
        cblas: f64::MAX,
        clusters: f64::MAX,
        next: usize::MAX,
    };
    let rings: Vec<f64> = (0..n).map(ring).collect();
    let inner = |k: usize| if k == 0 { hero } else { rings[k] };
    // The entry of a level that starts at record `k` and has `left` levels after it, from the
    // entries `after` of those with one fewer.
    let entry = |k: usize, left: usize, after: &[Entry]| {
        let (size, inner) = (sizes[k], inner(k));
        let elements = f64::from(records[k].elements);
        let mut best = empty;
        for l in k + 1..n {
            let after = after[l];
            if after.memory == f64::MAX {
                continue;
            }
            let instances =
                after.instances + (rings[l] - inner).max(0.0) * density * elements * ELEMENT_BYTES;
            // Every level reuses the clusters; each pays for its own cluster BLAS.
            let (cblas, clusters) = if k > 0 {
                let next = sizes[l];
                let left = left as f64;
                (
                    after.cblas + ((left + 1.0) * size.cblas - left * next.cblas),
                    after.clusters + (size.clusters - next.clusters),
                )
            } else {
                (after.cblas + size.cblas, after.clusters + size.clusters)
            };
            let memory = instances + cblas + clusters;
            if memory < best.memory {
                best = Entry {
                    memory,
                    instances,
                    cblas,
                    clusters,
                    next: l,
                };
            }
        }
        best
    };
    // Per count of levels left, per record.
    let mut dp: Vec<Vec<Entry>> = Vec::with_capacity(depth);
    dp.push(
        (0..n)
            .map(|k| {
                let size = sizes[k];
                let elements = f64::from(records[k].elements);
                let instances = (last - inner(k)).max(0.0) * density * elements * ELEMENT_BYTES;
                Entry {
                    memory: instances + size.cblas + size.clusters,
                    instances,
                    cblas: size.cblas,
                    clusters: size.clusters,
                    next: usize::MAX,
                }
            })
            .collect(),
    );
    for left in 1..depth {
        let after = &dp[left - 1];
        let level = (0..n)
            .into_par_iter()
            .map(|k| entry(k, left, after))
            .collect();
        dp.push(level);
    }
    let levels = (0..depth)
        .min_by(|&a, &b| dp[a][0].memory.total_cmp(&dp[b][0].memory).then(a.cmp(&b)))
        .expect("levels");
    let mut chosen = Vec::new();
    let mut r = 0;
    for left in (0..=levels).rev() {
        chosen.push(r);
        r = dp[left][r].next;
    }
    chosen.push(n - 1);
    Plan {
        records: chosen,
        bytes: dp[levels][0].memory + cards.micromaps,
    }
}

/// The error whose levels come to the fewest bytes, by `bytes` of an error, between `hi` (the
/// coarsest the model can take) and errors down to where halving stops helping: halving from
/// `hi` while it helps, then six bisection steps about the best error probed, as the sample
/// searches. Where half of `hi` is no better than `hi`, the bisection runs between them.
pub(crate) fn search(hi: f64, mut bytes: impl FnMut(f64) -> f64) -> f64 {
    let mut best = (bytes(hi), hi);
    let (mut lo, mut up) = (hi / 2.0, hi);
    let mid = (bytes(lo), lo);
    if mid.0 < best.0 {
        best = mid;
        lo /= 2.0;
        loop {
            let b = bytes(lo);
            if b >= best.0 {
                break;
            }
            up = best.1;
            best = (b, lo);
            lo /= 2.0;
        }
    }
    // The least lies between `lo` and `up`, about `best`.
    for _ in 0..6 {
        let left = (lo + best.1) / 2.0;
        let b = bytes(left);
        if b < best.0 {
            up = best.1;
            best = (b, left);
            continue;
        }
        lo = left;
        if best.1 < up {
            let right = (best.1 + up) / 2.0;
            let b = bytes(right);
            if b < best.0 {
                lo = best.1;
                best = (b, right);
            } else {
                up = right;
            }
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foliage::motion::{
        Element, Rigidity, WIND_INFLUENCE, amplitudes, schedule, survivors,
    };
    use orr_math::{DAffine3, DVec3};
    use orr_pack::skeleton::NO_PARENT;

    #[test]
    fn denser_planting_buys_part_levels() {
        // A trunk with eight branches, each with a twig, every joint moving a part.
        let mut parents = vec![NO_PARENT];
        let mut pivots = vec![DVec3::ZERO];
        for b in 0..8 {
            let angle = f64::from(b) * std::f64::consts::FRAC_PI_4;
            let dir = DVec3::new(angle.cos(), 0.0, angle.sin());
            parents.push(0);
            pivots.push(DVec3::new(0.0, 2.0 + f64::from(b) * 0.5, 0.0));
            parents.push(parents.len() as u16 - 1);
            pivots.push(pivots[pivots.len() - 1] + dir * 1.5);
        }
        let elements: Vec<Element> = (0..parents.len())
            .map(|j| {
                let (lo, hi) = (pivots[j] - 0.4, pivots[j] + 0.4);
                let mut e = Element {
                    joint: j as u16,
                    points: Vec::new(),
                    weights: vec![1.0; 8],
                    lo,
                    hi,
                    placement: DAffine3::IDENTITY,
                };
                e.points = e.corners().collect();
                e
            })
            .collect();
        let amp = amplitudes(&parents, Rigidity::default());
        let s = schedule(&parents, &pivots, &elements, &amp, WIND_INFLUENCE);
        let records = records(elements.len() as u32, &s);
        let cards = Cards {
            joints: vec![Triangles::of(10, [40], 85); parents.len()],
            micromaps: 40.0 * 17.0 * micromap_bytes(256.0),
            error: 0.05,
        };
        let budgets = Budgets {
            view: View {
                height: 1080.0,
                fov: 60f64.to_radians(),
            },
            geometry: 1.0,
            motion: 4.5,
        };
        for (size, r) in sizes(&parents, &s, &records, &cards)
            .iter()
            .zip(&records)
            .skip(1)
        {
            let mut placed = vec![0; parents.len()];
            for (t, joint) in cards.joints.iter().zip(survivors(&parents, &s, r.merges)) {
                placed[usize::from(joint)] += t.clusters;
            }
            let cblas = |&n: &u64| n as f64 * CBLAS_CLUSTER_BYTES + CBLAS_HEADER_BYTES;
            assert_eq!(
                size.cblas,
                placed.iter().filter(|&&n| n > 0).map(cblas).sum::<f64>()
            );
        }
        let sparse = solve(&parents, &s, &records, &cards, 1.6, 0.0, &budgets);
        assert_eq!(sparse.records, [0, records.len() - 2]);
        let dense = solve(&parents, &s, &records, &cards, 1.6, 0.05, &budgets);
        assert!(dense.records.len() > 2, "{:?}", dense.records);
        assert!(dense.records.is_sorted());
    }
}
