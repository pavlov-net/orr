//! Which part levels a foliage model's cards keep, and at what error its cards stand in, as
//! NVIDIA's sample chooses them (`plant_lod_bake.cpp`: `LodSolver`, `runBackwardDpForPlant`,
//! `searchOptimalSmallWorldError`; vk_forest_ray_tracing, Apache 2.0): copies planted at a density
//! stand in rings about the camera, each ring taking the level its distance allows, and the
//! levels are those that make the estimated bytes of every copy in view least.
//!
//! The byte estimates are the sample's empirical figures for NVIDIA's cluster acceleration
//! structures and opacity micromaps (`forest_lod_config.h`), which orr builds too.

use super::motion::{Schedule, survivors};

/// Bytes per copy of a part in the scene's instance structures.
const ELEMENT_BYTES: f64 = 556.0;
/// Bytes per cluster in a cluster BLAS, and per cluster BLAS.
const CBLAS_CLUSTER_BYTES: f64 = 166.0;
const CBLAS_HEADER_BYTES: f64 = 1024.0;
/// Cluster bytes per triangle, without and with a micromap.
const CLAS_TRIANGLE_BYTES: f64 = 42.0;
const CLAS_CARD_BYTES: f64 = 62.0;
/// Triangles per cluster.
const TRIANGLES_PER_CLAS: f64 = 62.0;
/// Micromap bytes per shading fragment, and per micromap.
const FRAGMENT_BYTES: f64 = 4.0;
const MICROMAP_HEADER_BYTES: f64 = 28.0;
/// The most levels a copy steps through: its source, up to four part levels of its cards, and
/// the three-card proxy (`PLANT_LODS`).
pub(crate) const MAX_LEVELS: usize = 6;
/// Share of the planted density the byte estimate counts (`plantDensityFactor`).
const DENSITY_FACTOR: f64 = 0.33;
/// The radius that stands for an unbounded one.
const UNBOUNDED_RADIUS: f64 = 1.0e9;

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

    /// The geometric error that shows as much as motion `arc` lost
    /// (`motionErrorToGeometricError`): what simplifies the triangles of a level that loses it.
    pub(crate) fn motion_error(&self, arc: f64) -> f64 {
        arc * self.geometry / self.motion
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

/// The records of schedule `s` of a model with `parts` parts: the source, each part placed
/// alone; every joint that moves a part; then each merge; then the whole model frozen.
pub(crate) fn records(parts: u32, s: &Schedule) -> Vec<Record> {
    let mut out = vec![
        Record {
            arc: 0.0,
            merges: 0,
            elements: parts,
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

/// A part of the cards model: the joint that moves it and its triangles, cards and kept. A
/// part with no cards keeps every triangle, simplified by the motion a level loses: `left`
/// holds, per record, its triangles at that record's [`Budgets::motion_error`].
#[derive(Clone, Debug)]
pub(crate) struct PartTriangles {
    pub(crate) joint: u16,
    pub(crate) cards: u32,
    pub(crate) kept: u32,
    pub(crate) left: Vec<u32>,
}

impl PartTriangles {
    /// Its kept triangles at record `k`.
    fn kept_at(&self, k: usize) -> u32 {
        if self.cards == 0 {
            self.left[k]
        } else {
            self.kept
        }
    }
}

/// The cards model at one error: its parts' triangles, its micromaps' shading fragments, and its
/// error and that of its three-card proxy.
pub(crate) struct Cards {
    pub(crate) parts: Vec<PartTriangles>,
    /// Cards with a micromap of their own: copies of a source share their source's.
    pub(crate) micromaps: f64,
    pub(crate) fragments: f64,
    pub(crate) error: f64,
    pub(crate) proxy_error: f64,
}

/// Bytes a level at a record holds: its clusters, its micromaps and its cluster BLAS, one per
/// joint that moves a part.
#[derive(Copy, Clone, Debug, Default)]
struct Sizes {
    clusters: f64,
    micromaps: f64,
    cblas: f64,
}

#[derive(Copy, Clone, Debug)]
struct Entry {
    memory: f64,
    instances: f64,
    cblas: f64,
    clusters: f64,
    micromaps: f64,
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
/// Parts without cards count their triangles at the record, as the sample's cost model does.
fn sizes(parents: &[u16], schedule: &Schedule, records: &[Record], cards: &Cards) -> Vec<Sizes> {
    let card_count: f64 = cards.parts.iter().map(|p| f64::from(p.cards)).sum();
    let micromaps = cards.micromaps * MICROMAP_HEADER_BYTES + cards.fragments * FRAGMENT_BYTES;
    records
        .iter()
        .enumerate()
        .map(|(k, r)| {
            if k == 0 {
                return Sizes::default();
            }
            let kept: f64 = cards.parts.iter().map(|p| f64::from(p.kept_at(k))).sum();
            let clusters = card_count * CLAS_CARD_BYTES + kept * CLAS_TRIANGLE_BYTES;
            let survivor = survivors(parents, schedule, r.merges);
            let mut triangles = vec![0u64; parents.len()];
            for p in &cards.parts {
                triangles[usize::from(survivor[usize::from(p.joint)])] +=
                    u64::from(p.cards + p.kept_at(k));
            }
            let cblas = triangles
                .iter()
                .filter(|&&t| t > 0)
                .map(|&t| {
                    (t as f64 / TRIANGLES_PER_CLAS).ceil() * CBLAS_CLUSTER_BYTES
                        + CBLAS_HEADER_BYTES
                })
                .sum();
            Sizes {
                clusters,
                micromaps,
                cblas,
            }
        })
        .collect()
}

/// The levels that make the bytes of copies planted `density` per square meter least, the
/// cards standing in from the distance their error allows and the proxy from where both its
/// error and the last merge's arc do. The whole model frozen, the last record, is no level: it
/// only says where copies stop swaying.
pub(crate) fn solve(
    parents: &[u16],
    schedule: &Schedule,
    records: &[Record],
    cards: &Cards,
    density: f64,
    budgets: &Budgets,
) -> Plan {
    let density = density * DENSITY_FACTOR;
    let n = records.len() - 1;
    let records = &records[..n];
    let sizes = sizes(parents, schedule, records, cards);
    let geometry_start = budgets.geometry_distance(cards.error);
    let final_end = budgets
        .geometry_distance(cards.proxy_error)
        .max(budgets.motion_distance(records[n - 1].arc));
    let ring = |k: usize| disc(budgets.motion_distance(records[k].arc).max(geometry_start));
    let hero = disc(budgets.motion_distance(records[0].arc));
    let last = disc(final_end.max(geometry_start));
    let empty = Entry {
        memory: f64::MAX,
        instances: f64::MAX,
        cblas: f64::MAX,
        clusters: f64::MAX,
        micromaps: f64::MAX,
        next: usize::MAX,
    };
    let mut dp = vec![[empty; MAX_LEVELS - 1]; n];
    for k in (0..n).rev() {
        let size = sizes[k];
        let inner = if k == 0 { hero } else { ring(k) };
        let elements = f64::from(records[k].elements);
        for left in 0..MAX_LEVELS - 1 {
            let mut best = empty;
            if left == 0 {
                let instances = (last - inner).max(0.0) * density * elements * ELEMENT_BYTES;
                best = Entry {
                    memory: instances + size.cblas + size.clusters + size.micromaps,
                    instances,
                    cblas: size.cblas,
                    clusters: size.clusters,
                    micromaps: size.micromaps,
                    next: usize::MAX,
                };
            } else {
                for l in k + 1..n {
                    let after = dp[l][left - 1];
                    if after.memory == f64::MAX {
                        continue;
                    }
                    let instances = after.instances
                        + (ring(l) - inner).max(0.0) * density * elements * ELEMENT_BYTES;
                    // Every level reuses the clusters; each pays for its own cluster BLAS.
                    let (cblas, clusters, micromaps) = if k > 0 {
                        let next = sizes[l];
                        let left = left as f64;
                        (
                            after.cblas + ((left + 1.0) * size.cblas - left * next.cblas),
                            after.clusters + (size.clusters - next.clusters),
                            after.micromaps + (size.micromaps - next.micromaps),
                        )
                    } else {
                        (
                            after.cblas + size.cblas,
                            after.clusters + size.clusters,
                            after.micromaps + size.micromaps,
                        )
                    };
                    let memory = instances + cblas + clusters + micromaps;
                    if memory < best.memory {
                        best = Entry {
                            memory,
                            instances,
                            cblas,
                            clusters,
                            micromaps,
                            next: l,
                        };
                    }
                }
            }
            dp[k][left] = best;
        }
    }
    let levels = (0..MAX_LEVELS - 1)
        .min_by(|&a, &b| dp[0][a].memory.total_cmp(&dp[0][b].memory).then(a.cmp(&b)))
        .expect("levels");
    let mut chosen = Vec::new();
    let mut r = 0;
    for left in (0..=levels).rev() {
        chosen.push(r);
        r = dp[r][left].next;
    }
    chosen.push(n - 1);
    Plan {
        records: chosen,
        bytes: dp[0][levels].memory,
    }
}

/// The cards error whose levels come to the fewest bytes, by `bytes` of an error, between `hi`
/// (the coarsest the model can take) and errors down to where halving stops helping: halving
/// first, then six bisection steps, as the sample searches.
pub(crate) fn search(hi: f64, mut bytes: impl FnMut(f64) -> f64) -> f64 {
    let mut best = (f64::MAX, hi);
    let mut probe = |e: f64| {
        let b = bytes(e);
        let better = b < best.0;
        if better {
            best = (b, e);
        }
        better
    };
    let (mut hi, mut mid) = (hi, hi / 2.0);
    let mut lo = mid / 2.0;
    probe(hi);
    probe(mid);
    while probe(lo) {
        hi = mid;
        mid = lo;
        lo /= 2.0;
    }
    for _ in 0..6 {
        let left = (mid + lo) / 2.0;
        if probe(left) {
            hi = mid;
            mid = left;
        } else {
            let right = (mid + hi) / 2.0;
            if probe(right) {
                lo = mid;
                mid = right;
            } else {
                lo = left;
                hi = right;
            }
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foliage::motion::{Element, Rigidity, WIND_INFLUENCE, amplitudes, schedule};
    use orr_math::DVec3;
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
            .map(|j| Element::part(j as u16, pivots[j] - 0.4, pivots[j] + 0.4))
            .collect();
        let amp = amplitudes(&parents, Rigidity::default());
        let s = schedule(&parents, &pivots, &elements, &amp, WIND_INFLUENCE);
        let records = records(elements.len() as u32, &s);
        let cards = Cards {
            parts: (0..parents.len())
                .map(|j| PartTriangles {
                    joint: j as u16,
                    cards: 40,
                    kept: 10,
                    left: Vec::new(),
                })
                .collect(),
            micromaps: 40.0 * 17.0,
            fragments: 40.0 * 17.0 * 256.0,
            error: 0.05,
            proxy_error: 1.6,
        };
        let budgets = Budgets {
            view: View {
                height: 1080.0,
                fov: 60f64.to_radians(),
            },
            geometry: 1.0,
            motion: 4.5,
        };
        let sparse = solve(&parents, &s, &records, &cards, 0.0, &budgets);
        assert_eq!(sparse.records, [0, records.len() - 2]);
        let dense = solve(&parents, &s, &records, &cards, 0.05, &budgets);
        assert!(dense.records.len() > 2, "{:?}", dense.records);
        assert!(dense.records.is_sorted() && dense.records.len() <= MAX_LEVELS);
    }
}
