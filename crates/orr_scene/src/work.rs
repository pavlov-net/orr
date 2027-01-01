//! What a scene's content and its views ask of the per-frame work lists: the floors of their
//! capacities ([`crate::capacity::Capacity`]).
//!
//! The content gives each list a bound, the most its copies can ask of it in a frame, summed
//! over the scene's copies from what their models' meshes hold. Where the bound is under what
//! the views are estimated to ask, the list holds the bound and drops nothing. Past it the
//! list holds the estimate at least and follows what the frames want.
//!
//! The estimate takes a cluster to cover the area of the error it is drawn at, a square of the
//! detail target's pixels: more clusters than that cannot each show in a visibility buffer. A
//! view's visible clusters take its extent's pixels. The traversal chooses a scene's cuts
//! around its foci whatever the views face, so the scene's lists take the pixels of the whole
//! sphere of directions around each focus at its detail, each list the share of its bound that
//! the clusters estimated are of the clusters the content holds. The raster's queues and candidate
//! cut take beside it what every copy asks however coarse it draws, which no detail takes away:
//! its hierarchy's roots and an item of candidates. The ray-tracing cuts' queues take the roots
//! of every copy that can gather one likewise.

use std::f64::consts::PI;

/// The most a copy of a model asks of its scene's work lists in a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CopyWork {
    /// Hierarchy nodes one pass of the raster's traversal visits for it.
    pub(crate) nodes: u32,
    /// Raster candidate items, and the clusters in them.
    pub(crate) items: u32,
    pub(crate) clusters: u32,
    /// The CLAS and the BLAS builds of the ray-tracing cut it gathers, and the nodes a pass of its
    /// traversal and the first of them visit.
    pub(crate) rt_clusters: u32,
    pub(crate) rt_blas: u32,
    pub(crate) rt_nodes: u32,
    pub(crate) rt_first_nodes: u32,
    /// The nodes its first pass visits and the items it writes however coarse it draws.
    pub(crate) first_nodes: u32,
    pub(crate) first_items: u32,
}

impl CopyWork {
    /// The most of each that `self` or `other` asks.
    pub(crate) fn or(self, other: Self) -> Self {
        Self {
            nodes: self.nodes.max(other.nodes),
            items: self.items.max(other.items),
            clusters: self.clusters.max(other.clusters),
            rt_clusters: self.rt_clusters.max(other.rt_clusters),
            rt_blas: self.rt_blas.max(other.rt_blas),
            rt_nodes: self.rt_nodes.max(other.rt_nodes),
            rt_first_nodes: self.rt_first_nodes.max(other.rt_first_nodes),
            first_nodes: self.first_nodes.max(other.first_nodes),
            first_items: self.first_items.max(other.first_items),
        }
    }

    /// What a copy that shows two steps of its chain at once asks of the raster's lists: the
    /// most of each over any two of `steps`, the model's own first. Only its own step gathers
    /// a ray-tracing cut, and at its coarsest it shows the step that asks least.
    pub(crate) fn fading(steps: &[Self]) -> Self {
        let two = |f: fn(&Self) -> u32| {
            let (mut most, mut next) = (0u32, 0u32);
            for v in steps.iter().map(f) {
                if v > most {
                    (most, next) = (v, most);
                } else {
                    next = next.max(v);
                }
            }
            most.saturating_add(next)
        };
        Self {
            nodes: two(|w| w.nodes),
            items: two(|w| w.items),
            clusters: two(|w| w.clusters),
            first_nodes: steps.iter().map(|w| w.first_nodes).min().unwrap_or(0),
            first_items: steps.iter().map(|w| w.first_items).min().unwrap_or(0),
            ..steps[0]
        }
    }
}

/// The most a scene's copies ask of its work lists in a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Work {
    pub(crate) nodes: u64,
    pub(crate) items: u64,
    pub(crate) clusters: u64,
    pub(crate) rt_clusters: u64,
    pub(crate) rt_blas: u64,
    pub(crate) rt_nodes: u64,
    pub(crate) rt_first_nodes: u64,
    /// Copies that gather a ray-tracing cut.
    pub(crate) rt_copies: u64,
    pub(crate) first_nodes: u64,
    pub(crate) first_items: u64,
    /// Copies of a model whose mesh, or a step of whose chain, has a caster section: the
    /// scene's caustics start photons from them.
    pub(crate) caster_copies: u64,
    /// Those of them with a caster section of the opaque class.
    pub(crate) opaque_caster_copies: u64,
    /// Copies that can hold runs: they take the zone tree's partitions.
    pub(crate) run_copies: u64,
}

impl Work {
    /// What one copy asks that asks `w` of the lists.
    pub(crate) fn of_copy(w: CopyWork) -> Self {
        Self {
            nodes: w.nodes.into(),
            items: w.items.into(),
            clusters: w.clusters.into(),
            rt_clusters: w.rt_clusters.into(),
            rt_blas: w.rt_blas.into(),
            rt_nodes: w.rt_nodes.into(),
            rt_first_nodes: w.rt_first_nodes.into(),
            rt_copies: u64::from(w.rt_blas > 0),
            first_nodes: w.first_nodes.into(),
            first_items: w.first_items.into(),
            ..Self::default()
        }
    }

    /// Counts `copies` more that ask `each`.
    pub(crate) fn add(&mut self, each: &Self, copies: u32) {
        let n = u64::from(copies);
        *self = self.with(each, |sum, w| sum + n * w);
    }

    /// Takes back `copies` of those counted that ask `each`.
    pub(crate) fn remove(&mut self, each: &Self, copies: u32) {
        let n = u64::from(copies);
        *self = self.with(each, |sum, w| sum - n * w);
    }

    fn with(&self, other: &Self, f: impl Fn(u64, u64) -> u64) -> Self {
        Self {
            nodes: f(self.nodes, other.nodes),
            items: f(self.items, other.items),
            clusters: f(self.clusters, other.clusters),
            rt_clusters: f(self.rt_clusters, other.rt_clusters),
            rt_blas: f(self.rt_blas, other.rt_blas),
            rt_nodes: f(self.rt_nodes, other.rt_nodes),
            rt_first_nodes: f(self.rt_first_nodes, other.rt_first_nodes),
            rt_copies: f(self.rt_copies, other.rt_copies),
            first_nodes: f(self.first_nodes, other.first_nodes),
            first_items: f(self.first_items, other.first_items),
            caster_copies: f(self.caster_copies, other.caster_copies),
            opaque_caster_copies: f(self.opaque_caster_copies, other.opaque_caster_copies),
            run_copies: f(self.run_copies, other.run_copies),
        }
    }
}

/// What the estimates read of a scene's detail.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DetailTarget {
    /// The scene's detail: the pixels of the sphere of directions around each focus at its
    /// render pixels per radian, summed over the focus set.
    pub(crate) sphere_pixels: f64,
    /// The largest errors drawn and traced, in pixels.
    pub(crate) raster_pixels: f32,
    pub(crate) rt_pixels: f32,
    /// Copies of a smaller projected radius gather no cut; 0 for none.
    pub(crate) merge_pixels: f32,
    /// [`crate::Budgets::rt_cut_pixels`].
    pub(crate) rt_cut_pixels: f32,
}

/// The floors of a scene's work lists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Floors {
    pub(crate) raster_queue: u32,
    pub(crate) candidates: u32,
    pub(crate) rt_queue: u32,
    pub(crate) rt_clas: u32,
    pub(crate) rt_blas: u32,
    pub(crate) rt_keys: u32,
}

/// `bound`, or `estimate` where that is less.
fn least(bound: u64, estimate: f64) -> u32 {
    let bound = u32::try_from(bound).unwrap_or(u32::MAX);
    if estimate >= f64::from(bound) {
        bound
    } else {
        estimate.ceil() as u32
    }
}

/// `pixels` in clusters drawn at an error of `error` pixels.
fn clusters_of(pixels: f64, error: f32) -> f64 {
    pixels / (f64::from(error) * f64::from(error))
}

impl DetailTarget {
    /// [`Self::sphere_pixels`] of foci at these pixels per radian.
    pub(crate) fn spheres(pixels_per_radian: impl IntoIterator<Item = f32>) -> f64 {
        pixels_per_radian
            .into_iter()
            .map(|ppr| 4.0 * PI * f64::from(ppr) * f64::from(ppr))
            .sum()
    }

    /// The floors of the lists of a scene whose copies ask `work` at most.
    pub(crate) fn floors(&self, work: &Work) -> Floors {
        let sphere = self.sphere_pixels;
        // The share of `bound` that the clusters a cut is estimated to draw at an error of `error`
        // pixels are of the `held` the content holds, beside what its copies ask at their
        // coarsest.
        let share = |bound: u64, first: u64, held: u64, error: f32| {
            let clusters = clusters_of(sphere, error);
            if clusters >= held as f64 {
                u32::try_from(bound).unwrap_or(u32::MAX)
            } else {
                let estimate = bound as f64 * clusters / held as f64;
                least(bound, estimate + first as f64)
            }
        };
        let raster = |bound, first| share(bound, first, work.clusters, self.raster_pixels);
        // Copies that gather are at least `merge_pixels` in radius, so about this many tile
        // the sphere.
        let gathering = if self.merge_pixels > 0.0 {
            let m = f64::from(self.merge_pixels);
            sphere / (PI * m * m)
        } else {
            f64::INFINITY
        };
        let rt = clusters_of(sphere, self.rt_pixels) / f64::from(self.rt_cut_pixels);
        Floors {
            raster_queue: raster(work.nodes, work.first_nodes),
            candidates: raster(work.items, work.first_items),
            rt_queue: share(
                work.rt_nodes,
                work.rt_first_nodes,
                work.rt_clusters,
                self.rt_pixels,
            ),
            rt_clas: least(work.rt_clusters, rt),
            rt_blas: least(work.rt_blas, gathering),
            rt_keys: least(work.rt_copies, gathering),
        }
    }

    /// The floor of the visible clusters of a view of `pixels` render pixels over a scene
    /// whose copies ask `work` at most and whose producers emit `produced` clusters at most.
    pub(crate) fn visible(&self, work: &Work, produced: u64, pixels: u64) -> u32 {
        least(
            work.clusters + produced,
            clusters_of(pixels as f64, self.raster_pixels),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target() -> DetailTarget {
        DetailTarget {
            sphere_pixels: DetailTarget::spheres([100.0]),
            raster_pixels: 1.0,
            rt_pixels: 2.0,
            merge_pixels: 50.0,
            rt_cut_pixels: 10.0,
        }
    }

    #[test]
    fn lists_hold_their_bound_under_the_estimate_and_its_share_past_it() {
        let d = target();
        // 4 pi 100^2 pixels of sphere.
        let sphere = 125_663.7f64;
        let mut small = Work::default();
        small.add(
            &Work::of_copy(CopyWork {
                nodes: 7,
                items: 3,
                clusters: 40,
                rt_clusters: 40,
                rt_blas: 1,
                rt_nodes: 6,
                rt_first_nodes: 2,
                first_nodes: 2,
                first_items: 1,
            }),
            5,
        );
        let f = d.floors(&small);
        assert_eq!(
            f,
            Floors {
                raster_queue: 35,
                candidates: 15,
                rt_queue: 30,
                rt_clas: 200,
                rt_blas: 5,
                rt_keys: 5
            },
            "a scene under every estimate holds what its content asks"
        );
        assert_eq!(d.visible(&small, 9, 1 << 20), 209);
        assert_eq!(d.visible(&small, 9, 100), 100, "a pixel a cluster");

        let mut large = Work::default();
        large.add(
            &Work::of_copy(CopyWork {
                nodes: 1000,
                items: 500,
                clusters: 4000,
                rt_clusters: 4000,
                rt_blas: 3,
                rt_nodes: 1000,
                rt_first_nodes: 2,
                first_nodes: 2,
                first_items: 1,
            }),
            1000,
        );
        let f = d.floors(&large);
        let share = sphere / 4.0e6;
        assert_eq!(
            f.raster_queue,
            (1.0e6 * share).ceil() as u32 + 2000,
            "the estimate's share and every copy's roots"
        );
        assert_eq!(
            f.rt_queue,
            (1.0e6 * share / 4.0).ceil() as u32 + 2000,
            "the share at the traced error and every copy's roots"
        );
        assert_eq!(f.candidates, (0.5e6 * share).ceil() as u32 + 1000);

        // Copies of more clusters than the sphere has pixels still each ask their roots.
        let mut many = Work::default();
        many.add(
            &Work::of_copy(CopyWork {
                nodes: 9,
                items: 4,
                clusters: 64,
                rt_clusters: 64,
                rt_blas: 1,
                rt_nodes: 9,
                rt_first_nodes: 1,
                first_nodes: 1,
                first_items: 1,
            }),
            2_000_000,
        );
        let f = d.floors(&many);
        assert!(f.raster_queue >= 2_000_000 && f.raster_queue < 2_100_000);
        assert!(f.rt_queue >= 2_000_000 && f.rt_queue < 2_100_000);
        assert!(f.candidates >= 2_000_000 && f.candidates < 2_100_000);
        assert_eq!(
            f.rt_clas,
            (sphere / 4.0 / 10.0).ceil() as u32,
            "the sphere's pixels at the traced error, a CLAS to the setting's pixels"
        );
        assert_eq!((f.rt_blas, f.rt_keys), (16, 16), "4 (100 / 50)^2 copies");
        let whole = DetailTarget {
            merge_pixels: 0.0,
            ..d
        };
        let f = whole.floors(&large);
        assert_eq!((f.rt_blas, f.rt_keys), (3000, 1000), "every copy gathers");
    }

    #[test]
    fn a_fading_copy_asks_its_two_largest_steps_of_the_raster() {
        let step = |n| CopyWork {
            nodes: n,
            items: 2 * n,
            clusters: 3 * n,
            rt_clusters: 3 * n,
            rt_blas: 1,
            rt_nodes: n,
            rt_first_nodes: n,
            first_nodes: n,
            first_items: 1,
        };
        let w = CopyWork::fading(&[step(4), step(9), step(9), step(1)]);
        assert_eq!((w.first_nodes, w.first_items), (1, 1), "its coarsest step");
        assert_eq!((w.nodes, w.items, w.clusters), (18, 36, 54));
        assert_eq!(
            (w.rt_clusters, w.rt_blas, w.rt_nodes, w.rt_first_nodes),
            (12, 1, 4, 4),
            "only its own step gathers"
        );
        assert_eq!(CopyWork::fading(&[step(4)]), step(4));
    }
}
