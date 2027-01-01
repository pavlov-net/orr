//! Which instance pages the placements of every scene want each frame, and in what order.

use orr_math::DVec3;
use rustc_hash::FxHashMap;

use crate::mount::{Mounts, PageId};
use crate::residency::{Key, RequestSource};
use crate::scene::Scene;

/// The pages placed in any scene. While the instance page budget holds them all, each has a
/// standing request and only those on their way are asked for; otherwise all are asked for every
/// frame, nearest a focus first.
#[derive(Default)]
pub(crate) struct WantedPages {
    /// Each once, by rising id.
    pages: Vec<Wanted>,
    /// Those of a page one after another.
    places: Vec<Place>,
    /// What the records of `pages` take.
    bytes: u64,
    /// The pages have standing requests.
    standing: bool,
    /// Places in `pages` of those with a standing request that were not resident when last
    /// asked for.
    coming: Vec<u32>,
    /// A scene or a mount has gone since `pages` was made.
    pub(crate) stale: bool,
}

struct Wanted {
    page: PageId,
    key: Key,
    bytes: u64,
    /// Where its places in `WantedPages::places` start and end.
    places: [u32; 2],
}

/// One placement of a page.
struct Place {
    page: PageId,
    /// Its scene's place among the scenes.
    scene: u32,
    /// The center and radius of its copies, in world space; none where only the GPU knows where
    /// they are, which counts as at a focus.
    sphere: Option<(DVec3, f64)>,
}

impl WantedPages {
    /// Requests the records of every placed page and the windows of rows its clock needs for
    /// `frame`, as far as the instance page budget holds them; the others are left to leave
    /// after their hold.
    pub(crate) fn request(
        &mut self,
        scenes: &[Option<Scene>],
        mounts: &mut Mounts,
        cell_log2: u32,
        frame: u64,
    ) {
        let mut stale = std::mem::take(&mut self.stale);
        let mut foci: Vec<Vec<DVec3>> = Vec::with_capacity(scenes.len());
        let mut windows: FxHashMap<(PageId, u32), f64> = FxHashMap::default();
        for scene in scenes {
            let mut cpu = scene.as_ref().map(|s| s.cpu.lock().unwrap());
            let cpu = cpu.as_deref_mut();
            foci.push(cpu.as_ref().map_or_default(|cpu| {
                let foci = cpu.foci.iter();
                foci.map(|f| f.position).collect()
            }));
            let Some(cpu) = cpu else { continue };
            stale |= std::mem::take(&mut cpu.pages_changed);
            for m in &cpu.page_motions {
                let Some(p) = mounts.page(m.page) else {
                    continue;
                };
                for (window, rank) in m.windows(p.info.header.motion_window) {
                    let e = windows.entry((m.page, window)).or_insert(f64::INFINITY);
                    *e = e.min(rank);
                }
            }
        }
        if stale {
            self.gather(scenes, mounts, cell_log2, frame);
        }
        // What stands now comes before what lies ahead.
        let rows = windows.into_iter().map(|((page, window), rank)| {
            let bytes = mounts.window_bytes(page, window);
            (rank, page, Some(window), bytes)
        });
        let mut units: Vec<(f64, PageId, Option<u32>, u64)> = rows.collect();
        let budget = mounts.streaming.instance_page_budget();
        let fits = self.bytes + units.iter().map(|u| u.3).sum::<u64>() <= budget;
        if fits != self.standing {
            self.standing = fits;
            for p in &self.pages {
                mounts.streaming.stand(p.key, fits, frame);
            }
            self.coming = if fits {
                (0..self.pages.len() as u32).collect()
            } else {
                Vec::new()
            };
        }
        self.coming
            .retain(|&i| !mounts.streaming.unit_resident(self.pages[i as usize].key));
        let edge = f64::from(1u32 << cell_log2);
        let unit = |p: &Wanted| (self.distance(p, &foci) / edge, p.page, None, p.bytes);
        if fits {
            units.extend(self.coming.iter().map(|&i| unit(&self.pages[i as usize])));
        } else {
            units.extend(self.pages.iter().map(unit));
            units.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        }
        let mut bytes = 0;
        let mut over = 0;
        let source = RequestSource::InstancePages;
        for (at, page, window, size) in units {
            if bytes + size > budget {
                over += u32::from(window.is_none() || at == 0.0);
                continue;
            }
            bytes += size;
            match window {
                Some(w) => mounts.request_window(page, w, at as u32, source),
                None => mounts.request_page(page, at as u32, source),
            }
        }
        mounts.streaming.note_pages_over_budget(over);
    }

    /// How far in m the nearest place of `p` is from a focus of its scene, of which `foci` holds
    /// those of each.
    fn distance(&self, p: &Wanted, foci: &[Vec<DVec3>]) -> f64 {
        let [start, end] = p.places.map(|i| i as usize);
        let places = self.places[start..end].iter().map(|place| {
            let Some((center, radius)) = place.sphere else {
                return 0.0;
            };
            let foci = foci[place.scene as usize].iter();
            foci.map(|f| (f.distance(center) - radius).max(0.0))
                .reduce(f64::min)
                .unwrap_or(0.0)
        });
        places.fold(f64::INFINITY, f64::min)
    }

    /// Lists the pages placed now, and moves the standing requests to them.
    fn gather(
        &mut self,
        scenes: &[Option<Scene>],
        mounts: &mut Mounts,
        cell_log2: u32,
        frame: u64,
    ) {
        self.places.clear();
        for (i, scene) in scenes.iter().enumerate() {
            let Some(scene) = scene else { continue };
            let cpu = scene.cpu.lock().unwrap();
            let skinned = cpu.skinned_pages.iter().map(|p| (p.page, p.group));
            let placed = cpu.pages.iter().map(|p| (p.page, p.group)).chain(skinned);
            self.places.extend(placed.filter_map(|(page, group)| {
                let info = &mounts.page(page)?.info;
                // The sphere is the rest pose, and a page hung from a joint is where the GPU
                // puts it.
                let moves = !info.motion_times.is_empty()
                    || cpu.groups.get(group).is_some_and(|g| g.frame.is_some());
                Some(Place {
                    page,
                    scene: i as u32,
                    sphere: (!moves)
                        .then(|| mounts.page_sphere(page, cell_log2))
                        .flatten(),
                })
            }));
        }
        self.places.sort_by_key(|p| p.page);
        let mut first = 0;
        let pages = self.places.chunk_by(|a, b| a.page == b.page).map(|places| {
            let (page, start) = (places[0].page, first);
            first += places.len() as u32;
            Wanted {
                page,
                key: mounts.page_key(page).expect("a page of a mounted pack"),
                bytes: mounts.page_bytes(page),
                places: [start, first],
            }
        });
        let pages: Vec<Wanted> = pages.collect();
        let before = std::mem::replace(&mut self.pages, pages);
        self.bytes = self.pages.iter().map(|p| p.bytes).sum();
        if self.standing {
            let mut now = self.pages.iter().peekable();
            for p in before {
                while now.next_if(|n| n.page < p.page).is_some() {}
                if now.peek().is_none_or(|n| n.page != p.page) {
                    mounts.streaming.stand(p.key, false, frame);
                }
            }
            for p in &self.pages {
                mounts.streaming.stand(p.key, true, frame);
            }
            self.coming = (0..self.pages.len() as u32).collect();
        }
    }
}
