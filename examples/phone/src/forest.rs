//! The `forest` example's forest: one wind-rigged tree with its cards and proxy, planted as
//! copies on cooked instance pages. The pages come in packs of their own, which mount from the
//! forest's middle outward until as many trees stand as the app asks for.

use std::path::PathBuf;

use orr::gpu::GpuPtr;
use orr::math::{DVec3, Vec2, Vec3};
use orr::output::ViewOutput;
use orr::pack::instance::InstancePageInfo;
use orr::pack::names::{Derived, ModelName};
use orr::pack::{Archive, AssetId, Class};
use orr::scene::{
    GroupKind, GroupWriter, InstanceFlags, InstancePageRef, InstanceRange, LoadState, ModelId,
    MountId, PackSource, PageId, PixelSwitch, Pose, SceneDesc, Swaying, TransformGroupDesc,
    TransformGroupId, Wind,
};
use orr::{Renderer, SceneWriter};
use orr_atmosphere::Atmosphere;
use orr_atmosphere::presets::solar_disc;

use crate::view::Place;
use crate::{device, sponza};

// As the `forest` example has them.
/// The folder of the packs: the tree's and the ground's, then the pages', by name in the order they
/// mount.
const FOLDER: &str = "forest";
const PACK: &str = "forest/Forest.orr";
const TREE: &str = "tree";
const GROUND: &str = "ground";
const SOIL: Vec3 = Vec3::new(0.32, 0.28, 0.22);
const SUN: Vec3 = Vec3::new(-0.453_413_4, 0.654_930_5, 0.604_551_3);
/// m of a world cell's edge.
const CELL: f64 = 256.0;
/// m from the middle within which pages take poses.
const SWAY_RADIUS: f64 = 400.0;
/// m/s along x and z.
const WIND: Vec2 = Vec2::new(9.0, 4.5);
/// m: past every tree of the pack.
const RANGE: f32 = 1.0e5;

/// The forest's place.
pub(crate) fn place() -> Place {
    let eye = DVec3::new(0.0, 1.7, 3.0);
    Place {
        pack: PACK,
        eye,
        at: eye + DVec3::new(10.0, 0.3, 2.0),
        fov_y: 0.8,
        atmosphere: Atmosphere {
            ground_albedo: orr_color::rec709_to_rec2020(SOIL).as_vec3(),
            ..Atmosphere::earth(DVec3::ZERO, Vec3::Y)
        },
        sun: solar_disc(SUN),
        scene: SceneDesc::default(),
        output: ViewOutput::default(),
    }
}

struct Page {
    id: AssetId,
    /// Where its copies' pose blocks start, for a page that sways.
    pose: Option<u32>,
}

/// A pack of pages.
struct Part {
    path: PathBuf,
    pages: Vec<Page>,
    trees: u32,
    mount: Option<MountId>,
    /// Its pages in the renderer, once it has mounted.
    ids: Vec<PageId>,
    /// Its pages' copies, while they are planted.
    planted: Vec<InstanceRange>,
}

pub(crate) struct Forest {
    tree: ModelId,
    ground: ModelId,
    parts: Vec<Part>,
    /// The parts to have planted: the first of [`Self::parts`].
    wanted: usize,
    /// Transforms in a copy's pose block.
    block: u32,
    /// Copies of every page that sways, and their pose blocks once the scene holds them.
    swaying: u32,
    poses: Option<TransformGroupId>,
}

/// The pages of `path` and the trees on them. `swaying` counts the copies of the pages that sway.
fn read(path: PathBuf, swaying: &mut u32) -> Part {
    let failed = |e: &dyn std::fmt::Display| -> ! { panic!("{}: {e}", path.display()) };
    let archive = Archive::open(&path).unwrap_or_else(|e| failed(&e));
    let mut trees = 0;
    let mut pages = Vec::new();
    for e in archive.entries() {
        if e.class != Class::InstancePage as u16 {
            continue;
        }
        let blob = &archive.blobs(e)[0];
        let mut bytes = vec![0; blob.raw_len as usize];
        archive
            .read(blob, &mut bytes)
            .unwrap_or_else(|e| failed(&e));
        let info = InstancePageInfo::parse(&bytes).unwrap_or_else(|e| failed(&e));
        let header = info.header;
        let copies = u32::from(header.record_count);
        // The last record of a page that has an aggregate is the aggregate.
        trees += copies - u32::from(header.aggregate_start > 0.0);
        let [x, z] = [header.cell[0], header.cell[2]].map(|c| (f64::from(c) + 0.5) * CELL);
        let sways = x.hypot(z) <= SWAY_RADIUS + CELL * std::f64::consts::FRAC_1_SQRT_2;
        let pose = sways.then_some(*swaying);
        *swaying += if sways { copies } else { 0 };
        pages.push(Page { id: e.id, pose });
    }
    Part {
        path,
        pages,
        trees,
        mount: None,
        ids: Vec::new(),
        planted: Vec::new(),
    }
}

impl Forest {
    /// The forest whose tree is in `mount`, with none planted.
    pub(crate) fn new(renderer: &mut Renderer, mount: MountId) -> Self {
        let model = |r: &Renderer, name: &str| {
            r.model(mount, AssetId::from_name(name))
                .unwrap_or_else(|e| panic!("model {name}: {e}"))
        };
        let tree = model(renderer, &ModelName::WHOLE.entry(TREE));
        let [cards, proxy] = [Derived::Cards, Derived::Proxy]
            .map(|d| model(renderer, &ModelName::WHOLE.with(d).entry(TREE)));
        renderer
            .set_pixel_chain(tree, &[cards, proxy], PixelSwitch::default())
            .expect("pixel chain");
        let block = |m| renderer.pose_block(m).expect("pose block");

        let folder = device::resources().join(FOLDER);
        let listed = std::fs::read_dir(&folder).unwrap_or_else(|e| panic!("{FOLDER}: {e}"));
        let mut paths: Vec<PathBuf> = listed
            .map(|e| e.expect("a folder's entry").path())
            .filter(|p| p.extension().is_some_and(|e| e == "orr") && !p.ends_with(PACK))
            .collect();
        paths.sort();
        assert!(!paths.is_empty(), "{FOLDER} has no packs of pages");
        let mut swaying = 0;
        let parts = paths.into_iter().map(|p| read(p, &mut swaying)).collect();
        Self {
            tree,
            ground: model(renderer, GROUND),
            parts,
            wanted: 0,
            block: block(tree).max(block(cards)),
            swaying,
            poses: None,
        }
    }

    /// Lays the ground, holds the pose blocks and sets the wind.
    pub(crate) fn lay(&mut self, w: &mut SceneWriter<'_>) -> Result<(), orr::Error> {
        sponza::stand(w, self.ground, RANGE)?;
        self.poses = Some(w.create_transform_group(&TransformGroupDesc {
            count: self.swaying * self.block,
            writer: GroupWriter::Gpu,
            kind: GroupKind::Poses,
            anchor: DVec3::ZERO,
        })?);
        w.set_wind(&Wind {
            velocity: WIND,
            ..Wind::default()
        });
        Ok(())
    }

    /// The parts that hold `trees` at most, but one where there are to be any.
    fn parts_for(&self, trees: u32) -> usize {
        let mut held = 0;
        let fit = self.parts.iter().take_while(|p| {
            held += p.trees;
            held <= trees
        });
        fit.count().max(usize::from(trees > 0))
    }

    fn trees_on(&self, parts: usize) -> u32 {
        self.parts[..parts].iter().map(|p| p.trees).sum()
    }

    /// Asks for about `trees` and returns how many that makes.
    pub(crate) fn want(&mut self, trees: u32) -> u32 {
        self.wanted = self.parts_for(trees);
        self.wanted()
    }

    /// The trees asked for.
    pub(crate) fn wanted(&self) -> u32 {
        self.trees_on(self.wanted)
    }

    /// The trees asked for and those of the next pack.
    pub(crate) fn least(&self) -> u32 {
        self.trees_on(self.parts.len().min(self.wanted + 1))
    }

    /// The trees of every pack.
    pub(crate) fn most(&self) -> u32 {
        self.trees_on(self.parts.len())
    }

    /// Whether the trees asked for are planted and loaded.
    pub(crate) fn loaded(&self, renderer: &Renderer) -> bool {
        let resident = |&id: &PageId| {
            let page = renderer.page(id).expect("a mounted page");
            page.records != GpuPtr::NULL
        };
        self.parts[..self.wanted]
            .iter()
            .all(|p| !p.planted.is_empty() && p.ids.iter().all(resident))
    }

    /// Mounts the packs of the trees asked for and unmounts the others'. Returns why a pack did
    /// not mount.
    pub(crate) fn mount(&mut self, renderer: &mut Renderer) -> Result<(), String> {
        for (i, part) in self.parts.iter_mut().enumerate() {
            match part.mount {
                None if i < self.wanted => {
                    part.mount = Some(renderer.mount(PackSource::File(part.path.clone())));
                }
                Some(m) if i >= self.wanted && part.planted.is_empty() => {
                    renderer.unmount(m);
                    part.mount = None;
                    part.ids.clear();
                }
                Some(m) if part.ids.is_empty() => match renderer.mount_state(m) {
                    LoadState::Pending => {}
                    LoadState::Ready => {
                        let id = |p: &Page| renderer.instance_page(m, p.id).expect("a pack's page");
                        part.ids = part.pages.iter().map(id).collect();
                    }
                    LoadState::Failed(e) => return Err(e.to_string()),
                },
                _ => {}
            }
        }
        Ok(())
    }

    /// Unmounts every pack of pages.
    pub(crate) fn unmount(&mut self, renderer: &mut Renderer) {
        for m in self.parts.iter().filter_map(|p| p.mount) {
            renderer.unmount(m);
        }
    }

    /// Plants the trees asked for whose packs have mounted and takes out the others.
    pub(crate) fn plant(&mut self, w: &mut SceneWriter<'_>) -> Result<(), orr::Error> {
        for (i, part) in self.parts.iter_mut().enumerate() {
            if i >= self.wanted {
                part.planted.drain(..).for_each(|copies| w.remove(copies));
                continue;
            }
            let planted = part.planted.len();
            for (page, &id) in part.pages.iter().zip(&part.ids).skip(planted) {
                let pose = page.pose.map(|index| Pose {
                    group: self.poses.expect("the forest's pose blocks"),
                    index,
                    variants: 1,
                    stride: 1,
                });
                let poses: Vec<(ModelId, Pose)> =
                    pose.map(|p| (self.tree, p)).into_iter().collect();
                part.planted.push(w.add_instance_page(&InstancePageRef {
                    page: id,
                    frame: None,
                    poses: &poses,
                    material_sets: &[],
                    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                    rt_range: RANGE,
                    animation_range: if pose.is_some() { RANGE } else { 0.0 },
                    user_tag: 0,
                })?);
            }
        }
        Ok(())
    }

    /// The copies that sway.
    pub(crate) fn sways(&self) -> Vec<Swaying> {
        let pages = self
            .parts
            .iter()
            .flat_map(|p| p.pages.iter().zip(&p.planted));
        pages
            .filter(|(page, _)| page.pose.is_some())
            .map(|(_, &copies)| Swaying {
                copies,
                parts: self.block,
            })
            .collect()
    }
}
