//! Opens a scene: cooks a source file, or takes a cooked one, and reads what it holds.

use std::path::Path;
use std::sync::Arc;

use orr::math::{BVec3, IVec3, Vec3};
use orr::pack::clip::{Clip, ClipHeader};
use orr::pack::instance::{self, InstancePageInfo};
use orr::pack::layout::LayoutInfo;
use orr::pack::model::ModelInfo;
use orr::pack::physics::PhysicsInfo;
use orr::pack::skeleton::SkeletonInfo;
use orr::pack::{Aabb, Archive, AssetId, Class, Target, names};
use orr::scene::PackSource;
use orr_cook::{ArchiveSpec, AssetSpec, GltfSettings, Manifest, Source, Subdivision, UsdSettings};
use orr_examples::{entries, entry_head, init_logging, read_blob};

use crate::Result;

/// The name a scene cooked here has in its pack.
const NAME: &str = "scene";

/// A cooked scene.
pub(crate) struct Scene {
    pub(crate) source: PackSource,
    pub(crate) archive: Archive,
    /// Its name in the pack.
    pub(crate) name: String,
    pub(crate) layout: LayoutInfo,
}

impl Scene {
    pub(crate) fn open(from: &crate::Source) -> Result<Self> {
        init_logging();
        let path = from.path();
        let failed = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let extension = path.extension().unwrap_or_default().to_ascii_lowercase();
        let (source, archive, name) = if extension == "orr" {
            let archive = Archive::open(path).map_err(|e| failed(&e))?;
            let name = pick(&archive, from.asset.as_deref()).map_err(|e| failed(&e))?;
            (PackSource::File(path.clone()), archive, name)
        } else {
            if from.asset.is_some() {
                return Err("--asset names a scene of an .orr file".into());
            }
            let pack = cook(path, &extension.to_string_lossy())?;
            let archive = Archive::from_memory(Arc::clone(&pack))?;
            (PackSource::Memory(pack), archive, NAME.into())
        };
        let head = entry_head(&archive, AssetId::from_name(&names::layout(&name)));
        let layout = LayoutInfo::parse(&head.ok_or_else(|| failed(&"it holds no scene"))?)?;
        Ok(Self {
            source,
            archive,
            name,
            layout,
        })
    }

    pub(crate) fn model(&self, id: AssetId) -> Result<ModelInfo> {
        let head = entry_head(&self.archive, id).ok_or("the pack lacks one of its models")?;
        Ok(ModelInfo::parse(&head)?)
    }

    /// The clip that plays on `skeleton`: the first of its clips by name.
    pub(crate) fn clip(&self, skeleton: AssetId) -> Result<Option<Clip>> {
        let mut own = Vec::new();
        for entry in entries(&self.archive, Class::Clip) {
            let head = read_blob(&self.archive, entry, 0);
            if header(&head)?.skeleton == skeleton {
                own.push((self.archive.name(entry), entry, head));
            }
        }
        own.sort_by_key(|&(name, ..)| name);
        if let [(first, ..), _, ..] = own.as_slice() {
            log::warn!("{} clips move one skeleton; {first} plays", own.len());
        }
        let Some((_, entry, head)) = own.first() else {
            return Ok(None);
        };
        let samples = read_blob(&self.archive, entry, 1);
        Ok(Some(Clip::parse(head, &samples)?))
    }

    /// Seconds until everything that moves by itself has played: 0 if nothing does.
    pub(crate) fn seconds(&self) -> Result<f64> {
        let mut seconds = 0.0_f64;
        for entry in entries(&self.archive, Class::Clip) {
            let head = read_blob(&self.archive, entry, 0);
            seconds = seconds.max(header(&head)?.duration.into());
        }
        for entry in entries(&self.archive, Class::InstancePage) {
            let page = InstancePageInfo::parse(&read_blob(&self.archive, entry, 0))?;
            seconds = seconds.max(page.motion_times.last().copied().unwrap_or(0.0));
        }
        Ok(seconds)
    }

    /// The box around everything the scene places, at rest.
    pub(crate) fn bounds(&self) -> Result<Aabb> {
        let mut bounds = Aabb::EMPTY;
        let mut add = |b: Aabb, to_scene: &dyn Fn(Vec3) -> Vec3| {
            if b == Aabb::EMPTY {
                return;
            }
            let (lo, hi) = (Vec3::from(b.min), Vec3::from(b.max));
            for c in 0..8 {
                let p = Vec3::select(BVec3::new(c & 1 != 0, c & 2 != 0, c & 4 != 0), hi, lo);
                bounds.extend(to_scene(p).to_array());
            }
        };
        let partitions = &self.layout.partitions;
        for &id in partitions.iter().flat_map(|p| &p.posed) {
            let model = self.model(id)?.header;
            let origin = self.skeleton(model.skeleton)?.origin.as_vec3();
            add(model.bounds, &|p| origin + p);
        }
        for entry in entries(&self.archive, Class::InstancePage) {
            let page = read_blob(&self.archive, entry, 0);
            let info = InstancePageInfo::parse(&page)?;
            let placed = |p: &orr::pack::layout::Partition| {
                let mut sources = p.sources.iter().chain(&p.posed_sources);
                sources.any(|s| *s == info.header.source)
            };
            if !partitions.iter().any(placed) {
                continue;
            }
            let (cell, records) = instance::decode(&page, &read_blob(&self.archive, entry, 1))?;
            let models = info.prototypes.iter().map(|p| self.model(p.model));
            let models = models.collect::<Result<Vec<_>>>()?;
            let origin = IVec3::from(cell).as_vec3() * (info.header.cell_log2 as f32).exp2();
            for (prototype, at) in records {
                let model = models[usize::from(prototype)].header.bounds;
                add(model, &|p| origin + at.transform_point3(p));
            }
        }
        Ok(bounds)
    }

    pub(crate) fn skeleton(&self, id: AssetId) -> Result<SkeletonInfo> {
        let head = entry_head(&self.archive, id).ok_or("the pack lacks one of its skeletons")?;
        Ok(SkeletonInfo::parse(&head)?)
    }
}

fn header(head: &[u8]) -> Result<ClipHeader> {
    let bytes = head.get(..size_of::<ClipHeader>()).ok_or("a broken clip")?;
    Ok(bytemuck::pod_read_unaligned(bytes))
}

/// The scene named `name` in a pack, or its only one.
fn pick(archive: &Archive, name: Option<&str>) -> Result<String, String> {
    let scenes: Vec<&str> = entries(archive, Class::Layout)
        .filter_map(|e| archive.name(e).strip_suffix(&names::layout("")))
        .collect();
    match (name, scenes.as_slice()) {
        (Some(n), _) if scenes.contains(&n) => Ok(n.to_owned()),
        (None, [one]) => Ok((*one).to_owned()),
        (None, []) => Err("it holds no scene".into()),
        _ => Err(format!(
            "it holds the scenes {scenes:?}; pick one with --asset"
        )),
    }
}

fn cook(path: &Path, extension: &str) -> Result<Arc<[u8]>> {
    let path = path.to_owned();
    let source = match extension {
        "usd" | "usda" | "usdc" | "usdz" => Source::Usd {
            path: path.clone(),
            settings: UsdSettings {
                // Triangles, which every model can have. A cage is for one that stands still.
                subdivision: Subdivision::Refined,
                ..UsdSettings::default()
            },
        },
        "gltf" | "glb" => Source::Gltf {
            path: path.clone(),
            settings: GltfSettings::default(),
        },
        _ => {
            let path = path.display();
            return Err(format!(
                "{path}: orr reads .usd, .usda, .usdc, .usdz, .gltf, .glb and .orr files"
            )
            .into());
        }
    };
    let asset = AssetSpec {
        name: NAME.into(),
        source,
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, vec![asset])],
    };
    let cooked = orr_cook::cook(&manifest, &Default::default());
    let mut cooked = cooked.map_err(|e| format!("cooking {}: {e}", path.display()))?;
    for warning in cooked.report.assets.iter().flat_map(|a| &a.warnings) {
        log::warn!("{warning}");
    }
    Ok(cooked.memory.pop().ok_or("the cook wrote no pack")?)
}

/// Prints what a scene holds.
pub(crate) fn info(source: &crate::Source) -> Result<()> {
    let scene = Scene::open(source)?;
    let archive = &scene.archive;
    let partitions = &scene.layout.partitions;
    let cameras: Vec<_> = partitions.iter().flat_map(|p| &p.cameras).collect();
    println!("{} cameras", cameras.len());
    for camera in cameras {
        println!("  {}", camera.name);
    }
    let lights = partitions
        .iter()
        .map(|p| p.lights.len() + p.environments.len());
    println!("{} lights", lights.sum::<usize>());
    println!("{} skeletons", entries(archive, Class::Skeleton).count());
    println!("{} clips", entries(archive, Class::Clip).count());
    for entry in entries(archive, Class::Clip) {
        let clip = header(&read_blob(archive, entry, 0))?;
        println!("  {}, {:.2} s", archive.name(entry), clip.duration);
    }
    println!("{} grooms", entries(archive, Class::Groom).count());
    let physics = AssetId::from_name(&names::physics(&scene.name));
    if let Some(head) = entry_head(archive, physics) {
        let physics = PhysicsInfo::parse(&head)?;
        println!(
            "{} bodies, {} joints",
            physics.bodies.len(),
            physics.joints.len()
        );
    } else {
        println!("0 bodies");
    }
    println!("{:.2} s of animation", scene.seconds()?);
    let bounds = scene.bounds()?;
    println!("from {:?} to {:?} m", bounds.min, bounds.max);
    Ok(())
}
