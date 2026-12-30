//! Opens a scene: cooks a source file, or takes a cooked one, and reads what it holds.

use std::sync::Arc;

use orr::math::{BVec3, IVec3, Vec3};
use orr::pack::clip::{Clip, ClipHeader};
use orr::pack::instance::{self, InstancePageInfo};
use orr::pack::layout::LayoutInfo;
use orr::pack::model::ModelInfo;
use orr::pack::physics::PhysicsInfo;
use orr::pack::skeleton::SkeletonInfo;
use orr::pack::{Aabb, Archive, AssetId, Class, names};
use orr::scene::PackSource;
use orr_examples::{entries, entry_head, read_blob};
use serde_json::json;

use crate::args::{Info, Source};
use crate::cook::is_pack;
use crate::{Result, cook, print, print_json};

/// The name a scene cooked here has in its pack.
const NAME: &str = "scene";

/// A cooked scene.
pub(crate) struct Scene {
    pub(crate) source: PackSource,
    pub(crate) archive: Archive,
    /// Its name in the pack.
    pub(crate) name: String,
    pub(crate) layout: LayoutInfo,
    clips: Vec<Picked>,
}

/// The clip that plays on a skeleton.
struct Picked {
    skeleton: AssetId,
    id: AssetId,
    seconds: f64,
}

impl Scene {
    pub(crate) fn open(from: &Source, clip: Option<&str>) -> Result<Self> {
        let path = from.path();
        let failed = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let (source, archive, name) = if is_pack(path) {
            if from.usd.given() {
                return Err(failed(&"it is cooked, so how a USD stage is read is settled").into());
            }
            let archive = Archive::open(path).map_err(|e| failed(&e))?;
            let name = pick(&archive, from.asset.as_deref()).map_err(|e| failed(&e))?;
            (PackSource::File(path.clone()), archive, name)
        } else {
            if from.asset.is_some() {
                return Err("--asset names a scene of an .orr file".into());
            }
            let pack = cook::scene_in_memory(path, NAME, &from.usd, from.strict)?;
            let archive = Archive::from_memory(Arc::clone(&pack))?;
            (PackSource::Memory(pack), archive, NAME.into())
        };
        let head = entry_head(&archive, AssetId::from_name(&names::layout(&name)));
        let layout = LayoutInfo::parse(&head.ok_or_else(|| failed(&"it holds no scene"))?)?;
        Ok(Self {
            source,
            clips: pick_clips(&archive, clip).map_err(|e| failed(&e))?,
            archive,
            name,
            layout,
        })
    }

    pub(crate) fn model(&self, id: AssetId) -> Result<ModelInfo> {
        let head = entry_head(&self.archive, id).ok_or("the pack lacks one of its models")?;
        Ok(ModelInfo::parse(&head)?)
    }

    /// The clip that plays on `skeleton`.
    pub(crate) fn clip(&self, skeleton: AssetId) -> Result<Option<Clip>> {
        let Some(picked) = self.clips.iter().find(|c| c.skeleton == skeleton) else {
            return Ok(None);
        };
        let entry = self.archive.find(picked.id).ok_or("the pack lost a clip")?;
        let [head, samples] = [0, 1].map(|i| read_blob(&self.archive, entry, i));
        Ok(Some(Clip::parse(&head, &samples)?))
    }

    /// Seconds until everything that moves by itself has played: 0 if nothing does.
    pub(crate) fn seconds(&self) -> Result<f64> {
        let mut seconds = self.clips.iter().map(|c| c.seconds).fold(0.0, f64::max);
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

/// The clip of each skeleton whose name has `wanted` in it, or else its first by name.
fn pick_clips(archive: &Archive, wanted: Option<&str>) -> Result<Vec<Picked>> {
    let mut clips = Vec::new();
    for entry in entries(archive, Class::Clip) {
        clips.push((
            archive.name(entry),
            entry.id,
            header(&read_blob(archive, entry, 0))?,
        ));
    }
    clips.sort_by_key(|&(name, ..)| name);
    let named = |name: &str| wanted.is_some_and(|w| name.contains(w));
    if let Some(w) = wanted
        && !clips.iter().any(|c| named(c.0))
    {
        let names: Vec<&str> = clips.iter().map(|c| c.0).collect();
        return Err(format!("no clip {w} among {names:?}").into());
    }
    // Of each skeleton, the wanted one first.
    clips.sort_by_key(|(name, _, clip)| (clip.skeleton, !named(name)));
    let mut picked = Vec::new();
    for own in clips.chunk_by(|a, b| a.2.skeleton == b.2.skeleton) {
        let (name, id, clip) = own[0];
        if own.len() > 1 {
            log::info!(
                "{} clips move one skeleton; {name} plays, and --clip picks another",
                own.len()
            );
        }
        picked.push(Picked {
            skeleton: clip.skeleton,
            id,
            seconds: clip.duration.into(),
        });
    }
    Ok(picked)
}

/// Prints what a scene holds.
pub(crate) fn info(args: &Info) -> Result<()> {
    let scene = Scene::open(&args.source, None)?;
    let archive = &scene.archive;
    let partitions = &scene.layout.partitions;
    let cameras: Vec<&str> = (partitions.iter().flat_map(|p| &p.cameras))
        .map(|c| c.name.as_str())
        .collect();
    let lights: usize = partitions.iter().map(|p| p.lights.len()).sum();
    let domes: usize = partitions.iter().map(|p| p.environments.len()).sum();
    let mut clips = Vec::new();
    for entry in entries(archive, Class::Clip) {
        let clip = header(&read_blob(archive, entry, 0))?;
        clips.push((archive.name(entry), clip.duration));
    }
    let physics = entry_head(archive, AssetId::from_name(&names::physics(&scene.name)));
    let physics = physics.map(|head| PhysicsInfo::parse(&head)).transpose()?;
    let (bodies, joints) = physics.map_or((0, 0), |p| (p.bodies.len(), p.joints.len()));
    let count = |class| entries(archive, class).count();
    let [models, skeletons, grooms] = [Class::Model, Class::Skeleton, Class::Groom].map(count);
    let (materials, textures) = (count(Class::Material), count(Class::Texture));
    let seconds = scene.seconds()?;
    let bounds = scene.bounds()?;
    if args.json {
        let clips: Vec<_> = (clips.iter())
            .map(|(name, seconds)| json!({"name": name, "seconds": seconds}))
            .collect();
        let bounds = (bounds != Aabb::EMPTY).then(|| json!([bounds.min, bounds.max]));
        return print_json(&json!({
            "cameras": cameras,
            "lights": lights,
            "domes": domes,
            "models": models,
            "materials": materials,
            "textures": textures,
            "skeletons": skeletons,
            "clips": clips,
            "grooms": grooms,
            "bodies": bodies,
            "joints": joints,
            "seconds": seconds,
            "bounds_m": bounds,
        }));
    }
    let mut text = format!("{} cameras\n", cameras.len());
    for name in cameras {
        text += &format!("  {name}\n");
    }
    text += &format!("{lights} lights, {domes} domes\n");
    text += &format!("{models} models, {materials} materials, {textures} textures\n");
    text += &format!("{skeletons} skeletons, {} clips\n", clips.len());
    for (name, seconds) in clips {
        text += &format!("  {name}, {seconds:.2} s\n");
    }
    text += &format!("{grooms} grooms\n{bodies} bodies, {joints} joints\n");
    text += &format!("{seconds:.2} s of animation");
    if bounds != Aabb::EMPTY {
        text += &format!("\nfrom {:?} to {:?} m", bounds.min, bounds.max);
    }
    print(&text)
}
