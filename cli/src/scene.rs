//! Opens a scene: cooks a source file, or takes a cooked one, and reads what it holds.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use orr::math::{Affine3, BVec3, IVec3, Vec3};
use orr::pack::clip::{Clip, ClipHeader};
use orr::pack::instance::{self, InstancePageInfo};
use orr::pack::layout::LayoutInfo;
use orr::pack::model::{ModelHeader, ModelInfo};
use orr::pack::names::{self, ModelBase, ModelName};
use orr::pack::physics::PhysicsInfo;
use orr::pack::skeleton::SkeletonInfo;
use orr::pack::splats::SplatsHeader;
use orr::pack::{Aabb, Archive, AssetId, Class, Entry};
use orr::scene::PackSource;
use orr_examples::{entries, try_read_blob};
use serde_json::json;

use crate::args::{Info, Source};
use crate::cook::is_pack;
use crate::{Result, cook, print, print_json};

/// The name a scene cooked here has in its pack.
const NAME: &str = "scene";

/// A cooked scene.
pub(crate) struct Scene {
    pub(crate) source: PackSource,
    pub(crate) archive: Arc<Archive>,
    /// Its name in the pack.
    pub(crate) name: String,
    pub(crate) layout: LayoutInfo,
    /// The pages of instances that it places.
    pub(crate) pages: Vec<Page>,
    /// Those of the models that it places.
    headers: HashMap<AssetId, ModelHeader>,
    clips: Vec<Picked>,
    /// Seconds until everything that moves by itself has played, 0 if nothing does.
    pub(crate) seconds: f64,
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
        let layout = head(&archive, AssetId::from_name(&names::layout(&name)));
        let layout = LayoutInfo::parse(&layout.map_err(|e| failed(&e))?)?;
        let mut scene = Self {
            source,
            pages: pages(&archive, &layout).map_err(|e| failed(&e))?,
            archive: Arc::new(archive),
            name,
            layout,
            headers: HashMap::new(),
            clips: Vec::new(),
            seconds: 0.0,
        };
        let skeletons = scene.read_models().map_err(|e| failed(&e))?;
        scene.clips = pick_clips(&scene.archive, &skeletons, clip).map_err(|e| failed(&e))?;
        let clips = scene.clips.iter().map(|c| c.seconds);
        let moving = scene.pages.iter();
        let moving = moving.filter_map(|p| p.info.motion_times.last().copied());
        scene.seconds = clips.chain(moving).fold(0.0, f64::max);
        Ok(scene)
    }

    /// Reads the headers of the models that the scene places, and returns their skeletons.
    fn read_models(&mut self) -> Result<HashSet<AssetId>> {
        let mut models: Vec<AssetId> = self.own_models().collect();
        models.extend(self.layout.partitions.iter().flat_map(|p| &p.posed));
        let mut skeletons = HashSet::new();
        for page in &self.pages {
            models.extend(page.info.prototypes.iter().map(|p| p.model));
            skeletons.insert(page.info.header.frame_skeleton);
        }
        for id in models {
            if !self.headers.contains_key(&id) {
                let header = self.model(id)?;
                skeletons.insert(header.skeleton);
                self.headers.insert(id, header);
            }
        }
        Ok(skeletons)
    }

    pub(crate) fn model(&self, id: AssetId) -> Result<ModelHeader> {
        match self.headers.get(&id) {
            Some(header) => Ok(*header),
            None => Ok(ModelInfo::parse(&self.head(id)?)?.header),
        }
    }

    /// Blob 0 of entry `id`, its header.
    pub(crate) fn head(&self, id: AssetId) -> Result<Vec<u8>> {
        head(&self.archive, id)
    }

    /// The clip that plays on `skeleton`.
    pub(crate) fn clip(&self, skeleton: AssetId) -> Result<Option<Clip>> {
        let Some(picked) = self.clips.iter().find(|c| c.skeleton == skeleton) else {
            return Ok(None);
        };
        let entry = self.archive.find(picked.id).ok_or("the pack lost a clip")?;
        let [head, samples] = [0, 1].map(|i| try_read_blob(&self.archive, entry, i));
        Ok(Some(Clip::parse(&head?, &samples?)?))
    }

    /// Where the records of `page` are placed from, and each one's prototype and transform there.
    pub(crate) fn records(
        &self,
        page: &Page,
    ) -> Result<(Vec3, impl Iterator<Item = (u16, Affine3)> + use<>)> {
        let records = try_read_blob(&self.archive, &page.entry, 1)?;
        let (cell, records) = instance::decode(&page.head, &records)?;
        let origin = IVec3::from(cell).as_vec3() * (page.info.header.cell_log2 as f32).exp2();
        Ok((origin, records))
    }

    /// The models of what the scene holds outside of any instances and skeletons.
    pub(crate) fn own_models(&self) -> impl Iterator<Item = AssetId> {
        let partitions = 0..self.layout.partitions.len() as u32;
        let partitions = partitions.map(|p| ModelName::new(ModelBase::Partition(p)));
        std::iter::once(ModelName::WHOLE)
            .chain(partitions)
            .map(|name| AssetId::from_name(&name.entry(&self.name)))
            .filter(|id| self.archive.find(*id).is_some())
            .filter(|id| !self.layout.partitions.iter().any(|p| p.posed.contains(id)))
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
        for id in self.own_models() {
            add(self.model(id)?.bounds, &|p| p);
        }
        for partition in &self.layout.partitions {
            for &id in &partition.posed {
                let model = self.model(id)?;
                let origin = self.skeleton(model.skeleton)?.origin.as_vec3();
                add(model.bounds, &|p| origin + p);
            }
            for splats in &partition.splats {
                let field = SplatsHeader::parse(&self.head(splats.field)?)?;
                if field.count > 0 {
                    let origin = splats.position.as_vec3();
                    add(field.bounds, &|p| origin + splats.linear * p);
                }
            }
        }
        for page in &self.pages {
            let models = page.info.prototypes.iter().map(|p| self.model(p.model));
            let models = models.collect::<Result<Vec<_>>>()?;
            let (origin, records) = self.records(page)?;
            for (prototype, at) in records {
                let model = models[usize::from(prototype)].bounds;
                add(model, &|p| origin + at.transform_point3(p));
            }
        }
        Ok(bounds)
    }

    pub(crate) fn skeleton(&self, id: AssetId) -> Result<SkeletonInfo> {
        Ok(SkeletonInfo::parse(&self.head(id)?)?)
    }
}

/// A page of instances.
pub(crate) struct Page {
    entry: Entry,
    head: Vec<u8>,
    pub(crate) info: InstancePageInfo,
}

/// The pages of instances that `layout` places. The pack can hold those of other scenes.
fn pages(archive: &Archive, layout: &LayoutInfo) -> Result<Vec<Page>> {
    let mut pages = Vec::new();
    for entry in entries(archive, Class::InstancePage) {
        let head = try_read_blob(archive, entry, 0)?;
        let info = InstancePageInfo::parse(&head)?;
        let source = info.header.source;
        let mut partitions = layout.partitions.iter();
        if partitions.any(|p| p.sources.contains(&source) || p.posed_sources.contains(&source)) {
            let entry = *entry;
            pages.push(Page { entry, head, info });
        }
    }
    Ok(pages)
}

fn head(archive: &Archive, id: AssetId) -> Result<Vec<u8>> {
    let entry = (archive.find(id)).ok_or("the pack lacks something that its scene needs")?;
    Ok(try_read_blob(archive, entry, 0)?)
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

/// The clip of each of `skeletons` whose name has `wanted` in it, or else its first by name.
fn pick_clips(
    archive: &Archive,
    skeletons: &HashSet<AssetId>,
    wanted: Option<&str>,
) -> Result<Vec<Picked>> {
    let mut clips = Vec::new();
    for entry in entries(archive, Class::Clip) {
        let clip = header(&try_read_blob(archive, entry, 0)?)?;
        if skeletons.contains(&clip.skeleton) {
            clips.push((archive.name(entry), entry.id, clip));
        }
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
    let sounds: usize = partitions.iter().map(|p| p.sounds.len()).sum();
    let mut clips = Vec::new();
    for entry in entries(archive, Class::Clip) {
        let clip = header(&try_read_blob(archive, entry, 0)?)?;
        clips.push((archive.name(entry), clip.duration));
    }
    let physics = AssetId::from_name(&names::physics(&scene.name));
    let (bodies, joints) = match archive.find(physics) {
        Some(_) => {
            let physics = PhysicsInfo::parse(&scene.head(physics)?)?;
            (physics.bodies.len(), physics.joints.len())
        }
        None => (0, 0),
    };
    let count = |class| entries(archive, class).count();
    let [models, skeletons, grooms] = [Class::Model, Class::Skeleton, Class::Groom].map(count);
    let (materials, textures) = (count(Class::Material), count(Class::Texture));
    let seconds = scene.seconds;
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
            "sounds": sounds,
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
    text += &format!("{lights} lights, {domes} domes, {sounds} sounds\n");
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
