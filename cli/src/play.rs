//! Plays whatever a cooked scene holds: every clip on the stage's one timeline, the pages of moving
//! instances by the same clock, and the bodies through Jolt.

use std::sync::Arc;

use orr::math::{Affine3, DVec3};
use orr::pack::clip::Clip;
use orr::pack::mesh::{MeshHeader, MeshInfo};
use orr::pack::skeleton::{SkeletonInfo, Trs};
use orr::pack::{AffineRows, AssetId, names};
use orr::scene::{
    DirectionalLight, GroomDesc, GroomPose, GroupKind, GroupWriter, InstanceFlags, InstancePageRef,
    InstancesDesc, Layout, Light, LightId, ModelId, MountId, PageId, PartitionId, PartitionRef,
    Pose, ProducerId, SkinnedDesc, SkinnedPageRef, SubdDesc, TransformGroupDesc, TransformGroupId,
    tessellation,
};
use orr::{Renderer, SceneWriter};
use orr_examples::entry_head;
use orr_jolt::jolt::World;
use orr_jolt::{Assembly, PhysicsAsset, ShowDesc, Shown, Simulation, SimulationDesc, SpawnDesc};

use crate::Result;
use crate::args::Motion;
use crate::scene::Scene;

/// The clusters that a scene's subdivision cages may take for each 1920 by 960 pixels.
const CAGE_CLUSTERS: u32 = 16_384;

/// The camera and every other ray see everything.
fn seen() -> InstanceFlags {
    InstanceFlags::RASTER | InstanceFlags::RAY
}

/// What a scene holds, before any of it is placed.
pub(crate) struct Cast {
    mount: MountId,
    layout: Layout,
    actors: Vec<Actor>,
    models: Vec<Posed>,
    pages: Vec<PosedPage>,
    grooms: Vec<(ModelId, u32)>,
    /// The scene's own model if it has a subdivision cage, and the most clusters it may take.
    cage: Option<(ModelId, u32)>,
    physics: Option<Arc<PhysicsAsset>>,
    step_seconds: f32,
}

/// The scene's lights.
pub(crate) struct Lights {
    pub(crate) suns: Vec<(LightId, DirectionalLight)>,
    /// Whether there are none but what glows.
    pub(crate) dark: bool,
}

/// A skeleton and what moves it. Every copy of what hangs on it takes the same pose.
struct Actor {
    id: AssetId,
    skeleton: SkeletonInfo,
    clip: Option<Clip>,
    /// The most copies of a skinned model a page places, each with a palette of its own.
    copies: u32,
    locals: Vec<Trs>,
    pose: Vec<Affine3>,
    /// Its skinning matrices, once it is placed.
    palette: Option<TransformGroupId>,
    /// The transforms of the parts of each model of rigid parts, and the joint of each part.
    parts: Vec<(TransformGroupId, Vec<u16>)>,
}

/// How a model takes a pose.
#[derive(Clone)]
struct Posed {
    model: ModelId,
    actor: usize,
    skinned: bool,
    /// The joint of each part of its mesh.
    joints: Vec<u16>,
    /// The sections of its groom.
    grooms: u32,
}

struct PosedPage {
    page: PageId,
    /// The actor and the joint its records hang from.
    frame: Option<(usize, u32)>,
    models: Vec<Posed>,
}

/// A scene that plays.
pub(crate) struct Player {
    actors: Vec<Actor>,
    partitions: Vec<PartitionId>,
    physics: Option<Physics>,
}

struct Physics {
    mount: MountId,
    asset: Arc<PhysicsAsset>,
    step_seconds: f32,
    simulation: Simulation,
    assembly: Assembly,
    shown: Shown,
    /// Steps taken so far.
    steps: u64,
    /// s of the scene that the bodies show.
    seconds: f64,
}

impl Cast {
    pub(crate) fn new(
        renderer: &Renderer,
        mount: MountId,
        scene: &Scene,
        motion: &Motion,
        [width, height]: [u32; 2],
    ) -> Result<Self> {
        let mut layout = renderer.layout(mount, AssetId::from_name(&names::layout(&scene.name)))?;
        let id = AssetId::from_name(&names::physics(&scene.name));
        let physics = match scene.archive.find(id) {
            Some(_) if !motion.no_physics => {
                Some(Arc::new(PhysicsAsset::load(&scene.archive, id)?))
            }
            _ => None,
        };
        if let Some(physics) = &physics {
            // They follow their bodies instead.
            physics.leave_out_models(renderer, &mut layout);
            if physics.info().worlds.len() > 1 {
                log::warn!("the scene has several physics scenes; only the first plays");
            }
        }
        let mut actors = Vec::new();
        let mut models = Vec::new();
        for &id in scene.layout.partitions.iter().flat_map(|p| &p.posed) {
            models.extend(posed(renderer, mount, scene, &mut actors, id)?);
        }
        let mut pages = Vec::new();
        for &page in layout.partitions.iter().flat_map(|p| &p.posed_pages) {
            let info = &renderer.page(page).ok_or("the scene lost a page")?.info;
            let header = info.header;
            let frame = match header.frame_skeleton {
                AssetId::NONE => None,
                id => Some((actor(scene, &mut actors, id)?, header.frame_joint)),
            };
            let mut models = Vec::new();
            for prototype in &info.prototypes {
                models.extend(posed(renderer, mount, scene, &mut actors, prototype.model)?);
            }
            for model in models.iter().filter(|m| m.skinned) {
                let copies = &mut actors[model.actor].copies;
                *copies = (*copies).max(header.record_count.into());
            }
            pages.push(PosedPage {
                page,
                frame,
                models,
            });
        }
        // The rest of the scene has hair only on its own model.
        let mut grooms = Vec::new();
        let mut cage = None;
        let whole = AssetId::from_name(&names::ModelName::WHOLE.entry(&scene.name));
        if scene.archive.find(whole).is_some() {
            let model = renderer.model(mount, whole)?;
            if renderer.model_skeleton(model)?.is_none() {
                grooms.push((model, sections(renderer, scene, model, whole)?));
            }
            let id = AssetId::from_name(&names::ModelName::WHOLE.subd(&scene.name));
            let views = u64::from(width) * u64::from(height);
            let views = u32::try_from(views.div_ceil(1920 * 960))?;
            if scene.archive.find(id).is_some() {
                cage = Some((model, CAGE_CLUSTERS.saturating_mul(views)));
            }
        }
        Ok(Self {
            mount,
            layout,
            actors,
            models,
            pages,
            grooms,
            cage,
            physics,
            step_seconds: motion.physics_rate.recip(),
        })
    }

    pub(crate) fn has_domes(&self) -> bool {
        self.layout.partitions.iter().any(|p| !p.domes.is_empty())
    }

    /// Places everything, as it is at the start.
    pub(crate) fn place(self, w: &mut SceneWriter<'_>) -> Result<(Player, Lights)> {
        let Self {
            mount,
            layout,
            mut actors,
            models,
            pages,
            grooms,
            cage,
            physics,
            step_seconds,
        } = self;
        let mut player = Player {
            actors: Vec::new(),
            partitions: Vec::new(),
            physics: None,
        };
        let mut lit = Lights {
            suns: Vec::new(),
            dark: true,
        };
        for (partition, p) in layout.partitions.iter().enumerate() {
            let id = w.add_partition(&PartitionRef {
                layout: &layout,
                partition,
                flags: seen(),
                rt_range: f32::INFINITY,
                animation_range: f32::INFINITY,
                user_tag: 0,
                splat_nits: 200.0,
            })?;
            player.partitions.push(id);
            lit.dark &= p.lights.is_empty() && p.domes.is_empty();
            let lights = p.lights.iter().zip(w.partition_lights(id)?);
            lit.suns.extend(lights.filter_map(|(l, id)| match l.light {
                Light::Directional(light) => Some((id, light)),
                _ => None,
            }));
        }
        for actor in &mut actors {
            let count = actor.copies * actor.skeleton.joint_count() as u32;
            actor.palette = Some(w.create_transform_group(&TransformGroupDesc {
                count,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Poses,
                anchor: actor.skeleton.origin,
            })?);
        }
        let mut producers = (0..).map(ProducerId);
        for (model, sections) in grooms {
            let at = (at(w, DVec3::ZERO)?, 0);
            hair(w, &mut producers, model, sections, at, GroomPose::Rest)?;
        }
        if let Some((model, clusters)) = cage {
            let cage = SubdDesc {
                model,
                transform: (at(w, DVec3::ZERO)?, 0),
                max_clusters: clusters,
                max_vertices: clusters.saturating_mul(tessellation::MAX_VERTICES),
                ..SubdDesc::default()
            };
            let producer = producers.next().ok_or("too much hair")?;
            w.set_subd(producer, Some(&cage))?;
        }
        for model in models {
            let actor = &mut actors[model.actor];
            let transforms = at(w, actor.skeleton.origin)?;
            let palette = actor.palette.expect("a palette");
            if model.skinned {
                w.add_skinned(&SkinnedDesc {
                    model: model.model,
                    copies: 1,
                    transforms,
                    first: 0,
                    palette,
                    palette_first: 0,
                    material_set: None,
                    flags: seen(),
                    rt_range: f32::INFINITY,
                    user_tag: 0,
                })?;
            } else if !model.joints.is_empty() {
                let pose = Some(actor.pose_parts(w, &model)?);
                w.add_instances(&InstancesDesc {
                    model: model.model,
                    copies: 1,
                    transforms,
                    first: 0,
                    pose,
                    material_set: None,
                    flags: seen(),
                    rt_range: f32::INFINITY,
                    animation_range: f32::INFINITY,
                    user_tag: 0,
                })?;
            }
            let pose = GroomPose::Palette(palette, 0);
            hair(
                w,
                &mut producers,
                model.model,
                model.grooms,
                (transforms, 0),
                pose,
            )?;
        }
        for page in pages {
            let palette =
                |actors: &[Actor], actor: usize| actors[actor].palette.expect("a palette");
            let frame = page
                .frame
                .map(|(actor, joint)| (palette(&actors, actor), joint));
            if page.models.iter().any(|m| m.grooms > 0) {
                log::warn!("the hair of instanced characters is left out");
            }
            if let [
                Posed {
                    skinned: true,
                    actor,
                    ..
                },
            ] = page.models[..]
            {
                w.add_skinned_page(&SkinnedPageRef {
                    page: page.page,
                    frame,
                    palette: palette(&actors, actor),
                    palette_first: 0,
                    material_set: None,
                    flags: seen(),
                    rt_range: f32::INFINITY,
                    user_tag: 0,
                })?;
                continue;
            }
            let mut poses = Vec::new();
            for model in &page.models {
                poses.push((model.model, actors[model.actor].pose_parts(w, model)?));
            }
            w.add_instance_page(&InstancePageRef {
                page: page.page,
                frame,
                poses: &poses,
                material_sets: &[],
                flags: seen(),
                rt_range: f32::INFINITY,
                animation_range: f32::INFINITY,
                user_tag: 0,
            })?;
        }
        if let Some(asset) = physics {
            player.physics = Some(Physics::new(w, mount, asset, step_seconds, &actors)?);
        }
        player.actors = actors;
        player.show(w, 0.0)?;
        Ok((player, lit))
    }
}

impl Actor {
    /// The transforms of the parts of `model`, which all of its copies share.
    fn pose_parts(&mut self, w: &mut SceneWriter<'_>, model: &Posed) -> Result<Pose> {
        let group = w.create_transform_group(&TransformGroupDesc {
            count: model.joints.len() as u32,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Poses,
            anchor: DVec3::ZERO,
        })?;
        self.parts.push((group, model.joints.clone()));
        Ok(Pose {
            group,
            index: 0,
            variants: 1,
            stride: 0,
        })
    }

    /// Takes the pose of its clip at `seconds`, or its rest pose.
    fn sample(&mut self, seconds: f64) {
        match &self.clip {
            Some(clip) => clip.sample(seconds as f32, &mut self.locals),
            None => self.locals.copy_from_slice(&self.skeleton.rest),
        }
        self.skeleton.model_pose(&self.locals, &mut self.pose);
    }

    fn write(&self, w: &mut SceneWriter<'_>) -> Result<()> {
        let binds = &self.skeleton.inverse_binds;
        let skin: Vec<AffineRows> = (self.pose.iter().zip(binds))
            .map(|(&pose, &bind)| (pose * bind).into())
            .collect();
        let palette = self.palette.expect("a palette");
        let count = self.copies * skin.len() as u32;
        for copy in w
            .transforms(palette, 0, count)?
            .chunks_exact_mut(skin.len())
        {
            copy.copy_from_slice(&skin);
        }
        for (group, joints) in &self.parts {
            let parts = w.transforms(*group, 0, joints.len() as u32)?;
            for (part, &joint) in parts.iter_mut().zip(joints) {
                *part = skin[usize::from(joint)];
            }
        }
        Ok(())
    }
}

impl Player {
    /// Shows the scene as it is `seconds` after its start. Going back starts the bodies over, as they
    /// only step forward.
    pub(crate) fn play(
        &mut self,
        w: &mut SceneWriter<'_>,
        seconds: f64,
        clock: Clock,
    ) -> Result<()> {
        if let Some(physics) = &mut self.physics {
            if seconds < physics.seconds {
                physics.restart(w, &self.actors)?;
            }
            physics.advance(&mut self.actors, seconds, clock)?;
            physics.simulation.write(w)?;
        }
        self.show(w, clock.at(seconds))
    }

    fn show(&mut self, w: &mut SceneWriter<'_>, seconds: f64) -> Result<()> {
        for &partition in &self.partitions {
            w.set_partition_time(partition, seconds)?;
        }
        for actor in &mut self.actors {
            actor.sample(seconds);
            // A character without a clip falls.
            if let Some(physics) = &self.physics
                && actor.clip.is_none()
                && physics.assembly.skeleton_bodies(actor.id).next().is_some()
            {
                let (skeleton, locals) = (&actor.skeleton, &actor.locals);
                let (assembly, simulation) = (&physics.assembly, &physics.simulation);
                assembly.skeleton_pose(simulation, actor.id, skeleton, locals, &mut actor.pose);
            }
            actor.write(w)?;
        }
        Ok(())
    }
}

/// The stage's timeline.
#[derive(Clone, Copy)]
pub(crate) struct Clock {
    /// s until its animation ends.
    pub(crate) length: f64,
    pub(crate) looping: bool,
}

impl Clock {
    /// The time on it, `seconds` after the start.
    fn at(self, seconds: f64) -> f64 {
        match self.looping && self.length > 0.0 {
            true => seconds.rem_euclid(self.length),
            false => seconds.min(self.length),
        }
    }
}

impl Physics {
    fn new(
        w: &mut SceneWriter<'_>,
        mount: MountId,
        asset: Arc<PhysicsAsset>,
        step_seconds: f32,
        actors: &[Actor],
    ) -> Result<Self> {
        let mut world = World::new();
        if let Some(first) = asset.info().worlds.first() {
            world.set_gravity(first.gravity)?;
        }
        let desc = SimulationDesc {
            step_seconds,
            ..SimulationDesc::default()
        };
        let mut simulation = Simulation::new(world, desc);
        let assembly = simulation.spawn(&asset, &SpawnDesc::default())?;
        for actor in actors.iter().filter(|a| a.clip.is_some()) {
            // Its animation moves its bodies.
            assembly.set_ragdoll(simulation.world_mut(), actor.id, false)?;
        }
        simulation.world_mut().optimize_broad_phase();
        let show = ShowDesc {
            mount,
            anchor: DVec3::ZERO,
            flags: seen(),
            rt_range: f32::INFINITY,
            user_tag: 0,
        };
        let shown = simulation.show(w, [&assembly], &show)?;
        Ok(Self {
            mount,
            asset,
            step_seconds,
            simulation,
            assembly,
            shown,
            steps: 0,
            seconds: 0.0,
        })
    }

    fn restart(&mut self, w: &mut SceneWriter<'_>, actors: &[Actor]) -> Result<()> {
        let asset = Arc::clone(&self.asset);
        let mut old = std::mem::replace(
            self,
            Self::new(w, self.mount, asset, self.step_seconds, actors)?,
        );
        old.simulation.hide(w, old.shown);
        Ok(())
    }

    /// Steps the bodies until they are `seconds` after the start.
    fn advance(&mut self, actors: &mut [Actor], seconds: f64, clock: Clock) -> Result<()> {
        let step = f64::from(self.step_seconds);
        // What shows is on the way between the last two steps, so they are one step ahead.
        let ahead = if self.steps == 0 { step } else { 0.0 };
        let mut left = seconds - self.seconds + ahead;
        self.seconds = seconds;
        let assembly = &self.assembly;
        while left > 0.0 {
            let part = left.min(step);
            left -= part;
            let mut moved = Ok(());
            let steps = &mut self.steps;
            let stepped = self.simulation.advance(part as f32, |jolt| {
                *steps += 1;
                let ends = clock.at(*steps as f64 * step);
                for actor in actors.iter_mut().filter(|a| a.clip.is_some()) {
                    actor.sample(ends);
                    let animated = assembly.animate(jolt, actor.id, &actor.pose);
                    moved = std::mem::replace(&mut moved, Ok(())).and(animated);
                }
            });
            moved?;
            if let Err(e) = stepped {
                // Lost contacts only make this step less exact.
                log::warn!("{e}");
            }
        }
        Ok(())
    }
}

/// A group of one transform that places something at `position`.
fn at(w: &mut SceneWriter<'_>, position: DVec3) -> Result<TransformGroupId> {
    let group = w.create_transform_group(&TransformGroupDesc {
        count: 1,
        writer: GroupWriter::Cpu,
        kind: GroupKind::Placements,
        anchor: position,
    })?;
    w.transforms(group, 0, 1)?[0] = Affine3::IDENTITY.into();
    Ok(group)
}

/// Draws the hair of `model`.
fn hair(
    w: &mut SceneWriter<'_>,
    producers: &mut impl Iterator<Item = ProducerId>,
    model: ModelId,
    sections: u32,
    transform: (TransformGroupId, u32),
    pose: GroomPose,
) -> Result<()> {
    for (section, producer) in (0..sections).zip(producers) {
        let groom = GroomDesc {
            model,
            section,
            transform,
            pose,
            ..GroomDesc::default()
        };
        w.set_groom(producer, Some(&groom))?;
    }
    Ok(())
}

/// The actor of skeleton `id`.
fn actor(scene: &Scene, actors: &mut Vec<Actor>, id: AssetId) -> Result<usize> {
    if let Some(at) = actors.iter().position(|a| a.id == id) {
        return Ok(at);
    }
    let skeleton = scene.skeleton(id)?;
    actors.push(Actor {
        id,
        clip: scene.clip(id)?,
        copies: 1,
        locals: skeleton.rest.clone(),
        pose: vec![Affine3::IDENTITY; skeleton.joint_count()],
        palette: None,
        parts: Vec::new(),
        skeleton,
    });
    Ok(actors.len() - 1)
}

/// How model `id` takes a pose, if it has a skeleton.
fn posed(
    renderer: &Renderer,
    mount: MountId,
    scene: &Scene,
    actors: &mut Vec<Actor>,
    id: AssetId,
) -> Result<Option<Posed>> {
    let header = scene.model(id)?.header;
    if header.skeleton == AssetId::NONE {
        return Ok(None);
    }
    let model = renderer.model(mount, id)?;
    let mesh = match entry_head(&scene.archive, header.mesh) {
        Some(head) => Some(MeshInfo::parse(&head)?),
        None => None,
    };
    Ok(Some(Posed {
        model,
        actor: actor(scene, actors, header.skeleton)?,
        skinned: (mesh.as_ref()).is_some_and(|m| m.header.attributes & MeshHeader::SKIN != 0),
        joints: mesh.map_or_default(|m| m.parts.iter().map(|p| p.joint).collect()),
        grooms: sections(renderer, scene, model, id)?,
    }))
}

/// How many sections the groom of a model has: 0 without one.
fn sections(renderer: &Renderer, scene: &Scene, model: ModelId, id: AssetId) -> Result<u32> {
    if scene.model(id)?.header.groom == AssetId::NONE {
        return Ok(0);
    }
    Ok(renderer.groom_sections(model)?.len() as u32)
}
