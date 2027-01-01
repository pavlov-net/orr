//! Cooked layouts ([`orr_pack::layout`]) resolved against the ready mounts, and their
//! partitions placed in a scene in one call each.
//!
//! A placed partition holds its pages' copies and its lights, decals, domes and splats, under ids
//! the scene hands out as it does any caller's. Unmounting the layout's mount empties its lights,
//! decals, domes and splats with its copies; the partition holds them until
//! [`SceneWriter::remove_partition`].

use std::sync::{Arc, Weak};

use orr_gpu::TextureIndex;
use orr_math::{Affine3, DVec3, Mat3, Vec3};
use orr_pack::AssetId;
use orr_pack::layout::{CameraSource, Group, LightSource, NamedLight, PlacedSound, ShapingSource};

use crate::decals::{Decal, DecalChannels, DecalId};
use crate::domes::{Dome, DomeId};
use crate::lights::{DirectionalLight, DiscProfile, Light, LightId, Shaping};
use crate::mount::{MountId, Mounts, Resident};
use crate::scene::{
    GroupKind, GroupWriter, InstanceFlags, InstancePageRef, InstanceRange, ModelId, SceneWriter,
    TransformGroupDesc, TransformGroupId,
};
use crate::scenes::insert;
use crate::splats::{SplatField, SplatsDesc};
use crate::{Error, PageId, Result};

/// A cooked layout of a mount, its assets resolved: pages in the layout's mount, models,
/// materials and textures in it and then in the other ready mounts.
#[derive(Clone, Debug)]
pub struct Layout {
    /// The mount the layout is of.
    pub mount: MountId,
    /// Named groups of what the partitions hold, with their attributes as the source states them.
    pub groups: Vec<Group>,
    /// Its partitions, which [`SceneWriter::add_partition`] places one by one.
    pub partitions: Vec<Partition>,
}

/// What a partition of a layout holds. [`SceneWriter::add_partition`] places its
/// [`pages`](Partition::pages), lights, decals, domes and splats; the consumer places its
/// [`posed_pages`](Partition::posed_pages) and poses its [`posed`](Partition::posed) models, as it
/// does any such page or model.
#[derive(Clone, Debug)]
pub struct Partition {
    /// Indices into [`Layout::groups`], ascending; empty for what no group holds.
    pub groups: Vec<u32>,
    /// The pages of its instance sources that place what they hold as stored, each source's in
    /// the cook's order of their cells.
    pub pages: Vec<PageId>,
    /// The pages that need what only the consumer has, as [`pages`](Partition::pages) are ordered:
    /// those of a skinned model ([`SceneWriter::add_skinned_page`]), whose copies take palettes, of
    /// a model with a skeleton, whose parts take poses ([`InstancePageRef::poses`]), and those
    /// that hang from a joint ([`InstancePageRef::frame`]).
    pub posed_pages: Vec<PageId>,
    /// The models it holds that no page places, in scene space, which the consumer poses by
    /// their skeletons.
    pub posed: Vec<ModelId>,
    /// Its lights, which [`SceneWriter::add_partition`] places.
    pub lights: Vec<PartitionLight>,
    /// Its decals, which [`SceneWriter::add_partition`] places.
    pub decals: Vec<Decal>,
    /// Its authored views. orr places none of them.
    pub cameras: Vec<CameraSource>,
    /// Its environments, UsdLux's domes, whose light adds to the linked environment's.
    pub domes: Vec<Dome>,
    /// Its fields of Gaussian splats, which [`SceneWriter::add_partition`] places.
    pub splats: Vec<PartitionSplats>,
    /// Its sounds, whose files its archive holds. orr plays none of them.
    pub sounds: Vec<PlacedSound>,
}

/// A field of Gaussian splats of a partition: the scene's `position + linear * p` from the field's
/// `p`.
#[derive(Clone, Debug)]
pub struct PartitionSplats {
    /// The field, which its mount holds.
    pub field: Weak<SplatField>,
    /// Where its origin stands.
    pub position: DVec3,
    /// Its rotation, scale and shear.
    pub linear: Mat3,
}

/// A light of a partition, under its name in the layout ([`NamedLight`]).
#[derive(Clone, Debug)]
pub struct PartitionLight {
    /// The name of what states it in the source, such as its USD prim path.
    pub name: String,
    /// The light.
    pub light: Light,
}

/// A partition of a layout to place, and what its copies take as the copies of a page take
/// them ([`InstancePageRef`]).
#[derive(Clone, Copy, Debug)]
pub struct PartitionRef<'a> {
    /// The layout the partition is of.
    pub layout: &'a Layout,
    /// Index into [`Layout::partitions`].
    pub partition: usize,
    /// The flags of every copy the partition places.
    pub flags: InstanceFlags,
    /// m from the nearest focus within which rays other than the camera's meet the copies: past it
    /// they are in no reflection and cast no shadow, and the camera sees only their opaque and
    /// alpha-tested clusters.
    pub rt_range: f32,
    /// m from the nearest focus within which the copies take their pose.
    pub animation_range: f32,
    /// Never read by orr.
    pub user_tag: u32,
    /// What the white of its splats emits, in nits ([`SplatsDesc::white_nits`]): captures state no
    /// unit.
    pub splat_nits: f32,
}

/// A partition placed in a scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PartitionId(pub(crate) u32);

/// What a placed partition holds in its scene.
pub(crate) struct PlacedPartition {
    /// The layout's mount.
    pub(crate) mount: MountId,
    ranges: Vec<InstanceRange>,
    pub(crate) lights: Vec<LightId>,
    pub(crate) decals: Vec<DecalId>,
    pub(crate) domes: Vec<DomeId>,
    pub(crate) splats: Vec<PlacedSplats>,
}

/// A field a placed partition holds: its producer entry, none once its mount is gone, and the group
/// of its transform.
pub(crate) struct PlacedSplats {
    pub(crate) entry: Option<u32>,
    group: TransformGroupId,
}

fn shaping(s: &ShapingSource) -> Shaping {
    Shaping {
        axis: s.axis,
        cone_angle: s.cone_angle,
        cone_softness: s.cone_softness,
        focus: s.focus,
        focus_tint: s.focus_tint,
    }
}

fn partition_light(l: &NamedLight) -> PartitionLight {
    PartitionLight {
        name: l.name.clone(),
        light: light(&l.light),
    }
}

fn light(l: &LightSource) -> Light {
    match *l {
        // UsdLux and glTF state no profile over a distant light's disc.
        LightSource::Directional {
            direction_to_light,
            illuminance,
            angular_radius,
        } => Light::Directional(DirectionalLight {
            direction_to_light,
            illuminance,
            angular_radius,
            disc: DiscProfile::Uniform,
        }),
        LightSource::Point {
            position,
            intensity,
            shaping: s,
            shadows,
        } => Light::Point {
            position,
            intensity,
            shaping: s.as_ref().map(shaping),
            shadows,
        },
        LightSource::Sphere {
            position,
            radius,
            intensity,
            shaping: s,
            shadows,
        } => Light::Sphere {
            position,
            radius,
            intensity,
            shaping: s.as_ref().map(shaping),
            shadows,
        },
        LightSource::Rect {
            center,
            edge_x,
            edge_y,
            luminance,
            shaping: s,
            shadows,
        } => Light::Rect {
            center,
            edge_x,
            edge_y,
            luminance,
            shaping: s.as_ref().map(shaping),
            shadows,
        },
    }
}

/// What `get` finds of `asset` in the first of `search` that holds it.
fn find<T>(
    search: &[&Resident],
    m: MountId,
    asset: AssetId,
    get: impl Fn(&Resident) -> Option<T>,
) -> Result<T> {
    search
        .iter()
        .find_map(|r| get(r))
        .ok_or(Error::Missing { mount: m, asset })
}

impl Mounts {
    /// Layout `id` of ready mount `m`, resolved.
    pub(crate) fn layout(&self, m: MountId, id: AssetId) -> Result<Layout> {
        let info = self.lookup(m, id, |r| &r.layouts)?;
        let search = self.search_from(m)?;
        let home = search[0];
        let partitions = info
            .partitions
            .iter()
            .map(|p| {
                let pages = |sources: &[AssetId]| {
                    let mut pages = Vec::new();
                    for &s in sources {
                        let missing = Error::Missing { mount: m, asset: s };
                        pages.extend_from_slice(home.sources.get(&s).ok_or(missing)?);
                    }
                    Ok::<_, Error>(pages)
                };
                let posed = p
                    .posed
                    .iter()
                    .map(|&a| find(&search, m, a, |r| r.models.get(&a).copied()))
                    .collect::<Result<_>>()?;
                let decals = p
                    .decals
                    .iter()
                    .map(|d| {
                        let a = d.material;
                        let material = find(&search, m, a, |r| r.materials.get(&a).copied())?;
                        Ok(Decal {
                            center: d.center,
                            rotation: d.rotation,
                            half_extent: d.half_extent,
                            material,
                            channels: DecalChannels(d.channels),
                            opacity: d.opacity,
                            fade_angles: d.fade_angles,
                            depth_fade: d.depth_fade,
                            order: d.order,
                        })
                    })
                    .collect::<Result<_>>()?;
                let domes = p
                    .environments
                    .iter()
                    .map(|e| {
                        let (map, primaries) = match e.texture {
                            None => (TextureIndex::NONE, 0),
                            Some(a) => find(&search, m, a, |r| {
                                Some((*r.textures.get(&a)?, r.texture_primaries[&a]))
                            })?,
                        };
                        Ok::<_, Error>(Dome {
                            map,
                            primaries,
                            rotation: e.rotation,
                            color: e.color,
                        })
                    })
                    .collect::<Result<_>>()?;
                let splats = p
                    .splats
                    .iter()
                    .map(|s| {
                        let a = s.field;
                        Ok(PartitionSplats {
                            field: find(&search, m, a, |r| r.splats.get(&a).map(Arc::downgrade))?,
                            position: s.position,
                            linear: s.linear,
                        })
                    })
                    .collect::<Result<_>>()?;
                Ok(Partition {
                    groups: p.groups.clone(),
                    pages: pages(&p.sources)?,
                    posed_pages: pages(&p.posed_sources)?,
                    posed,
                    lights: p.lights.iter().map(partition_light).collect(),
                    decals,
                    cameras: p.cameras.clone(),
                    domes,
                    splats,
                    sounds: p.sounds.clone(),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Layout {
            mount: m,
            groups: info.groups.clone(),
            partitions,
        })
    }
}

impl SceneWriter<'_> {
    /// Places partition `r.partition` of `r.layout` in the scene from this frame on: its
    /// [`Partition::pages`], and its lights, decals, domes and splats under ids the scene hands out.
    /// The subdivision cages and grooms of its models are for [`Self::set_subd`] and
    /// [`Self::set_groom`] to place. Fails when a light, decal, copy or field finds no room, after
    /// removing what it placed, as [`Self::remove_partition`] does.
    pub fn add_partition(&mut self, r: &PartitionRef<'_>) -> Result<PartitionId> {
        let p = r
            .layout
            .partitions
            .get(r.partition)
            .ok_or(Error::UnknownPartition(r.partition))?;
        let mut placed = PlacedPartition {
            mount: r.layout.mount,
            ranges: Vec::new(),
            lights: Vec::new(),
            decals: Vec::new(),
            domes: Vec::new(),
            splats: Vec::new(),
        };
        if let Err(e) = self.place_partition(r, p, &mut placed) {
            self.unplace(&placed)?;
            return Err(e);
        }
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        Ok(PartitionId(insert(&mut cpu.partitions, placed)))
    }

    fn place_partition(
        &mut self,
        r: &PartitionRef<'_>,
        p: &Partition,
        placed: &mut PlacedPartition,
    ) -> Result<()> {
        for &page in &p.pages {
            placed.ranges.push(self.add_instance_page(&InstancePageRef {
                page,
                frame: None,
                poses: &[],
                material_sets: &[],
                flags: r.flags,
                rt_range: r.rt_range,
                animation_range: r.animation_range,
                user_tag: r.user_tag,
            })?);
        }
        for l in &p.lights {
            placed.lights.push(self.add_light(&l.light)?);
        }
        for d in &p.decals {
            placed.decals.push(self.add_decal(d)?);
        }
        for d in &p.domes {
            placed.domes.push(self.add_dome(d));
        }
        for s in &p.splats {
            let mount = r.layout.mount;
            let field = s.field.upgrade().ok_or(Error::UnknownMount(mount))?;
            let group = self.create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: s.position,
            })?;
            placed.splats.push(PlacedSplats { entry: None, group });
            let transform = Affine3::from_mat3_translation(s.linear, Vec3::ZERO);
            self.transforms(group, 0, 1)?[0] = transform.into();
            let entry = self.put_splats(
                None,
                &SplatsDesc {
                    field: &field,
                    transform: (group, 0),
                    white_nits: r.splat_nits,
                },
            )?;
            placed.splats.last_mut().expect("just pushed").entry = Some(entry);
        }
        Ok(())
    }

    /// Removes what `placed` holds, all of it even where one removal fails, as the partition's
    /// record is gone: the first failure.
    fn unplace(&mut self, placed: &PlacedPartition) -> Result<()> {
        for &range in &placed.ranges {
            self.remove(range);
        }
        let lights = placed.lights.iter().map(|&id| self.remove_light(id));
        let lights: Vec<Result<()>> = lights.collect();
        let decals = placed.decals.iter().map(|&id| self.remove_decal(id));
        let decals: Vec<Result<()>> = decals.collect();
        let domes = placed.domes.iter().map(|&id| self.remove_dome(id));
        let domes: Vec<Result<()>> = domes.collect();
        for s in &placed.splats {
            if let Some(index) = s.entry {
                self.end_entry(index);
            }
            self.remove_transform_group(s.group);
        }
        lights.into_iter().chain(decals).chain(domes).collect()
    }

    /// The ids of placed partition `id`'s lights, in the order of its [`Partition::lights`].
    pub fn partition_lights(&self, id: PartitionId) -> Result<Vec<LightId>> {
        let cpu = self.scene.cpu.lock().unwrap();
        let placed = cpu.partitions.get(id.0 as usize).and_then(Option::as_ref);
        Ok(placed
            .ok_or(Error::UnknownPlacedPartition(id))?
            .lights
            .clone())
    }

    /// Sets the clock of placed partition `id`'s animated pages, as [`Self::set_page_time`]
    /// sets one page's.
    pub fn set_partition_time(&mut self, id: PartitionId, seconds: f64) -> Result<()> {
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        let placed = cpu.partitions.get(id.0 as usize).and_then(Option::as_ref);
        let ranges = &placed.ok_or(Error::UnknownPlacedPartition(id))?.ranges;
        for m in cpu
            .page_motions
            .iter_mut()
            .filter(|m| ranges.contains(&m.range))
        {
            m.set_time(seconds);
        }
        Ok(())
    }

    /// Removes placed partition `id` from this frame on: its copies, lights, decals, domes and splats,
    /// whose slots and ids are handed out again once this frame has completed.
    pub fn remove_partition(&mut self, id: PartitionId) -> Result<()> {
        let placed = {
            let cpu = &mut *self.scene.cpu.lock().unwrap();
            let slot = cpu.partitions.get_mut(id.0 as usize);
            slot.and_then(Option::take)
                .ok_or(Error::UnknownPlacedPartition(id))?
        };
        self.unplace(&placed)
    }
}
