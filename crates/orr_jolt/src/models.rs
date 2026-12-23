//! The models of cooked bodies in a scene.

use std::collections::HashSet;
use std::sync::Arc;

use orr::Renderer;
use orr::math::DVec3;
use orr::scene::{
    InstanceFlags, InstanceRange, InstancesDesc, Layout, MountId, PageId, SceneWriter,
    TransformGroupId,
};

use crate::{Assembly, Follower, PhysicsAsset, Simulation};

/// How [`Simulation::show`] places the models of bodies.
#[derive(Clone, Copy, Debug)]
pub struct ShowDesc {
    /// Holds the models.
    pub mount: MountId,
    /// What the transforms are stored relative to. They lose precision far from it. See
    /// [`Simulation::move_anchor`].
    pub anchor: DVec3,
    /// The flags of every copy.
    pub flags: InstanceFlags,
    /// As [`InstancesDesc::rt_range`].
    pub rt_range: f32,
    /// As [`InstancesDesc::user_tag`].
    pub user_tag: u32,
}

/// Models that follow the bodies of assemblies, until [`Simulation::hide`].
#[must_use = "hiding it is the only way to remove its models"]
#[derive(Debug)]
pub struct Shown {
    /// The transforms of the models.
    pub group: TransformGroupId,
    /// The instances, a range for each model.
    pub instances: Vec<InstanceRange>,
}

impl PhysicsAsset {
    /// Takes the pages that show the models of bodies where they start out of the source's
    /// `layout`, for bodies whose models [`Simulation::show`] places.
    pub fn leave_out_models(&self, renderer: &Renderer, layout: &mut Layout) {
        let sources = self.info().rest_sources.iter().collect::<HashSet<_>>();
        let stays = |&page: &PageId| {
            let page = renderer.page(page);
            page.is_none_or(|page| !sources.contains(&page.info.header.source))
        };
        for partition in &mut layout.partitions {
            partition.pages.retain(stays);
            partition.posed_pages.retain(stays);
        }
    }
}

impl Simulation {
    /// Places the models of the bodies of `assemblies` in the scene `w` writes, where they follow
    /// the bodies. The assemblies must be copies of the same asset. Showing many at once costs less,
    /// because they share a transform group.
    ///
    /// Models with a skeleton stand in their rest pose. To animate one, place it yourself with the
    /// transforms of [`Self::follow`].
    pub fn show<'a>(
        &mut self,
        w: &mut SceneWriter<'_>,
        assemblies: impl IntoIterator<Item = &'a Assembly>,
        desc: &ShowDesc,
    ) -> orr::Result<Shown> {
        let mut placed = Vec::new();
        let mut assemblies = assemblies.into_iter().peekable();
        if let Some(&first) = assemblies.peek() {
            let asset = first.asset();
            let bodies = asset.info().bodies.iter().zip(0..);
            let carried = bodies
                .flat_map(|(body, index)| body.models.iter().map(move |model| (index, model)));
            let carried = carried
                .map(|(index, carried)| {
                    Ok((
                        index,
                        carried.placement,
                        w.model(desc.mount, carried.model)?,
                    ))
                })
                .collect::<orr::Result<Vec<_>>>()?;
            for assembly in assemblies {
                assert!(
                    Arc::ptr_eq(asset, assembly.asset()),
                    "the assemblies are copies of one asset"
                );
                placed.extend(carried.iter().filter_map(|&(index, local, model)| {
                    let body = assembly.body(index)?.clone();
                    Some((model, Follower { body, local }))
                }));
            }
        }
        // Copies of a model take one call.
        placed.sort_by_key(|(model, _)| model.0);
        let (models, followers): (Vec<_>, Vec<_>) = placed.into_iter().unzip();
        let group = self.follow(w, desc.anchor, &followers)?;
        let mut shown = Shown {
            group,
            instances: Vec::new(),
        };
        let mut first = 0;
        for copies in models.chunk_by(|a, b| a == b) {
            let count = copies.len() as u32;
            let placed = w.add_instances(&InstancesDesc {
                model: copies[0],
                copies: count,
                transforms: group,
                first,
                pose: None,
                material_set: None,
                flags: desc.flags,
                rt_range: desc.rt_range,
                animation_range: 0.0,
                user_tag: desc.user_tag,
            });
            match placed {
                Ok(range) => shown.instances.push(range),
                Err(error) => {
                    self.hide(w, shown);
                    return Err(error.into());
                }
            }
            first += count;
        }
        Ok(shown)
    }

    /// Removes the models that [`Self::show`] placed. The bodies stay in the world.
    pub fn hide(&mut self, w: &mut SceneWriter<'_>, shown: Shown) {
        for range in shown.instances {
            w.remove(range);
        }
        self.unfollow(w, shown.group);
    }
}
