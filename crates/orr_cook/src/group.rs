//! Group static models in the common scene layout before cooking meshes.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use orr_math::{DVec3, Mat3};
use orr_pack::{Aabb, mesh::MAX_SECTIONS};

use crate::Result;
use crate::import::{Placed, Scene, SceneModel};
use crate::mesh::{self, MeshData, MeshSource};
use crate::state::Memo;

pub(crate) fn group(scene: &mut Scene, asset: &str, memo: &Memo) -> Result<()> {
    if !scene.models.iter().any(|m| m.settings.group_static) {
        return Ok(());
    }
    let mut placements = HashMap::new();
    for p in &scene.instances {
        // What a body carries moves apart from what stands beside it.
        let still = !p.alone && !p.carried && p.motion.is_none() && p.frame.is_none();
        let binding = (still && !p.placed.is_empty()).then_some((p.partition, p.placed.as_slice()));
        placements
            .entry(&p.model)
            .and_modify(|v| *v = None)
            .or_insert(binding);
    }
    let origin = [Placed {
        position: DVec3::ZERO,
        linear: Mat3::IDENTITY,
    }];
    let mut cohorts = BTreeMap::new();
    for (i, m) in scene.models.iter().enumerate() {
        if !m.settings.group_static
            || m.settings.assemblies.is_some()
            || m.subd.is_some()
            || m.groom.is_some()
            || m.skeleton.is_some()
            || m.mesh.sections().is_empty()
        {
            continue;
        }
        let (partition, copies) = match (m.partition, placements.get(&m.name)) {
            (Some(p), None) => (p, origin.as_slice()),
            (None, Some(Some(p))) => *p,
            _ => continue,
        };
        let mut key: Vec<_> = copies
            .iter()
            .map(|p| {
                (
                    p.linear.to_cols_array().map(f32::to_bits),
                    p.position.to_array().map(f64::to_bits),
                )
            })
            .collect();
        key.sort_unstable();
        cohorts
            .entry((partition, key))
            .or_insert_with(Vec::new)
            .push(i);
    }
    let mut removed = HashSet::new();
    let mut models: Vec<_> = std::mem::take(&mut scene.models)
        .into_iter()
        .map(Some)
        .collect();
    for cohort in cohorts.into_values().filter(|v| v.len() > 1) {
        let mut parts = Vec::new();
        for i in cohort {
            let mut m = models[i].take().unwrap();
            let data = m.mesh.read(asset, memo)?;
            let eligible =
                data.parts.is_none() && data.skin.is_none() && data.min_exponent.is_none();
            m.mesh = MeshSource::Data(Arc::new(data));
            if eligible {
                let b = mesh::position_bounds(&m.mesh.data().positions);
                parts.push((i, b));
            }
            models[i] = Some(m);
        }
        // Sweep one axis in common model space. Only boxes overlapping on
        // every axis can save a top-level intersection.
        let mut active: Vec<(usize, Aabb)> = Vec::new();
        parts.sort_by(|a, b| a.1.min[0].total_cmp(&b.1.min[0]));
        for (i, b) in parts {
            let item = models[i].as_ref().unwrap();
            active.retain(|&(_, a)| a.max[0] >= b.min[0]);
            let mut best = None;
            let mut saving = 0.;
            for (k, &(j, a)) in active.iter().enumerate() {
                let dest = models[j].as_ref().unwrap();
                let mut union = a;
                union.union(&b);
                let score = gain(a, b, union, dest.mesh.triangles(), item.mesh.triangles());
                if score > saving && compatible(dest, item, &union) {
                    best = Some((k, union));
                    saving = score;
                }
            }
            if let Some((k, union)) = best {
                let (j, a) = &mut active[k];
                *a = union;
                let src = models[i].take().unwrap();
                removed.insert(src.name.clone());
                let dest = models[*j].as_mut().unwrap();
                dest.materials.extend(src.materials);
                let (MeshSource::Data(dst), MeshSource::Data(src)) = (&mut dest.mesh, src.mesh)
                else {
                    unreachable!()
                };
                append(Arc::make_mut(dst), Arc::unwrap_or_clone(src));
            } else {
                active.push((i, b));
            }
        }
    }
    scene.instances.retain(|p| !removed.contains(&p.model));
    scene.models = models.into_iter().flatten().collect();
    Ok(())
}

// Estimate one saved instance test over the common projected area, less
// the extra traversal through each tree where its old box would have missed.
fn gain(a: Aabb, b: Aabb, u: Aabb, na: u64, nb: u64) -> f64 {
    if (0..3).any(|i| a.max[i] < b.min[i] || b.max[i] < a.min[i]) {
        return 0.;
    }
    let area = |b: Aabb| {
        let [x, y, z] = std::array::from_fn(|i| f64::from(b.max[i]) - f64::from(b.min[i]));
        x * y + y * z + z * x
    };
    let (a, b, u) = (area(a), area(b), area(u));
    a + b - u - (u - a) * (na as f64 + 1.).log2() - (u - b) * (nb as f64 + 1.).log2()
}

fn compatible(a: &SceneModel, b: &SceneModel, u: &Aabb) -> bool {
    if a.settings != b.settings {
        return false;
    }
    let a_step = a.settings.position_step_log2;
    let (a, b) = (a.mesh.data(), b.mesh.data());

    a.tangents.is_some() == b.tangents.is_some()
        && a.colors.is_some() == b.colors.is_some()
        && a.uvs.len() == b.uvs.len()
        && a.sections.len() + b.sections.len() <= MAX_SECTIONS
        && a.positions.len() + b.positions.len() <= u32::MAX as usize
        && mesh::bounds_exponent(u, a_step) == a_step
}

fn append(a: &mut MeshData, b: MeshData) {
    let first = a.positions.len() as u32;
    let indices = a.indices.len();
    a.positions.extend(b.positions);
    a.normals.extend(b.normals);
    if let (Some(dst), Some(src)) = (&mut a.tangents, b.tangents) {
        dst.extend(src);
    }
    if let (Some(dst), Some(src)) = (&mut a.colors, b.colors) {
        dst.extend(src);
    }
    for (dst, src) in a.uvs.iter_mut().zip(b.uvs) {
        dst.extend(src);
    }
    a.indices.extend(b.indices.into_iter().map(|i| first + i));
    a.sections.extend(b.sections.into_iter().map(|mut s| {
        s.indices.start += indices;
        s.indices.end += indices;
        s
    }));
}
