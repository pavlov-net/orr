//! The scalps that strands grow from, by the schemas of Unreal's USD plugin: `GroomAPI` marks a
//! prim whose curves are one groom, and a `Mesh` or `SkelRoot` with `GroomBindingAPI` binds the
//! groom that `unreal:groomBinding:groom` targets, a `SkelRoot` for the first mesh under it.
//!
//! The curves stand on the mesh as the stage places both at the time read, and then move with it
//! alone: each strand follows the point of the mesh nearest to its root as a whole, with the
//! joints that pose the mesh there, unless its prim binds a skeleton itself. The groom entry keeps
//! the mesh as its [`Scalp`], a subdivision surface by its control faces.
//!
//! These warn: a binding on another type of prim, of a prim without `GroomAPI`, or for a root
//! with no mesh; a groom bound twice, which follows the first; a mesh that isn't in the model of
//! the curves, which then stay where they are; and a `unreal:groomBinding:referenceMesh` that is
//! another mesh, as the strands aren't fitted from it to the one they grow on. A mesh needs faces
//! for strands to grow on, or the import fails, but it need not be drawn.

use std::collections::HashSet;

use orr_math::{DMat3, DMat4, DVec3};
use orr_pack::groom::{Influence, Scalp};

use super::curves::blend;
use super::mesh::MeshPrim;
use super::skel::Influences;
use super::{Bound, CURVES, Importer, Stand};
use crate::bvh::Bvh;

const GROOM: &str = "unreal:groomBinding:groom";
const REFERENCE: &str = "unreal:groomBinding:referenceMesh";

/// A mesh that strands grow on, as it stands in their model.
pub(super) struct ScalpMesh {
    /// Its node.
    pub(super) node: usize,
    points: Vec<DVec3>,
    /// Counter-clockwise from outside where the model's space isn't mirrored.
    triangles: Vec<[u32; 3]>,
    /// The joints that pose its points, and its triangles to find the nearest in.
    posed: Option<(Vec<Influences>, Bvh)>,
    /// The model's space from the mesh's.
    pub(super) to_model: DMat4,
}

impl ScalpMesh {
    /// The joints that pose the point nearest to `p`, where any pose the mesh.
    pub(super) fn influences(&self, p: DVec3) -> Option<Influences> {
        let (skin, surface) = self.posed.as_ref()?;
        let near = surface.closest(p, f64::INFINITY)?;
        let corners = self.triangles[near.triangle as usize];
        Some(blend(
            skin,
            &[0, 1, 2].map(|k| (corners[k] as usize, near.weights[k])),
        ))
    }

    /// Adds the mesh to `scalp`, whose space `placing` takes the model's to.
    pub(super) fn add_to(&self, scalp: &mut Scalp, placing: DMat4) {
        let first = scalp.points.len() as u32;
        let to_scalp = |&p: &DVec3| placing.transform_point3(p).as_vec3().to_array();
        scalp.points.extend(self.points.iter().map(to_scalp));
        let mirrored = DMat3::from_mat4(placing * self.to_model).determinant() < 0.0;
        scalp
            .triangles
            .extend(self.triangles.iter().map(|&[a, b, c]| {
                let wound = if mirrored { [a, c, b] } else { [a, b, c] };
                wound.map(|i| first + i)
            }));
        let influence = |&(joints, weights): &Influences| Influence { joints, weights };
        scalp
            .skin
            .extend(self.posed.iter().flat_map(|(skin, _)| skin).map(influence));
    }
}

impl Importer<'_> {
    /// Finds the mesh that each prim of curves grows on.
    pub(super) fn find_scalps(&mut self) -> Result<(), String> {
        for n in 0..self.nodes.len() {
            if !self.applies(n, "GroomBindingAPI")? {
                continue;
            }
            let path = |n: usize| self.nodes[n].prim.path().as_str();
            let at = path(n);
            let target = |name| Ok::<_, String>(self.targets(n, name)?.into_iter().next());
            let Some(target_path) = target(GROOM)? else {
                continue;
            };
            let groom = self.by_path.get(target_path.as_str()).copied();
            let groom = match groom {
                Some(g) if self.applies(g, "GroomAPI")? => g,
                _ => {
                    self.warnings.push(format!(
                        "{at}: binds the groom {target_path}, which is no prim with GroomAPI; it \
                         binds nothing"
                    ));
                    continue;
                }
            };
            let Some(mesh) = self.scalp_of(n) else {
                self.warnings.push(format!(
                    "{at}: binds a groom, which only a mesh or a skeletal root with one does"
                ));
                continue;
            };
            let reference = target(REFERENCE)?;
            if let Some(r) = reference {
                let r = self.by_path.get(r.as_str()).and_then(|&r| self.scalp_of(r));
                if r != Some(mesh) {
                    self.warnings.push(format!(
                        "{at}: its groom's reference mesh is not {}; the strands grow on that \
                         where the stage places them, not fitted from the reference",
                        path(mesh)
                    ));
                }
            }
            for k in self.subtree(groom).filter(|&k| self.nodes[k].ty == CURVES) {
                let first = *self.scalps.entry(k).or_insert(mesh);
                if first != mesh {
                    self.warnings.push(format!(
                        "{}: grows on {} and {}; it follows the first",
                        path(k),
                        path(first),
                        path(mesh)
                    ));
                }
            }
        }
        if self.scalps.is_empty() {
            return Ok(());
        }
        let framing = self.framing()?;
        let frames = |n: usize| -> Vec<usize> {
            let above = std::iter::successors(Some(n), |&k| self.nodes[k].parent);
            above.filter(|k| framing.contains(k)).collect()
        };
        let apart = self.scalps.iter().map(|(&curves, &mesh)| (curves, mesh));
        let apart = apart.filter(|&(curves, mesh)| frames(curves) != frames(mesh));
        for (curves, mesh) in apart.collect::<Vec<_>>() {
            self.scalps.remove(&curves);
            self.warn_apart(curves, mesh);
        }
        Ok(())
    }

    /// Warns that curves node `curves` can't follow `mesh`, which it grows on.
    pub(super) fn warn_apart(&mut self, curves: usize, mesh: usize) {
        let [curves, mesh] = [curves, mesh].map(|n| self.nodes[n].prim.path().as_str());
        self.warnings.push(format!(
            "{curves}: grows on {mesh}, which is not in its model; it stays where the stage \
             places it"
        ));
    }

    /// The nodes whose subtrees cook apart from the rest: the prototypes of instancers and the
    /// selected prims.
    fn framing(&self) -> Result<HashSet<usize>, String> {
        let mut out = HashSet::new();
        let mut chosen = vec![false; self.nodes.len()];
        for (n, node) in self.nodes.iter().enumerate() {
            if node.ty == "PointInstancer" {
                let targets = self.targets(n, "prototypes")?;
                out.extend(targets.iter().filter_map(|p| self.by_path.get(p.as_str())));
            }
            let mut patterns = self.settings.models.iter();
            let selected = !node.instanced && patterns.any(|m| node.name.contains(&*m.node));
            let within = node.parent.is_some_and(|p| chosen[p]);
            if selected && !within {
                out.insert(n);
            }
            chosen[n] = selected || within;
        }
        Ok(out)
    }

    /// The mesh that a groom bound at node `n` grows on.
    fn scalp_of(&self, n: usize) -> Option<usize> {
        let mut meshes = self.subtree(n).filter(|&k| self.nodes[k].ty == "Mesh");
        match self.nodes[n].ty.as_str() {
            "Mesh" | "SkelRoot" => meshes.next(),
            _ => None,
        }
    }

    /// Mesh node `n` as what grows on it needs it, standing in a model as `at` says.
    pub(super) fn scalp(&self, n: usize, at: &Stand<'_>) -> Result<ScalpMesh, String> {
        let r = self.reader(&self.nodes[n].prim);
        let mesh = MeshPrim::shape(&r)?;
        let (skin, to_model) = self.standing(n, mesh.points.len(), at)?;
        let points: Vec<DVec3> = mesh
            .points
            .iter()
            .map(|&p| to_model.transform_point3(p))
            .collect();
        let wound = |[a, b, c]: [usize; 3]| match mesh.left_handed() {
            true => [a, c, b],
            false => [a, b, c],
        };
        let triangles: Vec<[u32; 3]> = mesh
            .triangles()
            .into_iter()
            .map(|(t, _)| wound(t).map(|i| i as u32))
            .collect();
        if triangles.is_empty() {
            return Err(format!(
                "{}: a groom grows on it, but it has no faces",
                r.path()
            ));
        }
        let posed = skin.map(|skin| {
            let corners = triangles.iter().map(|t| t.map(|i| points[i as usize]));
            (skin, Bvh::new(corners.collect()))
        });
        Ok(ScalpMesh {
            node: n,
            points,
            triangles,
            posed,
            to_model,
        })
    }

    /// How curves node `k` follows a skeleton under `SkelRoot` `root`: by its own binding, or by
    /// that of the mesh it grows on.
    pub(super) fn follows(&self, k: usize, root: usize) -> Result<Option<Bound>, String> {
        if self.under(k, root)
            && let Some(own) = self.binding(k, root)?
        {
            return Ok(Some(own));
        }
        match self.scalps.get(&k) {
            Some(&mesh) if self.under(mesh, root) => self.binding(mesh, root),
            _ => Ok(None),
        }
    }
}
