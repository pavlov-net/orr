//! USD import (`.usda`, `.usdc`, `.usdz`) through `openusd`: the composed stage's meshes as one
//! mesh per model, the UsdShade materials they bind, `PointInstancer`s as instance records, with
//! UsdSkel a skeleton and its clips ([`skel`]), and its UsdLux lights as layout light records of
//! their partitions ([`lux`]), named by their prim paths, a prototype's once per still copy, but
//! for mesh lights, whose faces' materials emit, its cameras outside instancers as layout
//! camera records ([`camera`]), its UsdPhysics bodies, colliders and joints as physics records of
//! the stage and of its models ([`physics`]), and the `BasisCurves` of each model as a groom
//! ([`curves`]), which can grow on a mesh of it ([`scalp`]), and its fields of Gaussian splats, which
//! their partitions place ([`splats`]), and its `SpatialAudio` prims as layout sound records
//! ([`audio`]). `Volume`, `NurbsCurves` and `HermiteCurves` prims are not
//! cooked: each drawn one warns.
//!
//! The stage composes its references, payloads (all loaded) and variants, with the
//! selections of [`UsdSettings::variants`] in a session layer; any composition error fails
//! the import. It knows the schemas of `openusd_schemas`, which give unauthored attributes their
//! fallbacks and say which types derive from which. Values are read at [`UsdSettings::time`].
//! The stage's `upAxis` and `metersPerUnit` (0.01 when unauthored, as USD's) turn stage space
//! into scene space (Y up, meters), and `metersPerUnit` is the length unit of displacements. A
//! prim's transform is its `UsdGeomXformable` op stack; a prim that is not Xformable has none.
//! Inactive prims (and their subtrees) are not read, and prims under a `class` or `over` are
//! read only as prototypes. An Imageable prim that is `invisible`, or has an effective purpose
//! of `guide` or `proxy`, or of `render` under a `renderVisibility` of `invisible`
//! (`UsdGeomVisibilityAPI`), is not drawn: invisibility holds for the subtree, and a prim takes
//! the purpose (`ComputePurposeInfo`) and render visibility of the nearest Imageable prim at or
//! above it that authors one. Instanceable prims are expanded.
//!
//! Models, every one in scene units and axes; a model with a skeleton stands in the skeleton's
//! space, at its origin in the model's ([`crate::skin::RigSpace`]), and its copies take it:
//! - Each `SkelRoot` is a model named after it (after its path where roots share a name), in
//!   scene space (bind space), of the skinned meshes under it (those with joint influences and a
//!   bound skeleton, as `UsdSkelCache` resolves them through `SkelBindingAPI`; a prim under the
//!   root that is not Imageable keeps
//!   every mesh below it unskinned), with its skeleton and clips per animation. `schemas.dox`
//!   makes each `skel:skeleton` binding a skeleton instance of its own, so with several under a
//!   root each is a model of the root's derived by the binding
//!   prim's path under it ([`Derived::Binding`]), whichever skeleton it binds. Its
//!   other meshes are static and cook with the rest of the stage, as do meshes outside a
//!   `SkelRoot`, whose bindings mean nothing. A prototype's skinned meshes make it such a model,
//!   its other meshes on a still joint, a binding past the first a model of the prototype's
//!   derived by the binding prim's path under it placed with it, and what a sampled xform moves
//!   among its other meshes a model [`Derived::Moved`] placed with it. One skeleton serves every
//!   copy, and its pages hold only that model's copies, which a palette per copy poses. A
//!   skeleton outside the prototype is seen from the first copy, following the common space
//!   UsdSkel's scene index defines: that copy stands at the skeleton's world pose, and the others
//!   stand off from it as they do from the first. With [`UsdSettings::parts_from_skin`] its
//!   skinned meshes cook as rigid parts, one per joint, instead of a skin, and the instances
//!   of an instancer with Unreal's `NaniteAssemblySkelBindingAPI`, under a
//!   `NaniteAssemblyRootAPI` prim of `meshType` `skeletalMesh` whose `skeleton` it skins, join
//!   it as rigid parts on the joints they bind, and place no copies. Without such a root, or
//!   under one of `meshType` `staticMesh`, the instances are copies, with a warning. These fail:
//!   a point or instance that follows more than one joint, a bound joint no name or path
//!   names, a name two joints share, an assembled instancer that moves or that another
//!   instancer copies, a prototype holding an instancer, volume, sound or light, a prototype
//!   skeleton bound to an animation, an object space normal map or displacement on a bound
//!   prototype, and a cage that would take parts.
//! - What moves by an xform sampled over time, where a sample differs from the first: every mesh
//!   drawn under such a prim. In the rest of the stage each rig of them is a model of its own in
//!   scene space, named after its first joint (after its path, or its node, if a model other
//!   than a rig of that joint has the name), unless it is all its partition's rest holds; one
//!   prim heads a rig in each partition whose rest it moves, named for a partition held by a
//!   group by [`Derived::Partition`]. A selected model or a prototype keeps its own, with one
//!   skeleton. Prims become joints as glTF nodes do ([`crate::skin`]), and a rig cooks as rigid
//!   parts, one per joint, part 0 on a still joint, unless a subdivision cage in it takes its
//!   joints by skinning. Its one clip is `xform`. Every clip of the stage, this one and each
//!   `SkelAnimation`'s, runs over the stage's one timeline, from the first sample of a moving
//!   xform, moving instancer or `SkelAnimation` to the last, so that its clips keep time. A
//!   `Skeleton` under
//!   such a prim keeps its model, with the prims above it as joints, and each of its clips
//!   holds them too, beside an `xform` clip without a `SkelAnimation`.
//! - An instancer whose own attributes move its instances cooks to animated pages: per interval
//!   between the samples of `positions`, orientations, `scales`, `protoIndices`, `ids` and
//!   `invisibleIds`, a row per instance that carries it to the next ([`InstanceState`]). A copy
//!   is a slot of one prototype and index, as USD interpolates by index, and has no row where a
//!   sample has no such instance, so `ids` and counts step at the lower sample, unlike what
//!   interpolates between them. A rate that survives alignment holds all three at their lower
//!   samples; without one, values interpolate unless samples differ in length. A time whose
//!   arrays disagree in length, or with a `protoIndices` entry past the prototypes, holds no
//!   instances, as USD refuses that call alone, and the instancer stands again at the next good
//!   sample. USD defines no non-finite value and no format here carries one, so that instance
//!   alone is skipped there. Both warn, at any time and for an instancer that holds still as well.
//!   Before the first sample and after the last, rates extrapolate and all else clamps.
//!   `motion:velocityScale`
//!   is deprecated and not read. Every copy shares its prototype's model, and a kernel poses
//!   them each frame by [`orr_pack::instance::motion_transform`]; the page's clock runs on the
//!   timeline of the stage's clips. An instancer under one that moves this way stays where the
//!   time read puts it, with a warning.
//! - What a sampled xform moves above an instancer takes its copies along: the rig of those prims
//!   holds the instancer, and its records stand in the bind space of the rig's nearest joint, on
//!   pages of their own that name the joint (`InstancePageHeader::frame_skeleton`), so one
//!   palette entry poses them all. Copies still share their prototype's model and BLAS, and
//!   skinned copies its skeleton, with a palette per copy. A rig of nothing else is a skeleton and
//!   its clips with no model of its own. An instancer under a prim that moves inside a prototype
//!   stays where the time read puts it, with a warning: its copies would need a frame per copy
//!   of the outer prototype.
//! - Each prototype of a `PointInstancer` is a model named after its root prim (after its path
//!   if another model has the name, and [`Derived::Prototype`] of that if one has the path too).
//!   The root's own transform is part of the model, as is
//!   what each prim under it adds, up to any prim that resets the transform stack. Only the
//!   prototype's own subtree decides what is hidden, and a prototype with nothing to draw
//!   places nothing. The instancer's `positions`, `orientations` (`orientationsf` where its
//!   first value is not empty), `scales` and `protoIndices` place it, without the instances
//!   whose `ids` are in `invisibleIds` or `inactiveIds`, as
//!   [`crate::import::Scene::instances`]. Where `velocities` or `angularVelocities` bracket
//!   the time at the samples of the values they move, those extrapolate from the lower sample
//!   (with `accelerations` likewise) and neither value interpolates. An instancer under a
//!   prototype is placed by each copy of it. Prims under an instancer are cooked only as
//!   prototypes; one elsewhere that is defined also draws where it stands. A transform that
//!   collapses an axis is not a placement: the prototype is cooked once per such linear
//!   transform with it applied, as a model [`Derived::Baked`] of it, placed by translation alone.
//! - What a UsdPhysics body carries is a model of its own, up to the next body below: the meshes
//!   drawn under its prim that no sampled xform moves. In the rest of the stage it is named after
//!   the body's prim (after its path where bodies share the name or another model has it, or its
//!   node), and by [`Derived::Partition`] for a partition other than the body's. In a prototype or
//!   a selected prim it is a model of theirs, [`Derived::Body`] by the body's path under them,
//!   unless the body is that prim itself. Instance pages place it where the body starts, from
//!   sources the physics entry lists as
//!   [`rest_sources`](orr_pack::physics::PhysicsInfo::rest_sources), and so they do the copies
//!   of an instancer under a body. An instancer that isn't drawn is read for the physics of its
//!   prototypes alone. An instancer that joins a skin as rigid parts leaves out the physics of
//!   its prototypes, with a warning.
//! - Without [`UsdSettings::models`], the rest of the stage is one model per partition
//!   ([`UsdSettings::groups`]), in scene space. Every other model in scene space that no
//!   instancer places belongs to a partition too: a `SkelRoot`'s model to its prim's, a rig's
//!   to the partition whose rest it moves.
//!   With it, each prim whose name contains a pattern (and has no selected ancestor) is a
//!   model holding its subtree, framed by the prim, and placed once where the prim stands, in
//!   the prim's partition, as an instancer places a prototype: what moves the prim, at or above
//!   it, is a rig its copy hangs from, and a transform that is no placement bakes a model
//!   beside the selected one. Meshes and splats outside every model are not
//!   cooked.
//!
//! Meshes are [`mesh`] lists. A mesh with a `subdivisionScheme` other than `none` (USD's
//! fallback is `catmullClark`) is a subdivision cage: [`Subdivision::Hull`] cooks its
//! control faces as they are, [`Subdivision::Cage`] cooks the model's cages as one
//! subdivision cage entry (every cage of a model shares its `interpolateBoundary`,
//! `faceVaryingLinearInterpolation` and `triangleSubdivisionRule`), and
//! [`Subdivision::Refined`] cooks its limit surface as triangles ([`mesh::MeshPrim::refined`]).
//! A mesh of the `loop` scheme fails the import as a cage entry, which holds Catmull-Clark
//! surfaces alone. A cage's uv sets and the primvars its materials read through the vertex color
//! stream come out of the tessellator by their interpolation ([`mesh::CageBuilder`]), and the
//! triangles hold them as the surface has them. Authored `normals`, and the tangent and binormal
//! primvars a material names, are not read on a surface that subdivision smooths, which defines
//! its own.
//! Faces take the material of their `GeomSubset` of family `materialBind`, else of the
//! mesh: the `Material` `ComputeBoundMaterial` resolves for the `full` purpose, through direct
//! and collection bindings, `bindMaterialAs` and the binding's target, counting bindings on
//! prims without `MaterialBindingAPI` as USD does by default, which one warning of the stage
//! counts; a binding to another type of prim, and a collection binding to a collection not
//! applied, bind nothing, with a warning. Materials map as [`crate::shading`] lists and are
//! named by their prim path ([`MaterialBase::Path`]), [`MaterialBase::Default`] for unbound
//! faces; faces of a `doubleSided` mesh take a double-sided copy ([`Variant::DoubleSided`]).
//! Meshes that differ in what they hold for a material's primvar readers take a copy each
//! ([`Variant::Primvars`]), as do those that differ in `primvars:karma:object:dielectricpriority`,
//! by which Karma, whose lowest number wins, settles which of two overlapping dielectrics is there
//! ([`Material::priority`]). A mesh light with a face bound to no `Material` fails the import, as
//! does a mesh bound to a material of hair, which only curves have.
//! What sound takes a material to be made of comes from its `orr:sound`, its SimReady label or its
//! name ([`sound`]).

mod audio;
mod camera;
mod curves;
mod lux;
mod mesh;
mod physics;
mod read;
mod scalp;
mod shade;
mod skel;
mod splats;

use std::cell::RefCell;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use openusd::usd::PathRule;
use openusd::{ar, sdf, tf, usd, vt};
use openusd_schemas::geom::{
    self, ImageableExt, ImageableSchema, PointBasedSchema, PointInstancerSchema, Purpose,
    PurposeVisibility, SubsetSchema, UpAxis, Visibility,
};
use openusd_schemas::shade as usd_shade;
use openusd_schemas::skel as usd_skel;
use orr_math::{Affine3, DMat3, DMat4, DQuat, DVec3, DVec4};
use orr_pack::instance::MotionRow;
use orr_pack::layout::{Attribute, AttributeValue, CameraSource, Group, NamedLight, PlacedSound};
use orr_pack::material::Material;
use orr_pack::names::{self, Derived, MaterialBase, MaterialName, ModelBase, ModelName, Variant};
use orr_pack::skeleton::{NO_PARENT, SkeletonInfo, Trs};
use orr_pack::{AssetId, Hash32};
use serde::Deserialize;

use crate::cache::Cache;
use crate::import::{
    NodeSelect, Placed, PlacedModel, Scene, SceneDome, SceneGroom, SceneMaterial, SceneModel,
    ScenePartition, SceneSkeleton, SceneSubd, collapses, placement, placements,
};
use crate::instances::InstanceMotion;
use crate::key;
use crate::mesh::{MeshData, MeshSettings, MeshSource, PartData, Pivots, SectionData, Skin};
use crate::patch::{self, MaterialPatch, MeshPatch};
use crate::recording::{self, Recording, Recordings};
use crate::shading::{self, Face, VertexRead};
use crate::shading_model::ShadingModel;
use crate::skin::{self, Channel, ClipSettings, ClipSource, Rig, RigSpace, Rigging};
use crate::sound::{self, Said};
use crate::splats::SceneSplats;
use crate::subd::SubdSettings;
use crate::texture::material::{ImageData, ImageFile, ImageTile, Layer, TextureRules};
use crate::texture::tiles::udim_cell;
use crate::{Error, Result};
use splats::Particles;

use curves::{CurvesPrim, PrimStrands, StrandBuilder};
use mesh::{
    CageBuilder, DrawnFacts, FaceFrame, FaceUvs, Faces, MeshPrim, Placing, Shape, Welder, Worn,
};
pub use physics::PhysicsSettings;
use physics::{Base, Carries, Rigs, Site, SitePrim, Within};
use read::{PrimReader, Primvar, Reads, Recorder};
use scalp::ScalpMesh;

/// How a USD stage cooks.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UsdSettings {
    /// Prims that become models; empty makes the whole stage one model.
    pub models: Vec<NodeSelect>,
    /// How every model's mesh cooks, before [`Self::mesh_overrides`].
    pub mesh: MeshSettings,
    /// Applied in order to the mesh of every model whose prim name contains the pattern.
    pub mesh_overrides: Vec<(String, MeshPatch)>,
    /// How the stage's textures cook.
    pub textures: TextureRules,
    /// Applied in order to every material whose prim name contains the pattern.
    pub material_overrides: Vec<(String, MaterialPatch)>,
    /// Variant selections the stage composes with.
    pub variants: Vec<VariantSelection>,
    /// What meshes with a subdivision scheme other than `none` cook to.
    pub subdivision: Subdivision,
    /// Refinement of cages with [`Subdivision::Cage`].
    pub subd: SubdSettings,
    /// The farthest the triangles of a [`Subdivision::Refined`] mesh lie from its limit surface, m,
    /// in the largest copy that the stage draws at the time read: a smaller distance takes more of
    /// them.
    pub subdivision_error: f64,
    /// Time code values are read at; the stage's start time code without it (0 when the
    /// stage authors none).
    pub time: Option<f64>,
    /// The mesh primvar of uv set 0, which shader primvar readers name.
    pub uv: String,
    /// The mesh primvar of uv set 1, which MaterialX nodes read at `index` 1. A primvar that a
    /// texture's coordinates name needs no mention here: it takes a set its material leaves free.
    pub uv1: Option<String>,
    /// How skeletal and xform animation is resampled into clips.
    pub clips: ClipSettings,
    /// A `SkelRoot`'s skinned meshes cook as rigid parts instead, as glTF's
    /// [`GltfSettings::parts_from_skin`](crate::GltfSettings::parts_from_skin) does: every point
    /// follows one joint (one influence of non-zero weight, as a rigid binding of constant
    /// interpolation gives every point), its part is that skeleton joint, pivoted at the joint's
    /// bind position, and the mesh keeps no skin attributes. The skeleton still cooks, up to
    /// [`MAX_JOINTS`](orr_pack::skeleton::MAX_JOINTS) joints rather than the 256 a skin can name,
    /// with a still joint 0 of its own, since the renderer does not pose part 0; a prototype's
    /// meshes that bind no skeleton stand on it. The instances an instancer binds to the
    /// skeleton's joints with Unreal's Nanite assembly schemas join the model on those joints.
    pub parts_from_skin: bool,
    /// Collections whose members cook into partitions of their own, in the layout
    /// ([`orr_pack::layout`]): group `k` of the layout is `groups[k]`.
    pub groups: Vec<GroupSpec>,
    /// How the stage's UsdPhysics prims cook.
    pub physics: PhysicsSettings,
    /// The farthest the strands of a `BasisCurves` prim stand off from its curves, m: they are
    /// straight between their points, and a smaller distance takes more of those.
    pub strand_error: f64,
}

/// A collection that makes a group of the layout.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupSpec {
    /// Absolute path of the prim that applies the collection, such as `/World/Layers/Night`.
    pub prim: String,
    /// The collection's instance name: `members` for `collection:members`.
    pub collection: String,
    /// Namespaces of the prim's authored attributes the group carries, such as `dataLayer`.
    #[serde(default)]
    pub attributes: Vec<String>,
}

impl Default for UsdSettings {
    fn default() -> Self {
        Self {
            models: Vec::new(),
            mesh: MeshSettings::default(),
            mesh_overrides: Vec::new(),
            textures: TextureRules::default(),
            material_overrides: Vec::new(),
            variants: Vec::new(),
            subdivision: Subdivision::default(),
            subd: SubdSettings::default(),
            subdivision_error: 1e-4,
            time: None,
            uv: "st".into(),
            uv1: None,
            clips: ClipSettings::default(),
            parts_from_skin: false,
            groups: Vec::new(),
            physics: PhysicsSettings::default(),
            strand_error: 1e-4,
        }
    }
}

impl UsdSettings {
    /// Fails for a setting out of its range.
    pub(crate) fn check(&self) -> Result<(), String> {
        self.clips.check()?;
        if self.physics.cook {
            self.physics.check()?;
        }
        let error = self.subdivision_error;
        if !(error.is_finite() && error > 0.0) {
            return Err(format!(
                "subdivision_error is {error}, not a length above 0"
            ));
        }
        Ok(())
    }

    /// The primvars of the uv sets, by set.
    fn uv_sets(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.uv.as_str()).chain(self.uv1.as_deref())
    }
}

/// A variant selection on one prim.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VariantSelection {
    /// Absolute prim path, such as `/World/Tree`.
    pub prim: String,
    /// The variant set, such as `modelingVariant`.
    pub set: String,
    /// The variant the set selects.
    pub selection: String,
}

/// What a subdivision cage cooks to.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Subdivision {
    /// The control faces, as polygons.
    #[default]
    Hull,
    /// The cage as a subdivision surface, which the renderer cuts into triangles each frame as
    /// finely as the view needs, and which may move and change its shape. A mesh of the `loop`
    /// scheme fails the import.
    Cage,
    /// The limit surface as a mesh like any other, with its levels of detail: the cook cuts it
    /// into triangles that lie within [`UsdSettings::subdivision_error`] of it.
    Refined,
}

/// The type of the prims that cook as strands.
const CURVES: &str = "BasisCurves";

/// The clip of a stage's xforms, which have no animation prim to name them.
const XFORM_CLIP: &str = "xform";

/// The stage's one timeline, from the first sample of what moves on it (a sampled xform, an
/// instancer whose instances move, a `SkelAnimation`) to the last: every clip and animated page
/// of the stage runs on it, from its start. USD holds a value before its first sample and after
/// its last, so a source that starts late or ends early holds there. Where nothing moves, it is
/// the stage's first time code alone, 0 where the stage states none.
#[derive(Clone, Copy)]
pub(super) struct Timeline {
    /// Time codes of its ends.
    first: f64,
    last: f64,
    per_second: f64,
}

impl Timeline {
    /// Seconds from its start to time code `t`.
    pub(super) fn seconds(&self, t: f64) -> f64 {
        (t - self.first) / self.per_second
    }

    /// The span clips resample over, from its start: `(0, length)` in seconds.
    pub(super) fn span(&self) -> (f64, f64) {
        (0.0, self.seconds(self.last))
    }
}

/// The warning of a drawn prim of type `ty` that does not cook: a `Volume`, which no layout record
/// can place or give a medium, curves of other types than [`CURVES`], and particles that are no
/// splats ([`splats`]).
fn dropped(node: &Node) -> Option<String> {
    let (path, ty) = (node.prim.path().as_str(), node.ty.as_str());
    let why = match ty {
        "Volume" => ", as the layout holds no volume placement or medium",
        "NurbsCurves" | "HermiteCurves" => "; BasisCurves are",
        _ if node.particles == Particles::Other => {
            " without positions and a Gaussian ellipsoid kernel"
        }
        _ => return None,
    };
    Some(format!("{path}: {ty} prims are not cooked{why}"))
}

/// A joint's inverse bind from its bind pose: the identity where that collapses an axis, which
/// leaves the joint's own space as bind space.
fn inverse_bind(m: DMat4) -> DMat4 {
    match collapses(DMat3::from_mat4(m)) {
        true => DMat4::IDENTITY,
        false => m.inverse(),
    }
}

/// A group attribute's value, its numbers as [`read::integers`] and [`read::numbers`] read
/// them; `None` for a value of no attribute value type.
fn attribute_value(v: vt::Value) -> Option<AttributeValue> {
    use AttributeValue as A;
    use vt::Value as V;
    fn elements<const N: usize>(v: &vt::Value) -> Option<Vec<[f64; N]>> {
        Some(read::numbers(v)?.as_chunks::<N>().0.to_vec())
    }
    fn element<const N: usize>(v: &vt::Value) -> Option<[f64; N]> {
        read::numbers(v)?.try_into().ok()
    }
    // USD's integer vectors are of `int`, which an `f64` holds exactly.
    fn ints<const N: usize>(v: &vt::Value) -> Option<Vec<[i32; N]>> {
        let wide = elements::<N>(v)?;
        Some(wide.into_iter().map(|e| e.map(|x| x as i32)).collect())
    }
    fn quats(v: &vt::Value) -> Option<Vec<DQuat>> {
        Some(elements::<4>(v)?.iter().map(|q| read::quat(q)).collect())
    }
    let one = |v: Option<Vec<f64>>| v.map(|v| v[0]);
    Some(match &v {
        V::Bool(b) => A::Bool(*b),
        V::BoolVec(b) => A::BoolArray(b.clone()),
        V::Uchar(_) | V::Int(_) | V::Uint(_) | V::Int64(_) => A::Int(read::integers(&v)?[0]),
        V::UcharVec(_) | V::IntVec(_) | V::UintVec(_) | V::Int64Vec(_) => {
            A::IntArray(read::integers(&v)?)
        }
        V::Uint64(u) => A::Uint64(*u),
        V::Uint64Vec(u) => A::Uint64Array(u.clone()),
        V::Half(_) | V::Float(_) | V::Double(_) | V::TimeCode(_) => {
            A::Float(one(read::numbers(&v))?)
        }
        V::HalfVec(_) | V::FloatVec(_) | V::DoubleVec(_) | V::TimeCodeVec(_) => {
            A::FloatArray(read::numbers(&v)?)
        }
        V::Vec2h(_) | V::Vec2f(_) | V::Vec2d(_) => A::Float2(element(&v)?),
        V::Vec3h(_) | V::Vec3f(_) | V::Vec3d(_) => A::Float3(element(&v)?),
        V::Vec4h(_) | V::Vec4f(_) | V::Vec4d(_) => A::Float4(element(&v)?),
        V::Vec2hVec(_) | V::Vec2fVec(_) | V::Vec2dVec(_) => A::Float2Array(elements(&v)?),
        V::Vec3hVec(_) | V::Vec3fVec(_) | V::Vec3dVec(_) => A::Float3Array(elements(&v)?),
        V::Vec4hVec(_) | V::Vec4fVec(_) | V::Vec4dVec(_) => A::Float4Array(elements(&v)?),
        V::Vec2i(_) => A::Int2(ints(&v)?[0]),
        V::Vec3i(_) => A::Int3(ints(&v)?[0]),
        V::Vec4i(_) => A::Int4(ints(&v)?[0]),
        V::Vec2iVec(_) => A::Int2Array(ints(&v)?),
        V::Vec3iVec(_) => A::Int3Array(ints(&v)?),
        V::Vec4iVec(_) => A::Int4Array(ints(&v)?),
        V::Quath(_) | V::Quatf(_) | V::Quatd(_) => A::Quat(quats(&v)?[0]),
        V::QuathVec(_) | V::QuatfVec(_) | V::QuatdVec(_) => A::QuatArray(quats(&v)?),
        V::Matrix2d(m) => A::Matrix2(m.0),
        V::Matrix3d(m) => A::Matrix3(m.0),
        V::Matrix4d(m) => A::Matrix4(m.0),
        V::Matrix2dVec(m) => A::Matrix2Array(m.iter().map(|m| m.0).collect()),
        V::Matrix3dVec(m) => A::Matrix3Array(m.iter().map(|m| m.0).collect()),
        V::Matrix4dVec(m) => A::Matrix4Array(m.iter().map(|m| m.0).collect()),
        V::String(t) => A::String(t.clone()),
        V::StringVec(t) => A::StringArray(t.clone()),
        V::Token(t) => A::Token(t.as_str().to_owned()),
        V::TokenVec(t) => A::TokenArray(t.iter().map(|t| t.as_str().to_owned()).collect()),
        V::AssetPath(a) => A::Asset(a.authored_path.clone()),
        V::AssetPathVec(a) => A::AssetArray(a.iter().map(|a| a.authored_path.clone()).collect()),
        V::PathExpression(e) => A::PathExpression(e.to_string()),
        V::PathExpressionVec(e) => {
            A::PathExpressionArray(e.iter().map(ToString::to_string).collect())
        }
        _ => return None,
    })
}

/// One prim of the traversal.
struct Node {
    prim: usd::Prim,
    parent: Option<usize>,
    /// One past the last node of the prim's subtree, which follows the prim.
    end: usize,
    /// Scene space (Y up, meters) from the prim's space.
    world: DMat4,
    /// The prim's own transform.
    local: DMat4,
    /// `local` starts from the stage, not the parent.
    reset: bool,
    ty: String,
    particles: Particles,
    /// Of type `SpatialAudio`, or one that derives from it.
    sound: bool,
    name: String,
    /// Under a `PointInstancer`, or a `class` or `over` (or one): cooked only as a prototype.
    instanced: bool,
    /// Its transform stack, whose `times` are empty for a prim that holds still.
    stack: read::Stack,
    /// What it and the prims above it say of whether it is drawn.
    shown: Shown,
    /// A body whose consumer moves it from where the time read puts it, whatever xforms are
    /// sampled at or above it.
    free: bool,
}

impl Node {
    /// Whether it is a mesh, or curves that cook as strands.
    fn is_geometry(&self) -> bool {
        matches!(self.ty.as_str(), "Mesh" | CURVES)
    }

    /// Its transform holds time samples.
    fn sampled(&self) -> bool {
        !self.stack.times.is_empty()
    }
}

/// What a prim and the prims above it say of whether it is drawn: `UsdGeomImageable`'s
/// visibility, purpose and `UsdGeomVisibilityAPI` render visibility, which only Imageable prims
/// state. A prim that is not drawn may still be read, as a skeleton or animation.
#[derive(Clone, Copy, Default)]
struct Shown {
    /// `invisible` here or above.
    invisible: bool,
    purpose: geom::PurposeInfo,
    /// The nearest authored `renderVisibility`, which only VisibilityAPI states.
    render: Option<PurposeVisibility>,
}

impl Shown {
    /// Not drawn: invisible, of purpose `guide` or `proxy`, or of purpose `render` with render
    /// visibility `invisible`.
    fn hidden(self) -> bool {
        self.invisible
            || match self.purpose.purpose {
                Purpose::Default => false,
                Purpose::Guide | Purpose::Proxy => true,
                Purpose::Render => self.render == Some(PurposeVisibility::Invisible),
            }
    }
}

/// One model being assembled.
struct Building {
    /// [`ModelName::WHOLE`] for the part of the stage no instancer places that partition 0
    /// holds, [`ModelBase::Partition`] for another partition's.
    name: ModelName,
    /// The node that frames the model, in scene units and axes, a selected prim or a body; scene
    /// space without one.
    frame: Option<usize>,
    /// [`Self::frame`] is a prim [`UsdSettings::models`] selects.
    chosen: bool,
    /// Holds skinned meshes, in bind space.
    skinned: bool,
    /// The node of the prim a skeletal root model holds.
    root: Option<usize>,
    /// The root node of the prototype the model holds.
    prototype: Option<usize>,
    /// The instancer of its first copy, and scene space from the model at that copy.
    first_copy: Option<(usize, DMat4)>,
    skeleton: Option<usize>,
    /// Its skeleton among those of rigs.
    rig_skeleton: Option<usize>,
    /// Bind position per joint of a model of rigid parts.
    pivots: Option<Vec<[f32; 3]>>,
    /// [`SceneModel::partition`].
    partition: Option<usize>,
    /// The top prim of the rig the model was made for, out of the rest of the stage.
    rig_top: Option<usize>,
    welder: Welder,
    cage: CageBuilder,
    strands: StrandBuilder,
}

impl Building {
    fn new(
        name: ModelName,
        frame: Option<usize>,
        root: Option<usize>,
        partition: Option<usize>,
    ) -> Self {
        Self {
            name,
            frame,
            chosen: false,
            partition,
            rig_top: None,
            skinned: root.is_some(),
            root,
            prototype: None,
            first_copy: None,
            skeleton: None,
            rig_skeleton: None,
            pivots: None,
            welder: Welder::default(),
            cage: CageBuilder::default(),
            strands: StrandBuilder::default(),
        }
    }

    /// The model of the part of the stage no instancer places that partition `p` holds.
    fn rest(p: usize) -> Self {
        let name = match p {
            0 => ModelName::WHOLE,
            p => ModelName::new(ModelBase::Partition(p as u32)),
        };
        Self::new(name, None, None, Some(p))
    }

    fn is_empty(&self) -> bool {
        self.welder.groups.values().all(Vec::is_empty)
            && self.cage.is_empty()
            && self.strands.is_empty()
    }
}

/// The scene materials a mesh prim binds.
struct Bindings {
    /// The mesh's.
    base: usize,
    /// Each `GeomSubset` of family `materialBind` that holds faces: its path, the faces it holds
    /// and their material.
    subsets: Vec<(String, Vec<i32>, usize)>,
}

impl Bindings {
    fn materials(&self) -> impl Iterator<Item = usize> {
        std::iter::once(self.base).chain(self.subsets.iter().map(|s| s.2))
    }
}

/// The primvars a material's tangent frame reads: PS `frame:tangentsPrimvarName`,
/// `frame:binormalsPrimvarName` and `frame:stPrimvarName`.
#[derive(Clone)]
struct Frame {
    tangents: String,
    binormals: String,
    /// The uv set it follows.
    set: usize,
    /// Or this primvar outside the uv sets, on the meshes that hold it.
    st: Option<String>,
    /// The primvars of its material's uv sets, one or two.
    sets: Vec<String>,
    /// The primvars its material reads through the vertex color stream.
    vertex: Vec<VertexRead>,
}

/// How a prim follows a skeleton under a `SkelRoot`.
struct Bound {
    /// The node that binds it: the prim's own, or that of the mesh it grows on.
    node: usize,
    skeleton: sdf::Path,
    /// Where `skel:skeleton` is authored.
    site: usize,
    /// The binding properties it inherits.
    query: usd_skel::SkinningQuery,
    /// Its joint indices and weights at the time read, one run for every point or, constant,
    /// one for all.
    influences: usd_skel::JointInfluences,
}

/// What decides how a prim's points stand in the model that holds it.
struct Stand<'a> {
    model: &'a Building,
    /// The skeleton it binds.
    bound: Option<&'a Bound>,
    /// The model's skeleton, or its rig.
    skeleton: Option<&'a skel::Skel>,
    rig: Option<&'a skel::PrimRig>,
}

/// The skeleton of a skeletal root's model, from what the meshes of the model bind.
struct RootSkeleton {
    /// The prim path of the skeleton.
    path: String,
    skel: skel::Skel,
    space: RigSpace,
    /// The skeletal root.
    root: usize,
    /// [`Building::prototype`] of the model.
    prototype: Option<usize>,
    /// The prims that bind it.
    sites: Vec<usize>,
    model: ModelName,
}

/// The models being assembled, the models their meshes go to and the meshes drawn.
struct Assembly<'a> {
    models: &'a mut Vec<Building>,
    holders: &'a mut Vec<Vec<(usize, DMat4)>>,
    meshes: &'a mut Vec<(usize, usize)>,
}

/// How far past its largest value the stream keeps room for a cage's or curves' primvar: a patch
/// near an extraordinary point approximates the limit surface, which stays in the hull of the
/// cage, and can pass it, as a Catmull-Rom curve passes its points. A power of two more leaves
/// every mantissa as it is.
const SMOOTH_COLOR_REACH: f64 = 2.0;

/// Warnings, each once: what is read for several materials, meshes or copies warns alike for
/// each.
#[derive(Default)]
struct Warnings {
    list: Vec<String>,
    seen: HashSet<String>,
}

impl Warnings {
    fn push(&mut self, warning: String) {
        if self.seen.insert(warning.clone()) {
            self.list.push(warning);
        }
    }
}

impl Extend<String> for Warnings {
    fn extend<I: IntoIterator<Item = String>>(&mut self, warnings: I) {
        warnings.into_iter().for_each(|w| self.push(w));
    }
}

/// Drops what `nodes` names again.
fn keep_once(nodes: &mut Vec<usize>) {
    let mut met = HashSet::new();
    nodes.retain(|&n| met.insert(n));
}

/// `UsdTimeCode::SafeStep`: past rounding at any time code a stage holds.
const SAFE_STEP: f64 = f64::EPSILON * 1e7;

/// Where an attribute's samples stand around a time ([`Importer::samples_around`]).
#[derive(Copy, Clone, PartialEq)]
struct Around {
    /// What it reads there, without interpolating.
    sample: f64,
    lower: f64,
    upper: f64,
}

/// An instance from a time until the next sample: [`MotionRow`] in double precision, in the
/// instancer's space, with rates in seconds.
#[derive(Copy, Clone, PartialEq)]
struct InstanceState {
    /// Its index in the instancer's arrays.
    index: usize,
    /// Index into the instancer's prototypes.
    proto: usize,
    position: DVec3,
    velocity: DVec3,
    acceleration: DVec3,
    rotation: DQuat,
    /// Degrees a second, its direction the axis.
    spin: DVec3,
    scale: DVec3,
    growth: DVec3,
}

impl InstanceState {
    /// Where it stands at the time it was read.
    fn transform(&self) -> DMat4 {
        DMat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }

    fn is_finite(&self) -> bool {
        let vectors = [
            self.position,
            self.velocity,
            self.acceleration,
            self.spin,
            self.scale,
            self.growth,
        ];
        self.rotation.as_quat().is_finite() && vectors.iter().all(|v| v.as_vec3().is_finite())
    }

    fn holds_still(&self) -> bool {
        [self.velocity, self.acceleration, self.spin, self.growth]
            .iter()
            .all(|&v| v == DVec3::ZERO)
    }

    /// Its row, the position from `anchor`.
    fn row(&self, anchor: DVec3) -> MotionRow {
        let three = |v: DVec3| v.as_vec3().to_array();
        MotionRow {
            position: three(self.position - anchor),
            velocity: three(self.velocity),
            acceleration: three(self.acceleration),
            rotation: self.rotation.normalize().as_quat().to_array(),
            spin: three(self.spin),
            scale: three(self.scale),
            growth: three(self.growth),
        }
    }
}

/// An attribute's values from a time on: the lower sample, and to interpolate, the upper one with
/// how far the time stands between them and the seconds they span.
struct Sampled {
    lower: Vec<f64>,
    upper: Option<(Vec<f64>, f64, f64)>,
}

/// The instances of an instancer that move by its own attributes.
struct Motion {
    /// Time codes each interval starts at.
    times: Vec<f64>,
    /// Prototype and index of each instance, whatever its id: a copy of one prototype.
    slots: Vec<(usize, usize)>,
    /// Per interval a row per slot, its position from the slot's `rest`.
    rows: Vec<MotionRow>,
    /// Per slot, how it stands at the time the stage is read, else at its first interval.
    rest: Vec<InstanceState>,
}

/// A copy of a prototype's mesh that an instancer binds to a joint with Unreal's
/// `NaniteAssemblySkelBindingAPI`, which joins its assembly's skeletal model.
struct Pinned {
    /// Model space from the mesh's space, in the bind pose.
    transform: DMat4,
    /// The joint it binds, by name or path ([`skel::Skel::bound_joint`]).
    joint: Rc<str>,
    instancer: usize,
    /// The instance's index in the instancer's arrays.
    index: usize,
}

/// Where [`Importer::place`] puts an instancer's copies.
struct Placer<'a> {
    models: &'a mut Vec<Building>,
    instancing: &'a mut Instancing,
    /// The instancers being placed.
    above: &'a mut Vec<usize>,
    /// Scene space from the instancer's as the time read puts it, also under a joint.
    world: DMat4,
    /// The joint they hang from.
    frame: Option<RigJoint>,
    /// The partition of the instancer placed from the stage.
    partition: usize,
    /// What entries name the instancer: its path, from the copy that holds it where it has one.
    path: String,
    /// The body that holds the instancer, its space from the instancer's.
    within: Option<Within>,
    /// Its copies are drawn; without that it places physics alone.
    drawn: bool,
}

/// The joint of a rig: the model that holds the rig, and the joint.
type RigJoint = (usize, u16);

/// Whether model `m` is named by `base` or derives from a model it names.
fn taken(m: &Building, base: &ModelBase) -> bool {
    m.name.base() == base
}

/// Gives model `m` its `k`th baked model, which holds its meshes with `linear` applied.
fn bake_model(
    models: &mut Vec<Building>,
    holders: &mut [Vec<(usize, DMat4)>],
    m: usize,
    k: usize,
    linear: DMat4,
) {
    holders[m].push((models.len(), linear));
    let name = models[m].name.with(Derived::Baked(k as u32));
    let (prototype, skel_root) = (models[m].prototype, models[m].root);
    let (first_copy, partition) = (models[m].first_copy, models[m].partition);
    let chosen = models[m].chosen;
    let baked = models.push_mut(Building::new(name, models[m].frame, None, partition));
    baked.chosen = chosen;
    baked.prototype = prototype;
    baked.root = skel_root;
    baked.first_copy = first_copy;
}

/// A model that stands where its prim does.
struct Framed {
    model: usize,
    /// The node of the prim, a selected one or a body, and its partition.
    node: usize,
    partition: usize,
}

/// The model of a skeletal root that a body carries.
struct CarriedRoot {
    model: usize,
    /// The nodes of the root and the body.
    root: usize,
    body: usize,
}

/// Where copies of a model go: the joint they hang from or the body that carries them, and the
/// partition of [`Importer::partitions`] that holds them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Dest {
    frame: Option<RigJoint>,
    partition: usize,
    body: Option<SitePrim>,
}

/// Placements of a model, and how they move over time.
struct Copies {
    dest: Dest,
    placed: Vec<Placed>,
    motion: Option<Arc<InstanceMotion>>,
    /// The body that carries each, by its site and node, if bodies do.
    bodies: Vec<SitePrim>,
}

/// Moving copies of `model`.
struct Animated {
    model: usize,
    dest: Dest,
    placed: Vec<Placed>,
    motion: Arc<InstanceMotion>,
}

/// The baked models of the stage's models ([`bake_model`]): one per model, joint and linear
/// transform, whichever partitions hold their copies.
#[derive(Default)]
struct Bakes {
    of: HashMap<(usize, Option<RigJoint>, [u64; 16]), usize>,
    /// Per model, how many it has.
    count: HashMap<usize, usize>,
}

impl Bakes {
    /// Model `m`'s baked model for copies hanging from `frame` that take `linear`.
    fn model(
        &mut self,
        models: &mut Vec<Building>,
        holders: &mut [Vec<(usize, DMat4)>],
        m: usize,
        frame: Option<RigJoint>,
        linear: DMat4,
    ) -> usize {
        let Self { of, count } = self;
        // Adding zero turns -0.0 into 0.0, as `placements` tells transforms apart.
        let key = linear.to_cols_array().map(|x| (x + 0.0).to_bits());
        *of.entry((m, frame, key)).or_insert_with(|| {
            let k = count.entry(m).or_default();
            let baked = models.len();
            bake_model(models, holders, m, *k, linear);
            *k += 1;
            baked
        })
    }

    /// The model and placement of one copy of model `m` that stands at `transform`, which the
    /// placement states whole for the model as it is, or without what its baked model holds.
    fn settle(
        &mut self,
        models: &mut Vec<Building>,
        holders: &mut [Vec<(usize, DMat4)>],
        m: usize,
        transform: DMat4,
    ) -> Result<(usize, DMat4, Placed), String> {
        let (direct, baked) =
            placements(&[transform]).map_err(|e| format!("{}: {e}", models[m].name))?;
        if let &[copy] = direct.as_slice() {
            return Ok((m, transform, copy));
        }
        let (linear, copies) = &baked[0];
        let m = self.model(models, holders, m, None, *linear);
        let at = DMat4::from_translation(copies[0].position);
        Ok((m, at, copies[0]))
    }
}

/// One prototype of the stage.
#[derive(Clone)]
struct Prototype {
    /// Its models, all placed by each copy of it, and the body each one's meshes move with
    /// ([`Importer::holder`]).
    models: Vec<(usize, Option<usize>)>,
    /// Instancers in its subtree, each placed by every copy of it, and whether it draws them.
    nested: Vec<(usize, bool)>,
    /// Lights it draws other than meshes, outside its instancers.
    lights: Vec<usize>,
    /// Splat fields it draws outside its instancers.
    splats: Vec<usize>,
    /// Sounds outside its instancers.
    sounds: Vec<usize>,
    /// It holds physics prims, outside its instancers.
    physical: bool,
}

/// The meshes of a prototype that move with one body, or with none.
struct Moving {
    holder: Option<usize>,
    /// The first holds those of the first skeleton binding, or of none.
    models: Vec<usize>,
    name: ModelName,
    /// The model of each skeleton binding.
    sites: HashMap<usize, usize>,
    /// The model of what xforms move beside its skins.
    rigged: Option<usize>,
}

/// What an instancer places, the same for every copy of it.
struct Instancer {
    /// Per prototype target its root node and prototype, if it has any.
    protos: Vec<Option<(usize, Prototype)>>,
    /// [`Importer::placements`].
    placed: Vec<(usize, usize, DMat4)>,
}

/// The stage's instancers as they are placed.
#[derive(Default)]
struct Instancing {
    /// Prototypes by their root nodes and whether they are drawn.
    prototypes: BTreeMap<(usize, bool), Prototype>,
    /// Instancers by their nodes and whether they are drawn.
    instancers: HashMap<(usize, bool), Rc<Instancer>>,
    /// Placements per model and where they go.
    copies: BTreeMap<(usize, Dest), Vec<DMat4>>,
    /// What placing them warned of.
    warnings: Warnings,
    animated: Vec<Animated>,
    /// Meshes the prototypes draw, with their models.
    meshes: Vec<(usize, usize)>,
    /// How the skinned ones among them bind a skeleton.
    bound: HashMap<usize, Bound>,
    /// Lights the prototypes draw: per copy, the light's node, scene space from its space, and
    /// the partition that holds it.
    lights: Vec<(usize, DMat4, usize)>,
    /// The same of the splat fields they draw.
    splats: Vec<(usize, DMat4, usize)>,
    /// The same of their sounds.
    sounds: Vec<(usize, DMat4, usize)>,
    /// The parts of the stage its physics is made of, the first what no instancer places.
    sites: Vec<Site>,
    /// The physics prims that follow a clip within their prototype, each with the prototype's
    /// root before it and the model whose rig moves it after it.
    followers: Vec<(usize, usize, usize)>,
}

/// The shading of a material prim.
struct Shading {
    net: shading::Network,
    surface: usize,
    displacement: Option<usize>,
    /// [`shading::Network::primvar_reads`], and with `other_uvs` the uv sets'.
    reads: Vec<String>,
    /// It reads texture coordinates of other primvars than the first uv set's.
    other_uvs: bool,
}

pub(crate) fn import(
    asset: &str,
    path: &Path,
    settings: &UsdSettings,
    cache: Option<&Cache>,
) -> Result<Scene> {
    let fail = |message: String| Error::Import {
        asset: asset.into(),
        message: format!("{}: {message}", path.display()),
    };
    Importer::open(path, settings, cache)
        .and_then(|mut i| i.run())
        .map_err(fail)
}

/// What tells a scene material from the others.
#[derive(PartialEq, Eq, Hash)]
struct MaterialKey {
    /// The material prim's path.
    prim: Option<String>,
    double_sided: bool,
    /// What the mesh's prim holds for the material's primvar readers.
    reads: String,
    /// The mesh's shape, where the uv sets depend on it.
    shape: Option<Shape>,
    priority: i32,
}

struct Importer<'s> {
    settings: &'s UsdSettings,
    cache: Option<&'s Cache>,
    stage: usd::Stage,
    reads: Rc<RefCell<Reads>>,
    time: usd::TimeCode,
    /// Scene space from stage space.
    root: DMat4,
    nodes: Vec<Node>,
    by_path: HashMap<String, usize>,
    /// By instancer node, those whose instances move.
    motions: HashMap<usize, Motion>,
    timeline: Timeline,
    images: Vec<ImageFile>,
    image_of: HashMap<String, usize>,
    materials: Vec<SceneMaterial>,
    /// Copies of materials whose object space maps read through a baked transform, by material
    /// and the bits of the frame.
    object_frames: HashMap<(usize, [[u32; 3]; 3]), usize>,
    /// Per scene material, the primvars of its tangent frame.
    frames: Vec<Frame>,
    /// Scene material by what tells it from the others.
    material_of: HashMap<MaterialKey, usize>,
    /// Shading networks by material prim path.
    networks: HashMap<String, Rc<Shading>>,
    /// Scene materials so far by material prim path and double-sided.
    copies_of: HashMap<(String, bool), usize>,
    /// The layout's groups, and its partitions by the ascending groups that hold them, the
    /// first held by none.
    groups: Vec<Group>,
    partitions: Vec<Vec<u32>>,
    /// Per node, its partition.
    partition_of: Vec<usize>,
    /// Material binding resolutions so far.
    binding_cache: usd_shade::BindingCache,
    /// The prims that bind a material without `MaterialBindingAPI`, which warn together.
    unapplied: BTreeSet<String>,
    /// The prims whose collection bindings were checked, for a purpose.
    checked: HashSet<(String, &'static str)>,
    /// The color spaces of the prims read so far.
    spaces: usd::ColorSpaceCache,
    /// The skinnable prims of the `SkelRoot` nodes populated so far.
    skel_cache: RefCell<(usd_skel::Cache, HashSet<usize>)>,
    /// What reading skeleton bindings warned of.
    skel_warnings: RefCell<Vec<String>>,
    /// By curves node, the mesh node it grows on.
    scalps: BTreeMap<usize, usize>,
    physics: physics::Prims,
    /// Per node, the prim [`UsdSettings::models`] selects at or above it.
    chosen: Vec<Option<usize>>,
    warnings: Warnings,
}

impl<'s> Importer<'s> {
    fn open(
        path: &Path,
        settings: &'s UsdSettings,
        cache: Option<&'s Cache>,
    ) -> Result<Self, String> {
        let reads = Rc::new(RefCell::new(Reads::default()));
        reads.borrow_mut().session = read::session_layer(&settings.variants)?;
        let root = path.to_str().ok_or("the path is not UTF-8")?;
        let stage = usd::Stage::builder()
            .schema_registry(openusd_schemas::schema_registry())
            .resolver(Recorder::new(Rc::clone(&reads)))
            .session_layer(read::SESSION)
            .open(root)
            .map_err(|e| e.to_string())?;
        if let Some(e) = stage.composition_errors().first() {
            return Err(format!("composition: {e}"));
        }
        for v in &settings.variants {
            let prim = stage.prim(v.prim.as_str()).map_err(|e| e.to_string())?;
            let chosen = prim
                .variant_sets()
                .selections()
                .map_err(|e| e.to_string())?;
            if !chosen
                .iter()
                .any(|(s, sel)| *s == v.set && *sel == v.selection)
            {
                return Err(format!(
                    "{} has no variant {} in set {}",
                    v.prim, v.selection, v.set
                ));
            }
        }
        let time = settings.time.unwrap_or_else(|| {
            if stage.has_authored_time_code_range() {
                stage.start_time_code()
            } else {
                0.0
            }
        });
        let per_second = stage.time_codes_per_second();
        Ok(Self {
            settings,
            cache,
            stage,
            reads,
            time: usd::TimeCode::new(time),
            root: DMat4::IDENTITY,
            nodes: Vec::new(),
            by_path: HashMap::new(),
            motions: HashMap::new(),
            timeline: Timeline {
                first: f64::MAX,
                last: f64::MIN,
                per_second,
            },
            images: Vec::new(),
            image_of: HashMap::new(),
            materials: Vec::new(),
            frames: Vec::new(),
            material_of: HashMap::new(),
            warnings: Warnings::default(),
            networks: HashMap::new(),
            object_frames: HashMap::new(),
            copies_of: HashMap::new(),
            groups: Vec::new(),
            partitions: Vec::new(),
            partition_of: Vec::new(),
            binding_cache: usd_shade::BindingCache::default(),
            unapplied: BTreeSet::new(),
            checked: HashSet::new(),
            spaces: usd::ColorSpaceCache::default(),
            skel_cache: RefCell::default(),
            skel_warnings: RefCell::default(),
            scalps: BTreeMap::new(),
            physics: physics::Prims::default(),
            chosen: Vec::new(),
        })
    }

    fn reader<'p>(&self, prim: &'p usd::Prim) -> PrimReader<'p> {
        PrimReader {
            prim,
            time: self.time,
        }
    }

    /// Scene space from stage space: Y up, meters.
    fn stage_to_scene(&self) -> Result<DMat4, String> {
        let up = geom::stage_up_axis(&self.stage).map_err(|e| format!("upAxis: {e}"))?;
        let axis = match up {
            UpAxis::Y => DMat4::IDENTITY,
            // Z up: +Z becomes +Y, +Y becomes -Z.
            UpAxis::Z => DMat4::from_cols(DVec4::X, DVec4::NEG_Z, DVec4::Y, DVec4::W),
        };
        Ok(DMat4::from_scale(DVec3::splat(self.meters_per_unit()?)) * axis)
    }

    /// The stage's `metersPerUnit`.
    fn meters_per_unit(&self) -> Result<f64, String> {
        geom::stage_meters_per_unit(&self.stage).map_err(|e| format!("metersPerUnit: {e}"))
    }

    /// Every prim worth reading, parents first, with its scene transform.
    fn traverse(&mut self) -> Result<(), String> {
        let root = self.stage_to_scene()?;
        self.root = root;
        let mut stack: Vec<(usd::Prim, Option<usize>)> = Vec::new();
        let pseudo = self.stage.prim("/").map_err(|e| e.to_string())?;
        let mut kids = pseudo.children().map_err(|e| e.to_string())?;
        kids.reverse();
        stack.extend(kids.into_iter().map(|p| (p, None)));
        while let Some((prim, parent)) = stack.pop() {
            if !prim.is_active().map_err(|e| e.to_string())? {
                continue;
            }
            let up = parent.map(|p| &self.nodes[p]);
            let instanced = !prim.is_defined().map_err(|e| e.to_string())?
                || prim.is_abstract().map_err(|e| e.to_string())?
                || up.is_some_and(|p| p.instanced || p.ty == "PointInstancer");
            let xform = read::Stack::read(&prim)?;
            let (local, reset) = (xform.local(self.time)?, xform.resets());
            let shown = self.shown(&prim, up.map_or_default(|p| p.shown))?;
            let world = match (parent, reset) {
                (Some(p), false) => self.nodes[p].world * local,
                _ => root * local,
            };
            let ty = prim
                .type_name()
                .map_err(|e| e.to_string())?
                .map_or_default(|t| t.as_str().to_string());
            let particles = Particles::of(&prim)?;
            let sound = prim.is_a("SpatialAudio").map_err(|e| e.to_string())?;
            let name = prim.path().name().unwrap_or_default().to_string();
            let i = self.nodes.len();
            self.by_path.insert(prim.path().as_str().to_string(), i);
            let mut kids = prim.children().map_err(|e| e.to_string())?;
            kids.reverse();
            stack.extend(kids.into_iter().map(|p| (p, Some(i))));
            self.nodes.push(Node {
                prim,
                parent,
                end: i + 1,
                world,
                local,
                reset,
                ty,
                particles,
                sound,
                name,
                instanced,
                stack: xform,
                shown,
                free: false,
            });
        }
        for i in (0..self.nodes.len()).rev() {
            if let Some(p) = self.nodes[i].parent {
                self.nodes[p].end = self.nodes[p].end.max(self.nodes[i].end);
            }
        }
        Ok(())
    }

    /// The nodes of node `i`'s subtree, `i` first.
    fn subtree(&self, i: usize) -> std::ops::Range<usize> {
        i..self.nodes[i].end
    }

    /// What `prim`, under a prim that says `parent`, says of whether it is drawn.
    fn shown(&self, prim: &usd::Prim, parent: Shown) -> Result<Shown, String> {
        let fail = |e: openusd::Error| format!("{}: {e}", prim.path().as_str());
        let purpose = geom::Imageable::from_prim_unchecked(prim.clone())
            .purpose_info_from(parent.purpose)
            .map_err(fail)?;
        let Some(ip) = geom::Imageable::from_prim(prim.clone()).map_err(fail)? else {
            return Ok(Shown { purpose, ..parent });
        };
        let visibility = ip.visibility_attr().get_at::<tf::Token>(self.time);
        let invisible =
            visibility.map_err(fail)?.as_deref() == Some(Visibility::Invisible.as_token());
        let render = match ip.purpose_visibility_attr(Purpose::Render).map_err(fail)? {
            Some(a) if a.has_authored_value().map_err(fail)? => a.get().map_err(fail)?,
            _ => parent.render,
        };
        Ok(Shown {
            invisible: parent.invisible || invisible,
            purpose,
            render,
        })
    }

    /// Per node of prototype `root`'s subtree, from `root` on, whether it is drawn by what that
    /// subtree alone says.
    fn drawn_in(&self, root: usize) -> Result<Vec<bool>, String> {
        let mut shown: Vec<Shown> = Vec::with_capacity(self.nodes[root].end - root);
        for k in self.subtree(root) {
            let node = &self.nodes[k];
            let parent = match node.parent.filter(|_| k != root) {
                Some(p) => shown[p - root],
                None => Shown::default(),
            };
            shown.push(self.shown(&node.prim, parent)?);
        }
        Ok(shown.iter().map(|s| !s.hidden()).collect())
    }

    fn run(&mut self) -> Result<Scene, String> {
        self.traverse()?;
        self.find_scalps()?;
        self.find_physics()?;
        self.find_partitions()?;
        for (&curves, &mesh) in &self.scalps {
            self.partition_of[curves] = self.partition_of[mesh];
        }
        self.find_motions()?;
        self.find_timeline()?;
        for node in &self.nodes {
            if !node.instanced && !node.shown.hidden() {
                self.warnings.extend(dropped(node));
            }
        }
        let n = self.nodes.len();
        let mut models: Vec<Building> = Vec::new();
        let mut owner: Vec<Option<usize>> = vec![None; n];
        let mut bound: HashMap<usize, Bound> = HashMap::new();

        // Skeletal roots hold their skinned meshes, in bind space, named by path where roots
        // share a name.
        let skel_roots: Vec<usize> = (0..n)
            .filter(|&i| {
                let node = &self.nodes[i];
                node.ty == "SkelRoot" && owner[i].is_none() && !node.instanced
            })
            .collect();
        let mut root_names: HashMap<&str, usize> = HashMap::new();
        for &i in &skel_roots {
            *root_names.entry(self.nodes[i].name.as_str()).or_default() += 1;
        }
        for &i in &skel_roots {
            let mut held = Vec::new();
            // Curves elsewhere may grow on what the root holds.
            let grown = self.scalps.keys().filter(|&&k| !self.under(k, i));
            for k in self.subtree(i).chain(grown.copied()) {
                let node = &self.nodes[k];
                if owner[k].is_some() || !node.is_geometry() || node.instanced {
                    continue;
                }
                if let Some(b) = self.follows(k, i)? {
                    held.push((k, b));
                }
            }
            let mut sites: Vec<usize> = held.iter().map(|h| h.1.site).collect();
            sites.sort_unstable();
            sites.dedup();
            let node = &self.nodes[i];
            let shared = root_names[node.name.as_str()] > 1;
            for &site in &sites {
                let name = ModelName::source(match shared {
                    false => node.name.as_str(),
                    true => node.prim.path().as_str(),
                });
                let name = match sites.len() {
                    1 => name,
                    _ => name.with(Derived::Binding(self.site_name(i, site).into())),
                };
                let p = self.partition_of[i];
                models.push(Building::new(name, None, Some(i), Some(p)));
                let m = models.len() - 1;
                held.iter()
                    .filter(|h| h.1.site == site)
                    .for_each(|h| owner[h.0] = Some(m));
            }
            bound.extend(held);
        }

        self.select_models(&mut models, &mut owner)?;
        let stage = Site::new(Base::Stage);
        self.warn_carried(&stage)?;
        // A body carries the skeletal roots under it. Without a partition to stand in, their
        // models stand only as its copies.
        let mut carried_roots: Vec<CarriedRoot> = Vec::new();
        for (m, b) in models.iter_mut().enumerate() {
            if let Some(root) = b.root
                && let Some(body) = self.carrier(&stage, root)?
            {
                b.partition = None;
                carried_roots.push(CarriedRoot {
                    model: m,
                    root,
                    body,
                });
            }
        }

        // Every mesh of the stage drawn, with the model it goes to.
        let mut meshes: Vec<(usize, usize)> = (0..n)
            .filter(|&i| self.nodes[i].is_geometry() && !self.nodes[i].shown.hidden())
            .filter_map(|i| Some((i, owner[i]?)))
            .collect();
        // What moves a prim comes before it, as a mesh does before the curves that grow on it,
        // which follow it whatever their own xforms do.
        let grows = |i: &usize| self.scalps.contains_key(i);
        let (grown, mut order): (Vec<usize>, Vec<usize>) = (0..n).partition(grows);
        order.extend(grown);
        let animated: Vec<bool> = (0..n)
            .map(|i| self.nodes[i].sampled() && !grows(&i))
            .collect();
        let parents: Vec<Option<usize>> = (0..n).map(|i| self.mover(i)).collect();
        let moved = |&i: &usize| skin::chain(&parents, i, None).any(|n| animated[n]);
        let (drawn_instancers, hidden_instancers): (Vec<usize>, Vec<usize>) = (0..n)
            .filter(|&i| self.nodes[i].ty == "PointInstancer" && !self.nodes[i].instanced)
            .partition(|&i| !self.nodes[i].shown.hidden());
        // Instancers whose instances join an assembly's skeletal model on their joints, with
        // that skeleton's node, place no copies.
        let mut assembled: Vec<(usize, usize)> = Vec::new();
        let mut instancers: Vec<usize> = Vec::new();
        for i in drawn_instancers {
            match self.assembly_skeleton(i)? {
                Some(skeleton) => {
                    let path = self.nodes[i].prim.path().as_str();
                    if moved(&i) || self.motions.contains_key(&i) {
                        return Err(format!(
                            "{path}: an instancer that binds its instances to joints and moves \
                             is not cooked"
                        ));
                    }
                    if self.places_physics(i)? {
                        self.warnings.push(format!(
                            "{path}: binds its instances to joints, which the bodies and \
                             colliders of its prototypes don't follow; they are left out"
                        ));
                    }
                    assembled.push((i, skeleton));
                }
                None => instancers.push(i),
            }
        }
        // What isn't drawn may still collide. It comes last, so that drawn copies name models.
        for i in hidden_instancers {
            if self.places_physics(i)? {
                instancers.push(i);
            }
        }

        // The rigs of the stage's models, before what they move places anything. Per model the
        // models its meshes go to, with what they apply: the model itself unless it places
        // nothing, and those that bake its other copies.
        let mut holders: Vec<Vec<(usize, DMat4)>> =
            Vec::from_fn(models.len(), |m| vec![(m, DMat4::IDENTITY)]);
        let mut rigs: HashMap<usize, skel::PrimRig> = HashMap::new();
        let mut rig_skeletons = Vec::new();
        let mut rig_of: HashMap<usize, usize> = HashMap::new();
        // Each selected model stands once where its prim does, a copy of the model, and each
        // body's where the body does, in a partition.
        let framed: Vec<Framed> = models
            .iter_mut()
            .enumerate()
            .filter_map(|(m, b)| {
                let node = b.frame?;
                Some(Framed {
                    model: m,
                    node,
                    partition: b.partition.take().unwrap_or(self.partition_of[node]),
                })
            })
            .collect();
        // What a body carries hangs from nothing else.
        let mut carriers: HashMap<usize, usize> = HashMap::new();
        for &i in instancers.iter().chain(framed.iter().map(|f| &f.node)) {
            if let Some(body) = self.carrier(&stage, i)? {
                self.warn_moving(i, body);
                carriers.insert(i, body);
            }
        }
        let followers = self.followers(&stage);
        let mut met = HashSet::new();
        let hung: Vec<usize> = instancers
            .iter()
            .chain(framed.iter().map(|f| &f.node))
            .chain(&followers)
            .copied()
            .filter(|i| moved(i) && !carriers.contains_key(i) && met.insert(*i))
            .collect();
        let mut held: Vec<Vec<usize>> = vec![Vec::new(); models.len()];
        meshes.iter().for_each(|&(i, o)| held[o].push(i));
        // Copies stand in scene space, so what moves them joins the rest of the stage. A
        // selection has none of that: each instancer or selected prim takes a model of its own.
        let selecting = !self.settings.models.is_empty();
        let mut rest: HashMap<u32, usize> = (0..models.len())
            .filter_map(|m| Some((models[m].name.partition()?, m)))
            .collect();
        for &i in &hung {
            let p = self.partition_of[i];
            let m = match rest.get(&(p as u32)) {
                Some(&m) => m,
                None => {
                    let b = match selecting {
                        false => Building::rest(p),
                        true => {
                            let path = ModelName::source(self.nodes[i].prim.path().as_str());
                            Building::new(path, None, None, Some(p))
                        }
                    };
                    let m = models.len();
                    models.push(b);
                    holders.push(vec![(m, DMat4::IDENTITY)]);
                    held.push(Vec::new());
                    if !selecting {
                        rest.insert(p as u32, m);
                    }
                    m
                }
            };
            held[m].push(i);
        }
        // A mesh of the rest may collide too.
        held.iter_mut().for_each(keep_once);
        // A selected model's own rig waits for its baked models, as a prototype's does.
        for (o, held) in held.iter().enumerate() {
            if models[o].skinned || models[o].frame.is_some() || !held.iter().any(moved) {
                continue;
            }
            self.rig_model(
                o,
                held,
                (&order, &animated, &parents),
                Assembly {
                    models: &mut models,
                    holders: &mut holders,
                    meshes: &mut meshes,
                },
                (&mut rigs, &mut rig_skeletons, &mut rig_of),
            )?;
        }

        // Prototype models, which name themselves around the rest, and the placements of every
        // instancer.
        let mut instancing = Instancing {
            sites: vec![stage],
            ..Instancing::default()
        };
        for &i in &instancers {
            let (to_scene, frame) = match rig_of.get(&i) {
                Some(&m) => {
                    let (joint, to_bind) = self.attach(&rigs[&m], &models[m], i)?;
                    (to_bind, Some((m, joint)))
                }
                None => (self.nodes[i].world, None),
            };
            let within = match self.body_at(Base::Stage, i) {
                Some(b) => {
                    let carried = carriers.contains_key(&i);
                    Some(Within {
                        body: (0, b),
                        local: self.relative(Base::Stage, b, i)?,
                        carried,
                        moves: !carried && self.moves_below(i, b),
                    })
                }
                None => None,
            };
            let place = Placer {
                models: &mut models,
                instancing: &mut instancing,
                above: &mut Vec::new(),
                world: self.nodes[i].world,
                frame,
                partition: self.partition_of[i],
                path: self.nodes[i].prim.path().as_str().to_string(),
                within,
                drawn: !self.nodes[i].shown.hidden(),
            };
            self.place(i, to_scene, place)?;
        }
        // A framed model holds its prim's space as `root` turns the stage's.
        for f in &framed {
            let (to_scene, frame) = match rig_of.get(&f.node) {
                Some(&h) => {
                    let (joint, to_bind) = self.attach(&rigs[&h], &models[h], f.node)?;
                    (to_bind, Some((h, joint)))
                }
                None => (self.nodes[f.node].world, None),
            };
            let dest = Dest {
                frame,
                partition: f.partition,
                body: carriers.get(&f.node).map(|&b| (0, b)),
            };
            let copy = to_scene * self.root.inverse();
            let copies = instancing.copies.entry((f.model, dest)).or_default();
            copies.push(copy);
        }
        for r in &carried_roots {
            let dest = Dest {
                frame: None,
                partition: self.partition_of[r.root],
                body: Some((0, r.body)),
            };
            let copies = instancing.copies.entry((r.model, dest)).or_default();
            copies.push(DMat4::IDENTITY);
        }
        self.warnings
            .extend(std::mem::take(&mut instancing.warnings).list);
        for m in holders.len()..models.len() {
            holders.push(vec![(m, DMat4::IDENTITY)]);
        }

        meshes.append(&mut instancing.meshes);
        let pinned = self.pin_assembled(&assembled, &bound, &holders, &models, &mut meshes)?;
        let (lights, domes) = self.lights(&instancing.lights)?;
        let domes = self.domes(domes)?;
        let (splats, placed_splats) = self.splats(&instancing.splats)?;
        // The selected prims that draw splats.
        let drawn = |i: &usize| self.stands_splats(*i);
        let splat_tops: BTreeSet<usize> = (0..self.nodes.len())
            .filter(drawn)
            .filter_map(|i| self.chosen[i])
            .collect();
        let cameras = self.cameras()?;
        let (sounds, placed_sounds) = self.sounds(&instancing.sounds)?;
        // What each mesh binds and what it cooks to.
        let mut bindings = Vec::with_capacity(meshes.len());
        for &(i, _) in &meshes {
            let facts = self.drawn_facts(i)?;
            bindings.push((self.bindings(i, facts.double_sided)?, facts.shape));
        }

        // Per instanced model its placements by where they go.
        let mut placed: BTreeMap<usize, Vec<Copies>> = BTreeMap::new();
        let mut bakes = Bakes::default();
        // Per body, by its site and node, the models it carries and where they start.
        let mut carries = Carries::new();
        // A model's copies on bodies share pages, as whatever places them does so one by one.
        let mut at_rest: BTreeMap<(usize, usize), Vec<(Placed, SitePrim)>> = BTreeMap::new();
        for ((m, dest), transforms) in std::mem::take(&mut instancing.copies) {
            if let Some(body) = dest.body {
                for transform in transforms {
                    let (m, transform, copy) =
                        bakes.settle(&mut models, &mut holders, m, transform)?;
                    let at = at_rest.entry((m, dest.partition)).or_default();
                    at.push((copy, body));
                    carries.entry(body).or_default().push((m, transform));
                }
                continue;
            }
            let (direct, baked) =
                placements(&transforms).map_err(|e| format!("{}: {e}", models[m].name))?;
            placed.entry(m).or_default().push(Copies {
                dest,
                placed: direct,
                motion: None,
                bodies: Vec::new(),
            });
            for (linear, copies) in baked {
                let b = bakes.model(&mut models, &mut holders, m, dest.frame, linear);
                placed.entry(b).or_default().push(Copies {
                    dest,
                    placed: copies,
                    motion: None,
                    bodies: Vec::new(),
                });
            }
        }
        for ((m, partition), copies) in at_rest {
            let (copies, bodies) = copies.into_iter().unzip();
            placed.entry(m).or_default().push(Copies {
                dest: Dest {
                    frame: None,
                    partition,
                    body: None,
                },
                placed: copies,
                motion: None,
                bodies,
            });
        }
        let own_physics = self.own_physics(&instancing, &framed, &carried_roots, &models)?;
        for a in instancing.animated {
            placed.entry(a.model).or_default().push(Copies {
                dest: a.dest,
                placed: a.placed,
                motion: Some(a.motion),
                bodies: Vec::new(),
            });
        }
        // Models that bake them hold all of a prototype's or body's copies, but for one a
        // model's physics names itself; a selected model stays.
        let named: HashSet<usize> = own_physics
            .iter()
            .flat_map(|p| p.carries.values().flatten().map(|c| c.0))
            .collect();
        let stays = |m: usize, b: &Building| b.chosen || named.contains(&m);
        for (&m, lists) in &placed {
            let stays = stays(m, &models[m]);
            if !stays && bakes.count.contains_key(&m) && lists.iter().all(|l| l.placed.is_empty()) {
                holders[m].retain(|h| h.0 != m);
            }
        }
        bound.extend(instancing.bound);
        // The rigs of prototypes and selected models, which their copies carry on their pages.
        let mut held: Vec<Vec<usize>> = vec![Vec::new(); models.len()];
        meshes.iter().for_each(|&(i, o)| held[o].push(i));
        let mut inner: HashMap<(usize, usize), usize> = HashMap::new();
        let mut inner_followers = std::mem::take(&mut instancing.followers);
        for f in framed.iter().filter(|f| models[f.model].chosen) {
            let followers = self.followers(&Site::new(Base::Selected(f.node)));
            inner_followers.extend(followers.into_iter().map(|n| (f.node, n, f.model)));
        }
        for (root, n, m) in inner_followers {
            held[m].push(n);
            inner.insert((root, n), m);
        }
        held.iter_mut().for_each(keep_once);
        for (o, held) in held.iter().enumerate() {
            let copied = models[o].prototype.is_some() || models[o].frame.is_some();
            if !copied || models[o].skinned || !held.iter().any(moved) {
                continue;
            }
            self.rig_model(
                o,
                held,
                (&order, &animated, &parents),
                Assembly {
                    models: &mut models,
                    holders: &mut holders,
                    meshes: &mut meshes,
                },
                (&mut rigs, &mut rig_skeletons, &mut HashMap::new()),
            )?;
        }
        let mut skels: Vec<RootSkeleton> = Vec::new();
        for m in 0..models.len() {
            if !models[m].skinned || models[m].rig_skeleton.is_some() {
                continue;
            }
            let mut skeleton: Option<&sdf::Path> = None;
            let mut sites = Vec::new();
            let mut still = false;
            // Copies pinned to its joints bind no skeleton of their own here.
            for &(i, _) in meshes
                .iter()
                .filter(|h| h.1 == m && !pinned.contains_key(h))
            {
                match bound.get(&i) {
                    Some(binding) => {
                        skeleton = Some(&binding.skeleton);
                        sites.push(binding.site);
                    }
                    None => still = true,
                }
            }
            let Some(path) = skeleton else { continue };
            let node = *self
                .by_path
                .get(path.as_str())
                .ok_or_else(|| format!("skeleton {path} is not cooked"))?;
            let parts = self.settings.parts_from_skin;
            let most = match parts {
                true => orr_pack::skeleton::MAX_JOINTS,
                false => orr_pack::skeleton::MAX_SKINNED_JOINTS,
            };
            for (h, linear) in holders[m].clone() {
                let to_model = self.to_model(&models[h], node)?;
                let prim = self.reader(&self.nodes[node].prim);
                let mut built = skel::Skel::build(&prim, to_model, self.root, most)?;
                self.hang(&mut built, node, &models[h], &animated, &parents)?;
                if parts {
                    built.still_first()?;
                } else if still {
                    built.add_still()?;
                }
                // A baked copy keeps its bind pose: the skeleton takes the transform.
                let space = built.settle(linear);
                if parts {
                    models[h].pivots = Some(built.pivots());
                }
                skels.push(RootSkeleton {
                    path: path.as_str().to_string(),
                    skel: built,
                    space,
                    root: models[h].root.expect("skeletal roots have prims"),
                    prototype: models[h].prototype,
                    sites: sites.clone(),
                    model: models[h].name.clone(),
                });
                models[h].skinned = true;
                models[h].skeleton = Some(skels.len() - 1);
            }
            // Its meshes bind through it even where it bakes every copy and holds none.
            models[m].skeleton = models[holders[m][0].0].skeleton;
        }
        for b in &mut models {
            if let Some(k) = b.rig_skeleton {
                b.skeleton = Some(skels.len() + k);
            }
        }
        // A model's meshes carry tangents if one of them does, which each must know as it lands
        // in the model. That takes which materials a mesh binds, and none of its arrays.
        for (&(i, o), (bound_here, shape)) in meshes.iter().zip(&bindings) {
            let settled = holders[o]
                .iter()
                .all(|h| models[h.0].welder.carries_tangents);
            if matches!(shape, Shape::Faces | Shape::Refined) && !settled {
                let prim = self.nodes[i].prim.clone();
                let r = self.reader(&prim);
                let mut carries = false;
                for m in bound_here.materials() {
                    carries = carries
                        || self.reads_tangents(m)
                        || *shape == Shape::Faces && r.holds_primvar(&self.frames[m].tangents)?;
                }
                if carries {
                    for &(m, _) in &holders[o] {
                        models[m].welder.carries_tangents = true;
                    }
                }
            }
        }
        // How much the scene scales each model, at its largest copy.
        let mut scales: HashMap<usize, f64> = HashMap::new();
        let mut scale_of = |m: usize| {
            *scales.entry(m).or_insert_with(|| {
                let copies = placed.get(&m).into_iter().flatten();
                let linear = copies.flat_map(|c| &c.placed).map(|c| c.linear.as_dmat3());
                let most = linear.map(skin::spectral_norm).reduce(f64::max);
                most.unwrap_or(1.0)
            })
        };
        // What each skeleton's joints do to the size of what they move.
        let mut poses: HashMap<usize, Vec<Vec<DMat3>>> = HashMap::new();
        let mut scalps: HashMap<(usize, usize), ScalpMesh> = HashMap::new();
        for (&(i, o), (bound_here, shape)) in meshes.iter().zip(&bindings) {
            let prim = self.nodes[i].prim.clone();
            let r = self.reader(&prim);
            let path = r.path().to_string();
            let skeleton = models[o].skeleton.and_then(|k| skels.get(k));
            let (skeleton, rig) = (skeleton.map(|s| &s.skel), rigs.get(&o));
            let stand = Stand {
                model: &models[o],
                bound: bound.get(&i),
                skeleton,
                rig,
            };
            // Each holder's skeleton stands in spaces of its own, which the points of its prims take.
            let space = |m: usize| match models[m].skeleton {
                Some(k) if k < skels.len() => Some(skels[k].space),
                Some(k) => Some(rig_skeletons[k - skels.len()].space),
                None => None,
            };
            let spaces: Vec<Option<RigSpace>> = holders[o].iter().map(|&(m, _)| space(m)).collect();
            if *shape == Shape::Strands {
                let mut scalp = None;
                if let Some(&mesh) = self.scalps.get(&i) {
                    let own = bound.get(&i).filter(|b| b.node == mesh);
                    let mut drawn = meshes.iter().filter(|m| m.0 == mesh).peekable();
                    if own.is_some() || drawn.peek().is_none() || drawn.any(|m| m.1 == o) {
                        let stand = Stand {
                            bound: own.or_else(|| bound.get(&mesh)),
                            ..stand
                        };
                        let at = match scalps.entry((mesh, o)) {
                            Entry::Occupied(at) => at.into_mut(),
                            Entry::Vacant(at) => at.insert(self.scalp(mesh, &stand)?),
                        };
                        scalp = Some(&*at);
                    } else {
                        self.warn_apart(i, mesh);
                    }
                }
                let Some(strands) = self.strands(i, bound_here.base, &stand, scalp)? else {
                    continue;
                };
                for (&(m, linear), space) in holders[o].iter().zip(&spaces) {
                    // A skeleton takes what a prim in its bind pose cannot.
                    let placing = space.map_or(linear, RigSpace::to_bind_space);
                    let transform = placing * strands.transform;
                    if curves::uneven(DMat3::from_mat4(transform)) {
                        self.warnings.push(format!(
                            "{path}: a transform that scales its curves unevenly scales their \
                             widths by its mean"
                        ));
                    }
                    let out = &mut models[m].strands;
                    strands.add(transform, self.settings.strand_error, out, &path)?;
                }
                continue;
            }
            let mesh = MeshPrim::read(&r)?;
            let as_cage = *shape == Shape::Cage;
            let faces = self.face_materials(bound_here, &mesh)?;
            let mut used = faces.clone();
            used.sort_unstable();
            used.dedup();
            if used.iter().any(|&m| self.materials[m].material.hair != 0) {
                return Err(format!("{path}: a mesh bound to a material of hair"));
            }
            if lux::is_light(&prim)? {
                let glows = used.iter().any(|&m| self.materials[m].material.emits());
                lux::mesh_light(&r, glows)?;
                // `light:materialSyncMode` says what a mesh light's rays see only of a bound
                // Material.
                if used.iter().any(|&m| self.is_default(m)) {
                    return Err(format!(
                        "{path}: a mesh light with faces no Material binds is not cooked"
                    ));
                }
            }
            let r = self.reader(&prim);
            let mut primvars: HashMap<String, Option<Primvar>> = HashMap::new();
            let mut uv_primvars: HashMap<String, Option<Primvar>> = HashMap::new();
            let mut read_primvars: HashMap<String, Option<Primvar>> = HashMap::new();
            for &m in &used {
                let frame = &self.frames[m];
                for name in [&frame.tangents, &frame.binormals] {
                    if !shape.smooth() && !primvars.contains_key(name) {
                        primvars.insert(name.clone(), r.frame_primvar(name)?);
                    }
                }
                for name in frame.sets.iter().chain(&frame.st) {
                    if !uv_primvars.contains_key(name) {
                        let mut warnings = Vec::new();
                        let held = r.uv_primvar(name, &mut warnings)?;
                        self.warnings.extend(warnings);
                        uv_primvars.insert(name.clone(), held);
                    }
                }
                for read in &frame.vertex {
                    if !read_primvars.contains_key(&read.name) {
                        let missing = |p: &Primvar| p.missing(mesh.domain(p.interp));
                        let mut warnings = Vec::new();
                        let held = r.stream_primvar(read, missing, &mut warnings)?;
                        self.warnings.extend(warnings);
                        read_primvars.insert(read.name.clone(), held);
                    }
                }
                let reads = self.materials[m].tangent_set().is_some();
                if let Some(st) = &frame.st
                    && reads
                    && !as_cage
                    && uv_primvars[st].is_none()
                {
                    self.warnings.push(format!(
                        "{path}: a material's tangents follow {st}, which the mesh does not \
                         author; they follow uv set {}",
                        frame.set
                    ));
                }
                if let Some(st) = &frame.st
                    && reads
                    && as_cage
                {
                    self.warnings.push(format!(
                        "{path}: a material's tangents follow {st}, which a subdivision cage does \
                         not carry; they follow uv set 0"
                    ));
                }
                if shape.smooth() && r.holds_primvar(&frame.tangents)? {
                    // `mesh.h`: "Normals should not be authored on a subdivision mesh, since
                    // subdivision algorithms define their own normals." The frame around them is
                    // the limit surface's too.
                    self.warnings.push(format!(
                        "{path}: {} on a subdivision cage is not read; tangents follow the limit \
                         surface",
                        frame.tangents
                    ));
                }
            }
            let parts_from_skin = self.settings.parts_from_skin;
            let mut parts = None;
            let pins = pinned.get(&(i, o));
            let (mut skin, transform, part) = match (stand.bound, skeleton, rig) {
                _ if pins.is_some() => (None, DMat4::IDENTITY, 0),
                (Some(b), Some(sk), _) if parts_from_skin => {
                    let (p, to_bind) = sk.rigid_parts(&path, b, mesh.points.len(), self.time)?;
                    parts = Some(p);
                    (None, to_bind, 0)
                }
                (None, Some(_), _) if parts_from_skin => (None, self.to_model(&models[o], i)?, 0),
                (_, None, Some(r)) if r.rigid => {
                    let (joint, to_bind) = self.attach(r, &models[o], i)?;
                    (None, to_bind, joint)
                }
                _ => {
                    let (skin, transform) = self.standing(i, mesh.points.len(), &stand)?;
                    (skin, transform, 0)
                }
            };
            // Each pinned copy stands on a joint of its own, as a rigid part.
            let copies: Vec<(DMat4, u16)> = match pins {
                None => vec![(DMat4::IDENTITY, part)],
                Some(pins) => {
                    let sk = skeleton.expect("an assembly's model has its skeleton");
                    let turns = used.iter().any(|&m| {
                        self.object_normals(m)
                            || self.sides(m).any(|s| s.textures.displacement.is_some())
                    });
                    if turns {
                        return Err(format!(
                            "{path}: a prototype whose instances bind joints takes no object \
                             space normal map or displacement"
                        ));
                    }
                    let mut copies = Vec::with_capacity(pins.len());
                    // Each name resolves once.
                    let mut joints: HashMap<&str, u16> = HashMap::new();
                    for pin in pins {
                        if let Some(&j) = joints.get(&*pin.joint) {
                            copies.push((pin.transform, j));
                            continue;
                        }
                        let at = self.nodes[pin.instancer].prim.path().as_str();
                        let joint = sk
                            .bound_joint(&pin.joint)
                            .map_err(|e| format!("{at}: {e}"))?;
                        let joint = joint.ok_or_else(|| {
                            format!(
                                "{at}: instance {} binds {}, no joint of its assembly's skeleton",
                                pin.index, pin.joint
                            )
                        })?;
                        joints.insert(&pin.joint, joint);
                        copies.push((pin.transform, joint));
                    }
                    copies
                }
            };
            // What the surface of a cage holds of its materials' reads.
            let mut on_surface: Vec<(VertexRead, Primvar)> = Vec::new();
            let (cage, surface) = match shape {
                Shape::Cage => (Some(mesh), None),
                Shape::Refined if !mesh.counts.is_empty() => {
                    // The joints that move it, where that is not the one each copy stands on.
                    let mut joints: Vec<u16> = match (&skin, &parts) {
                        (Some(skin), _) => {
                            let held = skin.iter().flat_map(|(j, w)| j.iter().zip(w));
                            held.filter(|(_, w)| **w != 0).map(|(j, _)| *j).collect()
                        }
                        (None, Some(parts)) => parts.clone(),
                        (None, None) => Vec::new(),
                    };
                    joints.sort_unstable();
                    joints.dedup();
                    let mut scale = 0.0f64;
                    for &(m, linear) in &holders[o] {
                        // A rig of prims binds them as they stand at the time read.
                        let skeleton = models[m].skeleton.filter(|&k| k < skels.len());
                        let posed: &[Vec<DMat3>] = match skeleton {
                            Some(k) => match poses.entry(k) {
                                Entry::Occupied(at) => at.into_mut(),
                                Entry::Vacant(at) => at.insert(self.posed(&skels[k])?),
                            },
                            None => &[],
                        };
                        let mut most = 0.0f64;
                        for (copy, joint) in &copies {
                            let own = DMat3::from_mat4(transform * copy);
                            let joints = match joints.is_empty() {
                                true => std::slice::from_ref(joint),
                                false => &joints,
                            };
                            let moved = posed.iter().flat_map(|pose| {
                                joints.iter().map(|&j| pose[usize::from(j)] * own)
                            });
                            let still = posed.is_empty().then(|| DMat3::from_mat4(linear) * own);
                            let norms = moved.chain(still).map(skin::spectral_norm);
                            most = norms.fold(most, f64::max);
                        }
                        scale = scale.max(scale_of(m) * most);
                    }
                    let mut reads: Vec<(&VertexRead, &Primvar)> = Vec::new();
                    for read in used.iter().flat_map(|&m| &self.frames[m].vertex) {
                        if let Some(held) = &read_primvars[&read.name]
                            && !reads.iter().any(|r| r.0 == read)
                        {
                            reads.push((read, held));
                        }
                    }
                    let worn = Worn {
                        uvs: uv_primvars.values_mut().flatten().collect(),
                        reads,
                        skin,
                        parts,
                    };
                    let error = self.settings.subdivision_error / scale;
                    let made = mesh.refined(error, worn, &path)?;
                    self.warnings.extend(made.warning);
                    (on_surface, skin, parts) = (made.reads, made.skin, made.parts);
                    (None, Some(made.faces))
                }
                Shape::Faces | Shape::Refined | Shape::Strands => (None, Some(Faces::new(mesh))),
            };
            // A mesh's skin names no joint past a u8.
            let narrow = |(joints, weights): skel::Influences| (joints.map(|j| j as u8), weights);
            let skin: Option<Vec<_>> = skin.map(|s| s.into_iter().map(narrow).collect());
            let colored = used.iter().any(|&m| !self.frames[m].vertex.is_empty());
            if colored && !as_cage {
                for &(m, _) in &holders[o] {
                    models[m].welder.carries_colors = true;
                }
            }
            let held_uvs = |name: &String| {
                let (name, held) = uv_primvars.get_key_value(name)?;
                Some((name.as_str(), held.as_ref()?))
            };
            if as_cage && (parts.is_some() || pins.is_some()) {
                return Err(format!(
                    "{path}: a subdivision cage takes no rigid parts from a skin or joint"
                ));
            }
            let face_material = |f: usize| faces[f];
            let carries = holders[o]
                .iter()
                .any(|h| models[h.0].welder.carries_tangents);
            let corners = match &surface {
                Some(s) if carries => {
                    let frame = |face: usize| {
                        // The side that reads tangents names where they come from; both sides
                        // that read them take one uv set.
                        let m = faces[face];
                        let side = self
                            .side_indices(m)
                            .find(|&s| self.materials[s].tangent_set().is_some());
                        let f = &self.frames[side.unwrap_or(m)];
                        let held = |name: &String| primvars.get(name)?.as_ref();
                        // Clusters of a section reading none say set 0, for a copy's material.
                        let of_set = |s: usize| f.sets.get(s).and_then(held_uvs);
                        let uvs = match side {
                            Some(_) => {
                                let named = f.st.as_ref().and_then(held_uvs);
                                named.or_else(|| of_set(f.set))
                            }
                            None => of_set(0),
                        };
                        FaceFrame {
                            uvs,
                            tangents: held(&f.tangents),
                            binormals: held(&f.binormals),
                        }
                    };
                    Some(mesh::corner_tangents(s, &frame, &path)?)
                }
                _ => None,
            };
            // A skeleton takes what a mesh in its bind pose cannot, but it poses no part 0, which
            // stands where its poses would take it.
            let posed = skin.is_some()
                || parts.is_some()
                || pins.is_some()
                || rig.is_some_and(|r| part != 0 && r.rigid);
            let applied = |linear: DMat4| if posed { transform } else { linear * transform };
            let from_model = |space: &Option<RigSpace>| match space {
                Some(s) if posed => s.to_bind_space(),
                Some(s) => DMat4::from_translation(-s.origin),
                None => DMat4::IDENTITY,
            };
            if (skin.is_some() || parts.is_some())
                && (bound.contains_key(&i) || skeleton.is_none())
                && used.iter().any(|&m| self.object_normals(m))
            {
                self.warnings.push(format!(
                    "{path}: its object space normal maps don't turn with its skeleton's pose"
                ));
            }
            // A map states directions in the prim's space, which a model's vertices left, and a
            // displacement lengths of it ([`orr_pack::mesh::Frame`]).
            let mut turned = Vec::with_capacity(holders[o].len());
            for &(_, linear) in &holders[o] {
                let baked = DMat3::from_mat4(applied(linear));
                let mut copies = HashMap::new();
                for &m in &used {
                    if self.object_normals(m) {
                        copies.insert(m, self.object_frame_material(m, baked));
                    }
                }
                turned.push((copies, crate::mesh::section_frame(baked)));
            }
            let displaced: HashSet<usize> = used
                .iter()
                .copied()
                .filter(|&m| self.materials[m].textures.displacement.is_some())
                .collect();
            let color = |face: usize, corner: usize, point: usize| {
                let mut c = [1.0; 4];
                for read in &self.frames[faces[face]].vertex {
                    let made = on_surface.iter().find(|r| r.0 == *read).map(|r| &r.1);
                    let held = made.or_else(|| read_primvars[&read.name].as_ref());
                    read.put(held.and_then(|p| p.at(point, face, corner)), &mut c);
                }
                c
            };
            let sets =
                |&m: &usize| std::array::from_fn(|s| self.frames[m].sets.get(s).and_then(held_uvs));
            let used_uvs: Vec<[FaceUvs<'_>; 2]> = used.iter().map(sets).collect();
            let mut color_reads: Vec<mesh::ColorRead<'_>> = Vec::new();
            if as_cage {
                for (face, &m) in faces.iter().enumerate() {
                    for read in &self.frames[m].vertex {
                        match color_reads.iter_mut().find(|c| c.read == read) {
                            Some(c) => c.faces.push(face),
                            None => color_reads.push(mesh::ColorRead {
                                read,
                                held: read_primvars[&read.name].as_ref(),
                                faces: vec![face],
                            }),
                        }
                    }
                }
            }
            let placed = holders[o].iter().zip(&turned).zip(&spaces);
            for ((&(m, linear), (turned, frame)), space) in placed {
                let turned_material = |f: usize| {
                    let m = face_material(f);
                    turned.get(&m).copied().unwrap_or(m)
                };
                let face_uvs =
                    |f: usize| used_uvs[used.binary_search(&face_material(f)).expect("listed")];
                let face_frame = |f: usize| frame.filter(|_| displaced.contains(&face_material(f)));
                for &(pin, part) in &copies {
                    let placing = Placing {
                        transform: from_model(space) * applied(linear) * pin,
                        face_material: &turned_material,
                        uvs: &face_uvs,
                        face_frame: &face_frame,
                        skin: skin.as_deref(),
                        part,
                        parts: parts.as_deref(),
                        element: pins.map(|_| i as u32),
                        color: &color,
                        color_reads: &color_reads,
                    };
                    if let Some(mesh) = &cage {
                        models[m].cage.add(mesh, &placing, &path)?;
                    }
                    if let Some(faces) = &surface {
                        let welder = &mut models[m].welder;
                        welder.add(faces, corners.as_deref(), &placing, &path)?;
                    }
                }
            }
        }

        let movers = Rigs {
            models: &models,
            rigs: &rigs,
            skels: &skels,
            stage: &rig_of,
            inner: &inner,
        };
        let (physics, collision, moved) =
            self.physics_entries(&instancing.sites, &carries, &own_physics, &movers)?;
        // Joints take what bodies carry along.
        for copies in placed.values_mut().flatten() {
            for (copy, body) in copies.placed.iter_mut().zip(&copies.bodies) {
                if let Some(&by) = moved.get(body) {
                    let linear = DMat3::from_mat4(by) * copy.linear.as_dmat3();
                    *copy = Placed {
                        position: by.transform_point3(copy.position),
                        linear: linear.as_mat3(),
                    };
                }
            }
        }
        let has_physics: HashSet<usize> = own_physics.iter().map(|p| p.model).collect();

        let mut out = Vec::new();
        let mut names = HashSet::new();
        let mut instance_out = Vec::new();
        let rig_skeleton: Vec<Option<usize>> = models
            .iter()
            .map(|b| b.rig_skeleton.map(|k| skels.len() + k))
            .collect();
        for (mi, b) in models.into_iter().enumerate() {
            let copies = placed.remove(&mi);
            // Models that bake them hold all of a prototype's or body's copies.
            if !stays(mi, &b)
                && copies
                    .as_ref()
                    .is_some_and(|c| c.iter().all(|l| l.placed.is_empty()))
            {
                continue;
            }
            // Only a selected prim must draw something, splats too, or have physics.
            let whole = b.name.partition().is_some() || b.skinned || b.prototype.is_some();
            let rig = b.rig_skeleton.is_some();
            let body = b.frame.is_some() && !b.chosen;
            let splatted = b.chosen && b.frame.is_some_and(|f| splat_tops.contains(&f));
            if (whole || rig || body || splatted || has_physics.contains(&mi)) && b.is_empty() {
                continue;
            }
            if !names.insert(b.name.clone()) {
                return Err(format!("two models are named {:?}", b.name.to_string()));
            }
            for c in copies
                .into_iter()
                .flatten()
                .filter(|c| !c.placed.is_empty())
            {
                let frame = c.dest.frame;
                instance_out.push(PlacedModel {
                    model: b.name.clone(),
                    placed: c.placed,
                    alone: frame.is_some() || b.skeleton.is_some() || c.motion.is_some(),
                    motion: c.motion,
                    frame: frame
                        .map(|(m, joint)| (rig_skeleton[m].expect("a rig has a skeleton"), joint)),
                    partition: c.dest.partition,
                    carried: !c.bodies.is_empty(),
                });
            }
            out.push(self.model(b)?);
        }
        if out.is_empty() && physics.is_empty() && splats.is_empty() && sounds.is_empty() {
            return Err("the stage has nothing to draw".into());
        }
        let mut skeletons = Vec::with_capacity(skels.len());
        for s in skels {
            let clips = self.clips(&s.path, (&s.skel, &s.space), s.root, &s.sites)?;
            skeletons.push(SceneSkeleton {
                model: s.model,
                info: s.skel.info,
                space: s.space,
                clips,
            });
        }
        skeletons.extend(rig_skeletons);
        if !self.unapplied.is_empty() {
            let first: Vec<&str> = self.unapplied.iter().take(5).map(String::as_str).collect();
            let more = if self.unapplied.len() > first.len() {
                ", ..."
            } else {
                ""
            };
            self.warnings.push(format!(
                "{} prims bind materials without MaterialBindingAPI applied, read as USD reads \
                 legacy bindings: {}{more}",
                self.unapplied.len(),
                first.join(", ")
            ));
        }
        self.warnings.extend(self.skel_warnings.take());
        Ok(Scene {
            models: out,
            materials: std::mem::take(&mut self.materials),
            images: std::mem::take(&mut self.images),
            skeletons,
            clips: self.settings.clips.clone(),
            instances: instance_out,
            groups: std::mem::take(&mut self.groups),
            partitions: std::mem::take(&mut self.partitions)
                .into_iter()
                .zip(lights)
                .zip(cameras)
                .zip(domes)
                .zip(placed_splats)
                .zip(placed_sounds)
                .map(
                    |(((((groups, lights), cameras), domes), splats), sounds)| ScenePartition {
                        groups,
                        lights,
                        cameras,
                        domes,
                        splats,
                        sounds,
                    },
                )
                .collect(),
            splats,
            sounds,
            physics,
            collision,
            files: self.reads.borrow().inputs(),
            warnings: std::mem::take(&mut self.warnings).list,
        })
    }

    /// The facts of geometry node `i`.
    fn drawn_facts(&self, i: usize) -> Result<DrawnFacts, String> {
        let node = &self.nodes[i];
        DrawnFacts::read(
            &self.reader(&node.prim),
            &node.ty,
            self.settings.subdivision,
        )
    }

    /// The curves of node `i`, whose scene material is `material`, as they stand in a model,
    /// growing on `scalp`; `None` where they have no thickness.
    fn strands(
        &mut self,
        i: usize,
        material: usize,
        at: &Stand<'_>,
        scalp: Option<&ScalpMesh>,
    ) -> Result<Option<PrimStrands>, String> {
        let prim = self.nodes[i].prim.clone();
        let r = self.reader(&prim);
        let mut warnings = Vec::new();
        let curves = CurvesPrim::read(&r, &self.frames[material].sets[0], &mut warnings)?;
        let mut reads = Vec::new();
        for read in &self.frames[material].vertex {
            let Some(curves) = &curves else { break };
            let held = r.stream_primvar(read, |p| curves.missing(p), &mut warnings)?;
            reads.push((read.clone(), held));
        }
        self.warnings.extend(warnings);
        let Some(curves) = curves else {
            return Ok(None);
        };
        let mut children = self.subtree(i).map(|k| &self.nodes[k]);
        if children.any(|n| n.ty == "GeomSubset" && n.parent == Some(i)) {
            self.warnings.push(format!(
                "{}: curves with GeomSubsets, which are not read; its strands take its own \
                 material",
                prim.path().as_str()
            ));
        }
        let (skin, transform) = match scalp {
            Some(mesh) if at.bound.is_none_or(|b| b.node != i) => {
                let transform = mesh.to_model * self.between(i, mesh.node);
                let skin = curves.rooted(|p| mesh.influences(transform.transform_point3(p)));
                (skin, transform)
            }
            _ => self.standing(i, curves.points.len(), at)?,
        };
        Ok(Some(PrimStrands {
            curves,
            material,
            transform,
            skin,
            reads,
        }))
    }

    /// The joints and weights of the `points` points of node `i`, where a skeleton poses the model
    /// it stands in as `at` says, and the model's space from theirs.
    fn standing(
        &self,
        i: usize,
        points: usize,
        at: &Stand<'_>,
    ) -> Result<(Option<Vec<skel::Influences>>, DMat4), String> {
        let whole = |joint: u16| Some(vec![([joint; 4], [65535, 0, 0, 0]); points]);
        Ok(match (at.bound, at.skeleton, at.rig) {
            (Some(b), Some(sk), _) => {
                let path = self.nodes[i].prim.path().as_str();
                let (skin, to_bind) = sk.binding(path, b, points, self.time)?;
                (Some(skin), to_bind)
            }
            (None, Some(sk), _) => {
                let still = sk
                    .still
                    .expect("`add_still` saw every prim without a binding");
                (whole(still), self.to_model(at.model, i)?)
            }
            (_, None, Some(r)) => {
                let (joint, to_bind) = self.attach(r, at.model, i)?;
                (whole(joint), to_bind)
            }
            (_, None, None) => (None, self.to_model(at.model, i)?),
        })
    }

    /// Mesh settings of model `name`.
    fn mesh_settings(&self, name: &ModelName) -> MeshSettings {
        let mut s = self.settings.mesh.clone();
        let overrides = &self.settings.mesh_overrides;
        if !overrides.is_empty() {
            patch::apply_matching(overrides, &name.to_string(), &mut s, MeshPatch::apply);
        }
        s
    }

    /// A built model's mesh, one section per scene material and frame.
    fn model(&mut self, b: Building) -> Result<SceneModel, String> {
        let settings = self.mesh_settings(&b.name);
        let mut w = b.welder;
        let elements = w.elements();
        let mut indices = Vec::new();
        let mut sections = Vec::new();
        let mut slots = Vec::new();
        let mut warned = HashSet::new();
        let mut two_sets = false;
        for (section, tris) in &w.groups {
            if tris.is_empty() {
                continue;
            }
            let m = section.0;
            two_sets |= self.frames[m].sets.len() > 1;
            // PS `UsdPrimvarReader`: `fallback` is "returned if geometry fetch failed".
            let material = &self.materials[m];
            let frame = material.tangent_set().is_some()
                && (self.frames[m].set == 1
                    || material.material.coat_frame_uv == Material::FRAME_UV1);
            if w.missing_uv1.contains(&m)
                && (frame || material.textures.refs().any(|r| r.uv_set == 1))
                && warned.insert(m)
            {
                self.warnings.push(format!(
                    "material {m} reads uv set 1, which a mesh drawn with it does not author; \
                     it reads uv 0"
                ));
            }
            let range = (indices.len()..indices.len() + tris.len()).into();
            sections.push(SectionData {
                frame: mesh::slot_frame(section),
                ..SectionData::new(range, &self.materials[m].material, None, Default::default())
            });
            indices.extend_from_slice(tris);
            slots.push(m);
        }
        let subd = (!b.cage.is_empty()).then(|| {
            let mut slots = b.cage.slots.clone();
            slots.sort_unstable();
            slots.dedup();
            let mut cage = b.cage.cage;
            cage.face_sections = b
                .cage
                .slots
                .iter()
                .map(|m| slots.binary_search(m).expect("listed") as u16)
                .collect();
            SceneSubd {
                cage: crate::subd::CageData {
                    cage,
                    // A model of rigid parts has none; its cages stand still.
                    skin: (b.skinned && b.pivots.is_none()).then_some(b.cage.skin),
                    frames: slots.iter().map(mesh::slot_frame).collect(),
                },
                materials: slots.iter().map(|s| s.0).collect(),
                settings: self.settings.subd.clone(),
            }
        });
        let groom = (!b.strands.is_empty()).then(|| {
            let (groom, materials) = b.strands.finish();
            SceneGroom { groom, materials }
        });
        if sections.is_empty() && subd.is_none() && groom.is_none() {
            return Err(match b.name.partition() {
                None => format!("model {} has nothing to draw", b.name),
                Some(_) => "the stage has nothing to draw".into(),
            });
        }
        Ok(SceneModel {
            name: b.name,
            subd,
            groom,
            mesh: MeshSource::Data(Arc::new(MeshData {
                positions: w.positions,
                normals: w.normals,
                tangents: w.carries_tangents.then_some(w.tangents),
                uvs: std::iter::once(w.uvs)
                    .chain(two_sets.then_some(w.uvs1))
                    .collect(),
                colors: w.carries_colors.then_some(w.colors),
                indices,
                sections,
                skin: (b.skinned && b.pivots.is_none()).then_some(Skin {
                    joints: w.joints,
                    weights: w.weights,
                }),
                parts: b.pivots.map(|pivots| PartData {
                    values: w.parts,
                    count: pivots.len() as u16,
                    by_section: false,
                    pivots: Pivots::PerValue(pivots),
                    joints: None,
                    elements,
                }),
                min_exponent: None,
            })),
            skeleton: b.skeleton,
            settings,
            materials: slots,
            partition: b.partition,
        })
    }

    /// Finds what moves among model `o`'s meshes `held`, and gives it skeletons: on the model
    /// where it is the whole model, a selection or a prototype, else in models of its own.
    fn rig_model(
        &self,
        o: usize,
        held: &[usize],
        (order, animated, parents): (&[usize], &[bool], &[Option<usize>]),
        Assembly {
            models,
            holders,
            meshes,
        }: Assembly<'_>,
        (rigs, skeletons, rig_of): (
            &mut HashMap<usize, skel::PrimRig>,
            &mut Vec<SceneSkeleton>,
            &mut HashMap<usize, usize>,
        ),
    ) -> Result<(), String> {
        let in_scene = vec![true; parents.len()];
        // A prototype's model ends at its root.
        let mut cut = parents.to_vec();
        if let Some(root) = models[o].prototype {
            cut[root] = None;
        }
        let no_skin = |_: usize| None;
        let mut cages = HashSet::new();
        // A selected prim it hangs may be a mesh, of the selected model.
        for &(i, _) in meshes.iter().filter(|h| h.1 == o) {
            if self.drawn_facts(i)?.shape == Shape::Cage {
                cages.insert(i);
            }
        }
        let one = models[o].frame.is_some() || models[o].prototype.is_some();
        let rigging = Rigging {
            parent: &cut,
            order,
            in_scene: &in_scene,
            animated,
            skin_of: &no_skin,
            parts_from_skin: false,
            // A cage skins the one rig of such a model, which settles where its root hangs.
            parts_from_attribute: one && !cages.is_empty(),
        };
        let found = Rig::find(&rigging, held, models[o].frame, one);
        let whole = found.len() == 1 && found[0].meshes.len() == held.len();
        let mut moved: HashMap<usize, usize> = HashMap::new();
        for mut rig in found {
            let m = if one || whole {
                o
            } else {
                // A prim heads a rig in each partition whose rest it moves: those rigs share a
                // name, told apart by partition, which no other model takes.
                let top = &self.nodes[rig.top];
                let free = |s: &ModelName| {
                    let other = |m: &Building| taken(m, s.base()) && m.rig_top != Some(rig.top);
                    !models.iter().any(other)
                };
                let name = [top.name.as_str(), top.prim.path().as_str()]
                    .map(ModelName::source)
                    .into_iter()
                    .find(free)
                    .unwrap_or_else(|| ModelName::new(ModelBase::Node(rig.top as u32)));
                let partition = models[o].partition;
                let name = match partition {
                    Some(p) if p != 0 => name.with(Derived::Partition(p as u32)),
                    _ => name,
                };
                let b = models.push_mut(Building::new(name, None, None, partition));
                b.rig_top = Some(rig.top);
                holders.push(vec![(models.len() - 1, DMat4::IDENTITY)]);
                let m = models.len() - 1;
                moved.extend(rig.meshes.iter().map(|&i| (i, m)));
                m
            };
            rig_of.extend(rig.meshes.iter().map(|&i| (i, m)));
            rig.rigid = !rig.meshes.iter().any(|i| cages.contains(i));
            let mut channels = Vec::new();
            for (k, &(h, linear)) in holders[m].clone().iter().enumerate() {
                let built = self.prim_rig(&rig, &models[h], linear)?;
                models[h].skinned = !rig.rigid;
                let joints = 0..built.info.joint_count();
                models[h].pivots = rig.rigid.then(|| {
                    let at = |j: usize| built.binds[j].w_axis.truncate() - built.space.bind_origin;
                    joints.map(|j| at(j).as_vec3().to_array()).collect()
                });
                models[h].rig_skeleton = Some(skeletons.len());
                if k == 0 {
                    channels = self.xform_channels(&built.prims)?;
                }
                let mut clip = self.xform_clip(&channels);
                if let Some(c) = &mut clip {
                    built.space.channels(&built.info, &mut c.channels);
                }
                skeletons.push(SceneSkeleton {
                    model: models[h].name.clone(),
                    info: built.info.clone(),
                    space: built.space,
                    clips: clip
                        .map(|c| (XFORM_CLIP.to_string(), c))
                        .into_iter()
                        .collect(),
                });
                if k == 0 {
                    rigs.insert(m, built);
                }
            }
        }
        for h in meshes.iter_mut().filter(|h| h.1 == o) {
            h.1 = moved.get(&h.0).copied().unwrap_or(o);
        }
        Ok(())
    }

    /// The skeleton of `rig` in the space of model `b`, with `after` applied to that space.
    fn prim_rig(&self, rig: &Rig, b: &Building, after: DMat4) -> Result<skel::PrimRig, String> {
        let nodes: Vec<usize> = (0..self.nodes.len()).filter(|&n| rig.joints[n]).collect();
        let first = u16::from(rig.still);
        let count = nodes.len() + usize::from(first);
        let most = if rig.rigid {
            orr_pack::skeleton::MAX_JOINTS
        } else {
            orr_pack::skeleton::MAX_SKINNED_JOINTS
        };
        if count > most {
            return Err(format!(
                "{} moves {count} joints with the prims between them; at most {most}",
                self.nodes[rig.top].prim.path().as_str()
            ));
        }
        let root = match (rig.above, rig.frame) {
            (Some(n), _) => self.to_model(b, n)?,
            (None, Some(f)) if rig.outside => {
                let world = self.nodes[f].world;
                if collapses(DMat3::from_mat4(world)) {
                    return Err(format!(
                        "{}: frames a model with prims that reset the transform stack, and \
                         collapses an axis",
                        self.nodes[f].prim.path().as_str()
                    ));
                }
                self.root * world.inverse() * self.root
            }
            (None, _) => self.root,
        };
        let joint_of: HashMap<usize, u16> = nodes
            .iter()
            .enumerate()
            .map(|(k, &n)| (n, k as u16 + first))
            .collect();
        // `RigSpace::settle` sets the root, the inverse binds and the origin.
        let mut info = SkeletonInfo {
            root: Affine3::IDENTITY,
            origin: DVec3::ZERO,
            parents: Vec::with_capacity(count),
            rest: Vec::with_capacity(count),
            inverse_binds: Vec::new(),
            names: Vec::with_capacity(count),
        };
        let mut inverse_binds = Vec::with_capacity(count);
        let mut binds = Vec::with_capacity(count);
        if rig.still {
            let ib = inverse_bind(root);
            info.parents.push(NO_PARENT);
            info.rest.push(Trs::IDENTITY);
            inverse_binds.push(ib);
            info.names.push(String::new());
            binds.push(inverse_bind(ib));
        }
        for &n in &nodes {
            let node = &self.nodes[n];
            let path = node.prim.path().as_str();
            let rest = self.to_model(b, n)?;
            let parent = node.parent.filter(|_| !node.reset);
            let parent = parent.and_then(|p| joint_of.get(&p).copied());
            info.parents.push(parent.unwrap_or(NO_PARENT));
            info.rest.push(skel::prim_trs(path, node.local)?);
            let ib = inverse_bind(rest);
            inverse_binds.push(ib);
            info.names.push(node.name.clone());
            binds.push(inverse_bind(ib));
        }
        let still = rig.still.then_some(0);
        let after = DMat3::from_mat4(after);
        let space = RigSpace::settle(&mut info, root, after, &mut inverse_binds, still);
        Ok(skel::PrimRig {
            info,
            space,
            prims: nodes.iter().map(|&n| (n, joint_of[&n])).collect(),
            joint_of,
            binds,
            still,
            rigid: rig.rigid,
        })
    }

    /// The joint mesh `i` of model `b` follows, its nearest prim that has one, else the still
    /// joint, and bind space from its points.
    fn attach(&self, r: &skel::PrimRig, b: &Building, i: usize) -> Result<(u16, DMat4), String> {
        let (mut m, mut at) = (DMat4::IDENTITY, Some(i));
        while let Some(n) = at.filter(|&n| Some(n) != b.frame) {
            if let Some(&j) = r.joint_of.get(&n) {
                return Ok((j, r.binds[usize::from(j)] * m));
            }
            let node = &self.nodes[n];
            m = node.local * m;
            at = node
                .parent
                .filter(|_| !node.reset && Some(n) != b.prototype);
        }
        let still = r.still.ok_or("a mesh with no joint above it")?;
        Ok((still, self.to_model(b, i)?))
    }

    /// The channels of `prims`' xforms: keys at their samples and between them, every
    /// [`ClipSettings::max_rate`], in seconds of the stage's timeline.
    fn xform_channels(&self, prims: &[(usize, u16)]) -> Result<Vec<Channel>, String> {
        let per_second = self.stage.time_codes_per_second();
        let rate = f64::from(self.settings.clips.max_rate);
        let mut channels = Vec::new();
        for &(n, joint) in prims {
            let node = &self.nodes[n];
            let Some(&last) = node.stack.times.last() else {
                continue;
            };
            let mut times = Vec::new();
            for w in node.stack.times.windows(2) {
                let steps = ((w[1] - w[0]) / per_second * rate).ceil().max(1.0) as u32;
                let at = |k: u32| w[0] + (w[1] - w[0]) * f64::from(k) / f64::from(steps);
                times.extend((0..steps).map(at));
            }
            times.push(last);
            let path = node.prim.path().as_str();
            let mut keys = Vec::with_capacity(times.len());
            for &t in &times {
                let local = node.stack.local(usd::TimeCode::new(t))?;
                keys.push(skel::prim_trs(&format!("{path} at {t}"), local)?);
            }
            let timeline = &self.timeline;
            let seconds: Vec<f32> = times.iter().map(|&t| timeline.seconds(t) as f32).collect();
            let keyed = skel::trs_channels(usize::from(joint), &seconds, &keys);
            channels.extend(keyed.map_err(|e| format!("{path}: {e}"))?);
        }
        Ok(channels)
    }

    /// Settles the stage's [`Timeline`], over the samples of every moving xform, every instancer
    /// whose instances move and every `SkelAnimation`.
    fn find_timeline(&mut self) -> Result<(), String> {
        let held = self.nodes.iter().filter(|d| d.sampled());
        let mut ends: Vec<(f64, f64)> = held
            .map(|d| (d.stack.times[0], d.stack.times[d.stack.times.len() - 1]))
            .collect();
        // An instancer's first interval runs back from its first sample.
        let moved = self.motions.values();
        ends.extend(moved.map(|m| (m.times[1], m.times[m.times.len() - 1])));
        for node in self.nodes.iter().filter(|d| d.ty == "SkelAnimation") {
            let times = skel::anim_query(&node.prim)?.joint_transform_time_samples();
            let times = times.map_err(|e| format!("{}: {e}", node.prim.path().as_str()))?;
            ends.extend(times.iter().map(|&t| (t, t)));
        }
        for (first, last) in ends {
            self.timeline.first = self.timeline.first.min(first);
            self.timeline.last = self.timeline.last.max(last);
        }
        if self.timeline.first > self.timeline.last {
            let first = self.time_range().map_or(0.0, |(first, _)| first);
            (self.timeline.first, self.timeline.last) = (first, first);
        }
        Ok(())
    }

    /// The first and last time codes the stage states.
    fn time_range(&self) -> Option<(f64, f64)> {
        let stage = &self.stage;
        let stated = stage.has_authored_time_code_range();
        stated.then(|| (stage.start_time_code(), stage.end_time_code()))
    }

    /// The clip of `channels`, what xforms make up alone, or `None` without any. It runs over
    /// the stage's timeline, so the clips of separate skeletons keep time.
    fn xform_clip(&self, channels: &[Channel]) -> Option<ClipSource> {
        (!channels.is_empty()).then(|| ClipSource::new(channels.to_vec(), self.timeline.span()))
    }

    /// Hangs skeleton `sk` of prim `node` in model `b` from the prims that move it, if any do:
    /// every prim from the highest of them to its own.
    fn hang(
        &self,
        sk: &mut skel::Skel,
        node: usize,
        b: &Building,
        animated: &[bool],
        parents: &[Option<usize>],
    ) -> Result<(), String> {
        let mut chain: Vec<usize> = skin::chain(parents, node, None).collect();
        let mut moving = chain.len();
        if let Some(root) = b.prototype {
            match chain.iter().position(|&n| n == root) {
                Some(end) => {
                    chain.truncate(end + 1);
                    moving = chain.len();
                }
                // Past where it meets the instancer, a prim moves copies and skeleton alike.
                None => {
                    let holds = |&n: &usize| {
                        let ins = b.first_copy.map_or(root, |c| c.0);
                        self.subtree(n).contains(&ins)
                    };
                    moving = chain.iter().position(holds).unwrap_or(moving);
                }
            }
        }
        let Some(far) = chain[..moving].iter().rposition(|&n| animated[n]) else {
            return Ok(());
        };
        let root = match chain.get(far + 1) {
            Some(&above) => self.to_model(b, above)?,
            // The space above a prototype's highest prim is its model's, without what stands
            // above the prototype.
            None if b.prototype.is_some_and(|r| self.under(chain[far], r)) => self.root,
            None => self.stage_to_model(b),
        };
        let mut prims = Vec::with_capacity(far + 1);
        for &n in chain[..=far].iter().rev() {
            let d = &self.nodes[n];
            let local = skel::prim_trs(d.prim.path().as_str(), d.local)?;
            let ib = inverse_bind(self.to_model(b, n)?);
            prims.push((n, d.name.clone(), local, ib));
        }
        sk.hang(prims, root)
    }

    /// Model `b`'s space from stage space. For what stands outside a prototype that space is its
    /// first copy's, the common space of `UsdSkelImagingDataSourceXformResolver`.
    fn stage_to_model(&self, b: &Building) -> DMat4 {
        match b.first_copy {
            Some((_, copy)) => inverse_bind(copy) * self.root,
            None => self.root,
        }
    }

    /// Whether a prim at or above node `n` moves it over time, up to and with `top`, or the
    /// stage's root without it, a prim that resets the transform stack or a body its consumer
    /// moves.
    fn moves(&self, n: usize, top: Option<usize>) -> bool {
        std::iter::successors(Some(n), |&k| self.mover(k).filter(|_| Some(k) != top))
            .any(|k| self.nodes[k].sampled())
    }

    /// The prim whose transform moves node `n` with it: its parent, unless it resets the
    /// transform stack or is a body its consumer moves, and the mesh that curves grow on.
    fn mover(&self, n: usize) -> Option<usize> {
        if let Some(&mesh) = self.scalps.get(&n) {
            return Some(mesh);
        }
        let node = &self.nodes[n];
        node.parent.filter(|_| !node.reset && !node.free)
    }

    /// The light records of the stage, per partition: of the lights other than meshes it draws
    /// outside the instancers, and of the copies of those its instancers' prototypes draw,
    /// `placed`. Its domes stand apart, each node with its space in scene space, for
    /// [`Self::domes`].
    #[expect(clippy::type_complexity, reason = "two tables of one walk")]
    fn lights(
        &self,
        placed: &[(usize, DMat4, usize)],
    ) -> Result<(Vec<Vec<NamedLight>>, Vec<Vec<(usize, DMat4)>>), String> {
        let mut out = vec![Vec::new(); self.partitions.len()];
        let mut domes = vec![Vec::new(); self.partitions.len()];
        let mut found = Vec::new();
        for (i, node) in self.nodes.iter().enumerate() {
            // A mesh light's faces emit, wherever the mesh goes. A `PortalLight` "guides sampling
            // of a dome light", which the scene samples as it does without one.
            if matches!(node.ty.as_str(), "Mesh" | "PortalLight") || !lux::is_light(&node.prim)? {
                continue;
            }
            if node.instanced || node.shown.hidden() {
                continue;
            }
            if self.moves(i, None) {
                return Err(format!(
                    "{}: a light that a transform sampled over time moves is not cooked",
                    node.prim.path().as_str()
                ));
            }
            found.push((i, node.world, self.partition_of[i]));
        }
        for &(i, to_scene, p) in found.iter().chain(placed) {
            let node = &self.nodes[i];
            match lux::is_dome(&node.ty) {
                true => domes[p].push((i, to_scene)),
                false => out[p].push(NamedLight {
                    name: node.prim.path().as_str().to_owned(),
                    light: lux::light(&self.reader(&node.prim), &node.ty, to_scene)?,
                }),
            }
        }
        Ok((out, domes))
    }

    /// Each partition's domes ([`lux::dome`]) of `placed`, a dome node with its space in scene
    /// space, their textures among the images.
    fn domes(&mut self, placed: Vec<Vec<(usize, DMat4)>>) -> Result<Vec<Vec<SceneDome>>, String> {
        let z_up =
            geom::stage_up_axis(&self.stage).map_err(|e| format!("upAxis: {e}"))? == UpAxis::Z;
        let mut out = Vec::with_capacity(placed.len());
        for part in placed {
            let mut domes = Vec::with_capacity(part.len());
            for (i, to_scene) in part {
                let node = &self.nodes[i];
                let dome = lux::dome(&self.reader(&node.prim), &node.ty, to_scene, z_up)?;
                let (images, image_of) = (&mut self.images, &mut self.image_of);
                let image = dome
                    .texture
                    .map(|(a, color)| (load_image(images, image_of, &self.reads, &a), color));
                domes.push(SceneDome {
                    image,
                    rotation: dome.rotation.as_quat(),
                    color: dome.color.as_vec3(),
                });
            }
            out.push(domes);
        }
        Ok(out)
    }

    /// Whether node `i` is a field of splats the stage draws outside its instancers.
    fn stands_splats(&self, i: usize) -> bool {
        let node = &self.nodes[i];
        node.particles == Particles::Splats && !node.instanced && !node.shown.hidden()
    }

    /// The splat fields that cook, and their copies per partition: where they stand outside the
    /// instancers, and where the instancers place those of their prototypes, `placed`.
    #[expect(clippy::type_complexity, reason = "two tables of one walk")]
    fn splats(
        &mut self,
        placed: &[(usize, DMat4, usize)],
    ) -> Result<(Vec<SceneSplats>, Vec<Vec<(usize, Placed)>>), String> {
        let mut warnings = Vec::new();
        let mut copies: BTreeMap<usize, Vec<(DMat4, usize)>> = BTreeMap::new();
        for (i, node) in self.nodes.iter().enumerate() {
            let cooked = self.settings.models.is_empty() || self.chosen[i].is_some();
            if !cooked || !self.stands_splats(i) {
                continue;
            }
            if self.moves(i, None) {
                warnings.push(splats::at_rest(node.prim.path().as_str()));
            }
            copies.insert(i, vec![(node.world, self.partition_of[i])]);
        }
        for &(i, to_scene, p) in placed {
            copies.entry(i).or_default().push((to_scene, p));
        }
        let mut fields = Vec::new();
        let mut out = vec![Vec::new(); self.partitions.len()];
        for (i, copies) in copies {
            let prim = &self.nodes[i].prim;
            let path = prim.path().as_str();
            let mut standing = Vec::new();
            for (to_scene, p) in copies {
                match placement(&to_scene).map_err(|e| format!("{path}: {e}"))? {
                    Some(at) => standing.push((p, at)),
                    None => {
                        warnings.push(format!("{path}: a transform flattens its splats, skipped"));
                    }
                }
            }
            if standing.is_empty() {
                continue;
            }
            let Some(field) = splats::field(&self.reader(prim), &mut warnings)? else {
                continue;
            };
            for (p, at) in standing {
                out[p].push((fields.len(), at));
            }
            fields.push(SceneSplats::held(path.to_owned(), field));
        }
        self.warnings.extend(warnings);
        Ok((fields, out))
    }

    /// The camera records of the stage, per partition: of its prims whose type is or derives
    /// from `Camera` ([`camera`]). A camera is a view, so whether it is drawn says nothing of
    /// it. One under an instancer, `class` or `over` is a prototype's, which no record holds:
    /// it warns.
    fn cameras(&mut self) -> Result<Vec<Vec<CameraSource>>, String> {
        let mut out = vec![Vec::new(); self.partitions.len()];
        let mut warnings = Vec::new();
        for (i, node) in self.nodes.iter().enumerate() {
            let path = node.prim.path().as_str();
            if !node
                .prim
                .is_a("Camera")
                .map_err(|e| format!("{path}: {e}"))?
            {
                continue;
            }
            if node.instanced {
                warnings.push(format!(
                    "{path}: a camera of a prototype, class or over is not cooked"
                ));
                continue;
            }
            let r = self.reader(&node.prim);
            if let Some(c) = camera::camera(&r, node.world, self.moves(i, None), &mut warnings)? {
                out[self.partition_of[i]].push(c);
            }
        }
        self.warnings.extend(warnings);
        Ok(out)
    }

    /// The files the stage's sounds play, by entry name, and its sounds per partition ([`audio`]):
    /// where they stand outside the instancers, and where the instancers place those of their
    /// prototypes, `placed`.
    fn sounds(
        &mut self,
        placed: &[(usize, DMat4, usize)],
    ) -> Result<(Recordings, Vec<Vec<PlacedSound>>), String> {
        let mut warnings = Vec::new();
        let mut copies: BTreeMap<usize, Vec<(DMat4, usize)>> = BTreeMap::new();
        for (i, node) in self.nodes.iter().enumerate() {
            if !node.sound || node.instanced || node.shown.hidden() {
                continue;
            }
            if self.moves(i, None) {
                warnings.push(audio::at_rest(node.prim.path().as_str()));
            }
            copies.insert(i, vec![(node.world, self.partition_of[i])]);
        }
        for &(i, to_scene, p) in placed {
            copies.entry(i).or_default().push((to_scene, p));
        }
        let range = self.time_range();
        // By resolved path, the entry of each file, `None` for one the cook does not take.
        let mut entries: HashMap<String, Option<AssetId>> = HashMap::new();
        let mut files = Recordings::new();
        let mut out = vec![Vec::new(); self.partitions.len()];
        for (i, copies) in copies {
            let r = self.reader(&self.nodes[i].prim);
            let path = r.path();
            let Some(asset) = r.asset("filePath")? else {
                warnings.push(format!("{path}: a sound without a file is not cooked"));
                continue;
            };
            let name = asset.asset_path();
            let Some(resolved) = asset.resolved_path() else {
                return Err(format!("{path} filePath: {name} does not resolve"));
            };
            let entry = match entries.entry(resolved.to_string()) {
                Entry::Occupied(e) => *e.get(),
                Entry::Vacant(e) => *e.insert(match load_sound(&self.reads, resolved) {
                    Ok((entry, file)) => {
                        let id = AssetId::from_name(&entry);
                        files.insert(entry, file);
                        Some(id)
                    }
                    Err(Unread::Refused(why)) => {
                        warnings.push(format!("{path}: {name} is not cooked, as it is {why}"));
                        None
                    }
                    Err(Unread::Failed(e)) => return Err(format!("{path} filePath: {name}: {e}")),
                }),
            };
            let Some(sound) = entry else { continue };
            let sound = audio::sound(&r, sound, &self.timeline, range, &mut warnings)?;
            for (to_scene, p) in copies {
                let position = sound.position.map(|o| to_scene.transform_point3(o));
                out[p].push(PlacedSound {
                    position,
                    ..sound.clone()
                });
            }
        }
        self.warnings.extend(warnings);
        Ok((files, out))
    }

    /// Whether node `n` stands at or under node `top`.
    fn under(&self, n: usize, top: usize) -> bool {
        std::iter::successors(Some(n), |&k| self.nodes[k].parent).any(|k| k == top)
    }

    /// Prototype `root`'s model space from node `n`'s under it: the local transforms from
    /// `root`, or from a prim that resets the transform stack.
    fn to_prototype(&self, root: usize, n: usize) -> DMat4 {
        let (mut m, mut at) = (DMat4::IDENTITY, n);
        loop {
            let node = &self.nodes[at];
            m = node.local * m;
            match node.parent.filter(|_| at != root && !node.reset) {
                Some(p) => at = p,
                None => return self.root * m,
            }
        }
    }

    /// Model `b`'s space from node `n`'s. The local transforms up to the frame give it where
    /// the frame's world transform has no inverse; only that inverse reaches a prim that
    /// resets the transform stack.
    fn to_model(&self, b: &Building, n: usize) -> Result<DMat4, String> {
        if let Some(root) = b.prototype {
            if self.under(n, root) {
                return Ok(self.to_prototype(root, n));
            }
            return Ok(self.stage_to_model(b) * self.root.inverse() * self.nodes[n].world);
        }
        match b.frame {
            Some(frame) => self.to_frame(frame, n),
            None => Ok(self.nodes[n].world),
        }
    }

    /// The space of the model node `frame` frames from node `n`'s under it.
    fn to_frame(&self, frame: usize, n: usize) -> Result<DMat4, String> {
        if let Some(m) = self.below(frame, n) {
            return Ok(self.root * m);
        }
        let world = self.nodes[frame].world;
        if collapses(DMat3::from_mat4(world)) {
            return Err(format!(
                "{}: resets the transform stack under {}, which collapses an axis",
                self.nodes[n].prim.path().as_str(),
                self.nodes[frame].prim.path().as_str(),
            ));
        }
        Ok(self.root * world.inverse() * self.nodes[n].world)
    }

    /// Node `to`'s space from node `from`'s, by the local transforms up to the nearest prim above
    /// both.
    fn between(&self, from: usize, to: usize) -> DMat4 {
        let mut above = std::iter::successors(Some(to), |&n| self.nodes[n].parent);
        let top = above.find(|&n| self.under(from, n));
        let up = top.and_then(|top| Some((self.below(top, from)?, self.below(top, to)?)));
        let (from, to) = up.unwrap_or((self.nodes[from].world, self.nodes[to].world));
        to.inverse() * from
    }

    /// Node `top`'s space from that of node `n` under it, by the local transforms between them;
    /// `None` where a prim there resets the transform stack.
    fn below(&self, top: usize, n: usize) -> Option<DMat4> {
        let (mut m, mut at) = (DMat4::IDENTITY, n);
        while at != top {
            let node = &self.nodes[at];
            m = node.local * m;
            at = node.parent.filter(|_| !node.reset)?;
        }
        Some(m)
    }

    /// The path of node `n` from node `top` above it.
    fn path_below(&self, top: usize, n: usize) -> &str {
        let above = self.nodes[top].prim.path().as_str();
        &self.nodes[n].prim.path().as_str()[above.len()..]
    }

    /// The layout's groups from [`UsdSettings::groups`], and each node's partition: the set of
    /// groups whose collection includes its prim, as UsdCollectionAPI's membership rules say.
    fn find_partitions(&mut self) -> Result<(), String> {
        let mut queries = Vec::with_capacity(self.settings.groups.len());
        for g in &self.settings.groups {
            let fail =
                |e: openusd::Error| format!("group {}.collection:{}: {e}", g.prim, g.collection);
            let &node = self
                .by_path
                .get(g.prim.as_str())
                .ok_or_else(|| format!("group prim {} is not on the stage", g.prim))?;
            let prim = &self.nodes[node].prim;
            let collection = usd::CollectionAPI::from_prim(prim, g.collection.as_str())
                .map_err(fail)?
                .ok_or_else(|| format!("{} does not apply collection:{}", g.prim, g.collection))?;
            queries.push(collection.membership_query().map_err(fail)?);
            let mut attributes = Vec::new();
            let r = self.reader(prim);
            for ns in &g.attributes {
                for a in prim.authored_attributes_in_namespace(ns).map_err(fail)? {
                    let Some(value) = r.value(a.name())? else {
                        continue;
                    };
                    let value = attribute_value(value).ok_or_else(|| {
                        format!("{}.{}: no attribute value type holds it", g.prim, a.name())
                    })?;
                    attributes.push(Attribute {
                        name: a.name().to_owned(),
                        value,
                    });
                }
            }
            self.groups.push(Group {
                name: format!("{}.collection:{}", g.prim, g.collection),
                attributes,
            });
        }
        // Each node's membership follows from its own opinion and the rule its parent passes
        // down, which the pre-order of the nodes holds before it.
        let root = sdf::Path::abs_root();
        let seeds: Vec<PathRule> = queries
            .iter()
            .map(|q| q.is_included_below(&root, PathRule::Exclude).1)
            .collect();
        let mut rules: Vec<Vec<PathRule>> = Vec::with_capacity(self.nodes.len());
        let mut index: HashMap<Vec<u32>, usize> = HashMap::from([(Vec::new(), 0)]);
        self.partitions = vec![Vec::new()];
        self.partition_of = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let above = node.parent.map_or(&seeds, |p| &rules[p]);
            let mut held = Vec::new();
            let mut own = Vec::with_capacity(queries.len());
            for (g, q) in queries.iter().enumerate() {
                let (included, rule) = q.is_included_below(node.prim.path(), above[g]);
                if included {
                    held.push(g as u32);
                }
                own.push(rule);
            }
            rules.push(own);
            let p = match index.get(&held) {
                Some(&p) => p,
                None => {
                    index.insert(held.clone(), self.partitions.len());
                    self.partitions.push(held);
                    self.partitions.len() - 1
                }
            };
            self.partition_of.push(p);
        }
        Ok(())
    }

    /// Adds the selected models (or the whole-stage model) for prims no model holds yet, and
    /// models of what each body holds of them ([`Self::holder`]).
    fn select_models(
        &mut self,
        models: &mut Vec<Building>,
        owner: &mut [Option<usize>],
    ) -> Result<(), String> {
        let n = self.nodes.len();
        self.chosen = vec![None; n];
        // Each body's models, by the partition of what they hold.
        let mut of_body: HashMap<(usize, usize), usize> = HashMap::new();
        let drawn = |node: &Node| node.is_geometry() && !node.shown.hidden();
        if self.settings.models.is_empty() {
            let mut shared: HashMap<&str, usize> = HashMap::new();
            for b in self.physics.bodies() {
                *shared.entry(self.nodes[b].name.as_str()).or_default() += 1;
            }
            // What frames the models of each name.
            let mut frames: HashMap<ModelBase, Option<usize>> = models
                .iter()
                .map(|m| (m.name.base().clone(), m.frame))
                .collect();
            let mut rest: HashMap<usize, usize> = HashMap::new();
            for (i, o) in owner.iter_mut().enumerate() {
                if o.is_some() || self.nodes[i].instanced {
                    continue;
                }
                let p = self.partition_of[i];
                let body = match drawn(&self.nodes[i]) {
                    true => self.holder(Base::Stage, i),
                    false => None,
                };
                let Some(b) = body else {
                    *o = Some(*rest.entry(p).or_insert_with(|| {
                        models.push(Building::rest(p));
                        models.len() - 1
                    }));
                    continue;
                };
                *o = Some(*of_body.entry((b, p)).or_insert_with(|| {
                    let node = &self.nodes[b];
                    let alone = shared[node.name.as_str()] == 1;
                    let names = [node.name.as_str(), node.prim.path().as_str()];
                    // Models of other partitions share the name.
                    let free = |s: &ModelName| frames.get(s.base()).is_none_or(|&f| f == Some(b));
                    let name = names[usize::from(!alone)..]
                        .iter()
                        .map(|&n| ModelName::source(n))
                        .find(free)
                        .unwrap_or_else(|| ModelName::new(ModelBase::Node(b as u32)));
                    frames.insert(name.base().clone(), Some(b));
                    let name = match p == self.partition_of[b] {
                        true => name,
                        false => name.with(Derived::Partition(p as u32)),
                    };
                    models.push(Building::new(name, Some(b), None, Some(p)));
                    models.len() - 1
                }));
            }
            return Ok(());
        }
        let first = models.len();
        let mut matched = vec![false; self.settings.models.len()];
        // Each selected prim's model.
        let mut of_prim: HashMap<usize, usize> = HashMap::new();
        for i in 0..n {
            let node = &self.nodes[i];
            if node.instanced {
                continue;
            }
            self.chosen[i] = node.parent.and_then(|p| self.chosen[p]);
            if owner[i].is_some() {
                continue;
            }
            if let Some(top) = self.chosen[i] {
                let base = Base::Selected(top);
                let body = match drawn(node) {
                    true => self.holder(base, i).filter(|&b| b != top),
                    false => None,
                };
                let whole = of_prim[&top];
                owner[i] = Some(match body {
                    None => whole,
                    Some(b) => *of_body.entry((b, top)).or_insert_with(|| {
                        let under = Derived::Body(self.site_name(top, b).into());
                        let name = models[whole].name.with(under);
                        let p = self.partition_of[top];
                        models.push(Building::new(name, Some(b), None, Some(p)));
                        models.len() - 1
                    }),
                });
                continue;
            }
            let mut hit = false;
            for (s, sel) in self.settings.models.iter().enumerate() {
                if node.name.contains(sel.node.as_str()) {
                    matched[s] = true;
                    hit = true;
                }
            }
            if !hit {
                continue;
            }
            let name = ModelName::source(node.name.as_str());
            if models[first..].iter().any(|m| m.name == name) {
                return Err(format!("two selected prims are named {:?}", node.name));
            }
            self.chosen[i] = Some(i);
            of_prim.insert(i, models.len());
            owner[i] = Some(models.len());
            let model = models.push_mut(Building::new(name, Some(i), None, None));
            model.chosen = true;
        }
        if let Some(s) = matched.iter().position(|m| !m) {
            return Err(format!(
                "model pattern {:?} matches no prim",
                self.settings.models[s].node
            ));
        }
        Ok(())
    }

    /// The prototype with root node `root`, made if it is new: its models hold the meshes its
    /// subtree draws, a model for each body in it, and instancers there are left to be placed by
    /// its copies. One that isn't `drawn` holds only physics.
    fn prototype(
        &self,
        root: usize,
        drawn: bool,
        models: &mut Vec<Building>,
        instancing: &mut Instancing,
    ) -> Result<Prototype, String> {
        if let Some(p) = instancing.prototypes.get(&(root, drawn)) {
            return Ok(p.clone());
        }
        let base = Base::Prototype(root);
        let node = &self.nodes[root];
        // Models derived from a name would meet those of the prototype's own binding prims.
        let named = ModelName::source(node.name.as_str());
        let path = ModelName::source(node.prim.path().as_str());
        let name = match [&named, &path].map(|n| models.iter().any(|m| taken(m, n.base()))) {
            [false, _] => named,
            [_, false] => path,
            _ => path.with(Derived::Prototype),
        };
        let add = |models: &mut Vec<Building>, name: ModelName| {
            let model = models.push_mut(Building::new(name, None, None, None));
            model.prototype = Some(root);
            models.len() - 1
        };
        // The body that the root is, if it is one, has the prototype's own name.
        let own = self.holder(base, root);
        let mut groups: Vec<Moving> = Vec::new();
        let mut group_of: HashMap<Option<usize>, usize> = HashMap::new();
        let mut moving = |models: &mut Vec<Building>, groups: &mut Vec<Moving>, holder| {
            *group_of.entry(holder).or_insert_with(|| {
                let name = match holder {
                    _ if holder == own => name.clone(),
                    Some(b) => name.with(Derived::Body(self.site_name(root, b).into())),
                    None => name.with(Derived::Moved),
                };
                groups.push(Moving {
                    holder,
                    models: vec![add(models, name.clone())],
                    name,
                    sites: HashMap::new(),
                    rigged: None,
                });
                groups.len() - 1
            })
        };
        if drawn {
            moving(models, &mut groups, own);
        }
        let mut nested = Vec::new();
        let (mut lights, mut splats, mut sounds) = (Vec::new(), Vec::new(), Vec::new());
        let first_mesh = instancing.meshes.len();
        let drawn_in = match drawn {
            true => self.drawn_in(root)?,
            false => vec![false; node.end - root],
        };
        let mut k = root;
        while k < node.end {
            let at = &self.nodes[k];
            let drawn = drawn_in[k - root];
            if at.ty == "PointInstancer" {
                // An assembly copied whole would need its parts posed per copy.
                if drawn && self.assembly(k)?.is_ok() {
                    return Err(format!(
                        "{}: an instancer that binds its instances to joints, in another \
                         instancer's prototype, is not cooked",
                        at.prim.path().as_str()
                    ));
                }
                if drawn || self.places_physics(k)? {
                    nested.push((k, drawn));
                    if self.moves(k, Some(root)) {
                        instancing.warnings.push(format!(
                            "{}: a prim of its prototype moves this instancer, whose copies stay \
                             where the time read puts them",
                            at.prim.path().as_str()
                        ));
                    }
                }
                k = at.end;
                continue;
            }
            if drawn
                && !matches!(at.ty.as_str(), "Mesh" | "PortalLight")
                && lux::is_light(&at.prim)?
            {
                lights.push(k);
            }
            if drawn && at.particles == Particles::Splats {
                splats.push(k);
            }
            if drawn && at.sound {
                sounds.push(k);
            }
            if drawn {
                instancing.warnings.extend(dropped(at));
            }
            if at.is_geometry() && drawn {
                let mesh = self.scalps.get(&k);
                let skel_root = self.skel_root(k).or_else(|| self.skel_root(*mesh?));
                let binding = match skel_root {
                    Some(r) => self.follows(k, r)?,
                    None => None,
                };
                // A skeleton moves with what holds its root.
                let top = match (&binding, skel_root) {
                    (Some(_), Some(r)) if self.under(r, root) => r,
                    (Some(_), _) => root,
                    (None, _) => k,
                };
                let g = moving(models, &mut groups, self.holder(base, top));
                let group = &mut groups[g];
                let held = match binding {
                    None => group.models[0],
                    Some(b) => {
                        let m = match group.sites.get(&b.site) {
                            Some(&m) => m,
                            None if group.sites.is_empty() => group.models[0],
                            None => {
                                let site = self.site_name(root, b.site).into();
                                let m = add(models, group.name.with(Derived::Binding(site)));
                                group.models.push(m);
                                m
                            }
                        };
                        group.sites.insert(b.site, m);
                        models[m].skinned = true;
                        models[m].root = skel_root;
                        instancing.bound.insert(k, b);
                        m
                    }
                };
                instancing.meshes.push((k, held));
            }
            k += 1;
        }
        // A skeleton's model takes no rig, so what moves beside its skins takes one of its own.
        let rigged = |models: &mut Vec<Building>, group: &mut Moving| {
            let name = group.name.with(Derived::Moved);
            *group.rigged.get_or_insert_with(|| {
                let m = add(models, name);
                group.models.push(m);
                m
            })
        };
        let first: HashMap<usize, usize> = groups.iter().map(|g| g.models[0]).zip(0..).collect();
        let bound = &instancing.bound;
        for h in &mut instancing.meshes[first_mesh..] {
            let Some(&g) = first.get(&h.1) else {
                continue;
            };
            let group = &mut groups[g];
            if !group.sites.is_empty() && !bound.contains_key(&h.0) && self.moves(h.0, Some(root)) {
                h.1 = rigged(models, group);
            }
        }
        // A model made after this holds a rig alone, and no copy places it.
        let placed = |g: &Moving| {
            let holder = g.holder;
            g.models.clone().into_iter().map(move |m| (m, holder))
        };
        let placed = match drawn {
            true => groups.iter().flat_map(placed).collect(),
            false => Vec::new(),
        };
        let known = instancing.followers.iter().any(|f| f.0 == root);
        let followers = self.followers(&Site::new(base));
        if !followers.is_empty() && !known {
            let g = moving(models, &mut groups, None);
            let group = &mut groups[g];
            let m = match group.sites.is_empty() {
                true => group.models[0],
                false => rigged(models, group),
            };
            let of_root = followers.into_iter().map(|n| (root, n, m));
            instancing.followers.extend(of_root);
        }
        let p = Prototype {
            models: placed,
            nested,
            lights,
            splats,
            sounds,
            physical: !self.physics_in(base).is_empty(),
        };
        instancing.prototypes.insert((root, drawn), p.clone());
        Ok(p)
    }

    /// The `Skeleton` node whose joints instancer `ins` binds its instances to, under
    /// [`UsdSettings::parts_from_skin`]: Unreal's `NaniteAssemblySkelBindingAPI` applied, below
    /// a prim with `NaniteAssemblyRootAPI` of `meshType` `skeletalMesh`, whose `skeleton`
    /// targets a skeleton under it (`schema.usda` of Unreal's USD plugin; the binding names
    /// "the joints in the skeleton of the nearest ancestor skeletal mesh Nanite assembly root").
    /// Without such a root the binding means nothing, with a warning, as Unreal skips it.
    fn assembly_skeleton(&mut self, ins: usize) -> Result<Option<usize>, String> {
        match self.assembly(ins)? {
            Ok(skeleton) => Ok(Some(skeleton)),
            Err(warning) => {
                self.warnings.extend(warning);
                Ok(None)
            }
        }
    }

    /// [`Self::assembly_skeleton`]'s answer: the skeleton node, or why the instances are
    /// copies, where that warns.
    fn assembly(&self, ins: usize) -> Result<Result<usize, Option<String>>, String> {
        let prim = &self.nodes[ins].prim;
        let path = prim.path().as_str();
        let fail = |e: openusd::Error| format!("{path}: {e}");
        let binds = prim
            .has_api_schema("NaniteAssemblySkelBindingAPI")
            .map_err(fail)?;
        if !self.settings.parts_from_skin || !binds {
            return Ok(Err(None));
        }
        let mut root = None;
        for n in std::iter::successors(self.nodes[ins].parent, |&n| self.nodes[n].parent) {
            let at = &self.nodes[n].prim;
            if at.has_api_schema("NaniteAssemblyRootAPI").map_err(fail)? {
                root = Some(n);
                break;
            }
        }
        let Some(root) = root else {
            return Ok(Err(Some(format!(
                "{path}: binds joints with no NaniteAssemblyRootAPI prim above it; its instances \
                 are placed as copies"
            ))));
        };
        let root_prim = &self.nodes[root].prim;
        let root_path = root_prim.path().as_str();
        // The schema's fallback `meshType` is `staticMesh`, whose parts bind no joints.
        let kind = self
            .reader(root_prim)
            .token("unreal:naniteAssembly:meshType")?;
        if kind.as_deref() != Some("skeletalMesh") {
            return Ok(Err(Some(format!(
                "{path}: binds joints under {root_path}, a static mesh assembly; its instances \
                 are placed as copies"
            ))));
        }
        let targets = root_prim
            .relationship("unreal:naniteAssembly:skeleton")
            .targets()
            .map_err(|e| format!("{root_path} unreal:naniteAssembly:skeleton: {e}"))?;
        let skeleton = targets.first().and_then(|t| {
            let at = self.by_path.get(t.as_str()).copied()?;
            (self.under(at, root) && self.nodes[at].ty == "Skeleton").then_some(at)
        });
        skeleton.map(Ok).ok_or_else(|| {
            format!("{root_path}: unreal:naniteAssembly:skeleton targets no Skeleton under it")
        })
    }

    /// The copies of the prototype meshes each of `assembled`'s instancers binds to joints of
    /// its skeleton, which join the model that skeleton skins (`meshes` gains them): per mesh
    /// and model, where each copy stands in the bind pose and the joint it binds. Unreal takes
    /// a copy's instance transform without its prototype root's own (`ExcludeProtoXform`),
    /// after the instancer's, and bakes the root's own into the part with its meshes', so a
    /// copy stands where an instancer's copy stands in orr. Each
    /// copy follows one joint as a rigid part: `bindJoints` holds `elementSize` joints per
    /// instance, one for all where constant, with `bindJointWeights`, unauthored "equal
    /// weighting"; one joint of non-zero weight must take the instance.
    fn pin_assembled(
        &mut self,
        assembled: &[(usize, usize)],
        bound: &HashMap<usize, Bound>,
        holders: &[Vec<(usize, DMat4)>],
        models: &[Building],
        meshes: &mut Vec<(usize, usize)>,
    ) -> Result<HashMap<(usize, usize), Vec<Pinned>>, String> {
        let mut pinned: HashMap<(usize, usize), Vec<Pinned>> = HashMap::new();
        for &(ins, skeleton) in assembled {
            let prim = self.nodes[ins].prim.clone();
            let path = prim.path().as_str().to_string();
            let skeleton_path = self.nodes[skeleton].prim.path().as_str().to_string();
            let skins = meshes.iter().find(|h| {
                bound
                    .get(&h.0)
                    .is_some_and(|b| b.skeleton.as_str() == skeleton_path)
            });
            let Some(&(_, o)) = skins else {
                return Err(format!(
                    "{path}: binds joints of {skeleton_path}, which skins no mesh of a model"
                ));
            };
            if models[o].prototype.is_some() || holders[o] != [(o, DMat4::IDENTITY)] {
                return Err(format!(
                    "{path}: an instancer binding joints of a skeleton under a prototype or \
                     baked copies is not cooked"
                ));
            }
            let to_model = self.to_model(&models[o], ins)?;
            let r = self.reader(&prim);
            let time = r.time;
            let api = geom::PrimvarsAPI::from_prim_unchecked(prim.clone());
            let joints = api
                .primvar("unreal:naniteAssembly:bindJoints")
                .map_err(|e| format!("{path}: {e}"))?;
            let fail = |e: openusd_schemas::SchemaError| format!("{path} bindJoints: {e}");
            let names: Option<Vec<tf::Token>> = joints.flattened(time).map_err(fail)?;
            let names: Vec<Rc<str>> = names
                .unwrap_or_default()
                .iter()
                .map(|t| Rc::from(t.as_str()))
                .collect();
            let size = r.element_size(&joints)?;
            let open = |e: openusd::Error| format!("{path} bindJoints: {e}");
            let constant = joints.interpolation().map_err(open)? == geom::Interpolation::Constant;
            let weights = api
                .primvar("unreal:naniteAssembly:bindJointWeights")
                .map_err(|e| format!("{path}: {e}"))?;
            let fail = |e: openusd_schemas::SchemaError| format!("{path} bindJointWeights: {e}");
            let weights: Option<Vec<f32>> = weights.flattened(time).map_err(fail)?;
            let instancer = geom::PointInstancer::from_prim_unchecked(prim.clone());
            let count = instancer
                .proto_indices_at(time)
                .map_err(|e| format!("{path} protoIndices: {e}"))?
                .map_or(0, |v| v.len());
            let runs = if constant { 1 } else { count };
            if names.len() != runs * size {
                return Err(format!(
                    "{path}: {} bindJoints for {count} instances of {size} joints",
                    names.len()
                ));
            }
            if weights.as_ref().is_some_and(|w| w.len() != names.len()) {
                return Err(format!("{path}: not one bindJointWeights per bindJoints"));
            }
            let mut protos = Vec::new();
            let targets = instancer
                .prototypes_rel()
                .targets()
                .map_err(|e| format!("{path} prototypes: {e}"))?;
            for target in targets {
                protos.push(match self.by_path.get(target.as_str()) {
                    Some(&root) => Some(self.assembled_meshes(root)?),
                    None => None,
                });
            }
            let mut warnings = Vec::new();
            let states =
                self.instance_states(ins, protos.len(), f64::from(self.time), &mut warnings)?;
            self.warnings.extend(warnings);
            for state in states {
                let Some(drawn) = &protos[state.proto] else {
                    continue;
                };
                let run = if constant { 0 } else { state.index };
                let mut joint = None;
                for k in run * size..(run + 1) * size {
                    let w = weights.as_ref().map_or(1.0 / size as f32, |w| w[k]);
                    if !(w.is_finite() && w >= 0.0) {
                        return Err(format!("{path}: instance {}: weight {w}", state.index));
                    }
                    if w == 0.0 {
                        continue;
                    }
                    // A joint listed twice is still one joint.
                    if joint.is_some_and(|j: &Rc<str>| *j != names[k]) {
                        return Err(format!(
                            "{path}: instance {} binds more than one joint; a rigid part takes \
                             one",
                            state.index
                        ));
                    }
                    joint = Some(&names[k]);
                }
                let joint = joint
                    .ok_or_else(|| format!("{path}: instance {} binds no joint", state.index))?;
                let copy = to_model * state.transform() * self.root.inverse();
                for &(mesh, to_prototype) in drawn {
                    let key = (mesh, o);
                    let pins = pinned.entry(key).or_insert_with(|| {
                        meshes.push(key);
                        Vec::new()
                    });
                    pins.push(Pinned {
                        transform: copy * to_prototype,
                        joint: Rc::clone(joint),
                        instancer: ins,
                        index: state.index,
                    });
                }
            }
        }
        Ok(pinned)
    }

    /// The meshes prototype `root` draws, as copies an instancer binds to joints, with the
    /// prototype's model space from each one's: one that holds a light, sound, volume or instancer of
    /// its own is not cooked. A mesh a skeleton of the prototype binds, as Unreal's skeletal
    /// assembly parts are, stands as that skeleton skins it rigidly at rest
    /// (`ComputeSkinnedTransform`, in skeleton space), as do points that each hold the same
    /// influences ([`uniform_skin`]); one whose points differ, or that it animates, is not
    /// cooked.
    fn assembled_meshes(&self, root: usize) -> Result<Vec<(usize, DMat4)>, String> {
        let drawn = self.drawn_in(root)?;
        let mut meshes = Vec::new();
        for k in self.subtree(root) {
            let node = &self.nodes[k];
            if !drawn[k - root] {
                continue;
            }
            let other = matches!(node.ty.as_str(), "PointInstancer" | "Volume" | CURVES)
                || (node.ty != "Mesh" && lux::is_light(&node.prim)?)
                || node.particles == Particles::Splats
                || node.sound;
            if other {
                return Err(format!(
                    "{}: a {} in a prototype whose instances bind joints is not cooked",
                    node.prim.path().as_str(),
                    node.ty
                ));
            }
            if node.ty != "Mesh" {
                continue;
            }
            let skel_root = self.skel_root(k).filter(|&r| self.under(r, root));
            let binding = match skel_root {
                Some(r) => self.binding(k, r)?,
                None => None,
            };
            let Some(b) = binding else {
                meshes.push((k, self.to_prototype(root, k)));
                continue;
            };
            let path = node.prim.path().as_str();
            let skeleton = *self
                .by_path
                .get(b.skeleton.as_str())
                .ok_or_else(|| format!("{path}: binds {}, which is not read", b.skeleton))?;
            let fail = |e: openusd::Error| format!("{path}: {e}");
            let rig = usd_skel::Skeleton::from_prim_unchecked(self.nodes[skeleton].prim.clone());
            // Only a bound animation poses the skeleton; others under its root pose nothing.
            if !self
                .bound_sources(b.skeleton.as_str(), &[b.site])?
                .is_empty()
            {
                return Err(format!(
                    "{path}: a skeleton bound to an animation in a prototype whose instances bind \
                     joints is not cooked"
                ));
            }
            let time = usd::TimeCode::new(f64::from(self.time));
            let query = usd_skel::SkeletonQuery::new(&rig).map_err(fail)?;
            let rest = query.map(|q| q.skinning_transforms(time)).transpose();
            // Without `restTransforms` it stands in its bind pose, as `Skel::build` takes it.
            let rest = match rest.map_err(fail)?.flatten() {
                Some(rest) => rest,
                None => {
                    let joints = rig.joint_paths().map_err(fail)?.len();
                    vec![openusd::gf::Mat4d::IDENTITY; joints]
                }
            };
            let skinned = match b
                .query
                .skinned_transform(&usd_skel::Pose::from(rest.clone()), time)
            {
                Ok(Some(skinned)) => Some(skinned),
                Ok(None) => {
                    let joints = rig.joint_paths().map_err(fail)?;
                    uniform_skin(&b, &joints, &rest, time).map_err(|e| format!("{path}: {e}"))?
                }
                Err(e) => return Err(format!("{path}: {e}")),
            };
            let skinned = skinned.ok_or_else(|| {
                format!(
                    "{path}: a prototype mesh its skeleton skins other than rigidly at rest is not \
                     cooked under joint-bound instances"
                )
            })?;
            meshes.push((
                k,
                self.to_prototype(root, skeleton) * read::matrix(&skinned.0),
            ));
        }
        Ok(meshes)
    }

    /// Records the copies of instancer `ins`, whose space `to_scene` takes to scene space, and
    /// of the instancers under its prototypes. `above` lists the instancers being placed.
    fn place(&self, ins: usize, to_scene: DMat4, at: Placer<'_>) -> Result<(), String> {
        let Placer {
            models,
            instancing,
            above,
            world,
            frame,
            partition,
            path,
            within,
            drawn,
        } = at;
        let r = self.reader(&self.nodes[ins].prim);
        if above.contains(&ins) {
            return Err(format!("{}: the instancer is its own prototype", r.path()));
        }
        above.push(ins);
        let instancer = match instancing.instancers.get(&(ins, drawn)) {
            Some(i) => Rc::clone(i),
            None => {
                // A prototype that is inactive or not there has no copies.
                let mut protos = Vec::new();
                let instancer = geom::PointInstancer::from_prim_unchecked(r.prim.clone());
                let targets = instancer.prototypes_rel().targets();
                for path in targets.map_err(|e| format!("{} prototypes: {e}", r.path()))? {
                    let root = self.by_path.get(path.as_str()).copied();
                    protos.push(match root {
                        Some(root) => {
                            Some((root, self.prototype(root, drawn, models, instancing)?))
                        }
                        None => None,
                    });
                }
                let mut warnings = Vec::new();
                let placed = self.placements(ins, protos.len(), &mut warnings)?;
                // Those that move warned at every sample.
                if !self.motions.contains_key(&ins) {
                    instancing.warnings.extend(warnings);
                }
                let i = Rc::new(Instancer { protos, placed });
                instancing.instancers.insert((ins, drawn), Rc::clone(&i));
                i
            }
        };
        let on_body = within.filter(|w| w.carried);
        let mut motion = self.motions.get(&ins);
        if motion.is_some() && on_body.is_some() {
            let warning = format!(
                "{}: its instances move against the body that carries them, where they stay as \
                 the time read puts them",
                r.path()
            );
            instancing.warnings.push(warning);
            motion = None;
        }
        if let Some(motion) = motion {
            if instancer.protos.iter().flatten().any(|(_, p)| p.physical) {
                let warning = format!(
                    "{}: its instances move, which the bodies and colliders of its prototypes \
                     don't follow; they are left out",
                    r.path()
                );
                instancing.warnings.push(warning);
            }
            let at = Placer {
                models: &mut *models,
                instancing: &mut *instancing,
                above: &mut *above,
                world,
                frame,
                partition,
                path: String::new(),
                within: None,
                drawn,
            };
            self.place_moving(ins, motion, &instancer, to_scene, at);
        }
        for (root, p) in instancer.protos.iter().flatten() {
            let hangs = motion.is_some() || frame.is_some();
            for &l in &p.lights {
                let path = self.nodes[l].prim.path().as_str();
                if hangs || self.moves(l, Some(*root)) {
                    return Err(format!(
                        "{path}: a light that moves with its prototype or instancer is not cooked"
                    ));
                }
                if on_body.is_some() || self.holder(Base::Prototype(*root), l).is_some() {
                    let warning = physics::left_behind(path, "light");
                    instancing.warnings.push(warning);
                }
            }
            let rests = [
                (
                    &p.splats,
                    "splat field",
                    splats::at_rest as fn(&str) -> String,
                ),
                (&p.sounds, "sound", audio::at_rest),
            ];
            for (nodes, kind, at_rest) in rests {
                for &n in nodes {
                    let path = self.nodes[n].prim.path().as_str();
                    if hangs || self.moves(n, Some(*root)) {
                        instancing.warnings.push(at_rest(path));
                    }
                    if on_body.is_some() || self.holder(Base::Prototype(*root), n).is_some() {
                        instancing.warnings.push(physics::left_behind(path, kind));
                    }
                }
            }
        }
        for &(proto, index, local) in &instancer.placed {
            let Some((root, p)) = &instancer.protos[proto] else {
                continue;
            };
            let base = Base::Prototype(*root);
            let transform = to_scene * local;
            for &s in &p.splats {
                let at = world * local * self.to_prototype(*root, s);
                instancing.splats.push((s, at, partition));
            }
            for &l in &p.lights {
                let light = transform * self.to_prototype(*root, l);
                instancing.lights.push((l, light, partition));
            }
            for &s in &p.sounds {
                let at = world * local * self.to_prototype(*root, s);
                instancing.sounds.push((s, at, partition));
            }
            let within = within.map(|w| Within {
                local: w.local * local,
                ..w
            });
            let site = (p.physical && motion.is_none()).then(|| {
                instancing.sites.push(Site {
                    base,
                    copy: transform,
                    name: Some(format!("{path}[{index}]")),
                    partition: Some(partition),
                    within,
                    frame,
                });
                instancing.sites.len() - 1
            });
            // The body of the copy that node `n` of it moves with.
            let carrier = |sites: &[Site], n: usize| match site {
                Some(s) => {
                    let body = self.carrier(&sites[s], n)?;
                    Ok::<_, String>(body.map(|b| (s, b)))
                }
                None => Ok(None),
            };
            for &(m, holder) in p.models.iter().filter(|_| motion.is_none()) {
                let body = match holder {
                    Some(b) => carrier(&instancing.sites, b)?,
                    None => within.filter(|w| w.carried).map(|w| w.body),
                };
                let dest = Dest {
                    frame: frame.filter(|_| body.is_none()),
                    partition,
                    body,
                };
                let copies = instancing.copies.entry((m, dest)).or_default();
                copies.push(transform);
                models[m].first_copy.get_or_insert((ins, transform));
            }
            for &(nested, shown) in &p.nested {
                let within = match (site, self.body_at(base, nested)) {
                    (Some(s), Some(b)) => {
                        let carried = carrier(&instancing.sites, nested)?.is_some();
                        Some(Within {
                            body: (s, b),
                            local: self.relative(base, b, nested)?,
                            carried,
                            moves: !carried && self.moves_below(nested, b),
                        })
                    }
                    (None, Some(_)) => None,
                    (_, None) => within.map(|w| Within {
                        local: w.local * self.to_prototype(*root, nested),
                        moves: w.moves || self.moves_in(base, nested),
                        ..w
                    }),
                };
                let below = self.path_below(*root, nested);
                let to_instance = self.to_prototype(*root, nested);
                let at = Placer {
                    models: &mut *models,
                    instancing: &mut *instancing,
                    above: &mut *above,
                    world: world * local * to_instance,
                    frame: frame.filter(|_| !within.is_some_and(|w| w.carried)),
                    partition,
                    path: format!("{path}[{index}]{below}"),
                    within,
                    drawn: drawn && shown,
                };
                self.place(nested, transform * to_instance, at)?;
            }
        }
        above.pop();
        Ok(())
    }

    /// Records the moving copies of instancer `ins`, a set per prototype. What an instancer in
    /// a prototype places stays out of them: a page poses a copy, not the pages it would carry.
    fn place_moving(
        &self,
        ins: usize,
        motion: &Motion,
        instancer: &Instancer,
        to_scene: DMat4,
        at: Placer<'_>,
    ) {
        let Placer {
            models,
            instancing,
            frame,
            partition,
            ..
        } = at;
        let right = self.root.inverse();
        let seconds = |t: &f64| self.timeline.seconds(*t);
        let times: Vec<f64> = motion.times.iter().map(seconds).collect();
        for (proto, entry) in instancer.protos.iter().enumerate() {
            let Some((_, p)) = entry else { continue };
            let held = |&k: &usize| motion.slots[k].0 == proto;
            let slots: Vec<usize> = (0..motion.slots.len()).filter(held).collect();
            if slots.is_empty() {
                continue;
            }
            if !p.nested.is_empty() {
                let r = self.reader(&self.nodes[ins].prim);
                let path = r.path();
                instancing.warnings.push(format!(
                    "{path}: an instancer in a prototype of this one stays where the time read \
                     puts it, as its instances move"
                ));
            }
            let rest: Vec<DMat4> = slots
                .iter()
                .map(|&k| to_scene * motion.rest[k].transform() * right)
                .collect();
            let mut rows = Vec::with_capacity(times.len() * slots.len());
            for k in 0..times.len() {
                let at = k * motion.slots.len();
                rows.extend(slots.iter().map(|&s| motion.rows[at + s]));
            }
            let table = Arc::new(InstanceMotion {
                times: times.clone(),
                rows,
                anchors: slots
                    .iter()
                    .map(|&k| motion.rest[k].position.to_array())
                    .collect(),
                left: to_scene,
                right,
                start: seconds(&f64::from(self.time)),
            });
            // The kernel replaces a record, which need only stand somewhere it can invert.
            let record = |m: &DMat4| {
                let l = DMat3::from_mat4(*m);
                Placed {
                    position: m.w_axis.truncate(),
                    linear: if collapses(l) {
                        orr_math::Mat3::IDENTITY
                    } else {
                        l.as_mat3()
                    },
                }
            };
            let placed: Vec<Placed> = rest.iter().map(record).collect();
            for &(m, _) in &p.models {
                models[m].first_copy.get_or_insert((ins, rest[0]));
                instancing.animated.push(Animated {
                    model: m,
                    dest: Dest {
                        frame,
                        partition,
                        body: None,
                    },
                    placed: placed.clone(),
                    motion: Arc::clone(&table),
                });
            }
        }
    }

    /// Per instance of a `PointInstancer`: its prototype index, its index and the instancer's
    /// space from the prototype's model.
    fn placements(
        &self,
        ins: usize,
        protos: usize,
        warnings: &mut Vec<String>,
    ) -> Result<Vec<(usize, usize, DMat4)>, String> {
        let to_model = self.root.inverse();
        let states = self.instance_states(ins, protos, f64::from(self.time), warnings)?;
        let placed = states
            .iter()
            .map(|s| (s.proto, s.index, s.transform() * to_model));
        Ok(placed.collect())
    }

    /// The instances of `ins` that `time` holds, from there until the next sample of what they
    /// read. `pointInstancer.h` and `UsdGeom_VelocityInterpolation` in `overview.dox` decide it:
    /// `placements` reads them as they stand, and an animated page keeps them per interval.
    fn instance_states(
        &self,
        ins: usize,
        protos: usize,
        time: f64,
        warnings: &mut Vec<String>,
    ) -> Result<Vec<InstanceState>, String> {
        let node = &self.nodes[ins];
        let r = self.reader(&node.prim);
        let r = r.at(time);
        let path = r.path();
        let instancer = geom::PointInstancer::from_prim_unchecked(node.prim.clone());
        let at = usd::TimeCode::new(time);
        let index = instancer.proto_indices_at(at);
        let index = index.map_err(|e| format!("{path} protoIndices: {e}"))?;
        let index = index.unwrap_or_default();
        let count = index.len();
        let around = |name: &str| self.samples_around(&node.prim, name, time);
        // `name` at the sample of `base`, if it stands around the time as `base` does and has one
        // value per instance.
        let mut dropped = Vec::new();
        let mut lined_up = |name: &str, base: Option<Around>, width: usize| match base {
            Some(b) if around(name)? == base => {
                let held = r.at(b.sample).numbers(name)?;
                let (fits, wrong): (Option<Vec<f64>>, _) = match held {
                    Some(v) if v.len() == width * count => (Some(v), None),
                    Some(v) => (None, Some(v.len() / width)),
                    None => (None, None),
                };
                dropped.extend(wrong.map(|n| {
                    format!("{path} {name} at {time}: {n} for {count} protoIndices; dropped")
                }));
                Ok::<_, String>(fits)
            }
            _ => Ok(None),
        };
        let orientation = self.orientation_attribute(&r)?;
        let moved = around("positions")?;
        let turned = around(orientation)?;
        let velocities = lined_up("velocities", moved, 3)?;
        let accelerations = match velocities {
            Some(_) => lined_up("accelerations", around("velocities")?, 3)?,
            None => None,
        };
        let spins = lined_up("angularVelocities", turned, 3)?;
        warnings.append(&mut dropped);
        // Without a rate to extrapolate by, values interpolate, but for samples of different
        // lengths, which hold the lower; with one, all hold.
        let rated = velocities.is_some() || spins.is_some();
        let per_second = self.stage.time_codes_per_second();
        let read = |name: &str, base: Option<Around>, width: usize| {
            let Some(b) = base else {
                let lower = r.numbers(name)?;
                return Ok::<_, String>(lower.map(|lower| Sampled { lower, upper: None }));
            };
            let Some(lower) = r.at(b.sample).numbers(name)? else {
                return Ok(None);
            };
            let between = !rated && b.lower <= time && time < b.upper;
            let upper = match between && lower.len() == width * count {
                true => r
                    .at(b.upper)
                    .numbers(name)?
                    .filter(|u| u.len() == lower.len()),
                false => None,
            };
            let span = b.upper - b.lower;
            let upper = upper.map(|u| (u, (time - b.lower) / span, span / per_second));
            Ok(Some(Sampled { lower, upper }))
        };
        let positions = read("positions", moved, 3)?;
        let orientations = read(orientation, turned, 4)?.filter(|v| !v.lower.is_empty());
        let scales = read("scales", around("scales")?, 3)?.filter(|v| !v.lower.is_empty());
        let since = |b: Option<Around>| b.map_or_default(|b| (time - b.sample) / per_second);
        let (moved_for, turned_for) = (since(moved), since(turned));
        let ids = instancer
            .ids_at(at)
            .map_err(|e| format!("{path} ids: {e}"))?;
        // An attribute of another length than `protoIndices` leaves nothing to place at this time.
        let lengths = [
            (
                "positions",
                Some(positions.as_ref().map_or_default(|v| v.lower.len() / 3)),
            ),
            (
                orientation,
                orientations.as_ref().map(|v| v.lower.len() / 4),
            ),
            ("scales", scales.as_ref().map(|v| v.lower.len() / 3)),
            // An empty `ids` names no instance, so it masks none (`ComputeMaskAtTime`).
            ("ids", ids.as_ref().filter(|v| !v.is_empty()).map(Vec::len)),
        ];
        if let Some((name, n)) = lengths
            .iter()
            .find_map(|&(name, n)| Some((name, n?)).filter(|l| l.1 != count))
        {
            warnings.push(format!(
                "{path} {name} at {time}: {n} for {count} protoIndices; no instances there"
            ));
            return Ok(Vec::new());
        }
        let known = |&p: &i32| usize::try_from(p).is_ok_and(|p| p < protos);
        if let Some(p) = index.iter().find(|p| !known(p)) {
            warnings.push(format!(
                "{path}: protoIndex {p} of {protos} prototypes; no instances at that sample"
            ));
            return Ok(Vec::new());
        }
        let inactive = node.prim.metadata::<vt::Value>("inactiveIds");
        let inactive = inactive.map_err(|e| format!("{path} inactiveIds: {e}"))?;
        if inactive.is_some_and(|v| !matches!(v, vt::Value::Int64ListOp(_))) {
            return Err(format!("{path} inactiveIds: not an int64 list op"));
        }
        // An instance's id is its index where `ids` holds none.
        let named = ids.unwrap_or_else(|| (0..count as i64).collect());
        let mask = instancer.mask_at(at, Some(&named));
        let mask = mask.map_err(|e| format!("{path} at {time}: {e}"))?;
        let mut out = Vec::with_capacity(count);
        for (i, &p) in index.iter().enumerate() {
            if mask.get(i) == Some(&false) {
                continue;
            }
            let proto = p as usize;
            let vector = |v: &Option<Vec<f64>>| {
                v.as_ref()
                    .map_or(DVec3::ZERO, |v| DVec3::from_slice(&v[3 * i..]))
            };
            // Between samples a line is a velocity, and a slerp a spin.
            let three = |v: &[f64]| DVec3::from_slice(&v[3 * i..]);
            let (mut position, mut velocity, mut acceleration) = match &positions {
                Some(Sampled {
                    lower,
                    upper: Some((upper, u, span)),
                }) => {
                    let (a, b) = (three(lower), three(upper));
                    (a + (b - a) * *u, (b - a) / *span, DVec3::ZERO)
                }
                Some(s) => (three(&s.lower), DVec3::ZERO, DVec3::ZERO),
                None => (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO),
            };
            if velocities.is_some() {
                let (v, a) = (vector(&velocities), vector(&accelerations));
                position += moved_for * (v + a * (moved_for * 0.5));
                velocity = v + a * moved_for;
                acceleration = a;
            }
            let (rotation, spin) = match &orientations {
                Some(Sampled {
                    lower,
                    upper: Some((upper, u, span)),
                }) => {
                    let a = read::quat(&lower[4 * i..]).normalize();
                    let mut b = read::quat(&upper[4 * i..]).normalize();
                    if a.dot(b) < 0.0 {
                        b = -b;
                    }
                    let (axis, angle) = (b * a.inverse()).to_axis_angle();
                    let at = DQuat::from_axis_angle(axis, angle * *u) * a;
                    (at, axis * angle.to_degrees() / *span)
                }
                Some(s) => {
                    let spin = vector(&spins);
                    let turn = (turned_for * spin.length()).to_radians();
                    let by = DQuat::from_axis_angle(spin.normalize_or(DVec3::X), turn);
                    (by * read::quat(&s.lower[4 * i..]).normalize(), spin)
                }
                None => (DQuat::IDENTITY, DVec3::ZERO),
            };
            let (scale, growth) = match &scales {
                Some(Sampled {
                    lower,
                    upper: Some((upper, u, span)),
                }) => {
                    let (a, b) = (three(lower), three(upper));
                    (a + (b - a) * *u, (b - a) / *span)
                }
                Some(s) => (three(&s.lower), DVec3::ZERO),
                None => (DVec3::ONE, DVec3::ZERO),
            };
            let state = InstanceState {
                index: i,
                proto,
                position,
                velocity,
                acceleration,
                rotation,
                spin,
                scale,
                growth,
            };
            if state.is_finite() {
                out.push(state);
            } else {
                warnings.push(format!(
                    "{path}: instance {i} is not finite; it is skipped at that sample"
                ));
            }
        }
        Ok(out)
    }

    /// Finds the instancers whose instances move by their own attributes.
    fn find_motions(&mut self) -> Result<(), String> {
        let mut motions = HashMap::new();
        for i in 0..self.nodes.len() {
            if self.nodes[i].ty != "PointInstancer" {
                continue;
            }
            let mut warnings = Vec::new();
            if let Some(m) = self.instance_motion(i, &mut warnings)? {
                motions.insert(i, m);
            }
            self.warnings.extend(warnings);
        }
        self.motions = motions;
        Ok(())
    }

    /// The motion of instancer `ins`, `None` where nothing moves. Every interval runs from a
    /// sample of what steps or interpolates to the next, all else is constant in it: rates apply
    /// only between samples of their own at both its ends, or none at all.
    fn instance_motion(
        &self,
        ins: usize,
        warnings: &mut Vec<String>,
    ) -> Result<Option<Motion>, String> {
        let node = &self.nodes[ins];
        let r = self.reader(&node.prim);
        let path = r.path();
        let mut samples = Vec::new();
        for name in [
            "positions",
            self.orientation_attribute(&r)?,
            "scales",
            "protoIndices",
            "ids",
            "invisibleIds",
        ] {
            let held = node.prim.attribute(name).time_sample_times();
            samples.extend(held.map_err(|e| format!("{path} {name}: {e}"))?);
        }
        samples.sort_by(f64::total_cmp);
        samples.dedup();
        let Some(&first) = samples.first() else {
            return Ok(None);
        };
        let instancer = geom::PointInstancer::from_prim_unchecked(node.prim.clone());
        let protos = instancer.prototypes_rel().targets();
        let protos = protos.map_err(|e| format!("{path} prototypes: {e}"))?.len();
        // The first interval runs back from the first sample, which only a rate can move.
        let times: Vec<f64> = std::iter::once(first - 1.0).chain(samples).collect();
        let mut keys = Vec::with_capacity(times.len());
        for &t in &times {
            keys.push(self.instance_states(ins, protos, t, warnings)?);
        }
        let same = |a: &InstanceState, b: &InstanceState| {
            a.index == b.index
                && a.proto == b.proto
                && a.transform() == b.transform()
                && a.holds_still()
                && b.holds_still()
        };
        let still = keys
            .iter()
            .all(|k| k.len() == keys[0].len() && k.iter().zip(&keys[0]).all(|(a, b)| same(a, b)));
        if still {
            return Ok(None);
        }
        let mut slots: Vec<(usize, usize)> =
            keys.iter().flatten().map(|s| (s.proto, s.index)).collect();
        slots.sort_unstable();
        slots.dedup();
        let slot_of = |s: &InstanceState| {
            slots
                .binary_search(&(s.proto, s.index))
                .expect("every state has a slot")
        };
        let mut rest: Vec<Option<InstanceState>> = vec![None; slots.len()];
        for s in keys.iter().flatten() {
            rest[slot_of(s)].get_or_insert(*s);
        }
        let now = self.instance_states(ins, protos, f64::from(self.time), &mut Vec::new())?;
        for s in &now {
            rest[slot_of(s)] = Some(*s);
        }
        let rest: Vec<InstanceState> = rest
            .into_iter()
            .map(|s| s.expect("every slot has a key"))
            .collect();
        let mut rows = vec![MotionRow::default(); times.len() * slots.len()];
        for (k, states) in keys.iter().enumerate() {
            for s in states {
                let slot = slot_of(s);
                rows[k * slots.len() + slot] = s.row(rest[slot].position);
            }
        }
        Ok(Some(Motion {
            times,
            slots,
            rows,
            rest,
        }))
    }

    /// Where attribute `name` of `prim` stands around `time`, `None` without samples: as
    /// `_GetAttrForTransforms` in `samplingUtils.cpp` finds it, the samples around the time just
    /// past it where the time is on a sample, so that alignment is judged on the interval ahead.
    fn samples_around(
        &self,
        prim: &usd::Prim,
        name: &str,
        time: f64,
    ) -> Result<Option<Around>, String> {
        let bracket = |t: f64| {
            prim.attribute(name)
                .bracketing_time_samples(usd::TimeCode::new(t))
                .map_err(|e| format!("{} {name}: {e}", prim.path().as_str()))
        };
        let Some((sample, upper)) = bracket(time)? else {
            return Ok(None);
        };
        let (lower, upper) = if sample == upper {
            bracket(time + SAFE_STEP)?.unwrap_or((sample, upper))
        } else {
            (sample, upper)
        };
        Ok(Some(Around {
            sample,
            lower,
            upper,
        }))
    }

    /// The attribute orientations come from (`UsesOrientationsf`): `orientationsf`, where its
    /// earliest sample (or default without samples) is not empty.
    fn orientation_attribute(&self, r: &PrimReader<'_>) -> Result<&'static str, String> {
        let instancer = geom::PointInstancer::from_prim_unchecked(r.prim.clone());
        let (f, _) = instancer
            .uses_orientationsf()
            .map_err(|e| format!("{}: {e}", r.path()))?;
        Ok(if f { "orientationsf" } else { "orientations" })
    }

    /// What names skeleton binding `site` beside others under node `root`: its path under
    /// `root`, or its absolute path, which starts with `/`, where it stands elsewhere.
    fn site_name(&self, root: usize, site: usize) -> &str {
        let path = self.nodes[site].prim.path().as_str();
        let under = path.strip_prefix(self.nodes[root].prim.path().as_str());
        under.and_then(|p| p.strip_prefix('/')).unwrap_or(path)
    }

    /// Material `m`, or its copy whose object space maps read through `baked`.
    fn object_frame_material(&mut self, m: usize, baked: DMat3) -> usize {
        let rows = crate::import::normal_matrix(baked)
            .transpose()
            .as_mat3()
            .to_cols_array_2d();
        // On a grid far finer than a map's texels, turns that only rounding parts share a copy: a
        // cosine of 90 degrees reads 6e-17 where another prim states 0. Adding zero turns -0.0
        // into 0.0.
        let step = 2f32.powi(20);
        let frame: [[f32; 3]; 3] = std::array::from_fn(|r| {
            std::array::from_fn(|c| ((rows[r][c] - f32::from(r == c)) * step).round() / step + 0.0)
        });
        if frame == [[0.0; 3]; 3] {
            return m;
        }
        let key = (m, frame.map(|row| row.map(f32::to_bits)));
        if let Some(&turned) = self.object_frames.get(&key) {
            return turned;
        }
        let mut copy = self.materials[m].clone();
        copy.name = copy
            .name
            .with(Variant::Object(self.object_frames.len() as u32));
        copy.material.object_frame = frame;
        // Its back turns with it.
        copy.back = copy.back.map(|b| self.object_frame_material(b, baked));
        self.materials.push(copy);
        self.frames.push(self.frames[m].clone());
        let turned = self.materials.len() - 1;
        self.object_frames.insert(key, turned);
        turned
    }

    /// The indices of scene material `m` and its back, where it has one.
    fn side_indices(&self, m: usize) -> impl Iterator<Item = usize> {
        std::iter::once(m).chain(self.materials[m].back)
    }

    /// Scene material `m` and its back, where it has one.
    fn sides(&self, m: usize) -> impl Iterator<Item = &SceneMaterial> {
        self.side_indices(m).map(|s| &self.materials[s])
    }

    /// Whether scene material `m`, or its back, reads tangents.
    fn reads_tangents(&self, m: usize) -> bool {
        self.sides(m).any(|s| s.tangent_set().is_some())
    }

    /// Whether scene material `m`, or its back, maps normals in object space.
    fn object_normals(&self, m: usize) -> bool {
        self.sides(m).any(|s| s.material.object_normals != 0)
    }

    /// The nearest `SkelRoot` at or above node `n`.
    fn skel_root(&self, n: usize) -> Option<usize> {
        std::iter::successors(Some(n), |&i| self.nodes[i].parent)
            .find(|&i| self.nodes[i].ty == "SkelRoot")
    }

    /// How mesh `m` under `SkelRoot` `root` binds a skeleton, as `UsdSkelCache` resolves it: by
    /// the joint influences and `skel:skeleton` it or the nearest prim above it up to the root
    /// states through `SkelBindingAPI`, where that names a `Skeleton`.
    fn binding(&self, m: usize, root: usize) -> Result<Option<Bound>, String> {
        let prim = &self.nodes[m].prim;
        let path = prim.path().as_str();
        let query = {
            let (cache, populated) = &mut *self.skel_cache.borrow_mut();
            if populated.insert(root) {
                let r = usd_skel::Root::from_prim_unchecked(self.nodes[root].prim.clone());
                let all = usd::PrimPredicate::ALL;
                let filled = cache.populate(&r, all);
                filled.map_err(|e| format!("{}: {e}", self.nodes[root].prim.path().as_str()))?;
            }
            cache.skinning_query(prim).cloned()
        };
        let Some(query) = query else {
            return Ok(None);
        };
        if !query.has_joint_influences() {
            if query.joint_indices_primvar().is_some() || query.joint_weights_primvar().is_some() {
                self.skel_warnings.borrow_mut().push(format!(
                    "{path}: joint influences that are not both constant or both vertex with one \
                     elementSize bind nothing"
                ));
            }
            return Ok(None);
        }
        let held = query.joint_influences(self.time);
        let held = held.map_err(|e| format!("{path} joint influences: {e}"))?;
        let points = || {
            let mesh = geom::Mesh::from_prim_unchecked(prim.clone());
            let points = mesh.points_at(self.time);
            let points = points.map_err(|e| format!("{path} points: {e}"))?;
            Ok::<_, String>(points.map_or(0, |p| p.len()))
        };
        let size = query.influences_per_component();
        let influences = match held {
            Some(h) if query.is_rigidly_deformed() || h.0.len() == points()? * size => h,
            // `ComputeJointInfluences` and `ComputeVaryingJointInfluences` give none.
            _ => {
                self.skel_warnings.borrow_mut().push(format!(
                    "{path}: joint influences that hold no value at the time read, or not one run \
                     of {size} for each point, bind nothing"
                ));
                return Ok(None);
            }
        };
        let fail = |e: openusd::Error| format!("{path} skel:skeleton: {e}");
        let mut at = Some(m);
        while let Some(n) = at {
            let api = usd_skel::BindingAPI::from_prim(self.nodes[n].prim.clone()).map_err(fail)?;
            if let Some(api) = api
                && api.skeleton_rel().has_authored_targets().map_err(fail)?
            {
                let skeleton = api.skeleton().map_err(fail)?;
                let Some(skeleton) =
                    skeleton.filter(|s| self.by_path.contains_key(s.path().as_str()))
                else {
                    return Ok(None);
                };
                return Ok(Some(Bound {
                    node: m,
                    skeleton: skeleton.path().clone(),
                    site: n,
                    query,
                    influences,
                }));
            }
            at = self.nodes[n].parent.filter(|_| n != root);
        }
        Ok(None)
    }

    /// The animation bound at node `n`: the `skel:animationSource` there or on its nearest
    /// ancestor that states one through `SkelBindingAPI`. A target that is deactivated binds
    /// nothing.
    fn animation_source(&self, n: usize) -> Result<Option<usize>, String> {
        let prim = &self.nodes[n].prim;
        let api = usd_skel::BindingAPI::from_prim_unchecked(prim.clone());
        let anim = api.inherited_animation_source();
        let anim =
            anim.map_err(|e| format!("{} skel:animationSource: {e}", prim.path().as_str()))?;
        Ok(anim.and_then(|a| self.by_path.get(a.path().as_str()).copied()))
    }

    /// The animations bound to skeleton `path`: the `skel:animationSource` in force where it is
    /// bound (nodes `sites`) and on the skeleton.
    fn bound_sources(&self, path: &str, sites: &[usize]) -> Result<Vec<usize>, String> {
        let mut sources: Vec<usize> = Vec::new();
        for &n in sites.iter().chain(self.by_path.get(path)) {
            sources.extend(self.animation_source(n)?);
        }
        Ok(sources)
    }

    /// [`skel::Skel::posed`] by the animations bound to skeleton `s`, at the time read.
    fn posed(&self, s: &RootSkeleton) -> Result<Vec<Vec<DMat3>>, String> {
        let sources = self.bound_sources(&s.path, &s.sites)?;
        let anims = sources.iter().map(|&n| self.nodes[n].prim.clone());
        s.skel
            .posed(&anims.collect::<Vec<_>>(), &s.space, self.time)
    }

    /// The animations skeleton `path` takes clips from: those bound to it
    /// ([`Self::bound_sources`]) and every animation under its skeletal root, node `root`.
    fn clip_sources(&self, path: &str, root: usize, sites: &[usize]) -> Result<Vec<usize>, String> {
        let mut sources = self.bound_sources(path, sites)?;
        sources.extend(self.subtree(root).filter(|&i| {
            let node = &self.nodes[i];
            node.ty == "SkelAnimation" && node.instanced == self.nodes[root].instanced
        }));
        sources.sort_unstable();
        sources.dedup();
        Ok(sources)
    }

    /// Clips of skeleton `path`: the `skel:animationSource` in force where it is bound (nodes
    /// `sites`) and on the skeleton, and every animation under its skeletal root, node `root`.
    fn clips(
        &self,
        path: &str,
        (sk, space): (&skel::Skel, &RigSpace),
        root: usize,
        sites: &[usize],
    ) -> Result<Vec<(String, ClipSource)>, String> {
        let sources = self.clip_sources(path, root, sites)?;
        let mut xforms = self.xform_channels(&sk.prims)?;
        space.channels(&sk.info, &mut xforms);
        let mut clips = Vec::new();
        for i in sources {
            let node = &self.nodes[i];
            if let Some(c) = sk.clip(&node.prim, &self.timeline, &xforms, space)? {
                clips.push((node.name.clone(), c));
            }
        }
        if clips.is_empty()
            && let Some(c) = self.xform_clip(&xforms)
        {
            clips.push((XFORM_CLIP.to_string(), c));
        }
        let mut count: HashMap<String, usize> = HashMap::new();
        for (n, _) in &clips {
            *count.entry(n.clone()).or_default() += 1;
        }
        Ok(clips
            .into_iter()
            .enumerate()
            .map(|(k, (n, c))| (if count[&n] == 1 { n } else { k.to_string() }, c))
            .collect())
    }

    /// The `Material` bound to `prim` for `purpose`, as `ComputeBoundMaterial` resolves it with
    /// `supportLegacyBindings`, its default: a binding counts on a prim without
    /// `MaterialBindingAPI`, which the stage's warnings list as USD warns of them. A binding to a
    /// prim that is no `Material` binds nothing.
    fn bound_material(
        &mut self,
        prim: &usd::Prim,
        purpose: &'static str,
    ) -> Result<Option<sdf::Path>, String> {
        let path = prim.path().as_str();
        let fail = |e: openusd::Error| format!("{path} material binding: {e}");
        for p in prim.ancestors() {
            // A prim checked before was checked with all of its ancestors.
            let checked = (p.path().as_str().to_string(), purpose);
            if self.checked.contains(&checked) {
                break;
            }
            self.check_collection_bindings(&p, purpose)?;
        }
        let api = usd_shade::MaterialBindingAPI::from_prim_unchecked(prim.clone());
        let resolved = api.resolve_binding(purpose, true, &mut self.binding_cache);
        let Some(resolved) = resolved.map_err(fail)? else {
            return Ok(None);
        };
        let site = resolved.rel().prim();
        let applied = site.has_api_schema(usd_shade::tokens::MATERIAL_BINDING_API);
        if !applied.map_err(fail)? {
            self.unapplied.insert(site.path().as_str().to_string());
        }
        let target = resolved.material_path();
        match resolved.material().map_err(fail)? {
            Some(_) => Ok(Some(target.clone())),
            None => {
                let warning = format!(
                    "{path}: binds {target}, which is not a Material; it takes the default material"
                );
                self.warnings.push(warning);
                Ok(None)
            }
        }
    }

    /// Warns of the collection bindings `prim` states for `purpose` that bind nothing: those that
    /// target no collection and material, and those that target no applied collection.
    fn check_collection_bindings(
        &mut self,
        prim: &usd::Prim,
        purpose: &'static str,
    ) -> Result<(), String> {
        let fail = |e: openusd::Error| format!("{} material binding: {e}", prim.path().as_str());
        let api = usd_shade::MaterialBindingAPI::from_prim_unchecked(prim.clone());
        for purpose in [usd_shade::tokens::ALL_PURPOSE, purpose] {
            if !self
                .checked
                .insert((prim.path().as_str().to_string(), purpose))
            {
                continue;
            }
            for rel in api.collection_binding_rels(purpose).map_err(fail)? {
                let binding = usd_shade::CollectionBinding::new(rel.clone()).map_err(fail)?;
                let missing = match &binding {
                    None => "targets no collection and material",
                    Some(b) if b.collection().map_err(fail)?.is_none() => {
                        "targets no applied collection"
                    }
                    Some(_) => continue,
                };
                let targets = rel.targets().map_err(fail)?;
                let targets: Vec<String> = targets.iter().map(ToString::to_string).collect();
                self.warnings.push(format!(
                    "{}: {missing} ({}), so it binds nothing",
                    rel.path(),
                    targets.join(", ")
                ));
            }
        }
        Ok(())
    }

    /// The `Material` that shades `prim`.
    fn look(&mut self, prim: &usd::Prim) -> Result<Option<sdf::Path>, String> {
        let Some(path) = self.bound_material(prim, usd_shade::tokens::FULL)? else {
            return Ok(None);
        };
        let material = usd_shade::Material::get(&self.stage, path.clone());
        let material = material.map_err(|e| format!("{path}: {e}"))?;
        let physics = material.map_or(Ok(false), |m| shade::is_physics_alone(&m))?;
        Ok((!physics).then_some(path))
    }

    /// The scene materials mesh prim `i` binds.
    fn bindings(&mut self, i: usize, double_sided: bool) -> Result<Bindings, String> {
        let prim = self.nodes[i].prim.clone();
        let base = self.look(&prim)?;
        let base = self.material(base, double_sided, i)?;
        let mut subsets = Vec::new();
        for (subset, faces) in self.material_subsets(i)? {
            let m = self.look(&subset)?;
            let m = self.material(m, double_sided, i)?;
            subsets.push((subset.path().as_str().to_string(), faces, m));
        }
        Ok(Bindings { base, subsets })
    }

    /// The `GeomSubset`s of faces of family `materialBind` of mesh prim `i`, with their faces.
    fn material_subsets(&self, i: usize) -> Result<Vec<(geom::Subset, Vec<i32>)>, String> {
        let mut out = Vec::new();
        // The mesh's own children, which an instance proxy's are too.
        let of_mesh = |&k: &usize| {
            let node = &self.nodes[k];
            node.parent == Some(i) && node.ty == "GeomSubset"
        };
        for k in self.subtree(i).filter(of_mesh) {
            let subset = geom::Subset::from_prim_unchecked(self.nodes[k].prim.clone());
            let path = self.nodes[k].prim.path().as_str();
            let fail = |e: openusd::Error| format!("{path}: {e}");
            let family = subset.family_name().map_err(fail)?;
            let element = subset
                .element_type_attr()
                .get::<tf::Token>()
                .map_err(fail)?;
            if family.as_deref() != Some(usd_shade::tokens::MATERIAL_BIND)
                || element.as_deref() != Some(geom::ElementType::Face.as_token())
            {
                continue;
            }
            let faces = subset.indices_at(self.time).map_err(fail)?;
            out.push((subset, faces.unwrap_or_default()));
        }
        Ok(out)
    }

    /// Scene material per face of `mesh`, which binds `bindings`.
    fn face_materials(&self, bindings: &Bindings, mesh: &MeshPrim) -> Result<Vec<usize>, String> {
        let mut faces = vec![bindings.base; mesh.counts.len()];
        for (path, indices, m) in &bindings.subsets {
            for &f in indices {
                let slot = usize::try_from(f)
                    .ok()
                    .and_then(|f| faces.get_mut(f))
                    .ok_or_else(|| format!("{path}: face {f} past the mesh"))?;
                *slot = *m;
            }
        }
        Ok(faces)
    }

    /// The shading of a material prim, read the first time it is asked for.
    fn network(&mut self, p: &sdf::Path) -> Result<Rc<Shading>, String> {
        if let Some(s) = self.networks.get(p.as_str()) {
            return Ok(Rc::clone(s));
        }
        let (images, image_of, reads) = (&mut self.images, &mut self.image_of, &self.reads);
        let mut load = |a: &sdf::AssetPath| load_image(images, image_of, reads, a);
        let material =
            usd_shade::Material::get(&self.stage, p.clone()).map_err(|e| e.to_string())?;
        let material = material.ok_or_else(|| format!("{p} is not a Material"))?;
        let shaded = shade::network(&material, self.time, &mut load, &mut self.spaces)?;
        let shade::Shaded {
            net,
            surface,
            displacement,
            warnings,
        } = shaded;
        self.warnings.extend(warnings);
        let mut reads = net.primvar_reads();
        let other_uvs = net.coordinate_reads().any(|name| name != self.settings.uv);
        if other_uvs {
            for uv in self.settings.uv_sets() {
                if !reads.iter().any(|r| r == uv) {
                    reads.push(uv.to_string());
                }
            }
        }
        let s = Rc::new(Shading {
            reads,
            other_uvs,
            net,
            surface,
            displacement,
        });
        self.networks.insert(p.as_str().to_string(), Rc::clone(&s));
        Ok(s)
    }

    /// Settles the uv sets and tangent frames of a material `prim` with faces `sides` and readers
    /// of `reads` on a prim of `shape`: per face, the primvars PS's `frame:*` inputs name, by
    /// default `tangents`, `binormals` and those of the uv set the face follows. The sets are the
    /// settings', where the textures leave room for the other primvars they read.
    fn settle_frames(
        &mut self,
        prim: Option<&sdf::Path>,
        sides: &mut [SceneMaterial],
        reads: &[(String, shading::Primvar)],
        shape: Shape,
    ) -> Result<Vec<Frame>, String> {
        let [mut tangents, mut binormals, mut st] = [const { None }; 3];
        if let Some(p) = prim {
            let prim = self.stage.prim(p.clone()).map_err(|e| e.to_string())?;
            let r = self.reader(&prim);
            tangents = r.token("inputs:frame:tangentsPrimvarName")?;
            binormals = r.token("inputs:frame:binormalsPrimvarName")?;
            st = r.token("inputs:frame:stPrimvarName")?;
        }
        let mut sets: Vec<String> = self.settings.uv_sets().map(str::to_string).collect();
        // Where the mesh lacks the first set, a frame follows its normal map's.
        let lacks = reads
            .iter()
            .any(|(name, held)| *name == self.settings.uv && *held != shading::Primvar::Uv(0));
        let mut follows = Vec::new();
        for side in &*sides {
            let set = usize::from(side.material.tangent_set());
            if st.is_none() && set >= sets.len() && side.tangent_set().is_some() {
                self.warnings.push(format!(
                    "material {}: its tangents follow uv set {set}, which the settings name no \
                     primvar for; they follow uv set 0",
                    prim.map_or("", |p| p.as_str())
                ));
            }
            let own = sets.get(set).unwrap_or(&sets[0]);
            follows.push(match &st {
                None if lacks && *own == sets[0] => None,
                st => Some(st.as_ref().unwrap_or(own).clone()),
            });
        }
        // Curves hold one set, and their tangents run along them. Triangles hold tangents of any
        // primvar, which a cage doesn't. A linked surface can read any set the prim holds.
        let mut used = [false, shape == Shape::Strands];
        for (side, name) in sides.iter().zip(&follows) {
            let m = &side.material;
            if shape == Shape::Cage && side.tangent_set().is_some() {
                let set = sets.iter().position(|s| Some(s) == name.as_ref());
                set.into_iter().for_each(|s| used[s] = true);
            }
            for (_, held) in reads.iter().filter(|_| m.surface != 0) {
                if let shading::Primvar::Uv(set) = held {
                    used[usize::from(*set)] = true;
                }
            }
            if shape != Shape::Strands && m.coat_frame_uv != Material::FRAME_NORMAL_MAP {
                used[usize::from(m.coat_tangent_set())] = true;
            }
        }
        let mut textures: Vec<_> = sides.iter_mut().map(|s| &mut s.textures).collect();
        let left = shading::settle_uv_sets(&mut textures, reads, used, &mut sets);
        if !left.is_empty() {
            let left = left.join(", ");
            if shape != Shape::Strands {
                return Err(format!(
                    "texture coordinates read primvars {left} besides those of the two uv sets"
                ));
            }
            let prim = prim.map_or("", |p| p.as_str());
            self.warnings.push(format!(
                "material {prim}: texture coordinates read primvars {left} besides {}, but curves \
                 hold one uv set, which stands in for them",
                sets[0]
            ));
        }
        let frame = |(side, name): (&mut SceneMaterial, Option<String>)| {
            let set = match &name {
                Some(name) => sets.iter().position(|s| s == name),
                None => Some(side.tangent_set().unwrap_or(0)),
            };
            if set != Some(side.material.tangent_set().into()) {
                side.material.frame_uv = match set {
                    Some(0) => Material::FRAME_UV0,
                    Some(_) => Material::FRAME_UV1,
                    None => Material::FRAME_OTHER,
                };
            }
            Frame {
                tangents: tangents.clone().unwrap_or_else(|| "tangents".into()),
                binormals: binormals.clone().unwrap_or_else(|| "binormals".into()),
                set: set.unwrap_or(0),
                st: name.filter(|_| set.is_none()),
                sets: sets.clone(),
                vertex: Vec::new(),
            }
        };
        Ok(sides.iter_mut().zip(follows).map(frame).collect())
    }

    /// What mesh prim `mesh` holds for primvar `name`, as `FindPrimvarWithInheritance` finds it:
    /// its own, else the nearest ancestor's that is constant.
    fn primvar(
        &self,
        mesh: usize,
        name: &str,
        warnings: &mut Vec<String>,
    ) -> Result<shading::Primvar, String> {
        let prim = &self.nodes[mesh].prim;
        let (reach, sets) = match self.drawn_facts(mesh)?.shape {
            Shape::Faces => (1.0, 2),
            Shape::Cage | Shape::Refined => (SMOOTH_COLOR_REACH, 2),
            Shape::Strands => (SMOOTH_COLOR_REACH, 1),
        };
        let set = self.settings.uv_sets().take(sets).position(|s| s == name);
        let api = geom::PrimvarsAPI::from_prim_unchecked(prim.clone());
        let found = match api.primvar_with_inheritance(name) {
            Ok(Some(found)) => found,
            // `GetPrimvar` gives an invalid primvar for a name no primvar has.
            Ok(None) | Err(openusd_schemas::SchemaError::InvalidPrimvarName { .. }) => {
                return Ok(shading::Primvar::Missing);
            }
            Err(e) => return Err(format!("{} primvar {name}: {e}", prim.path().as_str())),
        };
        let owner = found.attribute().prim();
        let held = self.reader(&owner).whole_primvar(name, reach, warnings)?;
        Ok(match set {
            Some(set) if held.holds_uvs() && owner.path() == prim.path() => {
                shading::Primvar::Uv(set as u8)
            }
            _ => held,
        })
    }

    /// Whether scene material `m` is the default material, which faces bound to no `Material`
    /// take.
    fn is_default(&self, m: usize) -> bool {
        let default = MaterialName::new(MaterialBase::Default);
        let name = &self.materials[m].name;
        *name == default || *name == default.with(Variant::DoubleSided)
    }

    /// What material prim `p` and its patches say of its sound.
    fn sound(&self, p: &sdf::Path) -> Result<Said, String> {
        let prim = self.stage.prim(p.clone()).map_err(|e| e.to_string())?;
        let reader = self.reader(&prim);
        let tag = reader.token(sound::TAG)?;
        if tag.is_none() && reader.value(sound::TAG)?.is_some() {
            return Err(format!("{p} {}: not a token or string", sound::TAG));
        }
        let mut said =
            Said::new(tag.as_deref(), p.name()).map_err(|e| format!("material {p}: {e}"))?;
        said.called.splice(0..0, reader.token(sound::SIMREADY)?);
        let name = p.name().unwrap_or_default();
        Ok(said.patched(patch::matching(&self.settings.material_overrides, name)))
    }

    /// The scene material of a material prim (`None`: the default material) on mesh prim
    /// `mesh`.
    fn material(
        &mut self,
        prim: Option<sdf::Path>,
        double_sided: bool,
        mesh: usize,
    ) -> Result<usize, String> {
        let shaded = prim.as_ref().map(|p| self.network(p)).transpose()?;
        let mut reads = Vec::new();
        let mut warnings = Vec::new();
        for name in shaded.iter().flat_map(|s| &s.reads) {
            reads.push((name.clone(), self.primvar(mesh, name, &mut warnings)?));
        }
        let shape = self.drawn_facts(mesh)?.shape;
        // The default material is opaque, so nothing reads its priority.
        let priority = match &prim {
            Some(_) => mesh::priority(&self.reader(&self.nodes[mesh].prim))?,
            None => 0,
        };
        let other_uvs = shaded.as_ref().is_some_and(|s| s.other_uvs);
        self.warnings.extend(warnings);
        let key = MaterialKey {
            prim: prim.as_ref().map(|p| p.as_str().to_string()),
            double_sided,
            reads: format!("{reads:?}"),
            shape: other_uvs.then_some(shape),
            priority,
        };
        if let Some(&m) = self.material_of.get(&key) {
            return Ok(m);
        }
        let mut back = None;
        let (mut mapped, name) = match (&prim, &shaded) {
            (Some(p), Some(s)) => {
                let meters_per_unit = self.meters_per_unit()?;
                let images = &mut self.images;
                let image_of = &mut self.image_of;
                let mut add = |image: ImageFile| {
                    *image_of.entry(image.name.clone()).or_insert_with(|| {
                        images.push(image);
                        images.len() - 1
                    })
                };
                let mut host = shading::Host {
                    meters_per_unit,
                    reads: &reads,
                    any_mesh: false,
                    add: &mut add,
                };
                let front = (Face::Front, &[][..]);
                let mut mapped = shading::map(&s.net, s.surface, s.displacement, front, &mut host)
                    .map_err(|e| format!("material {p}: {e}"))?;
                if mapped.faced {
                    // Both faces read the mesh's one vertex color stream, which the front's
                    // reads fill: the back reads them where the front put them, and no more.
                    let face = (Face::Back, &mapped.vertex[..]);
                    let mut side = shading::map(&s.net, s.surface, None, face, &mut host)
                        .map_err(|e| format!("material {p}: {e}"))?;
                    if side.vertex.len() != mapped.vertex.len() {
                        return Err(format!(
                            "material {p}: its back reads primvars other than its front does, \
                             which one vertex color stream does not hold"
                        ));
                    }
                    mapped.warnings.append(&mut side.warnings);
                    back = Some(side);
                }
                let path = MaterialName::new(MaterialBase::Path(p.as_str().to_string()));
                let copy = self
                    .copies_of
                    .entry((p.as_str().to_string(), double_sided))
                    .or_default();
                *copy += 1;
                let name = match *copy {
                    1 => path,
                    k => path.with(Variant::Primvars((k - 1) as u32)),
                };
                (mapped, name)
            }
            _ => (
                shading::Mapped {
                    material: Default::default(),
                    textures: Default::default(),
                    model: ShadingModel::OpenPbr,
                    vertex: Vec::new(),
                    warnings: Vec::new(),
                    faced: false,
                },
                MaterialName::new(MaterialBase::Default),
            ),
        };
        let prim_name = prim
            .as_ref()
            .and_then(|p| p.name().map(str::to_string))
            .unwrap_or_default();
        let overrides = &self.settings.material_overrides;
        let sound = match &prim {
            Some(p) => self.sound(p)?,
            None => Said::default().patched(patch::matching(overrides, "")),
        };
        for side in std::iter::once(&mut mapped).chain(&mut back) {
            side.material.priority = priority;
            patch::apply_matching(
                overrides,
                &prim_name,
                &mut side.material,
                MaterialPatch::apply,
            );
        }
        if let Some(side) = &mut back {
            // One surface has one class, the front's, as a `backsurfaceshader`'s does.
            let front = (&mapped.material, &mapped.textures);
            let back = (&mut side.material, &mut side.textures);
            if crate::materialx::take_front_class(front, back) {
                let p = prim.as_ref().map_or("", |p| p.as_str());
                self.warnings.push(format!(
                    "material {p}: its back states transmission, opacity, thin-walled or \
                     interior IOR inputs of its own, but a surface has one class and interior, \
                     so it takes the front's"
                ));
            }
        }
        if double_sided || back.is_some() {
            mapped.material.double_sided = 1;
        }
        self.warnings.extend(mapped.warnings);
        let name = match double_sided {
            true => name.with(Variant::DoubleSided),
            false => name,
        };
        let m = self.materials.len();
        let mut vertex = vec![mapped.vertex];
        let mut sides = vec![SceneMaterial {
            name: name.clone(),
            sound: sound.clone(),
            material: mapped.material,
            textures: mapped.textures,
            model: mapped.model,
            back: back.is_some().then_some(m + 1),
        }];
        if let Some(side) = back {
            vertex.push(side.vertex);
            sides.push(SceneMaterial {
                name: name.with(Variant::Back),
                sound,
                material: Material {
                    double_sided: 1,
                    ..side.material
                },
                textures: side.textures,
                model: side.model,
                back: None,
            });
        }
        let at = |e: String| match &prim {
            Some(p) => format!("material {p}: {e}"),
            None => e,
        };
        let frames = self
            .settle_frames(prim.as_ref(), &mut sides, &reads, shape)
            .map_err(at)?;
        let mut follows = Vec::new();
        for ((mut side, mut frame), vertex) in sides.into_iter().zip(frames).zip(vertex) {
            frame.vertex = vertex;
            shading::fold_stream_scales(&mut side.material, &frame.vertex);
            if side.tangent_set().is_some() {
                follows.push((frame.set, frame.st.clone()));
            }
            self.materials.push(side);
            self.frames.push(frame);
        }
        if follows.windows(2).any(|f| f[0] != f[1]) {
            return Err(at(
                "its faces take tangents from different uv sets, which one mesh does not carry"
                    .into(),
            ));
        }
        self.material_of.insert(key, m);
        Ok(m)
    }
}

/// Why a sound file does not cook.
enum Unread {
    /// It is of a kind the cook does not take.
    Refused(String),
    Failed(String),
}

/// The sound file at `resolved`, with its entry's name. As [`load_image`]'s, a file of its own is
/// read again when it cooks.
fn load_sound(reads: &Rc<RefCell<Reads>>, resolved: &str) -> Result<(String, Recording), Unread> {
    let bytes = Recorder::new(Rc::clone(reads)).read(resolved);
    let bytes = bytes.map_err(|e| Unread::Failed(e.to_string()))?;
    recording::check(&bytes).map_err(Unread::Refused)?;
    let (hash, file) = match reads.borrow().hash(resolved) {
        Some(hash) => (hash, Recording::File(resolved.into(), hash)),
        None => (Hash32::of(&bytes), Recording::Held(bytes)),
    };
    Ok((names::sound(&key::hex(hash)), file))
}

/// The image of asset `a`, added to `images` the first time it is asked for: a file read when
/// the cook needs it, an entry of a package, or the tiles of a `<UDIM>` path.
fn load_image(
    images: &mut Vec<ImageFile>,
    image_of: &mut HashMap<String, usize>,
    reads: &Rc<RefCell<Reads>>,
    a: &sdf::AssetPath,
) -> usize {
    let name = a.asset_path().to_string();
    let key = a.resolved_path().unwrap_or(&name).to_string();
    if let Some(&i) = image_of.get(&key) {
        return i;
    }
    // A file of its own is read when the cook needs it, as every importer's is; an entry
    // of a package is a view of the mapped package.
    let read = |name: String, resolved: &str| {
        if !ar::is_package_relative_path(resolved) {
            let data = ImageData::File {
                path: resolved.into(),
                read: None,
                layer: Layer::Whole,
            };
            return ImageFile { name, data };
        }
        match Recorder::new(Rc::clone(reads)).read(resolved) {
            Ok(bytes) => ImageFile {
                name,
                data: ImageData::Shared(bytes),
            },
            Err(e) => ImageFile::unread(name, e.to_string()),
        }
    };
    let tiles = a
        .resolved_path()
        .and_then(|r| Some(reads.borrow().tiles(r)?.to_vec()));
    let image = match (tiles, a.resolved_path()) {
        (Some(found), _) => {
            let udim = ar::UdimPath::parse(&name).expect("a path with tiles names them");
            let mut tiles = Vec::with_capacity(found.len());
            for (n, path) in found {
                images.push(read(udim.tile(n), &path));
                tiles.push(ImageTile {
                    cell: udim_cell(n),
                    image: images.len() - 1,
                });
            }
            ImageFile {
                name,
                data: ImageData::Tiles(tiles),
            }
        }
        (None, Some(resolved)) => read(name, resolved),
        (None, None) => ImageFile::unread(name, "it does not resolve".into()),
    };
    images.push(image);
    image_of.insert(key, images.len() - 1);
    images.len() - 1
}

/// The one transform that skins every point of the mesh `bound` binds, where each point holds
/// the same joint influences, from the skeleton's `joints` and its skinning transforms in that
/// order: skinning such points one by one moves them all by the transform
/// `ComputeSkinnedTransform` gives a rigid binding of those influences, so they skin as that
/// binding does. `None` where points hold different influences, or the skinning method is
/// unknown.
fn uniform_skin(
    bound: &Bound,
    joints: &[impl AsRef<str>],
    skinning: &[openusd::gf::Mat4d],
    time: usd::TimeCode,
) -> Result<Option<openusd::gf::Mat4d>, String> {
    let query = &bound.query;
    let size = query.influences_per_component();
    let (indices, weights) = &bound.influences;
    let (Some(first_indices), Some(first_weights)) = (indices.get(..size), weights.get(..size))
    else {
        return Ok(None);
    };
    let same = indices.chunks(size).all(|run| run == first_indices)
        && weights.chunks(size).all(|run| run == first_weights);
    let Some(method) = query.skinning_method().map_err(|e| e.to_string())? else {
        return Ok(None);
    };
    if !same {
        return Ok(None);
    }
    // In the binding's `skel:joints` order where it states one, a joint the skeleton lacks
    // taking the identity, as UsdSkel's skinning query orders them.
    let ordered: Vec<openusd::gf::Mat4d> = match query.joint_order() {
        None => skinning.to_vec(),
        Some(order) => order
            .iter()
            .map(|name| {
                joints
                    .iter()
                    .position(|j| j.as_ref() == name)
                    .and_then(|k| skinning.get(k).copied())
                    .unwrap_or(openusd::gf::Mat4d::IDENTITY)
            })
            .collect(),
    };
    let geom_bind = query.geom_bind_transform(time).map_err(|e| e.to_string())?;
    let influences = usd_skel::skinning::Influences::Split(first_indices, first_weights);
    Ok(usd_skel::skinning::skin_transform(
        method, influences, geom_bind, &ordered,
    ))
}
