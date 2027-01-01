//! Asset cook for orr: imports [glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html),
//! [OpenUSD](https://openusd.org/), [MaterialX](https://materialx.org/),
//! [OpenVDB](https://www.openvdb.org/) and image sources into GPU-ready `.orr` archives
//! ([`orr_pack`]).
//!
//! # Quick start
//!
//! Use the `orr_cook` binary from the command line or call [`cook`] as a library:
//!
//! ```sh
//! orr_cook build manifest.toml           # cook every archive in the manifest
//! orr_cook inspect scene.orr             # list entries, blobs and sizes
//! orr_cook verify scene.orr              # validate hashes and headers
//! ```
//!
//! A TOML manifest lists one or more `[[archive]]` tables (`Manifest::load`), each containing
//! `[[archive.asset]]` entries:
//!
//! ```toml
//! [[archive]]
//! output = "out/scene.orr"
//!
//! [[archive.asset]]
//! name = "hero"
//! gltf = { path = "assets/hero.glb" }
//! ```
//!
//! From Rust, build a [`Manifest`] directly (or load one with [`Manifest::load`]) and run
//! [`cook`] with [`CookOptions`]: each [`ArchiveSpec`] writes to disk or returns bytes in
//! [`Cooked::memory`] when its output is [`orr_pack::Target::Memory`], and [`CookReport`]
//! reports what each entry cost and became.
//!
//! # Feature flags
//!
//! - `ntc` — enables [NVIDIA RTXNTC](https://github.com/NVIDIA-RTX/RTXNTC) neural texture
//!   compression (loads `LibNTC` dynamically when a neural texture set cooks).
//! - `tracy` — emits CPU zones, plots and thread names for Tracy.
//!
//! # Asset naming
//!
//! A scene source `N` names its entries as [`orr_pack::names`] builds them: its whole-scene model
//! is `N`, and every other entry stands under a kind, `N/model/...`, `N/material/...`,
//! `N/texture/...`, `N/neural/...`, `N/instances...` or `N/environment/<k>`. A model `M` (`N`, or
//! `N/model/<name>`) has its mesh `M/mesh`, cage `M/subd`, strands `M/groom`, skeleton `M/skeleton`
//! and clips `M/clip/<clip>`. A name from the source (a node or prim name, a prim path, a clip
//! name) is one component, with `%` written `%25` and `/` written `%2F`, and a model or material
//! derived from another is its name followed by literals, so no two entries meet whatever the
//! source's names are.
//!
//! A glTF or USD source also emits its layout `N/layout` ([`orr_pack::layout`]): its groups
//! and partitions, each partition with its instance sources and, from USD, its UsdLux lights
//! and its domes as environments, whose textures cook as environment maps `N/environment/<k>`.
//! Its fields of Gaussian splats, glTF's `KHR_gaussian_splatting` primitives and USD's
//! `ParticleField` prims with a Gaussian ellipsoid kernel, cook as `N/splats/<mesh>_<primitive>` and
//! `N/splats/<prim path>` ([`orr_pack::splats`]), which the partitions place.
//! The files USD's `SpatialAudio` prims play cook as `sound/<hash>` ([`orr_pack::sound`]), named by
//! their content, which sources share, and the partitions say where and when they play.
//! The part of a partition's scene no instancer places is a model of its own, `N` for the
//! partition in no group and `N/model/partition/<p>` for partition `p`, which an identity record
//! on the partition's instance source places at the origin, or which the layout lists as posed
//! where it has a skeleton.
//!
//! A USD source with UsdPhysics prims also emits its bodies, colliders and joints as `N/physics`
//! ([`orr_pack::physics`]), and those of one copy of a prototype or selected prim as
//! `<model>/physics`. The triangles and convex hulls they collide with are entries
//! `collision/<hash>` ([`orr_pack::collision`]), named by their content, which sources share.
//!
//! # Sources
//!
//! A glTF source emits, under the asset name `N`:
//! - `N`: a model binding the mesh to one material per section,
//! - `N/mesh`: every triangle primitive of the default scene, one section per glTF material:
//!   with node transforms applied, or with skins in bind space with joints and weights,
//! - with [`GltfSettings::models`], instead of those two, a model `N/model/<node>` per selected
//!   node, in the node's space,
//! - `N/model/<node>/node/<i>` for the model of glTF node `i`, here and below, where an earlier one
//!   has its node's name: glTF node names repeat,
//! - with [`GltfLayout::Meshes`], instead of all three, a model `N/model/mesh/<i>` per glTF
//!   mesh the scene places (`.../morph/<k>` for each other set of morph weights), in the mesh's
//!   space, placed by instance pages `N/instances...`,
//! - `<model>/baked/<k>` for the copies of a model whose transform collapses an axis, with the
//!   transform applied,
//! - a model `N/model/<rig>` for each set of meshes that moves together, in scene space, named
//!   after its first joint (`N/model/node/<i>` after its node where the name is empty) and
//!   out of the models above: a skin's meshes, and the meshes under a node an animation targets,
//!   the latter as rigid parts, one per joint with part 0 on a still joint; a scene that is all one
//!   such set keeps the names `N` and `N/mesh`. Its mesh and palettes stand in its skeleton's
//!   space, at the skeleton's origin in scene space
//!   ([`SkeletonInfo::origin`](orr_pack::skeleton::SkeletonInfo::origin)), which a copy of it takes
//!   and its pages hold already,
//! - `<model>/skeleton` for a model that moves: the joints of its skins, the nodes animated
//!   above its meshes and the nodes between them,
//! - `<model>/clip/<animation>`: each animation that moves the skeleton, resampled at
//!   [`ClipSettings`], running over the whole animation so its clips keep time; an animation
//!   without a unique name that is not all digits is named by its glTF animation index. It holds
//!   the events that the animation's `extras.orr_events` and [`ClipSettings::events`] name,
//! - `N/material/<i>`: glTF material `i`, or `N/material/default` for primitives without one,
//! - `N/texture/<material>/<role>`: the textures of material `N/material/<material>` (roles
//!   `base_color`, `opacity`, `normal`, `roughness`, `metalness`, `roughness_metalness`,
//!   `emission`, `subsurface_color`, `specular_weight`, `coat`, `transmission`,
//!   `displacement`); materials that would cook the same texture share the first one's entry.
//!   A set of tiles has its tiles at `<texture>/tile/<u>_<v>`, and a neural set of a
//!   material's textures is `N/neural/<material>` (`.../tile/<u>_<v>` per cell of tiles), with
//!   its latents at `<set>/latents`.
//!
//! A USD source emits the same classes under the same names, with these differences
//! ([`UsdSettings`]): the whole-stage model holds the meshes no other model holds; each
//! `SkelRoot` is a model `N/model/<root>` of its skinned meshes; prims whose xforms are sampled
//! over time move what is under them as glTF's animated nodes do, by a clip
//! `<model>/clip/xform`; every clip and animated page of a stage runs on one timeline, so they
//! keep time; each `PointInstancer` prototype is a model `N/model/<prototype>` placed by
//! instance pages `N/instances...`; what a rigid body carries is a model `N/model/<body>`, or
//! `<model>/body/<path>` in a prototype or selected prim; materials are
//! `N/material/<prim path>`, by the whole path with its leading `/` (`.../double_sided` on
//! double-sided meshes, `.../primvars/<k>` on meshes that differ in what its primvar readers
//! fetch, `.../object/<n>` for each other object space of its maps). A MaterialX source emits one
//! material `N`, its back `N/material/back` where the two differ, and their textures
//! `N/texture/<role>` and `N/texture/back/<role>`. A material whose displacement a mesh bakes has
//! a copy without it, `<material>/static`.
//!
//! A mesh source emits the model `N`, its mesh `N/mesh` and its materials
//! `N/material/<section>`. A subdivision cage source emits the model `N`, its cage `N/subd`
//! and its materials `N/material/<section>`; with [`Subdivision::Cage`], a USD model holding
//! cages has its cage `<model>/subd` beside its mesh `<model>/mesh`, its material table
//! listing the mesh's sections, then the cage's, and last those of its strands, which a USD
//! model holding curves has as `<model>/groom`. A material source emits one material `N`.
//! A texture source emits one texture `N`.
//!
//! A sound source emits one sound `N` ([`orr_pack::sound`]). Wherever a sound file comes from, a WAV
//! or AIFF file of 16 or 24 bit samples is stored as FLAC, which loses nothing, unless it marks
//! loops or other points in time, its channels are for other speakers than FLAC's, or FLAC makes
//! it no smaller. Other files keep their bytes.
//!
//! With [`MeshSettings::assemblies`], a model `M` whose mesh repeats a rigid piece emits
//! each repeated unit once as model `M/unit/<i>` with mesh `M/unit/<i>/mesh`, and `M/mesh`
//! keeps the rest. Instance sources that place `M` also place every unit copy, so `M` is
//! whole only where an instance source places it.
//!
//! A raster source emits one raster set `N`: a tiled LOD pyramid per layer, built by the
//! cook from a whole raster or imported from producer tiles ([`RasterSet`]).
//!
//! A volume source emits one volume `N`: its scalar grids as sparse bricks with a majorant
//! grid ([`VolumeInput`]).
//!
//! An instances source emits instance pages `N/<x>_<y>_<z>/<i>` per world cell
//! ([`Instances`]); it can place models cooked by any archive of the manifest. A user source
//! emits one entry `N` of a consumer class.
//!
//! # Compression and quality
//!
//! Each archive is cooked for a [`Platform`], by default the one the cook is built for, which picks
//! the codec of the payload blobs the GPU reads ([`ArchiveSpec::codec`] overrides it): GDeflate
//! pages of 64 KiB on Vulkan, which the GPU decompresses, and
//! [zstd](https://facebook.github.io/zstd/) on Metal. Mount blobs and payload blobs the CPU parses
//! stay zstd, and a blob that does not compress is stored raw. Any archive loads on either
//! platform; orr_pack decodes GDeflate on the CPU where the GPU can't. A Metal archive can instead
//! put the payload blobs the GPU reads in a Metal IO file beside it ([`PayloadCodec::MetalIo`]),
//! which Metal loads straight into textures and buffers; Apple's writer makes that file, so such a
//! cook runs only on Apple platforms, and the archive loads only on Metal. The encoder is NVIDIA's
//! [libdeflate fork](https://github.com/NVIDIA/libdeflate/tree/gdeflate) (module `gdeflate`).
//!
//! [`CookOptions::quality`] sets how much work the cook spends, on ctt's preset scale. The
//! level is the preset of every BCn encode, sets the zstd level of every blob ([`zstd_level`];
//! [`CookOptions::zstd_level`] overrides it) and the GDeflate level ([`gdeflate_level`];
//! [`CookOptions::gdeflate_level`] overrides it), and decides what happens to textures whose
//! source images hold every mip in a block format:
//!
//! | Quality | zstd | GDeflate | Mips of block-compressed sources with every mip |
//! | --- | --- | --- | --- |
//! | `UltraFast`, `VeryFast`, `Fast` (the default) | 1 | 6 | kept |
//! | `Basic` | 6 | 6 | kept |
//! | `Slow` | 19 | 12 | made from mip 0 |
//! | `VerySlow` | 22 | 12 | made from mip 0 |
//!
//! Kept mips are the source's own: its blocks pass through when the texture has the
//! source's format, and are decoded and encoded again when it does not. They get no
//! alpha-coverage scaling, so alpha-tested surfaces can thin out in the distance, and no
//! Toksvig roughness, so distant specular highlights can shimmer; a normal map that keeps its
//! mips adds Toksvig roughness to no texture, so a constant roughness stays a factor.
//! Textures whose sources lack mips or are not block-compressed make their mips the same way
//! at every level. Mesh processing does not depend on the level.
//!
//! # Incremental cooking
//!
//! The cook is incremental. Every entry carries a cook key: a hash of its class's cook
//! version, its name, its settings, the quality level
//! where it shapes the entry, the content of its inputs and the keys of the entries it
//! depends on. An entry whose key matches an entry of
//! the archive being replaced, or of the cache ([`CookOptions::cache`]), is copied from there
//! without cooking; an archive whose entries all match is left as it is. A file archive
//! keeps `<archive>.cookstate` beside it: the hash of each input file by size and time, and
//! the files and keys of each source, so a source whose files did not change is not even
//! imported. Entries are written in a fixed order: by unit, instance pages last, then the
//! largest planned working set first, then by name, a unit's instance pages in Morton order
//! of their cells. So the same inputs give the same bytes whatever the thread count, the
//! target and the mix of cooked and linked entries, and the payload follows the order jobs
//! start in. The index and the report list entries by id and by name.

mod alloc;
mod assembly;
mod bvh;
mod cache;
mod collision;
mod decoded;
mod foliage;
pub mod gdeflate;
mod gltf;
mod groom;
mod group;
mod import;
mod instances;
mod job;
mod key;
mod manifest;
mod materialx;
mod mesh;
mod par;
mod patch;
mod profile;
mod quality;
mod raster;
mod recording;
mod report;
mod run;
mod shading;
mod shading_model;
mod simd;
mod skin;
mod sound;
mod splats;
mod state;
mod subd;
mod texture;
mod usd;
mod volume;

use std::path::PathBuf;
use std::sync::Arc;

pub use orr_pack::MetalIoMethod;
use orr_pack::{BlobIn, Target};
use serde::Deserialize;

pub use alloc::Metered;
pub use assembly::AssemblySettings;
pub use ctt::Quality;
pub use foliage::{FoliageSettings, FoliageSize};
pub use gltf::{GltfLayout, GltfNormals};
pub use import::{NodeSelect, PartAttribute};
pub use instances::{
    InstanceMotion, Instances, Linear, PageFrame, Placement, PrototypeSpec, SectionSpec,
};
pub use key::version;
pub use mesh::{
    LodMode, MeshCopies, MeshInput, MeshJoints, MeshMaker, MeshParts, MeshSettings, OmmSettings,
    StaticDisplacement,
};
pub use patch::{MaterialPatch, MeshPatch};
pub use quality::{gdeflate_level, zstd_level};
pub use raster::{
    RasterCompression, RasterFormat, RasterInput, RasterLayerReport, RasterLayerSpec, RasterReport,
    RasterSet, Reduction,
};
pub use report::{
    ArchiveReport, AssemblyReport, AssemblyUnitReport, AssetReport, CookReport, EntryReport,
    LevelReport, MeshReport, NeuralReport, NeuralTextureReport, Outcome, TangentReport,
    TextureReport,
};
pub use simd::force_level as force_simd_level;
pub use skin::{ClipEventSettings, ClipSettings};
pub use subd::{
    Boundary, CageColor, CageInput, CageUv, CageValues, Corner, Crease, FaceVarying, SubdSettings,
    UvLinear,
};
pub use texture::material::{InputChannels, TextureOverride, TextureRules};
pub use texture::neural::NeuralSettings;
pub use texture::{DataFormat, MipFilter, Primaries, TextureSettings, Usage, Wrap};
pub use usd::{GroupSpec, PhysicsSettings, Subdivision, UsdSettings, VariantSelection};
pub use volume::{
    Block, GridInput, GridVoxels, VolumeFormat, VolumeGridReport, VolumeGridSpec, VolumeGrids,
    VolumeInput, VolumeReport, VolumeSettings,
};

/// Archives to cook. [`Manifest::load`] reads one from TOML.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// The archives, each written on its own; in TOML, `[[archive]]` tables.
    #[serde(rename = "archive", default)]
    pub archives: Vec<ArchiveSpec>,
}

/// One archive to write and the assets it holds.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArchiveSpec {
    /// In TOML, a file path.
    #[serde(deserialize_with = "manifest::file_target")]
    pub output: Target,
    /// World cells of instance pages have an edge of $2^{\mathit{cell\_log2}}\,\mathrm{m}$; the
    /// renderer's cell size must match, or the archive fails to mount.
    /// [`Self::DEFAULT_CELL_LOG2`] is 256 m.
    #[serde(default = "manifest::default_cell_log2")]
    pub cell_log2: u8,
    /// The platform the archive is for, which picks [`Self::codec`]'s default. In TOML,
    /// `"vulkan"` or `"metal"`; the default is the platform the cook is built for.
    #[serde(default)]
    pub platform: Platform,
    /// The codec of the payload blobs the GPU reads, instead of the platform's. In TOML,
    /// `"gdeflate"`, `"zstd"` or, for Metal, `"metalio"`.
    #[serde(default)]
    pub codec: Option<PayloadCodec>,
    /// The assets the archive holds, every one's entries; in TOML, `[[archive.asset]]` tables.
    #[serde(rename = "asset", default)]
    pub assets: Vec<AssetSpec>,
}

impl ArchiveSpec {
    /// The default [`Self::cell_log2`].
    pub const DEFAULT_CELL_LOG2: u8 = 8;

    /// An archive of `assets` written to `output` for the default platform, with the default
    /// cell size.
    pub fn new(output: Target, assets: Vec<AssetSpec>) -> Self {
        Self {
            output,
            cell_log2: Self::DEFAULT_CELL_LOG2,
            platform: Platform::default(),
            codec: None,
            assets,
        }
    }

    /// The codec of the payload blobs the GPU reads: [`Self::codec`], else the platform's.
    pub(crate) fn payload_codec(&self) -> PayloadCodec {
        self.codec.unwrap_or(match self.platform {
            Platform::Vulkan => PayloadCodec::GDeflate,
            Platform::Metal => PayloadCodec::Zstd,
        })
    }
}

/// The GPU API an archive is cooked for. The default is the platform the cook is built for:
/// Metal on Apple platforms, Vulkan elsewhere.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Platform {
    /// GDeflate payload blobs, which the loading queue decompresses.
    Vulkan,
    /// zstd payload blobs, which the CPU decodes.
    Metal,
}

impl Default for Platform {
    fn default() -> Self {
        if cfg!(target_vendor = "apple") {
            Self::Metal
        } else {
            Self::Vulkan
        }
    }
}

/// How the payload blobs the GPU reads are compressed.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PayloadCodec {
    /// zstd chunks of 256 KiB, decoded on the CPU.
    Zstd,
    /// GDeflate pages of 64 KiB, decompressed on the GPU where it can.
    GDeflate,
    /// A Metal IO file beside the archive ([`orr_pack::metal_io_path`]), compressed with
    /// [`CookOptions::metalio_method`], which Metal loads straight into textures and buffers.
    /// Only for [`Platform::Metal`], and only cooked on Apple platforms.
    MetalIo,
}

/// One source to cook under a name.
#[derive(Clone, Debug, Deserialize)]
pub struct AssetSpec {
    /// Logical name; asset ids derive from it.
    pub name: String,
    /// What to cook; in TOML, a table named after the source kind, such as `gltf`.
    #[serde(flatten)]
    pub source: Source,
}

/// A source to cook and its settings. The crate documentation lists the entries each kind
/// writes.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// A glTF 2.0 file, `.gltf` or `.glb`.
    Gltf {
        /// The file; buffers and images it names resolve from its directory.
        path: PathBuf,
        /// How to import it.
        #[serde(default)]
        settings: GltfSettings,
    },
    /// A USD stage: `.usda`, `.usdc` or `.usdz`.
    Usd {
        /// The root layer.
        path: PathBuf,
        /// How to import it.
        #[serde(default)]
        settings: UsdSettings,
    },
    /// One `surfacematerial` of a MaterialX document (`.mtlx`).
    #[serde(rename = "materialx")]
    MaterialX {
        /// The document.
        path: PathBuf,
        /// The `surfacematerial` element's name.
        material: String,
        /// How its textures cook.
        #[serde(default)]
        textures: TextureRules,
    },
    /// An image file: PNG, JPEG, WebP, Radiance HDR, OpenEXR, KTX2 or DDS. Of an animated WebP
    /// the first frame cooks, with a warning in the report.
    Texture {
        /// The image file.
        path: PathBuf,
        /// How it cooks.
        #[serde(default)]
        settings: TextureSettings,
    },
    /// A sound file: WAV, AIFF, FLAC, MP3 or Ogg Vorbis.
    Sound {
        /// The sound file.
        path: PathBuf,
    },
    /// Placements of models cooked by the same manifest.
    Instances(Instances),
    /// Raster layers tiled into one raster set.
    Raster(RasterSet),
    /// Scalar grids on one lattice.
    Volume {
        /// The grids.
        input: VolumeInput,
        /// How they cook.
        #[serde(default)]
        settings: VolumeSettings,
    },
    /// A mesh built in memory, one material per section, cooked as `<name>/material/<i>`;
    /// library callers only. Its materials bind texture units of its archive, and a material's
    /// `back` names a material unit of any source or another such mesh's material.
    #[serde(skip)]
    Mesh {
        /// The mesh.
        mesh: MeshInput,
        /// A material per section.
        materials: Vec<orr_pack::material::Material>,
        /// How it cooks.
        settings: MeshSettings,
    },
    /// A [`Mesh`](Self::Mesh) made when the cook comes to it and let go once the cook holds its
    /// own copy, so that the meshes of a manifest never stand in memory both ways at once.
    #[serde(skip)]
    MakeMesh {
        /// Makes the mesh.
        make: MeshMaker,
        /// A material per section.
        materials: Vec<orr_pack::material::Material>,
        /// How it cooks.
        settings: MeshSettings,
    },
    /// A Catmull-Clark cage built in memory, one material per section; library callers
    /// only.
    #[serde(skip)]
    Subd {
        /// The cage.
        cage: CageInput,
        /// A material per section.
        materials: Vec<orr_pack::material::Material>,
        /// How it cooks.
        settings: SubdSettings,
    },
    /// A material: the OpenPBR defaults with these fields set.
    Material(MaterialPatch),
    /// Opaque bytes of a consumer class (at least [`orr_pack::Class::USER_FIRST`]), stored as
    /// one payload blob. `version` changes the cook key only.
    User {
        /// The entry's class.
        class: u16,
        /// The entry's schema, which the consumer reads.
        schema: u16,
        /// Bumped to cook the entry again when the bytes' meaning changes.
        version: u32,
        /// The blob.
        bytes: Vec<u8>,
    },
}

/// How a glTF source imports.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GltfSettings {
    /// Reads the file as glTF 2 whatever its `asset` says, for a file that puts its own
    /// version there.
    pub ignore_version: bool,
    /// Reads no vertex colors, for a file whose `COLOR_0` holds something other than a tint of
    /// its base colors.
    pub ignore_colors: bool,
    /// Where the vertex normals come from.
    pub normals: GltfNormals,
    /// How the scene's meshes become models.
    pub layout: GltfLayout,
    /// Nodes that become models; empty makes the whole scene one model.
    pub models: Vec<NodeSelect>,
    /// The instances of a node with `EXT_mesh_gpu_instancing` join the model the node is in, as
    /// many meshes would, instead of being placed as a model of their own; those of a node in no
    /// model that `models` selects are left out, as its meshes are. A skinned node's stay apart, as
    /// each copy is posed on its own.
    pub join_instances: bool,
    /// How every model's mesh cooks.
    pub mesh: MeshSettings,
    /// Applied in order to the mesh of every model whose node name contains the pattern.
    /// The whole-scene model has an empty name, so only an empty pattern reaches it.
    pub mesh_overrides: Vec<(String, MeshPatch)>,
    /// How the materials' textures cook.
    pub textures: TextureRules,
    /// Applied in order to every material whose glTF name contains the pattern, before its
    /// textures are cooked.
    pub material_overrides: Vec<(String, MaterialPatch)>,
    /// Rigid parts from a per-vertex attribute.
    pub parts_from_attribute: Option<PartAttribute>,
    /// Skinned meshes cook as rigid parts instead: every vertex follows one joint (one
    /// non-zero weight), its part is that skeleton joint, pivoted at the joint's bind
    /// position, and the mesh keeps no skin attributes. The skeleton still cooks, so its
    /// parents and rest transforms give the parts' hierarchy; skeleton joint 0 is a still joint
    /// of its own, since the renderer does not pose part 0. Without skins it does nothing. Does
    /// not mix with [`parts_from_attribute`](Self::parts_from_attribute).
    pub parts_from_skin: bool,
    /// Patterns of selected models that join crack-free: they share one grid step and
    /// their nodes must keep them on it.
    pub joined: Vec<String>,
    /// How animations resample into clips.
    pub clips: ClipSettings,
}

/// How [`cook`] runs.
#[derive(Clone, Debug)]
pub struct CookOptions {
    /// Threads of the rayon pool, which the cook builds as the global pool unless the
    /// process already has one; 0 uses one per core. Half as many cook jobs run at once, at
    /// least one.
    pub jobs: usize,
    /// Cook every entry, ignoring the cache, the archive being replaced and the cookstate.
    pub force: bool,
    /// Where to write the [`CookReport`] as JSON.
    pub report: Option<PathBuf>,
    /// Directory of the content-addressed cache; `None` for no cache, e.g. in-process cooks.
    pub cache: Option<PathBuf>,
    /// After the cook, least recently used cache archives are removed down to this size.
    pub cache_cap: Option<u64>,
    /// Bytes the running jobs may hold by their estimates, with the decoded images and maps
    /// they share, whose four caches take up to a quarter of it; a job over it runs alone.
    pub working_set: u64,
    /// Bytes of finished entries that may wait for their turn to be written; past it only
    /// the jobs the next entries wait on start.
    pub reorder_window: u64,
    /// How much work the cook spends; the crate documentation lists what each level does.
    pub quality: Quality,
    /// zstd level of every cooked blob, up to 22; `None` takes the quality's level.
    pub zstd_level: Option<i32>,
    /// GDeflate level of every GDeflate blob, 1 to 12; `None` takes the quality's level.
    pub gdeflate_level: Option<i32>,
    /// How [`PayloadCodec::MetalIo`] archives compress their Metal IO files; `None` takes
    /// LZFSE.
    pub metalio_method: Option<MetalIoMethod>,
}

impl Default for CookOptions {
    fn default() -> Self {
        Self {
            jobs: 0,
            force: false,
            report: None,
            cache: None,
            cache_cap: None,
            working_set: orr_io::physical_memory() / 2,
            reorder_window: 1 << 30,
            quality: Quality::Fast,
            zstd_level: None,
            gdeflate_level: None,
            metalio_method: None,
        }
    }
}

/// Result of [`cook`].
#[derive(Debug, Default)]
pub struct Cooked {
    /// What the cook did.
    pub report: CookReport,
    /// One archive per [`Target::Memory`] output, in manifest order.
    pub memory: Vec<Arc<[u8]>>,
}

/// Why a cook failed.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Reading or writing an archive failed.
    #[error(transparent)]
    Pack(#[from] orr_pack::Error),
    /// An input file cannot be read.
    #[error("{path}: {source}")]
    Read {
        /// The file.
        path: PathBuf,
        /// Why reading failed.
        source: std::io::Error,
    },
    /// An output file, the cache or the report cannot be written.
    #[error("cannot write {path}: {source}")]
    Write {
        /// The file.
        path: PathBuf,
        /// Why writing failed.
        source: std::io::Error,
    },
    /// The manifest cannot be read.
    #[error("{path}: {message}")]
    Manifest {
        /// The manifest file.
        path: PathBuf,
        /// What is wrong.
        message: String,
    },
    /// An input file changed while the cook ran.
    #[error("{path} changed during the cook")]
    Changed {
        /// The file.
        path: PathBuf,
    },
    /// The source cannot be imported.
    #[error("{asset}: {message}")]
    Import {
        /// The asset's name.
        asset: String,
        /// What is wrong.
        message: String,
    },
    /// The mesh does not fit the cooked format or the settings.
    #[error("{asset}: {message}")]
    Mesh {
        /// The asset's name.
        asset: String,
        /// What is wrong.
        message: String,
    },
    /// An image cannot be read or cooked with its settings.
    #[error("{asset}: {message}")]
    Texture {
        /// The asset's name.
        asset: String,
        /// What is wrong.
        message: String,
    },
    /// A prototype names a model the manifest does not cook.
    #[error("{asset}: model {model} is not cooked by the manifest")]
    UnknownModel {
        /// The instances asset's name.
        asset: String,
        /// The model's name.
        model: String,
    },
    /// A section override names a material the manifest does not cook.
    #[error("{asset}: material {material} is not cooked by the manifest")]
    UnknownMaterial {
        /// The instances asset's name.
        asset: String,
        /// The material's name.
        material: String,
    },
    /// A prototype names a pose variant of [`orr_pack::instance::MAX_POSE`] or more.
    #[error("{asset}: prototype {prototype} has pose variant {pose}; variants are below 256")]
    PoseVariant {
        /// The instances asset's name.
        asset: String,
        /// Index of the prototype.
        prototype: u16,
        /// The variant it names.
        pose: u16,
    },
    /// A prototype hides a section of [`orr_pack::instance::MAX_HIDDEN_SECTION`] or more.
    #[error("{asset}: prototype {prototype} hides section {section}; only sections 0..15 hide")]
    HiddenSection {
        /// The instances asset's name.
        asset: String,
        /// Index of the prototype.
        prototype: u16,
        /// The section it hides.
        section: usize,
    },
    /// Placements that do not fit an instance page.
    #[error("{asset}: {message}")]
    Instances {
        /// The asset's name.
        asset: String,
        /// What is wrong.
        message: String,
    },
    /// A raster set whose inputs or settings do not fit the format.
    #[error("{asset}: {message}")]
    Raster {
        /// The asset's name.
        asset: String,
        /// What is wrong.
        message: String,
    },
    /// A volume whose input or settings do not fit the format.
    #[error("{asset}: {message}")]
    Volume {
        /// The asset's name.
        asset: String,
        /// What is wrong.
        message: String,
    },
    /// A [`Source::User`] whose class is below [`orr_pack::Class::USER_FIRST`].
    #[error("{asset}: class {class:#06x} is not a user class")]
    UserClass {
        /// The asset's name.
        asset: String,
        /// The class it names.
        class: u16,
    },
}

/// A result whose error defaults to [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Cooks every archive of the manifest on the cook's own thread pool.
pub fn cook(manifest: &Manifest, opts: &CookOptions) -> Result<Cooked> {
    run::cook(manifest, opts)
}

fn mount(bytes: &[u8]) -> BlobIn<'_> {
    BlobIn {
        mount: true,
        ..BlobIn::new(bytes)
    }
}
