//! The cook run: sources become units (one cook job each, usually one entry), units link
//! from the archive being replaced or the cache when their keys match, the rest cook on
//! threads of their own with their parallel loops on the rayon pool, and every archive is
//! written in a fixed order.
//!
//! Scheduling: the jobs the next unwritten units wait on start first, then the rest by the
//! largest planned job among them and the units waiting on them, so the textures of the
//! largest meshes cook first, each while the estimated working set of the running jobs stays
//! under [`CookOptions::working_set`] with it (a job over it runs alone); no job starts past
//! one that does not fit. Finished units wait for their turn to be written, which a writer
//! thread does while the coordinator starts jobs. While the bytes waiting in memory exceed
//! [`CookOptions::reorder_window`], jobs of a file archive without a cache write their units
//! to `<archive>.units/` beside it, removed once written, and the jobs of an archive in
//! memory start only when the next unwritten units wait on them.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::{Path, PathBuf};
use std::range::Range;
use std::sync::{Arc, mpsc};
use std::thread::Scope;
use std::time::Instant;

use ctt::Quality;
use orr_math::{DAffine3, DMat3, DMat4, DVec3, Mat3, Vec2, Vec3, Vec4};

use orr_pack::layout::{self, LayoutInfo};
use orr_pack::material::{Material, slot};
use orr_pack::model::{ModelHeader, ModelInfo};
use orr_pack::names::{self, Derived, MaterialName, ModelName, Variant};
use orr_pack::neural::NeuralInfo;
use orr_pack::physics::{BodyModel, Follow};
use orr_pack::skeleton::NO_PARENT;
use orr_pack::texture::TextureInfo;
use orr_pack::tiles::TextureTiles;
use orr_pack::{
    Aabb, Archive, ArchiveWriter, AssetId, BlobIn, Class, GDeflate, Hash32, Span, Target,
};

use crate::assembly::{self, Assembly};
use crate::cache::Cache;
use crate::decoded::Decoded;
use crate::foliage::aggregate::ProxyCards;
use crate::foliage::family::{self, Member, Solve};
use crate::groom::{self, GroomData};
use crate::import::{Placed, PlacedModel, Scene, SceneDome, SceneFollow, ScenePhysics};
use crate::instances::{self, Catalog, ModelFacts, PageFrame, Proxies};
use crate::par::prelude::*;

/// Foliage models' proxies an instance source waits on: the model, its proxy's mesh unit and
/// the proxy model's material per section.
type PendingProxies = Vec<(String, usize, Vec<AssetId>)>;
use crate::key::{self, Key};
use crate::mesh::copies;
use crate::mesh::maps::{
    Displacement, Emission, EmissionMap, Map, NormalMap, Opacity, OpacityMap, OpacityRead, Passes,
    Raster, Reach, Tiles,
};
use crate::mesh::{
    self, DisplacementSpec, DisplacementTexture, EmissionSpec, MapRead, MapSpec, MapTexture,
    MeshData, MeshInput, MeshMaker, MeshSource, NormalSpec, OpacitySpec, PartData, Pivots,
    Prepared, SectionData, SectionMaps, union_root,
};
use crate::raster::{self, RasterReport};
use crate::report::{
    self, ArchiveReport, AssemblyReport, AssemblyUnitReport, AssetReport, Outcome, TangentReport,
};
use crate::shading_model;
use crate::splats::{self, SceneSplats};
use crate::state::{self, Input, Memo, Record, RecordUnit};
use crate::subd::{self, CageData, CageInput, SubdSettings};
use crate::texture::color::ImageColor;
use crate::texture::material::{
    ImageData, ImageFile, ImageReads, ImageRules, Packer, TextureJob, TextureRules, image_facts,
    settle_tiles, stand_in,
};
use crate::texture::neural::{self, NeuralJob};
use crate::texture::{self, Img, Wrap};
use crate::volume::{self, VolumeReport};
use crate::{
    AssetSpec, CookOptions, Cooked, Error, GltfSettings, Instances, Linear, Manifest, MeshSettings,
    PayloadCodec, Placement, PrototypeSpec, Result, Source, TextureSettings, UsdSettings, mount,
};

/// Each of the [`DECODED_CACHES`] caches of decoded data holds up to this part of the working
/// set, which the jobs' estimates leave free.
const DECODED_SHARE: u64 = 16;
const DECODED_CACHES: u64 = 4;

/// Peak bytes of a subdivision cage cook per cage face, an estimate.
const SUBD_BYTES_PER_FACE: u64 = 16 << 10;

/// Peak bytes of a groom cook per byte of its strands, an estimate: the strands, the entry's copy of
/// them and what compresses it.
const GROOM_BYTES_PER_BYTE: u64 = 3;

/// Estimated peak bytes of an instance unit's cook per placement.
const INSTANCE_BYTES_PER_PLACEMENT: u64 = 256;

/// The estimates that plan a scene source's units, which place them in the payload: its
/// record carries their planned bytes, so these enter the source's identity, and a warm cook
/// drops records planned otherwise and writes the payload as a clean cook does. Each
/// estimate's constants, then a version to raise when an estimate changes in another way.
const PLAN: &[&[u64]] = &[
    &[
        SUBD_BYTES_PER_FACE,
        GROOM_BYTES_PER_BYTE,
        splats::BYTES_PER_SPLAT,
        INSTANCE_BYTES_PER_PLACEMENT,
        MESH_BYTES_PER_TRIANGLE,
        DAG_BYTES_PER_TRIANGLE,
        DAG_BYTES_PER_VERTEX,
        SUBSURFACE_BYTES_PER_TRIANGLE,
    ],
    &texture::material::ESTIMATE,
    &[neural::BYTES_PER_CHANNEL_TEXEL],
    &[1],
];

/// Peak bytes of a discrete-level mesh cook per source triangle besides its maps, an upper
/// bound.
const MESH_BYTES_PER_TRIANGLE: u64 = 480;

/// Peak bytes of a DAG mesh cook past its read besides its maps, per source triangle and per
/// source vertex, as vertices cost apart from triangles: fitted to the job peaks of a large
/// scene's meshes that peaked past the read, a byte under a peak weighed far above a byte
/// over it, since a job over its estimate takes working set others count on.
const DAG_BYTES_PER_TRIANGLE: u64 = 74;
const DAG_BYTES_PER_VERTEX: u64 = 196;

/// Peak bytes a DAG mesh with subsurface sections adds per source triangle, as it cooks its
/// groups in one batch for thickness to read every cluster: the least that covers meshes of
/// few and of many vertices per triangle cooked with a subsurface material.
const SUBSURFACE_BYTES_PER_TRIANGLE: u64 = 163;

/// Bytes a mesh cook holds per decoded texel channel of the maps its sections read
/// ([`map_bytes`]): an f32 each. Textures decode one at a time, each taking
/// [`MAP_DECODE_BYTES_PER_CHANNEL`] more per channel while it decodes, while the mesh is read
/// and before the geometry's peak.
const MAP_BYTES_PER_CHANNEL: u64 = 4;
const MAP_DECODE_BYTES_PER_CHANNEL: u64 = 9;

/// Peak bytes of reading a mesh per source triangle and per source vertex, which its maps
/// decode beside: fitted to the read peaks of a large scene's meshes as the DAG constants are.
const LOAD_BYTES_PER_TRIANGLE: u64 = 131;
const LOAD_BYTES_PER_VERTEX: u64 = 66;

pub(crate) fn cook(manifest: &Manifest, opts: &CookOptions) -> Result<Cooked> {
    let start = Instant::now();
    crate::alloc::install_meshopt_arena();
    crate::profile::start();
    // A pool built earlier in the process stays; the cook runs on whichever is there.
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(opts.jobs)
        .start_handler(|i| crate::profile::name_thread(&format!("rayon {i}")))
        .build_global();
    let shared = Shared {
        memo: Memo::default(),
        cache: opts
            .cache
            .as_deref()
            .map(|dir| Cache::new(dir, opts.force))
            .transpose()?,
        quality: opts.quality,
        zstd_level: opts
            .zstd_level
            .unwrap_or_else(|| crate::quality::zstd_level(opts.quality)),
        gdeflate_level: opts
            .gdeflate_level
            .unwrap_or_else(|| crate::quality::gdeflate_level(opts.quality)),
        images: Decoded::new(opts.working_set / DECODED_SHARE, Img::bytes),
        opacity: Decoded::new(opts.working_set / DECODED_SHARE, OpacityMap::bytes),
        emission: Decoded::new(opts.working_set / DECODED_SHARE, EmissionMap::bytes),
        normals: Decoded::new(opts.working_set / DECODED_SHARE, NormalMap::bytes),
    };
    let threads = rayon::current_num_threads();
    let mut run = Run::new(manifest, opts, &shared)?;
    // Jobs run on threads of their own and their parallel loops on the pool, so a pool
    // thread waiting on one job's loop never starts another job on its stack.
    if let Err(e) = std::thread::scope(|scope| run.run(scope, threads)) {
        run.remove_scratch();
        return Err(e);
    }
    let mut cooked = run.finish()?;
    cooked.report.seconds = start.elapsed().as_secs_f64();
    cooked.report.heap_peak = crate::job::total_peak();
    if let Some(path) = &opts.report {
        let json = serde_json::to_vec_pretty(&cooked.report).expect("report serializes");
        std::fs::write(path, json).map_err(|source| Error::Write {
            path: path.clone(),
            source,
        })?;
    }
    Ok(cooked)
}

/// What jobs read.
struct Shared {
    memo: Memo,
    cache: Option<Cache>,
    quality: Quality,
    zstd_level: i32,
    gdeflate_level: i32,
    /// Source images by content hash and mip, for the texture jobs that read them.
    images: Decoded<Img>,
    /// Cooked opacity mips by cook key and cutoff, for the mesh jobs that read them.
    opacity: Decoded<OpacityMap>,
    /// Cooked emission luminance by cook key, for the mesh jobs that read it.
    emission: Decoded<EmissionMap>,
    /// Cooked normal maps' mip 0 by cook key, for the tangent checks that read them.
    normals: Decoded<NormalMap>,
}

struct Unit<'m> {
    archive: usize,
    asset: usize,
    /// Entry name; the source name for instance pages.
    name: String,
    class: u16,
    key: Hash32,
    work: Option<Work<'m>>,
    /// Units this one waits for.
    deps: Vec<usize>,
    working_set: u64,
    /// The working set planned before anything cooked, which places the unit in the payload.
    planned: u64,
    /// Source triangles of a mesh, for the report.
    triangles: u64,
    state: State,
    /// For a done mesh, subdivision cage or groom: its bounds and what its model's instance pages
    /// need.
    mesh: Option<(Aabb, ModelFacts)>,
    /// For a done skeleton: its origin, which its model's instance pages place it by.
    origin: Option<DVec3>,
    /// For a done texture: its header, which the estimates of the meshes reading it count.
    texture: Option<orr_pack::texture::TextureHeader>,
    /// For a texture: its content key ([`texture::content_key`]).
    content: Option<Hash32>,
}

/// Where a planned blob is stored and who reads it.
#[derive(Copy, Clone)]
enum Stored {
    Mount,
    /// A payload blob the GPU may read, in the archive's payload codec.
    Payload,
    /// A payload blob the CPU parses, which stays zstd.
    CpuPayload,
}

/// A mesh unit's mesh.
enum MeshIn {
    Source(MeshSource),
    /// Prepared before its cook, for the cooks of its far forms and its family's search too.
    Prepared(Arc<Prepared>),
    /// Prepared and held by a [`Candidate`] until its family has formed.
    Joining,
}

impl MeshIn {
    fn sections(&self) -> &[SectionData] {
        match self {
            Self::Source(m) => m.sections(),
            Self::Prepared(p) => &p.mesh.sections,
            Self::Joining => unreachable!("read only once families have formed"),
        }
    }

    fn triangles(&self) -> u64 {
        match self {
            Self::Source(m) => m.triangles(),
            Self::Prepared(p) => p.mesh.triangles(),
            Self::Joining => unreachable!("read only once families have formed"),
        }
    }

    fn vertices(&self) -> u64 {
        match self {
            Self::Source(m) => m.vertices(),
            Self::Prepared(p) => p.mesh.positions.len() as u64,
            Self::Joining => unreachable!("read only once families have formed"),
        }
    }

    /// The mesh of unit `name`, prepared for a cook with settings `s`.
    fn prepared(self, name: &str, s: &MeshSettings, memo: &Memo) -> Result<Arc<Prepared>> {
        match self {
            Self::Source(m) => match Prepared::new(m.read(name, memo)?, s) {
                Ok(p) => Ok(Arc::new(p)),
                Err(message) => Err(Error::Mesh {
                    asset: name.into(),
                    message,
                }),
            },
            Self::Prepared(p) => Ok(p),
            Self::Joining => unreachable!("cooked only once families have formed"),
        }
    }
}

enum Work<'m> {
    Blobs {
        schema: u16,
        blobs: Vec<(Vec<u8>, Stored)>,
    },
    /// The mesh, its settings and the archives holding the cooked texture units its
    /// sections read, by unit name, filled when it starts, the far form to cook, whether
    /// its model names one that stands in for it, the rig its parts follow and the family that
    /// chooses for its cards model, with its index there.
    Mesh(
        MeshIn,
        MeshSettings,
        HashMap<String, Arc<Archive>>,
        Option<mesh::Form>,
        bool,
        Option<mesh::Rig>,
        Option<(Arc<Solve>, usize)>,
    ),
    Texture(Box<TextureJob>, Arc<Vec<ImageFile>>),
    Neural(NeuralJob, Arc<Vec<ImageFile>>),
    TextureFile(PathBuf, Hash32, TextureSettings),
    /// A scene's environment map: of its image `.0` among `.2`, read as `.1` says.
    Environment(usize, ImageColor, Arc<Vec<ImageFile>>, TextureSettings),
    /// The cage, its section materials and its settings.
    Subd(Arc<CageData>, Vec<Material>, SubdSettings),
    /// The strands of a model.
    Groom(Arc<GroomData>),
    Splats(SceneSplats),
    /// A model of the mesh, subdivision cage and groom units in `deps`, these materials, this skeleton
    /// and this [`ModelHeader::stand_in`].
    Model(Vec<AssetId>, AssetId, AssetId),
    /// The same key as `deps[0]`, whose result it shares.
    Same,
    /// The placements, the cell size, the catalog without models, the mesh and skeleton units of
    /// each prototype's model, and the proxies of foliage models with their proxy mesh units
    /// and materials, cards read once they are done.
    Instances(
        Cow<'m, Instances>,
        u8,
        Catalog,
        Vec<(String, usize)>,
        PendingProxies,
        Proxies,
    ),
    Raster(raster::Plan),
    Volume(volume::Plan<'m>),
}

enum State {
    Waiting,
    Running,
    Done(Done),
    /// Where its entries are, kept while a mesh that reads them has not finished.
    Written(Option<From>),
}

struct Done {
    from: From,
    /// Entries in write order.
    entries: Vec<usize>,
    /// Their ids: an archive holds an entry once, though several units may hold it.
    ids: Vec<AssetId>,
    outcome: Outcome,
    seconds: f64,
    /// Bytes held in memory until written.
    memory: u64,
}

/// The entries of `d` in write order that no unit before it wrote, `held` holding the ids written.
fn written<'d>(d: &'d Done, held: &'d mut HashSet<AssetId>) -> impl Iterator<Item = usize> + 'd {
    d.entries
        .iter()
        .zip(&d.ids)
        .filter(|(_, id)| held.insert(**id))
        .map(|(&e, _)| e)
}

/// Where a unit's entries are.
#[derive(Clone)]
enum From {
    Memory(Arc<Archive>),
    Cache(PathBuf),
    /// A unit archive in the archive's scratch directory, removed once written and read.
    Scratch(PathBuf),
    /// The archive the cook of this one replaces.
    Old(usize),
}

/// The archive a file target replaces, with its entries by cook key.
struct Old {
    archive: Arc<Archive>,
    by_key: HashMap<Hash32, Vec<usize>>,
}

/// A scene or material document to import.
struct Import<'m> {
    archive: usize,
    asset: usize,
    name: &'m str,
    path: &'m Path,
    kind: ImportKind<'m>,
    identity: Hash32,
}

#[derive(Copy, Clone, Debug)]
enum ImportKind<'m> {
    Gltf(&'m GltfSettings),
    Usd(&'m UsdSettings),
    MaterialX {
        material: &'m str,
        textures: &'m TextureRules,
    },
}

/// A unit an import made; `deps` name units of the same import.
struct NewUnit<'m> {
    name: String,
    class: u16,
    key: Hash32,
    work: Work<'m>,
    deps: Vec<String>,
    working_set: u64,
    triangles: u64,
    /// For a texture: its content key ([`texture::content_key`]).
    content: Option<Hash32>,
}

impl<'m> NewUnit<'m> {
    /// A unit with no dependencies and no triangles.
    fn leaf(name: &str, class: u16, key: Hash32, working_set: u64, work: Work<'m>) -> Self {
        Self {
            name: name.into(),
            class,
            key,
            work,
            deps: Vec::new(),
            working_set,
            triangles: 0,
            content: None,
        }
    }

    /// A unit of one blob, `bytes`.
    fn blob(name: &str, class: Class, bytes: Vec<u8>, stored: Stored) -> Self {
        let key = Key::new(class, name).bytes(&bytes).finish();
        let working_set = bytes.len() as u64;
        let work = Work::Blobs {
            schema: key::schema(class as u16),
            blobs: vec![(bytes, stored)],
        };
        Self::leaf(name, class as u16, key, working_set, work)
    }

    /// A texture unit whose texels have content key `content`.
    fn texture(name: &str, content: Hash32, working_set: u64, work: Work<'m>) -> Self {
        let key = texture::unit_key(name, content);
        Self {
            content: Some(content),
            ..Self::leaf(name, Class::Texture as u16, key, working_set, work)
        }
    }
}

struct Imported {
    files: Vec<Input>,
    units: Vec<NewUnit<'static>>,
    /// Placements of the instanced models, cooked as instance units `<asset>/instances`, then
    /// `<asset>/instances/<k>` for each further 65536 models and each model with a skeleton.
    instances: Vec<Instances>,
    assemblies: Vec<Assembly>,
    /// For the asset's report and its record.
    warnings: Vec<String>,
}

/// An instance source waiting for the keys of the models it places.
struct PendingInstances<'m> {
    archive: usize,
    asset: usize,
    name: String,
    src: Cow<'m, Instances>,
    /// The scene source record the unit's key joins: (archive, record).
    record: Option<(usize, usize)>,
}

/// Where a library mesh comes from.
enum LibraryMesh<'m> {
    Held(&'m MeshInput),
    Made(&'m MeshMaker),
}

/// A library mesh waiting for the materials its sections' backs name, which imports plan.
struct PendingMesh<'m> {
    archive: usize,
    asset: usize,
    name: &'m str,
    mesh: LibraryMesh<'m>,
    materials: &'m [Material],
    settings: &'m MeshSettings,
}

/// A foliage mesh whose copies place source geometry other meshes of its archive may share.
struct Candidate {
    unit: usize,
    archive: usize,
    asset: usize,
    /// Its model's cards mesh unit, where it takes far forms.
    cards: Option<usize>,
    /// Its model's proxy mesh unit, likewise.
    proxy: Option<usize>,
    mesh: Arc<Prepared>,
    settings: MeshSettings,
    rig: Option<mesh::Rig>,
    /// Per source of its plan, its [key](copies::source_keys).
    keys: Vec<Hash32>,
}

/// A source of a [`Candidate`]'s plan that its family shares.
struct Share {
    /// Its place in the plan.
    at: usize,
    source: Arc<copies::Source>,
    /// [`Canonical::hash`](copies::Canonical::hash) of its geometry.
    hash: Hash32,
    /// [`PlannedSource::maps`](copies::PlannedSource::maps).
    maps: bool,
}

impl Unit<'_> {
    /// A texture unit's content key, which each carries, planned or linked.
    fn texture_content(&self) -> Hash32 {
        self.content.expect("a texture unit has a content key")
    }

    /// The model a mesh unit is the mesh of.
    fn model(&self) -> &str {
        self.name
            .strip_suffix("/mesh")
            .expect("a mesh unit is its model's mesh")
    }

    /// Gives a mesh unit its prepared mesh, and the family that chooses for it, with its index
    /// there.
    fn give_mesh(&mut self, mesh: Arc<Prepared>, family: Option<(Arc<Solve>, usize)>) {
        if let Some(Work::Mesh(data, .., solve)) = &mut self.work {
            *data = MeshIn::Prepared(mesh);
            *solve = family;
        }
    }
}

/// A cooked unit: where its entries are, the job's seconds and its report details.
type UnitResult = (From, f64, Detail);

/// What a cooked unit adds to its first entry's report.
#[derive(Default)]
struct Detail {
    /// The job's measured peak bytes.
    peak: Option<u64>,
    tangents: Option<mesh::TangentCheck>,
    raster: Option<RasterReport>,
    volume: Option<VolumeReport>,
    neural: Option<report::NeuralReport>,
    warnings: Vec<String>,
}

enum Msg {
    Import(usize, std::thread::Result<Result<Imported>>),
    Unit(usize, std::thread::Result<Result<UnitResult>>),
    /// The writer thread wrote a unit's entries, with their reports.
    Written(usize, std::thread::Result<Result<Vec<report::EntryReport>>>),
}

/// A done unit for the writer thread to copy into its archive and report, in write order.
struct Write {
    unit: usize,
    archive: usize,
    from: WriteFrom,
    entries: Vec<usize>,
    outcome: Outcome,
    seconds: f64,
    working_set: u64,
    triangles: u64,
    detail: Option<Detail>,
    waited: Option<f64>,
}

enum WriteFrom {
    Archive(Arc<Archive>),
    Path(PathBuf),
}

/// The writer thread: copies each unit's entries into its archive's writer, when it has one,
/// and reports them, until the coordinator stops sending.
fn write_units(
    writers: &mut [Option<ArchiveWriter>],
    writes: &mpsc::Receiver<Write>,
    tx: &mpsc::Sender<Msg>,
) {
    crate::profile::name_thread("cook writer");
    for w in writes {
        let unit = w.unit;
        let r = catch_unwind(AssertUnwindSafe(|| write_unit(writers, w)));
        if tx.send(Msg::Written(unit, r)).is_err() {
            return;
        }
    }
}

fn write_unit(writers: &mut [Option<ArchiveWriter>], w: Write) -> Result<Vec<report::EntryReport>> {
    let _z = crate::profile::zone!("archive.write");
    let opened;
    let arc = match &w.from {
        WriteFrom::Archive(arc) => arc.as_ref(),
        WriteFrom::Path(path) => {
            opened = Archive::open(path)?;
            &opened
        }
    };
    let mut reports = Vec::with_capacity(w.entries.len());
    for &e in &w.entries {
        let entry = &arc.entries()[e];
        if let Some(writer) = writers[w.archive].as_mut() {
            writer.copy_entry(arc, entry)?;
        }
        reports.push(report::entry(
            arc,
            entry,
            w.outcome,
            w.seconds,
            w.working_set,
            w.triangles,
        ));
    }
    for r in &mut reports {
        r.peak = w.detail.as_ref().and_then(|d| d.peak);
        r.budget_wait = w.waited;
    }
    if let (Some(d), Some(first)) = (w.detail, reports.first_mut()) {
        if let (Some(m), Some(t)) = (first.mesh.as_mut(), d.tangents) {
            m.tangents = Some(tangent_report(m.vertices, t));
        }
        first.raster = d.raster;
        first.volume = d.volume;
        first.neural = d.neural;
        first.warnings = d.warnings;
    }
    Ok(reports)
}

struct Run<'m, 's> {
    manifest: &'m Manifest,
    opts: &'m CookOptions,
    shared: &'s Shared,
    units: Vec<Unit<'m>>,
    /// Units by archive and name, and by name in the first archive that has the name.
    by_name: HashMap<(usize, String), usize>,
    first_by_name: HashMap<String, usize>,
    /// Per archive: the GDeflate codec of its payload blobs, if it asks for one.
    codecs: Vec<Option<Arc<dyn GDeflate>>>,
    /// Per archive: where its units go once the reorder window is full, for a file archive
    /// cooked without a cache.
    scratch: Vec<Option<PathBuf>>,
    /// Units holding each scratch archive (units of equal keys share one) that are not yet
    /// written and read.
    scratch_users: HashMap<PathBuf, usize>,
    old: Vec<Option<Old>>,
    /// Per archive: units in write order, the next one to write, and the writer (none
    /// while the archive matches the one it replaces).
    order: Vec<Vec<usize>>,
    cursor: Vec<usize>,
    /// Per archive, the ids of the entries sent to its writer.
    written: Vec<HashSet<AssetId>>,
    writers: Vec<Option<ArchiveWriter>>,
    /// Per archive: records of its scene sources and every input file, for the cookstate.
    records: Vec<Vec<Record>>,
    files: Vec<Vec<PathBuf>>,
    imports: Vec<Import<'m>>,
    /// Scene sources whose records name the source geometry their foliage copies place, linked
    /// once no import may share it ([`Self::settle_shared`]).
    deferred: Vec<(Import<'m>, Record)>,
    /// Per imported source: its archive, its asset, its record there and its first unit.
    imported: Vec<(usize, usize, usize, usize)>,
    /// Per cards mesh unit of a family, the family and the planned bytes of all its models, which
    /// the search holds in the first of their jobs to start.
    family_bytes: HashMap<usize, (usize, u64)>,
    /// Per family, whether a job holding the search has started.
    searches: Vec<bool>,
    instances: Vec<PendingInstances<'m>>,
    meshes: Vec<PendingMesh<'m>>,
    /// Assemblies by model unit.
    assemblies: BTreeMap<usize, Assembly>,
    /// The cards of done foliage proxy meshes, by mesh unit, which instance pages aggregate.
    proxy_cards: HashMap<usize, Arc<ProxyCards>>,
    assets: Vec<AssetReport>,
    /// Report details of cooked units, by unit, until written.
    details: HashMap<usize, Detail>,
    /// Units whose dependencies are done, by [`Self::ready_key`]; models and shared results
    /// apart, as they finish on the coordinator.
    ready: BTreeSet<(Reverse<u64>, usize)>,
    local: Vec<usize>,
    pending: Vec<usize>,
    dependents: Vec<Vec<usize>>,
    /// Per unit: its planned working set or the largest of any unit that waits on it, so the
    /// units the biggest jobs wait on start first.
    priority: Vec<u64>,
    /// Per unit: mesh units that read its texture and have not finished.
    map_users: Vec<usize>,
    /// Per running mesh unit: the texture units it reads, one per read.
    map_reads: HashMap<usize, Vec<usize>>,
    /// Units the writer thread has not yet written, with the bytes of their entries held in
    /// memory.
    writing: HashMap<usize, u64>,
    /// Entry reports of written units.
    reports: HashMap<usize, Vec<report::EntryReport>>,
    /// The unit first in line that does not fit the budget, and since when.
    held: Option<(usize, Instant)>,
    /// Seconds units waited there.
    waited: HashMap<usize, f64>,
    window: u64,
}

impl<'m, 's> Run<'m, 's> {
    fn new(manifest: &'m Manifest, opts: &'m CookOptions, shared: &'s Shared) -> Result<Self> {
        let n = manifest.archives.len();
        let mut run = Self {
            manifest,
            opts,
            shared,
            units: Vec::new(),
            by_name: HashMap::new(),
            first_by_name: HashMap::new(),
            codecs: Vec::with_capacity(n),
            scratch: Vec::with_capacity(n),
            scratch_users: HashMap::new(),
            old: Vec::with_capacity(n),
            order: vec![Vec::new(); n],
            cursor: vec![0; n],
            written: vec![HashSet::new(); n],
            writers: Vec::new(),
            records: vec![Vec::new(); n],
            files: vec![Vec::new(); n],
            imports: Vec::new(),
            deferred: Vec::new(),
            imported: Vec::new(),
            family_bytes: HashMap::new(),
            searches: Vec::new(),
            instances: Vec::new(),
            meshes: Vec::new(),
            assemblies: BTreeMap::new(),
            proxy_cards: HashMap::new(),
            assets: Vec::new(),
            details: HashMap::new(),
            ready: BTreeSet::new(),
            local: Vec::new(),
            pending: Vec::new(),
            dependents: Vec::new(),
            priority: Vec::new(),
            map_users: Vec::new(),
            map_reads: HashMap::new(),
            writing: HashMap::new(),
            reports: HashMap::new(),
            held: None,
            waited: HashMap::new(),
            window: 0,
        };
        for (a, spec) in manifest.archives.iter().enumerate() {
            let codec: Option<Arc<dyn GDeflate>> = match spec.payload_codec() {
                PayloadCodec::Zstd => None,
                PayloadCodec::GDeflate => Some(Arc::new(crate::gdeflate::Libdeflate::new(
                    shared.gdeflate_level,
                )?)),
            };
            run.codecs.push(codec);
            run.scratch.push(match (&spec.output, &shared.cache) {
                (Target::File(path), None) => {
                    let mut dir = path.as_os_str().to_owned();
                    dir.push(".units");
                    Some(PathBuf::from(dir))
                }
                _ => None,
            });
            let mut previous = HashMap::new();
            let old = match &spec.output {
                Target::File(path) if !opts.force => {
                    previous = state::load(path, &shared.memo)
                        .into_iter()
                        .map(|r| (r.identity, r))
                        .collect();
                    Archive::open(path).ok().map(|archive| {
                        let mut by_key: HashMap<Hash32, Vec<usize>> = HashMap::new();
                        for (i, e) in archive.entries().iter().enumerate() {
                            by_key.entry(e.cook_key).or_default().push(i);
                        }
                        Old {
                            archive: Arc::new(archive),
                            by_key,
                        }
                    })
                }
                _ => None,
            };
            run.old.push(old);
            let first = run.assets.len();
            run.assets
                .extend(spec.assets.iter().map(|asset| AssetReport {
                    name: asset.name.clone(),
                    archive: a,
                    ..AssetReport::default()
                }));
            for (i, asset) in spec.assets.iter().enumerate() {
                run.source(a, first + i, asset, &previous)?;
            }
        }
        Ok(run)
    }

    /// Turns a source into units, or into a pending import, instance set or mesh, reporting
    /// as asset `index`.
    fn source(
        &mut self,
        a: usize,
        index: usize,
        asset: &'m AssetSpec,
        previous: &HashMap<Hash32, Record>,
    ) -> Result<()> {
        let name = asset.name.as_str();
        match &asset.source {
            Source::Gltf { path, settings } => {
                self.queue_import(a, index, name, path, ImportKind::Gltf(settings), previous)?;
            }
            Source::Usd { path, settings } => {
                self.queue_import(a, index, name, path, ImportKind::Usd(settings), previous)?;
            }
            Source::MaterialX {
                path,
                material,
                textures,
            } => {
                let kind = ImportKind::MaterialX { material, textures };
                self.queue_import(a, index, name, path, kind, previous)?;
            }
            Source::Texture { path, settings } => {
                let hash = self.shared.memo.hash(path)?;
                self.input(a, index, path);
                let header = texture::file_header(path);
                if header.is_some_and(|h| h.1) {
                    let warning = texture::first_frame_warning(name);
                    self.assets[index].warnings.push(warning);
                }
                let content = texture::content_key(self.shared.quality)
                    .debug(settings)
                    .hash(hash)
                    .finish();
                let unit = NewUnit::texture(
                    name,
                    content,
                    texture_file_working_set(path, header.map(|h| h.0), settings),
                    Work::TextureFile(path.clone(), hash, settings.clone()),
                );
                self.add_units(a, index, vec![unit]);
            }
            Source::User {
                class,
                schema,
                version,
                bytes,
            } => {
                if *class < Class::USER_FIRST {
                    return Err(Error::UserClass {
                        asset: name.into(),
                        class: *class,
                    });
                }
                let key = Key::new(*class, name)
                    .bytes(&schema.to_le_bytes())
                    .bytes(&version.to_le_bytes())
                    .bytes(bytes)
                    .finish();
                let work = Work::Blobs {
                    schema: *schema,
                    blobs: vec![(bytes.clone(), Stored::Payload)],
                };
                let unit = NewUnit::leaf(name, *class, key, bytes.len() as u64, work);
                self.add_units(a, index, vec![unit]);
            }
            Source::Raster(set) => {
                let planned = raster::plan(name, set, &self.shared.memo, self.shared.quality)?;
                for f in &planned.files {
                    self.input(a, index, f);
                }
                let unit = NewUnit::leaf(
                    name,
                    Class::RasterSet as u16,
                    planned.key,
                    raster::WORKING_SET,
                    Work::Raster(planned.plan),
                );
                self.add_units(a, index, vec![unit]);
            }
            Source::Volume { input, settings } => {
                let planned = volume::plan(name, input, settings, &self.shared.memo)?;
                if let Some(f) = &planned.file {
                    self.input(a, index, f);
                }
                let unit = NewUnit::leaf(
                    name,
                    Class::Volume as u16,
                    planned.key,
                    planned.working_set,
                    Work::Volume(planned.plan),
                );
                self.add_units(a, index, vec![unit]);
            }
            Source::Instances(src) => self.instances.push(PendingInstances {
                archive: a,
                asset: index,
                name: name.into(),
                src: Cow::Borrowed(src),
                record: None,
            }),
            Source::Mesh {
                mesh,
                materials,
                settings,
            } => self.meshes.push(PendingMesh {
                archive: a,
                asset: index,
                name,
                mesh: LibraryMesh::Held(mesh),
                materials,
                settings,
            }),
            Source::MakeMesh {
                make,
                materials,
                settings,
            } => self.meshes.push(PendingMesh {
                archive: a,
                asset: index,
                name,
                mesh: LibraryMesh::Made(make),
                materials,
                settings,
            }),
            Source::Subd {
                cage,
                materials,
                settings,
            } => {
                let units = subd_units(name, cage, materials, settings)?;
                self.add_units(a, index, units);
            }
            Source::Material(patch) => {
                let mut m = Material::default();
                patch.apply(&mut m);
                self.add_units(a, index, vec![material_unit(name.into(), &m)]);
            }
        }
        Ok(())
    }

    /// Links a scene source's recorded units, or queues it for import.
    fn queue_import(
        &mut self,
        a: usize,
        asset: usize,
        name: &'m str,
        path: &'m Path,
        kind: ImportKind<'m>,
        previous: &HashMap<Hash32, Record>,
    ) -> Result<()> {
        let identity = Key::new(0u16, name)
            .hash(key::salt())
            .str(&path.to_string_lossy())
            .debug(&kind)
            .debug(&self.shared.quality)
            .debug(&PLAN)
            .finish();
        let identity = self.stored(a, identity);
        let import = Import {
            archive: a,
            asset,
            name,
            path,
            kind,
            identity,
        };
        match previous.get(&identity) {
            // Its foliage shared source geometry with another source's, which may have changed.
            Some(record) if record.shared => {}
            Some(record) if !record.shapes.is_empty() && self.unchanged(record) => {
                self.deferred.push((import, record.clone()));
                return Ok(());
            }
            Some(record) if self.link_record(a, asset, record)? => return Ok(()),
            _ => {}
        }
        self.imports.push(import);
        Ok(())
    }

    fn input(&mut self, a: usize, asset: usize, path: &Path) {
        self.files[a].push(path.to_owned());
        self.assets[asset].inputs.push(path.to_owned());
    }

    fn add(&mut self, unit: Unit<'m>) -> usize {
        let i = self.units.len();
        let a = unit.archive;
        self.by_name.insert((a, unit.name.clone()), i);
        let units = &self.units;
        self.first_by_name
            .entry(unit.name.clone())
            .and_modify(|u| {
                if a < units[*u].archive {
                    *u = i;
                }
            })
            .or_insert(i);
        self.order[a].push(i);
        self.units.push(unit);
        i
    }

    /// The unit named `name` in archive `a`, else in the first archive that has one, so
    /// the lookup does not depend on the order imports finish in.
    fn named(&self, a: usize, name: &str) -> Option<usize> {
        self.by_name
            .get(&(a, name.to_owned()))
            .or_else(|| self.first_by_name.get(name))
            .copied()
    }

    /// Links every unit of a recorded source if its files are unchanged and every key is
    /// in the replaced archive or the cache.
    fn link_record(&mut self, a: usize, asset: usize, record: &Record) -> Result<bool> {
        if !self.unchanged(record) {
            return Ok(false);
        }
        let mut links = Vec::with_capacity(record.units.len());
        for &RecordUnit {
            key,
            planned,
            content,
        } in &record.units
        {
            match self.find_link(a, key) {
                Some(l) => links.push((key, planned, content, l)),
                None => return Ok(false),
            }
        }
        for (key, planned, content, (from, entries, outcome)) in links {
            // An instance page unit also writes its aggregate's entries, which carry its key, so its
            // page names it. The shapes and card sets a mesh writes carry keys of their own.
            let (mut name, class) = self.with_archive(&from, |arc| {
                let all = arc.entries();
                let held = || entries.iter().map(|&i| &all[i]);
                let e = held()
                    .find(|e| e.class == Class::InstancePage as u16)
                    .or_else(|| held().find(|e| e.cook_key == key))
                    .expect("a unit writes an entry with its key");
                (arc.name(e).to_owned(), e.class)
            })?;
            // The unit of an instance page is its source.
            if class == Class::InstancePage as u16
                && let Some((source, ..)) = names::parse_page(&name)
            {
                name = source.to_owned();
            }
            let u = self.add(Unit {
                archive: a,
                asset,
                name,
                class,
                key,
                work: None,
                deps: Vec::new(),
                working_set: 0,
                planned,
                triangles: 0,
                state: State::Waiting,
                mesh: None,
                origin: None,
                texture: None,
                content,
            });
            self.done(u, from, Some(entries), outcome, 0.0)?;
        }
        for f in &record.files {
            self.input(a, asset, &f.path);
        }
        self.add_assemblies(a, record.assemblies.iter().cloned());
        self.assets[asset]
            .warnings
            .extend_from_slice(&record.warnings);
        self.records[a].push(record.clone());
        Ok(true)
    }

    /// Whether a recorded source's files are as it recorded them.
    fn unchanged(&self, record: &Record) -> bool {
        record
            .files
            .iter()
            .all(|f| match self.shared.memo.hash(&f.path) {
                Ok(h) => h == f.hash,
                Err(_) => f.hash == Input::ABSENT,
            })
    }

    /// The key archive `a` stores an entry of key `key` under.
    fn stored(&self, a: usize, key: Hash32) -> Hash32 {
        let gdeflate = self.codecs[a].as_ref().map(|_| self.shared.gdeflate_level);
        key::stored_as(key, self.shared.zstd_level, gdeflate)
    }

    /// The entries holding `key`: in the replaced archive, else in the cache.
    fn find_link(&self, a: usize, key: Hash32) -> Option<(From, Vec<usize>, Outcome)> {
        if let Some(entries) = self.old[a].as_ref().and_then(|o| o.by_key.get(&key)) {
            return Some((From::Old(a), entries.clone(), Outcome::Archive));
        }
        let cache = self.shared.cache.as_ref()?;
        let entries = (0..cache.find(key)?.entries().len()).collect();
        Some((From::Cache(cache.path(key)), entries, Outcome::Cache))
    }

    fn with_archive<T>(&self, from: &From, f: impl FnOnce(&Archive) -> T) -> Result<T> {
        Ok(match from {
            From::Memory(arc) => f(arc),
            From::Old(a) => f(&self.old[*a]
                .as_ref()
                .expect("linked from the old archive")
                .archive),
            From::Cache(path) | From::Scratch(path) => f(&Archive::open(path)?),
        })
    }

    /// Marks a unit done: its entries (`None`: all of them) in write order and, for a mesh,
    /// the facts its model and instance pages need.
    fn done(
        &mut self,
        u: usize,
        from: From,
        entries: Option<Vec<usize>>,
        outcome: Outcome,
        seconds: f64,
    ) -> Result<()> {
        let class = self.units[u].class;
        let name = self.units[u].name.clone();
        let key = self.units[u].key;
        let (entries, ids, mesh, origin, texture, proxy) = self.with_archive(&from, |arc| {
            let all = arc.entries();
            let mut entries = entries.unwrap_or_else(|| (0..all.len()).collect());
            // The unit's own meshes, which carry its key: a mesh, or an instance page's
            // aggregate's. Shapes and card sets carry keys of their own.
            let infos: Vec<(usize, orr_pack::mesh::MeshInfo)> = entries
                .iter()
                .filter(|&&e| all[e].class == Class::Mesh as u16 && all[e].cook_key == key)
                .filter_map(|&e| mesh_info(arc, &all[e]).map(|i| (e, i)))
                .collect();
            // A shape or card set another unit wrote into the archive this cook replaces is in
            // none of this unit's entries there, and goes with it all the same.
            for (_, i) in &infos {
                let shapes = i.shapes.iter().map(|s| s.mesh);
                for id in shapes.chain(i.card_sets.iter().map(|s| s.set)) {
                    let at = all
                        .binary_search_by_key(&id, |e| e.id)
                        .map_err(|_| orr_pack::Error::Missing(id))?;
                    if !entries.contains(&at) {
                        entries.push(at);
                    }
                }
            }
            // Write order follows the archive's entry order, whichever archive they come from.
            entries.sort_unstable();
            if class == Class::InstancePage as u16 {
                entries.sort_by_cached_key(|&e| instances::page_order(&name, arc.name(&all[e])));
            }
            // A mesh comes first, then the shape meshes it places.
            if class == Class::Mesh as u16 {
                entries.sort_by_key(|&e| arc.name(&all[e]) != name);
            }
            let e = &all[entries[0]];
            let info = (class == Class::Mesh as u16)
                .then(|| infos.iter().find(|(i, _)| *i == entries[0]))
                .flatten()
                .map(|(_, info)| info);
            let ids = entries.iter().map(|&e| all[e].id).collect();
            let mesh = match Class::from_u16(class) {
                Some(Class::Mesh) => info.map(mesh_facts),
                Some(Class::Subd) => gridless_facts(arc, e, |head| {
                    let info = orr_pack::subd::SubdInfo::parse(head)?;
                    Ok((info.header.bounds, info.sections.len()))
                }),
                Some(Class::Groom) => gridless_facts(arc, e, |head| {
                    let info = orr_pack::groom::GroomInfo::parse(head)?;
                    Ok((info.header.bounds, info.sections.len()))
                }),
                _ => None,
            };
            let proxy = info
                .map(|info| proxy_cards(arc, e, info, &name))
                .transpose()?
                .flatten();
            let origin = (class == Class::Skeleton as u16).then(|| skeleton_origin(arc, e));
            // Its head is a mount blob, in the index already read.
            let texture = (class == Class::Texture as u16)
                .then(|| texture_head(arc, e.id).map(|(_, info)| info.header))
                .transpose();
            let origin = origin.transpose()?;
            texture.map(|t| (entries, ids, mesh, origin, t, proxy))
        })??;
        if let Some(cards) = proxy {
            self.proxy_cards.insert(u, Arc::new(cards));
        }
        let memory = match &from {
            From::Memory(arc) => arc.header().file_len,
            From::Scratch(path) => {
                *self.scratch_users.entry(path.clone()).or_default() += 1;
                0
            }
            _ => 0,
        };
        self.window += memory;
        self.units[u].state = State::Done(Done {
            from,
            entries,
            ids,
            outcome,
            seconds,
            memory,
        });
        self.units[u].mesh = mesh;
        self.units[u].origin = origin;
        self.units[u].texture = texture;
        let dependents = self.dependents.get_mut(u).map(std::mem::take);
        for d in dependents.into_iter().flatten() {
            self.pending[d] -= 1;
            if self.pending[d] == 0 {
                self.make_ready(d);
            }
        }
        Ok(())
    }

    fn make_ready(&mut self, u: usize) {
        if let Some(Work::Model(..) | Work::Same) = self.units[u].work {
            self.local.push(u);
            return;
        }
        // A mesh's maps are cooked once it is ready, so its estimate can count them.
        if let Some(Work::Mesh(source, settings, ..)) = &self.units[u].work {
            let a = self.units[u].archive;
            let header = |unit: &str| {
                self.units[self.by_name[&(a, unit.to_owned())]]
                    .texture
                    .expect("a mesh is ready after the textures it reads")
            };
            let maps = map_bytes(source.sections(), settings, header);
            let load = source.triangles() * LOAD_BYTES_PER_TRIANGLE
                + source.vertices() * LOAD_BYTES_PER_VERTEX
                + maps.held
                + maps.decode_channels * MAP_DECODE_BYTES_PER_CHANNEL;
            let working_set = mesh_working_set(
                source.sections(),
                source.triangles(),
                source.vertices(),
                settings,
            );
            let geometry = working_set + maps.held + maps.micromaps;
            self.units[u].working_set = load.max(geometry);
        }
        self.ready.insert(self.ready_key(u));
    }

    /// Unit `u`'s place in [`Self::ready`]: highest priority first.
    fn ready_key(&self, u: usize) -> (Reverse<u64>, usize) {
        (Reverse(self.priority[u]), u)
    }

    fn run<'t>(&mut self, scope: &'t Scope<'t, '_>, threads: usize) -> Result<()>
    where
        'm: 't,
        's: 't,
    {
        let (tx, rx) = mpsc::channel::<Msg>();
        self.import_all(scope, threads, &tx, &rx, 0)?;
        let mut candidates = self.settle_shared(scope, threads, &tx, &rx)?;
        let libraries = self.units.len();
        self.mesh_sources()?;
        candidates.extend(self.candidates(libraries)?);
        self.join_families(candidates);
        self.instance_units()?;
        self.link_all()?;
        self.open_writers()?;
        // Half as many jobs as threads: their parallel loops take the rest, and more jobs
        // at once cost more CPU time and memory without finishing sooner.
        self.cook_all(scope, (threads / 2).max(1), &tx, &rx)
    }

    /// Imports every changed scene source from import `from` on, largest file first.
    fn import_all<'t>(
        &mut self,
        scope: &'t Scope<'t, '_>,
        threads: usize,
        tx: &mpsc::Sender<Msg>,
        rx: &mpsc::Receiver<Msg>,
        from: usize,
    ) -> Result<()>
    where
        'm: 't,
        's: 't,
    {
        let _z = crate::profile::zone!("import");
        let size: Vec<u64> = self
            .imports
            .iter()
            .map(|i| std::fs::metadata(i.path).map_or_default(|m| m.len() * 8))
            .collect();
        let mut queue: Vec<usize> = (from..self.imports.len()).collect();
        queue.sort_by_key(|&i| Reverse(size[i]));
        let mut queue = queue.into_iter().peekable();
        let (mut running, mut bytes) = (0usize, 0u64);
        loop {
            while let Some(&i) = queue.peek() {
                let ws = size[i];
                if running >= threads || (running > 0 && bytes + ws > self.opts.working_set) {
                    break;
                }
                queue.next();
                running += 1;
                bytes += ws;
                let (tx, shared) = (tx.clone(), self.shared);
                let imp = &self.imports[i];
                let (name, path, kind) = (imp.name, imp.path, imp.kind);
                scope.spawn(move || {
                    let r = catch_unwind(AssertUnwindSafe(|| import(name, path, kind, shared)));
                    let _ = tx.send(Msg::Import(i, r));
                });
            }
            if running == 0 {
                return Ok(());
            }
            let Ok(Msg::Import(i, r)) = rx.recv() else {
                unreachable!("only imports run");
            };
            running -= 1;
            bytes -= size[i];
            let imported = r.unwrap_or_else(|p| resume_unwind(p))?;
            self.add_import(i, imported);
        }
    }

    /// Adds units whose dependencies name units of the same list; returns their keys and
    /// planned working sets.
    fn add_units(&mut self, a: usize, asset: usize, units: Vec<NewUnit<'m>>) -> Vec<RecordUnit> {
        let mut out = Vec::new();
        let mut deps = Vec::new();
        for nu in units {
            let key = self.stored(a, nu.key);
            out.push(RecordUnit {
                key,
                planned: nu.working_set,
                content: nu.content,
            });
            deps.push(nu.deps);
            self.add(Unit {
                archive: a,
                asset,
                name: nu.name,
                class: nu.class,
                key,
                work: Some(nu.work),
                deps: Vec::new(),
                working_set: nu.working_set,
                planned: nu.working_set,
                triangles: nu.triangles,
                state: State::Waiting,
                mesh: None,
                origin: None,
                texture: None,
                content: nu.content,
            });
        }
        let first = self.units.len() - deps.len();
        for (u, names) in (first..).zip(deps) {
            self.units[u].deps = names
                .iter()
                .map(|n| self.by_name[&(a, n.clone())])
                .collect();
        }
        out
    }

    /// Registers assemblies of models just added to archive `a`.
    fn add_assemblies(&mut self, a: usize, assemblies: impl IntoIterator<Item = Assembly>) {
        for assembly in assemblies {
            let u = self.by_name[&(a, assembly.model.clone())];
            self.assemblies.insert(u, assembly);
        }
    }

    fn add_import(&mut self, i: usize, imported: Imported) {
        let (a, asset, identity) = {
            let imp = &self.imports[i];
            (imp.archive, imp.asset, imp.identity)
        };
        let first = self.units.len();
        let units = self.add_units(a, asset, imported.units);
        self.imported.push((a, asset, self.records[a].len(), first));
        for f in &imported.files {
            self.input(a, asset, &f.path);
        }
        self.add_assemblies(a, imported.assemblies.iter().cloned());
        self.assets[asset]
            .warnings
            .extend_from_slice(&imported.warnings);
        self.records[a].push(Record {
            identity,
            files: imported.files,
            units,
            assemblies: imported.assemblies,
            warnings: imported.warnings,
            shapes: Vec::new(),
            shared: false,
        });
        let record = (a, self.records[a].len() - 1);
        for (k, src) in imported.instances.into_iter().enumerate() {
            self.instances.push(PendingInstances {
                archive: a,
                asset,
                name: names::instances(&self.assets[asset].name, k),
                src: Cow::Owned(src),
                record: Some(record),
            });
        }
    }

    /// Units of library meshes, whose sections' backs name materials of any planned unit or
    /// library mesh. A material's textures are the texture units of the archive holding it.
    fn mesh_sources(&mut self) -> Result<()> {
        let meshes = std::mem::take(&mut self.meshes);
        let units: HashMap<(usize, AssetId), usize> = self
            .by_name
            .iter()
            .map(|((a, n), &u)| ((*a, AssetId::from_name(n)), u))
            .collect();
        let first_units: HashMap<AssetId, usize> = self
            .first_by_name
            .iter()
            .map(|(n, &u)| (AssetId::from_name(n), u))
            .collect();
        let mut library: HashMap<(usize, AssetId), Material> = HashMap::new();
        let mut first_library: HashMap<AssetId, (usize, Material)> = HashMap::new();
        for p in &meshes {
            for (i, m) in p.materials.iter().enumerate() {
                let id = AssetId::from_name(&MaterialName::index(i as u32).entry(p.name));
                library.insert((p.archive, id), *m);
                let first = first_library.entry(id).or_insert((p.archive, *m));
                if p.archive < first.0 {
                    *first = (p.archive, *m);
                }
            }
        }
        for p in meshes {
            let a = p.archive;
            let is_material = |u: &&usize| self.units[**u].class == Class::Material as u16;
            let read = |u: usize| -> Result<Material> {
                Ok(bytemuck::pod_read_unaligned(&self.unit_blob(u)?))
            };
            // As `named`: the archive's own material, else the first archive's that has one,
            // with the archive holding it.
            let material = |id: AssetId| -> Result<Option<(usize, Material)>> {
                if let Some(m) = library.get(&(a, id)) {
                    return Ok(Some((a, *m)));
                }
                if let Some(&u) = units.get(&(a, id)).filter(is_material) {
                    return read(u).map(|m| Some((a, m)));
                }
                let unit = first_units.get(&id).filter(is_material);
                match (unit, first_library.get(&id)) {
                    (Some(&u), Some(&(la, m))) if la < self.units[u].archive => Ok(Some((la, m))),
                    (Some(&u), _) => read(u).map(|m| Some((self.units[u].archive, m))),
                    (None, l) => Ok(l.copied()),
                }
            };
            let mut backs = Vec::with_capacity(p.materials.len());
            for m in p.materials {
                backs.push(match m.back {
                    AssetId::NONE => None,
                    id => Some(material(id)?.ok_or_else(|| Error::UnknownMaterial {
                        asset: p.name.into(),
                        material: id.to_string(),
                    })?),
                });
            }
            let mut textures: HashMap<usize, HashMap<AssetId, MapTexture>> =
                HashMap::from([(a, HashMap::new())]);
            let fronts = p.materials.iter().map(|m| (a, m));
            for (archive, m) in fronts.chain(backs.iter().flatten().map(|(b, m)| (*b, m))) {
                let held = textures.entry(archive).or_default();
                for b in &m.textures {
                    if b.texture != AssetId::NONE
                        && !held.contains_key(&b.texture)
                        && let Some(t) = self.map_texture(&units, archive, b.texture)?
                    {
                        held.insert(b.texture, t);
                    }
                }
            }
            let backs: Vec<_> = backs
                .iter()
                .map(|b| b.as_ref().map(|(archive, m)| (m, &textures[archive])))
                .collect();
            let mesh = match p.mesh {
                LibraryMesh::Held(mesh) => Cow::Borrowed(mesh),
                LibraryMesh::Made(make) => Cow::Owned(make.make()),
            };
            let (new, assembly) = mesh_units(
                p.name,
                &mesh,
                p.materials,
                &backs,
                p.settings,
                &textures[&a],
            )?;
            self.add_units(a, p.asset, new);
            self.add_assemblies(a, assembly);
        }
        Ok(())
    }

    /// Imports the scene sources whose records name source geometry that the foliage of an
    /// imported source or a library mesh may share, so that every mesh of a family ([`family`])
    /// is in hand, and links the rest; returns the imported foliage meshes whose copies place
    /// source geometry. Library meshes take their materials from scene sources, so they plan after
    /// this, and an archive with library foliage meshes whose copies place geometry, or that are
    /// still to be made, imports every such source.
    fn settle_shared<'t>(
        &mut self,
        scope: &'t Scope<'t, '_>,
        threads: usize,
        tx: &mpsc::Sender<Msg>,
        rx: &mpsc::Receiver<Msg>,
    ) -> Result<Vec<Candidate>>
    where
        'm: 't,
        's: 't,
    {
        let _z = crate::profile::zone!("families");
        let placing: HashSet<usize> = self
            .meshes
            .iter()
            .filter(|p| {
                let places = |m: &MeshInput| m.parts.as_ref().is_some_and(|p| p.copies.is_some());
                p.settings.foliage.is_some()
                    && match p.mesh {
                        LibraryMesh::Held(mesh) => places(mesh),
                        LibraryMesh::Made(_) => true,
                    }
            })
            .map(|p| p.archive)
            .collect();
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut seen = 0;
        loop {
            candidates.extend(self.candidates(seen)?);
            seen = self.units.len();
            let held: HashSet<(usize, Hash32)> = candidates
                .iter()
                .flat_map(|c| c.keys.iter().map(|&k| (c.archive, k)))
                .collect();
            let start = self.imports.len();
            let mut kept = Vec::new();
            for (import, record) in std::mem::take(&mut self.deferred) {
                let a = import.archive;
                if placing.contains(&a) || record.shapes.iter().any(|k| held.contains(&(a, *k))) {
                    self.imports.push(import);
                } else {
                    kept.push((import, record));
                }
            }
            if self.imports.len() == start {
                // What is left is unchanged, shares nothing with any import, and shared nothing
                // with another source when it was cooked, so a link that misses imports a source
                // whose foliage shares nothing.
                for (import, record) in kept {
                    if !self.link_record(import.archive, import.asset, &record)? {
                        self.imports.push(import);
                    }
                }
                if self.imports.len() == start {
                    return Ok(candidates);
                }
            } else {
                self.deferred = kept;
            }
            self.import_all(scope, threads, tx, rx, start)?;
        }
    }

    /// The foliage meshes from unit `from` on that place copies of source geometry. Each is
    /// prepared here once for all its cooks, beside no more others than the working set holds.
    fn candidates(&mut self, from: usize) -> Result<Vec<Candidate>> {
        let places = |unit: &Unit<'_>| match &unit.work {
            Some(Work::Mesh(MeshIn::Source(MeshSource::Data(d)), s, _, None, .., None)) => {
                s.foliage.is_some() && d.parts.as_ref().is_some_and(|p| p.elements.is_some())
            }
            _ => false,
        };
        let picked: Vec<usize> = (from..self.units.len())
            .filter(|&u| places(&self.units[u]))
            .collect();
        let mut waiting = VecDeque::with_capacity(picked.len());
        for u in picked {
            let (archive, model) = (self.units[u].archive, self.units[u].model());
            let far = |name: &str, form: mesh::Form| {
                let name = names::mesh(&format!("{model}/{name}"));
                let u = *self.by_name.get(&(archive, name))?;
                let made =
                    |w: &Work<'_>| matches!(w, Work::Mesh(_, _, _, f, ..) if *f == Some(form));
                self.units[u].work.as_ref().is_some_and(made).then_some(u)
            };
            let cards = far("cards", mesh::Form::Cards);
            let proxy = far("proxy", mesh::Form::Proxy);
            // The far forms' cooks share the mesh, so it is prepared in place only once it has
            // left them all.
            let mut data = None;
            for u in [cards, proxy, Some(u)].into_iter().flatten() {
                if let Some(Work::Mesh(held, ..)) = &mut self.units[u].work {
                    data = Some(std::mem::replace(held, MeshIn::Joining));
                }
            }
            let Some(MeshIn::Source(MeshSource::Data(data))) = data else {
                unreachable!("a mesh unit picked above");
            };
            waiting.push_back((u, cards, proxy, data));
        }
        let mut out = Vec::with_capacity(waiting.len());
        while !waiting.is_empty() {
            let mut bytes = 0;
            let fits = waiting.iter().take_while(|w| {
                bytes += self.units[w.0].working_set;
                bytes <= self.opts.working_set
            });
            let batch: Vec<_> = waiting.drain(..fits.count().max(1)).collect();
            let prepared: Vec<Candidate> = batch
                .into_par_iter()
                .map(|(u, cards, proxy, data)| {
                    let unit = &self.units[u];
                    let Some(Work::Mesh(_, settings, .., rig, _)) = &unit.work else {
                        unreachable!("a mesh unit picked above");
                    };
                    let mesh = Prepared::new(Arc::unwrap_or_clone(data), settings);
                    let mesh = mesh.map_err(|message| Error::Mesh {
                        asset: unit.name.clone(),
                        message,
                    })?;
                    let shared = family::settings(settings);
                    Ok(Candidate {
                        unit: u,
                        archive: unit.archive,
                        asset: unit.asset,
                        cards,
                        proxy,
                        settings: settings.clone(),
                        rig: rig.clone(),
                        keys: copies::source_keys(&mesh.mesh, &mesh.plan, &shared),
                        mesh: Arc::new(mesh),
                    })
                })
                .collect::<Result<_>>()?;
            out.extend(prepared);
        }
        Ok(out)
    }

    /// Joins `candidates` sharing source geometry into families ([`family`]): every model
    /// sharing a source places one shape of it, and the cards models of a family that shares one
    /// are chosen together. Puts what a family shares in its models' plans, folds that
    /// into the keys of their meshes and models, and gives the prepared meshes to their units.
    fn join_families(&mut self, mut candidates: Vec<Candidate>) {
        let name = |c: &Candidate| (c.archive, self.units[c.unit].name.clone());
        candidates.sort_by_cached_key(name);
        let n = candidates.len();
        // Classes of the same geometry, each a list of (candidate, source), in candidate order.
        let mut classes: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut by_key: HashMap<(usize, Hash32), Vec<usize>> = HashMap::new();
        let source = |(c, s): (usize, usize)| &candidates[c].mesh.plan.sources[s].source;
        for (ci, c) in candidates.iter().enumerate() {
            for (si, &key) in c.keys.iter().enumerate() {
                let list = by_key.entry((c.archive, key)).or_default();
                let own = &source((ci, si)).canonical;
                let same = |&&k: &&usize| source(classes[k][0]).canonical.same(own);
                match list.iter().find(same).copied() {
                    Some(k) => classes[k].push((ci, si)),
                    None => {
                        list.push(classes.len());
                        classes.push(vec![(ci, si)]);
                    }
                }
            }
        }
        let distinct = |views: &mut dyn Iterator<Item = usize>| {
            let mut seen: Vec<usize> = views.collect();
            seen.dedup();
            seen.len()
        };
        let mut shares: Vec<Vec<Share>> = (0..n).map(|_| Vec::new()).collect();
        let mut across = vec![false; n];
        // Whether a candidate's cards model shares a source with another's.
        let mut cards_share = vec![false; n];
        // Candidates whose cards models share a source, by the union of the classes they share.
        let mut parent: Vec<u32> = (0..n as u32).collect();
        for class in &classes {
            if distinct(&mut class.iter().map(|v| v.0)) < 2 {
                continue;
            }
            let mut widest = source(class[0]);
            for &v in &class[1..] {
                if source(v).scale > widest.scale {
                    widest = source(v);
                }
            }
            let far: Vec<(usize, usize)> = class
                .iter()
                .copied()
                .filter(|&(c, _)| candidates[c].cards.is_some())
                .collect();
            let of_far = far.iter().map(|&v| source(v).cards);
            let cards = of_far.fold((0.0, 0), |(scale, copies), (s, n)| {
                (f64::max(scale, s), copies + n)
            });
            let shared = copies::Source::new(widest.canonical.clone(), widest.scale, cards);
            let (shared, hash) = (Arc::new(shared), widest.canonical.hash());
            let assets = distinct(&mut class.iter().map(|&(c, _)| candidates[c].asset));
            for v in class {
                across[v.0] |= assets >= 2;
                shares[v.0].push(Share {
                    at: v.1,
                    source: Arc::clone(&shared),
                    hash,
                    maps: far.first() == Some(v),
                });
            }
            if distinct(&mut far.iter().map(|v| v.0)) >= 2 {
                for v in &far {
                    cards_share[v.0] = true;
                    let (a, b) = (far[0].0 as u32, v.0 as u32);
                    let (a, b) = (union_root(&mut parent, a), union_root(&mut parent, b));
                    parent[b as usize] = a;
                }
            }
        }
        for (cand, shares) in candidates.iter_mut().zip(&mut shares) {
            let mesh = Arc::get_mut(&mut cand.mesh).expect("no unit has its mesh yet");
            let sources = &mut mesh.plan.sources;
            shares.sort_unstable_by_key(|s| sources[s.at].name);
            for s in shares {
                sources[s.at].source = Arc::clone(&s.source);
                sources[s.at].maps = s.maps;
            }
        }
        // Families of cards models, in candidate order.
        let mut families: HashMap<u32, Vec<usize>> = HashMap::new();
        for (c, &shares) in cards_share.iter().enumerate() {
            if shares {
                let root = union_root(&mut parent, c as u32);
                families.entry(root).or_default().push(c);
            }
        }
        // Per candidate, its family's search with its index there, and the family, where it has one.
        let mut searching: Vec<Option<(Arc<Solve>, usize)>> = vec![None; n];
        let mut family_of: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut members: Vec<Vec<usize>> = families.into_values().collect();
        members.sort_unstable();
        for family in members {
            let members = family.iter().map(|&c| Member {
                mesh: Arc::clone(&candidates[c].mesh),
                settings: candidates[c].settings.clone(),
                rig: candidates[c].rig.clone(),
            });
            let solve = Arc::new(Solve::new(members.collect()));
            for (i, &c) in family.iter().enumerate() {
                searching[c] = Some((Arc::clone(&solve), i));
                family_of[c].clone_from(&family);
            }
            // The first model's cook to start runs the search, holding every model of the
            // family; the others wait for the first model's, which starts first unless it links.
            let units: Vec<usize> = family
                .iter()
                .map(|&c| candidates[c].cards.expect("a cards model"))
                .collect();
            let all: u64 = units.iter().map(|&u| self.units[u].planned).sum();
            for &u in &units {
                self.family_bytes.insert(u, (self.searches.len(), all));
            }
            self.searches.push(false);
            for &u in &units[1..] {
                self.units[u].deps.push(units[0]);
            }
        }
        // What each mesh takes from its family enters its key and its model's.
        let name = |c: usize, s: &Share| candidates[c].mesh.plan.sources[s.at].name;
        let shapes_digest = |c: usize| {
            let mut k = Key::new(Class::Mesh, "shapes");
            for s in &shares[c] {
                k = k
                    .bytes(&name(c, s).to_le_bytes())
                    .hash(s.hash)
                    .bytes(&s.source.scale.to_le_bytes());
            }
            k.finish()
        };
        let cards_digest = |c: usize| {
            let mut k = Key::new(Class::Mesh, "cards");
            for s in &shares[c] {
                let (scale, copies) = s.source.cards;
                k = k
                    .bytes(&name(c, s).to_le_bytes())
                    .hash(s.hash)
                    .bytes(&scale.to_le_bytes())
                    .bytes(&copies.to_le_bytes())
                    .bytes(&[s.maps.into()]);
            }
            k.finish()
        };
        let cards_digests: Vec<Hash32> = (0..n).map(cards_digest).collect();
        let cards_keys: Vec<Option<Hash32>> = candidates
            .iter()
            .map(|c| c.cards.map(|u| self.units[u].key))
            .collect();
        for (c, cand) in candidates.iter().enumerate() {
            if !shares[c].is_empty() {
                let shapes = shapes_digest(c);
                self.fold_key(cand.unit, shapes);
                if let Some(u) = cand.proxy {
                    self.fold_key(u, shapes);
                }
                if let Some(u) = cand.cards {
                    let mut digest = Key::new(Class::Mesh, "family").hash(cards_digests[c]);
                    for &o in &family_of[c] {
                        digest = digest
                            .hash(cards_keys[o].expect("a cards model"))
                            .hash(cards_digests[o]);
                    }
                    self.fold_key(u, digest.finish());
                }
            }
            for u in [cand.unit].into_iter().chain(cand.proxy) {
                self.units[u].give_mesh(Arc::clone(&cand.mesh), None);
            }
            if let Some(u) = cand.cards {
                let family = searching[c].take();
                self.units[u].give_mesh(Arc::clone(&cand.mesh), family);
            }
        }
        // Imported sources' records hold their units' keys and the geometry their foliage places.
        let mut records: HashMap<(usize, usize), usize> = HashMap::new();
        for &(a, asset, r, first) in &self.imported {
            records.insert((a, asset), r);
            let n = self.records[a][r].units.len();
            for k in 0..n {
                self.records[a][r].units[k].key = self.units[first + k].key;
            }
        }
        for (c, cand) in candidates.iter().enumerate() {
            if let Some(&r) = records.get(&(cand.archive, cand.asset)) {
                let record = &mut self.records[cand.archive][r];
                record.shapes.extend(&cand.keys);
                record.shapes.sort_unstable_by_key(|k| k.0);
                record.shapes.dedup();
                record.shared |= across[c];
            }
        }
    }

    /// Folds `digest`, what a mesh unit takes from its family, into its key and its model's.
    fn fold_key(&mut self, u: usize, digest: Hash32) {
        let fold = |k: Hash32| Key::new(Class::Mesh, "kin").hash(k).hash(digest).finish();
        self.units[u].key = fold(self.units[u].key);
        let unit = &self.units[u];
        let m = self.by_name[&(unit.archive, unit.model().to_owned())];
        self.units[m].key = fold(self.units[m].key);
    }

    /// Texture `id` of archive `a`, by `units`, as a mesh reads it: a cooked texture or a set
    /// of tiles.
    fn map_texture(
        &self,
        units: &HashMap<(usize, AssetId), usize>,
        a: usize,
        id: AssetId,
    ) -> Result<Option<MapTexture>> {
        let Some(&u) = units.get(&(a, id)) else {
            return Ok(None);
        };
        let unit = &self.units[u];
        Ok(match Class::from_u16(unit.class) {
            Some(Class::Texture) => Some(MapTexture::lone(
                &unit.name,
                unit.key,
                unit.texture_content(),
            )),
            Some(Class::TextureTiles) => {
                let set = TextureTiles::parse(&self.unit_blob(u)?)?;
                let tiles = set.tiles.iter().map(|t| {
                    let tile = &self.units[units[&(a, t.texture)]];
                    let content = tile.texture_content();
                    ([t.column, t.row], tile.name.clone(), tile.key, content)
                });
                Some(MapTexture::tiled(&unit.name, unit.key, tiles))
            }
            _ => None,
        })
    }

    /// The first blob of unit `u`: its planned bytes, else its linked entry's.
    fn unit_blob(&self, u: usize) -> Result<Vec<u8>> {
        let unit = &self.units[u];
        if let Some(Work::Blobs { blobs, .. }) = &unit.work {
            return Ok(blobs[0].0.clone());
        }
        let State::Done(done) = &unit.state else {
            unreachable!("a unit planned without its bytes is linked");
        };
        self.with_archive(&done.from, |arc| {
            let blob = &arc.blobs(&arc.entries()[done.entries[0]])[0];
            let mut bytes = vec![0; blob.raw_len as usize];
            arc.read(blob, &mut bytes).map(|()| bytes)
        })?
        .map_err(Into::into)
    }

    /// Keys and dependencies of instance sources, from the keys of the models and
    /// materials they name.
    fn instance_units(&mut self) -> Result<()> {
        let mut by_id: HashMap<(usize, AssetId), usize> = self
            .by_name
            .iter()
            .map(|((a, n), &u)| ((*a, AssetId::from_name(n)), u))
            .collect();
        for pending in std::mem::take(&mut self.instances) {
            let PendingInstances {
                archive: a,
                asset,
                name,
                mut src,
                record,
            } = pending;
            let expanded = assembly::expand(&name, &src, |model| {
                self.named(a, model).and_then(|u| self.assemblies.get(&u))
            })?;
            if let Some(expanded) = expanded {
                src = Cow::Owned(expanded);
            }
            let cell_log2 = self.manifest.archives[a].cell_log2;
            let mut key =
                Key::new(Class::InstancePage, &name).hash(instances::input_hash(&src, cell_log2));
            let mut meshes = Vec::new();
            let mut proxies: PendingProxies = Vec::new();
            for p in &src.prototypes {
                let model = self
                    .named(a, &p.model)
                    .filter(|&u| self.units[u].class == Class::Model as u16)
                    .ok_or_else(|| Error::UnknownModel {
                        asset: name.clone(),
                        model: p.model.clone(),
                    })?;
                key = key.hash(self.units[model].key);
                for part in self.parts_of(model, &by_id)? {
                    meshes.push((p.model.clone(), part));
                }
                if let Some(proxy) = self
                    .named(a, &format!("{}/proxy", p.model))
                    .filter(|&u| self.units[u].class == Class::Model as u16)
                    && !proxies.iter().any(|(m, ..)| *m == p.model)
                {
                    key = key.hash(self.units[proxy].key);
                    let materials = self.materials_of(proxy)?;
                    let from = self.units[proxy].archive;
                    if from != a {
                        let taken = self.take_materials(a, asset, from, &materials, &mut by_id)?;
                        if let Some((ra, r)) = record {
                            self.records[ra][r].units.extend(taken);
                        }
                    }
                    for part in self.parts_of(proxy, &by_id)? {
                        proxies.push((p.model.clone(), part, materials.clone()));
                    }
                }
                if let Some(skeleton) = self.skeleton_of(model, &by_id)? {
                    meshes.push((p.model.clone(), skeleton));
                }
                for s in &p.sections {
                    if let Some(m) = &s.material {
                        let u = self
                            .named(a, m)
                            .filter(|&u| self.units[u].class == Class::Material as u16)
                            .ok_or_else(|| Error::UnknownMaterial {
                                asset: name.clone(),
                                material: m.clone(),
                            })?;
                        key = key.hash(self.units[u].key);
                    }
                }
            }
            // Prototypes may share a model; each model's parts join once.
            meshes.sort_unstable();
            meshes.dedup();
            let mut deps: Vec<usize> = meshes
                .iter()
                .map(|m| m.1)
                .chain(proxies.iter().map(|p| p.1))
                .collect();
            deps.sort_unstable();
            deps.dedup();
            let key = self.stored(a, key.finish());
            let working_set = src.records.len() as u64 * INSTANCE_BYTES_PER_PLACEMENT;
            if let Some((ra, r)) = record {
                self.records[ra][r].units.push(RecordUnit {
                    key,
                    planned: working_set,
                    content: None,
                });
            }
            self.add(Unit {
                archive: a,
                asset,
                name,
                class: Class::InstancePage as u16,
                key,
                work: Some(Work::Instances(
                    src,
                    cell_log2,
                    Catalog::new(),
                    meshes,
                    proxies,
                    Proxies::new(),
                )),
                deps,
                working_set,
                planned: working_set,
                triangles: 0,
                state: State::Waiting,
                mesh: None,
                origin: None,
                texture: None,
                content: None,
            });
        }
        Ok(())
    }

    /// Adds archive `from`'s `materials` to archive `a`, with the textures, tile sets and neural
    /// sets they read, for the page aggregates of `asset`: a mount finds what its models read in
    /// its own archive. Returns what the source's record lists of them.
    fn take_materials(
        &mut self,
        a: usize,
        asset: usize,
        from: usize,
        materials: &[AssetId],
        by_id: &mut HashMap<(usize, AssetId), usize>,
    ) -> Result<Vec<RecordUnit>> {
        let mut read: Vec<usize> = Vec::new();
        let mut next: Vec<AssetId> = materials.to_vec();
        while let Some(id) = next.pop() {
            if id == AssetId::NONE {
                continue;
            }
            let &u = by_id
                .get(&(from, id))
                .ok_or_else(|| Error::UnknownMaterial {
                    asset: self.assets[asset].name.clone(),
                    material: id.to_string(),
                })?;
            if read.contains(&u) {
                continue;
            }
            read.push(u);
            match Class::from_u16(self.units[u].class) {
                Some(Class::Material) => {
                    let m: Material = bytemuck::pod_read_unaligned(&self.unit_blob(u)?);
                    next.extend(m.textures.iter().map(|t| t.texture));
                    next.push(m.back);
                }
                Some(Class::TextureTiles) => {
                    let set = TextureTiles::parse(&self.unit_blob(u)?)?;
                    next.extend(set.tiles.iter().map(|t| t.texture));
                }
                _ => {}
            }
        }
        for u in 0..self.units.len() {
            let unit = &self.units[u];
            if unit.archive != from || unit.class != Class::NeuralTextureSet as u16 {
                continue;
            }
            let textures: Vec<AssetId> = match &unit.work {
                Some(Work::Neural(set, _)) => set.textures().map(AssetId::from_name).collect(),
                _ => {
                    let State::Done(done) = &unit.state else {
                        unreachable!("a neural set without work is linked");
                    };
                    // Its latents are an entry of the same unit.
                    let set = self.with_archive(&done.from, |arc| {
                        let all = arc.entries();
                        let mut held = done.entries.iter().map(|&e| &all[e]);
                        let e = held
                            .find(|e| e.class == unit.class)
                            .expect("a neural set's unit writes it");
                        let blob = &arc.blobs(e)[0];
                        let mut bytes = vec![0; blob.raw_len as usize];
                        arc.read(blob, &mut bytes)?;
                        NeuralInfo::parse(&bytes)
                    })??;
                    set.textures.iter().map(|t| t.texture).collect()
                }
            };
            let reads = |t: &AssetId| by_id.get(&(from, *t)).is_some_and(|t| read.contains(t));
            if textures.iter().any(reads) {
                read.push(u);
            }
        }
        let mut taken = Vec::new();
        for u in read {
            let unit = &self.units[u];
            let id = AssetId::from_name(&unit.name);
            taken.push(RecordUnit {
                key: unit.key,
                planned: unit.planned,
                content: unit.content,
            });
            if let Some(&own) = by_id.get(&(a, id)) {
                if self.units[own].key != unit.key {
                    return Err(Error::Instances {
                        asset: self.assets[asset].name.clone(),
                        message: format!(
                            "its archive holds another {} than the archive of the model it places",
                            unit.name
                        ),
                    });
                }
                continue;
            }
            let copy = self.add(Unit {
                archive: a,
                asset,
                name: unit.name.clone(),
                class: unit.class,
                key: unit.key,
                work: Some(Work::Same),
                deps: vec![u],
                working_set: unit.working_set,
                planned: unit.planned,
                triangles: 0,
                state: State::Waiting,
                mesh: None,
                origin: None,
                texture: None,
                content: unit.content,
            });
            by_id.insert((a, id), copy);
        }
        Ok(taken)
    }

    /// The mesh, subdivision cage and groom units of a model unit.
    fn parts_of(
        &self,
        model: usize,
        by_id: &HashMap<(usize, AssetId), usize>,
    ) -> Result<Vec<usize>> {
        let u = &self.units[model];
        if let Some(Work::Model(..)) = &u.work {
            return Ok(u.deps.clone());
        }
        let State::Done(d) = &u.state else {
            unreachable!("a model unit without work is linked");
        };
        let header = self.with_archive(&d.from, |arc| {
            let e = &arc.entries()[d.entries[0]];
            let mut head = vec![0; arc.blobs(e)[0].raw_len as usize];
            arc.read(&arc.blobs(e)[0], &mut head)?;
            Ok::<_, Error>(ModelInfo::parse(&head)?.header)
        })??;
        [header.mesh, header.subd, header.groom]
            .into_iter()
            .filter(|&id| id != AssetId::NONE)
            .map(|id| {
                by_id
                    .get(&(u.archive, id))
                    .copied()
                    .ok_or_else(|| Error::UnknownModel {
                        asset: u.name.clone(),
                        model: format!("geometry {id}"),
                    })
            })
            .collect()
    }

    /// The material per section of a model unit.
    fn materials_of(&self, model: usize) -> Result<Vec<AssetId>> {
        let u = &self.units[model];
        if let Some(Work::Model(materials, ..)) = &u.work {
            return Ok(materials.clone());
        }
        let State::Done(d) = &u.state else {
            unreachable!("a model unit without work is linked");
        };
        self.with_archive(&d.from, |arc| {
            let e = &arc.entries()[d.entries[0]];
            let mut head = vec![0; arc.blobs(e)[0].raw_len as usize];
            arc.read(&arc.blobs(e)[0], &mut head)?;
            Ok::<_, Error>(ModelInfo::parse(&head)?.materials)
        })?
    }

    /// The skeleton unit of a model unit, if it has a skeleton.
    fn skeleton_of(
        &self,
        model: usize,
        by_id: &HashMap<(usize, AssetId), usize>,
    ) -> Result<Option<usize>> {
        let u = &self.units[model];
        let id = match &u.work {
            Some(Work::Model(_, skeleton, _)) => *skeleton,
            _ => {
                let State::Done(d) = &u.state else {
                    unreachable!("a model unit without work is linked");
                };
                self.with_archive(&d.from, |arc| {
                    let e = &arc.entries()[d.entries[0]];
                    let mut head = vec![0; arc.blobs(e)[0].raw_len as usize];
                    arc.read(&arc.blobs(e)[0], &mut head)?;
                    Ok::<_, Error>(ModelInfo::parse(&head)?.header.skeleton)
                })??
            }
        };
        if id == AssetId::NONE {
            return Ok(None);
        }
        let skeleton = by_id
            .get(&(u.archive, id))
            .copied()
            .ok_or_else(|| Error::UnknownModel {
                asset: u.name.clone(),
                model: format!("skeleton {id}"),
            })?;
        Ok(Some(skeleton))
    }

    /// Links every unit whose key is in the replaced archive or the cache; the others wait
    /// for their dependencies.
    fn link_all(&mut self) -> Result<()> {
        self.pending = vec![0; self.units.len()];
        self.dependents = vec![Vec::new(); self.units.len()];
        self.map_users = vec![0; self.units.len()];
        for u in 0..self.units.len() {
            if !matches!(self.units[u].state, State::Waiting) {
                continue;
            }
            if let Some((from, entries, outcome)) =
                self.find_link(self.units[u].archive, self.units[u].key)
            {
                self.units[u].work = None;
                self.done(u, from, Some(entries), outcome, 0.0)?;
            } else if let Some(Work::Same) = self.units[u].work
                && let State::Done(d) = &self.units[self.units[u].deps[0]].state
            {
                let (from, entries, outcome) = (d.from.clone(), d.entries.clone(), d.outcome);
                self.units[u].work = None;
                self.done(u, from, Some(entries), outcome, 0.0)?;
            }
        }
        // Units with equal keys (the same asset in several archives) cook once.
        let mut first = HashMap::new();
        for u in 0..self.units.len() {
            if !matches!(self.units[u].state, State::Waiting) {
                continue;
            }
            if let Some(&f) = first.get(&self.units[u].key) {
                self.units[u].work = Some(Work::Same);
                self.units[u].deps = vec![f];
            } else {
                first.insert(self.units[u].key, u);
            }
        }
        for u in 0..self.units.len() {
            if !matches!(self.units[u].state, State::Waiting) {
                continue;
            }
            if let Some(Work::Mesh(data, ..)) = &self.units[u].work {
                let a = self.units[u].archive;
                for unit in data.sections().iter().flat_map(|s| s.maps.units()) {
                    self.map_users[self.by_name[&(a, unit.to_owned())]] += 1;
                }
            }
            let deps = self.units[u].deps.clone();
            for d in deps {
                if !matches!(self.units[d].state, State::Done(_)) {
                    self.pending[u] += 1;
                    self.dependents[d].push(u);
                }
            }
        }
        self.priority = self.units.iter().map(|u| u.planned).collect();
        // Dependents are added after the units they wait on, mostly; the loop settles the
        // rest.
        loop {
            let mut raised = false;
            for u in (0..self.units.len()).rev() {
                let most = self.dependents[u]
                    .iter()
                    .map(|&d| self.priority[d])
                    .max()
                    .unwrap_or(0);
                if most > self.priority[u] {
                    self.priority[u] = most;
                    raised = true;
                }
            }
            if !raised {
                break;
            }
        }
        for u in 0..self.units.len() {
            if matches!(self.units[u].state, State::Waiting) && self.pending[u] == 0 {
                self.make_ready(u);
            }
        }
        Ok(())
    }

    /// Sorts each archive's units into write order and opens a writer for every archive
    /// that does not match the one it replaces.
    fn open_writers(&mut self) -> Result<()> {
        for a in 0..self.order.len() {
            let mut order = std::mem::take(&mut self.order[a]);
            order.sort_by(|&x, &y| {
                let k = |u: usize| {
                    let unit = &self.units[u];
                    let instances = unit.class == Class::InstancePage as u16;
                    (instances, Reverse(unit.planned), unit.name.as_str())
                };
                k(x).cmp(&k(y))
            });
            self.order[a] = order;
            // A writer appends each entry's name and blob records after the previous entry's,
            // so the old archive is the one this cook would write when every entry is linked
            // from it and each follows on from the one before in write order.
            let unchanged = self.old[a].as_ref().is_some_and(|old| {
                let entries = old.archive.entries();
                let (mut linked, mut name, mut blob) = (0, 0, 0);
                let mut held = HashSet::new();
                let in_order = self.order[a].iter().all(|&u| match &self.units[u].state {
                    State::Done(d) if matches!(d.from, From::Old(from) if from == a) => {
                        written(d, &mut held).all(|e| {
                            let e = &entries[e];
                            let next = e.name.offset == name && e.first_blob == blob;
                            linked += 1;
                            name += e.name.len;
                            blob += e.blob_count;
                            next
                        })
                    }
                    _ => false,
                });
                in_order && linked == entries.len()
            });
            self.writers.push(if unchanged {
                None
            } else {
                let mut w = ArchiveWriter::create(self.manifest.archives[a].output.clone())?;
                w.set_zstd_level(self.shared.zstd_level);
                w.set_filter_simd(crate::simd::level());
                Some(w)
            });
        }
        Ok(())
    }

    fn cook_all<'t>(
        &mut self,
        scope: &'t Scope<'t, '_>,
        jobs: usize,
        tx: &mpsc::Sender<Msg>,
        rx: &mpsc::Receiver<Msg>,
    ) -> Result<()>
    where
        'm: 't,
        's: 't,
    {
        // The writer thread copies done units into the archives, so the coordinator keeps
        // starting jobs while it writes.
        let (writes, queue) = mpsc::channel::<Write>();
        let mut writers = std::mem::take(&mut self.writers);
        let wtx = tx.clone();
        let writer = scope.spawn(move || {
            write_units(&mut writers, &queue, &wtx);
            writers
        });
        let (mut running, mut bytes) = (0usize, 0u64);
        let budget =
            self.opts.working_set - DECODED_CACHES * (self.opts.working_set / DECODED_SHARE);
        loop {
            while let Some(u) = self.local.pop() {
                self.finish_local(u)?;
            }
            self.send_ready(&writes);
            let sent = self
                .cursor
                .iter()
                .zip(&self.order)
                .all(|(c, o)| *c == o.len());
            if sent && self.writing.is_empty() {
                break;
            }
            // The units the next unwritten ones wait on start first.
            let mut candidates: Vec<usize> = (0..self.order.len())
                .filter_map(|a| {
                    self.order[a]
                        .get(self.cursor[a])
                        .and_then(|&u| self.blocking(u))
                })
                .collect();
            // A full window holds back the jobs of archives without a scratch directory.
            let full = self.window > self.opts.reorder_window;
            candidates.extend(
                self.ready
                    .iter()
                    .map(|&(_, u)| u)
                    .filter(|&u| !full || self.scratch[self.units[u].archive].is_some()),
            );
            // A unit that does not fit stays first in line: a smaller one started past it
            // would hold budget it waits for.
            let mut head = None;
            for u in candidates {
                if running >= jobs {
                    break;
                }
                if !self.ready.contains(&self.ready_key(u)) {
                    continue;
                }
                // The first job of a family to start runs its search.
                let search = self
                    .family_bytes
                    .get(&u)
                    .filter(|&&(f, _)| !self.searches[f])
                    .copied();
                let ws = self.units[u].working_set
                    + search.map_or(0, |(_, all)| all - self.units[u].planned);
                if running > 0 && bytes + ws > budget {
                    head = Some(u);
                    break;
                }
                if let Some((f, _)) = search {
                    self.searches[f] = true;
                    self.units[u].working_set = ws;
                }
                self.ready.remove(&self.ready_key(u));
                running += 1;
                bytes += ws;
                self.spawn(scope, tx, u);
            }
            match (self.held, head) {
                (Some((h, _)), Some(u)) if h == u => {}
                (held, head) => {
                    if let Some((h, since)) = held {
                        *self.waited.entry(h).or_default() += since.elapsed().as_secs_f64();
                    }
                    self.held = head.map(|u| (u, Instant::now()));
                }
            }
            crate::profile::plot!("jobs running", running as f64);
            crate::profile::plot!("jobs working set GiB", bytes as f64 / f64::from(1 << 30));
            assert!(
                running > 0 || !self.local.is_empty() || !self.writing.is_empty(),
                "the cook has nothing to run and entries left to write"
            );
            if running == 0 && self.writing.is_empty() {
                continue;
            }
            match rx.recv().expect("the coordinator holds a sender") {
                Msg::Unit(u, r) => {
                    running -= 1;
                    bytes -= self.units[u].working_set;
                    if let Some(reads) = self.map_reads.remove(&u) {
                        self.release_maps(reads);
                    }
                    let (from, seconds, detail) = r.unwrap_or_else(|p| resume_unwind(p))?;
                    self.details.insert(u, detail);
                    self.done(u, from, None, Outcome::Cooked, seconds)?;
                }
                Msg::Written(u, r) => {
                    let reports = r.unwrap_or_else(|p| resume_unwind(p))?;
                    self.written(u, reports);
                }
                Msg::Import(..) => unreachable!("imports are done"),
            }
        }
        drop(writes);
        self.writers = writer.join().unwrap_or_else(|p| resume_unwind(p));
        Ok(())
    }

    /// A ready unit that `u`, the next unit to write, waits on.
    fn blocking(&self, u: usize) -> Option<usize> {
        match self.units[u].state {
            State::Waiting if self.pending[u] == 0 => {
                self.ready.contains(&self.ready_key(u)).then_some(u)
            }
            State::Waiting => self.units[u].deps.iter().find_map(|&d| self.blocking(d)),
            _ => None,
        }
    }

    /// The archives holding the cooked texture units a mesh unit's sections read.
    fn map_archives(
        &mut self,
        u: usize,
        sections: &[SectionData],
    ) -> Result<HashMap<String, Arc<Archive>>> {
        let a = self.units[u].archive;
        let units = || sections.iter().flat_map(|s| s.maps.units());
        let reads = units().map(|t| self.by_name[&(a, t.to_owned())]).collect();
        self.map_reads.insert(u, reads);
        let mut archives = HashMap::new();
        for unit in units() {
            if archives.contains_key(unit) {
                continue;
            }
            let t = self.by_name[&(a, unit.to_owned())];
            let from = match &self.units[t].state {
                State::Done(d) => &d.from,
                State::Written(Some(f)) => f,
                _ => unreachable!("a mesh starts after the textures it reads"),
            };
            let archive = match from {
                From::Memory(arc) => Arc::clone(arc),
                From::Old(a) => Arc::clone(
                    &self.old[*a]
                        .as_ref()
                        .expect("linked from the old archive")
                        .archive,
                ),
                From::Cache(path) | From::Scratch(path) => Arc::new(Archive::open(path)?),
            };
            archives.insert(unit.to_owned(), archive);
        }
        Ok(archives)
    }

    /// Lets go of the texture units a finished mesh unit read.
    fn release_maps(&mut self, reads: Vec<usize>) {
        for t in reads {
            self.map_users[t] -= 1;
            if self.map_users[t] == 0
                && !self.writing.contains_key(&t)
                && matches!(self.units[t].state, State::Written(_))
                && let State::Written(Some(from)) =
                    std::mem::replace(&mut self.units[t].state, State::Written(None))
            {
                self.release(&from);
            }
        }
    }

    fn spawn<'t>(&mut self, scope: &'t Scope<'t, '_>, tx: &mpsc::Sender<Msg>, u: usize)
    where
        'm: 't,
        's: 't,
    {
        let mut work = self.units[u].work.take().expect("waiting units have work");
        if let Work::Instances(_, _, catalog, parts, pending, proxies) = &mut work {
            for (model, mesh, materials) in pending.drain(..) {
                if let Some(cards) = self.proxy_cards.get(&mesh) {
                    let cards = Arc::clone(cards);
                    proxies.insert(model, instances::Proxy { cards, materials });
                }
            }
            for (model, part) in parts.iter() {
                if let Some((_, facts)) = self.units[*part].mesh {
                    catalog
                        .entry(model.clone())
                        .and_modify(|f| *f = f.join(facts))
                        .or_insert(facts);
                }
            }
            for (model, part) in parts.drain(..) {
                if let (Some(origin), Some(f)) = (self.units[part].origin, catalog.get_mut(&model))
                {
                    f.origin = origin;
                }
            }
        }
        if let Work::Mesh(data, _, maps, ..) = &mut work {
            match self.map_archives(u, data.sections()) {
                Ok(m) => *maps = m,
                Err(e) => {
                    let _ = tx.send(Msg::Unit(u, Ok(Err(e))));
                    self.units[u].state = State::Running;
                    return;
                }
            }
        }
        self.units[u].state = State::Running;
        let unit = &self.units[u];
        let (name, class, key) = (unit.name.clone(), unit.class, unit.key);
        let gdeflate = self.codecs[unit.archive].clone();
        let spill = self.scratch[unit.archive]
            .clone()
            .filter(|_| self.window > self.opts.reorder_window);
        let (tx, shared) = (tx.clone(), self.shared);
        let meter = crate::job::Meter::new();
        scope.spawn(move || {
            crate::profile::name_thread("cook job");
            let r = catch_unwind(AssertUnwindSafe(|| {
                let entered = crate::job::enter(Some(meter.job(&name)));
                let z = crate::profile::zone!("job", &name);
                let start = Instant::now();
                let (from, mut detail) =
                    cook_unit(shared, &name, class, key, gdeflate, spill.as_deref(), work)?;
                let seconds = start.elapsed().as_secs_f64();
                drop(z);
                drop(entered);
                detail.peak = meter.peak();
                Ok((from, seconds, detail))
            }));
            let _ = tx.send(Msg::Unit(u, r));
        });
    }

    /// Finishes a unit on the coordinator: a model, whose mesh is done and the rest is a
    /// header, or a unit sharing the result of one with the same key.
    fn finish_local(&mut self, u: usize) -> Result<()> {
        let start = Instant::now();
        let (materials, skeleton, stand_in) = match self.units[u].work.take() {
            Some(Work::Model(materials, skeleton, stand_in)) => (materials, skeleton, stand_in),
            Some(Work::Same) => {
                let State::Done(d) = &self.units[self.units[u].deps[0]].state else {
                    unreachable!("shared results are done and not yet written");
                };
                let (from, outcome) = (d.from.clone(), d.outcome);
                return self.done(u, from, None, outcome, 0.0);
            }
            _ => unreachable!("only models and shared results finish here"),
        };
        let mut bounds = Aabb::EMPTY;
        let [mut mesh, mut subd, mut groom] = [AssetId::NONE; 3];
        for &part in &self.units[u].deps {
            let (b, _) = self.units[part]
                .mesh
                .ok_or(orr_pack::Error::Malformed("geometry header"))?;
            bounds.union(&b);
            let id = AssetId::from_name(&self.units[part].name);
            match Class::from_u16(self.units[part].class) {
                Some(Class::Subd) => subd = id,
                Some(Class::Groom) => groom = id,
                _ => mesh = id,
            }
        }
        let bytes = ModelInfo {
            header: ModelHeader {
                kind: ModelHeader::MODEL,
                _pad: [0; 3],
                bounds,
                mesh,
                subd,
                groom,
                skeleton,
                stand_in,
                materials: Span::default(),
            },
            materials,
        }
        .to_bytes();
        let unit = &self.units[u];
        let work = Work::Blobs {
            schema: orr_pack::model::SCHEMA,
            blobs: vec![(bytes, Stored::Mount)],
        };
        let gdeflate = self.codecs[unit.archive].clone();
        let (from, _) = cook_unit(
            self.shared,
            &unit.name,
            unit.class,
            unit.key,
            gdeflate,
            None,
            work,
        )?;
        self.done(
            u,
            from,
            None,
            Outcome::Cooked,
            start.elapsed().as_secs_f64(),
        )
    }

    /// Lets go of a written unit's scratch archive, removed when no unit holds it.
    fn release(&mut self, from: &From) {
        let From::Scratch(path) = from else { return };
        let users = self
            .scratch_users
            .get_mut(path)
            .expect("held scratch archive");
        *users -= 1;
        if *users == 0 {
            self.scratch_users.remove(path);
            let _ = std::fs::remove_file(path);
        }
    }

    /// Sends every unit that is next in its archive's order and done to the writer thread.
    fn send_ready(&mut self, writes: &mpsc::Sender<Write>) {
        for a in 0..self.order.len() {
            while let Some(&u) = self.order[a].get(self.cursor[a]) {
                if !matches!(self.units[u].state, State::Done(_)) {
                    break;
                }
                let State::Done(d) =
                    std::mem::replace(&mut self.units[u].state, State::Written(None))
                else {
                    unreachable!("checked above");
                };
                let from = match &d.from {
                    From::Memory(arc) => WriteFrom::Archive(Arc::clone(arc)),
                    From::Old(a) => WriteFrom::Archive(Arc::clone(
                        &self.old[*a]
                            .as_ref()
                            .expect("linked from the old archive")
                            .archive,
                    )),
                    From::Cache(path) | From::Scratch(path) => WriteFrom::Path(path.clone()),
                };
                let unit = &self.units[u];
                let write = Write {
                    unit: u,
                    archive: a,
                    from,
                    entries: written(&d, &mut self.written[a]).collect(),
                    outcome: d.outcome,
                    seconds: d.seconds,
                    working_set: unit.working_set,
                    triangles: unit.triangles,
                    detail: self.details.remove(&u),
                    waited: self.waited.remove(&u),
                };
                self.units[u].state = State::Written(Some(d.from));
                self.writing.insert(u, d.memory);
                writes
                    .send(write)
                    .expect("the writer runs until the cook ends");
                self.cursor[a] += 1;
            }
        }
    }

    /// Takes a unit the writer thread has written: its reports, and its entries' memory and
    /// scratch archive unless a mesh still reads them.
    fn written(&mut self, u: usize, reports: Vec<report::EntryReport>) {
        let memory = self.writing.remove(&u).expect("sent to the writer");
        self.window -= memory;
        self.reports.insert(u, reports);
        if self.map_users[u] == 0
            && let State::Written(Some(from)) =
                std::mem::replace(&mut self.units[u].state, State::Written(None))
        {
            self.release(&from);
        }
    }

    fn remove_scratch(&self) {
        for dir in self.scratch.iter().flatten() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    /// Completes the archives, then saves cookstates and trims the cache.
    fn finish(self) -> Result<Cooked> {
        let mut cooked = Cooked::default();
        self.remove_scratch();
        let Self {
            manifest,
            opts,
            shared,
            writers,
            records,
            files,
            mut assets,
            units,
            assemblies,
            mut reports,
            ..
        } = self;
        // Reports list each asset's entries by unit name, instance pages last.
        let mut by_name: Vec<usize> = (0..units.len()).collect();
        by_name.sort_by(|&x, &y| {
            let k = |u: usize| {
                let unit = &units[u];
                (unit.class == Class::InstancePage as u16, unit.name.as_str())
            };
            k(x).cmp(&k(y))
        });
        for u in by_name {
            if let Some(r) = reports.remove(&u) {
                assets[units[u].asset].entries.extend(r);
            }
        }
        for (u, a) in assemblies {
            let asset = &mut assets[units[u].asset];
            let report = assembly_report(&a, &asset.entries);
            asset.assemblies.push(report);
        }
        for a in &mut assets {
            a.assemblies.sort_by(|x, y| x.model.cmp(&y.model));
        }
        for (a, (spec, writer)) in manifest.archives.iter().zip(writers).enumerate() {
            let entries = assets
                .iter()
                .filter(|r| r.archive == a)
                .map(|r| r.entries.len())
                .sum();
            let written = writer.is_some();
            let mut report = ArchiveReport {
                output: None,
                written,
                entries,
                bytes: 0,
            };
            let finished = {
                let _z = crate::profile::zone!("archive.complete");
                writer.map(ArchiveWriter::finish).transpose()?.flatten()
            };
            match finished {
                Some(bytes) => {
                    report.bytes = bytes.len() as u64;
                    cooked.memory.push(bytes);
                }
                None => {
                    if let Target::File(path) = &spec.output {
                        report.output = Some(path.clone());
                        report.bytes = std::fs::metadata(path).map_or_default(|m| m.len());
                    }
                }
            }
            cooked.report.archives.push(report);
        }
        for (a, spec) in manifest.archives.iter().enumerate() {
            if let Target::File(path) = &spec.output {
                state::save(path, &shared.memo, &files[a], records[a].clone())?;
            }
        }
        if let (Some(cache), Some(cap)) = (&shared.cache, opts.cache_cap) {
            cache.evict(cap)?;
        }
        cooked.report.assets = assets;
        Ok(cooked)
    }
}

fn tangent_report(vertices: u64, t: mesh::TangentCheck) -> TangentReport {
    let per_vertex = orr_pack::mesh::attr_stride(orr_pack::mesh::MeshHeader::TANGENT)
        - orr_pack::mesh::attr_stride(0);
    TangentReport {
        angle_p99: t.angle_p99,
        texels: t.texels,
        derived: t.derive,
        bytes_saved: if t.derive {
            vertices * u64::from(per_vertex)
        } else {
            0
        },
    }
}

/// An assembly's units, copies and repeated triangles and bytes, from the entries of its
/// asset.
fn assembly_report(a: &Assembly, entries: &[report::EntryReport]) -> AssemblyReport {
    let mut out = AssemblyReport {
        model: a.model.clone(),
        triangles: a.source_triangles,
        kept_triangles: a.kept_triangles,
        ..AssemblyReport::default()
    };
    let mut copies = vec![0u32; a.units.len()];
    for p in &a.placements {
        copies[p.unit as usize] += 1;
    }
    for (unit, copies) in a.units.iter().zip(copies) {
        let mesh = names::mesh(&unit.model);
        let stored = entries
            .iter()
            .find(|e| e.name == mesh)
            .map_or_default(|e| e.stored);
        let extra = u64::from(copies.saturating_sub(1));
        out.repeated_triangles += extra * u64::from(unit.triangles);
        out.repeated_bytes += extra * stored;
        out.units.push(AssemblyUnitReport {
            model: unit.model.clone(),
            copies,
            triangles: unit.triangles,
            stored,
        });
    }
    out
}

/// The head of mesh entry `e`.
fn mesh_info(a: &Archive, e: &orr_pack::Entry) -> Option<orr_pack::mesh::MeshInfo> {
    let b = a.blobs(e).first()?;
    let mut head = vec![0; b.raw_len as usize];
    a.read(b, &mut head).ok()?;
    orr_pack::mesh::MeshInfo::parse(&head).ok()
}

fn mesh_facts(info: &orr_pack::mesh::MeshInfo) -> (Aabb, ModelFacts) {
    (
        info.header.bounds,
        ModelFacts {
            sections: info.sections.len() as u32,
            position_exponent: info.header.position_exponent,
            finest_exponent: info.header.position_exponent,
            bounds: info.header.bounds,
            origin: DVec3::ZERO,
        },
    )
}

/// The cards of mesh entry `e` with head `info` where it is a foliage proxy ([`MeshHeader::PROXY`])
/// that instance pages aggregate.
///
/// [`MeshHeader::PROXY`]: orr_pack::mesh::MeshHeader::PROXY
fn proxy_cards(
    a: &Archive,
    e: &orr_pack::Entry,
    info: &orr_pack::mesh::MeshInfo,
    name: &str,
) -> Result<Option<ProxyCards>> {
    let blobs = a.blobs(e);
    let read = |b: &orr_pack::Blob| -> Result<Vec<u8>> {
        let mut v = vec![0; b.raw_len as usize];
        a.read(b, &mut v)?;
        Ok(v)
    };
    let h = &info.header;
    if h.attributes & orr_pack::mesh::MeshHeader::PROXY == 0 || h.aggregate_reach <= 0.0 {
        return Ok(None);
    }
    crate::foliage::aggregate::read_proxy(
        info,
        |p| {
            let page = &info.pages[p];
            let encoded = read(&blobs[page.blob as usize]).map_err(|e| e.to_string())?;
            let mut out = vec![0; page.resident_len as usize];
            orr_pack::mesh::decode_page(&encoded, &mut out).map_err(|e| e.to_string())?;
            Ok(out)
        },
        |id| report::card_set(a, id).map_err(|e| e.to_string()),
    )
    .map(Some)
    .map_err(|message| Error::Mesh {
        asset: name.into(),
        message,
    })
}

/// The origin of skeleton entry `e`, whose head is a mount blob.
fn skeleton_origin(a: &Archive, e: &orr_pack::Entry) -> Result<DVec3> {
    let b = &a.blobs(e)[0];
    let mut head = vec![0; b.raw_len as usize];
    a.read(b, &mut head)?;
    Ok(orr_pack::skeleton::SkeletonInfo::parse(&head)?.origin)
}

/// The bounds of entry `e` and the facts of its model, for a class whose points are on no grid;
/// `parse` reads the bounds and the count of sections from the head.
fn gridless_facts(
    a: &Archive,
    e: &orr_pack::Entry,
    parse: impl Fn(&[u8]) -> orr_pack::Result<(Aabb, usize)>,
) -> Option<(Aabb, ModelFacts)> {
    let b = a.blobs(e).first()?;
    let mut head = vec![0; b.raw_len as usize];
    a.read(b, &mut head).ok()?;
    let (bounds, sections) = parse(&head).ok()?;
    let facts = ModelFacts {
        sections: sections as u32,
        position_exponent: i8::MIN,
        finest_exponent: i8::MIN,
        bounds,
        origin: DVec3::ZERO,
    };
    Some((bounds, facts))
}

/// Estimated peak of a texture cook: an environment's from its source and map
/// ([`texture::environment_working_set`]), others 64 B per source texel when the header gives
/// the size, else per file byte.
fn texture_file_working_set(
    path: &Path,
    size: Option<[u32; 2]>,
    settings: &TextureSettings,
) -> u64 {
    let file = || std::fs::metadata(path).map_or_default(|m| m.len());
    let texels = size.map(|[w, h]| u64::from(w) * u64::from(h));
    match settings.usage {
        crate::Usage::Environment { .. } => {
            texture::environment_working_set(file(), texels, settings.max_size)
        }
        _ => texels.unwrap_or_else(file) * 64,
    }
}

/// Imports a scene or material document and plans its units.
fn import(name: &str, path: &Path, kind: ImportKind<'_>, shared: &Shared) -> Result<Imported> {
    let memo = &shared.memo;
    // Before the importer, which reads them as it goes.
    let check = |checked: std::result::Result<(), String>| {
        checked.map_err(|message| Error::Import {
            asset: name.into(),
            message,
        })
    };
    let (scene, rules) = match kind {
        ImportKind::Gltf(s) => {
            check(s.clips.check())?;
            (crate::gltf::import(name, path, memo, s)?, &s.textures)
        }
        ImportKind::Usd(s) => {
            check(s.check())?;
            (
                crate::usd::import(name, path, s, shared.cache.as_ref())?,
                &s.textures,
            )
        }
        ImportKind::MaterialX { material, textures } => (
            crate::materialx::import(name, path, memo, material)?,
            textures,
        ),
    };
    plan_scene(name, scene, rules, memo, shared.quality)
}

/// Plans an imported scene's units: the skeletons and clips, the packed textures, the
/// materials, and a mesh and a model per model.
fn plan_scene(
    name: &str,
    mut src: Scene,
    rules: &TextureRules,
    memo: &Memo,
    quality: Quality,
) -> Result<Imported> {
    let mut units = Vec::new();
    let mut skeletons = Vec::with_capacity(src.skeletons.len());
    // Their names and origins.
    let mut skeletons_at = Vec::with_capacity(src.skeletons.len());
    let mut rigs = Vec::with_capacity(src.skeletons.len());
    crate::group::group(&mut src, name, memo)?;
    src.snap_rigs();
    let reaches = src.reaches();
    // Models with a skeleton stand at its origin.
    let origins: HashMap<ModelName, DVec3> = src
        .models
        .iter()
        .filter_map(|m| Some((m.name.clone(), src.skeletons[m.skeleton?].info.origin)))
        .collect();
    for (sk, reach) in std::mem::take(&mut src.skeletons).into_iter().zip(reaches) {
        let skeleton_name = sk.model.skeleton(name);
        rigs.push(mesh::Rig::of(&sk.info));
        let bytes = sk.info.to_bytes();
        let unit = NewUnit::blob(&skeleton_name, Class::Skeleton, bytes, Stored::Mount);
        let skeleton = (AssetId::from_name(&skeleton_name), Some(unit.key));
        skeletons.push(skeleton);
        skeletons_at.push((skeleton_name, sk.info.origin));
        units.push(unit);
        for (clip_name, source) in sk.clips {
            let mut clip = crate::skin::resample(&sk.info, &source, &reach, &src.clips);
            clip.header.skeleton = skeleton.0;
            let clip_name = sk.model.clip(name, &clip_name);
            let (head, samples) = clip.to_bytes();
            let key = Key::new(Class::Clip, &clip_name)
                .bytes(&head)
                .bytes(&samples)
                .finish();
            let working_set = (head.len() + samples.len()) as u64;
            let work = Work::Blobs {
                schema: orr_pack::clip::SCHEMA,
                blobs: vec![(head, Stored::Mount), (samples, Stored::CpuPayload)],
            };
            let class = Class::Clip as u16;
            units.push(NewUnit::leaf(&clip_name, class, key, working_set, work));
        }
    }

    let mut used: Vec<usize> = src
        .materials
        .iter()
        .flat_map(|m| m.textures.refs().map(|r| r.image))
        .collect();
    used.sort_unstable();
    used.dedup();
    // A set reads through its tiles.
    let images = &src.images;
    let read_as = |i: usize| -> Vec<usize> {
        match images.get(i).and_then(ImageFile::tiles) {
            Some(tiles) => tiles.iter().map(|t| t.image).collect(),
            None => vec![i],
        }
    };
    let sets = used.clone();
    let mut used: Vec<usize> = used.into_iter().flat_map(read_as).collect();
    // Each dome's image cooks once for each way a dome reads it, as an environment map.
    let mut domes: Vec<(usize, ImageColor)> = Vec::new();
    for d in src.partitions.iter().flat_map(|p| &p.domes) {
        if let Some(image) = d.image
            && !domes.contains(&image)
        {
            domes.push(image);
        }
    }
    if let Some(&(i, _)) = domes.iter().find(|d| images[d.0].tiles().is_some()) {
        return Err(Error::Import {
            asset: name.into(),
            message: format!(
                "dome texture {}: a texture of tiles is not an environment map",
                images[i].name
            ),
        });
    }
    used.extend(domes.iter().map(|d| d.0));
    used.sort_unstable();
    used.dedup();
    let colors: HashSet<usize> = src
        .materials
        .iter()
        .flat_map(|m| m.textures.colors().flat_map(|r| read_as(r.image)))
        .collect();
    // A height's range is what it stores, a remap can take a color's below 0, and a conversion
    // to OpenPBR may scale a field by the most a texture reads.
    let whole: HashSet<usize> = src
        .materials
        .iter()
        .flat_map(|m| {
            let remapped = m.textures.colors().filter(|r| r.remap.is_some());
            let across = [slot::DISPLACEMENT_U, slot::DISPLACEMENT_V]
                .into_iter()
                .filter_map(|s| m.textures.more.get(&s).and_then(Option::as_ref));
            let converted = shading_model::ranged(m.model, &m.textures);
            m.textures
                .displacement
                .iter()
                .chain(remapped)
                .chain(across)
                .chain(converted)
        })
        .flat_map(|r| read_as(r.image))
        .collect();
    let normals: HashSet<usize> = src
        .materials
        .iter()
        .flat_map(|m| [&m.textures.normal, &m.textures.coat_normal])
        .flatten()
        .filter(|n| n.0.rules == ImageRules::Gltf)
        .flat_map(|n| read_as(n.0.image))
        .collect();
    // glTF states no value for an image it can't read.
    let optional: HashSet<usize> = src
        .materials
        .iter()
        .flat_map(|m| m.textures.refs())
        .filter(|r| r.rules != ImageRules::Gltf)
        .flat_map(|r| read_as(r.image))
        .collect();
    let reads = ImageReads {
        whole,
        normals,
        colors,
        optional,
    };
    let (mut facts, mut unread) = image_facts(name, &mut src.images, &used, &reads, memo)?;
    settle_tiles(&sets, &mut src.images, &mut facts, &mut unread);
    let mut warnings = std::mem::take(&mut src.warnings);
    warnings.extend(
        unread
            .iter()
            .map(|(&i, why)| texture::unread_warning(&src.images[i].name, why)),
    );
    let mut solids = HashMap::new();
    for m in &mut src.materials {
        stand_in(
            &mut m.textures,
            &unread,
            &mut src.images,
            &mut facts,
            &mut solids,
        );
    }
    warnings.extend(
        used.iter()
            .filter(|i| facts.get(*i).is_some_and(|f| f.animated))
            .map(|&i| texture::first_frame_warning(&src.images[i].name)),
    );
    let unscaled: BTreeSet<usize> = src
        .materials
        .iter()
        .flat_map(|m| m.textures.unscaled_normals(&facts))
        .collect();
    warnings.extend(
        unscaled
            .into_iter()
            .map(|i| texture::unscaled_normal_warning(&src.images[i].name)),
    );
    for i in &used {
        if let ImageData::File { path, read, .. } = &src.images[*i].data {
            src.files.push(Input {
                path: path.clone(),
                hash: read.map_or_else(|| memo.hash(path).unwrap_or(Input::ABSENT), |r| r.0),
            });
        }
    }
    // A dome's texture holds all its light: no region of it moves into a light of its own.
    let environment = TextureSettings {
        usage: crate::Usage::Environment {
            light_threshold: None,
            max_lights: 0,
        },
        ..TextureSettings::default()
    };
    // A material may read a dome's image too, and fall back where it can't be read.
    if let Some(&(i, _)) = domes.iter().find(|d| !facts.contains_key(&d.0)) {
        let image = &src.images[i];
        let why = unread.get(&i).map_or("it does not read", String::as_str);
        return Err(Error::Import {
            asset: name.into(),
            message: format!("dome texture {}: {why}", image.name),
        });
    }
    let dome_units: Vec<(String, Hash32, u64)> = domes
        .iter()
        .enumerate()
        .map(|(k, &(i, color))| {
            let unit = names::environment(name, k);
            let f = &facts[&i];
            let content = texture::content_key(quality)
                .debug(&environment)
                .debug(&color)
                .hash(f.hash())
                .finish();
            let [w, h] = f.size();
            let texels = u64::from(w) * u64::from(h);
            let len = src.images[i].len();
            let working_set =
                texture::environment_working_set(len, Some(texels), environment.max_size);
            (unit, content, working_set)
        })
        .collect();
    let mut packer = Packer::new(name, &src.images, &facts, rules, quality);
    // Per material: its id, key and cooked parameters.
    let mut materials = Vec::new();
    for m in &src.materials {
        let mut cooked = m.material;
        let mut textures = m.textures.clone();
        let dropped = shading_model::to_openpbr(
            m.model,
            &mut cooked,
            &mut textures,
            |r| packer.color_peak(r),
            |r| packer.input_range(r),
        );
        let entry = m.name.entry(name);
        warnings.extend(dropped.map(|d| format!("material {entry}: {d}")));
        packer.material(&m.name, &mut cooked, &textures)?;
        if let Some(back) = m.back {
            cooked.back = AssetId::from_name(&src.materials[back].name.entry(name));
        }
        let unit = material_unit(entry, &cooked);
        materials.push((AssetId::from_name(&unit.name), unit.key, cooked));
        units.push(unit);
    }
    let entries: Vec<String> = src.materials.iter().map(|m| m.name.entry(name)).collect();
    let read = entries
        .iter()
        .map(String::as_str)
        .zip(src.materials.iter().map(|m| &m.textures));
    let clipped = packer.clipped(read)?;
    let (own, remapped): (Vec<_>, Vec<_>) = clipped.into_iter().partition(|(_, by)| by.is_none());
    if let Some(&(first, _)) = own.first() {
        let name = &src.images[first].name;
        warnings.push(texture::gamut_warning(&match own.len() - 1 {
            0 => name.clone(),
            more => format!("{name} and {more} more images"),
        }));
    }
    if let Some(&(first, Some(material))) = remapped.first() {
        let name = &src.images[first].name;
        warnings.push(texture::remap_clip_warning(
            material,
            &match remapped.len() - 1 {
                0 => name.clone(),
                more => format!("{name} and {more} more images"),
            },
        ));
    }
    let jobs = std::mem::take(&mut packer.jobs);
    let sets = std::mem::take(&mut packer.neural);
    let tile_sets = std::mem::take(&mut packer.tile_sets);
    drop(packer);
    let mut textures: HashMap<AssetId, MapTexture> = jobs
        .iter()
        .map(|j| {
            (
                AssetId::from_name(&j.name),
                MapTexture::lone(&j.name, j.key, j.content),
            )
        })
        .collect();
    for set in tile_sets {
        let held = TextureTiles::parse(&set.bytes).expect("a planned set parses");
        let tiles = held.tiles.iter().map(|t| {
            let tile = &textures[&t.texture];
            ([t.column, t.row], tile.unit.clone(), tile.key, tile.content)
        });
        let texture = MapTexture::tiled(&set.name, set.key, tiles);
        textures.insert(AssetId::from_name(&set.name), texture);
        let work = Work::Blobs {
            schema: orr_pack::tiles::SCHEMA,
            blobs: vec![(set.bytes, Stored::Mount)],
        };
        let class = Class::TextureTiles as u16;
        units.push(NewUnit::leaf(&set.name, class, set.key, 0, work));
    }

    // Materials of statically displaced sections without their displacement, which the
    // geometry holds.
    let mut baked: HashMap<usize, (AssetId, Hash32)> = HashMap::new();
    let mut assemblies = Vec::new();
    let mut posed = vec![Vec::new(); src.partitions.len()];
    // Copies of these take palettes or part poses from their consumer.
    let skeletal: HashSet<ModelName> = src
        .models
        .iter()
        .filter(|m| m.skeleton.is_some())
        .map(|m| m.name.clone())
        .collect();
    for model in src.models {
        let mut mesh = model.mesh;
        let mut deps = Vec::new();
        let mut model_materials = Vec::with_capacity(model.materials.len());
        for (sec, &mi) in mesh.sections_mut().iter_mut().zip(&model.materials) {
            let cooked = &materials[mi].2;
            let back = src.materials[mi].back.map(|b| &materials[b].2);
            // Packing binds the textures that decide a section's class and emission.
            *sec = SectionData {
                frame: sec.frame,
                ..section_data(sec.indices, cooked, back.map(|b| (b, &textures)), &textures)
            };
            deps.extend(sec.maps.units().map(str::to_string));
            model_materials.push(if bakes_displacement(&model.settings, &sec.maps) {
                *baked.entry(mi).or_insert_with(|| {
                    let unbaked = src.materials[mi].name.with(Variant::Static).entry(name);
                    let unit = static_material_unit(unbaked, &materials[mi].2);
                    let id = (AssetId::from_name(&unit.name), unit.key);
                    units.push(unit);
                    id
                })
            } else {
                (materials[mi].0, materials[mi].1)
            });
        }
        deps.sort_unstable();
        deps.dedup();
        let skeleton = model
            .skeleton
            .map_or((AssetId::NONE, None), |s| skeletons[s]);
        let mesh = (!mesh.sections().is_empty()).then(|| MeshPart {
            name: model.name.mesh(name),
            mesh,
            rig: model
                .skeleton
                .filter(|_| model.settings.foliage.is_some())
                .map(|s| rigs[s].clone()),
            settings: model.settings,
            deps,
            form: None,
            stand_in: AssetId::NONE,
        });
        let subd = model.subd.map(|c| {
            model_materials.extend(
                c.materials
                    .iter()
                    .map(|&mi| (materials[mi].0, materials[mi].1)),
            );
            SubdPart {
                name: model.name.subd(name),
                cage: c.cage,
                materials: c.materials.iter().map(|&mi| materials[mi].2).collect(),
                settings: c.settings,
            }
        });
        let groom = model.groom.map(|g| {
            let strands = g.materials.iter().map(|&mi| materials[mi]);
            model_materials.extend(strands.map(|m| (m.0, m.1)));
            GroomPart {
                name: model.name.groom(name),
                groom: g.groom,
            }
        });
        let (model_unit, assembly) = model_units(
            name,
            &model.name,
            Geometry { mesh, subd, groom },
            &model_materials,
            skeleton,
        )?;
        // A model in scene space that no instancer places, such as a partition's part of the
        // scene, stands once at the origin, on its partition's pages, which place its assembly's
        // units with it; with a skeleton, its consumer poses it.
        if let Some(p) = model.partition
            && model_unit.iter().any(|u| u.class == Class::Model as u16)
        {
            match model.skeleton {
                None => src.instances.push(PlacedModel {
                    model: model.name.clone(),
                    placed: vec![Placed {
                        position: DVec3::ZERO,
                        linear: Mat3::IDENTITY,
                    }],
                    frame: None,
                    alone: false,
                    motion: None,
                    partition: p,
                    carried: false,
                }),
                Some(_) => posed[p].push(AssetId::from_name(&model.name.entry(name))),
            }
        }
        units.extend(model_unit);
        assemblies.extend(assembly);
    }
    let mut placed: Vec<Vec<&PlacedModel>> = vec![Vec::new(); src.partitions.len()];
    for m in &src.instances {
        placed[m.partition].push(m);
    }
    let mut instances = Vec::new();
    // Those of what bodies carry.
    let mut rest_sources = Vec::new();
    let mut partitions = Vec::with_capacity(src.partitions.len());
    for ((part, models), posed) in src.partitions.into_iter().zip(placed).zip(posed) {
        let first = instances.len();
        let (alone, shared): (Vec<_>, Vec<_>) = models.into_iter().partition(|m| m.alone);
        // Pages of a model with a skeleton or that hang from a joint are the consumer's to place.
        let (posed_alone, plain): (Vec<_>, Vec<_>) = alone
            .into_iter()
            .partition(|m| m.frame.is_some() || skeletal.contains(&m.model));
        let alone_pages = |m: &PlacedModel| {
            let mut pages = scene_instances(name, &[m]);
            for src in &mut pages {
                src.frame = m.frame.map(|(skeleton, joint)| PageFrame {
                    skeleton: skeletons_at[skeleton].0.clone(),
                    joint: u32::from(joint),
                });
                src.motion.clone_from(&m.motion);
            }
            pages
        };
        let ids = |k: std::ops::Range<usize>| -> Vec<AssetId> {
            k.map(|k| AssetId::from_name(&names::instances(name, k)))
                .collect()
        };
        let (carried, shared): (Vec<_>, Vec<_>) = shared.into_iter().partition(|m| m.carried);
        instances.extend(scene_instances(name, &shared));
        instances.extend(plain.into_iter().flat_map(alone_pages));
        let still_end = instances.len();
        instances.extend(scene_instances(name, &carried));
        let plain_end = instances.len();
        rest_sources.extend(ids(still_end..plain_end));
        for m in posed_alone {
            let start = instances.len();
            instances.extend(alone_pages(m));
            if m.carried {
                rest_sources.extend(ids(start..instances.len()));
            }
        }
        partitions.push(layout::Partition {
            groups: part.groups,
            sources: ids(first..plain_end),
            posed_sources: ids(plain_end..instances.len()),
            posed,
            lights: part.lights,
            cameras: part.cameras,
            environments: environments_of(name, &part.domes, &domes),
            splats: (part.splats.iter())
                .map(|&(field, at)| layout::SplatsSource {
                    field: AssetId::from_name(&names::splats(name, &src.splats[field].field)),
                    position: at.position,
                    linear: at.linear,
                })
                .collect(),
            ..layout::Partition::default()
        });
    }
    if !partitions.is_empty() {
        let info = LayoutInfo {
            groups: src.groups,
            partitions,
        };
        units.push(layout_unit(&names::layout(name), &info));
    }
    for field in src.splats {
        let name = names::splats(name, &field.field);
        let class = Class::Splats as u16;
        let key = Key::new(class, &name).hash(field.source).finish();
        let bytes = field.count * splats::BYTES_PER_SPLAT;
        units.push(NewUnit::leaf(&name, class, key, bytes, Work::Splats(field)));
    }
    for mut physics in src.physics {
        if physics.model.is_none() {
            physics.info.rest_sources.append(&mut rest_sources);
        }
        units.push(physics_unit(name, physics, &origins, &skeletons_at));
    }
    for (name, bytes) in src.collision {
        let stored = Stored::CpuPayload;
        units.push(NewUnit::blob(&name, Class::Collision, bytes, stored));
    }
    let images = Arc::new(src.images);
    for ((unit, content, working_set), &(i, color)) in dome_units.into_iter().zip(&domes) {
        let work = Work::Environment(i, color, Arc::clone(&images), environment.clone());
        units.push(NewUnit::texture(&unit, content, working_set, work));
    }
    for job in jobs {
        let (name, content, working_set) =
            (job.name.clone(), job.content, job.working_set(&images));
        let work = Work::Texture(Box::new(job), Arc::clone(&images));
        units.push(NewUnit::texture(&name, content, working_set, work));
    }
    for set in sets {
        let (name, key, working_set) = (set.name.clone(), set.key, set.working_set(&images));
        let work = Work::Neural(set, Arc::clone(&images));
        let class = Class::NeuralTextureSet as u16;
        units.push(NewUnit::leaf(&name, class, key, working_set, work));
    }
    Ok(Imported {
        files: src.files,
        units,
        instances,
        assemblies,
        warnings,
    })
}

/// A physics entry of scene source `name`, with the entries its records name: the models its
/// bodies carry, which stand at the `origins` of their skeletons, and the `skeletons` that move
/// it, by index, with their names and origins.
fn physics_unit(
    name: &str,
    physics: ScenePhysics,
    origins: &HashMap<ModelName, DVec3>,
    skeletons: &[(String, DVec3)],
) -> NewUnit<'static> {
    let ScenePhysics {
        model,
        mut info,
        carries,
        body_follows,
        shape_follows,
    } = physics;
    let follow = |f: SceneFollow| {
        let (skeleton, origin) = &skeletons[f.skeleton];
        Follow {
            skeleton: AssetId::from_name(skeleton),
            joint: u32::from(f.joint),
            offset: DAffine3::from_mat4(f.offset).as_affine3(),
            linear: DMat3::from_mat4(f.placement).as_mat3(),
            position: f.placement.transform_point3(*origin),
        }
    };
    for ((body, carried), f) in info.bodies.iter_mut().zip(carries).zip(body_follows) {
        body.models = carried
            .into_iter()
            .map(|(model, copy)| {
                let origin = origins.get(&model).copied().unwrap_or_default();
                BodyModel {
                    model: AssetId::from_name(&model.entry(name)),
                    placement: DAffine3::from_mat4(copy * DMat4::from_translation(origin))
                        .as_affine3(),
                }
            })
            .collect();
        body.follow = f.map(follow);
    }
    for (shape, f) in info.shapes.iter_mut().zip(shape_follows) {
        shape.follow = f.map(follow);
    }
    let name = names::physics(&model.unwrap_or(ModelName::WHOLE).entry(name));
    NewUnit::blob(&name, Class::Physics, info.to_bytes(), Stored::Mount)
}

/// Layout `name` of a scene source.
fn layout_unit(name: &str, info: &LayoutInfo) -> NewUnit<'static> {
    NewUnit::blob(name, Class::Layout, info.to_bytes(), Stored::Mount)
}

/// The environments of a partition of scene source `name` whose domes are `part`, the
/// environment map of image and rules `domes[k]` being `k`th of the source's.
fn environments_of(
    name: &str,
    part: &[SceneDome],
    domes: &[(usize, ImageColor)],
) -> Vec<layout::EnvironmentSource> {
    part.iter()
        .map(|dome| layout::EnvironmentSource {
            texture: dome.image.map(|image| {
                let k = domes.iter().position(|&d| d == image);
                let k = k.expect("a dome's image cooks");
                AssetId::from_name(&names::environment(name, k))
            }),
            rotation: dome.rotation,
            color: dome.color,
        })
        .collect()
}

/// The instance sources of a scene's instanced models: one prototype per model, a placement
/// per instance, and a source per 65536 models, the most a source's prototype index names.
fn scene_instances(name: &str, models: &[&PlacedModel]) -> Vec<Instances> {
    models
        .chunks(1 << 16)
        .map(|chunk| {
            let mut src = Instances::default();
            for (p, m) in chunk.iter().enumerate() {
                src.prototypes.push(PrototypeSpec {
                    model: m.model.entry(name),
                    ..PrototypeSpec::default()
                });
                src.records.extend(m.placed.iter().map(|q| Placement {
                    position: q.position.to_array(),
                    linear: Linear::Matrix(q.linear.to_cols_array_2d()),
                    prototype: p as u16,
                }));
            }
            src
        })
        .collect()
}

/// Whether a section with `maps` bakes its displacement into the geometry.
fn bakes_displacement(settings: &MeshSettings, maps: &MapSpec) -> bool {
    settings.displace_static.is_some()
        && maps
            .displacement
            .as_ref()
            .is_some_and(|d| d.texture.is_some())
}

/// Material `m`'s [`Variant::Static`] entry `name`, for statically displaced sections: without
/// its displacement, which the geometry holds.
fn static_material_unit(name: String, m: &Material) -> NewUnit<'static> {
    let mut m = *m;
    m.textures[slot::DISPLACEMENT] = bytemuck::Zeroable::zeroed();
    m.textures[slot::DISPLACEMENT_U] = bytemuck::Zeroable::zeroed();
    m.textures[slot::DISPLACEMENT_V] = bytemuck::Zeroable::zeroed();
    m.displacement_tangent = [[0.0; 4]; 2];
    m.displacement_scale = 0.0;
    m.displacement_offset = 0.0;
    m.displacement_min = 0.0;
    m.displacement_max = 0.0;
    material_unit(name, &m)
}

/// A section of `indices` drawn with `m`, whose back is `back` where it has one of its own,
/// with the textures each binds. A section whose front emits nothing weighs its clusters by its back's
/// emission.
fn section_data(
    indices: Range<usize>,
    m: &Material,
    back: Option<(&Material, &HashMap<AssetId, MapTexture>)>,
    textures: &HashMap<AssetId, MapTexture>,
) -> SectionData {
    let mut maps = map_spec(m, textures);
    if let Some((b, held)) = back.filter(|(b, _)| !m.emits() && b.emits()) {
        maps.emission = map_spec(b, held).emission;
    }
    SectionData::new(indices, m, back.map(|b| b.0), maps)
}

/// A material entry holding `m`.
fn material_unit(name: String, m: &Material) -> NewUnit<'static> {
    let bytes = bytemuck::bytes_of(m).to_vec();
    NewUnit::blob(&name, Class::Material, bytes, Stored::Mount)
}

/// The cooked textures a section with material `m` reads at mesh cook time.
fn map_spec(m: &Material, textures: &HashMap<AssetId, MapTexture>) -> MapSpec {
    let bound = |s: usize| {
        let b = m.textures[s];
        (b.texture != AssetId::NONE).then(|| (textures.get(&b.texture), usize::from(b.uv_set & 1)))
    };
    let read = |s: usize| MapRead {
        wrap: m.textures[s].wrap.map(Wrap::of_binding),
        uv: m.uv_transforms[s],
        outside: m.textures[s].outside,
    };
    let opacity = match (m.alpha_mode, bound(slot::OPACITY)) {
        // Vertices state an opacity no triangle-wide test can stand for.
        (Material::MASK, _) if m.textures[slot::OPACITY].vertex != 0 => OpacitySpec::Unknown,
        (Material::MASK, None) => OpacitySpec::Constant(m.geometry_opacity >= m.alpha_cutoff),
        (Material::MASK, Some((Some(texture), uv_set))) => OpacitySpec::Texture {
            texture: texture.clone(),
            cutoff: m.alpha_cutoff,
            read: read(slot::OPACITY),
            uv_set,
        },
        (Material::MASK, Some(_)) => OpacitySpec::Unknown,
        _ => OpacitySpec::None,
    };
    let height = |s: usize, [scale, offset, min, max]: [f32; 4]| {
        bound(s).map(|b| DisplacementSpec {
            scale,
            offset,
            min,
            max,
            texture: b.0.map(|t| DisplacementTexture {
                texture: t.clone(),
                read: read(s),
                uv_set: b.1,
            }),
        })
    };
    let displacement = height(
        slot::DISPLACEMENT,
        [
            m.displacement_scale,
            m.displacement_offset,
            m.displacement_min,
            m.displacement_max,
        ],
    );
    let tangent_displacement = [
        height(slot::DISPLACEMENT_U, m.displacement_tangent[0]),
        height(slot::DISPLACEMENT_V, m.displacement_tangent[1]),
    ];
    let frame_set = usize::from(m.tangent_set());
    let normal = match bound(slot::NORMAL).filter(|_| !m.object_normal(slot::NORMAL)) {
        _ if mesh::reads_tangent(m) => NormalSpec::Tangent { frame_set },
        None => NormalSpec::None,
        Some((Some(t), uv_set)) => NormalSpec::Texture {
            texture: t.clone(),
            read: read(slot::NORMAL),
            uv_set,
            frame_set,
        },
        Some((None, _)) => NormalSpec::Tangent { frame_set },
    };
    let emission = match bound(slot::EMISSION) {
        Some((Some(texture), uv_set)) if m.emits() => Some(EmissionSpec {
            texture: texture.clone(),
            read: read(slot::EMISSION),
            uv_set,
        }),
        _ => None,
    };
    MapSpec {
        tangent_displacement,
        opacity,
        displacement,
        normal,
        emission,
        uv1: mesh::reads_uv1(m),
    }
}

/// A mesh, its materials and a model from a library caller's mesh, and the model's assembly.
/// `backs` holds the material each one's back names with the textures it binds, and `textures`
/// the textures the materials bind.
fn mesh_units(
    name: &str,
    input: &MeshInput,
    materials: &[Material],
    backs: &[Option<(&Material, &HashMap<AssetId, MapTexture>)>],
    settings: &MeshSettings,
    textures: &HashMap<AssetId, MapTexture>,
) -> Result<(Vec<NewUnit<'static>>, Option<Assembly>)> {
    let fail = |message: String| Error::Mesh {
        asset: name.into(),
        message,
    };
    if materials.len() != input.sections.len() {
        return Err(fail(format!(
            "{} materials for {} sections",
            materials.len(),
            input.sections.len()
        )));
    }
    let mut units = Vec::new();
    let mut sections = Vec::new();
    let mut materials_out = Vec::new();
    let mut deps = Vec::new();
    for (i, ((m, back), span)) in materials.iter().zip(backs).zip(&input.sections).enumerate() {
        let first = span.first as usize;
        let section = section_data(
            (first..first + span.count as usize).into(),
            m,
            *back,
            textures,
        );
        deps.extend(section.maps.units().map(str::to_string));
        let mut unit = material_unit(MaterialName::index(i as u32).entry(name), m);
        if bakes_displacement(settings, &section.maps) {
            let unbaked = MaterialName::index(i as u32)
                .with(Variant::Static)
                .entry(name);
            let baked = static_material_unit(unbaked, m);
            units.push(std::mem::replace(&mut unit, baked));
        }
        materials_out.push((AssetId::from_name(&unit.name), unit.key));
        units.push(unit);
        sections.push(section);
    }
    deps.sort_unstable();
    deps.dedup();
    let n = input.positions.len();
    let joints = input.parts.as_ref().and_then(|p| p.joints.as_ref());
    if let (Some(p), Some(j)) = (&input.parts, joints) {
        let count = usize::from(p.count);
        if p.pivots.is_some() {
            return Err(fail("parts have both pivots per vertex and joints".into()));
        }
        if j.parents.len() != count || j.pivots.len() != count {
            return Err(fail(format!(
                "{} joint parents and {} pivots for {count} part values",
                j.parents.len(),
                j.pivots.len()
            )));
        }
        let late = |(j, &p): (usize, &u16)| p != NO_PARENT && usize::from(p) >= j;
        if let Some(j) = j.parents.iter().enumerate().position(late) {
            return Err(fail(format!("joint {j} comes before its parent")));
        }
        if !j.pivots.iter().all(|p| p.is_finite()) {
            return Err(fail("non-finite joint pivot".into()));
        }
    }
    let rows = |v: &Vec<Vec3>| -> Vec<[f32; 3]> { v.iter().map(Vec3::to_array).collect() };
    let mesh = MeshData {
        colors: input
            .colors
            .as_ref()
            .map(|c| c.iter().map(Vec4::to_array).collect()),
        positions: rows(&input.positions),
        normals: rows(&input.normals),
        tangents: input
            .tangents
            .as_ref()
            .map(|t| t.iter().map(Vec4::to_array).collect()),
        uvs: std::iter::once(input.uvs.as_ref().map_or_else(
            || vec![[0.0; 2]; n],
            |u| u.iter().map(Vec2::to_array).collect(),
        ))
        .chain(
            input
                .uvs1
                .as_ref()
                .map(|u| u.iter().map(Vec2::to_array).collect()),
        )
        .collect(),
        indices: input.indices.clone(),
        sections,
        skin: None,
        parts: input.parts.as_ref().map(|p| PartData {
            values: p.values.clone(),
            count: p.count,
            by_section: p.by_section,
            pivots: match (&p.joints, &p.pivots) {
                (Some(j), _) => Pivots::PerValue(rows(&j.pivots)),
                (None, Some(v)) => Pivots::PerVertex(rows(v)),
                (None, None) => Pivots::Origin,
            },
            joints: None,
            elements: p.copies.clone(),
        }),
        min_exponent: None,
    };
    let part = MeshPart {
        name: ModelName::WHOLE.mesh(name),
        mesh: MeshSource::Data(Arc::new(mesh)),
        settings: settings.clone(),
        deps,
        form: None,
        stand_in: AssetId::NONE,
        rig: joints.map(|j| mesh::Rig::new(j.parents.clone(), rows(&j.pivots))),
    };
    let (model, assembly) = model_units(
        name,
        &ModelName::WHOLE,
        Geometry {
            mesh: Some(part),
            ..Geometry::default()
        },
        &materials_out,
        (AssetId::NONE, None),
    )?;
    units.extend(model);
    Ok((units, assembly))
}

/// A mesh to cook for a model: its entry name, data, settings and the units its maps read.
struct MeshPart {
    name: String,
    mesh: MeshSource,
    settings: MeshSettings,
    deps: Vec<String>,
    /// The far form of the mesh to cook, for a derived cards or proxy model.
    form: Option<mesh::Form>,
    /// The model's [`ModelHeader::stand_in`].
    stand_in: AssetId,
    /// The skeleton a foliage mesh's rigid parts follow, for its motion.
    rig: Option<mesh::Rig>,
}

/// A subdivision cage to cook for a model: its entry name, cage, section materials and settings.
struct SubdPart {
    name: String,
    cage: CageData,
    materials: Vec<Material>,
    settings: SubdSettings,
}

/// The strands to cook for a model and their entry name.
struct GroomPart {
    name: String,
    groom: GroomData,
}

/// What to cook for a model.
#[derive(Default)]
struct Geometry {
    mesh: Option<MeshPart>,
    subd: Option<SubdPart>,
    groom: Option<GroomPart>,
}

/// The units of the geometry of model `model` of source `asset` and the model unit, with these
/// materials (id and key, mesh sections, cage sections, then the groom's) and skeleton (id and
/// key). With assemblies, also a mesh and a model per repeated unit, and the assembly placing them;
/// the model's mesh then holds the rest.
fn model_units(
    asset: &str,
    model: &ModelName,
    mut geometry: Geometry,
    materials: &[(AssetId, Hash32)],
    skeleton: (AssetId, Option<Hash32>),
) -> Result<(Vec<NewUnit<'static>>, Option<Assembly>)> {
    let model_name = model.entry(asset);
    let mut units = Vec::new();
    let mut found = None;
    // The split reads a checked mesh and compares tangents; other meshes get both when they
    // cook.
    if let Some(part) = &mut geometry.mesh
        && part.settings.assemblies.is_some()
        && let MeshSource::Data(data) = &mut part.mesh
    {
        let data = Arc::make_mut(data);
        mesh::check(data, &part.settings).map_err(|message| Error::Mesh {
            asset: part.name.clone(),
            message,
        })?;
        data.compute_tangents();
    }
    if let Some(part) = &mut geometry.mesh
        && let Some(settings) = &part.settings.assemblies
        && let MeshSource::Data(data) = &part.mesh
        && let Some(split) = assembly::split(data, settings, part.settings.position_step_log2)
    {
        let source_triangles = part.mesh.triangles();
        let mut list = Vec::with_capacity(split.units.len());
        for (i, (mesh, sections)) in split.units.into_iter().enumerate() {
            let unit = model.with(Derived::Unit(i as u32));
            let name = unit.entry(asset);
            let unit_materials: Vec<_> = sections
                .iter()
                .map(|&s| materials[usize::from(s)])
                .collect();
            list.push(assembly::Unit {
                model: name.clone(),
                sections,
                triangles: mesh.triangles() as u32,
            });
            let mut deps: Vec<String> = mesh
                .sections
                .iter()
                .flat_map(|s| s.maps.units())
                .map(str::to_string)
                .collect();
            deps.sort_unstable();
            deps.dedup();
            let unit_mesh = MeshPart {
                name: unit.mesh(asset),
                mesh: MeshSource::Data(Arc::new(mesh)),
                settings: part.settings.clone(),
                deps,
                form: None,
                stand_in: AssetId::NONE,
                rig: None,
            };
            units.extend(geometry_units(
                name,
                Geometry {
                    mesh: Some(unit_mesh),
                    ..Geometry::default()
                },
                &unit_materials,
                (AssetId::NONE, None),
            ));
        }
        part.mesh = MeshSource::Data(Arc::new(split.remainder));
        found = Some(Assembly {
            model: model_name.clone(),
            units: list,
            placements: split.placements,
            source_triangles,
            kept_triangles: part.mesh.triangles(),
        });
    }
    if let Some(part) = &mut geometry.mesh
        && part
            .settings
            .foliage
            .as_ref()
            .is_some_and(crate::FoliageSettings::far)
        && !part.mesh.sections().is_empty()
    {
        // The far forms' sections are the mesh's, then their cards', which show the leaves', or
        // with no leaves the first section's.
        let sections = part.mesh.sections().len();
        let leaf = part
            .mesh
            .sections()
            .iter()
            .position(|s| mesh::foliage(s.flags))
            .unwrap_or(0);
        let mut far_materials = materials[..sections].to_vec();
        far_materials.push(materials[leaf]);
        for (derived, form, skeleton) in [
            (Derived::Cards, mesh::Form::Cards, skeleton),
            (Derived::Proxy, mesh::Form::Proxy, (AssetId::NONE, None)),
        ] {
            let far = model.with(derived);
            let far_mesh = MeshPart {
                name: far.mesh(asset),
                mesh: part.mesh.clone(),
                settings: part.settings.clone(),
                deps: part.deps.clone(),
                form: Some(form),
                stand_in: AssetId::NONE,
                rig: part.rig.clone(),
            };
            units.extend(geometry_units(
                far.entry(asset),
                Geometry {
                    mesh: Some(far_mesh),
                    ..Geometry::default()
                },
                &far_materials,
                skeleton,
            ));
        }
        part.stand_in = AssetId::from_name(&model.with(Derived::Cards).entry(asset));
    }
    units.extend(geometry_units(model_name, geometry, materials, skeleton));
    Ok((units, found))
}

/// The units of a model's geometry and the model unit, with these materials (id and key, mesh
/// sections, cage sections, then the groom's) and skeleton (id and key).
fn geometry_units(
    model_name: String,
    Geometry { mesh, subd, groom }: Geometry,
    materials: &[(AssetId, Hash32)],
    skeleton: (AssetId, Option<Hash32>),
) -> Vec<NewUnit<'static>> {
    let mut units = Vec::new();
    let mut model_key = Key::new(Class::Model, &model_name);
    let mut stand_in = AssetId::NONE;
    if let Some(m) = mesh {
        stand_in = m.stand_in;
        let stood_in = stand_in != AssetId::NONE;
        model_key = model_key.bytes(bytemuck::bytes_of(&stand_in));
        let mut key = Key::new(Class::Mesh, &m.name)
            .debug(&m.settings)
            .debug(&(&m.form, stood_in))
            .hash(m.mesh.hash());
        if let Some(r) = &m.rig {
            key = key
                .bytes(bytemuck::cast_slice(&r.parents))
                .bytes(bytemuck::cast_slice(&r.pivots));
        }
        let key = key.finish();
        model_key = model_key.hash(key);
        let (triangles, vertices) = (m.mesh.triangles(), m.mesh.vertices());
        units.push(NewUnit {
            name: m.name,
            class: Class::Mesh as u16,
            key,
            working_set: mesh_working_set(m.mesh.sections(), triangles, vertices, &m.settings),
            triangles,
            work: Work::Mesh(
                MeshIn::Source(m.mesh),
                m.settings,
                HashMap::new(),
                m.form,
                stood_in,
                m.rig,
                None,
            ),
            deps: m.deps,
            content: None,
        });
    }
    if let Some(c) = subd {
        let mut key = Key::new(Class::Subd, &c.name)
            .debug(&c.settings)
            .hash(c.cage.hash());
        for m in &c.materials {
            key = key.bytes(bytemuck::bytes_of(m));
        }
        let key = key.finish();
        model_key = model_key.hash(key);
        units.push(NewUnit::leaf(
            &c.name,
            Class::Subd as u16,
            key,
            c.cage.faces() * SUBD_BYTES_PER_FACE,
            Work::Subd(Arc::new(c.cage), c.materials, c.settings),
        ));
    }
    if let Some(g) = groom {
        let key = g.groom.hash(Key::new(Class::Groom, &g.name)).finish();
        model_key = model_key.hash(key);
        units.push(NewUnit::leaf(
            &g.name,
            Class::Groom as u16,
            key,
            g.groom.size() * GROOM_BYTES_PER_BYTE,
            Work::Groom(Arc::new(g.groom)),
        ));
    }
    if let Some(key) = skeleton.1 {
        model_key = model_key.hash(key);
    }
    for m in materials {
        model_key = model_key.hash(m.1);
    }
    let deps = units.iter().map(|u| u.name.clone()).collect();
    units.push(NewUnit {
        name: model_name,
        class: Class::Model as u16,
        key: model_key.finish(),
        working_set: 0,
        triangles: 0,
        work: Work::Model(
            materials.iter().map(|m| m.0).collect(),
            skeleton.0,
            stand_in,
        ),
        deps,
        content: None,
    });
    units
}

/// A cage, its materials and a model from a library caller's cage.
fn subd_units(
    name: &str,
    cage: &CageInput,
    materials: &[Material],
    settings: &SubdSettings,
) -> Result<Vec<NewUnit<'static>>> {
    subd::check(cage, materials.len()).map_err(|message| Error::Mesh {
        asset: name.into(),
        message,
    })?;
    let mut units = Vec::new();
    let mut ids = Vec::new();
    for (i, m) in materials.iter().enumerate() {
        let unit = material_unit(MaterialName::index(i as u32).entry(name), m);
        ids.push((AssetId::from_name(&unit.name), unit.key));
        units.push(unit);
    }
    let part = SubdPart {
        name: ModelName::WHOLE.subd(name),
        cage: CageData {
            cage: cage.clone(),
            skin: None,
            frames: Vec::new(),
        },
        materials: materials.to_vec(),
        settings: settings.clone(),
    };
    units.extend(geometry_units(
        name.into(),
        Geometry {
            subd: Some(part),
            ..Geometry::default()
        },
        &ids,
        (AssetId::NONE, None),
    ));
    Ok(units)
}

/// Mip 0 of opacity texture `unit` (cook key `key`) under `cutoff`, from `cache` when held.
fn opacity_map(
    archives: &HashMap<String, Arc<Archive>>,
    unit: &str,
    key: Hash32,
    cutoff: f32,
    at: MapRead,
    cache: &Decoded<OpacityMap>,
) -> Result<Arc<OpacityMap>> {
    cache.get((key, cutoff.to_bits()), || {
        let mip0 = texture_mips(&archives[unit], AssetId::from_name(unit), false, at, 1)?.remove(0);
        if mip0.w > u32::from(u16::MAX) {
            return Err(Error::Texture {
                asset: unit.to_string(),
                message: format!("opacity texture {} texels wide, over 65535", mip0.w),
            });
        }
        Ok(OpacityMap {
            w: mip0.w,
            h: mip0.h,
            passes: Arc::new(Passes::new(&mip0, cutoff)),
            texels: mip0.texels,
        })
    })
}

/// Mip 0 of normal map `unit` (cook key `key`), from `cache` when held.
fn normal_map(
    archives: &HashMap<String, Arc<Archive>>,
    unit: &str,
    key: Hash32,
    at: MapRead,
    cache: &Decoded<NormalMap>,
) -> Result<Arc<NormalMap>> {
    cache.get((key, 0), || {
        let mips = texture_mips(&archives[unit], AssetId::from_name(unit), false, at, 2)?;
        let [x, y]: [Raster; 2] = mips
            .try_into()
            .unwrap_or_else(|_| panic!("a mip of {unit} has two channels"));
        Ok(NormalMap {
            w: x.w,
            h: x.h,
            texels: [x.texels, y.texels],
        })
    })
}

/// Maps [`decode_maps`] decoded for [`section_maps`], held for it by cook key: a cache keeps
/// no map over its limit, and other jobs' maps can push one out.
#[derive(Default)]
struct Prefetched {
    /// By key and cutoff bits.
    opacity: HashMap<(Hash32, u32), Arc<OpacityMap>>,
    normals: HashMap<Hash32, Arc<NormalMap>>,
    emission: HashMap<Hash32, Arc<EmissionMap>>,
}

/// Decodes, through the caches, the lone textures [`section_maps`] reads for `sections`.
/// Tile sets wait for the mesh: its uvs pick their tiles.
fn decode_maps(
    sections: &[SectionData],
    archives: &HashMap<String, Arc<Archive>>,
    normals: bool,
    shared: &Shared,
) -> Result<Prefetched> {
    let _z = crate::profile::zone!("mesh.decode_maps");
    let mut held = Prefetched::default();
    for s in sections {
        if let OpacitySpec::Texture {
            texture,
            cutoff,
            read,
            ..
        } = &s.maps.opacity
            && texture.tiles.is_empty()
            && let Entry::Vacant(v) = held.opacity.entry((texture.key, cutoff.to_bits()))
        {
            v.insert(opacity_map(
                archives,
                &texture.unit,
                texture.key,
                *cutoff,
                *read,
                &shared.opacity,
            )?);
        }
        if let NormalSpec::Texture { texture, read, .. } = &s.maps.normal
            && normals
            && texture.tiles.is_empty()
            && let Entry::Vacant(v) = held.normals.entry(texture.key)
        {
            v.insert(normal_map(
                archives,
                &texture.unit,
                texture.key,
                *read,
                &shared.normals,
            )?);
        }
        if let Some(e) = &s.maps.emission
            && e.texture.tiles.is_empty()
            && let Entry::Vacant(v) = held.emission.entry(e.texture.key)
        {
            let unit = &e.texture.unit;
            v.insert(emission_map_cached(
                archives,
                unit,
                e.texture.key,
                &shared.emission,
            )?);
        }
    }
    Ok(held)
}

/// The [`emission_map`] of emission texture `unit` (cook key `key`), from `cache` when held.
fn emission_map_cached(
    archives: &HashMap<String, Arc<Archive>>,
    unit: &str,
    key: Hash32,
    cache: &Decoded<EmissionMap>,
) -> Result<Arc<EmissionMap>> {
    cache.get((key, 0), || {
        emission_map(&archives[unit], AssetId::from_name(unit))
    })
}

/// The cooked maps a mesh's sections read, from `held` or the archives holding their texture
/// units.
fn section_maps(
    m: &MeshData,
    archives: &HashMap<String, Arc<Archive>>,
    normals: bool,
    shared: &Shared,
    held: &Prefetched,
) -> Result<Vec<SectionMaps>> {
    let _z = crate::profile::zone!("mesh.maps");
    let read = |unit: &str, all: bool, read, channels| {
        texture_mips(
            &archives[unit],
            AssetId::from_name(unit),
            all,
            read,
            channels,
        )
    };
    // Sections reading one texture share its texels: a tile set's mips can run to gigabytes.
    let mut heights: HashMap<Hash32, Vec<Raster>> = HashMap::new();
    let mut out = Vec::with_capacity(m.sections.len());
    for s in &m.sections {
        let uvs = |set: usize| {
            let corners = m.indices[s.indices].iter();
            corners.map(move |&i| m.uvs[set][i as usize])
        };
        let opacity = match &s.maps.opacity {
            OpacitySpec::None => None,
            OpacitySpec::Constant(pass) => Some(Opacity::Constant(*pass)),
            OpacitySpec::Unknown => Some(Opacity::Unknown),
            OpacitySpec::Texture {
                texture,
                cutoff,
                read: at,
                uv_set,
            } => {
                let texture_read = |unit: &str, key: Hash32, at: MapRead| {
                    let map = match held.opacity.get(&(key, cutoff.to_bits())) {
                        Some(map) => Arc::clone(map),
                        None => opacity_map(archives, unit, key, *cutoff, at, &shared.opacity)?,
                    };
                    Ok(OpacityRead {
                        mip0: Raster {
                            w: map.w,
                            h: map.h,
                            texels: Arc::clone(&map.texels),
                            wrap: at.wrap,
                            uv: at.uv,
                            outside: at.outside[0],
                        },
                        passes: Arc::clone(&map.passes),
                    })
                };
                let missing = |outside: [f32; 4]| OpacityRead::solid(outside[0], *cutoff);
                Some(Opacity::Texture {
                    map: read_map(texture, *at, uvs(*uv_set), texture_read, missing)?,
                    cutoff: *cutoff,
                    uv_set: *uv_set,
                })
            }
        };
        let mut height = |d: &DisplacementSpec| -> Result<Displacement> {
            Ok(Displacement {
                scale: d.scale,
                offset: d.offset,
                min: d.min,
                max: d.max,
                map: match &d.texture {
                    Some(t) => Some(read_map(
                        &t.texture,
                        t.read,
                        uvs(t.uv_set),
                        |unit, key, at| {
                            let mips = match heights.entry(key) {
                                Entry::Occupied(e) => e.into_mut(),
                                Entry::Vacant(e) => e.insert(read(unit, true, at, 1)?),
                            };
                            let mip = |m: &Raster| Raster {
                                texels: Arc::clone(&m.texels),
                                wrap: at.wrap,
                                uv: at.uv,
                                outside: at.outside[0],
                                ..*m
                            };
                            Ok(mips.iter().map(mip).collect())
                        },
                        |outside| vec![Raster::solid(outside[0])],
                    )?),
                    None => None,
                },
                uv_set: d.texture.as_ref().map_or_default(|t| t.uv_set),
            })
        };
        let displacement = s.maps.displacement.as_ref().map(&mut height).transpose()?;
        let [u, v] = &s.maps.tangent_displacement;
        let tangent_displacement = [
            u.as_ref().map(&mut height).transpose()?,
            v.as_ref().map(&mut height).transpose()?,
        ];
        let normal = match &s.maps.normal {
            NormalSpec::Texture {
                texture,
                read: at,
                uv_set,
                ..
            } if normals => {
                let pair = |unit: &str, key, at: MapRead| {
                    let map = match held.normals.get(&key) {
                        Some(map) => Arc::clone(map),
                        None => normal_map(archives, unit, key, at, &shared.normals)?,
                    };
                    Ok([0, 1].map(|c| Raster {
                        w: map.w,
                        h: map.h,
                        texels: Arc::clone(&map.texels[c]),
                        wrap: at.wrap,
                        uv: at.uv,
                        outside: at.outside[c],
                    }))
                };
                let missing = |o: [f32; 4]| [Raster::solid(o[0]), Raster::solid(o[1])];
                Some(read_map(texture, *at, uvs(*uv_set), pair, missing)?)
            }
            _ => None,
        };
        let emission = match &s.maps.emission {
            None => None,
            Some(e) => {
                // A set's tiles share their primaries, which its slot's values are in too.
                let unit = e.texture.units().next().expect("a texture has a unit");
                let y = luminance_weights(&archives[unit], AssetId::from_name(unit))?;
                let luminance = |[r, g, b, _]: [f32; 4]| y.x * r + y.y * g + y.z * b;
                let tile = |unit: &str, key: Hash32, at: MapRead| {
                    let map = match held.emission.get(&key) {
                        Some(map) => Arc::clone(map),
                        None => emission_map_cached(archives, unit, key, &shared.emission)?,
                    };
                    Ok(Raster {
                        w: map.w,
                        h: map.h,
                        texels: Arc::clone(&map.texels),
                        wrap: at.wrap,
                        uv: at.uv,
                        outside: luminance(at.outside),
                    })
                };
                let missing = |outside| Raster::solid(luminance(outside));
                Some(Emission {
                    map: read_map(&e.texture, e.read, uvs(e.uv_set), tile, missing)?,
                    uv_set: e.uv_set,
                })
            }
        };
        out.push(SectionMaps {
            opacity,
            displacement,
            tangent_displacement,
            normal,
            emission,
        });
    }
    Ok(out)
}

/// `t` under `at` as a map of what `texture` makes of each of its textures. Tiles read clamped in
/// their own squares, and `missing` makes what reads where a set has none from the slot's values.
/// Of a set, it holds the tiles a mesh with vertex uvs `uvs` can reach.
fn read_map<T>(
    t: &MapTexture,
    at: MapRead,
    uvs: impl Iterator<Item = [f32; 2]>,
    mut texture: impl FnMut(&str, Hash32, MapRead) -> Result<T>,
    missing: impl FnOnce([f32; 4]) -> T,
) -> Result<Map<T>> {
    if t.tiles.is_empty() {
        return Ok(Map::Image(texture(&t.unit, t.key, at)?));
    }
    let tile = MapRead {
        wrap: [Wrap::Clamp; 2],
        uv: [0.0; 6],
        ..at
    };
    let reach = Reach::new(at.uv, uvs);
    let tiles = t
        .tiles
        .iter()
        .filter(|(cell, ..)| reach.holds(*cell))
        .map(|([column, row], unit, key)| Ok(((*row, *column), texture(unit, *key, tile)?)));
    Ok(Map::Tiles(Tiles {
        uv: at.uv,
        tiles: tiles.collect::<Result<_>>()?,
        missing: missing(at.outside),
    }))
}

/// The blobs of a cooked texture and its parsed blob 0.
fn texture_head(arc: &Archive, id: AssetId) -> Result<(&[orr_pack::Blob], TextureInfo)> {
    let e = arc.expect(id, Class::Texture as u16, orr_pack::texture::SCHEMA)?;
    let blobs = arc.blobs(e);
    let mut head = vec![0; blobs[0].raw_len as usize];
    arc.read(&blobs[0], &mut head)?;
    Ok((blobs, TextureInfo::parse(&head)?))
}

/// Luminance per channel in a cooked texture's primaries.
fn luminance_weights(arc: &Archive, id: AssetId) -> Result<Vec3> {
    header_luminance(&texture_head(arc, id)?.1.header)
}

/// Luminance per channel in the primaries of texture header `h`.
fn header_luminance(h: &orr_pack::texture::TextureHeader) -> Result<Vec3> {
    let primaries = h.color_primaries().ok_or(orr_pack::Error::Malformed(
        "emission texture without primaries",
    ))?;
    Ok(primaries.rgb().luminance_weights().as_vec3())
}

/// The luminance, in the texture's primaries, of the first mip of a cooked emission texture
/// no larger than [`EmissionMap::SIDE_MAX`] a side, or of its last.
fn emission_map(arc: &Archive, id: AssetId) -> Result<EmissionMap> {
    let (blobs, info) = texture_head(arc, id)?;
    let h = info.header;
    let mip = (0..u32::from(h.mip_count))
        .find(|&m| h.mip_size(m).into_iter().max() <= Some(EmissionMap::SIDE_MAX))
        .unwrap_or_else(|| u32::from(h.mip_count) - 1);
    let b = h.mip_blob(mip);
    let mut blob = vec![0; blobs[b].raw_len as usize];
    arc.read(&blobs[b], &mut blob)?;
    let bytes = info.mip_texels(&blob, mip, 0)?;
    let [w, hh] = h.mip_size(mip);
    let srgb = h.vk_format == orr_pack::texture::vk::BC7_SRGB;
    let planes = mip_planes(h.vk_format, w, hh, &bytes, 3)?;
    let y = header_luminance(&h)?;
    // BC7 decodes to its 8-bit codes over 255.
    let linear = |c: f32| {
        if srgb {
            orr_color::srgb8_decode((c * 255.0).round() as u8)
        } else {
            c
        }
    };
    let [r, g, b] = [&planes[0], &planes[1], &planes[2]];
    let texels = Vec::from_fn(r.len(), |i| {
        y.x * linear(r[i]) + y.y * linear(g[i]) + y.z * linear(b[i])
    });
    Ok(EmissionMap {
        w,
        h: hh,
        texels: Arc::new(texels),
    })
}

/// The first `channels` channels of a cooked mip, one plane each, as the texture reads them.
fn mip_planes(format: u32, w: u32, h: u32, bytes: &[u8], channels: usize) -> Result<Vec<Vec<f32>>> {
    use orr_pack::texture::vk;
    let unread = |_| orr_pack::Error::Malformed("texture format the mesh cook reads");
    let pairs = || bytes.as_chunks::<2>().0.iter().copied();
    let red = |r: Vec<f32>| {
        let n = r.len();
        let mut planes = vec![r];
        planes.extend([0.0, 0.0, 1.0].map(|v| vec![v; n]));
        planes.truncate(channels);
        planes
    };
    let planes: Vec<Vec<f32>> = match format {
        vk::R16_UNORM => red(pairs()
            .map(|b| f32::from(u16::from_le_bytes(b)) / 65535.0)
            .collect()),
        vk::R16_SNORM => red(pairs()
            .map(|b| (f32::from(i16::from_le_bytes(b)) / 32767.0).max(-1.0))
            .collect()),
        vk::R32_SFLOAT => red(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()),
        f if channels == 1 => {
            vec![texture::decode_channel(f, w, h, bytes, 0).map_err(unread)?]
        }
        f => {
            let px = texture::decode_blocks(f, w, h, bytes).map_err(unread)?.px;
            Vec::from_fn(channels, |c| px.iter().map(|p| p[c]).collect())
        }
    };
    Ok(planes)
}

/// Mip 0, or every mip with `all`, of a cooked texture: per mip, its first `channels`
/// channels as rasters.
fn texture_mips(
    arc: &Archive,
    id: AssetId,
    all: bool,
    read: MapRead,
    channels: usize,
) -> Result<Vec<Raster>> {
    let (blobs, info) = texture_head(arc, id)?;
    let h = info.header;
    let mips = if all { u32::from(h.mip_count) } else { 1 };
    let mut out = Vec::with_capacity(mips as usize);
    let mut blob = (usize::MAX, Vec::new());
    for mip in 0..mips {
        let b = h.mip_blob(mip);
        if blob.0 != b {
            blob = (b, vec![0; blobs[b].raw_len as usize]);
            arc.read(&blobs[b], &mut blob.1)?;
        }
        let bytes = info.mip_texels(&blob.1, mip, 0)?;
        let [w, hh] = h.mip_size(mip);
        let planes = mip_planes(h.vk_format, w, hh, &bytes, channels)?;
        for (c, texels) in planes.into_iter().enumerate() {
            out.push(Raster {
                w,
                h: hh,
                texels: Arc::new(texels),
                wrap: read.wrap,
                uv: read.uv,
                outside: read.outside[c],
            });
        }
    }
    Ok(out)
}

/// The estimated peak bytes of a mesh cook besides its maps.
fn mesh_working_set(
    sections: &[SectionData],
    triangles: u64,
    vertices: u64,
    settings: &MeshSettings,
) -> u64 {
    match settings.lod {
        mesh::LodMode::Dag => {
            let subsurface = sections.iter().any(|s| s.subsurface);
            triangles * DAG_BYTES_PER_TRIANGLE
                + vertices * DAG_BYTES_PER_VERTEX
                + u64::from(subsurface) * triangles * SUBSURFACE_BYTES_PER_TRIANGLE
        }
        mesh::LodMode::Discrete { .. } => triangles * MESH_BYTES_PER_TRIANGLE,
    }
}

/// What a mesh cook holds of the maps its sections read ([`section_maps`]).
struct MapBytes {
    /// The decoded maps, each texture once per use ([`MapUse`]).
    held: u64,
    /// The opacity micromaps bake from and the entries they keep: two bytes per mip 0 texel,
    /// per section that bakes them.
    micromaps: u64,
    /// The most texel channels one texture use decodes.
    decode_channels: u64,
}

/// A use of a texture, which holds one decoded map of it.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
enum MapUse {
    /// Mip 0 under the cutoff of these bits, and its [`Passes`].
    Opacity(u32),
    /// Mip 0, two channels; only while the tangent check runs.
    Normal,
    /// Every mip, one channel.
    Height,
    /// The luminance of the mip at most [`EmissionMap::SIDE_MAX`] a side, decoded from three
    /// channels.
    Emission,
}

/// [`MapBytes`] of these sections, with `header` giving a texture unit's header.
fn map_bytes(
    sections: &[SectionData],
    settings: &MeshSettings,
    header: impl Fn(&str) -> orr_pack::texture::TextureHeader,
) -> MapBytes {
    let mut seen = HashSet::new();
    let mut out = MapBytes {
        held: 0,
        micromaps: 0,
        decode_channels: 0,
    };
    let mut add = |texture: &MapTexture, use_: MapUse, out: &mut MapBytes| {
        for unit in texture.units() {
            if !seen.insert((unit.to_owned(), use_)) {
                continue;
            }
            let h = header(unit);
            let texels = |mip: u32| {
                let [w, h] = h.mip_size(mip);
                u64::from(w) * u64::from(h)
            };
            let (held, decoded) = match use_ {
                MapUse::Opacity(_) => {
                    let [w, hh] = h.mip_size(0);
                    out.held += Passes::bytes_of(w, hh);
                    (texels(0), texels(0))
                }
                MapUse::Normal => (2 * texels(0), 2 * texels(0)),
                MapUse::Height => {
                    let all = (0..u32::from(h.mip_count)).map(texels).sum();
                    (all, all)
                }
                MapUse::Emission => {
                    let mip = (0..u32::from(h.mip_count))
                        .find(|&m| h.mip_size(m).into_iter().max() <= Some(EmissionMap::SIDE_MAX))
                        .unwrap_or_else(|| u32::from(h.mip_count) - 1);
                    (texels(mip), 3 * texels(mip))
                }
            };
            out.held += held * MAP_BYTES_PER_CHANNEL;
            out.decode_channels = out.decode_channels.max(decoded);
        }
    };
    for s in sections {
        let m = &s.maps;
        if let OpacitySpec::Texture {
            texture, cutoff, ..
        } = &m.opacity
        {
            add(texture, MapUse::Opacity(cutoff.to_bits()), &mut out);
            let sizes: Vec<_> = texture.units().map(|u| header(u).mip_size(0)).collect();
            out.micromaps += s.micromap_bytes(settings, &sizes);
        }
        if settings.tangent_error_max.is_some()
            && let NormalSpec::Texture { texture, .. } = &m.normal
        {
            add(texture, MapUse::Normal, &mut out);
        }
        let heights = m
            .displacement
            .iter()
            .chain(m.tangent_displacement.iter().flatten());
        for d in heights {
            if let Some(t) = &d.texture {
                add(&t.texture, MapUse::Height, &mut out);
            }
        }
        if let Some(e) = &m.emission {
            add(&e.texture, MapUse::Emission, &mut out);
        }
    }
    out
}

/// Adds cooked mesh `m` as entry `name` of key `key`, and the card sets it names, keyed as
/// `storage` stores them.
pub(crate) fn add_mesh(
    w: &mut ArchiveWriter,
    name: &str,
    key: Hash32,
    m: &mesh::CookedMesh,
    storage: key::Storage,
) -> Result<()> {
    let info = m.info.to_bytes();
    w.add_streamed(name, Class::Mesh as u16, orr_pack::mesh::SCHEMA, key, |e| {
        e.push(&mount(&info))?;
        m.pages.iter().try_for_each(|p| e.push_encoded(p))?;
        for (i, p) in m.node_pages.iter().enumerate() {
            e.push(&BlobIn {
                mount: i == 0,
                ..BlobIn::new(p)
            })?;
        }
        Ok::<_, orr_pack::Error>(())
    })?;
    // Card sets are content-addressed, so the meshes of one archive naming one share its entry.
    for s in &m.card_sets {
        if !w.contains(&s.name) {
            let schema = orr_pack::cards::SCHEMA;
            let key = storage.named(Class::Cards, &s.name);
            w.add(&s.name, Class::Cards as u16, schema, key, &[mount(&s.blob)])?;
        }
    }
    Ok(())
}

/// Cooks one unit into a one-unit archive: in the cache when there is one, else in `spill`
/// when given, else in memory. With a `gdeflate` codec, its payload blobs are GDeflate pages.
fn cook_unit(
    shared: &Shared,
    name: &str,
    class: u16,
    key: Hash32,
    gdeflate: Option<Arc<dyn GDeflate>>,
    spill: Option<&Path>,
    work: Work<'_>,
) -> Result<(From, Detail)> {
    let mut detail = Detail::default();
    let scratch = match (&shared.cache, spill) {
        (None, Some(dir)) => {
            std::fs::create_dir_all(dir).map_err(|source| Error::Write {
                path: dir.to_owned(),
                source,
            })?;
            Some(dir.join(key::hex(key)))
        }
        _ => None,
    };
    let path = shared
        .cache
        .as_ref()
        .map(|c| c.path(key))
        .or_else(|| scratch.clone());
    let storage = key::Storage {
        zstd_level: shared.zstd_level,
        gdeflate: gdeflate.as_ref().map(|_| shared.gdeflate_level),
    };
    let mut w = ArchiveWriter::create(path.clone().map_or(Target::Memory, Target::File))?;
    w.set_zstd_level(shared.zstd_level);
    w.set_gdeflate(gdeflate);
    w.set_filter_simd(crate::simd::level());
    match work {
        Work::Blobs { schema, blobs } => {
            let blobs: Vec<BlobIn> = blobs
                .iter()
                .map(|(b, stored)| match stored {
                    Stored::Mount => mount(b),
                    Stored::Payload => BlobIn::new(b),
                    Stored::CpuPayload => BlobIn {
                        cpu: true,
                        ..BlobIn::new(b)
                    },
                })
                .collect();
            w.add(name, class, schema, key, &blobs)?;
        }
        Work::Mesh(source, settings, archives, form, stood_in, rig, family) => {
            // The tangent check reads normal maps, and every section reading one has
            // tangents once they are computed.
            let normals = settings.tangent_error_max.is_some();
            let sections = source.sections().to_vec();
            let job = crate::job::current();
            let (prepared, decoded) = std::thread::scope(|s| {
                let decode = s.spawn(|| {
                    crate::profile::name_thread("cook maps");
                    let _job = crate::job::enter(job);
                    decode_maps(&sections, &archives, normals, shared)
                });
                let prepared = source.prepared(name, &settings, &shared.memo);
                (prepared, decode.join().unwrap_or_else(|p| resume_unwind(p)))
            });
            let prepared = prepared?;
            let held = decoded?;
            let uv_warnings = prepared.warnings.clone();
            let maps = section_maps(&prepared.mesh, &archives, normals, shared, &held)?;
            drop((held, archives));
            let gdeflate = w.gdeflate();
            let compress = mesh::Compress {
                zstd_level: w.zstd_level(),
                gdeflate: gdeflate.as_deref(),
            };
            let mut cooked = mesh::cook(
                name,
                prepared,
                &settings,
                maps,
                form,
                stood_in,
                rig.as_ref(),
                family.as_ref().map(|(solve, i)| (&**solve, *i)),
                compress,
            )?;
            detail.warnings = std::mem::take(&mut cooked.warnings);
            detail.warnings.extend(uv_warnings);
            detail.tangents = cooked.tangents;
            let _z = crate::profile::zone!("archive.add");
            add_mesh(&mut w, name, key, &cooked, storage)?;
            // Shapes of the same geometry are one entry.
            for s in &cooked.shapes {
                if !w.contains(&s.name) {
                    let key = storage.named(Class::Mesh, &s.name);
                    add_mesh(&mut w, &s.name, key, &s.mesh, storage)?;
                }
            }
        }
        Work::Texture(job, images) => {
            let built = job.run(&images, &shared.images)?;
            drop(images);
            detail
                .warnings
                .extend(texture::extent_warning(name, &built));
            texture::add(&mut w, name, key, &built)?;
        }
        Work::Neural(set, images) => {
            let built = set.run(&images, &shared.images)?;
            drop(images);
            neural::add(&mut w, name, key, &built)?;
            detail.neural = Some(built.report);
        }
        Work::Environment(image, color, images, settings) => {
            let built = {
                let bytes = images[image].bytes()?;
                texture::cook_file_as(name, &bytes, &settings, color, shared.quality)?
            };
            drop(images);
            if built.clips {
                detail.warnings.push(texture::gamut_warning(name));
            }
            detail
                .warnings
                .extend(texture::extent_warning(name, &built));
            texture::add(&mut w, name, key, &built)?;
        }
        Work::TextureFile(path, hash, settings) => {
            let bytes = state::read_checked(&path, hash)?;
            let built = texture::cook_file(name, &bytes, &settings, shared.quality)?;
            if built.clips {
                detail.warnings.push(texture::gamut_warning(name));
            }
            detail
                .warnings
                .extend(texture::extent_warning(name, &built));
            texture::add(&mut w, name, key, &built)?;
        }
        Work::Subd(data, materials, settings) => {
            let cooked =
                subd::cook(&data, &materials, &settings).map_err(|message| Error::Mesh {
                    asset: name.into(),
                    message,
                })?;
            detail.warnings = cooked.warnings;
            let info = cooked.info.to_bytes();
            let mut blobs = vec![mount(&info)];
            // The mount parses subdivision pages on the CPU.
            blobs.extend(cooked.pages.iter().map(|p| BlobIn {
                cpu: true,
                ..BlobIn::new(p)
            }));
            w.add(name, class, orr_pack::subd::SCHEMA, key, &blobs)?;
        }
        Work::Groom(data) => {
            let cooked = groom::cook(&data).map_err(|message| Error::Mesh {
                asset: name.into(),
                message,
            })?;
            let mut blobs = vec![mount(&cooked.info), BlobIn::new(&cooked.strands)];
            blobs.extend(cooked.simulation.as_ref().map(|s| BlobIn {
                cpu: true,
                ..BlobIn::new(s)
            }));
            w.add(name, class, orr_pack::groom::SCHEMA, key, &blobs)?;
        }
        Work::Splats(field) => {
            let data = (field.load)(&shared.memo)?;
            detail.warnings = splats::cook(&mut w, name, class, key, data)?;
        }
        Work::Model(..) | Work::Same => unreachable!("finished on the coordinator"),
        Work::Instances(src, cell_log2, catalog, _, _, proxies) => {
            instances::cook(
                &mut w, name, &src, cell_log2, &catalog, &proxies, key, storage,
            )?;
        }
        Work::Raster(plan) => {
            let scratch = raster::scratch_dir(shared.cache.as_ref().map(Cache::dir));
            detail.raster = Some(raster::cook(&mut w, name, key, &plan, &scratch)?);
        }
        Work::Volume(plan) => {
            detail.volume = Some(volume::cook(&mut w, name, key, &plan)?);
        }
    }
    let finished = {
        let _z = crate::profile::zone!("archive.finish");
        w.finish()?
    };
    let from = match (finished, path) {
        (Some(bytes), _) => From::Memory(Arc::new(Archive::from_memory(bytes)?)),
        (None, Some(path)) if scratch.is_some() => From::Scratch(path),
        (None, Some(path)) => From::Cache(path),
        (None, None) => unreachable!("a file target has a path"),
    };
    Ok((from, detail))
}
