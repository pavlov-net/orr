//! The device memory of a renderer with an empty scene and two views of it, a raster view and
//! a lit one, against what holds it: a table or a list of the scene's content holds nothing, so
//! its allocation is the smallest the device makes, and every allocation that is larger states
//! what it follows. What only a lit view or a kind of content needs is not there without it.
//! The target holds this test alone: the device's ledger of live allocations by label is then
//! this renderer's.

use orr::lighting::ViewLighting;
use orr::output::ViewOutput;
use orr::scene::{FrameTime, Lens, Projection, RendererDesc, SceneDesc, TextureFilter, ViewDesc};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_gpu::{Format, MemoryKind, TextureDesc, TextureMemory, TextureUsage};
use orr_math::{DVec3, Quat, UVec2, Vec2};
use orr_scene::testing::{assert_clean, device, wait};

/// What an allocation follows when it is not a table or a list of the scene's content.
#[derive(Clone, Copy)]
enum Follows {
    /// The device: its heaps and what every device holds.
    Device,
    /// A numeric table, a record or a ring of roots of a size the code fixes.
    Fixed,
    /// The setting named.
    Setting(&'static str),
    /// The views' extents.
    Extent,
}

use Follows::{Device, Extent, Fixed, Setting};

impl std::fmt::Display for Follows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Device => f.write_str("the device"),
            Fixed => f.write_str("a fixed size"),
            Setting(name) => f.write_str(name),
            Extent => f.write_str("the views' extents"),
        }
    }
}

const WORLD_CACHE: Follows = Setting("SceneLightingSettings::world_cache");
const MESH_PAGES: Follows = Setting("Budgets::mesh_page_pool");

/// Every label whose allocations are not the device's smallest, and what it follows; a label
/// ending in `*` names every label that starts with what comes before it.
const STATED: &[(&str, Follows)] = &[
    ("orr resource heap", Device),
    ("orr raygen records", Device),
    ("orr sampler heap", Device),
    ("orr empty TLAS", Device),
    ("orr empty TLAS scratch", Device),
    ("orr breadcrumbs", Setting("DeviceDesc::diagnostics")),
    ("inline roots", Fixed),
    ("texture streams", Device),
    // The renderer.
    ("CLAS pool bits", MESH_PAGES),
    ("CLAS pool runs", MESH_PAGES),
    ("materials", Fixed),
    ("meshes", Fixed),
    ("bsdf tables", Fixed),
    ("spectral", Fixed),
    ("ltc", Fixed),
    ("ideal_dielectric_energy_complement", Fixed),
    ("ideal_dielectric_avg_energy_complement", Fixed),
    ("ideal_dielectric_reflection_ratio", Fixed),
    ("ideal_metal_energy_complement", Fixed),
    ("ideal_metal_avg_energy_complement", Fixed),
    ("opaque_dielectric_energy_complement", Fixed),
    ("opaque_dielectric_avg_energy_complement", Fixed),
    ("tessellation patterns", Fixed),
    ("tessellation template addresses", Fixed),
    ("fft glare table", Fixed),
    ("glare tables", Fixed),
    ("subsurface table", Fixed),
    ("subsurface color table", Fixed),
    ("histogram", Fixed),
    ("output roots", Fixed),
    ("upload window", Setting("Budgets::upload_block")),
    // The scene and its lighting.
    ("scene root", Fixed),
    ("world cache samples", WORLD_CACHE),
    ("world cache radiance", WORLD_CACHE),
    ("world cache checks", WORLD_CACHE),
    ("walks through glass", WORLD_CACHE),
    ("world cache roots", Fixed),
    ("world cache resolve roots", Fixed),
    ("photon launches", Fixed),
    ("caustic roots", Fixed),
    ("caustic resolve roots", Fixed),
    ("caster roots", Fixed),
    ("light tile roots", Fixed),
    ("directional roots", Fixed),
    ("environment map", Fixed),
    ("environment pyramid", Fixed),
    ("environment partials", Fixed),
    ("environment pyramid roots", Fixed),
    ("environment bake roots", Fixed),
    // The scene's traversal and the cuts it builds.
    ("wanted page buckets", Fixed),
    ("page requests", Setting("Budgets::traversal_requests")),
    ("cut readback", Setting("Budgets::traversal_requests")),
    ("cut args", Fixed),
    ("cut admission buckets", Fixed),
    // The views.
    ("preprocess", Fixed),
    ("view targets", Extent),
    ("view image", Extent),
    ("hzb", Extent),
    ("visible clusters", Extent),
    ("depth", Extent),
    ("motion", Extent),
    ("path pipeline *", Fixed),
    ("hit group handles", Fixed),
    ("hit table", Fixed),
    ("hit table prefix", Fixed),
    ("launched view", Fixed),
    ("launched view paths", Extent),
    ("launched view path records", Extent),
    ("launched view path bounces", Extent),
    ("launched view bounce lists", Extent),
    ("launched update", Fixed),
    ("launched update paths", Extent),
    ("launched update path records", Extent),
    ("layer guides", Extent),
    ("light by tile", Fixed),
    ("light feedback", Extent),
    ("local light samplers", Extent),
    ("overlay front words", Extent),
    ("overlay depth", Extent),
    ("overlay motion", Extent),
    ("overlay weight", Extent),
    ("glare chain", Extent),
    ("blur tile rows", Extent),
    ("blur tiles", Extent),
    ("blur neighbors", Extent),
    ("blur turn rows", Extent),
    ("blur turn tiles", Extent),
    ("blur swept tiles", Extent),
    ("frosted glass roots", Fixed),
    ("froxel roots", Fixed),
    ("froxel trace roots", Fixed),
    ("froxel volumes", Fixed),
    ("media stats", Fixed),
    ("guide roots", Fixed),
    ("layer tile roots", Fixed),
    ("local light sampler roots", Fixed),
    ("media apply roots", Fixed),
    ("overlay front roots", Fixed),
    ("particle lighting", Fixed),
];

/// What the scene's lighting makes only for a lit view: the world cache, with its roots.
const LIT_ONLY: &str = "world cache";

/// What it makes only for content the empty scene lacks: the caustics' grid for a caster, and
/// the light tiles for a sphere or rect light, an emissive list entry or an environment that
/// may radiate.
const CONTENT_ONLY: [&str; 2] = ["caustic grid", "light tiles"];

const PROBE: &str = "smallest allocation";

/// Whether the device holds an allocation whose label starts with `prefix`.
fn holds(prefix: &str) -> bool {
    let ledger = device().memory_breakdown();
    ledger.labels.iter().any(|l| l.label.starts_with(prefix))
}

/// Bytes of the smallest allocation of `kind`, by making one, or 256 B for a device that makes
/// them to the byte.
fn smallest(kind: MemoryKind) -> u64 {
    let _probe = device().gpu_malloc::<u8>(kind, 1, PROBE).unwrap();
    let ledger = device().memory_breakdown();
    let held = ledger
        .labels
        .iter()
        .find(|l| &*l.label == PROBE && l.kind == kind);
    held.expect("the probe is live").bytes.max(256)
}

fn view(scene: orr::scene::SceneId, history: orr::scene::ViewHistoryId) -> ViewDesc {
    ViewDesc {
        scene,
        history,
        position: DVec3::ZERO,
        rotation: Quat::IDENTITY,
        projection: Projection {
            fov_y: 1.0,
            near: 0.1,
        },
        lens: Lens::default(),
        render_extent: UVec2::new(640, 360),
        output_extent: UVec2::new(640, 360),
        jitter: Vec2::ZERO,
        camera_cut: false,
        mip_bias: 0.0,
        texture_filter: TextureFilter::Hardware,
        sample_index: 0,
        seed: 0,
    }
}

/// Three frames of an empty scene through a raster view, then three through a lit one, leave
/// nothing in device memory but what [`STATED`] names and, for every table and list the scene
/// has nothing to put in, one allocation of the device's smallest size. A table or a list
/// sized before the scene holds anything for it fails here by its label. The raster view's
/// frames leave no world cache, and neither view's leave a caustic grid or light tiles.
#[test]
fn an_empty_scene_holds_no_memory_for_content() {
    let kinds = MemoryKind::ALL;
    let granules = kinds.map(smallest);
    let desc = RendererDesc::default();
    let mut r = Renderer::new(device(), desc).unwrap();
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let raster = r.create_raster_view_history().unwrap();
    let lit = r.create_view_history().unwrap();
    r.wait_paths().unwrap();
    let image = device()
        .create_texture(
            &TextureDesc::d2(
                Format::Rgba16Float,
                640,
                360,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ),
            TextureMemory::Dedicated,
            "view image",
        )
        .unwrap();
    let list = [scene];
    let mut last = None;
    for i in 0..6 {
        let mut f = r
            .begin_frame(FrameDesc {
                time: FrameTime::default(),
                scenes: &list,
                display: None,
            })
            .unwrap();
        f.update_scenes(&mut |_| {}).unwrap();
        if i < 3 {
            f.raster_view(&view(scene, raster)).unwrap();
        } else {
            let v = view(scene, lit);
            f.render_view(
                &LitView {
                    scene,
                    history: lit,
                    position: v.position,
                    rotation: v.rotation,
                    projection: v.projection,
                    lens: v.lens,
                    camera_cut: false,
                    not_rendering_scene: false,
                    screenshot: None,
                    texture_filter: v.texture_filter,
                    target: ViewTarget::Texture(&image),
                },
                &ViewLighting::default(),
                &ViewOutput::default(),
                &mut ViewHooks::default(),
            )
            .unwrap();
        }
        let end = f.end().unwrap();
        if i == 2 {
            wait(end);
            assert!(!holds(LIT_ONLY), "a world cache with no lit view");
        }
        last = Some(end);
    }
    wait(last.unwrap());
    assert!(holds(LIT_ONLY), "no world cache under a lit view");
    for label in CONTENT_ONLY {
        assert!(!holds(label), "{label} in an empty scene");
    }

    let ledger = device().memory_breakdown();
    // What the empty scene holds and why, and what it holds with no reason stated.
    let (mut held, mut wrong) = (Vec::new(), Vec::new());
    for l in ledger.labels.iter().filter(|l| &*l.label != PROBE) {
        let kind = kinds.iter().position(|&k| k == l.kind);
        let granule = kind.map(|k| granules[k]);
        let empty = granule.is_some_and(|g| l.bytes <= l.allocations * g);
        let stated = STATED.iter().find(|(label, _)| {
            label
                .strip_suffix('*')
                .map_or(*label == &*l.label, |prefix| l.label.starts_with(prefix))
        });
        match stated {
            _ if empty => {}
            Some((label, follows)) => held.push(format!("{:>12} B  {label}: {follows}", l.bytes)),
            None => wrong.push(format!(
                "{:?} {:?}: {} B in {} allocations, with no content and nothing stated",
                l.kind, l.label, l.bytes, l.allocations
            )),
        }
    }
    assert!(
        wrong.is_empty(),
        "{}\nbeside what is stated:\n{}",
        wrong.join("\n"),
        held.join("\n")
    );
    assert_clean();
}
