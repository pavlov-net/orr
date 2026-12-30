//! A mountain coast from space: New Zealand's terrain over the planet, from its open LiDAR
//! elevation and satellite imagery, and the ocean beside it over GEBCO's sea floor, under the sky
//! and its clouds. What a view needs of them is downloaded into [`map_store`](orr_examples::map_store).
//!
//! `--view NAME` picks a [`VIEWS`] entry, which `--eye LATITUDE,LONGITUDE,KILOMETERS`, `--target
//! LATITUDE,LONGITUDE`, `--fov DEGREES` and `--sun ELEVATION,AZIMUTH` change. `--ev EV100` sets the
//! exposure, `--texels N` asks for N normal texels across every pixel, `--extent WxH` sizes the
//! image, `--cover N`, `--ice N`, `--convection N` and `--seed N` change the clouds, `--clear`
//! leaves them out, and `--reference` renders without real-time approximations. In a window WASD, Q
//! and E fly, shift flies faster and dragging with the right mouse button looks around; the terrain
//! stays as fine as the first view needed, and `--still` holds that view and averages it.
//!
//! `--region DIR` shows a [`region`] instead, from data already on disk: its ground, its scenes,
//! what moves through it and its own views and flight. Its ground is cooked once, with all of its
//! detail. A pack it names by a URL stays on its server, which has to serve ranges, and a run
//! fetches what it reads of it. There `--eye` and `--target` take meters
//! east and north on its map and above the sea, and `--grade FILE` grades a still view.
//!
//! `--shot NAME` shows one of the [`shots`](orr_examples::shots) in `examples/shots`: its region, in
//! the directory of regions that `ORR_REGIONS` names or by `--region`, with its flight or still
//! view, its clouds and its grade, which the other options change as they do a region's.
//! `examples/shots/render.py NAME` renders its film or picture.
//!
//! `--flight` flies from orbit over the ranges, out to sea and under the waves, with terrain for all
//! of the way, while the sun sinks; `--sun` and `--ev` hold it and the exposure still, and `--no-grade` leaves
//! the colors ungraded. Headless, it writes the flight as a film, one PNG per frame:
//! `--film FROM,TO,STEP` picks its frames and `--samples N` how many rendered frames each is the mean
//! of: with `--dlss` moments of its open shutter, which blur what turns as well as what passes.
//! Without `--flight` a film is of the weather going by in front of the still view.
//! `--dlss` renders through DLSS ray reconstruction at the output's size instead of averaging,
//! `--steps N` bounds the steps of a view ray through the clouds, `--no-relief` lets their air
//! pass through the mountains and the sun through to them, `--finest LEVEL` sets the finest
//! level of terrain, and `--photons N` how many photons a frame starts for caustics.
//!
//! `--show KIND` shows what the frame's rays meet in place of its light: `edges` how much of each pixel
//! the edges of the triangles cover, `lit` their surfaces in even white light, `clusters` a color for
//! each cluster, `normals` the normals in the view's axes and `albedo` the base colors, all but `lit`
//! written as EXRs. The edges laid over the lit surfaces are a wireframe. `--clay` keeps the light and
//! makes every opaque surface a matte gray but glass.
//!
//! `--timings` prints the time from one frame to the next and the GPU time of each pass, the medians
//! over the second half of the run.
//!
//! `--watch` with `--headless` and `--region` runs until it is stopped, and writes the picture again
//! whenever the region's file or the grade's changes: the views, the flight, of which it shows the
//! moment `--film FROM,TO,STEP` starts at, the clouds and the grade.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime};

use orr::gpu::{
    Format, MemoryKind, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint,
};
use orr::lighting::{
    CausticSettings, LightingDebugView, MediaSettings, ReferenceSettings, SceneLightingSettings,
    TracedKind, ViewLighting,
};
use orr::math::{Affine3, DVec2, DVec3, Mat4, UVec2, Vec3};
use orr::output::{
    AccumulatedImage, Accumulator, DisplayRequest, Exposure, Grade, HookPass, Reconstruction,
    Screenshot, ScreenshotRequest, ViewOutput, ev100_from_exposure,
};
use orr::pack::instance::InstancePageInfo;
use orr::pack::{Archive, AssetId, Class, names};
use orr::scene::{
    FrameTime, GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Layout, Lens, Light,
    MaterialId, OpaquePass, PackSource, PartitionRef, ProducerId, Projection, RendererDesc,
    ResidencyStats, SceneDesc, TextureFilter, TransformGroupDesc,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::AtmosphereState;
use orr_atmosphere::presets::solar_disc;
use orr_clouds::{ClearAir, CloudState, Clouds, Wind};
use orr_examples::flight::{self, Film, Flight};
use orr_examples::fly::Camera;
use orr_examples::grade::GradeFile;
use orr_examples::ground::{Coast, RegionGround, Seen};
use orr_examples::linked_clay;
use orr_examples::linked_planet::{KERNELS, displacement, surface};
use orr_examples::lod::Lods;
use orr_examples::movers::Movers;
use orr_examples::new_zealand::NewZealand;
use orr_examples::perf::print_timings;
use orr_examples::planet::{self, Geodetic, PlanetCamera, Pose};
use orr_examples::region::{self, Lake, Region};
use orr_examples::remote;
use orr_examples::scene::direction;
use orr_examples::sea::{self, LakeWaves, Sea};
use orr_examples::shots::Shot as NamedShot;
use orr_examples::terrain::{Detail, Heights, Terrain};
use orr_examples::window::Window;
use orr_examples::{
    LensSwitches, Options, Workers, air_store, assert_clean, device, enable_reconstruction,
    fixed_time, gebco, linz, mount_all_at, read_blob, weather,
};
use orr_terrain::ground::HeightMap;
use orr_terrain::ocean::{self, Ocean, OceanQueries, OceanQuery, Shore, Spectrum};
use orr_terrain::tiles::View;
use rayon::prelude::*;

const EXTENT: [u32; 2] = [1920, 1080];
const HEADLESS_FRAMES: u64 = 160;
/// The frame id the scene is created in, after the pack has mounted.
const FIRST_FRAME: u64 = 500;
/// The frame at whose time the shown clock starts: past those that packs take to mount, whose number
/// varies, so the wind repeats from run to run.
const CLOCK_FRAME: u64 = 10_000;
/// The exposure of sunlit ground: a black sky or a dark sea in view would brighten a metered one.
const EV100: f32 = 14.4;
/// Frames a still camera renders before it starts averaging, while maps stream in.
const ACCUMULATE_AFTER: u32 = 30;
/// Threads that write a film's frames.
const WRITERS: usize = 12;
/// The scene's entry for the sea.
const WATER: ProducerId = ProducerId(0);
const GROUND: ProducerId = ProducerId(1);
const GRASS: ProducerId = ProducerId(2);
/// How the waves see the ground: as finely about the viewer as its map holds it, out past the map.
const SHORE: Shore = Shore {
    step: 50.0,
    maps: 6,
    level: 0.0,
};
/// The water's depth that sets its waves' speeds, m.
const SEA_DEPTH: f32 = 2000.0;
/// The reference's bounces and dielectric vertices.
const REFERENCE_DEPTH: u32 = 64;
/// The weather, which leaves the ranges mostly clear, and how much less cloud it has than usual.
const SEED: u32 = 10;
const COVER: f32 = -0.7;
/// Rendered frames ahead whose points on the sea a frame asks for, as what it asks comes back some
/// frames later.
const AHEAD: usize = 8;
/// The near plane of a view that may stand on the ground, m.
const NEAR: f32 = 0.1;
/// The camera's speed, in its heights above the sea per second.
const SPEED: f64 = 0.1;

/// Cameras, with the sun's elevation and azimuth over the anchor.
const VIEWS: [(&str, PlanetCamera, [f32; 2]); 3] = [
    ("space", planet::SPACE, planet::SUN),
    // The sun's glitter behind the land.
    (
        "glitter",
        PlanetCamera {
            eye: Geodetic::new(-45.2, 176.6, 300_000.0),
            target: Geodetic::new(-41.9, 172.6, 0.0),
            fov_y: 0.66,
        },
        [30.0, 340.0],
    ),
    // Up the ranges from over their coast.
    (
        "coast",
        PlanetCamera {
            eye: Geodetic::new(-42.95, 174.5, 40_000.0),
            target: Geodetic::new(-42.2, 173.65, 0.0),
            fov_y: 0.7,
        },
        planet::SUN,
    ),
];

fn main() {
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        options.save("earth", |path| c.save(path));
    }
    assert_clean();
}

/// The numbers option `name` takes, separated by commas.
fn numbers<const N: usize>(options: &Options, name: &str) -> Option<[f64; N]> {
    let given = options.value(name)?;
    let values: Vec<f64> = given
        .split(',')
        .map(|v| v.parse().unwrap_or_else(|_| panic!("{name} takes numbers")))
        .collect();
    let count = values.len();
    Some(
        values
            .try_into()
            .unwrap_or_else(|_| panic!("{name} takes {N} numbers, not {count}")),
    )
}

/// What a run shows: a view of a planet's ground, or a flight over it.
struct Shot {
    pose: Pose,
    /// The sun's elevation and azimuth, degrees.
    sun: [f32; 2],
    ev100: f32,
    /// The clouds' clock, s.
    clock: f64,
}

/// A view of New Zealand.
fn coast(options: &Options) -> Shot {
    let name = options.value("--view").unwrap_or("space");
    let (_, camera, sun) = VIEWS
        .iter()
        .find(|(n, ..)| *n == name)
        .unwrap_or_else(|| panic!("no view {name}"));
    let mut camera = *camera;
    if let Some([latitude, longitude, up]) = numbers(options, "--eye") {
        camera.eye = Geodetic::new(latitude, longitude, up * 1000.0);
    }
    if let Some([latitude, longitude]) = numbers(options, "--target") {
        camera.target = Geodetic::new(latitude, longitude, 0.0);
    }
    if let Some([fov]) = numbers(options, "--fov") {
        camera.fov_y = fov.to_radians() as f32;
    }
    Shot {
        pose: camera.pose(),
        sun: *sun,
        ev100: EV100,
        clock: 0.0,
    }
}

/// The one of `views` of `region` that `options` asks for.
fn view_of(region: &Region, views: &[region::View], options: &Options) -> Shot {
    let view = match options.value("--view") {
        Some(name) => views
            .iter()
            .find(|v| v.name == name)
            .unwrap_or_else(|| panic!("no view {name}")),
        None => views.first().expect("a view of the region"),
    };
    Shot {
        pose: region.pose(
            numbers(options, "--eye").unwrap_or(view.eye),
            numbers(options, "--target").unwrap_or(view.target),
            numbers(options, "--fov").map_or(view.fov, |[fov]| fov),
        ),
        sun: view.sun,
        ev100: view.ev100,
        clock: view.clock,
    }
}

/// The clouds of `weather` over `region`, changed as `options` ask.
fn weather_of(region: &Region, weather: &region::Weather, options: &Options) -> Clouds {
    let clouds = weather::clouds_over(&|latitude, longitude| region.zenith(latitude, longitude));
    let clouds = Clouds {
        seed: weather.seed,
        cover: weather.cover,
        ice: weather.ice,
        convection: weather.convection,
        bottom: weather.bottom,
        top: weather.top,
        wind: Wind {
            low: clouds.pole * weather.wind[0],
            high: clouds.pole * weather.wind[1],
        },
        steps: flight::CLOUD_STEPS,
        ..clouds
    };
    asked(clouds, options)
}

/// `clouds` with what `options` give of them.
fn asked(clouds: Clouds, options: &Options) -> Clouds {
    Clouds {
        seed: numbers(options, "--seed").map_or(clouds.seed, |[n]| n as u32),
        cover: numbers(options, "--cover").map_or(clouds.cover, |[n]| n as f32),
        ice: numbers(options, "--ice").map_or(clouds.ice, |[n]| n as f32),
        convection: numbers(options, "--convection").map_or(clouds.convection, |[n]| n as f32),
        steps: numbers(options, "--steps").map_or(clouds.steps, |[n]| n as u32),
        ..clouds
    }
}

/// A region's scene to be mounted, and the names in it.
struct Stage {
    source: PackSource,
    archive: Archive,
    asset: String,
}

impl Stage {
    fn open(dir: &Path, pack: &region::Pack) -> Self {
        let source = remote::source(dir, &pack.file);
        Self {
            archive: remote::archive(&source),
            source,
            asset: pack.asset.clone(),
        }
    }

    /// The cells its instances are stored by.
    fn cell_log2(&self) -> Option<u32> {
        let mut entries = self.archive.entries().iter();
        let page = entries.find(|e| e.class == Class::InstancePage as u16)?;
        let page = read_blob(&self.archive, page, 0);
        let info = InstancePageInfo::parse(&page).expect("an instance page");
        Some(info.header.cell_log2)
    }
}

/// Frames rendered after the last detail has landed, before the first picture.
const LAST_FRAMES: u64 = 16;

/// Whether what the frames ask for has come. Some rays ask for a tile that no other did, in frame
/// after frame, so it has when little more comes, not when nothing does.
struct Streaming {
    since: Instant,
    /// Frames since the last count, and what had landed then.
    frames: u32,
    landed: u32,
    done: bool,
}

impl Default for Streaming {
    fn default() -> Self {
        Self {
            since: Instant::now(),
            frames: 0,
            landed: 0,
            done: false,
        }
    }
}

impl Streaming {
    /// Frames from a count to the next: more than a request takes to be made and answered.
    const FRAMES: u32 = 16;
    /// The share of what is resident that may land between two counts.
    const FEW: f32 = 0.001;

    /// Takes a frame's figures, and returns whether what it shows has its detail.
    fn landed(&mut self, stats: &ResidencyStats) -> bool {
        self.frames += 1;
        if self.done || self.frames < Self::FRAMES {
            return self.done;
        }
        let resident: u32 = stats.classes.iter().map(|c| c.resident_units).sum();
        let came = stats.landed - self.landed;
        (self.frames, self.landed) = (0, stats.landed);
        self.done = stats.pending_cuts == 0 && came as f32 <= Self::FEW * resident as f32;
        log::info!(
            "{} after {:.1} s: {came} of {resident} pieces came in the last {} frames, {} MB read",
            if self.done { "detailed" } else { "loading" },
            self.since.elapsed().as_secs_f32(),
            Self::FRAMES,
            stats.bytes_read / 1_000_000
        );
        self.done
    }
}

/// The files a run watches, and how far it is with the picture of what they hold.
struct Watch {
    dir: PathBuf,
    shot: Option<String>,
    files: Vec<PathBuf>,
    modified: Vec<Option<SystemTime>>,
    /// Frames rendered since the files changed.
    frames: u64,
    /// Whether the picture is written, and nothing is left to render until they change again.
    written: bool,
    changed: Instant,
}

impl Watch {
    fn new(dir: &Path, shot: Option<&NamedShot>, grade: Option<&Path>) -> Self {
        let files: Vec<_> = std::iter::once(region::Description::path(dir))
            .chain(shot.iter().flat_map(|s| s.files.iter().cloned()))
            .chain(grade.map(Path::to_owned))
            .collect();
        Self {
            dir: dir.to_owned(),
            shot: shot.map(|s| s.name.clone()),
            modified: Self::times(&files),
            files,
            frames: 0,
            written: false,
            changed: Instant::now(),
        }
    }

    fn times(files: &[PathBuf]) -> Vec<Option<SystemTime>> {
        let time = |f: &PathBuf| std::fs::metadata(f).and_then(|m| m.modified()).ok();
        files.iter().map(time).collect()
    }

    /// What the region's file holds, if a file changed since the last call and it reads.
    fn poll(&mut self) -> Option<region::Description> {
        let modified = Self::times(&self.files);
        if modified == self.modified {
            return None;
        }
        self.modified = modified;
        let shot = self.shot.as_deref().map(NamedShot::read).transpose();
        match shot.and_then(|shot| region::Description::read(&self.dir, shot.as_ref())) {
            Ok(description) => {
                self.frames = 0;
                self.written = false;
                self.changed = Instant::now();
                Some(description)
            }
            Err(e) => {
                log::warn!("{e}");
                None
            }
        }
    }
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
pub(crate) fn run(options: &Options) -> Option<Screenshot> {
    let gpu = device();
    let named = options
        .value("--shot")
        .map(|name| NamedShot::read(name).unwrap_or_else(|e| panic!("{e}")));
    let dir = match (options.value("--region"), &named) {
        (Some(dir), _) => Some(PathBuf::from(dir)),
        (None, Some(shot)) => Some(shot.region_dir().unwrap_or_else(|e| panic!("{e}"))),
        (None, None) => None,
    };
    let region = dir
        .as_deref()
        .map(|dir| (dir, Region::open(dir, named.as_ref())));
    let grade_file = options
        .value("--grade")
        .map(PathBuf::from)
        .or_else(|| named.as_ref()?.grade.clone());
    let mut shot = match &region {
        Some((_, region)) => view_of(region, &region.description.views, options),
        None => coast(options),
    };
    let extent = options.extent(EXTENT);
    let texels = numbers(options, "--texels").map_or(1.0, |[n]| n);
    let flies = options.has("--flight") || named.as_ref().is_some_and(NamedShot::flies);
    let mut flight = flies.then(|| match &region {
        Some((_, region)) => {
            let route = region.description.flight.clone();
            region.flight(route.expect("the region's flight"))
        }
        None => Flight::from_orbit(),
    });
    let pose = flight.as_ref().map_or(shot.pose, |f| f.at(0.0));
    let see = |pose: Pose| View {
        eye: pose.position,
        rotation: pose.rotation.as_dquat(),
        fov_y: f64::from(pose.fov_y),
        extent,
    };
    let views: Vec<View> = match &flight {
        Some(flight) => (0..=(4.0 * flight.seconds()) as u32)
            .map(|i| flight.at(f64::from(i) / 4.0))
            // From under water no land is in sight.
            .filter(|pose| planet::height(pose.position) > 0.0)
            .map(see)
            .collect(),
        None => vec![see(pose)],
    };
    let detail = Detail {
        texels_per_pixel: texels,
        finest: numbers(options, "--finest").map_or(1, |[n]| n as u32),
    };
    // At once, as a pack on a server takes its time to open.
    let open_stages = || -> Vec<Stage> {
        region.as_ref().map_or_else(Vec::new, |(dir, region)| {
            let packs = region.description.packs.par_iter();
            packs.map(|p| Stage::open(dir, p)).collect()
        })
    };
    let open_terrain = || match &region {
        Some((dir, region)) => {
            let given = ["--texels", "--finest"].map(|o| options.has(o));
            assert!(
                given == [false; 2],
                "a region's ground has all of its detail"
            );
            Terrain::of_region(dir, region)
        }
        None => Terrain::load(&NewZealand::open(), &views, detail),
    };
    let (terrain, stages) = rayon::join(open_terrain, open_stages);
    if let Some(d) = terrain.density {
        log::info!(
            "normal texels across a pixel of land: at least {:.2}, median {:.2}, from {} pixels and \
         texels of {} to {} m",
            d.least,
            d.median,
            d.pixels,
            d.texels[1],
            d.texels[0]
        );
    }
    if region.is_none() {
        log::info!("{}", linz::ATTRIBUTION);
    }
    log::info!("{}", gebco::ATTRIBUTION);

    let mut window = (!options.headless).then(|| Window::new("orr earth", extent[0], extent[1]));
    let mut desc = RendererDesc {
        kernels: if options.has("--clay") {
            &linked_clay::KERNELS
        } else {
            &KERNELS
        },
        ..RendererDesc::default()
    };
    let mut cells = stages.iter().filter_map(Stage::cell_log2);
    if let Some(cell) = cells.next() {
        assert!(cells.all(|c| c == cell), "the scenes share their cells");
        desc.cell_log2 = cell;
    }
    let mut display = window
        .as_ref()
        .map(|w| w.open_display(gpu, &DisplayRequest::default(), desc.frames_in_flight));
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    let dlss = options.has("--dlss");
    if dlss {
        assert!(
            enable_reconstruction(&mut renderer),
            "--dlss needs DLSS ray reconstruction"
        );
    }
    let _workers = Workers::machine(renderer.loading());
    let moving = region
        .as_ref()
        .map_or_else(Vec::new, |(dir, region)| Movers::packs(dir, region));
    let fine = region.as_ref().and_then(|(dir, region)| {
        let ground = region.description.ground.as_ref()?;
        Some((*dir, ground, ground.cook(dir)))
    });
    let sources = std::iter::once(terrain.pack)
        .chain(stages.iter().map(|s| s.source.clone()))
        .chain(
            fine.iter()
                .map(|(_, _, (pack, _))| PackSource::Memory(Arc::clone(pack))),
        )
        .chain(moving)
        .collect();
    let (mounts, mut frame) = mount_all_at(&mut renderer, sources, FIRST_FRAME);
    let mount = mounts[0];
    let mut lods = Vec::new();
    let mut layouts: Vec<Layout> = Vec::new();
    let (of_stages, rest) = mounts[1..].split_at(stages.len());
    let (of_fine, of_movers) = rest.split_at(usize::from(fine.is_some()));
    for (stage, &mount) in stages.into_iter().zip(of_stages) {
        let name = AssetId::from_name(&names::layout(&stage.asset));
        layouts.push(renderer.layout(mount, name).expect("a scene's layout"));
        lods.extend(Lods::read(&stage.archive, &stage.asset, &renderer, mount));
    }

    let mut movers = (region.as_ref())
        .map(|(dir, region)| (region, Movers::load(dir, region, &renderer, of_movers)));

    let lakes: Vec<(Lake, Vec<MaterialId>)> =
        region.as_ref().map_or_else(Vec::new, |(_, region)| {
            let lakes = region.description.lakes.iter();
            let ids = |l: &Lake| {
                let id = |name: &String| {
                    renderer
                        .material(mounts[1 + l.pack], AssetId::from_name(name))
                        .expect("the lake's material")
                };
                l.materials.iter().map(id).collect()
            };
            lakes.map(|l| (l.clone(), ids(l))).collect()
        });

    let sun = numbers(options, "--sun").map_or(shot.sun, |s| s.map(|v| v as f32));
    let traced = options.value("--show").map(|kind| match kind {
        "edges" => TracedKind::Wireframe,
        "lit" => TracedKind::Lit,
        "clusters" => TracedKind::Clusters,
        "normals" => TracedKind::ViewNormal,
        "albedo" => TracedKind::BaseColor,
        _ => panic!("--show takes edges, lit, clusters, normals or albedo, not {kind}"),
    });
    let ev100 = match numbers(options, "--ev").map(|[v]| v as f32) {
        None if traced.is_some() => Some(ev100_from_exposure(1.0)),
        given => given,
    };
    // The flight's sun and exposure change along it, unless they are given.
    let sinking = flight.is_some() && options.value("--sun").is_none();
    let graded = flight.is_some() && traced.is_none() && !options.has("--no-grade");
    let look = grade_file
        .as_deref()
        .map(|path| GradeFile::new(path, Default::default()));
    let still = options.headless || (options.has("--still") && flight.is_none());
    // Shafts of light in the haze and thin clouds beside the camera take more steps.
    let close = flight.is_some() || region.is_some();
    let atmosphere = if close {
        flight::atmosphere()
    } else {
        planet::atmosphere()
    };
    let mut sky = AtmosphereState::new(gpu, &atmosphere, 0).expect("atmosphere");
    let clear = ClearAir::new(gpu, &sky).expect("clear air");
    let mut clouds = (!options.has("--clear")).then(|| {
        let desc = match &region {
            Some((_, region)) => weather_of(region, &region.description.clouds, options),
            None => {
                let clouds = weather::clouds();
                let steps = if close {
                    flight::CLOUD_STEPS
                } else {
                    clouds.steps
                };
                asked(
                    Clouds {
                        seed: SEED,
                        cover: COVER,
                        steps,
                        ..clouds
                    },
                    options,
                )
            }
        };
        let mut state = CloudState::new(gpu, &sky, &desc).expect("clouds");
        state.set_exact(options.has("--reference"));
        if !options.has("--no-relief") {
            state
                .set_ground(&terrain.relief.ground())
                .expect("the ground under the clouds");
            state.set_air_store(&air_store());
        }
        state
    });
    let defaults = SceneLightingSettings::default();
    let lighting = SceneLightingSettings {
        caustics: CausticSettings {
            photons: numbers(options, "--photons")
                .map_or(defaults.caustics.photons, |[n]| n as u32),
            ..defaults.caustics
        },
        ..defaults
    };
    let scene = renderer
        .create_scene(&SceneDesc::default(), &lighting)
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let pipelines = ocean::Pipelines::new(&mut renderer).expect("ocean pipelines");
    let mut fine = fine.map(|(dir, description, (_, reliefs))| {
        RegionGround::new(
            gpu,
            &mut renderer,
            (dir, description),
            (of_fine[0], &reliefs),
            (scene, GROUND, GRASS),
            desc.frames_in_flight,
        )
    });

    frame += 1;
    let listed = [scene];
    let models: Vec<_> = terrain
        .models
        .iter()
        .map(|(model, _)| renderer.model(mount, *model).expect("tile model"))
        .collect();
    let mut f = renderer
        .begin_frame(FrameDesc {
            time: fixed_time(frame),
            scenes: &listed,
            display: None,
        })
        .expect("begin frame");
    // The ground, for the waves to shoal over.
    let ground = HeightMap::new(gpu, Heights::GRID).expect("ground heights");
    let mut upload = gpu
        .gpu_malloc::<f32>(
            MemoryKind::Upload,
            u64::from(Heights::SIZE).pow(2),
            "ground upload",
        )
        .expect("ground upload");
    upload
        .as_mut_slice()
        .expect("mapped memory")
        .copy_from_slice(&terrain.ground.data);
    let mut land = gpu
        .gpu_malloc::<Coast>(MemoryKind::Upload, 1, "ground land")
        .expect("ground land");
    land.as_mut_slice().expect("mapped memory")[0] = Coast {
        heights: ground.gpu(),
        ..bytemuck::Zeroable::zeroed()
    };
    let ocean = Ocean {
        shore: Some(SHORE),
        spectrum: Spectrum {
            wind_speed: 8.0,
            wind_direction: 0.6,
            depth: SEA_DEPTH,
            ..Spectrum::default()
        },
        chart: sea::chart(),
        ..Ocean::default()
    };
    let ids = [displacement::OCEAN, surface::OCEAN];
    let mut sea = Sea::new(gpu, pipelines, &mut f, scene, &ocean, WATER, ids).expect("sea");
    let mut lakes: Vec<LakeWaves> = lakes
        .into_iter()
        .map(|(lake, ids)| {
            LakeWaves::new(gpu, pipelines, &mut f, &lake, &ids, surface::LAKE).expect("a lake")
        })
        .collect();
    let mut w = f.scene(scene).expect("scene writer");
    let count = terrain.models.len() as u32;
    let group = w
        .create_transform_group(&TransformGroupDesc {
            count,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        })
        .expect("transform group");
    let placed = w.transforms(group, 0, count).expect("transforms");
    for (to, (_, origin)) in placed.iter_mut().zip(&terrain.models) {
        // Whole meters within 2^24 of the anchor, which f32 holds.
        *to = Affine3::from_translation(origin.as_vec3()).into();
    }
    for (first, model) in (0..).zip(models) {
        w.add_instances(&InstancesDesc {
            model,
            copies: 1,
            transforms: group,
            first,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 4.0e6,
            animation_range: 0.0,
            user_tag: 0,
        })
        .expect("instances");
    }
    for layout in &layouts {
        for partition in 0..layout.partitions.len() {
            w.add_partition(&PartitionRef {
                layout,
                partition,
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                rt_range: f32::INFINITY,
                animation_range: 0.0,
                user_tag: 0,
                splat_nits: 200.0,
            })
            .expect("a scene's partition");
        }
    }
    if let Some((region, movers)) = &mut movers {
        movers.place(region, &mut w);
    }
    let sun_light = w
        .add_light(&Light::Directional(solar_disc(direction(sun))))
        .expect("sun");
    sky.set_lights(&[sun_light]);
    if let Some(c) = &clouds {
        w.set_environment(c.data());
        w.set_medium(c.data());
    } else {
        w.set_environment(clear.data());
        w.set_medium(clear.data());
    }
    drop(w);
    f.end().expect("end frame");

    let headless_target = options.headless.then(|| {
        let [w, h] = extent;
        gpu.create_texture(
            &TextureDesc::d2(
                Format::Rgba8Unorm,
                w,
                h,
                TextureUsage::STORAGE | TextureUsage::SAMPLED,
            ),
            TextureMemory::Dedicated,
            "earth target",
        )
        .expect("headless target")
    });
    let capture = options.headless || options.out.is_some();
    let lens = LensSwitches::new(options).lens();
    let lens = Lens {
        shutter: if traced.is_some() {
            0.0
        } else {
            lens.shutter
        },
        ..lens
    };
    let mut average = Accumulator::new(
        gpu,
        desc.frames_in_flight,
        ACCUMULATE_AFTER,
        AccumulatedImage::Mean,
    )
    .expect("accumulator");
    let lighting = if options.has("--reference") {
        ViewLighting {
            max_bounces: REFERENCE_DEPTH,
            dielectric_depth: REFERENCE_DEPTH,
            reference: Some(ReferenceSettings::default()),
            ..ViewLighting::default()
        }
    } else {
        ViewLighting::default()
    };
    let lighting = ViewLighting {
        debug_view: traced.map_or(LightingDebugView::None, LightingDebugView::Traced),
        ..lighting
    };
    let mut camera = Camera::placed("shot", pose.position, pose.rotation, pose.fov_y);
    let chart = sea::chart();
    let mut queries = OceanQueries::new(pipelines, AHEAD as u32);
    let mut waves: Option<OceanQuery> = None;
    let mut under = false;
    let mut watch = options.has("--watch").then(|| {
        let (dir, _) = region.as_ref().expect("--watch takes a region");
        assert!(options.headless, "--watch writes pictures");
        Watch::new(dir, named.as_ref(), grade_file.as_deref())
    });
    let films = watch.is_none() && (flight.is_some() || options.has("--film"));
    let film = (options.headless && films).then(|| Film {
        range: numbers(options, "--film").map_or_else(
            || {
                if let Some([from, to]) = named.as_ref().and_then(|s| s.frames) {
                    return [from, to, 1];
                }
                let seconds = flight.as_ref().expect("--film takes frames").seconds();
                [0, (seconds * flight::RATE) as u64, 1]
            },
            |n| n.map(|v| v as u64),
        ),
        samples: numbers(options, "--samples").map_or(if dlss { 4 } else { 48 }, |[n]| n as u64),
        settle: if dlss { 60 } else { 6 },
        shutter: dlss.then_some(f64::from(lens.shutter)),
    });
    let mut writers = VecDeque::new();
    let mut saved = 0;
    let mut save = |film: &Film, shot: Screenshot| {
        let path = options.out_path("earth").with_extension(format!(
            "{:05}.{}",
            film.number(saved),
            if shot.scene_referred { "exr" } else { "png" }
        ));
        saved += 1;
        if writers.len() == WRITERS {
            let oldest: JoinHandle<()> = writers.pop_front().expect("a writer");
            oldest.join().expect("a frame's PNG");
        }
        writers.push_back(std::thread::spawn(move || {
            shot.save(&path).expect("a frame's PNG");
        }));
        if saved.is_multiple_of(25) {
            log::info!("film: {saved} of {} frames", film.frames());
        }
    };
    let frames = options
        .frames
        .or_else(|| film.map(|f| f.rendered()))
        .or_else(|| (options.headless && watch.is_none()).then_some(HEADLESS_FRAMES));
    let settled = if dlss { 60 } else { HEADLESS_FRAMES };
    let watched =
        numbers(options, "--film").map_or(0.0, |[from, ..]: [f64; 3]| from / flight::RATE);
    let started = Instant::now();
    let mut previous = 0.0;
    // What fills the ground's heights in, from the first frame on.
    let mut filling = None;
    let mut last: Option<(u64, TimelinePoint)> = None;
    // Pictures wait for the detail they show, which takes seconds from a server.
    let mut streaming = Streaming::default();
    let mut timed = Vec::new();
    let mut next = 0;
    loop {
        let i = next;
        if frames.is_some_and(|n| i >= n) {
            break;
        }
        if let Some(w) = window.as_mut()
            && !w.pump_showing_paths(&renderer)
        {
            break;
        }
        let mut reread = None;
        if let (Some(watch), Some((_, region))) = (&mut watch, &region) {
            for picture in renderer.screenshots(history, renderer.stats().frame) {
                let path = options.out_path("earth");
                options.save("earth", |path| picture.save(path));
                watch.written = true;
                let seconds = watch.changed.elapsed().as_secs_f32();
                log::info!("wrote {} {seconds:.1} s after the change", path.display());
            }
            reread = watch.poll();
            while reread.is_none() && watch.written {
                std::thread::sleep(Duration::from_millis(20));
                reread = watch.poll();
            }
            if watch.frames + LAST_FRAMES < settled || streaming.landed(renderer.residency()) {
                watch.frames += 1;
            }
            if let Some(description) = &reread {
                shot = view_of(region, &description.views, options);
                camera = Camera::placed(
                    "shot",
                    shot.pose.position,
                    shot.pose.rotation,
                    shot.pose.fov_y,
                );
                if let (Some(flight), Some(route)) = (&mut flight, &description.flight) {
                    *flight = region.flight(route.clone());
                }
                if let Some(clouds) = &mut clouds {
                    clouds.set(&weather_of(region, &description.clouds, options));
                }
                streaming = Streaming::default();
                average.restart(0);
            }
        }
        let holds = film.is_some_and(|f| i + LAST_FRAMES == f.settle);
        if !holds || streaming.landed(renderer.residency()) {
            next += 1;
        }
        let final_frame = match &watch {
            Some(watch) => watch.frames == settled,
            None => frames.is_some_and(|n| i + 1 == n),
        };
        // Headless runs step a fixed clock, so they repeat exactly.
        let t = if let Some(film) = &film {
            film.seconds(i)
        } else if watch.is_some() {
            watched
        } else if options.headless {
            fixed_time(i).absolute
        } else {
            started.elapsed().as_secs_f64()
        };
        if let Some(flight) = &flight {
            let pose = flight.at(t);
            camera = Camera::placed("shot", pose.position, pose.rotation, pose.fov_y);
        }
        let starts = film.and_then(|f| f.starts(i));
        if let Some(settle) = starts {
            average.restart(settle as u32);
        }
        let delta = (t - previous) as f32;
        previous = t;
        if let Some(w) = window.as_mut().filter(|_| !still && flight.is_none()) {
            let ground = terrain.ground.at(chart.locate(camera.position).0).max(0.0);
            let speed = SPEED * (planet::height(camera.position) - ground).max(100.0);
            camera.fly(w, speed as f32, delta);
        }
        let mut f = renderer
            .begin_frame(FrameDesc {
                time: FrameTime {
                    absolute: fixed_time((frame + 1).max(CLOCK_FRAME)).absolute + t,
                    delta,
                },
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        let id = f.id();
        let completed = f.completed();
        let (extent, target) = match (&headless_target, f.display()) {
            (Some(t), _) => (extent, ViewTarget::Texture(t)),
            (None, Some((_, extent))) => (extent, ViewTarget::Display),
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        if let Some(q) = queries.take(completed).pop() {
            waves = Some(q);
        }
        let (here, height) = chart.locate(camera.position);
        let surface = waves.as_ref().map_or(0.0, |q| {
            let from = |p: &DVec2| p.distance_squared(here);
            let (_, s) = q
                .points
                .iter()
                .zip(&q.samples)
                .min_by(|(a, _), (b, _)| from(a).total_cmp(&from(b)))
                .expect("a point of the sea");
            let since = sea.ocean.time() + f64::from(delta) - q.time;
            f64::from(s.height) + f64::from(s.velocity[1]) * since
        });
        // Nothing the last frame saw through the surface looks the same from its other side.
        let crossed = std::mem::replace(&mut under, height < surface) != under;
        let mut w = f.scene(scene).expect("scene writer");
        sea.follow(&mut w, camera.position).expect("move the water");
        sea.ocean.land(DVec3::ZERO, land.gpu());
        for l in &mut lods {
            l.update(&mut w, camera.position, extent[1], camera.fov_y);
        }
        if let Some((region, movers)) = &movers {
            movers.update(region, &mut w, t, i == 0);
        }
        if let Some(sun) = reread
            .as_ref()
            .filter(|_| flight.is_none())
            .map(|_| numbers(options, "--sun").map_or(shot.sun, |s| s.map(|v| v as f32)))
        {
            w.set_light(sun_light, &Light::Directional(solar_disc(direction(sun))))
                .expect("move the sun");
        }
        if let Some(flight) = flight.as_ref().filter(|_| sinking) {
            w.set_light(
                sun_light,
                &Light::Directional(solar_disc(direction(flight.sun(t)))),
            )
            .expect("move the sun");
        }
        drop(w);
        if let Some(fine) = &mut fine {
            let scene = &mut f.scene(scene).expect("scene writer");
            let projection = Projection {
                fov_y: camera.fov_y,
                near: NEAR,
            };
            let to_view = camera.rotation().inverse();
            let sun = match &flight {
                Some(flight) if sinking => flight.sun(t),
                _ => numbers(options, "--sun").map_or(shot.sun, |s| s.map(|v| v as f32)),
            };
            let seen = Seen {
                eye: camera.position,
                forward: camera.rotation() * Vec3::NEG_Z,
                clip_from_eye: projection.clip_from_view(UVec2::from(extent))
                    * Mat4::from_quat(to_view),
                to_sun: direction(sun),
            };
            fine.write(&mut f.materials(), scene, id, &seen);
        }
        if i == 0 || (starts.is_some() && !dlss) {
            sky.skip_fades();
        }
        let view = LitView {
            scene,
            history,
            position: camera.position,
            rotation: camera.rotation(),
            projection: Projection {
                fov_y: camera.fov_y,
                near: if region.is_some() { NEAR } else { 1.0 },
            },
            lens: Lens {
                // The moments of a film's open shutter each blur over the time to the next, which
                // is all that the last one's motion spans.
                shutter: film
                    .filter(|f| f.shutter.is_some() && f.samples > 1 && lens.shutter > 0.0)
                    .map_or(lens.shutter, |_| 1.0),
                ..lens
            },
            camera_cut: crossed || reread.is_some(),
            not_rendering_scene: false,
            screenshot: (capture && film.map_or(final_frame, |f| f.takes(i))).then_some(
                match traced {
                    None | Some(TracedKind::Lit) => {
                        ScreenshotRequest::Display { include_ui: false }
                    }
                    Some(_) => ScreenshotRequest::SceneReferred { rec709: true },
                },
            ),
            texture_filter: TextureFilter::Hardware,
            target,
        };
        let output = ViewOutput {
            exposure: Exposure::Manual {
                ev100: ev100.unwrap_or_else(|| flight.as_ref().map_or(shot.ev100, |f| f.ev100(t))),
            },
            grade: match (&look, &flight) {
                (Some(look), _) => look.grade(),
                (None, Some(flight)) if graded => flight.grade(t),
                _ => Grade::default(),
            },
            gt7: look.as_ref().map_or_default(GradeFile::tonemap),
            reconstruction: if dlss {
                Reconstruction::Dlaa
            } else {
                Reconstruction::Off
            },
            ..ViewOutput::default()
        };
        let lighting = ViewLighting {
            media: MediaSettings {
                // Rays march the air to the surfaces they meet. The aerial-perspective LUT keeps
                // only the luminance of the transmittance, and from high up its slices are too
                // far apart to hold the low air, and show as rings.
                ap_range: 0.0,
                segment_steps: if close {
                    flight::AIR_STEPS
                } else {
                    lighting.media.segment_steps
                },
                ..lighting.media
            },
            camera_medium: under.then_some(sea.water),
            ..lighting
        };
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| {
            if filling.is_none() {
                filling = Some(
                    ground
                        .fill(gpu, c.cmd, upload.gpu())
                        .expect("ground heights"),
                );
            }
            if let Some(fine) = &mut fine {
                fine.record(gpu, c);
            }
            sky.record(c, &[]).expect("sky passes");
            if let Some(clouds) = &mut clouds {
                clouds.set_clock(match &flight {
                    Some(flight) => flight.clouds(t),
                    None if film.is_some() => shot.clock + t * flight::CLOUD_RATE,
                    None if still => shot.clock,
                    None => shot.clock + t,
                });
                clouds.record(c, &atmosphere).expect("cloud passes");
            }
            // A still camera's frames average, so its sea holds still too.
            let dt = if still && film.is_none() { 0.0 } else { delta };
            sea.record(c, dt).expect("ocean passes");
            for lake in &mut lakes {
                lake.record(c, camera.position, dt).expect("lake passes");
            }
            let points: Vec<DVec2> = match &flight {
                Some(flight) => (0..AHEAD)
                    .map(|k| flight.at(t + k as f64 * f64::from(delta)).position)
                    .map(|p| chart.locate(p).0)
                    .collect(),
                None => vec![here],
            };
            queries
                .record(gpu, c, &sea.ocean, id, &points)
                .expect("ocean query");
        })
        .expect("update scenes");
        let mut average = average.hook(id, extent, false).expect("accumulate hook");
        let fine = fine.as_ref();
        let pipeline = fine
            .and_then(RegionGround::drawn_by)
            .map(|p| f.mesh_pipeline(p));
        let mut draw = |pass: &mut OpaquePass<'_, '_>| {
            if let (Some(fine), Some(pipeline)) = (fine, pipeline) {
                fine.draw(pass, pipeline);
            }
        };
        let mut hooks = ViewHooks {
            opaque: pipeline
                .is_some()
                .then_some(&mut draw as &mut dyn FnMut(&mut OpaquePass<'_, '_>)),
            scene_referred: (film.is_some() || still && !dlss)
                .then_some(&mut average as &mut dyn FnMut(&mut HookPass<'_, '_>)),
            ..ViewHooks::default()
        };
        f.render_view(&view, &lighting, &output, &mut hooks)
            .expect("render view");
        last = Some((id, f.end().expect("end frame")));
        if options.has("--timings") {
            timed.push(renderer.stats().clone());
        }
        if let Some(film) = &film {
            for shot in renderer.screenshots(history, completed) {
                save(film, shot);
            }
        }
    }

    if let Some(d) = display.as_ref() {
        d.wait_idle();
    }
    if let Some((_, point)) = last {
        gpu.queue(QueueKind::Render)
            .expect("render queue")
            .wait(point, Duration::from_secs(30))
            .expect("wait");
    }
    if options.has("--timings") {
        let stats = renderer.stats();
        log::info!("{:?}", stats.producers);
        log::info!("{:?}", stats.tessellation);
        print_timings(&timed);
    }
    let captured = last.filter(|_| capture).and_then(|(id, _)| {
        let mut shots = renderer.screenshots(history, id);
        if let Some(film) = &film {
            for shot in shots.drain(..) {
                save(film, shot);
            }
        }
        shots.pop()
    });
    for w in writers {
        w.join().expect("a frame's PNG");
    }
    drop(average);
    drop(queries);
    drop(headless_target);
    drop(display);
    drop(sea);
    drop(lakes);
    drop(fine);
    drop(ground);
    drop(land);
    drop(filling);
    drop(upload);
    drop(clouds);
    drop(clear);
    drop(sky);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}
