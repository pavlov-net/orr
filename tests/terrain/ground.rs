//! orr_terrain's ground on the GPU over the land of `land/`.

use std::collections::HashMap;

use orr::scene::{BoundTexture, MaterialGpu, ProducerId, SceneDesc, ViewHistoryId};
use orr::{FrameDesc, Renderer};
use orr_gpu::{Allocation, Hazards, MemoryKind, QueueKind, Stages};
use orr_math::{DVec2, DVec3, Quat, UVec2, Vec2, Vec3};
use orr_pack::material::{Material, slot};
use orr_scene::testing::{assert_clean, device, read_buffer, renderer_desc, wait};
use orr_scene::{
    Lens, ProducerClusterGpu, Projection, RasterView, RendererDesc, SceneId, TextureFilter,
    ViewDesc, tessellation,
};
use orr_terrain::Chart;
use orr_terrain::ground::{
    Beds, FrameInput, Ground, GroundDesc, GroundSettings, LandData, Layer, Pipelines,
};
use tests::scene::{pipeline, time};
use tests::terrain::linked_ground;
use tests::terrain::shaders::ground_rays::{self, Seen};

const EXTENT: [u32; 2] = [480, 270];
/// How far off what it draws the ground is diced to be.
const DICE_PIXELS: f32 = 0.5;
const GROUND: ProducerId = ProducerId(3);
/// m the ground reaches.
const RANGE: f32 = 300.0;
/// The red of the layers' base colors: the first's lies where the land's z is under 0.
const REDS: [f32; 2] = [0.8, 0.2];

/// The land's height (`land.slang`).
fn land(p: DVec2) -> f64 {
    if p.x < 0.0 {
        0.0
    } else {
        1.5 * (1.0 - (p.x / 6.0).cos()) * (p.y / 9.0).cos()
    }
}

/// m: how far off the land the ground may lie `t` m from an eye with field of view `fov_y`: what
/// its edges are diced to, half as much again inside a triangle between them, and a little for the
/// rounding of positions.
fn tolerance(fov_y: f32, t: f64) -> f64 {
    let pixel = 2.0 * f64::from(0.5 * fov_y).tan() / f64::from(EXTENT[1]);
    0.002 + 1.5 * f64::from(DICE_PIXELS) * pixel * t
}

/// Where the ray from `eye` in the world toward `dir` meets the land that lies over `chart` about
/// `zero`, moved up by `off` tolerances, in m from `eye`, if it does within the ground's range.
fn meets(
    (chart, zero): (&Chart, DVec3),
    eye: DVec3,
    dir: DVec3,
    fov_y: f32,
    off: f64,
) -> Option<f64> {
    let mut t = 0.0;
    while t < f64::from(RANGE) {
        let p = chart.land(eye + dir * t) - zero;
        let above = p.y - land(DVec2::new(p.x, p.z)) - off * tolerance(fov_y, t);
        if above < 1e-6 {
            return Some(t);
        }
        // The land's steepest slope is under 0.5, so this stays above it.
        t += 0.5 * above;
    }
    None
}

/// The record that `HillyLand` reads, a `float4`.
struct Hilly;

impl LandData for Hilly {
    const TYPE: &'static str = "HillyLand";
}

/// The scene the ground lies in, the land's own zero in the world and the frames so far.
struct Site {
    r: Renderer,
    scene: SceneId,
    history: ViewHistoryId,
    ground: Ground,
    /// Where the land's points lie in the world.
    chart: Chart,
    zero: DVec3,
    /// How much the land rises per m along x; 0 for the hills, under 0 for ridges along x.
    slope: f32,
    /// How much of the ground the second layer has all over; 0 for a side of its own.
    mixed: f32,
    /// The land's data, a block per frame in flight and one more.
    place: Allocation<[f32; 4]>,
    frame: u32,
}

impl Site {
    /// A ground of two layers of plain colors, `REDS`, that `layer` has changed.
    fn new(layer: fn(Layer) -> Layer) -> Self {
        Self::on(Chart::default(), layer)
    }

    /// [`Self::new`] on `chart`.
    fn on(chart: Chart, layer: fn(Layer) -> Layer) -> Self {
        let desc = RendererDesc {
            kernels: &linked_ground::KERNELS,
            dice_pixels: DICE_PIXELS,
            ..renderer_desc()
        };
        let mut r = Renderer::new(device(), desc).unwrap();
        let scene = r
            .create_scene(&SceneDesc::default(), &Default::default())
            .unwrap();
        let history = r.create_view_history().unwrap();
        let f = r
            .begin_frame(FrameDesc {
                time: time(0),
                scenes: &[],
                display: None,
            })
            .unwrap();
        let layers = REDS.map(|red| {
            let m = Material {
                base_color: [red, 0.3, 0.3],
                ..Material::default()
            };
            let m = MaterialGpu::new(&m, &[BoundTexture::NONE; slot::COUNT]);
            layer(Layer {
                breakup: 0.0,
                variation: 0.0,
                ..Layer::new(f.materials().create(&m).unwrap(), 1.0)
            })
        });
        wait(f.end().unwrap());
        let pipelines = Pipelines::new(&mut r).unwrap();
        let ground = Ground::new(
            &r,
            &GroundDesc {
                scene,
                producer: GROUND,
                pipelines,
                surface: linked_ground::surface::GROUND,
                displacement: linked_ground::displacement::GROUND,
                chart,
                settings: GroundSettings {
                    range: RANGE,
                    // As many as the finest dicing takes.
                    clusters: 1 << 16,
                    ..GroundSettings::default()
                },
                frames_in_flight: renderer_desc().frames_in_flight,
            },
            &layers,
        )
        .unwrap();
        let frames = u64::from(renderer_desc().frames_in_flight) + 1;
        let place = device()
            .gpu_malloc(MemoryKind::Upload, frames, "places")
            .unwrap();
        Self {
            r,
            scene,
            history,
            ground,
            chart,
            zero: DVec3::ZERO,
            slope: 0.0,
            mixed: 0.0,
            place,
            frame: 0,
        }
    }

    /// Takes the ground out of the scene and checks that nothing was amiss.
    fn close(self) {
        let Self {
            mut r,
            scene,
            mut ground,
            ..
        } = self;
        let list = [scene];
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(1000),
                scenes: &list,
                display: None,
            })
            .unwrap();
        ground
            .remove(&mut f.materials(), &mut f.scene(scene).unwrap())
            .unwrap();
        f.update_scenes(&mut |_| {}).unwrap();
        wait(f.end().unwrap());
        drop(ground);
        drop(r);
        assert_clean();
    }

    /// Point `p` of the land in the world.
    fn world(&self, p: DVec3) -> DVec3 {
        let p = self.zero + p;
        self.chart.world(DVec2::new(p.x, p.z), p.y)
    }

    /// Point `p` of the world in the ground's space with its origin at `origin`.
    fn in_space(&self, p: DVec3, origin: DVec3) -> Vec3 {
        let at = DVec2::new(origin.x, origin.z);
        let from = p - self.chart.world(at, origin.y);
        DVec3::from(self.chart.axes(at).map(|a| a.dot(from))).as_vec3()
    }

    /// Turns a view at `eye` toward `target`, both in the land's space, with the zenith at the eye up.
    fn rotation(&self, eye: DVec3, target: DVec3) -> Quat {
        let from = self.world(eye);
        let up = (self.world(eye + DVec3::Y) - from).as_vec3();
        let toward = (self.world(target) - from).as_vec3();
        orr_math::camera::rh::view::look_at_quat(Vec3::ZERO, toward, up.normalize()).inverse()
    }

    /// What a view of `fov_y` from `eye` toward `target`, both in the land's space, shows after
    /// `frames` frames there, and the ground's triangles relative to `eye`.
    fn look(
        &mut self,
        eye: DVec3,
        target: DVec3,
        fov_y: f32,
        frames: u32,
    ) -> (Vec<Seen>, Vec<[Vec3; 3]>) {
        let mut seen = (Vec::new(), Vec::new());
        for frame in 0..frames {
            self.frame += 1;
            let (at, turn) = (self.world(eye), self.rotation(eye, target));
            let list = [self.scene];
            let mut f = self
                .r
                .begin_frame(FrameDesc {
                    time: time(self.frame),
                    scenes: &list,
                    display: None,
                })
                .unwrap();
            let origin = self.ground.origin(at);
            let block = u64::from(self.frame) % self.place.len();
            let from = (origin - self.zero).as_vec3();
            self.place.as_mut_slice().unwrap()[block as usize] =
                [from.x, from.z, self.slope, self.mixed];
            assert_eq!(
                origin.y, self.zero.y,
                "the land is given for its own height 0"
            );
            let input = FrameInput {
                frame: f.id(),
                eye: at,
                land: self.place.gpu().offset(block).cast::<Hilly>(),
                grass: None,
            };
            let entry = {
                let mut scene = f.scene(self.scene).unwrap();
                self.ground
                    .write(&mut f.materials(), &mut scene, &input)
                    .unwrap();
                scene.producer_entry(GROUND).expect("the ground is set")
            };
            f.update_scenes(&mut |cx| self.ground.record(cx).unwrap())
                .unwrap();
            let view = f
                .raster_view(&ViewDesc {
                    scene: self.scene,
                    history: self.history,
                    position: at,
                    rotation: turn,
                    projection: Projection { fov_y, near: 0.05 },
                    lens: Lens::default(),
                    render_extent: UVec2::from(EXTENT),
                    output_extent: UVec2::from(EXTENT),
                    jitter: Vec2::ZERO,
                    camera_cut: false,
                    mip_bias: 0.0,
                    texture_filter: TextureFilter::Hardware,
                    sample_index: self.frame,
                    seed: 0,
                })
                .unwrap();
            wait(f.end().unwrap());
            if frame + 1 == frames {
                seen = (
                    rays(&view),
                    triangles(&view, entry, self.in_space(at, origin)),
                );
            }
        }
        seen
    }
}

/// The unit direction of the camera ray through the center of pixel `i`.
fn pixel_ray(turn: Quat, fov_y: f32, i: usize) -> DVec3 {
    let [w, h] = EXTENT.map(|n| n as f32);
    let at = Vec2::new((i as u32 % EXTENT[0]) as f32, (i as u32 / EXTENT[0]) as f32) + 0.5;
    let t = (0.5 * fov_y).tan();
    let d = Vec3::new(
        (2.0 * at.x / w - 1.0) * t * w / h,
        (1.0 - 2.0 * at.y / h) * t,
        -1.0,
    );
    (turn * d).as_dvec3().normalize()
}

/// What `view` shows at each pixel and its camera ray meets.
fn rays(view: &RasterView) -> Vec<Seen> {
    let d = device();
    let n = u64::from(EXTENT[0] * EXTENT[1]);
    let out = d
        .gpu_malloc::<Seen>(MemoryKind::Readback, n, "seen")
        .unwrap();
    let mut root = d
        .gpu_malloc::<ground_rays::Root>(MemoryKind::Upload, 1, "root")
        .unwrap();
    root.as_mut_slice().unwrap()[0] = ground_rays::Root {
        scene: view.scene,
        view: view.view,
        gbuffer: view.gbuffer,
        out: out.gpu(),
    };
    let module = linked_ground::KERNELS.module(&ground_rays::MODULE).unwrap();
    let p = pipeline(module, "main");
    let render = d.queue(QueueKind::Render).unwrap();
    let mut list = render.command_list().unwrap();
    list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::ACCEL_STRUCT);
    list.dispatch(&p, root.gpu(), [n.div_ceil(64) as u32, 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    wait(render.submit(vec![list], &[]).unwrap());
    out.as_slice().unwrap().to_vec()
}

/// The triangles producer entry `entry` draws, relative to `eye`.
fn triangles(view: &RasterView, entry: u32, eye: Vec3) -> Vec<[Vec3; 3]> {
    let scene = read_buffer(view.scene, 1)[0];
    let batch = read_buffer(scene.batches.offset(u64::from(entry)), 1)[0];
    let count = |at: orr_gpu::GpuPtr<u32>, most: u32| u64::from(read_buffer(at, 1)[0].min(most));
    let clusters = read_buffer(
        batch.clusters,
        count(batch.cluster_count, batch.max_clusters),
    );
    let positions: Vec<Vec3> = read_buffer(
        batch.positions.cast::<[f32; 3]>(),
        count(batch.vertex_count, batch.max_vertices),
    )
    .into_iter()
    .map(|p| Vec3::from(p) - eye)
    .collect();
    // The triangles of the clusters that have their own lie together.
    let own = |k: &&ProducerClusterGpu| k.topology == tessellation::DIRECT_CLUSTER;
    let places = || clusters.iter().filter(own).map(|k| k.triangles);
    let first = places().min_by_key(|p| p.address().0);
    let past = clusters
        .iter()
        .filter(own)
        .map(|k| k.triangles.address().0 + 3 * u64::from(k.tri_count))
        .max();
    let direct: Vec<u8> = match (first, past) {
        (Some(first), Some(past)) => read_buffer(first.cast(), past - first.address().0),
        _ => Vec::new(),
    };
    let mut out = Vec::new();
    for k in &clusters {
        let corners = if k.topology == tessellation::DIRECT_CLUSTER {
            let at = (k.triangles.address().0 - first.unwrap().address().0) as usize;
            direct[at..][..3 * usize::from(k.tri_count)]
                .chunks(3)
                .map(|c| [c[0], c[1], c[2]])
                .collect()
        } else {
            tessellation::pattern(u32::from(k.topology)).triangles
        };
        out.extend(
            corners
                .into_iter()
                .map(|t| t.map(|c| positions[k.first_vertex as usize + usize::from(c)])),
        );
    }
    out
}

/// The edges within half the ground's range of the eye that an odd number of its `triangles` have:
/// where the surface comes apart.
fn open_edges(triangles: &[[Vec3; 3]]) -> Vec<[Vec3; 2]> {
    // Corners closer than this are one, and so are those in a row of such: positions round
    // differently from one patch to the next.
    const SAME: f32 = 1e-3;
    let points: Vec<Vec3> = triangles.iter().flatten().copied().collect();
    let mut one: Vec<usize> = (0..points.len()).collect();
    fn root(one: &mut [usize], mut i: usize) -> usize {
        while one[i] != i {
            one[i] = one[one[i]];
            i = one[i];
        }
        i
    }
    let mut cells: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    for (k, &p) in points.iter().enumerate() {
        let cell = (p / SAME).floor().as_ivec3();
        for i in 0..27 {
            let next = cell + orr_math::IVec3::new(i % 3, i / 3 % 3, i / 9) - 1;
            for &other in cells.get(&next.to_array()).into_iter().flatten() {
                if points[other].distance(p) < SAME {
                    let (a, b) = (root(&mut one, other), root(&mut one, k));
                    one[a] = b;
                }
            }
        }
        // Another at the same place joins the same ones.
        let held = cells.entry(cell.to_array()).or_default();
        if held.iter().all(|&other| points[other] != p) {
            held.push(k);
        }
    }
    let mut uses: HashMap<[usize; 2], u32> = HashMap::new();
    for t in 0..triangles.len() {
        let t = [0, 1, 2].map(|c| root(&mut one, 3 * t + c));
        for e in 0..3 {
            let mut ends = [t[e], t[(e + 1) % 3]];
            ends.sort_unstable();
            if ends[0] != ends[1] {
                *uses.entry(ends).or_default() += 1;
            }
        }
    }
    uses.into_iter()
        .filter(|&(_, n)| n % 2 == 1)
        .map(|(ends, _)| ends.map(|k| points[k]))
        .filter(|ends| ends[0].abs().max_element() < 0.5 * RANGE)
        .collect()
}

/// Checks that the ground of a view as [`Site::look`] takes it lies on the land in every pixel and
/// camera ray, without holes, and shows each layer where the land puts it.
fn lies_on_the_land(site: &mut Site, eye: DVec3, target: DVec3, fov_y: f32, frames: u32) {
    let (seen, triangles) = site.look(eye, target, fov_y, frames);
    let open = open_edges(&triangles);
    assert!(
        open.is_empty(),
        "{eye}: {} open edges, such as {:?}",
        open.len(),
        &open[..open.len().min(6)]
    );
    let turn = site.rotation(eye, target);
    let (land, from) = ((&site.chart, site.zero), site.world(eye));
    let (mut met, mut layered) = (0, 0);
    for (i, s) in seen.iter().enumerate() {
        let dir = pixel_ray(turn, fov_y, i);
        // A ray that meets the land as far down as the ground may lie meets the ground, before
        // that and not before the land as far up.
        let (Some(first), Some(last)) = (
            meets(land, from, dir, fov_y, 1.0),
            meets(land, from, dir, fov_y, -1.0),
        ) else {
            continue;
        };
        met += 1;
        for (what, t) in [("raster", s.raster), ("ray", s.traced)] {
            let t = f64::from(t);
            assert!(
                first <= t && t <= last,
                "{eye}: the {what} at pixel {i} meets the ground {t} m off, not {first} to {last}"
            );
        }
        // Which layer lies there, but for the few m where a pixel holds some of both.
        let z = (site.chart.land(from + dir * f64::from(s.raster)) - site.zero).z;
        if z.abs() > 0.05 + 0.02 * last {
            layered += 1;
            let red = REDS[usize::from(z > 0.0)];
            assert!(
                (s.red - red).abs() < 0.01,
                "{eye}: pixel {i} at z = {z} is {}, not {red}",
                s.red
            );
        }
    }
    let pixels = (EXTENT[0] * EXTENT[1]) as usize;
    assert!(met > pixels / 3 && layered > met / 2, "{met}, {layered}");
}

/// The ground lies on the land in every pixel and camera ray, without holes, wherever the eye is
/// and right after it moves, far from the world's zero too, and each layer shows where the land puts
/// it.
#[test]
fn the_ground_lies_on_the_land_in_the_raster_and_in_rays() {
    let mut site = Site::new(|l| l);

    let beside = DVec3::new(-20.0, 1.7, -3.0);
    let step = DVec3::new(5.3, 0.4, -4.4);
    let over = DVec3::new(41.3, 9.0, 5.5);
    let at_hills = DVec3::new(30.0, 0.0, 4.0);
    let (low, near) = (DVec3::new(20.0, 4.0, 1.0), DVec3::new(23.7, 1.5, -1.9));
    for (zero, eye, target, fov_y, frames) in [
        (DVec3::ZERO, beside, at_hills, 0.9, 4),
        (DVec3::ZERO, beside + step, at_hills, 0.9, 1),
        (DVec3::ZERO, over, DVec3::new(38.0, 0.0, 6.0), 0.9, 4),
        (
            DVec3::new(1_234_560.0, 0.0, -987_648.0),
            over,
            beside,
            0.9,
            4,
        ),
        (DVec3::ZERO, low, near, 0.2, 12),
    ] {
        site.zero = zero;
        lies_on_the_land(&mut site, eye, target, fov_y, frames);
    }
    site.close();
}

/// A long segment reads the land smoothed, which cuts off a ridge that its ends would lie on. So the
/// ground is diced for what its segments read: its points lie on the land there too.
#[test]
fn the_ground_reaches_the_ridges_that_long_segments_smooth_out() {
    const FOV_Y: f32 = 0.6;
    let mut site = Site::new(|l| l);
    site.slope = -1.0;
    let (eye, ahead) = (DVec3::new(0.5, 1.8, 0.7), DVec3::new(0.0, -0.8, 8.0));
    let (_, triangles) = site.look(eye, eye + ahead, FOV_Y, 2);
    let (mut most, mut points) = (0.0_f64, 0);
    for p in triangles.into_iter().flatten().map(Vec3::as_dvec3) {
        if p.angle_between(ahead) > 0.5 * f64::from(FOV_Y) || p.length() > 60.0 {
            continue;
        }
        let at = p + eye;
        let land = 0.3 - 0.15 * (at.z - 8.0 * (at.z / 8.0).round()).abs();
        points += 1;
        most = most.max((at.y - land).abs() / tolerance(FOV_Y, p.length()));
    }
    assert!(points > 1000, "{points} points in view");
    assert!(most < 1.0, "a point lies {most:.2} tolerances off the land");
    site.close();
}

/// The land's points lie on a planet too, here one whose curve hides what is 100 m off, where its chart
/// has shrunk and turned from what it is at its origin.
#[test]
fn the_ground_lies_on_the_land_around_a_planet() {
    let up = DVec3::new(0.3, 0.9, -0.2).normalize();
    let chart = Chart {
        origin: DVec3::new(3000.0, -200.0, 70.0),
        up,
        x: up.any_orthonormal_vector(),
        radius: 2000.0,
    };
    let mut site = Site::on(chart, |l| l);
    let over = DVec3::new(41.3, 9.0, 5.5);
    let at_hills = DVec3::new(30.0, 0.0, 4.0);
    for (zero, eye, target) in [
        (DVec3::ZERO, DVec3::new(-20.0, 1.7, -3.0), at_hills),
        (DVec3::new(896.0, 0.0, -640.0), over, at_hills),
    ] {
        site.zero = zero;
        lies_on_the_land(&mut site, eye, target, 0.9, 4);
    }
    site.close();
}

/// Blocks of rock stand off a slope without folding or tearing it, however uneven the slope is
/// between one vertex and the next: they move its points one way, so seen that way its triangles
/// still face the eye.
#[test]
fn blocks_of_rock_neither_fold_nor_tear_the_ground() {
    const FOV_Y: f32 = 0.9;
    let mut site = Site::new(|l| Layer {
        beds: Some(Beds::default()),
        ..l
    });
    site.slope = 0.8;
    let out = Vec3::new(-site.slope, 1.0, 0.0).normalize();
    let foot = DVec3::new(20.0, 16.0, 0.0);
    let eye = foot + 4.0 * out.as_dvec3();
    let (_, triangles) = site.look(eye, foot, FOV_Y, 12);
    let open = open_edges(&triangles);
    assert!(open.is_empty(), "{} open edges", open.len());
    let (mut folded, mut whole) = (0.0, 0.0);
    let (mut nearest, mut farthest) = (f32::MAX, f32::MIN);
    // What the eye sees: the rest is diced coarsely.
    let view = site.rotation(eye, foot).inverse();
    let seen = |p: Vec3| {
        let p = view * p;
        let high = (0.5 * FOV_Y).tan() * -p.z;
        p.y.abs() < high && p.x.abs() < high * EXTENT[0] as f32 / EXTENT[1] as f32
    };
    for [a, b, c] in triangles.iter().filter(|t| seen(t[0])) {
        let faces = 0.5 * (b - a).cross(c - a).dot(out);
        whole += faces.abs();
        folded += (-faces).max(0.0);
        nearest = nearest.min(-a.dot(out));
        farthest = farthest.max(-a.dot(out));
    }
    // The ripples may tip over a triangle so thin that it has next to no area.
    assert!(folded < 1e-4 * whole, "{folded} of {whole} m2 are folded");
    assert!(farthest - nearest > 0.3, "{nearest} to {farthest}");
    site.close();
}

/// Of two layers that lie at the same points, pixels show each as often as it has a share of them,
/// under a texture filter that draws no random numbers too.
#[test]
fn a_ground_shows_each_of_its_layers_by_its_share() {
    let mut site = Site::new(|l| l);
    site.mixed = 0.3;
    let eye = DVec3::new(-20.0, 1.7, -3.0);
    let (seen, _) = site.look(eye, DVec3::new(30.0, 0.0, 4.0), 0.9, 4);
    let mut shown = [0; 2];
    for s in seen.iter().filter(|s| s.raster > 0.0) {
        let layer = REDS.iter().position(|red| (s.red - red).abs() < 0.01);
        shown[layer.unwrap_or_else(|| panic!("a pixel of neither layer: {}", s.red))] += 1;
    }
    let share = f64::from(shown[1]) / f64::from(shown[0] + shown[1]);
    assert!((share - 0.3).abs() < 0.02, "{shown:?}");
    site.close();
}
