//! The clouds area: a scene with a planet's atmosphere and clouds, and the probe
//! kernels that read them back.

use std::path::Path;
use std::sync::OnceLock;

use orr::gpu::{
    ComputePipeline, GpuPtr, Hazards, MemoryKind, QueueKind, ShaderStage, SpecData, Stages,
};
use orr::scene::{FocusPoint, FrameTime, Light, RendererDesc, SceneDesc, SceneId};
use orr::{FrameDesc, Renderer};
use orr_atmosphere::presets::solar_disc;
use orr_atmosphere::{Atmosphere, AtmosphereState};
use orr_clouds::{CloudState, Clouds, CloudsGpu, Ground};
use orr_math::{DVec3, Vec3};
use orr_scene::testing::{device, read_buffer, wait};

/// Generated kernel modules and types of the area's Slang.
pub mod shaders {
    include!(concat!(env!("OUT_DIR"), "/clouds/orr_shaders.rs"));
}

/// orr's kernels with `CloudySky` linked as the environment and `CloudyAir` as the medium.
pub mod linked {
    include!(concat!(env!("OUT_DIR"), "/clouds/linked/orr_kernels.rs"));
}

use shaders::probe::{MODULE, Root};

/// The Earth defaults with its planet top at the origin.
pub fn earth() -> Atmosphere {
    Atmosphere::earth(DVec3::ZERO, Vec3::Y)
}

/// [`earth`] with next to no air over a black ground, which leaves the clouds alone with the sun.
pub fn airless() -> Atmosphere {
    let mut a = earth();
    a.rayleigh.density *= 1e-6;
    a.aerosol.optical_depth_550 *= 1e-6;
    a.ozone.column *= 1e-6;
    a.ground_albedo = Vec3::ZERO;
    a.night_background = false;
    a
}

/// The unit direction at `elevation` degrees over the horizon at the origin, toward +x turned by
/// `azimuth` degrees to +z.
pub fn dir(elevation: f64, azimuth: f64) -> DVec3 {
    let (e, a) = (elevation.to_radians(), azimuth.to_radians());
    DVec3::new(e.cos() * a.cos(), e.sin(), e.cos() * a.sin())
}

/// A scene of one planet under one sun with a frame rendered: its clouds' maps are made for it.
pub struct Rig {
    _renderer: Renderer,
    _scene: SceneId,
    _sky: AtmosphereState,
    clouds: CloudState,
    /// The world position of the frame's render origin.
    origin: DVec3,
}

impl Rig {
    pub fn new(atmosphere: &Atmosphere, clouds: &Clouds, to_sun: DVec3, focus: DVec3) -> Self {
        Self::with(atmosphere, clouds, to_sun, focus, false, None, &[0.0])
    }

    /// [`new`](Self::new), whose kernels march the clouds exactly.
    pub fn exact(atmosphere: &Atmosphere, clouds: &Clouds, to_sun: DVec3) -> Self {
        Self::with(atmosphere, clouds, to_sun, DVec3::ZERO, true, None, &[0.0])
    }

    /// [`new`](Self::new) under the zenith's sun, with the clouds' clock at `clock` s.
    pub fn at_clock(atmosphere: &Atmosphere, clouds: &Clouds, clock: f64) -> Self {
        Self::with(
            atmosphere,
            clouds,
            DVec3::Y,
            DVec3::ZERO,
            false,
            None,
            &[clock],
        )
    }

    /// [`at_clock`](Self::at_clock) after a frame at each of `clocks` in turn.
    pub fn at_clocks(atmosphere: &Atmosphere, clouds: &Clouds, clocks: &[f64]) -> Self {
        Self::with(
            atmosphere,
            clouds,
            DVec3::Y,
            DVec3::ZERO,
            false,
            None,
            clocks,
        )
    }

    /// [`new`](Self::new) over `ground`, with a frame at each of `clocks` in turn.
    pub fn over(
        atmosphere: &Atmosphere,
        clouds: &Clouds,
        to_sun: DVec3,
        ground: &Ground<'_>,
        clocks: &[f64],
    ) -> Self {
        Self::kept(atmosphere, clouds, to_sun, ground, None, clocks)
    }

    /// [`over`](Self::over), with the store of settled air in `store`.
    pub fn kept(
        atmosphere: &Atmosphere,
        clouds: &Clouds,
        to_sun: DVec3,
        ground: &Ground<'_>,
        store: Option<&Path>,
        clocks: &[f64],
    ) -> Self {
        let ground = Some((ground, store));
        Self::with(
            atmosphere,
            clouds,
            to_sun,
            DVec3::ZERO,
            false,
            ground,
            clocks,
        )
    }

    fn with(
        atmosphere: &Atmosphere,
        clouds: &Clouds,
        to_sun: DVec3,
        focus: DVec3,
        exact: bool,
        ground: Option<(&Ground<'_>, Option<&Path>)>,
        clocks: &[f64],
    ) -> Self {
        let desc = RendererDesc {
            kernels: &linked::KERNELS,
            ..RendererDesc::default()
        };
        let mut renderer = Renderer::new(device(), desc).unwrap();
        let scene = renderer
            .create_scene(&SceneDesc::default(), &Default::default())
            .unwrap();
        let mut sky = AtmosphereState::new(device(), atmosphere, 0).unwrap();
        let mut state = CloudState::new(device(), &sky, clouds).unwrap();
        state.set_exact(exact);
        if let Some((ground, store)) = ground {
            state.set_ground(ground).unwrap();
            if let Some(dir) = store {
                state.set_air_store(dir);
            }
        }
        let listed = [scene];
        let mut root = None;
        for (i, clock) in clocks.iter().enumerate() {
            state.set_clock(*clock);
            let mut f = renderer
                .begin_frame(FrameDesc {
                    time: FrameTime {
                        absolute: 0.0,
                        delta: 1.0 / 60.0,
                    },
                    scenes: &listed,
                    display: None,
                })
                .unwrap();
            f.add_focus(scene, FocusPoint::new(focus, 1000.0)).unwrap();
            if i == 0 {
                let mut w = f.scene(scene).unwrap();
                let sun = w
                    .add_light(&Light::Directional(solar_disc(to_sun.as_vec3())))
                    .unwrap();
                sky.set_lights(&[sun]);
                sky.skip_fades();
                w.set_environment(state.data());
                w.set_medium(state.data());
            }
            f.update_scenes(&mut |cx| {
                root = Some(cx.root);
                sky.record(cx, &[]).unwrap();
                state.record(cx, atmosphere).unwrap();
            })
            .unwrap();
            wait(f.end().unwrap());
        }
        let [x, y, z, shift] = read_buffer(root.unwrap(), 1)[0].origin_cell;
        Self {
            _renderer: renderer,
            _scene: scene,
            _sky: sky,
            clouds: state,
            origin: DVec3::new(x.into(), y.into(), z.into()) * 2f64.powi(shift),
        }
    }

    /// The world position `p` in the frame's render space.
    pub fn render(&self, p: DVec3) -> Vec3 {
        (p - self.origin).as_vec3()
    }

    /// Runs probe kernel `entry` over `input`, with `eye` and `width` as its root's `eye`.
    pub fn probe(
        &self,
        entry: &str,
        input: &[[f32; 4]],
        eye: Vec3,
        width: f32,
        batch: u32,
    ) -> Vec<[f32; 4]> {
        let d = device();
        let n = input.len() as u64;
        let mut upload = d
            .gpu_malloc::<[f32; 4]>(MemoryKind::Upload, n, "probe input")
            .unwrap();
        upload.as_mut_slice().unwrap().copy_from_slice(input);
        let output = d
            .gpu_malloc::<[f32; 4]>(MemoryKind::DeviceLocal, n, "probe output")
            .unwrap();
        let mut root = d
            .gpu_malloc::<Root>(MemoryKind::Upload, 1, "probe root")
            .unwrap();
        let clouds: GpuPtr<CloudsGpu> = self.clouds.data();
        root.as_mut_slice().unwrap()[0] = Root {
            clouds,
            input: upload.gpu(),
            output: output.gpu(),
            count: n as u32,
            batch,
            eye: eye.extend(width).to_array(),
        };
        let render = d.queue(QueueKind::Render).unwrap();
        let mut list = render.command_list().unwrap();
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        list.dispatch(pipeline(entry), root.gpu(), [(n as u32).div_ceil(64), 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        wait(render.submit(vec![list], &[]).unwrap());
        read_buffer(output.gpu(), n)
    }
}

fn pipeline(entry: &str) -> &'static ComputePipeline {
    static PIPELINES: OnceLock<Vec<(String, ComputePipeline)>> = OnceLock::new();
    let all = PIPELINES.get_or_init(|| {
        MODULE
            .entry_points
            .iter()
            .map(|e| {
                let name = e.name.to_str().unwrap();
                let stage = ShaderStage::new(device(), &MODULE, name, SpecData::default()).unwrap();
                let p = device().create_compute_pipeline(&stage, name).unwrap();
                (name.to_owned(), p)
            })
            .collect()
    });
    &all.iter().find(|(n, _)| n == entry).unwrap().1
}
