//! The ocean area: a scene with one ocean and frames that advance it.

use crate::gpu::{device, wait};
use crate::renderer::renderer_desc;
use orr::{Frame, FrameDesc, Renderer};
use orr_math::{DVec3, Quat, UVec2, Vec2};
use orr_scene::{
    FocusPoint, FrameTime, Lens, Projection, RasterView, RendererDesc, SceneCompute, SceneDesc,
    SceneId, TextureFilter, ViewDesc, ViewHistoryId,
};
use orr_terrain::ocean::{Ocean, OceanState, Pipelines};

/// orr's and orr_terrain's kernels with the area's land, `OceanDisplacement` and `OceanSurface` linked.
pub mod linked {
    include!(concat!(env!("OUT_DIR"), "/ocean/linked/orr_kernels.rs"));
}

/// The area's own kernels.
#[allow(dead_code, unreachable_pub, reason = "generated")]
pub mod kernels {
    include!(concat!(env!("OUT_DIR"), "/ocean/orr_shaders.rs"));
}

const EXTENT: [u32; 2] = [256, 256];
const FOV_Y: f32 = 0.9;

/// A renderer whose kernels link the ocean, one scene and one ocean.
pub struct Rig {
    pub renderer: Renderer,
    pub pipelines: Pipelines,
    pub scene: SceneId,
    pub history: ViewHistoryId,
    pub ocean: OceanState,
    /// Frames begun.
    pub frames: u32,
    /// The frames that follow are lost: dropped once recorded.
    pub lose: bool,
    seconds: f64,
}

impl Rig {
    pub fn new(ocean: &Ocean) -> Self {
        let desc = RendererDesc {
            kernels: &linked::KERNELS,
            ..renderer_desc()
        };
        let mut renderer = Renderer::new(device(), desc).unwrap();
        let scene = renderer
            .create_scene(&SceneDesc::default(), &Default::default())
            .unwrap();
        let history = renderer.create_view_history().unwrap();
        let pipelines = Pipelines::new(&mut renderer).unwrap();
        Self {
            renderer,
            pipelines,
            scene,
            history,
            ocean: OceanState::new(device(), pipelines, ocean).unwrap(),
            frames: 0,
            lose: false,
            seconds: 0.0,
        }
    }

    /// One frame that advances the ocean by `dt` seconds; waits for it.
    pub fn frame(&mut self, dt: f32) {
        self.frame_with(dt, None, &mut |_, _| {}, &mut |_, _| {});
    }

    /// One frame: `write` before the scenes update, then the ocean advanced by `dt` seconds
    /// and `compute` at the scene compute point, then a view from `eye` straight down where
    /// there is one. Waits for the frame.
    pub fn frame_with(
        &mut self,
        dt: f32,
        eye: Option<DVec3>,
        write: &mut dyn FnMut(&mut Frame<'_>, &mut OceanState),
        compute: &mut dyn FnMut(&mut SceneCompute<'_, '_>, &OceanState),
    ) -> Option<RasterView> {
        self.seconds += f64::from(dt);
        self.frames += 1;
        let listed = [self.scene];
        let mut f = self
            .renderer
            .begin_frame(FrameDesc {
                time: FrameTime {
                    absolute: self.seconds,
                    delta: dt,
                },
                scenes: &listed,
                display: None,
            })
            .unwrap();
        f.add_focus(
            self.scene,
            FocusPoint::new(eye.unwrap_or(DVec3::ZERO), EXTENT[1] as f32 / FOV_Y),
        )
        .unwrap();
        write(&mut f, &mut self.ocean);
        let ocean = &mut self.ocean;
        f.update_scenes(&mut |cx| {
            ocean.record(cx, dt).unwrap();
            compute(cx, ocean);
        })
        .unwrap();
        let view = eye.map(|eye| {
            f.raster_view(&ViewDesc {
                scene: self.scene,
                history: self.history,
                position: eye,
                // Down, with -z up the image.
                rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                projection: Projection::Centered {
                    fov_y: FOV_Y,
                    near: 0.05,
                },
                lens: Lens::default(),
                render_extent: UVec2::from(EXTENT),
                output_extent: UVec2::from(EXTENT),
                jitter: Vec2::ZERO,
                camera_cut: self.frames <= 2,
                mip_bias: 0.0,
                texture_filter: TextureFilter::Hardware,
                sample_index: self.frames,
                seed: 0,
            })
            .unwrap()
        });
        if !self.lose {
            wait(f.end().unwrap());
        }
        view
    }
}

/// Level `level` of `t` as rows of `channels` floats per texel.
pub fn read(t: &orr::gpu::Texture, level: u32, channels: usize) -> Vec<f32> {
    use orr::gpu::{Format, TextureRegion};
    let size = t.desc().extent[0] >> level;
    let bytes = crate::gpu::read_texture(
        t,
        &TextureRegion {
            mip: level,
            base_layer: 0,
            layers: 1,
            offset: [0; 3],
            extent: [size, size, 1],
        },
    );
    let out: Vec<f32> = match t.desc().format {
        Format::Rgba32Float => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        _ => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_le_bytes(*b).to_f32())
            .collect(),
    };
    assert_eq!(out.len(), (size * size) as usize * channels);
    out
}
