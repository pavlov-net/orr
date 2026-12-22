//! Reads of the water at points, for what floats on it or must stay above it.

use orr::Result;
use orr::gpu::{
    Allocation, ComputePipeline, Device, Hazards, MemoryKind, ShaderStage, SpecData, Stages,
};
use orr::math::{DVec2, Vec2};
use orr::scene::SceneCompute;

use crate::shaders::query::{MODULE, Root};
use crate::{OceanSample, OceanState};

/// One frame's samples.
#[derive(Clone, Debug)]
pub struct OceanQuery {
    /// The frame they were recorded into.
    pub frame: u64,
    /// Seconds the sea had run for ([`OceanState::time`]).
    pub time: f64,
    /// The points of the water's [`Chart`](crate::Chart) asked for, m.
    pub points: Vec<DVec2>,
    /// The water above each point.
    pub samples: Vec<OceanSample>,
}

struct Pending {
    frame: u64,
    time: f64,
    points: Vec<DVec2>,
    samples: Allocation<OceanSample>,
}

/// Queries of an ocean's surface: recorded into frames, read once each frame completes, a
/// frame or more after it was asked. [`OceanSample::velocity`] carries a sample over that
/// time.
pub struct OceanQueries {
    pipeline: ComputePipeline,
    capacity: u32,
    pending: Vec<Pending>,
    free: Vec<Allocation<OceanSample>>,
}

impl OceanQueries {
    /// Queries of up to `capacity` points a frame.
    pub fn new(device: &Device, capacity: u32) -> Result<Self> {
        let stage = ShaderStage::new(device, &MODULE, "main", SpecData::default())?;
        Ok(Self {
            pipeline: device.create_compute_pipeline(&stage, "ocean query")?,
            capacity,
            pending: Vec::new(),
            free: Vec::new(),
        })
    }

    /// Records the read of `ocean` at `points` of its chart into frame `frame`, after the frame's
    /// [`OceanState::record`].
    pub fn record(
        &mut self,
        device: &Device,
        cx: &mut SceneCompute<'_, '_>,
        ocean: &OceanState,
        frame: u64,
        points: &[DVec2],
    ) -> Result<()> {
        assert!(
            points.len() <= self.capacity as usize,
            "at most {} points a frame",
            self.capacity
        );
        if points.is_empty() {
            return Ok(());
        }
        let samples = match self.free.pop() {
            Some(s) => s,
            None => device.gpu_malloc(
                MemoryKind::Readback,
                u64::from(self.capacity),
                "ocean samples",
            )?,
        };
        let at: Vec<[f32; 2]> = points
            .iter()
            .map(|&p| Vec2::to_array(&(p - ocean.here()).as_vec2()))
            .collect();
        let root = cx.put_root(&Root {
            ocean: ocean.block(),
            points: cx.put_slice(&at)?.cast(),
            samples: samples.gpu(),
            count: points.len() as u32,
            _pad0: 0,
        })?;
        cx.cmd.begin_pass("ocean query", false);
        cx.cmd.dispatch(
            &self.pipeline,
            root,
            [(points.len() as u32).div_ceil(64), 1, 1],
        );
        cx.cmd
            .barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
        cx.cmd.end_pass();
        self.pending.push(Pending {
            frame,
            time: ocean.time(),
            points: points.to_vec(),
            samples,
        });
        Ok(())
    }

    /// Takes the queries of frames at or before `completed`, a frame whose work has completed,
    /// oldest first.
    pub fn take(&mut self, completed: u64) -> Vec<OceanQuery> {
        let (done, pending): (Vec<_>, _) = std::mem::take(&mut self.pending)
            .into_iter()
            .partition(|p| p.frame <= completed);
        self.pending = pending;
        done.into_iter()
            .map(|p| {
                let samples =
                    p.samples.as_slice().expect("readback memory")[..p.points.len()].to_vec();
                self.free.push(p.samples);
                OceanQuery {
                    frame: p.frame,
                    time: p.time,
                    points: p.points,
                    samples,
                }
            })
            .collect()
    }
}
