//! Reads of the water at points, for what floats on it or must stay above it.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use orr::gpu::{Allocation, Device, Hazards, MemoryKind, Stages};
use orr::scene::SceneCompute;
use orr_math::DVec2;

use super::{OceanState, Pipelines};
use crate::gpu::OceanSample;
use crate::shaders::ocean::query::Root;
use crate::{Error, Result};

/// One frame's samples.
#[derive(Clone, Debug)]
pub struct OceanQuery {
    /// The frame they were recorded into.
    pub frame: u64,
    /// Seconds the sea had run for ([`OceanState::time`]).
    pub time: f64,
    /// The points of the water's [`Chart`](super::Chart) asked for, m.
    pub points: Vec<DVec2>,
    /// The water above each point.
    pub samples: Vec<OceanSample>,
}

struct Pending {
    frame: u64,
    time: f64,
    points: Vec<DVec2>,
    samples: Allocation<OceanSample>,
    /// Its frame was lost, which wrote no samples.
    lost: Arc<AtomicBool>,
}

/// Queries of an ocean's surface: recorded into frames, read once each frame completes, a
/// frame or more after it was asked. [`OceanSample::velocity`] carries a sample over that
/// time.
pub struct OceanQueries {
    pipelines: Pipelines,
    capacity: u32,
    pending: Vec<Pending>,
    free: Vec<Allocation<OceanSample>>,
}

impl OceanQueries {
    /// Queries of up to `capacity` points a frame.
    pub fn new(pipelines: Pipelines, capacity: u32) -> Self {
        Self {
            pipelines,
            capacity,
            pending: Vec::new(),
            free: Vec::new(),
        }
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
        if points.len() > self.capacity as usize {
            return Err(Error::Capacity {
                what: "points of an ocean's queries",
                capacity: self.capacity,
            });
        }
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
            .map(|&p| (p - ocean.here()).as_vec2().to_array())
            .collect();
        let root = cx.put_root(&Root {
            ocean: ocean.block(),
            points: cx.put_slice(&at)?.cast(),
            samples: samples.gpu(),
            count: points.len() as u32,
            _pad0: 0,
        })?;
        let lost = Arc::default();
        cx.cmd.when_lost(&lost);
        cx.cmd.begin_pass("ocean query", false);
        cx.cmd.dispatch(
            cx.pipeline(self.pipelines.query),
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
            lost,
        });
        Ok(())
    }

    /// Takes the queries of frames at or before `completed`, a frame whose work has completed,
    /// oldest first. A frame that was lost gives none.
    pub fn take(&mut self, completed: u64) -> Vec<OceanQuery> {
        let (done, pending): (Vec<_>, _) = std::mem::take(&mut self.pending)
            .into_iter()
            .partition(|p| p.frame <= completed);
        self.pending = pending;
        done.into_iter()
            .filter_map(|p| {
                let all = p.samples.as_slice().expect("readback memory");
                let query = (!p.lost.load(Ordering::Relaxed)).then(|| OceanQuery {
                    frame: p.frame,
                    time: p.time,
                    samples: all[..p.points.len()].to_vec(),
                    points: p.points,
                });
                self.free.push(p.samples);
                query
            })
            .collect()
    }
}
