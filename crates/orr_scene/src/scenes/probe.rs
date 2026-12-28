//! Recording pixel probes into a frame and reading them back.

use orr_gpu::{CommandList, Hazards, MemoryKind, ShaderStage, SpecData, Stages};

use super::{Core, Frame, PoolBytes, Scenes};
use crate::probe::{self, PendingProbe, PixelProbe, ProbeContext, ProbeSettings, ProbeView};
use crate::raster::thread_grid;
use crate::shaders::pixel_probe::{MODULE, ProbeGpu, ProbeRoot};
use crate::view::{RasterView, ViewHistoryId};
use crate::{DetailStats, Error, Result};

impl Core {
    /// The probe's pipelines, made at the first probe from `kernels`' module of the probe.
    fn probe_pipelines(
        &mut self,
        device: &orr_gpu::Device,
        kernels: &orr_gpu::KernelSet,
    ) -> Result<&[orr_gpu::ComputePipeline; 3]> {
        if self.probe.is_none() {
            let module = kernels.module(&MODULE)?;
            let make = |entry: &str| -> Result<orr_gpu::ComputePipeline> {
                let stage = ShaderStage::new(device, module, entry, SpecData::default())?;
                Ok(device.create_compute_pipeline(&stage, module.name)?)
            };
            self.probe = Some([make("probe")?, make("lists")?, make("requests")?]);
        }
        Ok(self.probe.as_ref().expect("made above"))
    }

    /// Records what the traversal feedback of `frame`, recorded before, kept of the requests its
    /// probes report.
    pub(super) fn record_probe_requests(&self, list: &mut CommandList<'_>, frame: u64) {
        let Some([.., requests]) = &self.probe else {
            return;
        };
        let probes = self.histories.iter().flatten().flat_map(|h| &h.probes);
        for p in probes.filter(|p| p.context.frame == frame) {
            list.dispatch(requests, p.root, [1, 1, 1]);
            list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
        }
    }
}

impl Frame<'_> {
    /// Records a probe of render pixel `pixel` of `view`, a view this frame's
    /// [`Frame::raster_view`] rendered, before its render enters a step past
    /// [`crate::ViewStep::Transparency`], which may take the memory of the visibility buffer and
    /// the G-buffer. [`Scenes::probes`] returns it once the frame has completed. Fails with
    /// [`Error::NotListed`] for a view of a scene the frame does not list.
    pub fn probe(&mut self, view: &RasterView, pixel: [u32; 2]) -> Result<()> {
        self.ensure_updated()?;
        let device = self.device;
        let frame = self.id;
        let core = &mut *self.core;
        let desc = core
            .histories
            .get(view.history.0 as usize)
            .and_then(Option::as_ref)
            .and_then(|h| h.previous)
            .ok_or(Error::UnknownViewHistory(view.history))?;
        let (foci, rt_scale) = {
            let cpu = core.scene(desc.scene)?.cpu.lock().unwrap();
            let foci = cpu.foci.clone();
            let rt_scale = cpu
                .cuts
                .as_ref()
                .and_then(|c| c.rt_scale(frame))
                .ok_or(Error::NotListed(desc.scene))?;
            (foci, rt_scale)
        };
        let memory_scale = core.memory.scale();
        let (visible_scale, hidden_scale) = core.detail_scales();
        let pools = PoolBytes::new(device, &core.budgets);
        let context = ProbeContext {
            frame,
            pixel,
            view: ProbeView {
                position: desc.position,
                rotation: desc.rotation,
                fov_y: desc.projection.fov_y,
                render_extent: desc.render_extent.to_array(),
                output_extent: desc.output_extent.to_array(),
                jitter: desc.jitter.to_array(),
                mip_bias: desc.mip_bias,
            },
            detail: DetailStats {
                memory_scale,
                visible_scale,
                hidden_scale,
                rt_scale,
                ..core.stats.detail
            },
            residency: *core.mounts.streaming.stats(),
            settings: ProbeSettings {
                raster_error_pixels: core.raster_error_pixels,
                rt_error_pixels: core.rt_error_pixels,
                culled_error_scale: core.culled_error_scale,
                rt_merge_pixels: core.rt_merge_pixels,
                software_raster_pixels: core.software_raster_pixels,
                mesh_pool: pools.mesh,
                texture_pool: pools.textures,
            },
            foci,
        };
        let readback = device.gpu_malloc::<ProbeGpu>(MemoryKind::Readback, 1, "pixel probe")?;
        let root = core.windows[core.window].put_root(
            device,
            &ProbeRoot {
                scene: view.scene,
                view: view.view,
                raster: view.raster,
                out: readback.gpu(),
                pixel_x: pixel[0],
                pixel_y: pixel[1],
                // The thresholds the frame's traversal takes (`CutInputs`).
                raster_pixels: core.raster_error_pixels * visible_scale,
                rt_pixels: core.rt_error_pixels * visible_scale,
                culled_scale: core.culled_error_scale * hidden_scale,
                gather_scale: rt_scale,
                merge_pixels: core.rt_merge_pixels,
                _pad: 0,
            },
        )?;
        let entries = core
            .histories
            .get(view.history.0 as usize)
            .and_then(Option::as_ref)
            .and_then(|h| h.lists.as_ref())
            .map_or_default(|l| l.sizes().visible_clusters);
        let [probe, lists, _] = core.probe_pipelines(device, self.kernels)?;
        let list = self.list.as_mut().expect("frame list");
        list.begin_pass("pixel probe", false);
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        list.dispatch(probe, root, [1, 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        list.dispatch(lists, root, thread_grid(entries));
        list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
        list.end_pass();
        core.mounts.streaming.note_outcomes(true);
        let history = core.histories[view.history.0 as usize]
            .as_mut()
            .expect("found above");
        history.probes.push(PendingProbe {
            readback,
            root,
            context,
        });
        Ok(())
    }
}

impl Scenes {
    /// Takes the probes of view `history` of frames at or before `completed`, a frame whose
    /// work has completed ([`crate::FrameStats::frame`]), oldest first.
    pub fn probes(&mut self, history: ViewHistoryId, completed: u64) -> Vec<PixelProbe> {
        let core = &mut self.core;
        let Some(h) = core
            .histories
            .get_mut(history.0 as usize)
            .and_then(Option::as_mut)
        else {
            return Vec::new();
        };
        let (done, pending): (Vec<PendingProbe>, _) = std::mem::take(&mut h.probes)
            .into_iter()
            .partition(|p| p.context.frame <= completed);
        h.probes = pending;
        let read_at = core.next_frame - 1;
        let out = done
            .iter()
            .map(|p| probe::resolve(p, &core.mounts, read_at))
            .collect();
        let waiting = core
            .histories
            .iter()
            .flatten()
            .any(|h| !h.probes.is_empty());
        core.mounts.streaming.note_outcomes(waiting);
        out
    }
}
