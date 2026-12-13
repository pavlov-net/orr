//! The per-pixel mean of a still view's radiance over frames, summed in a scene-referred hook.

use orr_gpu::{
    Allocation, ComputePipeline, Device, GpuPtr, Hazards, MemoryKind, ShaderStage, SpecData, Stages,
};

use crate::shaders::accumulate;
use crate::{HookPass, Result};

/// What the hook leaves in the view's image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccumulatedImage {
    /// The frame's own radiance.
    Frame,
    /// The mean of the frames in the sum, pre-exposed again.
    Mean,
}

/// Sums a still view's radiance, divided by its pre-exposure, over frames, per pixel, in a
/// scene-referred hook. The sum starts after the first `skip` frames the hook runs in, while
/// exposure settles, and starts over when the extent changes. Frames in which the hook does not
/// run, as while the path kernels compile, do not count. A capture copies the sum into readback
/// memory in its frame, so frames stay in flight; [`Accumulator::take`] reads it once the frame
/// completes. [`Accumulator::reserve`] allocates that memory ahead, for frames that are timed.
pub struct Accumulator {
    gpu: &'static Device,
    pipeline: ComputePipeline,
    roots: Allocation<accumulate::Root>,
    slots: u64,
    image: AccumulatedImage,
    sum: Option<(Allocation<[f32; 4]>, [u32; 2])>,
    frames: u32,
    skip: u32,
    captures: Vec<Capture>,
    /// Readback memory [`Accumulator::reserve`] allocated, for the sum's extent.
    spare: Vec<Allocation<[f32; 4]>>,
}

struct Capture {
    frame: u64,
    frames: u32,
    size: [u32; 2],
    readback: Allocation<[f32; 4]>,
}

/// The mean of one capture.
#[derive(Clone, Debug)]
pub struct Accumulated {
    /// orr's frame id of the captured frame.
    pub frame: u64,
    /// Frames in the mean, the captured one included.
    pub frames: u32,
    /// The view's width and height in pixels.
    pub size: [u32; 2],
    /// Per pixel, rows top first: the frames' mean radiance, linear Rec.2020 in $\mathrm{cd/m^2}$.
    pub mean: Vec<[f32; 3]>,
}

impl Accumulator {
    /// An accumulator for a view rendered with `frames_in_flight`, whose sum starts after the
    /// first `skip` frames.
    pub fn new(
        gpu: &'static Device,
        frames_in_flight: u32,
        skip: u32,
        image: AccumulatedImage,
    ) -> Result<Self> {
        let stage = ShaderStage::new(gpu, &accumulate::MODULE, "main", SpecData::default())?;
        let pipeline = gpu.create_compute_pipeline(&stage, "accumulate")?;
        let slots = u64::from(frames_in_flight.max(1));
        let roots = gpu.gpu_malloc(MemoryKind::Upload, slots, "accumulate roots")?;
        Ok(Self {
            gpu,
            pipeline,
            roots,
            slots,
            image,
            sum: None,
            frames: 0,
            skip,
            captures: Vec::new(),
            spare: Vec::new(),
        })
    }

    /// Allocates the sum for `extent` and readback memory for `captures` captures at it, so
    /// that the frames that sum or capture allocate nothing. Allocating readback memory can
    /// take a host-visible block from the driver.
    pub fn reserve(&mut self, extent: [u32; 2], captures: u32) -> Result<()> {
        self.fit(extent)?;
        let texels = u64::from(extent[0]) * u64::from(extent[1]);
        for _ in 0..captures {
            self.spare.push(self.gpu.gpu_malloc(
                MemoryKind::Readback,
                texels,
                "radiance sum capture",
            )?);
        }
        Ok(())
    }

    /// Holds a sum for `extent`, a new one, which starts over, if it had none or another's.
    fn fit(&mut self, extent: [u32; 2]) -> Result<()> {
        if self.sum.as_ref().is_none_or(|(_, e)| *e != extent) {
            let texels = u64::from(extent[0]) * u64::from(extent[1]);
            let buffer = self
                .gpu
                .gpu_malloc(MemoryKind::DeviceLocal, texels, "radiance sum")?;
            self.sum = Some((buffer, extent));
            self.frames = 0;
            self.spare.clear();
        }
        Ok(())
    }

    /// Frames in the sum.
    pub fn frames(&self) -> u32 {
        self.frames
    }

    /// Starts the sum over after `skip` more frames, for a view that has changed.
    pub fn restart(&mut self, skip: u32) {
        self.frames = 0;
        self.skip = skip;
    }

    /// The scene-referred hook of frame `frame`, whose output extent is `extent`. With
    /// `capture`, the hook copies the sum after its add for [`Self::take`]; a skipped frame, or
    /// one whose hook does not run, captures nothing. Run the hook at most once.
    pub fn hook(
        &mut self,
        frame: u64,
        extent: [u32; 2],
        capture: bool,
    ) -> Result<impl FnMut(&mut HookPass<'_, '_>) + use<'_>> {
        self.fit(extent)?;
        // Reserved memory leaves the spares only in a hook that runs.
        let mut readback = if capture && self.skip == 0 && self.spare.is_empty() {
            let texels = u64::from(extent[0]) * u64::from(extent[1]);
            Some(
                self.gpu
                    .gpu_malloc(MemoryKind::Readback, texels, "radiance sum capture")?,
            )
        } else {
            None
        };
        let slot = frame % self.slots;
        let mut pending = capture;
        Ok(move |pass: &mut HookPass<'_, '_>| {
            assert_eq!(pass.extent, extent, "the hook's extent");
            if self.skip > 0 {
                self.skip -= 1;
                return;
            }
            if pending && readback.is_none() {
                readback = self.spare.pop();
            }
            pending = false;
            let sum = self.sum.as_ref().expect("radiance sum").0.gpu();
            self.roots.as_mut_slice().expect("accumulate roots")[slot as usize] =
                accumulate::Root {
                    view: pass.view,
                    sum,
                    capture: readback.as_ref().map_or(GpuPtr::NULL, Allocation::gpu),
                    image: pass.image,
                    width: pass.extent[0],
                    height: pass.extent[1],
                    frames: self.frames,
                    write_mean: u32::from(self.image == AccumulatedImage::Mean),
                    pad0: 0,
                };
            pass.cmd.begin_pass("accumulate", false);
            pass.cmd.dispatch(
                &self.pipeline,
                self.roots.gpu().offset(slot),
                [pass.extent[0].div_ceil(8), pass.extent[1].div_ceil(8), 1],
            );
            pass.cmd.end_pass();
            if readback.is_some() {
                pass.cmd
                    .barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
            }
            self.frames += 1;
            if let Some(readback) = readback.take() {
                self.captures.push(Capture {
                    frame,
                    frames: self.frames,
                    size: extent,
                    readback,
                });
            }
        })
    }

    /// Takes the captures of frames at or before `completed`, a frame whose work has
    /// completed, oldest first.
    pub fn take(&mut self, completed: u64) -> Vec<Accumulated> {
        let (mut done, pending): (Vec<Capture>, _) = std::mem::take(&mut self.captures)
            .into_iter()
            .partition(|c| c.frame <= completed);
        self.captures = pending;
        done.sort_by_key(|c| c.frame);
        done.into_iter()
            .map(|c| {
                let n = c.frames as f32;
                let sum = c.readback.as_slice().expect("readback memory");
                Accumulated {
                    frame: c.frame,
                    frames: c.frames,
                    size: c.size,
                    mean: sum.iter().map(|s| [s[0] / n, s[1] / n, s[2] / n]).collect(),
                }
            })
            .collect()
    }
}
