//! The per-pixel mean of a still view's radiance over frames, summed in a scene-referred hook or
//! after the view.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, GpuPtr, Hazards, MemoryKind, Recorded,
    ShaderStage, SpecData, Stages, StorageImageIndex, TextureIndex,
};
use orr_scene::ViewConstants;

use crate::shaders::accumulate;
use crate::{HookPass, Result};

/// Sums a still view's radiance, divided by its pre-exposure, over frames, per pixel: in a
/// scene-referred hook that shows their mean ([`Accumulator::hook`]), or after the view with its motion blur and depth of
/// field ([`Accumulator::add`]). The sum starts after the first `skip` frames that add to it, while
/// exposure settles, and starts over when the extent changes. Frames in which the hook does not
/// run, as while the path kernels compile, do not count. A capture copies the sum into readback
/// memory in its frame, so frames stay in flight; [`Accumulator::take`] reads it once the frame
/// completes. [`Accumulator::reserve`] allocates that memory ahead, for frames that are timed.
pub struct Accumulator {
    gpu: &'static Device,
    pipeline: ComputePipeline,
    roots: Allocation<accumulate::Root>,
    slots: u64,
    sum: Option<(Allocation<[f32; 4]>, [u32; 2])>,
    count: Recorded<Count>,
    captures: Vec<Capture>,
    /// Readback memory [`Accumulator::reserve`] allocated, for the sum's extent.
    spare: Vec<Allocation<[f32; 4]>>,
}

/// The frames in the sum, and how many more stay out of it first.
#[derive(Clone, Copy)]
struct Count {
    frames: u32,
    skip: u32,
}

struct Capture {
    frame: u64,
    frames: u32,
    size: [u32; 2],
    readback: Allocation<[f32; 4]>,
    /// Its frame was lost, which copied nothing.
    lost: Arc<AtomicBool>,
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
    pub fn new(gpu: &'static Device, frames_in_flight: u32, skip: u32) -> Result<Self> {
        let stage = ShaderStage::new(gpu, &accumulate::MODULE, "main", SpecData::default())?;
        let pipeline = gpu.create_compute_pipeline(&stage, "accumulate")?;
        let slots = u64::from(frames_in_flight.max(1));
        let roots = gpu.gpu_malloc(MemoryKind::Upload, slots, "accumulate roots")?;
        Ok(Self {
            gpu,
            pipeline,
            roots,
            slots,
            sum: None,
            count: Recorded::new(Count { frames: 0, skip }),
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
            self.count.set(|c| c.frames = 0);
            self.spare.clear();
        }
        Ok(())
    }

    /// Frames in the sum. One that was lost is not.
    pub fn frames(&self) -> u32 {
        self.count.get().frames
    }

    /// Starts the sum over after `skip` more frames, for a view that has changed.
    pub fn restart(&mut self, skip: u32) {
        self.count.set(|c| *c = Count { frames: 0, skip });
    }

    /// The scene-referred hook of frame `frame`, whose output extent is `extent`: it leaves the mean
    /// of the frames in the sum, pre-exposed again, in the view's image. With `capture`, it copies
    /// the sum after its add for [`Self::take`]; a skipped frame, or one whose hook does not run,
    /// captures nothing. Run the hook at most once.
    pub fn hook(
        &mut self,
        frame: u64,
        extent: [u32; 2],
        capture: bool,
    ) -> Result<impl FnMut(&mut HookPass<'_, '_>) + use<'_>> {
        self.ready(extent, capture)?;
        Ok(move |pass: &mut HookPass<'_, '_>| {
            assert_eq!(pass.extent, extent, "the hook's extent");
            let (image, radiance) = (pass.image, TextureIndex::NONE);
            self.record(pass.cmd, frame, image, radiance, pass.view, capture);
        })
    }

    /// Adds what a view of `frame` ended with: its `radiance` with motion blur and depth of field,
    /// at output extent `extent`, and its `view` constants. Record it once a frame after the view, on
    /// the list its output passes are on, for a view that keeps its radiance and isn't compiling.
    /// With `capture`, it copies the sum after its add for [`Self::take`]; a skipped frame captures
    /// nothing. The radiance stays as it is.
    pub fn add(
        &mut self,
        list: &mut CommandList<'_>,
        frame: u64,
        radiance: TextureIndex,
        view: GpuPtr<ViewConstants>,
        extent: [u32; 2],
        capture: bool,
    ) -> Result<()> {
        self.ready(extent, capture)?;
        let image = StorageImageIndex::NONE;
        self.record(list, frame, image, radiance, view, capture);
        // The next frame's add reads the sum.
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        Ok(())
    }

    /// Holds a sum for `extent`, and memory for a frame's `capture` of it.
    fn ready(&mut self, extent: [u32; 2], capture: bool) -> Result<()> {
        self.fit(extent)?;
        if capture && self.count.get().skip == 0 && self.spare.is_empty() {
            self.reserve(extent, 1)?;
        }
        Ok(())
    }

    /// Adds a hook's `image`, which it leaves the mean in, or else `radiance` to the sum, or skips
    /// the frame; with `capture` copies the sum to reserved memory.
    fn record(
        &mut self,
        list: &mut CommandList<'_>,
        frame: u64,
        image: StorageImageIndex,
        radiance: TextureIndex,
        view: GpuPtr<ViewConstants>,
        capture: bool,
    ) {
        let count = self.count.record(list);
        if count.skip > 0 {
            count.skip -= 1;
            return;
        }
        let readback = capture.then(|| self.spare.pop().expect("capture memory"));
        let (sum, [width, height]) = self.sum.as_ref().expect("radiance sum");
        let slot = frame % self.slots;
        self.roots.as_mut_slice().expect("accumulate roots")[slot as usize] = accumulate::Root {
            view,
            sum: sum.gpu(),
            capture: readback.as_ref().map_or(GpuPtr::NULL, Allocation::gpu),
            image,
            radiance,
            width: *width,
            height: *height,
            frames: count.frames,
            _pad0: 0,
        };
        list.begin_pass("accumulate", false);
        list.dispatch(
            &self.pipeline,
            self.roots.gpu().offset(slot),
            [width.div_ceil(8), height.div_ceil(8), 1],
        );
        list.end_pass();
        count.frames += 1;
        if let Some(readback) = readback {
            list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
            let lost = Arc::default();
            list.when_lost(&lost);
            self.captures.push(Capture {
                frame,
                frames: count.frames,
                size: [*width, *height],
                readback,
                lost,
            });
        }
    }

    /// Takes the captures of frames at or before `completed`, a frame whose work has
    /// completed, oldest first.
    pub fn take(&mut self, completed: u64) -> Vec<Accumulated> {
        let (mut done, pending): (Vec<Capture>, _) = std::mem::take(&mut self.captures)
            .into_iter()
            .partition(|c| c.frame <= completed);
        self.captures = pending;
        done.retain(|c| !c.lost.load(Ordering::Relaxed));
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
