//! An offscreen display's side of the present thread: each frame's image composed as for a
//! swapchain and read back.

use std::sync::mpsc::{self, Receiver, Sender};

use half::f16;
use orr_gpu::{
    Allocation, CommandList, Device, GpuPtr, Hazards, MemoryKind, OutputFormat, Queue, Stages,
    TextureIndex, TextureRegion, TimelinePoint,
};

use super::{Screenshot, Srgb8Image};
use crate::passes::ComposeKernel;
use crate::present::{Encoded, Job, encoded};
use crate::{ComposePass, ComposeRoot, ComposeSource, ResolvedDisplay};

/// A frame's image from an [offscreen display](crate::Display::offscreen), as a window would have
/// shown it. Drop it to let the display reuse its memory.
pub struct DisplayImage {
    /// orr's frame id of the frame it shows.
    pub frame: u64,
    /// Its width and height in pixels.
    pub size: [u32; 2],
    /// What its pixels are encoded for.
    pub display: ResolvedDisplay,
    /// `Some` until dropped.
    memory: Option<Allocation<u8>>,
    free: Sender<Allocation<u8>>,
}

impl DisplayImage {
    /// The signal, rows from the top with nothing between them: BGRA8 for
    /// [`OutputFormat::Sdr`], 10 bits each of red, green and blue from the lowest bit up for
    /// [`OutputFormat::Hdr10Pq`], and four half floats for [`OutputFormat::ScRgb`].
    pub fn signal(&self) -> &[u8] {
        let memory = self.memory.as_ref().expect("held until dropped");
        let bytes = signal_bytes(self.size, self.display.encoding);
        &memory.as_slice().expect("readback memory")[..bytes as usize]
    }

    /// The image in 8-bit sRGB, which an SDR display's signal is already. Others clip at paper white.
    pub fn srgb8(&self) -> Srgb8Image {
        if self.display.encoding != OutputFormat::Sdr {
            return self.screenshot().srgb8();
        }
        let texels = self.signal().as_chunks::<4>().0.iter();
        Srgb8Image {
            size: self.size,
            rgba: texels.flat_map(|&[b, g, r, _]| [r, g, b, 255]).collect(),
        }
    }

    /// The image as a screenshot that [excludes nothing](crate::ScreenshotRequest::Display), in the
    /// signal's precision.
    pub fn screenshot(&self) -> Screenshot {
        let white = f64::from(self.display.signal_white_nits);
        let signal = self.signal();
        let rgba = match self.display.encoding {
            OutputFormat::Sdr => (signal.as_chunks::<4>().0.iter())
                .flat_map(|&[b, g, r, _]| {
                    let [r, g, b] = [r, g, b].map(orr_color::srgb8_decode);
                    [r, g, b, 1.0]
                })
                .collect(),
            OutputFormat::Hdr10Pq => (signal.as_chunks::<4>().0.iter())
                .flat_map(|&texel| {
                    let texel = u32::from_le_bytes(texel);
                    let [r, g, b] = [0, 10, 20].map(|shift| {
                        let code = (texel >> shift) & 1023;
                        (orr_color::pq_decode(f64::from(code) / 1023.0) / white) as f32
                    });
                    [r, g, b, 1.0]
                })
                .collect(),
            OutputFormat::ScRgb => (signal.as_chunks::<8>().0.iter())
                .flat_map(|t| {
                    let [r, g, b] = [0, 2, 4].map(|i| {
                        let nits = f64::from(f16::from_le_bytes([t[i], t[i + 1]]))
                            * orr_color::SCRGB_WHITE_NITS;
                        (nits / white) as f32
                    });
                    [r, g, b, 1.0]
                })
                .collect(),
        };
        Screenshot {
            frame: self.frame,
            size: self.size,
            rgba,
            scene_referred: false,
            primaries: self.display.primaries(),
            paper_white_nits: self.display.signal_white_nits,
            hdr: self.display.encoding != OutputFormat::Sdr,
        }
    }
}

impl Drop for DisplayImage {
    fn drop(&mut self) {
        if let Some(memory) = self.memory.take() {
            // The display may be gone, and then the memory goes too.
            let _ = self.free.send(memory);
        }
    }
}

fn signal_bytes([w, h]: [u32; 2], encoding: OutputFormat) -> u64 {
    let texel = match encoding {
        OutputFormat::Sdr | OutputFormat::Hdr10Pq => 4,
        OutputFormat::ScRgb => 8,
    };
    u64::from(w) * u64::from(h) * texel
}

/// Presents into memory in place of a swapchain.
pub(crate) struct Offscreen {
    device: Device,
    extent: [u32; 2],
    target: Option<Encoded>,
    /// Images it may still allocate memory for.
    unmade: u32,
    freed: Receiver<Allocation<u8>>,
    free: Sender<Allocation<u8>>,
    /// `None` once the receiver has gone or an image was lost.
    images: Option<Sender<DisplayImage>>,
}

impl Offscreen {
    pub(crate) fn new(
        gpu: &Device,
        extent: [u32; 2],
        images: u32,
    ) -> (Self, Receiver<DisplayImage>) {
        let (free, freed) = mpsc::channel();
        let (sender, received) = mpsc::channel();
        let offscreen = Self {
            device: gpu.clone(),
            extent,
            target: None,
            unmade: images.max(1),
            freed,
            free,
            images: Some(sender),
        };
        (offscreen, received)
    }

    pub(crate) fn extent(&self) -> [u32; 2] {
        self.extent
    }

    /// Sends no more images, and lets the receiver know.
    pub(crate) fn end(&mut self) {
        self.images = None;
    }

    /// Composes `source` under `ui` for `job` and sends the image off, once the frame has
    /// completed and there is memory for it.
    pub(crate) fn present(
        &mut self,
        queue: &Queue,
        compose: &ComposeKernel,
        root: &mut ComposeRoot,
        job: &Job,
        source: (ComposeSource, Option<TextureIndex>),
    ) -> Result<Option<TimelinePoint>, orr_gpu::Error> {
        let Some(images) = self.images.clone() else {
            return Ok(None);
        };
        let held = if self.unmade > 0 {
            self.unmade -= 1;
            None
        } else {
            let _zone = orr_gpu::zone!("wait for an image to be dropped");
            Some(self.freed.recv().expect("`free` holds the channel open"))
        };
        let (memory, point) = self.compose(held, queue, compose, root, job, source)?;
        let sent = images.send(DisplayImage {
            frame: job.frame,
            size: self.extent,
            display: job.display,
            memory: Some(memory),
            free: self.free.clone(),
        });
        if sent.is_err() {
            self.end();
        }
        Ok(Some(point))
    }

    /// Composes into `held`, or into new memory where that is none or too small, and waits for it.
    fn compose(
        &mut self,
        held: Option<Allocation<u8>>,
        queue: &Queue,
        compose: &ComposeKernel,
        root: &mut ComposeRoot,
        job: &Job,
        (source, ui): (ComposeSource, Option<TextureIndex>),
    ) -> Result<(Allocation<u8>, TimelinePoint), orr_gpu::Error> {
        let encoding = job.display.encoding;
        let bytes = signal_bytes(self.extent, encoding);
        let memory = match held.filter(|m| m.size() >= bytes) {
            Some(memory) => memory,
            None => self
                .device
                .gpu_malloc(MemoryKind::Readback, bytes, "display image")?,
        };

        let mut list = queue.command_list()?;
        let kept = self.target.take();
        let target = match kept.filter(|t| t.fits(encoding, self.extent)) {
            Some(target) => target,
            None => {
                let target = encoded(&self.device, encoding, self.extent, "offscreen image")?;
                list.discard(&target.texture);
                target
            }
        };
        let target = self.target.insert(target);
        compose.record(
            &mut list,
            root,
            &ComposePass {
                source,
                ui,
                target: target.storage,
                extent: self.extent,
                display: &job.display,
            },
        );
        read_back(&mut list, target, memory.gpu(), self.extent);
        let point = queue.submit(vec![list], &[job.after])?;
        queue.wait(point, self.device.caps().patience())?;
        Ok((memory, point))
    }
}

fn read_back(list: &mut CommandList<'_>, from: &Encoded, to: GpuPtr<u8>, [w, h]: [u32; 2]) {
    let region = TextureRegion {
        mip: 0,
        base_layer: 0,
        layers: 1,
        offset: [0; 3],
        extent: [w, h, 1],
    };
    list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
    list.copy_from_texture(to, &from.texture, &region);
    list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
}
