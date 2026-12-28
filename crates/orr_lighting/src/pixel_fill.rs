//! Fills the pixels a view traced no path for (`pixel_fill.slang`).

use std::collections::VecDeque;
use std::fs::File;
use std::io::Write as _;
use std::path::PathBuf;

use half::f16;
use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, GpuPtr, Hazards, MemoryKind, ShaderStage,
    SpecData, Stages, StorageImageIndex, TextureIndex,
};
use orr_scene::ViewConstants;

use crate::Error;
use crate::nn::{Learner, Network, NetworkBuffer, place};
use crate::scene::device_local;
use crate::shaders::pixel_fill::{
    FILL_DENOISE, FILL_EVEN, FILL_GUIDED, FILL_H, FILL_I, FILL_L, FILL_LEAVES, FILL_LEVELS,
    FILL_LIMIT, FILL_NETWORK, FILL_O, FILL_OWN, FILL_SHARE, FILL_SLOPE, FILL_SPATIAL, FILL_TAUGHT,
    FILL_TILE, FILL_WIDE, FILL_WIDE_NETWORK, WIDE_I, WIDE_O, fill,
};
use crate::shaders::types::{
    FillRoot, FillSample, KeptHead, KeptPixel, Taught, TileFit, TileSums, WidePixel,
};

/// The samples a step of the fill's network learns from, at most.
const SAMPLES: u32 = 32_768;

/// The bit of a fill's mode that turns `widen` on, with 2 and 4.
const WIDE: u32 = 64;
/// For `widen`'s network, for networks as `ORR_FILL_NETS` holds them that learn no more, and for
/// ones that learn from [`Teacher`].
const WIDE_NETWORK: u32 = 128;
const LEARNED: u32 = 256;
const TAUGHT: u32 = 1024;
/// Limit samples far brighter than their surface has been.
const LIMIT: u32 = 4096;
/// Keep apart the lights of leaves.
const LEAVES: u32 = 8192;
/// Don't tell the network which of two lights is brighter.
const EVEN: u32 = 16384;
/// Goes by a pixel's own samples over its neighbors'.
const OWN: u32 = 32768;
/// Share out what samples have beyond a limit, and correct lights for how surfaces are turned.
const SHARE: u32 = 1 << 18;
const SLOPE: u32 = 1 << 19;
/// Of a frame alone: learn nothing.
const AWAY: u32 = 2048;
/// Of a reference's lighting: keep what it shows for later settings to learn from.
pub(crate) const TEACH: u32 = 512;
/// Steps between copies of networks that learn to `ORR_FILL_NETS`.
const COPIES: u32 = 32;

/// The directory of networks learned before.
fn nets() -> Option<PathBuf> {
    std::env::var_os("ORR_FILL_NETS").map(PathBuf::from)
}

/// What the reference shows at a view's pixels, from `ORR_FILL_TAUGHT` where that file exists.
pub(crate) struct Teacher {
    taught: Allocation<Taught>,
    copy: Option<Allocation<Taught>>,
    kernel: ComputePipeline,
    frames: u32,
}

impl Teacher {
    pub(crate) fn new(
        device: &Device,
        list: &mut CommandList<'_>,
        extent: [u32; 2],
    ) -> Result<Self, Error> {
        let count = u64::from(extent[0]) * u64::from(extent[1]);
        let taught = device_local(device, count, "taught pixels")?;
        let mut host = device.gpu_malloc::<Taught>(MemoryKind::Upload, count, "taught pixels")?;
        let to = host.as_mut_slice().expect("upload memory is mapped");
        to.fill(bytemuck::Zeroable::zeroed());
        if let Some(bytes) = std::env::var_os("ORR_FILL_TAUGHT").and_then(|p| std::fs::read(p).ok())
        {
            bytemuck::cast_slice_mut::<_, u8>(to).copy_from_slice(&bytes);
        }
        list.copy(
            taught.gpu().cast::<u8>(),
            host.gpu().cast::<u8>(),
            taught.size(),
        );
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        let stage = ShaderStage::new(device, &fill::MODULE, "teach", SpecData::default())?;
        Ok(Self {
            taught,
            copy: None,
            kernel: device.create_compute_pipeline(&stage, "teach")?,
            frames: 0,
        })
    }

    /// Records the addition of a frame of the reference.
    pub(crate) fn record(
        &mut self,
        device: &Device,
        list: &mut CommandList<'_>,
        extent: [u32; 2],
        frame: &FillFrame,
    ) -> Result<(), Error> {
        let root = FillRoot {
            taught: self.taught.gpu(),
            view: frame.view,
            radiance: frame.radiance,
            ..bytemuck::Zeroable::zeroed()
        };
        list.dispatch_inline(
            &self.kernel,
            &root,
            [extent[0].div_ceil(8), extent[1].div_ceil(4), 1],
        );
        self.frames += 1;
        // Seldom, once there are many.
        match self.frames % if self.frames < 256 { 32 } else { 256 } {
            0 => {
                let count = self.taught.len();
                let host =
                    device.gpu_malloc::<Taught>(MemoryKind::Readback, count, "taught pixels")?;
                list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
                list.copy(
                    host.gpu().cast::<u8>(),
                    self.taught.gpu().cast::<u8>(),
                    host.size(),
                );
                self.copy = Some(host);
            }
            16 => {
                if let (Some(copy), Some(path)) =
                    (self.copy.take(), std::env::var_os("ORR_FILL_TAUGHT"))
                {
                    let pixels = copy.as_slice().expect("readback memory is mapped");
                    std::fs::write(path, bytemuck::cast_slice(pixels)).expect("ORR_FILL_TAUGHT");
                }
            }
            _ => {}
        }
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        Ok(())
    }

    pub(crate) fn taught(&self) -> GpuPtr<Taught> {
        self.taught.gpu()
    }
}

/// Keep the paths and guides of a view's frames in files, and of this frame.
pub(crate) const KEEPS: u32 = 1 << 16;
const KEPT: u32 = 1 << 17;
/// Records after which the GPU is done with one, of which a frame makes at most two.
const DONE: usize = 12;

/// Writes the frames of [`KEPT`] to `ORR_FILL_KEEP`, a file for each run of them: a [`KeptHead`]
/// and the pixels of a crop each, which `ORR_FILL_CROP` may give as `x,y,width,height`.
pub(crate) struct Keeper {
    /// Its origin, then its size.
    crop: [u32; 4],
    kept: Allocation<KeptPixel>,
    kernel: ComputePipeline,
    waiting: VecDeque<Option<(Allocation<KeptPixel>, u32)>>,
    file: Option<(u32, File)>,
    runs: u32,
    ran: bool,
}

impl Keeper {
    pub(crate) fn new(device: &Device, extent: [u32; 2]) -> Result<Self, Error> {
        let crop = std::env::var("ORR_FILL_CROP").map_or_else(
            |_| vec![0, 0, extent[0], extent[1]],
            |c| {
                let n = c.split(',').map(|n| n.parse().expect("ORR_FILL_CROP"));
                n.collect()
            },
        );
        let [x, y, w, h] = crop[..].try_into().expect("ORR_FILL_CROP");
        assert!(x + w <= extent[0] && y + h <= extent[1], "ORR_FILL_CROP");
        assert_eq!(size_of::<KeptHead>(), 4 * size_of::<KeptPixel>());
        let stage = ShaderStage::new(device, &fill::MODULE, "keep", SpecData::default())?;
        Ok(Self {
            crop: [x, y, w, h],
            kept: device_local(device, 4 + u64::from(w) * u64::from(h), "kept pixels")?,
            kernel: device.create_compute_pipeline(&stage, "keep")?,
            waiting: VecDeque::new(),
            file: None,
            runs: 0,
            ran: false,
        })
    }

    pub(crate) fn record(
        &mut self,
        device: &Device,
        list: &mut CommandList<'_>,
        frame: &FillFrame,
        mode: u32,
    ) -> Result<(), Error> {
        let keeps = mode & KEPT != 0;
        self.runs += u32::from(keeps && !self.ran);
        self.ran = keeps;
        self.waiting.push_back(None);
        if self.waiting.len() > DONE
            && let Some((host, run)) = self.waiting.pop_front().flatten()
        {
            if self.file.as_ref().is_none_or(|f| f.0 != run) {
                let dir = PathBuf::from(std::env::var_os("ORR_FILL_KEEP").expect("ORR_FILL_KEEP"));
                let path = dir.join(format!("{}.frames", run - 1));
                self.file = Some((run, File::create(path).expect("ORR_FILL_KEEP")));
            }
            let pixels = host.as_slice().expect("readback memory is mapped");
            let (_, file) = self.file.as_mut().expect("made above");
            file.write_all(bytemuck::cast_slice(pixels))
                .expect("ORR_FILL_KEEP");
        }
        if !keeps {
            return Ok(());
        }
        let root = FillRoot {
            kept: self.kept.gpu().cast(),
            kept_pixels: self.kept.gpu().offset(4),
            view: frame.view,
            radiance: frame.radiance,
            diffuse_albedo: frame.diffuse_albedo,
            specular_albedo: frame.specular_albedo,
            normal_roughness: frame.normal_roughness,
            depth: frame.depth,
            motion: frame.motion,
            frame: frame.frame,
            seed: frame.seed,
            home: u32::from(!frame.away),
            crop: self.crop,
            ..bytemuck::Zeroable::zeroed()
        };
        let [_, _, w, h] = self.crop;
        list.dispatch_inline(&self.kernel, &root, [w.div_ceil(8), h.div_ceil(4), 1]);
        let host =
            device.gpu_malloc::<KeptPixel>(MemoryKind::Readback, self.kept.len(), "kept pixels")?;
        list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
        list.copy(
            host.gpu().cast::<u8>(),
            self.kept.gpu().cast::<u8>(),
            host.size(),
        );
        list.barrier(
            Stages::COMPUTE | Stages::TRANSFER,
            Stages::ALL,
            Hazards::empty(),
        );
        *self.waiting.back_mut().expect("pushed above") = Some((host, self.runs));
        Ok(())
    }
}

/// What a view's fill keeps between frames.
pub(crate) struct PixelFill {
    side: u32,
    mode: u32,
    samples: Allocation<FillSample>,
    /// The last frame's pixels and this one's, which take turns.
    pixels: [Allocation<FillSample>; 2],
    current: usize,
    /// `pixels` holds the last frame's.
    kept: bool,
    learner: Learner,
    taught: Option<TaughtFill>,
    /// Copies of the networks that learn, the fill's and `widen`'s, on their way to `ORR_FILL_NETS`.
    copies: Option<[Allocation<f16>; 2]>,
    wide: Option<Wide>,
    tiles: Option<Tiles>,
    gather: ComputePipeline,
    learn: ComputePipeline,
    fill: ComputePipeline,
    count: u32,
    stride: u32,
    steps: u32,
}

/// A fill taught outside a frame that isn't the one that learns while frames render.
enum TaughtFill {
    /// The constants of the fixed weights.
    Tuned(Allocation<f32>),
    /// A network asked for every pixel.
    Pixels(NetworkBuffer),
    /// One asked for every block, and what [`FillRoot::last`] points to.
    Blocks(NetworkBuffer, Allocation<f32>),
}

impl TaughtFill {
    /// What `ORR_FILL_NETS` holds, with the kernel that fills by it, if it isn't of the sizes of the
    /// network that learns.
    fn read(
        device: &Device,
        list: &mut CommandList<'_>,
        side: u32,
        blocks: u32,
    ) -> Result<Option<(Self, String)>, Error> {
        let read = |file| nets().and_then(|d| std::fs::read(d.join(file)).ok());
        if let Some(bytes) = read("fill.tuned") {
            let tuned: [f32; 9] = bytemuck::pod_read_unaligned(&bytes);
            let tuned = place(device, list, &tuned, "tuned weights")?;
            list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
            return Ok(Some((Self::Tuned(tuned), "fill_tuned".into())));
        }
        let Some(bytes) = read("fill.net") else {
            return Ok(None);
        };
        let network = Network::from_bytes(&bytes).expect("a network");
        let [inputs, width, .., outputs] = network.sizes[..] else {
            panic!("a network has layers");
        };
        let layers = network.sizes.len() - 2;
        if (inputs, width, layers) == (FILL_I as usize, FILL_H as usize, FILL_L as usize) {
            return Ok(None);
        }
        let net = NetworkBuffer::new(device, list, &network)?;
        Ok(Some(
            if (inputs, outputs) == (FILL_I as usize, FILL_O as usize) {
                (Self::Pixels(net), format!("fill_{width}x{layers}"))
            } else {
                let of = match (inputs, outputs, side) {
                    (60, 40, 2) => "block",
                    (124, 104, 2) => "far_block",
                    (172, 416, 4) => "far_block4",
                    _ => panic!("no fill takes a network of {:?}", network.sizes),
                };
                let last = device_local(device, u64::from(blocks), "last light of blocks")?;
                (
                    Self::Blocks(net, last),
                    format!("fill_{of}_{width}x{layers}"),
                )
            },
        ))
    }
}

/// What [`SHARE`] and [`SLOPE`] go by.
struct Tiles {
    limited: Allocation<u32>,
    sums: Allocation<TileSums>,
    fits: Allocation<TileFit>,
    tile: ComputePipeline,
    fit: ComputePipeline,
}

/// The passes that mix pixels farther apart.
struct Wide {
    /// Turned to and fro within a frame.
    pixels: [Allocation<WidePixel>; 2],
    /// What the last frame showed and this one, which take turns.
    shown: [Allocation<u32>; 2],
    learner: Learner,
    learn: ComputePipeline,
    widen: ComputePipeline,
}

/// The view's images a fill reads and writes, and the frame it is for.
pub(crate) struct FillFrame {
    pub(crate) view: GpuPtr<ViewConstants>,
    pub(crate) radiance: TextureIndex,
    pub(crate) radiance_store: StorageImageIndex,
    pub(crate) diffuse_albedo: TextureIndex,
    pub(crate) specular_albedo: TextureIndex,
    pub(crate) normal_roughness: TextureIndex,
    pub(crate) depth: TextureIndex,
    pub(crate) motion: TextureIndex,
    pub(crate) frame: u32,
    pub(crate) seed: u32,
    pub(crate) reset: bool,
    /// Seen from elsewhere than what the teacher holds: networks that learn from it don't now.
    pub(crate) away: bool,
}

/// The pixels on a side of the blocks of which one pixel runs its path at `fraction`.
pub(crate) fn fill_side(fraction: f32) -> u32 {
    if fraction < 0.125 { 4 } else { 2 }
}

impl PixelFill {
    pub(crate) fn new(
        device: &Device,
        list: &mut CommandList<'_>,
        extent: [u32; 2],
        side: u32,
        mode: u32,
    ) -> Result<Self, Error> {
        let pipeline = |entry: &str| -> Result<_, Error> {
            let stage = ShaderStage::new(device, &fill::MODULE, entry, SpecData::default())?;
            Ok(device.create_compute_pipeline(&stage, entry)?)
        };
        let [columns, rows] = extent.map(|e| e.div_ceil(side));
        let count = columns * rows;
        let stride = count.div_ceil(SAMPLES);
        let pixels = u64::from(extent[0]) * u64::from(extent[1]);
        let taught = if mode & LEARNED != 0 {
            TaughtFill::read(device, list, side, count)?
        } else {
            None
        };
        let (taught, entry) = match taught {
            Some((t, entry)) => (Some(t), entry),
            None => (None, "fill".into()),
        };
        // Starts as the fill of fixed weights: its last layer gives 0.
        let mut learner = |inputs, outputs, seed, file| {
            let mut sizes = vec![inputs as usize];
            sizes.extend(vec![FILL_H as usize; FILL_L as usize]);
            sizes.push(outputs as usize);
            let mut network = Network::new(&sizes, seed);
            let last = (FILL_H + 1) as usize * outputs as usize;
            let start = network.weights.len() - last;
            network.weights[start..].iter_mut().for_each(|w| *w *= 0.01);
            if mode & (LEARNED | TAUGHT) != 0
                && let Some(bytes) = nets().and_then(|d| std::fs::read(d.join(file)).ok())
            {
                let kept = Network::from_bytes(&bytes).expect("a network");
                assert_eq!(kept.sizes, network.sizes, "{file}");
                network = kept;
            }
            Learner::new(device, list, &network, count.div_ceil(stride))
        };
        let wide = if mode & WIDE != 0 {
            Some(Wide {
                pixels: [
                    device_local(device, pixels, "wide pixels")?,
                    device_local(device, pixels, "wide pixels")?,
                ],
                shown: [
                    device_local(device, pixels, "shown pixels")?,
                    device_local(device, pixels, "shown pixels")?,
                ],
                learner: learner(WIDE_I, WIDE_O, 12, "wide.net")?,
                learn: pipeline("learn_wide")?,
                widen: pipeline("widen")?,
            })
        } else {
            None
        };
        let tiles = if mode & (SHARE | SLOPE) != 0 {
            let [w, h] = extent.map(|e| u64::from(e.div_ceil(FILL_TILE)));
            Some(Tiles {
                limited: device_local(device, u64::from(count), "limited samples")?,
                sums: device_local(device, w * h, "fill tiles")?,
                fits: device_local(device, w * h, "fill tile fits")?,
                tile: pipeline("tile")?,
                fit: pipeline("fit")?,
            })
        } else {
            None
        };
        Ok(Self {
            side,
            mode: mode & !(AWAY | KEEPS | KEPT),
            samples: device_local(device, u64::from(count), "fill samples")?,
            pixels: [
                device_local(device, pixels, "filled pixels")?,
                device_local(device, pixels, "filled pixels")?,
            ],
            current: 0,
            kept: false,
            learner: learner(
                FILL_I,
                FILL_O,
                11,
                if taught.is_some() { "" } else { "fill.net" },
            )?,
            taught,
            copies: None,
            wide,
            tiles,
            gather: pipeline("gather")?,
            learn: pipeline("learn")?,
            fill: pipeline(&entry)?,
            count,
            stride,
            steps: 0,
        })
    }

    /// Whether it fills blocks of `side` pixels in the way of `mode`. Its network fits one way alone.
    pub(crate) fn is_for(&self, side: u32, mode: u32) -> bool {
        self.side == side && self.mode == mode & !(AWAY | KEEPS | KEPT)
    }

    /// Records the fill in the way of `mode`: 1 at fixed weights, 2 with the network; and with 4
    /// a denoiser for every pixel, with 8 nothing of the last frame, and with 32 a network that goes
    /// by the last frame's light, not by the samples'. Waits for compute and
    /// ray tracing work, and orders compute after it.
    pub(crate) fn record(
        &mut self,
        device: &Device,
        list: &mut CommandList<'_>,
        extent: [u32; 2],
        frame: &FillFrame,
        teacher: Option<&Teacher>,
        stages: bool,
    ) -> Result<(), Error> {
        let mode = self.mode;
        let network = mode & 2 != 0;
        let wide_network = mode & WIDE_NETWORK != 0;
        let learns = mode & LEARNED == 0 && !frame.away;
        let root = FillRoot {
            taught: teacher.map_or(GpuPtr::NULL, Teacher::taught),
            view: frame.view,
            samples: self.samples.gpu(),
            before: if self.kept && !frame.reset {
                self.pixels[1 - self.current].gpu()
            } else {
                GpuPtr::NULL
            },
            after: self.pixels[self.current].gpu(),
            last: match &self.taught {
                Some(TaughtFill::Blocks(_, last)) => last.gpu(),
                _ => GpuPtr::NULL,
            },
            net: match &self.taught {
                Some(TaughtFill::Pixels(net) | TaughtFill::Blocks(net, _)) => net.gpu(),
                _ => self.learner.network().gpu(),
            },
            tuned: match &self.taught {
                Some(TaughtFill::Tuned(tuned)) => tuned.gpu(),
                _ => GpuPtr::NULL,
            },
            learner: self.learner.gpu(),
            shown_before: match &self.wide {
                Some(w) if self.kept && !frame.reset => w.shown[1 - self.current].gpu(),
                _ => GpuPtr::NULL,
            },
            shown: match &self.wide {
                Some(w) => w.shown[self.current].gpu(),
                None => GpuPtr::NULL,
            },
            wide: self
                .wide
                .as_ref()
                .map_or(GpuPtr::NULL, |w| w.pixels[0].gpu()),
            wider: self
                .wide
                .as_ref()
                .map_or(GpuPtr::NULL, |w| w.pixels[1].gpu()),
            limited: (self.tiles.as_ref()).map_or(GpuPtr::NULL, |t| t.limited.gpu()),
            tiles: (self.tiles.as_ref()).map_or(GpuPtr::NULL, |t| t.sums.gpu()),
            fits: (self.tiles.as_ref()).map_or(GpuPtr::NULL, |t| t.fits.gpu()),
            radiance: frame.radiance,
            radiance_store: frame.radiance_store,
            diffuse_albedo: frame.diffuse_albedo,
            specular_albedo: frame.specular_albedo,
            normal_roughness: frame.normal_roughness,
            depth: frame.depth,
            motion: frame.motion,
            frame: frame.frame,
            seed: frame.seed,
            side: self.side,
            mode: if network { FILL_NETWORK } else { 0 }
                | if mode & 4 != 0 { FILL_DENOISE } else { 0 }
                | if mode & 8 != 0 { FILL_SPATIAL } else { 0 }
                | if mode & 32 != 0 { FILL_GUIDED } else { 0 }
                | if mode & WIDE != 0 { FILL_WIDE } else { 0 }
                | if wide_network { FILL_WIDE_NETWORK } else { 0 }
                | if mode & TAUGHT != 0 { FILL_TAUGHT } else { 0 }
                | if mode & LIMIT != 0 { FILL_LIMIT } else { 0 }
                | if mode & LEAVES != 0 { FILL_LEAVES } else { 0 }
                | if mode & EVEN != 0 { FILL_EVEN } else { 0 }
                | if mode & OWN != 0 { FILL_OWN } else { 0 }
                | if mode & SHARE != 0 { FILL_SHARE } else { 0 }
                | if mode & SLOPE != 0 { FILL_SLOPE } else { 0 },
            stride: self.stride,
            level: 0,
            ..bytemuck::Zeroable::zeroed()
        };
        let wait = |list: &mut CommandList<'_>| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        let next = |list: &mut CommandList<'_>, name| {
            if stages {
                list.end_pass();
                list.begin_pass(name, false);
            }
        };
        list.begin_pass(if stages { "fill gather" } else { "pixel fill" }, false);
        let [w, h] = extent;
        let [columns, rows] = extent.map(|e| e.div_ceil(self.side));
        list.dispatch_inline(
            &self.gather,
            &root,
            [columns.div_ceil(8), rows.div_ceil(8), 1],
        );
        wait(list);
        if let Some(tiles) = &self.tiles {
            next(list, "fill tiles");
            let [w, h] = extent.map(|e| e.div_ceil(FILL_TILE));
            for kernel in [&tiles.tile, &tiles.fit] {
                list.dispatch_inline(kernel, &root, [w.div_ceil(8), h.div_ceil(4), 1]);
                wait(list);
            }
        }
        self.steps += u32::from(!frame.away);
        // Networks learned before start from what they know.
        let rate = if self.steps < 200 && mode & TAUGHT == 0 {
            3e-3
        } else {
            1e-3
        };
        if network && learns {
            next(list, "fill learn");
            let samples = self.count.div_ceil(self.stride);
            list.dispatch_inline(&self.learn, &root, [samples.div_ceil(32), 1, 1]);
            self.learner.step(list, rate, 0.98, true);
        }
        next(list, "fill pixels");
        let [across, down] = match &self.taught {
            Some(TaughtFill::Blocks(..)) => [columns, rows],
            _ => [w, h],
        };
        list.dispatch_inline(&self.fill, &root, [across.div_ceil(8), down.div_ceil(4), 1]);
        if let Some(wide) = &mut self.wide {
            for level in 0..FILL_LEVELS {
                wait(list);
                let from = (level % 2) as usize;
                let root = FillRoot {
                    net: wide.learner.network().gpu(),
                    learner: wide.learner.gpu(),
                    wide: wide.pixels[from].gpu(),
                    wider: wide.pixels[1 - from].gpu(),
                    level,
                    ..root
                };
                // Its network learns from one pass a frame.
                if wide_network && learns && self.steps % FILL_LEVELS == level {
                    next(list, "fill learn wide");
                    let samples = self.count.div_ceil(self.stride);
                    list.dispatch_inline(&wide.learn, &root, [samples.div_ceil(32), 1, 1]);
                    wide.learner.step(list, rate, 0.98, true);
                }
                next(list, "fill widen");
                list.dispatch_inline(&wide.widen, &root, [w.div_ceil(8), h.div_ceil(4), 1]);
            }
        }
        list.end_pass();
        wait(list);
        self.current = 1 - self.current;
        self.kept = true;
        if let (true, Some(dir), Some(wide)) =
            (mode & TAUGHT != 0 && !frame.away, nets(), &self.wide)
        {
            if self.steps.is_multiple_of(COPIES) {
                self.copies = Some([
                    self.learner.copy(device, list)?,
                    wide.learner.copy(device, list)?,
                ]);
            } else if self.steps % COPIES == COPIES / 2
                && let Some([fill, widen]) = self.copies.take()
            {
                let write = |file, network: Network| {
                    std::fs::write(dir.join(file), network.to_bytes()).expect("ORR_FILL_NETS");
                };
                write("fill.net", self.learner.copied(device, &fill)?);
                write("wide.net", wide.learner.copied(device, &widen)?);
            }
        }
        Ok(())
    }
}
