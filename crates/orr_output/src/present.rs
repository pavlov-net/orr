//! A display, a window's or one in memory: the encoded backbuffer, UI layer and generated images
//! per frame in flight on the render thread, frame generation recorded into the frame, and a
//! present thread that owns the swapchain, or an offscreen display's images, composes the UI over
//! each presented image and presents it.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use orr_gpu::{
    self, Allocation, CommandList, Device, Format, GpuBusy, Hazards, HdrMetadata, ImageSlots,
    LatencyMarker, LowLatency, MemoryKind, OutputFormat, PresentMode, QueueKind, Refresh, Stages,
    StorageImageIndex, Swapchain, SwapchainDesc, Texture, TextureDesc, TextureIndex, TextureMemory,
    TextureUsage, TimelinePoint, ViewDesc, WindowExtent,
};
use orr_math::DVec3;
use orr_scene::ViewDesc as SceneView;
use orr_window::{DisplayFeed, DisplayWatch};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use crate::export::{DisplayImage, Offscreen};
use crate::frame_generation::{DynamicCount, min_interval_us};
use crate::passes::ComposeKernel;
use crate::{
    ComposePass, ComposeRoot, ComposeSource, DisplayRequest, DistortionField, Error,
    FrameGenerationBackend, FrameGenerationCamera, FrameGenerationFeature, FrameGenerationInputs,
    FrameGenerationMode, InterpolationCheck, ResolvedDisplay, Result, UiLayer, UiPass,
};

/// Swapchain images without frame generation; with it, at least the largest batch plus one.
const MIN_IMAGES: u32 = 5;
/// Frames whose cost the present thread reports and `Dynamic` has not read yet.
const COST_REPORTS: usize = 32;
/// The pass frame generation records under, which `Dynamic` reads its cost from.
const FG_PASS: &str = "frame_generation";
/// The pass each UI paint records under, which `Dynamic` reads its cost from.
pub const UI_PASS: &str = "ui";

/// A window's display target, or one in memory ([`Display::offscreen`]). The render thread draws
/// each frame into the frame slot [`Display::begin_frame`] returns and hands it over with
/// [`Display::present`]; the present thread then acquires a swapchain image, blends the frame's UI
/// layer over the backbuffer into it on the Present queue and presents it, so the render thread
/// never presents. With frame generation on, the frame's generated images are presented before it,
/// each with the UI composed over it, as one metered batch.
///
/// The encoding and luminance are resolved at every [`begin_frame`](Self::begin_frame) from the
/// request, what the OS last reported for the window and the formats the surface offers; an
/// encoding change takes effect on that frame.
pub struct Display {
    extent: Extent,
    request: DisplayRequest,
    feed: Option<DisplayFeed>,
    /// What the last `begin_frame` logged.
    logged: Option<(Option<bool>, ResolvedDisplay)>,
    _watch: Option<DisplayWatch>,
    slots: Vec<Slot>,
    begun: Option<Begun>,
    /// Told of each frame handed to the present thread, and when the frame began.
    watcher: Option<Sender<(u64, Instant)>>,
    latency: Option<LowLatency>,
    /// The consumer's low-latency request: on, boost.
    low_latency: (bool, bool),
    /// The mode last given to `LowLatency::set_mode`.
    applied_latency: Option<(bool, bool, u32)>,
    field: Option<DistortionField>,
    fg: Option<Fg>,
    ui_per_present: bool,
    costs: VecDeque<Cost>,
    busy: GpuBusy,
    started: Instant,
    shared: Arc<Shared>,
    jobs: Option<Sender<Job>>,
    thread: Option<JoinHandle<()>>,
    device: Device,
    #[cfg(all(windows, feature = "pcl-stats"))]
    _pcl_stats: Option<crate::pcl_stats::Session>,
}

/// Where a display takes its size from.
enum Extent {
    Window(WindowExtent),
    Fixed([u32; 2]),
}

/// Frame generation on this display.
struct Fg {
    backend: Box<dyn FrameGenerationBackend>,
    mode: FrameGenerationMode,
    max_generated: u32,
    dynamic: Option<DynamicCount>,
    feature: Option<(Box<dyn FrameGenerationFeature>, OutputFormat, [u32; 2])>,
    /// The camera of the last frame that generated images, and its slot.
    prev: Option<(FrameGenerationCamera, usize)>,
    /// The point camera positions are given relative to, moved at each reset.
    anchor: DVec3,
    /// The next evaluate does not follow the last one.
    reset: bool,
}

impl Fg {
    /// The largest count the mode may ask for.
    fn most(&self) -> u32 {
        match self.mode {
            FrameGenerationMode::Off => 0,
            FrameGenerationMode::Fixed(n) => n,
            FrameGenerationMode::Dynamic { max, .. } => max,
        }
        .min(self.max_generated)
    }
}

/// A rendered frame whose GPU cost `Dynamic` has yet to read.
struct Cost {
    frame: u64,
    /// The frame's submits.
    submits: Vec<TimelinePoint>,
    generated: u32,
    /// UI paints the frame drew with UI per presented image on, else 0.
    paints_per_present: u32,
    /// The frame's compose submits, once the present thread reports them.
    compose: Option<Vec<TimelinePoint>>,
}

/// One frame slot: the images a frame draws into, reused `frames_in_flight` frames later.
struct Slot {
    backbuffer: Option<Encoded>,
    /// One UI layer, or with UI per presented image on, at least one per presented image
    /// (kept while `Dynamic` lowers n).
    ui: Vec<UiLayer>,
    backbuffer_written: bool,
    /// Which of `ui` the frame cleared and drew into.
    ui_drawn: Vec<bool>,
    /// Frame generation's outputs, in the backbuffer's encoding and size.
    generated: Vec<Encoded>,
    /// The interpolation-disabled flag for this slot's frame.
    flag: Option<Arc<Allocation<u32>>>,
    /// What reads `flag`, from the backend that recorded the frame's generated images.
    check: Option<InterpolationCheck>,
    /// What the frame's view gave frame generation.
    view: Option<FgView>,
    /// The frame's hooks wrote the display's distortion field.
    field_used: bool,
    /// Images frame generation recorded for the frame.
    recorded: u32,
}

/// The view frame generation reprojects, from [`DisplayFrame::frame_generation`].
struct FgView {
    depth: Arc<Texture>,
    motion: Arc<Texture>,
    camera: FrameGenerationCamera,
    jitter: [f32; 2],
    delta_time: f32,
    reset: bool,
    not_rendering_scene: bool,
}

/// An image in one of the swapchain's encodings: the UI-free backbuffer compose writes, or
/// a generated image frame generation writes.
pub(crate) struct Encoded {
    pub(crate) texture: Texture,
    pub(crate) storage: StorageImageIndex,
    sampled: TextureIndex,
    encoding: OutputFormat,
    _slots: ImageSlots,
}

impl Encoded {
    pub(crate) fn fits(&self, encoding: OutputFormat, extent: [u32; 2]) -> bool {
        self.encoding == encoding && self.texture.desc().extent[..2] == extent
    }
}

struct Begun {
    frame: u64,
    at: Instant,
    slot: usize,
    display: ResolvedDisplay,
    extent: [u32; 2],
    wait: Option<TimelinePoint>,
    generated: u32,
    ui_per_present: bool,
}

/// A frame handed to the present thread.
pub(crate) struct Job {
    pub(crate) frame: u64,
    slot: usize,
    pub(crate) after: TimelinePoint,
    pub(crate) display: ResolvedDisplay,
    mode: PresentMode,
    source: Option<TextureIndex>,
    /// The UI layers the frame drew: one for every presented image, or one per presented
    /// image in order, the frame's own last.
    ui: Vec<Option<TextureIndex>>,
    /// Generated images, presented in order before the frame.
    generated: Vec<TextureIndex>,
    /// What reads the frame's interpolation-disabled flag and the flag, while it has generated
    /// images and its backend has a check.
    flag: Option<(InterpolationCheck, Arc<Allocation<u32>>)>,
    min_images: u32,
}

/// State the present thread reports back.
struct State {
    /// A slot's frame is with the present thread.
    pending: Vec<bool>,
    /// The Present-queue point after which a slot's images are free again.
    released: Vec<Option<TimelinePoint>>,
    supported: Vec<OutputFormat>,
    refresh: Refresh,
    presented: Option<Presented>,
    /// Each presented frame's compose submits, for frame generation's cost.
    compose: VecDeque<(u64, Vec<TimelinePoint>)>,
    error: Option<orr_gpu::Error>,
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The frame slot a frame draws into on the render thread.
pub struct DisplayFrame<'a> {
    slot: &'a mut Slot,
    field: &'a mut Option<DistortionField>,
    device: &'a Device,
    /// What the frame encodes for; tonemap and compose take it.
    pub display: ResolvedDisplay,
    /// The window's client extent, the size of the backbuffer and UI layer.
    pub extent: [u32; 2],
    /// The frame's render submit waits this point, after which the present thread no longer
    /// reads the slot's images.
    pub wait: Option<TimelinePoint>,
    /// Images frame generation adds after this frame; 0 with it off.
    pub generated: u32,
    ui_per_present: bool,
}

impl DisplayFrame<'_> {
    /// The backbuffer, for compose to write every texel of. The first call records its
    /// discard into `list`; a frame that never calls it presents black under its UI.
    pub fn backbuffer(&mut self, list: &mut CommandList<'_>) -> StorageImageIndex {
        let b = self
            .slot
            .backbuffer
            .as_ref()
            .expect("begin_frame sizes the backbuffer");
        if !self.slot.backbuffer_written {
            list.discard(&b.texture);
            self.slot.backbuffer_written = true;
        }
        b.storage
    }

    /// The UI layers the frame draws: one per presented image (`generated + 1`) with UI
    /// per presented image on, frame generation generating and
    /// [`DisplayFrame::frame_generation`] already called for the frame; otherwise 1, which
    /// is composed over every presented image.
    pub fn ui_layers(&self) -> u32 {
        if self.ui_per_present && self.generated > 0 && self.slot.view.is_some() {
            self.generated + 1
        } else {
            1
        }
    }

    /// Seconds from the frame's own image to presented image `presented` (below
    /// [`DisplayFrame::ui_layers`]), for a frame `delta` seconds after the previous one.
    /// Generated image k of n shows the time $k / (n + 1)$ of the way from the previous frame
    /// to this one, so its offset is negative; the frame's own image's is 0.
    pub fn ui_time_offset(&self, presented: u32, delta: f32) -> f32 {
        let n = self.ui_layers() - 1;
        (presented.min(n) as f32 - n as f32) / (n + 1) as f32 * delta
    }

    /// Runs `f` with a [`UiPass`] for UI layer `presented` (below [`DisplayFrame::ui_layers`];
    /// the last is the frame's own image's). The layer's first render pass in the frame clears
    /// it to transparent black; if `f` writes to the layer, it is composed over its presented
    /// image and its sampled view is returned, otherwise the layer is skipped and `None` is
    /// returned.
    pub fn ui_pass<R>(
        &mut self,
        list: &mut CommandList<'_>,
        presented: u32,
        time_offset: f32,
        f: impl FnOnce(&mut UiPass<'_, '_>) -> R,
    ) -> (Option<TextureIndex>, R) {
        let i = presented.min(self.ui_layers() - 1) as usize;
        let ui = &mut self.slot.ui[i];
        let index = ui.index();
        let layer = if self.slot.ui_drawn[i] {
            ui.keep_target()
        } else {
            ui.target(list)
        };
        let mut pass = UiPass {
            cmd: list,
            layer,
            presented,
            time_offset,
        };
        let out = f(&mut pass);
        let drawn = pass.layer.is_written();
        if drawn {
            self.slot.ui_drawn[i] = true;
        }
        (drawn.then_some(index), out)
    }

    /// The view the backbuffer shows, for frame generation: its camera, its reverse-Z
    /// `depth` and its `motion` (previous UV minus current UV) at the render extent, which
    /// stay valid until the frame's GPU work completes, and the seconds since the previous
    /// frame. A frame without it generates no images, and the next one that has it starts frame
    /// generation afresh.
    pub fn frame_generation(
        &mut self,
        view: &SceneView,
        depth: &Arc<Texture>,
        motion: &Arc<Texture>,
        not_rendering_scene: bool,
        delta_time: f32,
    ) {
        self.slot.view = Some(FgView {
            depth: Arc::clone(depth),
            motion: Arc::clone(motion),
            camera: FrameGenerationCamera {
                scene: view.scene,
                position: view.position,
                rotation: view.rotation,
                projection: view.projection,
                extent: view.render_extent.to_array(),
                output: view.output_extent.to_array(),
            },
            jitter: view.jitter.to_array(),
            delta_time,
            reset: view.camera_cut,
            not_rendering_scene,
        });
    }

    /// The display's distortion field at this frame's extent, for the view's warping hooks;
    /// frame generation reads it after them this frame. Pass it to `hook_inputs` and every
    /// hook run, which clear it and write it.
    pub fn distortion_field(&mut self) -> Result<&mut DistortionField> {
        let half = DistortionField::extent_for(self.extent);
        if self.field.as_ref().is_none_or(|f| f.extent() != half) {
            *self.field = Some(DistortionField::new(self.device, self.extent)?);
        }
        self.slot.field_used = true;
        Ok(self.field.as_mut().expect("made above"))
    }
}

/// What the present thread did with a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Presented {
    /// The id passed to [`Display::begin_frame`].
    pub frame: u64,
    /// The swapchain's present id of the frame's own image; `None` when it was not
    /// presented (the window was minimized, or the surface stopped offering its encoding), and
    /// from an offscreen display.
    pub present_id: Option<u64>,
    /// Generated images presented before it.
    pub generated: u32,
    /// The swapchain image's encoding.
    pub encoding: OutputFormat,
    /// The swapchain image's extent.
    pub extent: [u32; 2],
}

impl Display {
    /// Creates the swapchain, starts the present thread and watches what the OS reports for the
    /// window. `frames_in_flight` matches the renderer's. Fails if the device was created without
    /// [`QueueRequest::present`](orr_gpu::QueueRequest::present) or the swapchain cannot present to
    /// the window.
    ///
    /// Call it on the thread that owns the window and pumps its events (on macOS, the main
    /// thread, which the swapchain needs too); the display can then move to a render thread.
    /// If the OS cannot be watched, as when called on another thread, it logs a warning and
    /// presents SDR; a `DisplayWatch` on the window's thread can then provide
    /// [`Self::set_feed`].
    pub fn new(
        gpu: &Device,
        window: RawWindowHandle,
        display: RawDisplayHandle,
        request: &DisplayRequest,
        frames_in_flight: u32,
    ) -> Result<Self> {
        let swapchain = Swapchain::new(
            gpu,
            window,
            display,
            &SwapchainDesc {
                min_images: MIN_IMAGES,
                present_mode: request.present_mode(),
                ..SwapchainDesc::default()
            },
        )?;
        let extent = Extent::Window(swapchain.window_extent());
        let mut made = Self::with_screen(
            gpu,
            Screen::Window {
                latency: swapchain.latency(),
                swapchain,
                format: None,
            },
            extent,
            request,
            frames_in_flight,
        )?;
        (made._watch, made.feed) = match DisplayWatch::new(window) {
            Ok((watch, feed)) => (Some(watch), Some(feed)),
            Err(e) => {
                log::warn!("not watching the OS's display state, so presenting SDR: {e}");
                (None, Some(DisplayFeed::hdr_off()))
            }
        };
        #[cfg(all(windows, feature = "pcl-stats"))]
        {
            made._pcl_stats = made.latency.as_ref().map(crate::pcl_stats::Session::start);
        }
        Ok(made)
    }

    /// A display of `extent` pixels in memory: frames draw into it as into a window's, UI
    /// included, and each frame's image comes out of the returned receiver, in order. It resolves
    /// from `request` alone and offers every encoding. Fails if the device was created without
    /// [`QueueRequest::present`](orr_gpu::QueueRequest::present).
    ///
    /// No frame is dropped: once `images` of them (at least 1) are held or not yet received, the
    /// display waits for one to be dropped, and with it the frames after, so receive on another
    /// thread than the one that renders. Once the receiver is gone, frames go nowhere.
    /// An image that fails ends the receiver's, and the next [`Self::begin_frame`] says why.
    /// It has no frame generation, which paces images for a screen.
    pub fn offscreen(
        gpu: &Device,
        extent: [u32; 2],
        request: &DisplayRequest,
        frames_in_flight: u32,
        images: u32,
    ) -> Result<(Self, Receiver<DisplayImage>)> {
        if gpu.queue(QueueKind::Present).is_none() {
            return Err(Error::Thread("no Present queue on the device".into()));
        }
        let (screen, received) = Offscreen::new(gpu, extent, images);
        let display = Self::with_screen(
            gpu,
            Screen::Offscreen(screen),
            Extent::Fixed(extent),
            request,
            frames_in_flight,
        )?;
        Ok((display, received))
    }

    /// A display that presents to `screen`, with no word from the OS.
    fn with_screen(
        gpu: &Device,
        screen: Screen,
        extent: Extent,
        request: &DisplayRequest,
        frames_in_flight: u32,
    ) -> Result<Self> {
        let latency = screen.latency().cloned();
        let compose = ComposeKernel::new(gpu)?;
        let n = frames_in_flight.max(1) as usize;
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                pending: vec![false; n],
                released: vec![None; n],
                supported: screen.supported_formats().to_vec(),
                refresh: screen.refresh(),
                presented: None,
                compose: VecDeque::new(),
                error: None,
            }),
            changed: Condvar::new(),
        });
        let (jobs, rx) = mpsc::channel();
        let thread = {
            let shared = Arc::clone(&shared);
            let presenter = Presenter {
                device: gpu.clone(),
                screen,
                compose,
                roots: Vec::from_fn(n, |_| Vec::new()),
            };
            std::thread::Builder::new()
                .name("orr present".into())
                .spawn(move || presenter.run(&rx, &shared))
                .map_err(|e| Error::Thread(e.to_string()))?
        };
        Ok(Self {
            extent,
            request: *request,
            feed: None,
            logged: None,
            _watch: None,
            slots: Vec::from_fn(n, |_| Slot {
                backbuffer: None,
                ui: Vec::new(),
                backbuffer_written: false,
                ui_drawn: Vec::new(),
                generated: Vec::new(),
                flag: None,
                check: None,
                view: None,
                field_used: false,
                recorded: 0,
            }),
            begun: None,
            watcher: None,
            latency,
            low_latency: (false, false),
            applied_latency: None,
            field: None,
            fg: None,
            ui_per_present: false,
            costs: VecDeque::new(),
            busy: GpuBusy::default(),
            started: Instant::now(),
            shared,
            jobs: Some(jobs),
            thread: Some(thread),
            device: gpu.clone(),
            #[cfg(all(windows, feature = "pcl-stats"))]
            _pcl_stats: None,
        })
    }

    /// The id of each frame handed to [`Self::present`] from now on, and when the frame began.
    pub(crate) fn watch_frames(&mut self) -> Receiver<(u64, Instant)> {
        let (watcher, frames) = mpsc::channel();
        self.watcher = Some(watcher);
        frames
    }

    /// The window's size, from any thread; `None` for an offscreen display. A Wayland window needs
    /// [`WindowExtent::set`].
    pub fn window_extent(&self) -> Option<&WindowExtent> {
        match &self.extent {
            Extent::Window(extent) => Some(extent),
            Extent::Fixed(_) => None,
        }
    }

    /// What the consumer last asked of the display.
    pub fn request(&self) -> &DisplayRequest {
        &self.request
    }

    /// What the display resolves with: the OS's report for the window, unless
    /// [`Self::set_feed`] replaced it. When the OS could not be watched it holds HDR off and
    /// never changes. `None` after [`set_feed(None)`](Self::set_feed); a clone of a watching
    /// feed taken before then keeps following the OS.
    pub fn feed(&self) -> Option<&DisplayFeed> {
        self.feed.as_ref()
    }

    /// Replaces what the display resolves with from the next [`Self::begin_frame`]. `None` ignores
    /// the OS, so the surface's formats alone decide.
    pub fn set_feed(&mut self, feed: Option<DisplayFeed>) {
        self.feed = feed;
    }

    /// The encodings the window's surface offered when its swapchain was last created. The list
    /// can change while the display runs.
    pub fn supported_formats(&self) -> Vec<OutputFormat> {
        self.shared.lock().supported.clone()
    }

    /// Replaces the request; the next [`begin_frame`](Self::begin_frame) resolves with it.
    /// Changing only [`vsync`](DisplayRequest::vsync) keeps the swapchain.
    pub fn set_request(&mut self, request: &DisplayRequest) {
        self.request = *request;
    }

    /// Turns Reflex low latency on or off (`vkSetLatencySleepModeNV`). Off until called;
    /// kept across swapchain recreation; held on while frame generation is on. Applied at
    /// the next [`begin_frame`](Self::begin_frame). Does nothing without
    /// [`Caps::low_latency`](orr_gpu::Caps::low_latency).
    pub fn set_low_latency(&mut self, on: bool, boost: bool) {
        self.low_latency = (on, boost);
    }

    /// Turns frame generation on, changes its mode or turns it off, from the next
    /// [`begin_frame`](Self::begin_frame). On, it needs `backend` to offer frame generation on the
    /// display's device, where [`FrameGenerationBackend::max_generated`] checks what it needs of
    /// the system; without that this fails and leaves frame generation as it was. While it is
    /// on, scRGB requests present as PQ and Reflex, where the display has it, stays on with the
    /// base rate capped to the refresh rate over n + 1. Once on it keeps its backend until
    /// turned off, and checks `mode` against that one instead of `backend`.
    pub fn set_frame_generation(
        &mut self,
        backend: impl FrameGenerationBackend + 'static,
        mode: FrameGenerationMode,
    ) -> Result<()> {
        if mode == FrameGenerationMode::Off {
            self.fg = None;
            return Ok(());
        }
        if matches!(self.extent, Extent::Fixed(_)) {
            return Err(Error::FrameGenerationUnavailable("a window"));
        }
        let kept = self.fg.as_ref().map(|fg| &*fg.backend);
        let max_generated = kept
            .unwrap_or(&backend)
            .max_generated(&self.device, self.latency.is_some())?;
        let dynamic = match mode {
            FrameGenerationMode::Fixed(n) if (1..=max_generated).contains(&n) => None,
            FrameGenerationMode::Dynamic { max, base_hz }
                if max >= 1 && base_hz.is_finite() && base_hz > 0.0 =>
            {
                Some(DynamicCount::new(max, base_hz))
            }
            _ => return Err(Error::FrameGenerationMode(mode)),
        };
        match &mut self.fg {
            Some(fg) => {
                fg.mode = mode;
                fg.max_generated = max_generated;
                fg.dynamic = dynamic;
            }
            None => {
                self.fg = Some(Fg {
                    backend: Box::new(backend),
                    mode,
                    max_generated,
                    dynamic,
                    feature: None,
                    prev: None,
                    anchor: DVec3::ZERO,
                    reset: true,
                });
            }
        }
        Ok(())
    }

    /// Draws the UI once per presented image, from the next [`begin_frame`](Self::begin_frame).
    /// With frame generation adding n images, the UI hook runs n + 1 times per frame, each into its
    /// own layer with the presented image's index and time offset, and compose-UI puts
    /// layer i over presented image i, so UI motion (a cursor) advances on every presented
    /// image instead of every rendered frame. Off by default: it costs n more UI paints per
    /// frame, which [`FrameGenerationMode::Dynamic`] counts, and n more UI layers per frame in
    /// flight.
    pub fn set_ui_per_present(&mut self, on: bool) {
        self.ui_per_present = on;
    }

    /// The frame-generation mode in use.
    pub fn frame_generation_mode(&self) -> FrameGenerationMode {
        self.fg
            .as_ref()
            .map_or(FrameGenerationMode::Off, |f| f.mode)
    }

    /// The swapchain's low-latency handle, for latency reports; `None` without
    /// [`Caps::low_latency`](orr_gpu::Caps::low_latency).
    pub fn latency(&self) -> Option<&LowLatency> {
        self.latency.as_ref()
    }

    /// Opens frame `frame` (orr's frame id) for drawing: waits until the present thread has
    /// submitted the slot's previous frame, resolves the display, picks the frame's
    /// generated count and sizes the slot's images to the window. `None` while the window
    /// has no area, or on Metal is covered; the frame then draws nothing into the display and
    /// [`present`](Self::present) does nothing.
    pub fn begin_frame(&mut self, frame: u64) -> Result<Option<DisplayFrame<'_>>> {
        let _zone = orr_gpu::zone!("display begin_frame");
        // One that was never presented left nothing to interpolate from.
        if self.begun.take().is_some()
            && let Some(fg) = &mut self.fg
        {
            fg.reset = true;
            fg.prev = None;
        }
        let slot = (frame % self.slots.len() as u64) as usize;
        if self
            .logged
            .is_some_and(|(_, d)| d.encoding != OutputFormat::Sdr)
            && let Some(feed) = &self.feed
        {
            feed.refresh();
        }
        let info = self.feed.as_ref().map(|f| f.latest().1);
        let fg_on = self.fg.is_some();
        let (wait, display, refresh, compose) = {
            let _zone = orr_gpu::zone!("wait for present slot");
            let mut state = self.shared.lock();
            while state.pending[slot] {
                state = self
                    .shared
                    .changed
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            if let Some(e) = state.error.take() {
                return Err(e.into());
            }
            let display = self.request.resolve(&state.supported, info.as_ref(), fg_on);
            let compose: Vec<_> = state.compose.drain(..).collect();
            (state.released[slot], display, state.refresh, compose)
        };
        let refresh_s = refresh.interval.map(|d| d.as_secs_f64()).or_else(|| {
            info.and_then(|i| i.refresh_hz)
                .map(|hz| 1.0 / f64::from(hz))
        });
        let os_hdr_on = info.and_then(|i| i.os_hdr_on);
        if self.logged != Some((os_hdr_on, display)) {
            log::info!("display: OS HDR {os_hdr_on:?}, resolved {display:?}");
            self.logged = Some((os_hdr_on, display));
        }
        self.read_costs(compose);
        let generated = match &mut self.fg {
            Some(fg) => match (&mut fg.dynamic, fg.mode) {
                (Some(d), _) => {
                    d.set_limits(fg.max_generated, refresh_s.map(|s| 1.0 / s));
                    d.generated()
                }
                (None, FrameGenerationMode::Fixed(n)) => n,
                _ => 0,
            },
            None => 0,
        };
        let cap = if fg_on {
            min_interval_us(generated, refresh_s, refresh.variable)
        } else {
            0
        };
        let mode = (self.low_latency.0 || fg_on, self.low_latency.1, cap);
        if self.applied_latency != Some(mode)
            && let Some(l) = &self.latency
        {
            l.set_mode(mode.0, mode.1, mode.2);
            self.applied_latency = Some(mode);
        }

        let extent = match &self.extent {
            Extent::Window(extent) => extent.get(),
            Extent::Fixed(extent) => Some(*extent),
        };
        let Some(extent) = extent else {
            return Ok(None);
        };
        let s = &mut self.slots[slot];
        if !s
            .backbuffer
            .as_ref()
            .is_some_and(|b| b.fits(display.encoding, extent))
        {
            s.backbuffer = Some(encoded(
                &self.device,
                display.encoding,
                extent,
                "backbuffer",
            )?);
        }
        let layers = if self.ui_per_present && generated > 0 {
            generated as usize + 1
        } else {
            1
        };
        s.ui.retain(|u| u.extent() == extent);
        if !self.ui_per_present {
            s.ui.truncate(1);
        }
        while s.ui.len() < layers {
            s.ui.push(UiLayer::new(&self.device, extent)?);
        }
        s.backbuffer_written = false;
        s.ui_drawn.clear();
        s.ui_drawn.resize(s.ui.len(), false);
        s.view = None;
        s.field_used = false;
        s.recorded = 0;
        self.begun = Some(Begun {
            frame,
            at: Instant::now(),
            slot,
            display,
            extent,
            wait,
            generated,
            ui_per_present: self.ui_per_present,
        });
        Ok(self.frame())
    }

    /// Feeds `Dynamic` the GPU cost of every frame whose render and compose submits have
    /// completed, in frame order. `compose` holds the present thread's new reports.
    fn read_costs(&mut self, compose: Vec<(u64, Vec<TimelinePoint>)>) {
        let Some(dynamic) = self.fg.as_mut().and_then(|f| f.dynamic.as_mut()) else {
            self.costs.clear();
            return;
        };
        for (frame, points) in compose {
            if let Some(c) = self.costs.iter_mut().find(|c| c.frame == frame) {
                c.compose = Some(points);
            }
        }
        // Reports come in frame order, so a frame before the newest report without one of
        // its own failed to present and never gets one.
        if let Some(newest) = self.costs.iter().rposition(|c| c.compose.is_some()) {
            let mut k = 0;
            self.costs.retain(|c| {
                k += 1;
                k > newest || c.compose.is_some()
            });
        }
        'frames: while let Some(c) = self.costs.front() {
            let Some(compose) = &c.compose else {
                break;
            };
            let mut passes = Vec::new();
            for &point in c.submits.iter().chain(compose) {
                let Some(p) = self.device.pass_results(point) else {
                    break 'frames;
                };
                passes.extend(p);
            }
            let ms = |name| -> f64 {
                let named = passes.iter().filter(|p| p.name == name);
                named.map(|p| p.gpu_ms).sum()
            };
            let paint_ms = if c.paints_per_present > 0 {
                ms(UI_PASS) / f64::from(c.paints_per_present)
            } else {
                0.0
            };
            dynamic.measure(
                self.started.elapsed().as_secs_f64(),
                self.busy.add(&passes),
                ms(FG_PASS),
                c.generated,
                paint_ms,
            );
            self.costs.pop_front();
        }
        while self.costs.len() > COST_REPORTS {
            self.costs.pop_front();
        }
    }

    /// The frame the last [`begin_frame`](Self::begin_frame) opened, until
    /// [`present`](Self::present) hands it over.
    pub fn frame(&mut self) -> Option<DisplayFrame<'_>> {
        let b = self.begun.as_ref()?;
        Some(DisplayFrame {
            slot: &mut self.slots[b.slot],
            field: &mut self.field,
            device: &self.device,
            display: b.display,
            extent: b.extent,
            wait: b.wait,
            generated: b.generated,
            ui_per_present: b.ui_per_present,
        })
    }

    /// Records the open frame's frame generation into `list`, the list compose wrote the
    /// backbuffer with, after compose. Does nothing with frame generation off, for a frame whose
    /// view did not call [`DisplayFrame::frame_generation`] or that never wrote the backbuffer,
    /// or while the generated count is 0. `orr`'s `Frame::end` calls it before submitting.
    pub fn record_frame_generation(&mut self, list: &mut CommandList<'_>) -> Result<()> {
        let (Some(b), Some(fg)) = (&self.begun, &mut self.fg) else {
            return Ok(());
        };
        let _zone = orr_gpu::zone!("record frame generation");
        let (slot, previous_slot) =
            slot_and_previous(&mut self.slots, b.slot, fg.prev.map(|(_, slot)| slot));
        let view = slot.view.take();
        let Some(view) = view.filter(|_| slot.backbuffer_written && b.generated > 0) else {
            fg.reset = true;
            fg.prev = None;
            return Ok(());
        };
        let n = b.generated;
        let encoding = b.display.encoding;
        let backbuffer = slot.backbuffer.as_ref().expect("sized at begin_frame");
        if fg
            .feature
            .as_ref()
            .is_none_or(|(_, e, x)| (*e, *x) != (encoding, b.extent))
        {
            fg.feature = None;
            let feature = fg
                .backend
                .feature(&backbuffer.texture, encoding == OutputFormat::Hdr10Pq)?;
            fg.feature = Some((feature, encoding, b.extent));
            fg.reset = true;
        }
        let prev = fg
            .prev
            .map(|(camera, _)| camera)
            .filter(|p| view.camera.continues(p));
        let reset = fg.reset || view.reset || prev.is_none();
        if reset {
            fg.anchor = view.camera.position;
        }
        let previous_camera = prev.unwrap_or(view.camera);
        fg.prev = Some((view.camera, b.slot));
        fg.reset = false;

        if slot.generated.iter().any(|g| !g.fits(encoding, b.extent)) {
            slot.generated.clear();
        }
        while slot.generated.len() < n as usize {
            let image = encoded(&self.device, encoding, b.extent, "generated image")?;
            list.discard(&image.texture);
            slot.generated.push(image);
        }
        slot.check = fg.backend.interpolation_check();
        if slot.check.is_some() {
            let flag = match &slot.flag {
                Some(f) => Arc::clone(f),
                None => {
                    let f = Arc::new(self.device.gpu_malloc::<u32>(
                        MemoryKind::Readback,
                        1,
                        "interpolation disabled",
                    )?);
                    slot.flag = Some(Arc::clone(&f));
                    f
                }
            };
            let flag_ptr = flag.mapped_ptr().expect("readback memory is mapped");
            // SAFETY: the mapping lives as long as `flag`. No GPU work uses it now: the last
            // evaluate that wrote it completed before the present thread read it, which it did
            // before the slot came back to this frame.
            unsafe { flag_ptr.as_ptr().write_volatile(0) };
        }
        let flag = slot.flag.as_deref().filter(|_| slot.check.is_some());
        let previous_backbuffer = previous_slot
            .filter(|_| !reset)
            .and_then(|p| p.backbuffer.as_ref())
            .map(|p| &p.texture);

        let distortion = self
            .field
            .as_ref()
            .filter(|_| slot.field_used)
            .map(DistortionField::current_texture);
        let outputs: Vec<&Texture> = slot.generated[..n as usize]
            .iter()
            .map(|g| &g.texture)
            .collect();
        let inputs = FrameGenerationInputs {
            backbuffer: &backbuffer.texture,
            previous_backbuffer,
            depth: &view.depth,
            motion: &view.motion,
            distortion,
            outputs: &outputs,
            disable_interpolation: flag,
            camera: view.camera,
            previous_camera,
            anchor: fg.anchor,
            jitter: view.jitter,
            delta_time: view.delta_time,
            reset,
            frame_id: b.frame,
            not_rendering_scene: view.not_rendering_scene,
        };
        let (feature, _, _) = fg.feature.as_mut().expect("made above");
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        list.begin_pass(FG_PASS, false);
        let recorded = feature.record(list, &inputs);
        list.end_pass();
        recorded?;
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        slot.recorded = n;
        Ok(())
    }

    /// Hands the frame opened by the last [`begin_frame`](Self::begin_frame) to the present thread,
    /// whose submits wait the frame's `submits` (in order, the last completing after the others),
    /// and returns without waiting. Reports an error the present thread hit since the last call.
    /// `exact`: the frame's passes were timed exactly, so they didn't overlap, and its GPU time is
    /// not the cost dynamic frame generation weighs.
    pub fn present(&mut self, submits: &[TimelinePoint], exact: bool) -> Result<()> {
        let _zone = orr_gpu::zone!("hand to present thread");
        let after = *submits.last().expect("a frame submits");
        let failed = self.shared.lock().error.take();
        if let Some(e) = failed {
            return Err(e.into());
        }
        let Some(b) = self.begun.take() else {
            return Ok(());
        };
        let s = &self.slots[b.slot];
        let recorded = s.recorded as usize;
        let ui_used = s
            .ui_drawn
            .iter()
            .rposition(|&d| d)
            .map_or_default(|i| i + 1);
        let job = Job {
            frame: b.frame,
            slot: b.slot,
            after,
            display: b.display,
            mode: self.request.present_mode(),
            source: s
                .backbuffer_written
                .then(|| s.backbuffer.as_ref().expect("sized").sampled),
            ui: s.ui[..ui_used]
                .iter()
                .zip(&s.ui_drawn)
                .map(|(u, &drawn)| drawn.then(|| u.index()))
                .collect(),
            generated: s.generated[..recorded].iter().map(|g| g.sampled).collect(),
            flag: s.check.zip(s.flag.clone()).filter(|_| recorded > 0),
            min_images: MIN_IMAGES.max(self.fg.as_ref().map_or_default(|f| f.most() + 2)),
        };
        if !exact && self.fg.as_ref().is_some_and(|f| f.dynamic.is_some()) {
            self.costs.push_back(Cost {
                frame: b.frame,
                submits: submits.to_vec(),
                generated: s.recorded,
                paints_per_present: if b.ui_per_present { ui_used as u32 } else { 0 },
                compose: None,
            });
        }
        self.shared.lock().pending[b.slot] = true;
        let sent = self.jobs.as_ref().is_some_and(|j| j.send(job).is_ok());
        if !sent {
            self.shared.lock().pending[b.slot] = false;
            return Err(Error::Thread("the present thread has stopped".into()));
        }
        if let Some(watcher) = &self.watcher {
            // The recording may be over.
            let _ = watcher.send((b.frame, b.at));
        }
        Ok(())
    }

    /// Waits until the present thread has submitted every frame handed to it.
    pub fn wait_idle(&self) {
        let _zone = orr_gpu::zone!("wait for present thread");
        let mut state = self.shared.lock();
        while state.pending.contains(&true) {
            state = self
                .shared
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// The newest frame the present thread finished with.
    pub fn last_presented(&self) -> Option<Presented> {
        self.shared.lock().presented
    }
}

impl Drop for Display {
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(t) = self.thread.take()
            && t.join().is_err()
        {
            log::error!("the present thread panicked");
        }
    }
}

/// Slot `index` and slot `previous`, unless that is the same slot.
fn slot_and_previous(
    slots: &mut [Slot],
    index: usize,
    previous: Option<usize>,
) -> (&mut Slot, Option<&Slot>) {
    match previous.filter(|&p| p != index) {
        Some(previous) => {
            let [slot, previous] = slots
                .get_disjoint_mut([index, previous])
                .expect("two distinct slots");
            (slot, Some(previous))
        }
        None => (&mut slots[index], None),
    }
}

/// What compose-UI composes into each presented image: the generated images, then the
/// frame's own (`source`, black without one), each with its UI layer. Generated image j
/// takes layer j when the frame drew one per presented image; the frame's own image takes
/// the last.
fn presented_images(
    generated: &[TextureIndex],
    source: Option<TextureIndex>,
    ui: &[Option<TextureIndex>],
) -> Vec<(ComposeSource, Option<TextureIndex>)> {
    let own = ui.last().copied().flatten();
    generated
        .iter()
        .enumerate()
        .map(|(j, &g)| (ComposeSource::Encoded(g), ui.get(j).copied().unwrap_or(own)))
        .chain([(
            source.map_or(ComposeSource::Black, ComposeSource::Encoded),
            own,
        )])
        .collect()
}

pub(crate) fn encoded(
    gpu: &Device,
    encoding: OutputFormat,
    extent: [u32; 2],
    name: &str,
) -> Result<Encoded, orr_gpu::Error> {
    let format = match encoding {
        OutputFormat::Sdr => Format::Bgra8Unorm,
        OutputFormat::Hdr10Pq => Format::A2b10g10r10Unorm,
        OutputFormat::ScRgb => Format::Rgba16Float,
    };
    // MetalFX writes generated images as render targets.
    let desc = TextureDesc::d2(
        format,
        extent[0],
        extent[1],
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COLOR,
    );
    let texture = gpu.create_texture(&desc, TextureMemory::Dedicated, name)?;
    let view = ViewDesc::default();
    let mut slots = ImageSlots::new(gpu);
    Ok(Encoded {
        storage: slots.storage(&texture, &view)?,
        sampled: slots.sampled(&texture, &view)?,
        texture,
        encoding,
        _slots: slots,
    })
}

/// The present thread's state.
struct Presenter {
    device: Device,
    screen: Screen,
    compose: ComposeKernel,
    /// Per frame slot, one compose root per presented image, with the submit that last
    /// read it.
    roots: Vec<Vec<(ComposeRoot, Option<TimelinePoint>)>>,
}

/// Where the present thread presents to.
enum Screen {
    Window {
        swapchain: Swapchain,
        latency: Option<LowLatency>,
        /// The encoding and metadata last given to the swapchain.
        format: Option<(OutputFormat, Option<HdrMetadata>)>,
    },
    Offscreen(Offscreen),
}

impl Screen {
    fn latency(&self) -> Option<&LowLatency> {
        match self {
            Self::Window { latency, .. } => latency.as_ref(),
            Self::Offscreen(_) => None,
        }
    }

    fn supported_formats(&self) -> &[OutputFormat] {
        match self {
            Self::Window { swapchain, .. } => swapchain.supported_formats(),
            Self::Offscreen(_) => &[
                OutputFormat::Sdr,
                OutputFormat::Hdr10Pq,
                OutputFormat::ScRgb,
            ],
        }
    }

    fn refresh(&self) -> Refresh {
        match self {
            Self::Window { swapchain, .. } => swapchain.refresh(),
            Self::Offscreen(_) => Refresh {
                interval: None,
                variable: false,
            },
        }
    }
}

impl Presenter {
    fn run(mut self, jobs: &Receiver<Job>, shared: &Shared) {
        orr_gpu::name_thread!("orr present");
        while let Ok(job) = jobs.recv() {
            let result = self.present(&job);
            if let (Err(e), Screen::Offscreen(screen)) = (&result, &mut self.screen) {
                // What reads the images may notice before the next `begin_frame` returns it.
                log::error!("frame {} has no image: {e}", job.frame);
                screen.end();
            }
            let refresh = self.screen.refresh();
            let mut state = shared.lock();
            state.pending[job.slot] = false;
            match result {
                Ok((presented, points)) => {
                    state.presented = Some(presented);
                    if let Some(&last) = points.last() {
                        state.released[job.slot] = Some(last);
                    }
                    if state.compose.len() == COST_REPORTS {
                        state.compose.pop_front();
                    }
                    state.compose.push_back((job.frame, points));
                }
                Err(e) => state.error = Some(e),
            }
            let supported = self.screen.supported_formats();
            if state.supported != supported {
                state.supported = supported.to_vec();
            }
            state.refresh = refresh;
            drop(state);
            shared.changed.notify_all();
        }
    }

    /// The present path of one frame, bracketed by `PresentStart` and `PresentEnd`.
    fn present(&mut self, job: &Job) -> Result<(Presented, Vec<TimelinePoint>), orr_gpu::Error> {
        let _zone = orr_gpu::zone!("present frame", &format!("frame {}", job.frame));
        self.mark(job.frame, LatencyMarker::PresentStart);
        let result = self.compose_and_present(job);
        self.mark(job.frame, LatencyMarker::PresentEnd);
        result
    }

    fn mark(&self, frame: u64, marker: LatencyMarker) {
        if let Some(l) = self.screen.latency() {
            l.marker(frame, marker);
        }
    }

    fn compose_and_present(
        &mut self,
        job: &Job,
    ) -> Result<(Presented, Vec<TimelinePoint>), orr_gpu::Error> {
        let encoding = job.display.encoding;
        let mut presented = Presented {
            frame: job.frame,
            present_id: None,
            generated: 0,
            encoding,
            extent: [0; 2],
        };
        let queue = self
            .device
            .queue(QueueKind::Present)
            .expect("a display needs the Present queue");
        let patience = self.device.caps().patience();
        let (swapchain, shown) = match &mut self.screen {
            Screen::Window {
                swapchain, format, ..
            } => (swapchain, format),
            Screen::Offscreen(screen) => {
                let roots = &mut self.roots[job.slot];
                if roots.is_empty() {
                    roots.push((ComposeRoot::new(&self.device)?, None));
                }
                let own = presented_images(&[], job.source, &job.ui)[0];
                let point = screen.present(queue, &self.compose, &mut roots[0].0, job, own)?;
                presented.extent = screen.extent();
                return Ok((presented, point.into_iter().collect()));
            }
        };
        let format = (encoding, job.display.hdr_metadata());
        if *shown != Some(format) {
            if !swapchain.supported_formats().contains(&encoding) {
                return Ok((presented, Vec::new()));
            }
            swapchain.set_format(format.0, format.1)?;
            *shown = Some(format);
        }
        swapchain.set_min_images(job.min_images);
        swapchain.set_present_mode(job.mode);

        let mut interpolated = true;
        if let Some((check, flag)) = &job.flag {
            let _zone = orr_gpu::zone!("wait for interpolation check");
            // The frame's evaluates set the flag.
            queue.wait(job.after, patience)?;
            interpolated = !check(flag);
        }
        let generated = if interpolated { job.generated.len() } else { 0 };
        let sources = presented_images(&job.generated[..generated], job.source, &job.ui);
        let generated = generated as u32;
        let batch = sources.len() as u32;
        let roots = &mut self.roots[job.slot];
        while roots.len() < sources.len() {
            roots.push((ComposeRoot::new(&self.device)?, None));
        }

        let mut points = Vec::with_capacity(sources.len());
        for (k, ((source, ui), (root, last))) in
            sources.into_iter().zip(roots.iter_mut()).enumerate()
        {
            // Everything that can fail before the submit runs before the acquire.
            if let Some(p) = last.take() {
                let _zone = orr_gpu::zone!("wait for compose root");
                queue.wait(p, patience)?;
            }
            let mut list = queue.command_list()?;
            let acquire = orr_gpu::zone!("acquire");
            let Some(image) = swapchain.acquire()? else {
                break;
            };
            drop(acquire);
            self.compose.record(
                &mut list,
                root,
                &ComposePass {
                    source,
                    ui,
                    target: image.storage(),
                    extent: image.extent(),
                    display: &job.display,
                },
            );
            let point = match queue.submit_present(vec![list], &[job.after], &image) {
                Ok(point) => point,
                Err(e) => {
                    if let Err(d) = swapchain.discard(image) {
                        log::warn!("discarding a swapchain image: {d}");
                    }
                    return Err(e);
                }
            };
            *last = Some(point);
            points.push(point);
            presented.encoding = image.format();
            presented.extent = image.extent();
            let metered = (k == 0 && batch > 1).then_some(batch);
            let present = orr_gpu::zone!("present");
            let id = swapchain.present(image, metered)?;
            drop(present);
            orr_gpu::frame_mark!("presented image");
            if (k as u32) < generated {
                presented.generated += 1;
            } else {
                presented.present_id = Some(id);
            }
        }
        Ok((presented, points))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_presented_image_takes_its_own_ui_layer() {
        let t = TextureIndex;
        let generated = [t(1), t(2), t(3)];
        let layers = [Some(t(10)), Some(t(11)), Some(t(12)), Some(t(13))];
        let images = presented_images(&generated, Some(t(4)), &layers);
        let ui: Vec<_> = images.iter().map(|&(_, u)| u).collect();
        assert_eq!(ui, layers);
        assert_eq!(images[3].0, ComposeSource::Encoded(t(4)));

        // Interpolation disabled: only the frame's own image, with its own layer.
        let images = presented_images(&[], Some(t(4)), &layers);
        assert_eq!(images, [(ComposeSource::Encoded(t(4)), Some(t(13)))]);

        // One layer over every image, and no UI without one.
        let images = presented_images(&generated, None, &[Some(t(10))]);
        assert!(images.iter().all(|&(_, u)| u == Some(t(10))));
        assert_eq!(images[3].0, ComposeSource::Black);
        assert!(
            presented_images(&generated, Some(t(4)), &[])
                .iter()
                .all(|&(_, u)| u.is_none())
        );
    }
}
