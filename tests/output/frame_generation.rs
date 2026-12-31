//! Frame generation through `orr::Renderer` and a `Display` on a real window: a bar crossing
//! the window, shaded by a test kernel and shown with `Frame::compose`, with egui
//! windows and a cursor moving at constant speed over it. The display runs 2x, then 4x
//! where NGX allows it, then off, `Dynamic` on a PQ request, 2x on a scRGB request, off
//! again, and 4x with the UI drawn per presented image. Each frame presents its generated
//! images before itself, scRGB presents as PQ while frame generation is on, the UI hook runs
//! once per frame except with the UI per presented image, where it runs once per presented
//! image and the cursor advances by equal steps from image to image, every frame id keeps
//! one complete latency report, and the validation layer stays silent. Headless, a
//! lens-distorted pan keeps its generated images aligned through the distortion field.
#![cfg(all(windows, feature = "dlss"))]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use egui::epaint::ClippedShape;
use egui::{Color32, Context, FullOutput, Pos2, RawInput, Rect, Shape, TexturesDelta, vec2};
use orr::gpu::{
    Device, DeviceDesc, Format, MemoryKind, OutputFormat, QueueKind, QueueRequest, SpecData,
    StorageImageIndex, Texture, TextureDesc, TextureIndex, TextureMemory, TextureUsage,
    ViewDesc as ImageView,
};
use orr::output::dlss::DlssSdk;
use orr::output::{Display, DisplayRequest, FrameGenerationMode};
use orr::scene::{
    ConsumerMarker, FrameTime, Lens, Projection, RendererDesc, SceneId, TextureFilter, ViewDesc,
    ViewHistoryId,
};
use orr::{FrameDesc, Renderer};
use orr_egui::Painter;
use orr_math::{DVec3, Quat, UVec2, Vec2};
use orr_output::dlss::Uuid;
use tests::gpu::window::Window;
use tests::gpu::{check_latency_reports, watch_latency_markers};
use tests::output::pan::check_lens;
use tests::output::shaders::moving_bar;

const PROJECT_ID: Uuid = Uuid::from_u128(0x2f6b_91c4_5a0e_4d3b_b7e2_0c18_d94a_6e53);

/// NGX frame generation and the driver's latency reports are per process: a second test's
/// frames break the first one's report order, so one test runs at a time.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}
/// Frames per phase.
const PHASE: u64 = 160;
const PHASES: u64 = 7;
/// The phase that draws the UI per presented image.
const UI_PER_PRESENT: u64 = 6;
/// Frames into a phase before its generated count is checked: the feature and its history
/// settle first.
const SETTLE: u64 = 16;
const BAR_WIDTH: f32 = 64.0;
/// Pixels per rendered frame.
const SPEED: f32 = 6.0;
/// The cursor's speed, pixels per second.
const CURSOR_SPEED: f64 = 480.0;

/// The bar's images at one extent, as `Arc`s frame generation can keep for the frame.
struct Targets {
    extent: [u32; 2],
    color: Texture,
    color_sampled: TextureIndex,
    color_store: StorageImageIndex,
    depth: Arc<Texture>,
    depth_store: StorageImageIndex,
    motion: Arc<Texture>,
    motion_store: StorageImageIndex,
}

impl Targets {
    fn new(gpu: &Device, extent: [u32; 2]) -> Self {
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        let texture = |format, name| {
            gpu.create_texture(
                &TextureDesc::d2(format, extent[0], extent[1], usage),
                TextureMemory::Dedicated,
                name,
            )
            .unwrap()
        };
        let view = ImageView::default();
        let store = |t: &Texture| gpu.write_storage(gpu.alloc_image_slot().unwrap(), t, &view);
        let color = texture(Format::Rgba16Float, "bar color");
        let depth = Arc::new(texture(Format::R32Float, "bar depth"));
        let motion = Arc::new(texture(Format::Rg16Float, "bar motion"));
        Self {
            extent,
            color_sampled: gpu.write_sampled(gpu.alloc_image_slot().unwrap(), &color, &view),
            color_store: store(&color),
            depth_store: store(&depth),
            motion_store: store(&motion),
            color,
            depth,
            motion,
        }
    }
}

/// The mode, request and expected encoding of each phase; `None` for the request's own.
fn phase(
    p: u64,
    most: u32,
    recommended: FrameGenerationMode,
) -> (FrameGenerationMode, OutputFormat, OutputFormat) {
    use FrameGenerationMode::{Fixed, Off};
    use OutputFormat::{Hdr10Pq, ScRgb, Sdr};
    match p {
        0 => (Fixed(1), Sdr, Sdr),
        1 | 6 => (Fixed(most), Sdr, Sdr),
        2 => (Off, Sdr, Sdr),
        3 => (recommended, Hdr10Pq, Hdr10Pq),
        4 => (Fixed(1), ScRgb, Hdr10Pq),
        5 => (Off, ScRgb, ScRgb),
        _ => unreachable!(),
    }
}

#[test]
fn frame_generation_presents_generated_images_before_each_frame() {
    let _serial = serial();
    tests::gpu::log_to_stderr();
    let hooks = DlssSdk::device_hooks(PROJECT_ID);
    let records = test_util::dirs::compile_records();
    let gpu = Device::new(&DeviceDesc {
        name: "tests frame generation",
        hooks: &[&hooks],
        compile_records: records.as_deref(),
        queues: QueueRequest {
            render_compute: true,
            async_compute: true,
            copy: true,
            present: true,
        },
        ..DeviceDesc::from_env().expect("device settings")
    })
    .unwrap();
    let sdk = DlssSdk::new(&gpu, PROJECT_ID).unwrap();
    let support = sdk.support();
    if !support.fg {
        log::warn!("skipped: NGX offers no frame generation here");
        return;
    }
    let mut window = Window::new("orr frame generation", 1280, 720);
    let desc = RendererDesc::default();
    let request = |encoding| DisplayRequest {
        encoding: Some(encoding),
        vsync: false,
        ..DisplayRequest::default()
    };
    let mut display = Display::new(
        &gpu,
        window.window_handle(),
        window.display_handle(),
        &request(OutputFormat::Sdr),
        desc.frames_in_flight,
    )
    .unwrap();
    // The test asks for encodings the OS may have off.
    display.set_feed(None);
    let hdr = tests::output::offers_hdr(&display);
    if let Err(e) = display.set_frame_generation(sdk.clone(), FrameGenerationMode::Fixed(1)) {
        log::warn!("skipped: {e}");
        return;
    }
    watch_latency_markers(display.latency().expect("low latency"));
    let most = support.max_generated.min(3);
    let recommended = FrameGenerationMode::recommended(support.max_generated);

    let mut renderer = Renderer::new(&gpu, desc).unwrap();
    let bar = renderer
        .compute_pipeline(&moving_bar::MODULE, "main", SpecData::default())
        .unwrap();
    let mut roots = gpu
        .gpu_malloc::<moving_bar::Root>(
            MemoryKind::Upload,
            u64::from(desc.frames_in_flight),
            "bar roots",
        )
        .unwrap();
    let mut painter = Painter::new(&gpu, desc.frames_in_flight).unwrap();
    let ctx = Context::default();
    let mut pending = TexturesDelta::default();
    let mut targets: Option<Targets> = None;
    let mut reports = BTreeMap::new();
    let mut timings = Vec::new();
    let mut last_present_id = 0;
    let mut last = None;
    let mut checked = 0;
    let mut last_cursor: Option<f64> = None;
    let mut cursor_steps = 0;

    for i in 0..PHASE * PHASES {
        window.pump();
        let (mode, mut encoding, mut expected) = phase(i / PHASE, most, recommended);
        if !hdr {
            (encoding, expected) = (OutputFormat::Sdr, OutputFormat::Sdr);
        }
        let per_present = i / PHASE == UI_PER_PRESENT;
        if i.is_multiple_of(PHASE) {
            display.set_request(&request(encoding));
            display.set_frame_generation(sdk.clone(), mode).unwrap();
            display.set_ui_per_present(per_present);
            last_cursor = None;
        }
        let time = FrameTime {
            absolute: i as f64 / 60.0,
            delta: 1.0 / 60.0,
        };
        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &[],
                display: Some(&mut display),
            })
            .unwrap();
        let id = f.id();
        f.latency_marker(ConsumerMarker::SimulationStart);
        f.latency_marker(ConsumerMarker::SimulationEnd);
        let Some((_, extent)) = f.display() else {
            last = Some((id, f.end().unwrap()));
            continue;
        };
        if targets.as_ref().is_none_or(|t| t.extent != extent) {
            let t = Targets::new(&gpu, extent);
            let list = f.list().unwrap();
            for tex in [&t.color, &*t.depth, &*t.motion] {
                list.discard(tex);
            }
            targets = Some(t);
        }
        let t = targets.as_ref().unwrap();
        let travel = extent[0] as f32 - BAR_WIDTH;
        let slot = (id % u64::from(desc.frames_in_flight)) as usize;
        roots.as_mut_slice().unwrap()[slot] = moving_bar::Root {
            color: t.color_store,
            depth: t.depth_store,
            motion: t.motion_store,
            width: extent[0],
            height: extent[1],
            bar_left: (i as f32 * SPEED) % travel,
            bar_width: BAR_WIDTH,
            motion_u: -SPEED / extent[0] as f32,
        };
        let pipeline = f.pipeline(bar);
        let list = f.list().unwrap();
        list.begin_pass("moving_bar", false);
        list.dispatch(
            pipeline,
            roots.gpu().offset(slot as u64),
            [extent[0].div_ceil(8), extent[1].div_ceil(8), 1],
        );
        list.end_pass();
        f.compose(t.color_sampled, orr::output::Primaries::Rec709)
            .unwrap();
        let view = ViewDesc {
            scene: SceneId(0),
            history: ViewHistoryId(0),
            position: DVec3::ZERO,
            rotation: Quat::IDENTITY,
            projection: Projection::Centered {
                fov_y: 1.0,
                near: 0.1,
            },
            lens: Lens::default(),
            render_extent: UVec2::from(extent),
            output_extent: UVec2::from(extent),
            jitter: Vec2::ZERO,
            // The bar jumps back when it wraps.
            camera_cut: i.is_multiple_of(PHASE) || (i as f32 * SPEED) % travel < SPEED,
            mip_bias: 0.0,
            texture_filter: TextureFilter::Hardware,
            sample_index: 0,
            seed: 0,
        };
        f.frame_generation(&view, &t.depth, &t.motion, false);

        let FullOutput {
            textures_delta,
            shapes,
            pixels_per_point,
            ..
        } = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(
                    Pos2::ZERO,
                    vec2(extent[0] as f32, extent[1] as f32),
                )),
                time: Some(time.absolute),
                predicted_dt: time.delta,
                ..RawInput::default()
            },
            tests::output::ui::windows,
        );
        let primitives = ctx.tessellate(shapes, pixels_per_point);
        pending.append(textures_delta);
        // (presented, time offset, cursor position unwrapped) per run of the UI hook.
        let mut paints = Vec::new();
        f.ui_only(&mut |pass| {
            painter
                .update_textures(pass.cmd, id, std::mem::take(&mut pending))
                .unwrap();
            painter
                .paint(pass.cmd, id, &mut pass.layer, &primitives, pixels_per_point)
                .unwrap();
            let x = (time.absolute + f64::from(pass.time_offset)) * CURSOR_SPEED;
            let center = Pos2::new((x % f64::from(extent[0])) as f32, 24.0);
            let cursor = ctx.tessellate(
                vec![ClippedShape::new(
                    Rect::EVERYTHING,
                    Shape::circle_filled(center, 12.0, Color32::WHITE),
                )],
                pixels_per_point,
            );
            painter
                .paint(pass.cmd, id, &mut pass.layer, &cursor, pixels_per_point)
                .unwrap();
            paints.push((pass.presented, pass.time_offset, x));
        })
        .unwrap();
        last = Some((id, f.end().unwrap()));

        if per_present {
            let FrameGenerationMode::Fixed(n) = mode else {
                unreachable!()
            };
            let order: Vec<_> = paints.iter().map(|&(k, _, _)| k).collect();
            assert_eq!(order, (0..=n).collect::<Vec<_>>(), "frame {id}");
            let step = CURSOR_SPEED * f64::from(time.delta) / f64::from(n + 1);
            for &(_, _, x) in &paints {
                if let Some(prev) = last_cursor {
                    assert!(
                        ((x - prev) - step).abs() <= 0.1 * step,
                        "frame {id}: the cursor moved {} px, not {step} px",
                        x - prev
                    );
                    cursor_steps += 1;
                }
                last_cursor = Some(x);
            }
        } else {
            assert_eq!(paints, [(0, 0.0, paints[0].2)], "frame {id}");
        }

        if id.is_multiple_of(16) {
            timings.clear();
            display.latency().unwrap().timings(&mut timings);
            for r in &timings {
                reports.insert(r.frame_id, *r);
            }
        }
        if i % 8 == 7 && i % PHASE >= SETTLE {
            display.wait_idle();
            let p = display.last_presented().unwrap();
            assert_eq!(p.frame, id);
            let present_id = p.present_id.expect("presented");
            assert!(
                present_id > last_present_id + u64::from(p.generated),
                "the frame follows its generated images"
            );
            last_present_id = present_id;
            assert_eq!(p.encoding, expected, "frame {id}");
            match mode {
                FrameGenerationMode::Off => assert_eq!(p.generated, 0, "frame {id}"),
                FrameGenerationMode::Fixed(n) => assert_eq!(p.generated, n, "frame {id}"),
                FrameGenerationMode::Dynamic { max, .. } => {
                    assert!(p.generated <= max, "frame {id}");
                }
            }
            checked += 1;
        }
    }
    let (last_id, point) = last.unwrap();
    display.wait_idle();
    gpu.queue(QueueKind::Render)
        .unwrap()
        .wait(point, Duration::from_secs(10))
        .unwrap();
    assert!(checked > 0);
    assert!(cursor_steps > 0);
    check_latency_reports(&reports, last_id);
    drop(display);
    drop(painter);
    drop(roots);
    drop(targets);
    drop(renderer);
    gpu.collect_garbage();
    assert_eq!(
        gpu.validation_messages(),
        0,
        "validation messages (see the log)"
    );
}

/// Frame generation of a lens-distorted pan (`check_lens`).
#[test]
fn distorted_pan_keeps_mid_frame_flip() {
    let _serial = serial();
    tests::gpu::log_to_stderr();
    let hooks = DlssSdk::device_hooks(PROJECT_ID);
    let gpu = Device::new(&DeviceDesc {
        name: "tests lens frame generation",
        hooks: &[&hooks],
        ..DeviceDesc::from_env().expect("device settings")
    })
    .unwrap();
    let sdk = DlssSdk::new(&gpu, PROJECT_ID).unwrap();
    let support = sdk.support();
    if !support.fg {
        log::warn!("skipped: NGX offers no frame generation here");
        return;
    }
    check_lens(&gpu, &sdk, support.max_generated);
    assert_eq!(
        gpu.validation_messages(),
        0,
        "validation messages (see the log)"
    );
}
