//! Ray reconstruction of synthetic noisy inputs.

use std::time::Duration;

use half::f16;
use orr_gpu::{
    Allocation, Device, Format, Hazards, MemoryKind, QueueKind, Stages, Texture, TextureRegion,
};
use orr_output::dlss::raw::Ngx;
use orr_output::dlss::{DlssSdk, Mode, Quality, RayReconstruction, RrInputs};
use tests::gpu::assert_clean_on;
use tests::output::dlss::{PROJECT_ID, dlss};
use tests::output::wall::{filled, texture};

const WAIT: Duration = Duration::from_secs(30);
/// A value RR never writes: negative alpha, and channel values no denoised pixel matches.
const SENTINEL: [f32; 4] = [-3.0, 0.125, -5.0, -7.0];

const PALETTE: [[f32; 3]; 4] = [
    [0.8, 0.3, 0.2],
    [0.2, 0.7, 0.3],
    [0.25, 0.35, 0.9],
    [0.75, 0.75, 0.7],
];

/// 64-pixel tiles of four albedos.
fn albedo(x: u32, y: u32) -> [f32; 3] {
    PALETTE[((x / 64 + y / 64) % 4) as usize]
}

/// Noise-free radiance: the tiles lit by a vertical ramp.
fn base(x: u32, y: u32, render: [u32; 2]) -> [f32; 3] {
    let light = 0.25 + 0.75 * (y as f32 + 0.5) / render[1] as f32;
    albedo(x, y).map(|a| a * light)
}

fn hash(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

/// `texel` at each pixel, by rows.
fn image([w, h]: [u32; 2], texel: impl Fn(u32, u32) -> [f32; 4]) -> Vec<[f16; 4]> {
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| texel(x, y).map(f16::from_f32))
        .collect()
}

/// One sample per pixel: the base times a uniform [0, 2) factor, so its mean is the base.
fn noisy_color(render: [u32; 2], frame: u64) -> Vec<[f16; 4]> {
    image(render, |x, y| {
        let n = hash(x ^ hash(y ^ hash(frame as u32 ^ 0x9e37_79b9)));
        let u = (n >> 8) as f32 / (1u32 << 24) as f32 * 2.0;
        let [r, g, b] = base(x, y, render).map(|c| c * u);
        [r, g, b, 1.0]
    })
}

fn mean_base(render: [u32; 2]) -> [f64; 3] {
    let mut sum = [0.0f64; 3];
    for y in 0..render[1] {
        for x in 0..render[0] {
            let b = base(x, y, render);
            (0..3).for_each(|c| sum[c] += f64::from(b[c]));
        }
    }
    sum.map(|s| s / f64::from(render[0] * render[1]))
}

/// A premultiplied color and coverage over a rectangle, by its corners in render pixels.
#[derive(Clone, Copy)]
struct Overlay {
    rect: [u32; 4],
    value: [f32; 4],
}

/// RR on `sdk`; a failure logs NGX's log.
fn create(sdk: &DlssSdk, output: [u32; 2], mode: Mode) -> RayReconstruction {
    Ngx::take_log();
    let made = RayReconstruction::new(sdk, output, Quality::Fixed(mode), None);
    let log = Ngx::take_log();
    let rr = made.unwrap_or_else(|e| panic!("RR create: {e}, NGX: {log:#?}"));
    log::info!(
        "{mode:?} at {output:?}: preset {:?}",
        rr.applied_preset(&log)
    );
    rr
}

/// Runs `frames` frames of `features`, all of one size, on the same noisy inputs, each with
/// `overlay` where its flag says so, on `kind`. The last frame writes a fresh output cleared to the
/// sentinel; returns those outputs.
fn run(
    device: &Device,
    kind: QueueKind,
    features: &mut [(RayReconstruction, bool)],
    overlay: Option<Overlay>,
    frames: u64,
) -> Vec<Vec<[f32; 4]>> {
    let (render, output) = (features[0].0.render_size(), features[0].0.output_size());
    let texel_count = (render[0] * render[1]) as usize;
    let input = |format, name| texture(device, format, render, name);
    let depth = input(Format::R32Float, "rr depth");
    let still = input(Format::Rg16Float, "rr motion");
    let diffuse = input(Format::Rgba16Float, "rr diffuse");
    let specular = input(Format::Rgba16Float, "rr specular");
    let normals = input(Format::Rgba16Float, "rr normals");
    let layer = input(Format::Rgba16Float, "rr overlay");
    let color = input(Format::Rgba16Float, "rr color");
    let outputs = |name| {
        Vec::from_fn(features.len(), |_| {
            texture(device, Format::Rgba16Float, output, name)
        })
    };
    let (warm, last) = (outputs("rr warm output"), outputs("rr output"));
    let pixels = u64::from(output[0] * output[1]);
    let readbacks: Vec<Allocation<[f16; 4]>> = Vec::from_fn(features.len(), |_| {
        device
            .gpu_malloc(MemoryKind::Readback, pixels, "rr readback")
            .expect("readback")
    });

    let queue = device.queue(kind).unwrap();
    for frame in 0..frames {
        let mut list = queue.command_list().expect("list");
        let mut held = Vec::new();
        let mut fill = |t: &Texture, texels: &[[f16; 4]]| {
            held.push(filled(device, &mut list, t, texels));
        };
        let flat = |v: [f32; 4]| vec![v.map(f16::from_f32); texel_count];
        fill(&color, &noisy_color(render, frame));
        if frame == 0 {
            let tiles = image(render, |x, y| {
                let [r, g, b] = albedo(x, y);
                [r, g, b, 1.0]
            });
            fill(&diffuse, &tiles);
            fill(&specular, &flat([0.04, 0.04, 0.04, 1.0]));
            fill(&normals, &flat([0.0, 0.0, 1.0, 0.5]));
            let covered = image(render, |x, y| match overlay {
                Some(Overlay {
                    rect: [x0, y0, x1, y1],
                    value,
                }) if (x0..x1).contains(&x) && (y0..y1).contains(&y) => value,
                _ => [0.0; 4],
            });
            fill(&layer, &covered);
        }
        let end = frame + 1 == frames;
        if end {
            let sentinel = vec![SENTINEL.map(f16::from_f32); pixels as usize];
            for t in &last {
                fill(t, &sentinel);
            }
        }
        if frame == 0 {
            held.push(filled(
                device,
                &mut list,
                &depth,
                &vec![0.5f32; texel_count],
            ));
            let none = vec![[f16::ZERO; 2]; texel_count];
            held.push(filled(device, &mut list, &still, &none));
            for t in &warm {
                list.discard(t);
            }
        }
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        let outputs = if end { &last } else { &warm };
        for ((rr, covered), output) in features.iter_mut().zip(outputs) {
            let inputs = RrInputs {
                color: &color,
                color_before_transparency: None,
                depth: &depth,
                motion: &still,
                specular_motion: &still,
                diffuse_albedo: &diffuse,
                specular_albedo: &specular,
                normal_roughness: &normals,
                transparency: covered.then_some(&layer),
                depth_of_field_guide: None,
                output,
                reset: frame == 0,
                jitter: rr.jitter(frame),
            };
            rr.record(&mut list, &inputs).expect("RR evaluate");
        }
        list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        if end {
            for (t, back) in last.iter().zip(&readbacks) {
                let whole = TextureRegion::whole_mip(t.desc(), 0);
                list.copy_from_texture(back.gpu().cast(), t, &whole);
            }
        }
        let done = queue.submit(vec![list], &[]).expect("submit");
        queue.wait(done, WAIT).expect("wait");
    }
    readbacks
        .iter()
        .map(|back| {
            let texels = back.as_slice().unwrap();
            texels.iter().map(|t| t.map(f16::to_f32)).collect()
        })
        .collect()
}

/// Asserts RR wrote every pixel with a finite value and kept the input's mean radiance.
fn check_output(out: &[[f32; 4]], render: [u32; 2]) {
    let untouched = out.iter().filter(|p| **p == SENTINEL).count();
    assert_eq!(
        untouched,
        0,
        "{untouched} of {} pixels kept the sentinel",
        out.len()
    );
    assert!(
        out.iter().flatten().all(|v| v.is_finite()),
        "non-finite output"
    );
    let expect = mean_base(render);
    for c in 0..3 {
        let mean = out.iter().map(|p| f64::from(p[c])).sum::<f64>() / out.len() as f64;
        let rel = (mean - expect[c]).abs() / expect[c];
        assert!(
            rel < 0.1,
            "channel {c} mean {mean:.4}, input mean {:.4}",
            expect[c]
        );
    }
}

/// NGX writes nothing on a queue that has bound a heap, unless the list binds a classic descriptor
/// set first.
#[test]
fn performance_and_dlaa_overwrite_every_pixel_after_heap_binds() {
    let (_turn, device, sdk) = dlss();
    assert!(sdk.support().rr, "ray reconstruction unavailable");
    for (output, mode) in [
        ([3840, 2160], Mode::Performance),
        ([1920, 1080], Mode::Dlaa),
    ] {
        let rr = create(&sdk, output, mode);
        let render = rr.render_size();
        assert_eq!(render, [1920, 1080]);
        let out = run(&device, QueueKind::Render, &mut [(rr, false)], None, 8);
        check_output(&out[0], render);
    }
    assert_clean_on(&device);
}

#[test]
fn the_render_and_compute_queues_denoise_alike() {
    let (_turn, device, sdk) = dlss();
    let [render, compute] = [QueueKind::Render, QueueKind::Compute].map(|kind| {
        let rr = create(&sdk, [1920, 1080], Mode::Performance);
        run(&device, kind, &mut [(rr, false)], None, 8).remove(0)
    });
    check_output(&render, [960, 540]);
    // RR is bit-deterministic for identical inputs.
    let differ = render.iter().zip(&compute).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "{differ} of {} pixels differ", render.len());
    assert_clean_on(&device);
}

#[test]
fn transparency_layer_is_composited_after_denoising() {
    let (_turn, device, sdk) = dlss();
    let output = [1920, 1080];
    let mut features =
        [false, true].map(|covered| (create(&sdk, output, Mode::Performance), covered));
    assert_eq!(features[0].0.render_size(), [960, 540]);
    let overlay = Overlay {
        rect: [300, 150, 600, 400],
        value: [0.3, 0.1, 0.05, 0.5],
    };
    let out = run(&device, QueueKind::Render, &mut features, Some(overlay), 16);

    let Overlay { rect, value } = overlay;
    let (mut sum, mut worst, mut n) = (0.0f64, 0.0f64, 0);
    let inset = 8;
    for y in rect[1] * 2 + inset..rect[3] * 2 - inset {
        for x in rect[0] * 2 + inset..rect[2] * 2 - inset {
            let i = (y * output[0] + x) as usize;
            for c in 0..3 {
                let composite =
                    f64::from(value[c]) + (1.0 - f64::from(value[3])) * f64::from(out[0][i][c]);
                let rel = (f64::from(out[1][i][c]) - composite).abs() / composite;
                sum += rel;
                worst = worst.max(rel);
                n += 1;
            }
        }
    }
    let mean = sum / f64::from(n);
    log::info!("overlay: mean relative error {mean:.5}, worst {worst:.5}");
    assert!(mean < 0.02, "mean relative error {mean}");
    assert_clean_on(&device);
}

/// A dropped feature holds NGX until the device collects it, which can be after a new SDK has
/// started on the same device.
#[test]
fn an_sdk_keeps_working_through_the_release_of_an_older_feature() {
    let (_turn, device, old) = dlss();
    let create = |sdk: &DlssSdk| create(sdk, [256, 256], Mode::Performance);
    drop(create(&old));
    drop(old);
    let sdk = DlssSdk::new(&device, PROJECT_ID).expect("NGX on the same device");
    device.wait_submitted(tests::gpu::patience()).unwrap();
    drop(create(&sdk));
    drop(sdk);
    device.wait_submitted(tests::gpu::patience()).unwrap();
    assert_clean_on(&device);
}
