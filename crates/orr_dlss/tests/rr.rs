//! Ray reconstruction on a device that binds descriptor heaps, with synthetic noisy inputs.
#![cfg(ngx)]
#![allow(clippy::print_stderr)]

mod harness;

use harness::{Gpu, f16_bytes, f16_values};
use lye::vk;
use orr_dlss::raw::{Image, Ngx, RayReconstruction, RrInputs};
use orr_dlss::{DlssSdk, Mode, Quality};
use orr_gpu::{
    Allocation, CommandList, Device, Format, Hazards, MemoryKind, QueueKind, Stages, Texture,
    TextureDesc, TextureMemory, TextureRegion, TextureUsage,
};
use std::time::Duration;

/// A value RR never writes: negative alpha, and channel values no denoised pixel matches.
const SENTINEL: [f32; 4] = [-3.0, 0.125, -5.0, -7.0];

const PALETTE: [[f32; 3]; 4] = [
    [0.8, 0.3, 0.2],
    [0.2, 0.7, 0.3],
    [0.25, 0.35, 0.9],
    [0.75, 0.75, 0.7],
];

/// Noise-free radiance: 64-pixel tiles of four albedos lit by a vertical ramp.
fn base(x: u32, y: u32, render: [u32; 2]) -> [f32; 3] {
    let albedo = PALETTE[((x / 64 + y / 64) % 4) as usize];
    let light = 0.25 + 0.75 * (y as f32 + 0.5) / render[1] as f32;
    albedo.map(|a| a * light)
}

fn hash(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

/// One sample per pixel: the base times a uniform [0, 2) factor, so its mean is the base.
fn noisy_color(render: [u32; 2], frame: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity((render[0] * render[1] * 4) as usize);
    for y in 0..render[1] {
        for x in 0..render[0] {
            let n = hash(x ^ hash(y ^ hash(frame as u32 ^ 0x9e37_79b9)));
            let u = (n >> 8) as f32 / (1u32 << 24) as f32 * 2.0;
            let b = base(x, y, render);
            out.extend_from_slice(&[b[0] * u, b[1] * u, b[2] * u, 1.0]);
        }
    }
    out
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

struct Targets {
    color: Image,
    depth: Image,
    motion: Image,
    diffuse: Image,
    specular: Image,
    normals: Image,
    specular_motion: Image,
    overlay: Image,
}

/// The inputs that stay the same every frame: depth, motion, specular motion, diffuse
/// albedo, specular albedo, normal and roughness, overlay.
fn static_inputs(render: [u32; 2], overlay: Option<([u32; 4], [f32; 4])>) -> [Vec<u8>; 7] {
    let px = (render[0] * render[1]) as usize;
    let mut diffuse = Vec::with_capacity(px * 4);
    for y in 0..render[1] {
        for x in 0..render[0] {
            let a = PALETTE[((x / 64 + y / 64) % 4) as usize];
            diffuse.extend(a);
            diffuse.push(1.0);
        }
    }
    let mut over = vec![0.0f32; px * 4];
    if let Some((rect, value)) = overlay {
        for y in rect[1]..rect[3] {
            for x in rect[0]..rect[2] {
                let i = ((y * render[0] + x) * 4) as usize;
                over[i..i + 4].copy_from_slice(&value);
            }
        }
    }
    [
        0.5f32.to_le_bytes().repeat(px),
        vec![0; px * 4],
        vec![0; px * 4],
        f16_bytes(&diffuse),
        f16_bytes(&[0.04, 0.04, 0.04, 1.0]).repeat(px),
        f16_bytes(&[0.0, 0.0, 1.0, 0.5]).repeat(px),
        f16_bytes(&over),
    ]
}

/// Uploads the static inputs and returns the targets and the color staging buffer.
fn targets(
    gpu: &mut Gpu,
    render: [u32; 2],
    overlay: Option<([u32; 4], [f32; 4])>,
) -> (Targets, usize) {
    let px = (render[0] * render[1]) as usize;
    let t = Targets {
        color: gpu.image(render, vk::Format::R16G16B16A16_SFLOAT),
        depth: gpu.image(render, vk::Format::R32_SFLOAT),
        motion: gpu.image(render, vk::Format::R16G16_SFLOAT),
        diffuse: gpu.image(render, vk::Format::R16G16B16A16_SFLOAT),
        specular: gpu.image(render, vk::Format::R16G16B16A16_SFLOAT),
        normals: gpu.image(render, vk::Format::R16G16B16A16_SFLOAT),
        specular_motion: gpu.image(render, vk::Format::R16G16_SFLOAT),
        overlay: gpu.image(render, vk::Format::R16G16B16A16_SFLOAT),
    };
    let images = [
        &t.depth,
        &t.motion,
        &t.specular_motion,
        &t.diffuse,
        &t.specular,
        &t.normals,
        &t.overlay,
    ];
    let uploads = static_inputs(render, overlay);
    let staging: Vec<usize> = uploads.iter().map(|b| gpu.buffer(b.len() as u64)).collect();
    let color_staging = gpu.buffer(px as u64 * 8);
    gpu.begin();
    let all = [
        &t.color,
        &t.depth,
        &t.motion,
        &t.diffuse,
        &t.specular,
        &t.normals,
        &t.specular_motion,
        &t.overlay,
    ];
    gpu.to_general(&all);
    for ((image, bytes), &s) in images.iter().zip(&uploads).zip(&staging) {
        gpu.upload(s, image, bytes);
    }
    gpu.submit_wait();
    (t, color_staging)
}

fn inputs<'a>(
    t: &'a Targets,
    output: &'a Image,
    overlay: bool,
    jitter: [f32; 2],
    reset: bool,
) -> RrInputs<'a> {
    RrInputs {
        color: &t.color,
        color_before_transparency: None,
        depth: &t.depth,
        motion: &t.motion,
        diffuse_albedo: &t.diffuse,
        specular_albedo: &t.specular,
        normal_roughness: &t.normals,
        specular_motion: &t.specular_motion,
        transparency: overlay.then_some(&t.overlay),
        depth_of_field_guide: None,
        responsivity: None,
        output,
        reset,
        jitter,
    }
}

fn create(gpu: &Gpu, ngx: &Ngx, output: [u32; 2], quality: Quality) -> RayReconstruction {
    gpu.begin();
    // SAFETY: the command buffer is recording on NGX's device; the feature is dropped before
    // NGX and after the queue is idle.
    let rr = unsafe { RayReconstruction::new(ngx, gpu.cmd, output, quality, None) }.unwrap_or_else(
        |e| {
            for l in Ngx::take_log() {
                eprintln!("NGX: {l}");
            }
            panic!("RR create: {e} {:?}", ngx.support())
        },
    );
    gpu.submit_wait();
    rr
}

/// Runs `frames` frames of every feature on the same noisy inputs, each frame with heaps
/// bound. The last frame writes a fresh output cleared to the sentinel; returns those outputs.
fn run(
    gpu: &mut Gpu,
    features: &mut [(RayReconstruction, bool)],
    t: &Targets,
    color_staging: usize,
    frames: u64,
    (warm, last): &(Vec<Image>, Vec<Image>),
) -> Vec<Vec<f32>> {
    let classic = ClassicBind::new(&gpu.device);
    let readbacks: Vec<usize> = last
        .iter()
        .map(|o| gpu.buffer(u64::from(o.extent[0] * o.extent[1]) * 8))
        .collect();
    let render = features[0].0.render_size();

    // A heap bound in an earlier submission on the queue.
    gpu.begin();
    gpu.bind_heaps();
    gpu.to_general(&warm.iter().chain(last).collect::<Vec<_>>());
    for o in last {
        gpu.clear(o, SENTINEL);
    }
    gpu.submit_wait();

    for frame in 0..frames {
        let outputs = if frame + 1 == frames { last } else { warm };
        gpu.begin();
        gpu.bind_heaps();
        gpu.upload(
            color_staging,
            &t.color,
            &f16_bytes(&noisy_color(render, frame)),
        );
        gpu.barrier();
        // SAFETY: recording on the device the bind was created on.
        unsafe { classic.record(&gpu.device, gpu.cmd) };
        for ((rr, overlay), output) in features.iter_mut().zip(outputs) {
            let jitter = rr.jitter(frame);
            // SAFETY: recording on NGX's device; every image lives as long as `gpu`.
            unsafe { rr.record(gpu.cmd, &inputs(t, output, *overlay, jitter, frame == 0)) }
                .expect("RR evaluate");
        }
        gpu.barrier();
        if frame + 1 == frames {
            for (o, &r) in last.iter().zip(&readbacks) {
                gpu.download(o, r);
            }
        }
        gpu.submit_wait();
    }
    // SAFETY: the queue is idle.
    unsafe { classic.destroy(&gpu.device) };
    last.iter()
        .zip(&readbacks)
        .map(|(o, &r)| f16_values(gpu.bytes(r), (o.extent[0] * o.extent[1] * 4) as usize))
        .collect()
}

/// Asserts RR wrote every pixel with a finite value and kept the input's mean radiance.
fn check_output(out: &[f32], render: [u32; 2]) {
    let pixels = out.as_chunks::<4>().0;
    let untouched = pixels.iter().filter(|p| **p == SENTINEL).count();
    assert_eq!(
        untouched,
        0,
        "{untouched} of {} pixels kept the sentinel",
        pixels.len()
    );
    assert!(out.iter().all(|v| v.is_finite()), "non-finite output");
    let expect = mean_base(render);
    for c in 0..3 {
        let mean = pixels.iter().map(|p| f64::from(p[c])).sum::<f64>() / pixels.len() as f64;
        let rel = (mean - expect[c]).abs() / expect[c];
        assert!(
            rel < 0.1,
            "channel {c} mean {mean:.4}, input mean {:.4}",
            expect[c]
        );
    }
}

/// Output images for `count` features: one for the frames before the last, one for the last.
fn outputs(gpu: &mut Gpu, size: [u32; 2], count: usize) -> (Vec<Image>, Vec<Image>) {
    let mut make = || Vec::from_fn(count, |_| gpu.image(size, vk::Format::R16G16B16A16_SFLOAT));
    (make(), make())
}

fn validation_clean(gpu: &Gpu) {
    if gpu.validation {
        assert_eq!(Gpu::validation_messages(), 0, "validation messages");
        eprintln!("NGX-internal sync hazards: {}", Gpu::ngx_hazards());
    }
}

#[test]
fn rr_performance_and_dlaa_overwrite_every_pixel_after_heap_binds() {
    let mut gpu = Gpu::new(true);
    // SAFETY: the device has NGX's extensions and outlives `ngx`.
    let ngx = unsafe { Ngx::new(gpu.raw(), harness::PROJECT_ID) }.expect("NGX init");
    assert!(ngx.support().rr, "ray reconstruction unavailable");

    let uhd = outputs(&mut gpu, [3840, 2160], 1);
    let hd = outputs(&mut gpu, [1920, 1080], 1);
    Ngx::take_log();
    let rr = create(&gpu, &ngx, [3840, 2160], Quality::Fixed(Mode::Performance));
    assert_eq!(rr.render_size(), [1920, 1080]);
    let preset = rr.applied_preset(&Ngx::take_log());
    let (t, staging) = targets(&mut gpu, rr.render_size(), None);
    let out = run(&mut gpu, &mut [(rr, false)], &t, staging, 8, &uhd);
    check_output(&out[0], [1920, 1080]);
    eprintln!("applied preset {preset:?}");

    let dlaa = create(&gpu, &ngx, [1920, 1080], Quality::Fixed(Mode::Dlaa));
    assert_eq!(dlaa.render_size(), [1920, 1080]);
    let out = run(&mut gpu, &mut [(dlaa, false)], &t, staging, 8, &hd);
    check_output(&out[0], [1920, 1080]);
    validation_clean(&gpu);
}

#[test]
fn transparency_layer_is_composited_after_denoising() {
    let mut gpu = Gpu::new(true);
    // SAFETY: as above.
    let ngx = unsafe { Ngx::new(gpu.raw(), harness::PROJECT_ID) }.expect("NGX init");
    let output = [1920, 1080];
    let images = outputs(&mut gpu, output, 2);
    let plain = create(&gpu, &ngx, output, Quality::Fixed(Mode::Performance));
    let layered = create(&gpu, &ngx, output, Quality::Fixed(Mode::Performance));
    let render = plain.render_size();
    assert_eq!(render, [960, 540]);
    // Premultiplied color, coverage 0.5.
    let overlay = [0.3, 0.1, 0.05, 0.5];
    let rect = [300, 150, 600, 400];
    let (t, staging) = targets(&mut gpu, render, Some((rect, overlay)));
    let out = run(
        &mut gpu,
        &mut [(plain, false), (layered, true)],
        &t,
        staging,
        16,
        &images,
    );

    let (mut sum, mut worst, mut n) = (0.0f64, 0.0f64, 0);
    let inset = 8;
    for y in rect[1] * 2 + inset..rect[3] * 2 - inset {
        for x in rect[0] * 2 + inset..rect[2] * 2 - inset {
            let i = ((y * output[0] + x) * 4) as usize;
            for c in 0..3 {
                let composite = f64::from(overlay[c])
                    + (1.0 - f64::from(overlay[3])) * f64::from(out[0][i + c]);
                let rel = (f64::from(out[1][i + c]) - composite).abs() / composite;
                sum += rel;
                worst = worst.max(rel);
                n += 1;
            }
        }
    }
    eprintln!(
        "overlay: mean rel {:.5}, worst {:.5}",
        sum / f64::from(n),
        worst
    );
    assert!(
        sum / f64::from(n) < 0.02,
        "mean relative error {}",
        sum / f64::from(n)
    );
    validation_clean(&gpu);
}

/// RR on `sdk`; a failure prints NGX's log.
fn create_on_orr(sdk: &DlssSdk, output: [u32; 2], quality: Quality) -> orr_dlss::RayReconstruction {
    orr_dlss::RayReconstruction::new(sdk, output, quality, None).unwrap_or_else(|e| {
        for l in Ngx::take_log() {
            eprintln!("NGX: {l}");
        }
        panic!("RR create: {e}")
    })
}

/// Runs RR through the orr_gpu API for `frames` frames on the inputs `targets` makes, on
/// `kind`, a queue that binds heaps in every list. The last frame writes a fresh output
/// cleared to the sentinel; returns it.
fn run_on_orr(
    device: &Device,
    sdk: &DlssSdk,
    kind: QueueKind,
    output: [u32; 2],
    quality: Quality,
    frames: u64,
) -> Vec<f32> {
    let mut rr = create_on_orr(sdk, output, quality);
    let render = rr.render_size();
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let texture = |format, size: [u32; 2], name| {
        let desc = TextureDesc::d2(format, size[0], size[1], usage);
        device
            .create_texture(&desc, TextureMemory::Dedicated, name)
            .expect("texture")
    };
    let statics: Vec<Texture> = [
        Format::R32Float,
        Format::Rg16Float,
        Format::Rg16Float,
        Format::Rgba16Float,
        Format::Rgba16Float,
        Format::Rgba16Float,
        Format::Rgba16Float,
    ]
    .into_iter()
    .map(|f| texture(f, render, "rr input"))
    .collect();
    let color = texture(Format::Rgba16Float, render, "rr color");
    let warm = texture(Format::Rgba16Float, output, "rr warm output");
    let last = texture(Format::Rgba16Float, output, "rr output");
    let pixels = u64::from(output[0] * output[1]);
    let readback: Allocation<u8> = device
        .gpu_malloc(MemoryKind::Readback, pixels * 8, "rr readback")
        .expect("readback");
    let mut uploads = Vec::new();
    let mut upload = |list: &mut CommandList<'_>, t: &Texture, bytes: &[u8]| {
        let mut a: Allocation<u8> = device
            .gpu_malloc(MemoryKind::Upload, bytes.len() as u64, "rr upload")
            .expect("upload");
        a.as_mut_slice().unwrap().copy_from_slice(bytes);
        list.copy_to_texture(t, &TextureRegion::whole_mip(t.desc(), 0), a.gpu());
        uploads.push(a);
    };

    let queue = device.queue(kind).unwrap();
    for frame in 0..frames {
        let mut list = queue.command_list().expect("list");
        if frame == 0 {
            for t in statics.iter().chain([&color, &warm, &last]) {
                list.discard(t);
            }
            for (t, bytes) in statics.iter().zip(static_inputs(render, None)) {
                upload(&mut list, t, &bytes);
            }
        }
        let out = if frame + 1 == frames {
            upload(
                &mut list,
                &last,
                &f16_bytes(&SENTINEL).repeat(pixels as usize),
            );
            &last
        } else {
            &warm
        };
        upload(&mut list, &color, &f16_bytes(&noisy_color(render, frame)));
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        let s = &statics;
        let inputs = orr_dlss::RrInputs {
            color: &color,
            color_before_transparency: None,
            depth: &s[0],
            motion: &s[1],
            specular_motion: &s[2],
            diffuse_albedo: &s[3],
            specular_albedo: &s[4],
            normal_roughness: &s[5],
            transparency: None,
            depth_of_field_guide: None,
            responsivity: None,
            output: out,
            reset: frame == 0,
            jitter: rr.jitter(frame),
        };
        rr.record(&mut list, &inputs).expect("RR evaluate");
        list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        if frame + 1 == frames {
            list.copy_from_texture(
                readback.gpu(),
                &last,
                &TextureRegion::whole_mip(last.desc(), 0),
            );
        }
        let done = queue.submit(vec![list], &[]).expect("submit");
        queue.wait(done, Duration::from_secs(30)).expect("wait");
    }
    device.collect_garbage();
    f16_values(readback.as_slice().unwrap(), pixels as usize * 4)
}

/// RR on the Render queue and on the render thread's compute-family queue both match the
/// raw harness bit for bit.
#[test]
fn rr_on_an_orr_device_matches_the_raw_harness() {
    let (output, frames) = ([1920, 1080], 8);
    // The harness device holds the NGX turn for the whole test.
    let mut gpu = Gpu::new(true);
    // SAFETY: the device has NGX's extensions and outlives `ngx`.
    let ngx = unsafe { Ngx::new(gpu.raw(), harness::PROJECT_ID) }.expect("NGX init");
    let images = outputs(&mut gpu, output, 1);
    let rr = create(&gpu, &ngx, output, Quality::Fixed(Mode::Performance));
    let (t, staging) = targets(&mut gpu, rr.render_size(), None);
    let reference = run(&mut gpu, &mut [(rr, false)], &t, staging, frames, &images).remove(0);

    let device = harness::orr_device("orr_dlss tests");
    let sdk = DlssSdk::new(&device, harness::PROJECT_ID).expect("NGX init on an orr device");
    assert!(sdk.support().rr, "ray reconstruction unavailable");
    for kind in [QueueKind::Render, QueueKind::Compute] {
        let out = run_on_orr(
            &device,
            &sdk,
            kind,
            output,
            Quality::Fixed(Mode::Performance),
            frames,
        );
        check_output(&out, [960, 540]);
        // RR is bit-deterministic for identical inputs.
        let differ = out.iter().zip(&reference).filter(|(a, b)| a != b).count();
        assert_eq!(
            differ,
            0,
            "{kind:?}: {differ} of {} values differ from the harness",
            out.len()
        );
    }
    drop(sdk);
    assert_eq!(device.validation_messages(), 0, "orr device validation");
    validation_clean(&gpu);
}

/// A dropped feature holds NGX until the device collects it, which can be after a new SDK has
/// started on the same device.
#[test]
fn an_sdk_keeps_working_through_the_release_of_an_older_feature() {
    let _turn = harness::ngx_turn();
    let device = harness::orr_device("orr_dlss tests");
    let create = |sdk: &DlssSdk| create_on_orr(sdk, [256, 256], Quality::Fixed(Mode::Performance));
    let old = DlssSdk::new(&device, harness::PROJECT_ID).expect("NGX init");
    drop(create(&old));
    drop(old);
    let sdk = DlssSdk::new(&device, harness::PROJECT_ID).expect("NGX on the same device");
    device.collect_garbage();
    drop(create(&sdk));
    drop(sdk);
    device.collect_garbage();
    assert_eq!(device.validation_messages(), 0, "orr device validation");
}

/// A static one-binding classic descriptor set. Once any command buffer on a queue has bound a
/// descriptor heap, NGX evaluations on that queue report success and write nothing, unless a
/// classic descriptor-set bind precedes them in the same command buffer.
struct ClassicBind {
    sampler: vk::Sampler,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
}

impl ClassicBind {
    fn new(device: &lye::Device) -> Self {
        // SAFETY: plain object creation on a live device; `destroy` frees every object.
        unsafe {
            let sampler = device
                .create_sampler(&vk::SamplerCreateInfo::default(), None)
                .expect("vkCreateSampler");
            let samplers = [sampler];
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .immutable_samplers(&samplers)];
            let set_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .expect("vkCreateDescriptorSetLayout");
            let set_layouts = [set_layout];
            let layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                    None,
                )
                .expect("vkCreatePipelineLayout");
            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 1,
            }];
            let pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .expect("vkCreateDescriptorPool");
            let set = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&set_layouts),
                )
                .expect("vkAllocateDescriptorSets")[0];
            Self {
                sampler,
                set_layout,
                layout,
                pool,
                set,
            }
        }
    }

    /// Records the bind on the compute bind point.
    ///
    /// # Safety
    ///
    /// `cmd` is recording on `device`, the device this was created on.
    unsafe fn record(&self, device: &lye::Device, cmd: vk::CommandBuffer) {
        // SAFETY: forwarded from the caller.
        unsafe {
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
        }
    }

    /// # Safety
    ///
    /// `device` is the device this was created on, and no pending command buffer uses it.
    unsafe fn destroy(self, device: &lye::Device) {
        // SAFETY: forwarded from the caller.
        unsafe {
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_sampler(self.sampler, None);
        }
    }
}
