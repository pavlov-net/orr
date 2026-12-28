//! Experiment: what ray reconstruction does to the mean of noisy light. A gray wall that faces the
//! camera, lit by noise whose mean is known, goes through it with plain guides; each row changes the
//! light's level, the noise's kind and variance, or one input. Prints the mean light after it over
//! the mean before it, after 1, 4, 16 and 64 frames and over the last 32, and what noise is left.
//! `ORR_BRIGHTNESS=text` runs the rows whose name holds `text`. The rows and noise are those of
//! `orr_metalfx`'s test of this name.
#![cfg(ngx)]
#![allow(clippy::print_stdout, clippy::print_stderr)]

mod harness;

use std::time::Duration;

use harness::{f16_bytes, f16_values};
use orr_dlss::raw::{Ngx, RR_TRIAL, RrTrial};
use orr_dlss::{DlssSdk, Mode, Quality, RayReconstruction, RrInputs};
use orr_gpu::{
    Allocation, CommandList, Device, Format, Hazards, MemoryKind, QueueKind, Stages, Texture,
    TextureDesc, TextureMemory, TextureRegion, TextureUsage,
};

const SIZE: usize = 256;
const FRAMES: u32 = 128;
const COUNTED: u32 = 32;
const DISTANCE: f32 = 5.0;
const NEAR: f32 = 0.1;
/// The frame at which [`Row::step`] takes effect.
const STEP: u32 = 64;

/// Light of mean 1.
#[derive(Clone, Copy, Debug)]
enum Noise {
    /// `1 / p` with chance `p`, 0 otherwise: a relative variance of `1 / p - 1`.
    Rare(f32),
    /// Between 0 and 2.
    Even,
    /// The logarithm is normal, of this relative variance.
    LogNormal(f32),
    /// This share of the light is noise as `Rare`'s, the rest always there.
    Part(f32, f32),
    /// `Rare` over blocks of pixels of this size.
    Blocks(f32, usize),
}

impl Noise {
    fn variance(self) -> f32 {
        match self {
            Self::Rare(p) | Self::Blocks(p, _) => 1.0 / p - 1.0,
            Self::Even => 1.0 / 3.0,
            Self::LogNormal(v) => v,
            Self::Part(p, share) => share * share * (1.0 / p - 1.0),
        }
    }
}

#[derive(Clone, Copy)]
struct Row {
    noise: Noise,
    level: f32,
    /// Pixels on a side of the output, and the mode that renders `SIZE` for it.
    output: (u32, Mode),
    preset: Option<u32>,
    diffuse: f32,
    specular: f32,
    roughness: f32,
    /// Zero light and coverage over everything.
    overlay: bool,
    /// The wall's albedo goes from 0.1 to 0.9 in squares of 16 pixels, and the light with it.
    squares: bool,
    /// Whether the camera's samples move within their pixels.
    jitter: bool,
    /// Drops the history every frame.
    reset: bool,
    trial: RrTrial,
    /// From [`STEP`] on the color is multiplied by this, as when an exposure changes.
    step: Option<f32>,
    /// Whether the scaler is told so by its pre-exposure and by its exposure scale.
    told: [bool; 2],
    /// Light over this many times the mean of the pixels up to so many away goes to them first.
    spill: Option<(usize, f32)>,
}

const NO_TRIAL: RrTrial = RrTrial {
    pre_exposure: None,
    exposure_scale: None,
    auto_exposure: false,
    ldr: false,
};

const ROW: Row = Row {
    noise: Noise::Rare(0.125),
    level: 1.0,
    output: (SIZE as u32, Mode::Dlaa),
    preset: None,
    diffuse: 0.5,
    specular: 0.04,
    roughness: 0.8,
    overlay: false,
    squares: false,
    jitter: true,
    reset: false,
    trial: NO_TRIAL,
    step: None,
    told: [false; 2],
    spill: None,
};

fn rows() -> Vec<(String, Row)> {
    let mut rows = Vec::new();
    let mut add = |name: String, row: Row| rows.push((name, row));
    add("base".into(), ROW);
    add("base again".into(), ROW);
    for noise in [
        Noise::Rare(1.0),
        Noise::Even,
        Noise::Rare(0.5),
        Noise::Rare(0.25),
        Noise::Rare(1.0 / 16.0),
        Noise::Rare(1.0 / 64.0),
        Noise::Rare(1.0 / 256.0),
        Noise::LogNormal(1.0),
        Noise::LogNormal(7.0),
        Noise::LogNormal(63.0),
        Noise::Part(0.125, 0.5),
        Noise::Part(0.125, 0.25),
        Noise::Blocks(0.125, 2),
        Noise::Blocks(0.125, 4),
    ] {
        add(format!("noise {noise:?}"), Row { noise, ..ROW });
    }
    for level in [0.01, 0.03, 0.1, 0.18, 0.3, 3.0, 10.0, 30.0, 100.0] {
        add(format!("level {level}"), Row { level, ..ROW });
        let noise = Noise::Rare(1.0);
        add(
            format!("level {level} no noise"),
            Row {
                noise,
                level,
                ..ROW
            },
        );
    }
    let trial = |trial: RrTrial| Row { trial, ..ROW };
    for v in [0.1, 1.0, 10.0] {
        let pre_exposure = Some(v);
        add(
            format!("pre-exposure {v}"),
            trial(RrTrial {
                pre_exposure,
                ..NO_TRIAL
            }),
        );
        let exposure_scale = Some(v);
        add(
            format!("exposure scale {v}"),
            trial(RrTrial {
                exposure_scale,
                ..NO_TRIAL
            }),
        );
    }
    let auto_exposure = true;
    add(
        "auto exposure".into(),
        trial(RrTrial {
            auto_exposure,
            ..NO_TRIAL
        }),
    );
    let ldr = true;
    add("not HDR".into(), trial(RrTrial { ldr, ..NO_TRIAL }));
    for (name, preset) in [("D", 4), ("E", 5), ("F", 6)] {
        let preset = Some(preset);
        add(format!("preset {name}"), Row { preset, ..ROW });
    }
    let reset = true;
    add("history dropped every frame".into(), Row { reset, ..ROW });
    for diffuse in [0.0, 0.05, 0.18, 1.0] {
        add(format!("diffuse {diffuse}"), Row { diffuse, ..ROW });
    }
    for specular in [0.0, 0.5, 1.0] {
        let row = Row {
            specular,
            diffuse: 0.0,
            ..ROW
        };
        add(format!("specular {specular}"), row);
    }
    for roughness in [0.0, 0.3, 1.0] {
        add(format!("roughness {roughness}"), Row { roughness, ..ROW });
    }
    let overlay = true;
    add("overlay".into(), Row { overlay, ..ROW });
    let jitter = false;
    add("no jitter".into(), Row { jitter, ..ROW });
    let output = (2 * SIZE as u32, Mode::Performance);
    add("upscaled 2".into(), Row { output, ..ROW });
    let squares = true;
    add("squares".into(), Row { squares, ..ROW });
    let noise = Noise::Rare(1.0);
    let row = Row {
        squares,
        noise,
        ..ROW
    };
    add("squares no noise".into(), row);
    for (kind, noise, level) in [
        ("no noise", Noise::Rare(1.0), 0.18),
        ("even noise", Noise::Even, 0.18),
        ("base", ROW.noise, 0.18),
    ] {
        for step in [4.0, 0.25] {
            for told in [[false; 2], [true, false], [true; 2]] {
                let step = Some(step);
                let row = Row {
                    noise,
                    level,
                    step,
                    told,
                    ..ROW
                };
                rows.push((format!("step {step:?} told {told:?}: {kind}"), row));
            }
        }
    }
    for (radius, most) in [(2, 1.0), (2, 2.0), (3, 2.0)] {
        for (name, row) in [
            ("base", ROW),
            ("level 0.3", Row { level: 0.3, ..ROW }),
            ("level 3", Row { level: 3.0, ..ROW }),
            (
                "rare 64",
                Row {
                    noise: Noise::Rare(1.0 / 64.0),
                    ..ROW
                },
            ),
            (
                "log normal 63",
                Row {
                    noise: Noise::LogNormal(63.0),
                    ..ROW
                },
            ),
        ] {
            let row = Row {
                spill: Some((radius, most)),
                ..row
            };
            rows.push((format!("spill {radius}, {most}: {name}"), row));
        }
    }
    rows
}

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    fn rare(&mut self, p: f32) -> f32 {
        if self.next() < p { 1.0 / p } else { 0.0 }
    }

    fn light(&mut self, noise: Noise) -> f32 {
        match noise {
            Noise::Rare(p) | Noise::Blocks(p, _) => self.rare(p),
            Noise::Even => 2.0 * self.next(),
            Noise::LogNormal(v) => {
                let s = v.ln_1p();
                let (a, b) = (1.0 - self.next(), self.next());
                let normal = (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos();
                (s.sqrt() * normal - 0.5 * s).exp()
            }
            Noise::Part(p, share) => 1.0 - share + share * self.rare(p),
        }
    }
}

/// The mean over squares of `2 * radius + 1` pixels, around the edges to the other side.
fn blurred(light: &[f32], radius: usize) -> Vec<f32> {
    let side = 2 * radius + 1;
    let mut from = light.to_vec();
    for step in [1, SIZE] {
        from = (0..from.len())
            .map(|i| {
                let at = i / step % SIZE;
                let line = i - at * step;
                let sum: f32 = (0..side)
                    .map(|k| from[line + (at + SIZE + k - radius) % SIZE * step])
                    .sum();
                sum / side as f32
            })
            .collect();
    }
    from
}

/// What `spill.slang` does, on one surface.
fn spilled(light: &[f32], radius: usize, most: f32) -> Vec<f32> {
    let pixels = ((2 * radius + 1) * (2 * radius + 1)) as f32;
    let around = blurred(light, radius);
    let over: Vec<f32> = light
        .iter()
        .zip(&around)
        .map(|(&own, &mean)| (own - most * (mean * pixels - own) / (pixels - 1.0)).max(0.0))
        .collect();
    let given = blurred(&over, radius);
    (0..light.len())
        .map(|i| light[i] - over[i] + given[i])
        .collect()
}

/// The albedo of a pixel over the wall's own.
fn square(row: &Row, x: usize, y: usize) -> f32 {
    match (row.squares, (x / 16 + y / 16).is_multiple_of(2)) {
        (false, _) => 1.0,
        (true, true) => 0.2,
        (true, false) => 1.8,
    }
}

fn texture(device: &Device, format: Format, side: u32, name: &'static str) -> Texture {
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    device
        .create_texture(
            &TextureDesc::d2(format, side, side, usage),
            TextureMemory::Dedicated,
            name,
        )
        .expect("a texture")
}

/// Uploads `bytes` into `t` on `list`; the memory must live until the list is done.
fn upload(
    device: &Device,
    list: &mut CommandList<'_>,
    t: &Texture,
    bytes: &[u8],
) -> Allocation<u8> {
    let mut up = device
        .gpu_malloc::<u8>(MemoryKind::Upload, bytes.len() as u64, "brightness upload")
        .expect("upload memory");
    up.as_mut_slice().expect("mapped").copy_from_slice(bytes);
    list.copy_to_texture(t, &TextureRegion::whole_mip(t.desc(), 0), up.gpu());
    up
}

/// Half-float pixels of what `f` gives for each x and y.
fn image(f: impl Fn(usize, usize) -> [f32; 4]) -> Vec<u8> {
    let pixels: Vec<f32> = (0..SIZE * SIZE)
        .flat_map(|i| f(i % SIZE, i / SIZE))
        .collect();
    f16_bytes(&pixels)
}

/// Mean light out over the mean in after each frame, and the noise left within the last.
fn run(device: &Device, sdk: &DlssSdk, row: &Row) -> (Vec<f64>, f64) {
    *RR_TRIAL.lock().expect("trial") = row.trial;
    let queue = device.queue(QueueKind::Render).expect("the Render queue");
    let side = SIZE as u32;
    let wide = Format::Rgba16Float;
    let make = |format, name| texture(device, format, side, name);
    let color = make(wide, "color");
    let depth = make(Format::R32Float, "depth");
    let motion = make(Format::Rg16Float, "motion");
    let specular_motion = make(Format::Rg16Float, "specular motion");
    let diffuse = make(wide, "diffuse");
    let specular = make(wide, "specular");
    let normal = make(wide, "normal");
    let overlay = make(wide, "overlay");
    let (size, mode) = row.output;
    let output = texture(device, wide, size, "output");
    let mut rr = RayReconstruction::new(sdk, [size; 2], Quality::Fixed(mode), row.preset)
        .unwrap_or_else(|e| panic!("RR create: {e}: {:?}", Ngx::take_log()));
    assert_eq!(rr.render_size(), [side; 2]);

    let mut random = Random(1);
    let mut ratios = Vec::new();
    let mut noise = 0.0;
    let out = size as usize;
    let pixels = SIZE * SIZE;
    for frame in 0..FRAMES {
        let exposed = row.step.filter(|_| frame >= STEP).unwrap_or(1.0);
        {
            let mut trial = RR_TRIAL.lock().expect("trial");
            if row.told[0] {
                trial.pre_exposure = Some(exposed);
            }
            if row.told[1] {
                trial.exposure_scale = Some(exposed);
            }
        }
        let mut list = queue.command_list().expect("a list");
        let mut held = Vec::new();
        if frame == 0 {
            for t in [
                &color,
                &depth,
                &motion,
                &specular_motion,
                &diffuse,
                &specular,
                &normal,
                &overlay,
                &output,
            ] {
                list.discard(t);
            }
            let zero = vec![0; pixels * 4];
            let still = [
                (
                    &diffuse,
                    image(|x, y| {
                        let v = row.diffuse * square(row, x, y);
                        [v, v, v, 1.0]
                    }),
                ),
                (
                    &specular,
                    image(|_, _| [row.specular, row.specular, row.specular, 1.0]),
                ),
                (&normal, image(|_, _| [0.0, 0.0, 1.0, row.roughness])),
                (&overlay, image(|_, _| [0.0; 4])),
                (&motion, zero.clone()),
                (&specular_motion, zero),
                (&depth, (NEAR / DISTANCE).to_le_bytes().repeat(pixels)),
            ];
            for (t, bytes) in &still {
                held.push(upload(device, &mut list, t, bytes));
            }
        }
        let mut light: Vec<f32> = (0..pixels).map(|_| random.light(row.noise)).collect();
        if let Noise::Blocks(_, of) = row.noise {
            light = (0..pixels)
                .map(|i| light[i / SIZE / of * of * SIZE + i % SIZE / of * of])
                .collect();
        }
        if let Some((radius, most)) = row.spill {
            light = spilled(&light, radius, most);
        }
        let lit = image(|x, y| {
            let v = exposed * row.level * square(row, x, y) * light[y * SIZE + x];
            [v, v, v, 1.0]
        });
        held.push(upload(device, &mut list, &color, &lit));
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        let jitter = if row.jitter {
            rr.jitter(u64::from(frame))
        } else {
            [0.0; 2]
        };
        rr.record(
            &mut list,
            &RrInputs {
                color: &color,
                color_before_transparency: None,
                depth: &depth,
                motion: &motion,
                diffuse_albedo: &diffuse,
                specular_albedo: &specular,
                normal_roughness: &normal,
                specular_motion: &specular_motion,
                transparency: row.overlay.then_some(&overlay),
                depth_of_field_guide: None,
                output: &output,
                reset: frame == 0 || row.reset,
                jitter,
            },
        )
        .expect("RR evaluate");
        list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        let back: Allocation<u8> = device
            .gpu_malloc(MemoryKind::Readback, (out * out * 8) as u64, "readback")
            .expect("readback memory");
        list.copy_from_texture(
            back.gpu(),
            &output,
            &TextureRegion::whole_mip(output.desc(), 0),
        );
        let point = queue.submit(vec![list], &[]).expect("a submit");
        queue
            .wait(point, Duration::from_secs(20))
            .expect("the frame");
        let image = f16_values(back.as_slice().expect("mapped"), out * out * 4);
        // The middle: a whole number of squares, away from the border.
        let edge = out / 8;
        let (mut sum, mut squares, mut count) = (0.0, 0.0, 0.0);
        for y in edge..out - edge {
            for x in edge..out - edge {
                let v = f64::from(image[(y * out + x) * 4 + 1]);
                sum += v;
                squares += v * v;
                count += 1.0;
            }
        }
        let mean: f64 = sum / count;
        ratios.push(mean / f64::from(exposed * row.level));
        noise = (squares / count - mean * mean).max(0.0).sqrt() / mean.max(1e-12);
        device.collect_garbage();
    }
    (ratios, noise)
}

#[test]
fn brightness() {
    let _turn = harness::ngx_turn();
    let device = harness::orr_device("orr_dlss brightness");
    let sdk = DlssSdk::new(&device, harness::PROJECT_ID).expect("NGX init");
    assert!(sdk.support().rr, "ray reconstruction unavailable");
    let only = std::env::var("ORR_BRIGHTNESS").unwrap_or_default();
    println!("row | variance in | 1 | 4 | 16 | 64 frames | last 32 | noise left");
    for (name, row) in rows().iter().filter(|(n, _)| n.contains(&only)) {
        let (ratios, noise) = run(&device, &sdk, row);
        let last: f64 = ratios[(FRAMES - COUNTED) as usize..].iter().sum();
        if row.step.is_some() {
            let after = [0, 1, 2, 4, 8, 16, 32].map(|k| ratios[STEP as usize + k]);
            println!(
                "{name} | before {:.3} | 0, 1, 2, 4, 8, 16, 32 frames after {after:.3?}",
                ratios[STEP as usize - 1]
            );
            continue;
        }
        println!(
            "{name} | {:.2} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {noise:.3}",
            row.noise.variance(),
            ratios[0],
            ratios[3],
            ratios[15],
            ratios[63],
            last / f64::from(COUNTED),
        );
    }
    device.collect_garbage();
}
