//! Experiment: what MetalFX's denoised scaler does to the mean of noisy light. A gray wall that
//! faces the camera, lit by noise whose mean is known, goes through the scaler with plain guides;
//! each row changes the light's level, the noise's kind and variance, or one input. Prints the mean
//! light after the scaler over the mean before it, after 1, 4, 16 and 64 frames and over the last 32,
//! and what noise is left. `ORR_BRIGHTNESS=text` runs the rows whose name holds `text`.

#![cfg(target_vendor = "apple")]

use std::time::Duration;

use half::f16;
use orr_gpu::{
    Allocation, Device, DeviceDesc, Format, Hazards, MemoryKind, QueueKind, Stages, Texture,
    TextureDesc, TextureMemory, TextureRegion, TextureUsage,
};
use orr_math::jitter::{jitter, jitter_phases};
use orr_metalfx::{DenoisedInputs, DenoisedScaler, Float4x4, TRIAL, Trial};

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
    /// Pixels on a side of the scaler's output.
    output: u32,
    diffuse: f32,
    specular: f32,
    roughness: f32,
    hit_distance: Option<f32>,
    /// Zero light and coverage over everything.
    overlay: bool,
    /// The wall's albedo goes from 0.1 to 0.9 in squares of 16 pixels, and the light with it.
    squares: bool,
    /// Whether the camera's samples move within their pixels.
    jitter: bool,
    trial: Trial,
    /// From [`STEP`] on the color is multiplied by this, as when an exposure changes.
    step: Option<f32>,
    /// Whether the scaler is told so by its pre-exposure and by its exposure texture.
    told: [bool; 2],
    /// Frames over which the exposure texture goes from 1 to the step after it, where only the
    /// pre-exposure tells of it at once.
    follows: Option<u32>,
    /// Drops the history at the step instead of telling of it.
    drops: bool,
    /// Light over this many times the mean of the pixels up to so many away goes to them first.
    spill: Option<(usize, f32)>,
    /// The right half of the wall lies in shadow: its light over the left half's, and its noise.
    shadow: Option<(f32, Noise)>,
}

const ROW: Row = Row {
    noise: Noise::Rare(0.125),
    level: 1.0,
    output: SIZE as u32,
    diffuse: 0.5,
    specular: 0.04,
    roughness: 0.8,
    hit_distance: Some(0.0),
    overlay: false,
    squares: false,
    jitter: true,
    trial: Trial::NONE,
    step: None,
    told: [false; 2],
    follows: None,
    drops: false,
    spill: None,
    shadow: None,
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
    // The curve: the same bright value and a rising chance of it, then the same noise at each level.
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
    for p in [0.75, 0.5, 0.25, 1.0 / 16.0, 1.0 / 32.0] {
        let row = Row {
            noise: Noise::Rare(p),
            level: 8.0 * p,
            ..ROW
        };
        add(format!("eight with chance {p}"), row);
    }
    // `trial of level L` should equal `level` where the setting does only what Apple's text says.
    let trial = |t: Trial| Row { trial: t, ..ROW };
    let pre = |v: f32| Trial {
        pre_exposure: Some(v),
        ..Trial::NONE
    };
    let exposure = |v: f32| Trial {
        exposure: Some(v),
        ..Trial::NONE
    };
    let flat = |flat: u32| Trial {
        flat,
        ..Trial::NONE
    };
    for v in [0.3, 3.0, 10.0, 100.0] {
        add(format!("preExposure {v}"), trial(pre(v)));
    }
    for v in [0.1, 0.3, 1.0, 3.0] {
        add(format!("exposure texture {v}"), trial(exposure(v)));
    }
    add(
        "preExposure 3 and exposure texture 3".into(),
        trial(Trial {
            exposure: Some(3.0),
            ..pre(3.0)
        }),
    );
    add("auto exposure".into(), trial(flat(Trial::AUTO_EXPOSURE)));
    for v in [0.0, 0.5, 1.0] {
        add(
            format!("strength mask {v}"),
            trial(Trial {
                strength: Some(v),
                ..Trial::NONE
            }),
        );
        add(
            format!("reactive mask {v}"),
            trial(Trial {
                reactive: Some(v),
                ..Trial::NONE
            }),
        );
    }
    add(
        "history dropped every frame".into(),
        trial(flat(Trial::RESET)),
    );
    add("matrices transposed".into(), trial(flat(Trial::TRANSPOSED)));
    add("y up".into(), trial(flat(Trial::Y_UP)));
    for diffuse in [0.0, 0.05, 0.18, 1.0] {
        add(format!("diffuse {diffuse}"), Row { diffuse, ..ROW });
    }
    for specular in [0.0, 0.5, 1.0] {
        add(
            format!("specular {specular}"),
            Row {
                specular,
                diffuse: 0.0,
                ..ROW
            },
        );
    }
    for roughness in [0.0, 0.3, 1.0] {
        add(format!("roughness {roughness}"), Row { roughness, ..ROW });
    }
    for hit in [None, Some(5.0), Some(f32::INFINITY)] {
        add(
            format!("hit distance {hit:?}"),
            Row {
                hit_distance: hit,
                ..ROW
            },
        );
    }
    add(
        "overlay".into(),
        Row {
            overlay: true,
            ..ROW
        },
    );
    add(
        "no jitter".into(),
        Row {
            jitter: false,
            ..ROW
        },
    );
    add("upscaled 1.5".into(), Row { output: 384, ..ROW });
    add("upscaled 2".into(), Row { output: 512, ..ROW });
    add(
        "squares".into(),
        Row {
            squares: true,
            ..ROW
        },
    );
    let noise = Noise::Rare(1.0);
    add(
        "squares no noise".into(),
        Row {
            squares: true,
            noise,
            ..ROW
        },
    );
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
    for (radius, most) in [(1, 2.0), (2, 1.0), (2, 2.0), (2, 4.0), (3, 2.0)] {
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
            ("preExposure 3", trial(pre(3.0))),
        ] {
            let row = Row {
                spill: Some((radius, most)),
                ..row
            };
            rows.push((format!("spill {radius}, {most}: {name}"), row));
        }
    }
    // Four stops at once: told of, then back to the level of the start at some pace, or forgotten.
    for (step, level) in [(16.0, 0.02), (1.0 / 16.0, 6.0)] {
        for (kind, noise) in [("even", Noise::Even), ("base", ROW.noise)] {
            let row = Row {
                noise,
                level,
                step: Some(step),
                ..ROW
            };
            let told = [true, false];
            rows.push((
                format!("jump {step}: {kind}, drops"),
                Row { drops: true, ..row },
            ));
            rows.push((format!("jump {step}: {kind}, told"), Row { told, ..row }));
            for frames in [8, 32, 60] {
                let follows = Some(frames);
                let row = Row {
                    told,
                    follows,
                    ..row
                };
                rows.push((format!("jump {step}: {kind}, follows {frames}"), row));
            }
        }
    }
    // A floor in the sun beside its shadow, with a sun that some pixels miss.
    for level in [1.0, 6.0] {
        for lit in [
            Noise::Rare(1.0),
            Noise::Rare(0.95),
            Noise::Rare(0.8),
            Noise::Part(0.125, 0.1),
        ] {
            for shade in [Noise::Rare(1.0), Noise::Rare(0.125)] {
                for output in [SIZE as u32, 384] {
                    let row = Row {
                        noise: lit,
                        level,
                        shadow: Some((0.05, shade)),
                        output,
                        ..ROW
                    };
                    let name = format!("edge at {level}: lit {lit:?}, shade {shade:?}, {output}");
                    rows.push((name, row));
                }
            }
        }
    }
    rows
}

/// The strips [`run`] gives the light of, left and right of the wall's middle: pixels from there.
const STRIPS: [[usize; 2]; 4] = [[0, 2], [2, 8], [8, 24], [24, 88]];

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

fn texture(device: &Device, format: Format, side: u32, name: &'static str) -> Texture {
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COLOR;
    device
        .create_texture(
            &TextureDesc::d2(format, side, side, usage),
            TextureMemory::Dedicated,
            name,
        )
        .expect("a texture")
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

/// Uploads `bytes` into `t` on `list`; the memory must live until the list is done.
fn upload(
    device: &Device,
    list: &mut orr_gpu::CommandList<'_>,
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

fn half4(v: impl Iterator<Item = [f32; 4]>) -> Vec<f16> {
    v.flat_map(|p| p.map(f16::from_f32)).collect()
}

/// The albedo of a pixel over the wall's own.
fn square(row: &Row, x: usize, y: usize) -> f32 {
    match (row.squares, (x / 16 + y / 16).is_multiple_of(2)) {
        (false, _) => 1.0,
        (true, true) => 0.2,
        (true, false) => 1.8,
    }
}

/// Mean light out over the mean in and the noise left after each frame, and over the
/// last [`COUNTED`] the light out over that in of the [`STRIPS`], from the far left to the far right.
fn run(device: &Device, row: &Row) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    *TRIAL.lock().expect("trial") = row.trial;
    let queue = device.queue(QueueKind::Render).expect("the Render queue");
    let side = SIZE as u32;
    let wide = Format::Rgba16Float;
    let make = |format, name| texture(device, format, side, name);
    let color = make(wide, "color");
    let depth = make(Format::R32Float, "depth");
    let motion = make(Format::Rg16Float, "motion");
    let diffuse = make(wide, "diffuse");
    let specular = make(wide, "specular");
    let normal = make(wide, "normal");
    let roughness = make(Format::R16Float, "roughness");
    let hit = make(Format::R16Float, "hit distance");
    let overlay = make(wide, "overlay");
    let output = texture(device, wide, row.output, "output");
    let mut scaler = DenoisedScaler::new(device, [side; 2], [row.output; 2]).expect("a scaler");
    let phases = jitter_phases([side; 2], [row.output; 2]);
    let pixels = SIZE * SIZE;
    let each =
        |f: &dyn Fn(usize, usize) -> [f32; 4]| half4((0..pixels).map(|i| f(i % SIZE, i / SIZE)));
    let one = |v: f32| vec![f16::from_f32(v); pixels];
    // A projection of 90 degrees, with y down as orr's.
    let clip = Float4x4::from_cols_array_2d(&[
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, NEAR, 0.0],
    ]);
    let view = Float4x4::from_cols_array_2d(&std::array::from_fn(|c| {
        std::array::from_fn(|r| f32::from(u8::from(c == r)))
    }));

    let mut random = Random(1);
    let mut ratios = Vec::new();
    let mut noise = Vec::new();
    let mut strips = [[0.0; 2]; 2 * STRIPS.len()];
    let out = row.output as usize;
    for frame in 0..FRAMES {
        let exposed = row.step.filter(|_| frame >= STEP).unwrap_or(1.0);
        {
            let mut trial = TRIAL.lock().expect("trial");
            if row.told[0] {
                trial.pre_exposure = Some(exposed);
            }
            if row.told[1] {
                trial.exposure = Some(exposed);
            }
            if let (Some(frames), Some(step)) = (row.follows, row.step) {
                let past = frame.saturating_sub(STEP) as f32 / frames as f32;
                trial.exposure = Some(step.powf(past.min(1.0)));
            }
        }
        let mut list = queue.command_list().expect("a list");
        let mut held = Vec::new();
        let mut put = |list: &mut orr_gpu::CommandList<'_>, t: &Texture, bytes: &[u8]| {
            held.push(upload(device, list, t, bytes));
        };
        if frame == 0 {
            let d = each(&|x, y| {
                let v = row.diffuse * square(row, x, y);
                [v, v, v, 1.0]
            });
            put(&mut list, &diffuse, bytemuck::cast_slice(&d));
            let s = each(&|_, _| [row.specular, row.specular, row.specular, 1.0]);
            put(&mut list, &specular, bytemuck::cast_slice(&s));
            let n = each(&|_, _| [0.0, 0.0, 1.0, row.roughness]);
            put(&mut list, &normal, bytemuck::cast_slice(&n));
            put(
                &mut list,
                &roughness,
                bytemuck::cast_slice(&one(row.roughness)),
            );
            let h = one(row.hit_distance.unwrap_or(0.0));
            put(&mut list, &hit, bytemuck::cast_slice(&h));
            put(
                &mut list,
                &overlay,
                bytemuck::cast_slice(&each(&|_, _| [0.0; 4])),
            );
            put(
                &mut list,
                &motion,
                bytemuck::cast_slice(&vec![f16::ZERO; 2 * pixels]),
            );
            let z = vec![NEAR / DISTANCE; pixels];
            put(&mut list, &depth, bytemuck::cast_slice(&z));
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
        if let Some((share, noise)) = row.shadow {
            for (i, v) in light.iter_mut().enumerate() {
                if i % SIZE >= SIZE / 2 {
                    *v = share * random.light(noise);
                }
            }
        }
        let c = each(&|x, y| {
            let v = exposed * row.level * square(row, x, y) * light[y * SIZE + x];
            [v, v, v, 1.0]
        });
        put(&mut list, &color, bytemuck::cast_slice(&c));
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        let at = if row.jitter {
            jitter(u64::from(frame), phases)
        } else {
            [0.0; 2]
        };
        scaler
            .record(
                &mut list,
                &DenoisedInputs {
                    color: &color,
                    depth: &depth,
                    motion: &motion,
                    diffuse_albedo: &diffuse,
                    specular_albedo: &specular,
                    normal: &normal,
                    roughness: &roughness,
                    specular_hit_distance: row.hit_distance.map(|_| &hit),
                    transparency: row.overlay.then_some(&overlay),
                    output: &output,
                    reset: frame == 0 || (row.drops && frame == STEP),
                    jitter: at,
                    world_to_view: view,
                    view_to_clip: clip,
                },
            )
            .expect("a record");
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        let mut back = device
            .gpu_malloc::<f16>(MemoryKind::Readback, (out * out * 4) as u64, "readback")
            .expect("readback memory");
        list.copy_from_texture(
            back.gpu().cast(),
            &output,
            &TextureRegion::whole_mip(output.desc(), 0),
        );
        let point = queue.submit(vec![list], &[]).expect("a submit");
        queue
            .wait(point, Duration::from_secs(20))
            .expect("the frame");
        // The middle: a whole number of squares, away from the border.
        let image = back.as_mut_slice().expect("mapped");
        let edge = out / 8;
        let (mut sum, mut squares, mut count) = (0.0, 0.0, 0.0);
        for y in edge..out - edge {
            for x in edge..out - edge {
                let v = f64::from(image[(y * out + x) * 4 + 1].to_f32());
                sum += v;
                squares += v * v;
                count += 1.0;
            }
        }
        let mean: f64 = sum / count;
        let shade = row.shadow.map_or(1.0, |s| s.0);
        ratios.push(mean / f64::from(exposed * row.level * 0.5 * (1.0 + shade)));
        for (k, [sum, count]) in strips.iter_mut().enumerate() {
            let right = k >= STRIPS.len();
            let of = if right { k } else { STRIPS.len() - 1 - k } % STRIPS.len();
            let [from, to] = STRIPS[of].map(|v| v * out / SIZE);
            let columns = if right {
                out / 2 + from..out / 2 + to
            } else {
                out / 2 - to..out / 2 - from
            };
            let light = row.level * if right { shade } else { 1.0 };
            for y in (edge..out - edge).filter(|_| frame >= FRAMES - COUNTED) {
                for x in columns.clone() {
                    *sum += f64::from(image[(y * out + x) * 4 + 1].to_f32() / light);
                    *count += 1.0;
                }
            }
        }
        noise.push((squares / count - mean * mean).max(0.0).sqrt() / mean.max(1e-12));
    }
    let strips = strips.map(|[sum, count]| sum / count).to_vec();
    (ratios, noise, strips)
}

#[test]
fn brightness() {
    let device = Device::new(&DeviceDesc {
        name: "orr_metalfx brightness",
        ..DeviceDesc::from_env().expect("device settings")
    })
    .expect("a device");
    let only = std::env::var("ORR_BRIGHTNESS").unwrap_or_default();
    println!("row | variance in | 1 | 4 | 16 | 64 frames | last 32 | noise left");
    for (name, row) in rows().iter().filter(|(n, _)| n.contains(&only)) {
        let (ratios, noise, strips) = run(&device, row);
        let last: f64 = ratios[(FRAMES - COUNTED) as usize..].iter().sum();
        if row.shadow.is_some() {
            println!(
                "{name} | last 32 {:.3} | from the lit side's far end to the shadow's {strips:.3?}",
                last / f64::from(COUNTED)
            );
            continue;
        }
        if row.step.is_some() {
            let after = |of: &[f64]| [0, 1, 2, 4, 8, 16, 32, 63].map(|k| of[STEP as usize + k]);
            println!(
                "{name} | before {:.3} | 0, 1, 2, 4, 8, 16, 32, 63 frames after {:.3?}, noise {:.3?}",
                ratios[STEP as usize - 1],
                after(&ratios),
                after(&noise)
            );
            continue;
        }
        let noise = noise[FRAMES as usize - 1];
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
}
