//! The egui painter, the UI layer and compose-UI: egui frames presented as UI-only frames, the
//! painter's textures, clips and large meshes against expected pixels, and compose-UI's blend
//! and display screenshots with UI against an f64 model for every encoding.

use std::sync::LazyLock;

use egui::epaint::{ImageDelta, Mesh, Vertex};
use egui::{
    ClippedPrimitive, Color32, ColorImage, Context, FullOutput, Pos2, RawInput, Rect,
    TextureHandle, TextureId, TextureOptions, TexturesDelta, Ui, pos2, vec2,
};
use half::f16;
use orr_color::{
    Primaries, RgbPrimaries, SCRGB_WHITE_NITS, pq_decode, pq_encode, rec709_to_rec2020,
    srgb_decode, srgb_encode,
};
use orr_egui::Painter;
use orr_gpu::{
    Allocation, Format, Hazards, MemoryKind, OutputFormat, QueueKind, Stages, StorageImageIndex,
    Texture, TextureDesc, TextureIndex, TextureMemory, TextureRegion, TextureUsage, ViewDesc,
};
use orr_math::{DMat3, DVec3};
use orr_output::{
    CapturePass, ComposePass, ComposeRoot, ComposeSource, DisplayRequest, OutputKernels,
    OutputView, ResolvedDisplay, UiLayer,
};
use orr_scene::testing::{assert_clean, device, read_texture, wait};
use tests::output::ui::windows;

/// Every encoding at the paper white of a 240-nit SDR white on a 1000-nit monitor.
fn displays() -> [(ResolvedDisplay, Format); 3] {
    let resolve = |encoding| {
        DisplayRequest {
            encoding: Some(encoding),
            paper_white_nits: Some(240.0),
            peak_nits: Some(1000.0),
            ..DisplayRequest::default()
        }
        .resolve(
            &[
                OutputFormat::Sdr,
                OutputFormat::Hdr10Pq,
                OutputFormat::ScRgb,
            ],
            None,
            false,
        )
    };
    [
        (resolve(OutputFormat::Sdr), Format::Bgra8Unorm),
        (resolve(OutputFormat::Hdr10Pq), Format::A2b10g10r10Unorm),
        (resolve(OutputFormat::ScRgb), Format::Rgba16Float),
    ]
}

/// A storage texture and its heap views.
struct Target {
    texture: Texture,
    store: StorageImageIndex,
    sampled: TextureIndex,
}

impl Target {
    fn new(format: Format, extent: [u32; 2], name: &str) -> Self {
        let gpu = device();
        let desc = TextureDesc::d2(
            format,
            extent[0],
            extent[1],
            TextureUsage::STORAGE | TextureUsage::SAMPLED,
        );
        let texture = gpu
            .create_texture(&desc, TextureMemory::Dedicated, name)
            .unwrap();
        let view = ViewDesc::default();
        let store = gpu.write_storage(gpu.alloc_image_slot().unwrap(), &texture, &view);
        let sampled = gpu.write_sampled(gpu.alloc_image_slot().unwrap(), &texture, &view);
        let queue = gpu.queue(QueueKind::Render).unwrap();
        let mut list = queue.command_list().unwrap();
        list.discard(&texture);
        wait(queue.submit(vec![list], &[]).unwrap());
        Self {
            texture,
            store,
            sampled,
        }
    }

    fn read(&self) -> Vec<u8> {
        read_texture(
            &self.texture,
            &TextureRegion::whole_mip(self.texture.desc(), 0),
        )
    }
}

impl Drop for Target {
    fn drop(&mut self) {
        device().free_image_slot_after_submitted(self.store.0);
        device().free_image_slot_after_submitted(self.sampled.0);
    }
}

/// Signals of an image in `format`, normalized: [0, 1] code values, or floats for scRGB.
fn signals(bytes: &[u8], format: Format) -> Vec<[f64; 4]> {
    match format {
        Format::Bgra8Unorm => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|t| [t[2], t[1], t[0], t[3]].map(|c| f64::from(c) / 255.0))
            .collect(),
        Format::Rgba8Unorm => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|t| t.map(|c| f64::from(c) / 255.0))
            .collect(),
        Format::A2b10g10r10Unorm => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|t| {
                let v = u32::from_le_bytes(*t);
                let c = |shift: u32| f64::from((v >> shift) & 0x3ff) / 1023.0;
                [c(0), c(10), c(20), f64::from(v >> 30) / 3.0]
            })
            .collect(),
        Format::Rgba16Float => bytes
            .as_chunks::<2>()
            .0
            .as_chunks::<4>()
            .0
            .iter()
            .map(|t| t.map(|c| f16::from_le_bytes(c).to_f64()))
            .collect(),
        _ => unreachable!(),
    }
}

/// The f64 model of `decode_display` and `encode_display` (`display.slang`), on display-linear
/// color in `d`'s primaries.
fn decode(signal: [f64; 3], d: &ResolvedDisplay) -> [f64; 3] {
    let white = f64::from(d.signal_white_nits);
    match d.encoding {
        OutputFormat::Sdr => signal.map(srgb_decode),
        OutputFormat::Hdr10Pq => signal.map(|v| pq_decode(v) / white),
        OutputFormat::ScRgb => signal.map(|v| v * SCRGB_WHITE_NITS / white),
    }
}

fn encode(linear: [f64; 3], d: &ResolvedDisplay) -> [f64; 3] {
    let white = f64::from(d.signal_white_nits);
    match d.encoding {
        OutputFormat::Sdr => linear.map(|v| srgb_encode(v.clamp(0.0, 1.0))),
        OutputFormat::Hdr10Pq => linear.map(|v| pq_encode(v * white)),
        OutputFormat::ScRgb => linear.map(|v| v * white / SCRGB_WHITE_NITS),
    }
}

/// Display-linear Rec.709 `c` in `d`'s primaries.
fn from_rec709(c: [f64; 3], d: &ResolvedDisplay) -> [f64; 3] {
    match d.primaries() {
        Primaries::Rec2020 => rec709_to_rec2020(c).to_array(),
        _ => c,
    }
}

/// Display-linear `c` in `d`'s primaries in Rec.709.
fn to_rec709(c: [f64; 3], d: &ResolvedDisplay) -> [f64; 3] {
    static M: LazyLock<DMat3> =
        LazyLock::new(|| RgbPrimaries::REC2020.matrix_to(RgbPrimaries::REC709));
    match d.primaries() {
        Primaries::Rec2020 => (*M * DVec3::from(c)).to_array(),
        _ => c,
    }
}

/// Whether `got` matches `want` for `d`: every channel within one code value (two RGBA16F
/// steps for scRGB), or within 1e-3 of the texel's brightest channel once decoded to nits.
/// The second clause covers channels near zero in saturated colors, which come out of the
/// Rec.709 / Rec.2020 cancellations in f32.
fn matches(got: [f64; 3], want: [f64; 3], d: &ResolvedDisplay) -> bool {
    let nits = |s: [f64; 3]| decode(s, d).map(|v| v * f64::from(d.paper_white_nits));
    let close = |g: f64, w: f64| match d.encoding {
        OutputFormat::Sdr => (g - w).abs() * 255.0 <= 1.0 + 1e-6,
        OutputFormat::Hdr10Pq => (g - w).abs() * 1023.0 <= 1.0 + 1e-6,
        OutputFormat::ScRgb => (g - w).abs() <= w.abs() / 512.0 + 1e-6,
    };
    let (gn, wn) = (nits(got), nits(want));
    let brightest = wn.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    (0..3).all(|c| close(got[c], want[c]) || (gn[c] - wn[c]).abs() <= 1e-3 * brightest)
}

/// egui frames painted into a UI layer and presented as UI-only frames: the UI over black.
struct UiFrames {
    painter: Painter,
    kernels: OutputKernels,
    layer: UiLayer,
    roots: Vec<ComposeRoot>,
    frame: u64,
}

impl UiFrames {
    fn new(extent: [u32; 2]) -> Self {
        let gpu = device();
        Self {
            painter: Painter::new(gpu, 2).unwrap(),
            kernels: OutputKernels::new(&tests::gpu::at_first_use(gpu)).unwrap(),
            layer: UiLayer::new(gpu, extent).unwrap(),
            roots: Vec::from_fn(3, |_| ComposeRoot::new(gpu).unwrap()),
            frame: 0,
        }
    }

    /// One frame: clear the layer, apply `delta`, paint each of `paints` and compose the
    /// layer over black into each of `present`'s targets.
    fn frame(
        &mut self,
        delta: TexturesDelta,
        paints: &[&[ClippedPrimitive]],
        pixels_per_point: f32,
        present: &[(&ResolvedDisplay, &Target)],
    ) {
        let gpu = device();
        self.frame += 1;
        let queue = gpu.queue(QueueKind::Render).unwrap();
        let mut list = queue.command_list().unwrap();
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        self.painter
            .update_textures(&mut list, self.frame, delta)
            .unwrap();
        let mut target = self.layer.target(&mut list);
        for primitives in paints {
            self.painter
                .paint(
                    &mut list,
                    self.frame,
                    &mut target,
                    primitives,
                    pixels_per_point,
                )
                .unwrap();
        }
        let drawn = target.is_written();
        if drawn {
            list.barrier(Stages::COLOR_OUT, Stages::COMPUTE, Hazards::empty());
        }
        for (&(display, target), root) in present.iter().zip(&mut self.roots) {
            self.kernels.compose(
                &mut list,
                root,
                &ComposePass {
                    source: ComposeSource::Black,
                    ui: drawn.then_some(self.layer.index()),
                    target: target.store,
                    extent: self.layer.extent(),
                    display,
                },
            );
        }
        wait(queue.submit(vec![list], &[]).unwrap());
    }

    /// Runs `ui` for `frames` egui frames 1/60 s apart, so opening animations finish,
    /// painting each, and presents the last into a target per display. Returns the
    /// presented images.
    fn run(&mut self, frames: u32, mut ui: impl FnMut(&mut Ui)) -> Vec<Vec<[f64; 4]>> {
        let ctx = Context::default();
        let [w, h] = self.layer.extent();
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(w as f32, h as f32))),
            predicted_dt: 1.0 / 60.0,
            ..RawInput::default()
        };
        let displays = displays();
        let targets: Vec<_> = displays
            .iter()
            .map(|&(_, format)| Target::new(format, [w, h], "presented"))
            .collect();
        for i in 0..frames {
            let FullOutput {
                textures_delta,
                shapes,
                pixels_per_point,
                ..
            } = ctx.run_ui(
                RawInput {
                    time: Some(f64::from(i) / 60.0),
                    ..input.clone()
                },
                &mut ui,
            );
            let primitives = ctx.tessellate(shapes, pixels_per_point);
            let present: Vec<_> = if i + 1 == frames {
                displays.iter().map(|(d, _)| d).zip(&targets).collect()
            } else {
                Vec::new()
            };
            self.frame(textures_delta, &[&primitives], pixels_per_point, &present);
        }
        displays
            .iter()
            .zip(&targets)
            .map(|((_, format), t)| signals(&t.read(), *format))
            .collect()
    }
}

/// HDR keeps the UI's SDR look: the PQ and scRGB images equal the SDR image re-encoded for
/// their display, at its paper white.
fn assert_same_look(images: &[Vec<[f64; 4]>]) {
    let displays = displays();
    let sdr = &displays[0].0;
    for (i, (d, _)) in displays.iter().enumerate().skip(1) {
        for (p, (got, s)) in images[i].iter().zip(&images[0]).enumerate() {
            let want = encode(from_rec709(decode([s[0], s[1], s[2]], sdr), d), d);
            let got = [got[0], got[1], got[2]];
            assert!(
                matches(got, want, d),
                "{:?} pixel {p}: {got:?} against the SDR image's {want:?}",
                d.encoding
            );
        }
    }
}

/// egui windows draw something and look the same on every display. Nothing judges the SDR image
/// itself here: text and the rest go unchecked, and the strips below are the one look this file
/// checks.
#[test]
fn egui_windows_keep_their_look_on_every_display() {
    let images = UiFrames::new([1280, 800]).run(60, windows);
    let sdr = &images[0];
    assert!(
        sdr.iter().any(|p| p != &sdr[0]),
        "the windows drew nothing: every SDR pixel is {:?}",
        sdr[0]
    );
    assert_same_look(&images);
    assert_clean();
}

/// A gradient over a background, which egui expects a backend to blend, interpolate, sample and
/// tint in gamma space with premultiplied alpha.
struct Gradient {
    background: Color32,
    left: Color32,
    right: Color32,
    tint: Color32,
}

impl Gradient {
    /// The size in points of a strip, and the texels and vertex columns of one that states every
    /// color of its gradient.
    const SIZE: [usize; 2] = [256, 18];

    fn new(background: Color32, left: Color32, right: Color32) -> Self {
        Self {
            background,
            left,
            right,
            tint: Color32::WHITE,
        }
    }

    fn all() -> [Self; 10] {
        use Color32 as C;
        let orange = C::from_rgb(255, 165, 0);
        let translucent = C::from_rgba_unmultiplied(108, 65, 200, 82);
        let blue = C::from_rgb(64, 128, 255);
        [
            Self::new(C::WHITE, orange, orange),
            Self::new(C::from_rgb(200, 60, 10), translucent, translucent),
            Self {
                tint: C::from_rgb(128, 196, 196),
                ..Self::new(C::WHITE, blue, blue)
            },
            Self::new(C::WHITE, C::RED, C::GREEN),
            Self::new(C::RED, C::TRANSPARENT, C::GREEN),
            Self::new(C::WHITE, C::TRANSPARENT, C::GREEN),
            Self::new(C::BLACK, C::BLACK, C::WHITE),
            Self::new(C::WHITE, C::BLACK, C::TRANSPARENT),
            Self::new(C::BLACK, C::TRANSPARENT, C::WHITE),
            Self::new(C::RED, C::TRANSPARENT, C::from_rgb_additive(0, 0, 255)),
        ]
    }

    /// Its colors at `n` even steps, without the tint.
    fn colors(&self, n: usize) -> Vec<Color32> {
        (0..n)
            .map(|i| {
                self.left
                    .lerp_to_gamma(self.right, i as f32 / (n - 1) as f32)
            })
            .collect()
    }

    /// The 8-bit codes of its color at `t` over its background.
    fn expected(&self, t: f64) -> [f64; 3] {
        let at = |c: usize| {
            let [l, r, tint] = [self.left, self.right, self.tint].map(|v| f64::from(v[c]));
            (l + (r - l) * t) * tint / 255.0
        };
        let through = 1.0 - at(3) / 255.0;
        std::array::from_fn(|c| (f64::from(self.background[c]) * through + at(c)).min(255.0))
    }

    /// Paints its strips below each other from `top`: as vertex colors and as a texture, each
    /// from every color and from the two ends alone.
    fn paint(&self, ui: &Ui, top: f32, textures: &mut Vec<TextureHandle>) {
        let [w, h] = Self::SIZE.map(|v| v as f32);
        for (i, n) in [Self::SIZE[0], 2].into_iter().enumerate() {
            let colors = self.colors(n);
            let [vertices, texture] = [0.0, h]
                .map(|y| Rect::from_min_size(pos2(0.0, top + 2.0 * h * i as f32 + y), vec2(w, h)));
            let mut mesh = Mesh::default();
            mesh.add_colored_rect(vertices.union(texture), self.background);
            let first = mesh.vertices.len() as u32;
            for (k, &color) in colors.iter().enumerate() {
                let x = w * k as f32 / (n - 1) as f32;
                let color = color * self.tint;
                mesh.colored_vertex(pos2(x, vertices.top()), color);
                mesh.colored_vertex(pos2(x, vertices.bottom()), color);
            }
            for v in (first..mesh.vertices.len() as u32 - 2).step_by(2) {
                mesh.add_triangle(v, v + 1, v + 2);
                mesh.add_triangle(v + 1, v + 2, v + 3);
            }
            ui.painter().add(mesh);
            let image = ColorImage::new([n, 1], colors);
            let handle = ui
                .ctx()
                .load_texture("strip", image, TextureOptions::LINEAR);
            // From the first texel's center to the last's.
            let inset = 0.5 / n as f32;
            let uv = Rect::from_min_max(pos2(inset, 0.0), pos2(1.0 - inset, 1.0));
            ui.painter().image(handle.id(), texture, uv, self.tint);
            textures.push(handle);
        }
    }
}

/// Strips of gradients drawn as vertex colors and as textures show in the SDR image the colors
/// egui means, within 2 codes: the colors egui takes, the GPU's interpolation or filtering, and
/// the image each round.
#[test]
fn egui_strips_blend_interpolate_and_sample_in_gamma_space() {
    const CODES: f64 = 2.0;
    let gradients = Gradient::all();
    let [w, h] = Gradient::SIZE;
    let rows = 4 * h;
    let mut textures = Vec::new();
    let images = UiFrames::new([w as u32, (rows * gradients.len()) as u32]).run(1, |ui| {
        for (i, g) in gradients.iter().enumerate() {
            g.paint(ui, (i * rows) as f32, &mut textures);
        }
    });
    let mut worst = 0.0f64;
    for (i, got) in images[0].iter().enumerate() {
        let (x, y) = (i % w, i / w);
        let want = gradients[y / rows].expected((x as f64 + 0.5) / w as f64);
        let off = (0..3).fold(0.0f64, |m, c| m.max((got[c] * 255.0 - want[c]).abs()));
        worst = worst.max(off);
        assert!(
            off <= CODES + 1e-6,
            "gradient {}, strip {}, pixel ({x}, {y}): {got:?} against {want:?} in codes",
            y / rows,
            y % rows / h
        );
    }
    log::info!("largest difference: {worst:.1} codes");
    assert_same_look(&images);
    assert_clean();
}

/// A quad from `min` to `max` in points with texture coordinates 0..1 over it.
fn quad(mesh: &mut Mesh, min: Pos2, max: Pos2, color: Color32) {
    mesh.add_rect_with_uv(
        Rect::from_min_max(min, max),
        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
        color,
    );
}

fn primitive(mesh: Mesh, clip: Rect) -> ClippedPrimitive {
    ClippedPrimitive {
        clip_rect: clip,
        primitive: egui::epaint::Primitive::Mesh(mesh),
    }
}

/// A deterministic byte stream.
fn bytes(seed: u64) -> impl FnMut() -> u8 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 56) as u8
    }
}

#[test]
fn painter_draws_textures_clips_clears_and_split_meshes() {
    let gpu = device();
    const GRID: u32 = 1024;
    let extent = [GRID + 80, GRID];
    let mut frames = UiFrames::new(extent);
    let everywhere = Rect::from_min_size(Pos2::ZERO, vec2(extent[0] as f32, extent[1] as f32));

    // A grid of one-pixel quads, 2^21 triangles, drawn with nearest sampling of a texture
    // of random texels: a triangle drawn twice or not at all shows.
    let mut random = bytes(7);
    let texels: Vec<Color32> = (0..GRID * GRID)
        .map(|_| Color32::from_rgb(random(), random(), random()))
        .collect();
    let grid_image = ColorImage::new([GRID as usize; 2], texels.clone());
    let mut grid = Mesh::with_texture(TextureId::Managed(1));
    for y in 0..=GRID {
        for x in 0..=GRID {
            grid.vertices.push(Vertex {
                pos: pos2(x as f32, y as f32),
                uv: pos2(x as f32 / GRID as f32, y as f32 / GRID as f32),
                color: Color32::WHITE,
            });
        }
    }
    for y in 0..GRID {
        for x in 0..GRID {
            let i = y * (GRID + 1) + x;
            grid.indices
                .extend([i, i + 1, i + GRID + 1, i + 1, i + GRID + 2, i + GRID + 1]);
        }
    }

    // A 4x4 texture whose middle 2x2 a later frame replaces.
    let a = Color32::from_rgb(10, 200, 90);
    let b = Color32::from_rgb(250, 20, 140);
    let small = ColorImage::new([4, 4], vec![a; 16]);
    let patch = ColorImage::new([2, 2], vec![b; 4]);
    // A user texture: RGBA8 UNORM in its own slot, read as linear.
    let user = gpu
        .create_texture(
            &TextureDesc::d2(Format::Rgba8Unorm, 2, 2, TextureUsage::SAMPLED),
            TextureMemory::Dedicated,
            "user texture",
        )
        .unwrap();
    let user_slot = gpu.alloc_image_slot().unwrap();
    gpu.write_sampled(user_slot, &user, &ViewDesc::default());
    let user_texels: [u8; 16] = [
        255, 0, 0, 255, 0, 128, 0, 255, 0, 0, 64, 255, 200, 200, 200, 255,
    ];
    let mut upload: Allocation<u8> = gpu
        .gpu_malloc(MemoryKind::Upload, 16, "user texels")
        .unwrap();
    upload.as_mut_slice().unwrap().copy_from_slice(&user_texels);
    let queue = gpu.queue(QueueKind::Render).unwrap();
    let mut list = queue.command_list().unwrap();
    list.discard(&user);
    list.copy_to_texture(
        &user,
        &TextureRegion::whole_mip(user.desc(), 0),
        upload.gpu(),
    );
    wait(queue.submit(vec![list], &[]).unwrap());

    let x0 = GRID as f32 + 8.0;
    let primitives = |frame2: bool| {
        let mut small_mesh = Mesh::with_texture(TextureId::Managed(2));
        quad(
            &mut small_mesh,
            pos2(x0, 0.0),
            pos2(x0 + 4.0, 4.0),
            Color32::WHITE,
        );
        let mut user_mesh = Mesh::with_texture(TextureId::User(u64::from(user_slot)));
        quad(
            &mut user_mesh,
            pos2(x0 + 10.0, 0.0),
            pos2(x0 + 12.0, 2.0),
            Color32::WHITE,
        );
        // A solid quad tinted by a premultiplied vertex color, clipped to its middle.
        let mut solid = Mesh::with_texture(TextureId::Managed(3));
        quad(
            &mut solid,
            pos2(x0, 10.0),
            pos2(x0 + 60.0, 70.0),
            Color32::from_rgba_premultiplied(200, 100, 50, 200),
        );
        let clip = Rect::from_min_max(pos2(x0 + 10.0, 20.0), pos2(x0 + 30.0, 40.0));
        // A cleared rectangle over it, reaching past its own clip rectangle.
        let clear = ClippedPrimitive {
            clip_rect: Rect::from_min_max(pos2(x0 + 10.0, 20.0), pos2(x0 + 25.0, 40.0)),
            primitive: egui::epaint::Primitive::Clear(Rect::from_min_max(
                pos2(x0 + 15.0, 25.0),
                pos2(x0 + 60.0, 35.0),
            )),
        };
        let mut out = vec![
            primitive(small_mesh, everywhere),
            primitive(user_mesh, everywhere),
            primitive(solid, clip),
            clear,
        ];
        if frame2 {
            out.insert(0, primitive(grid.clone(), everywhere));
        }
        out
    };

    let mut first = TexturesDelta::default();
    first.push(
        TextureId::Managed(1),
        ImageDelta::full(grid_image, TextureOptions::NEAREST),
    );
    first.push(
        TextureId::Managed(2),
        ImageDelta::full(small, TextureOptions::NEAREST),
    );
    first.push(
        TextureId::Managed(3),
        ImageDelta::full(
            ColorImage::new([1, 1], vec![Color32::WHITE]),
            TextureOptions::LINEAR,
        ),
    );
    frames.frame(first, &[&primitives(false)], 1.0, &[]);

    // The second frame patches texture 2, paints in two calls and frees texture 3, which
    // stays drawable for the rest of the frame.
    let mut second = TexturesDelta::default();
    second.push(
        TextureId::Managed(2),
        ImageDelta::partial([1, 1], patch, TextureOptions::NEAREST),
    );
    second.free(TextureId::Managed(3));
    let all = primitives(true);
    let (grid_part, rest) = all.split_at(1);
    frames.frame(second, &[grid_part, rest], 1.0, &[]);
    let layer = read_texture(
        frames.layer.texture(),
        &TextureRegion::whole_mip(frames.layer.texture().desc(), 0),
    );
    let pixel = |x: u32, y: u32| {
        let i = 4 * (y * extent[0] + x) as usize;
        [layer[i], layer[i + 1], layer[i + 2], layer[i + 3]]
    };
    let near = |got: [u8; 4], want: [u8; 4]| got.iter().zip(want).all(|(&g, w)| g.abs_diff(w) <= 1);

    let mut wrong = 0;
    for y in 0..GRID {
        for x in 0..GRID {
            if !near(pixel(x, y), texels[(y * GRID + x) as usize].to_array()) {
                wrong += 1;
            }
        }
    }
    assert_eq!(wrong, 0, "grid pixels differing from their texels");

    let x0 = x0 as u32;
    for y in 0..4 {
        for x in 0..4 {
            let inside = (1..3).contains(&x) && (1..3).contains(&y);
            let want = if inside { b } else { a }.to_array();
            assert!(
                near(pixel(x0 + x, y), want),
                "patched texel {x},{y}: {:?}",
                pixel(x0 + x, y)
            );
        }
    }
    for (i, t) in user_texels.as_chunks::<4>().0.iter().enumerate() {
        let (x, y) = (i as u32 % 2, i as u32 / 2);
        let want = [0, 1, 2].map(|c| (srgb_encode(f64::from(t[c]) / 255.0) * 255.0).round() as u8);
        let want = [want[0], want[1], want[2], t[3]];
        assert!(
            near(pixel(x0 + 10 + x, y), want),
            "user texel {x},{y}: {:?} against {want:?}",
            pixel(x0 + 10 + x, y)
        );
    }
    for y in 10..70 {
        for x in 0..60 {
            let inside = (10..30).contains(&x) && (20..40).contains(&y);
            let cleared = (15..25).contains(&x) && (25..35).contains(&y);
            let want = if inside && !cleared {
                [200, 100, 50, 200]
            } else {
                [0; 4]
            };
            assert!(
                near(pixel(x0 + x, y), want),
                "clipped quad at {x},{y}: {:?}",
                pixel(x0 + x, y)
            );
        }
    }
    assert_clean();
}

/// Whether a capture's display-linear `got` matches `want`: within 1e-3 of the texel's
/// brightest channel, as `matches`. `orr_color.transfer`'s f32 PQ signal is within 1.3e-5 of ST 2084,
/// about 1.5e-4 in nits, and a capture over a PQ backbuffer decodes, encodes and decodes.
fn capture_matches(got: &[f32], want: [f64; 3]) -> bool {
    let brightest = want.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    (0..3).all(|c| (f64::from(got[c]) - want[c]).abs() <= 1e-3 * brightest + 1e-6)
}

#[test]
fn compose_ui_matches_model() {
    let gpu = device();
    let extent = [256u32, 64];
    let n = (extent[0] * extent[1]) as usize;
    // Display-linear Rec.709 over 0..4 x paper white in eight hues, some outside Rec.709's
    // gamut, and a UI layer of every coverage with every fifth texel empty.
    let hues = [
        [1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.5, 0.2],
        [0.2, 0.6, 1.0],
        [1.1, -0.05, 0.0],
        [0.4, 0.4, 0.4],
    ];
    let linear: Vec<[u16; 4]> = Vec::from_fn(n, |i| {
        let (x, y) = (i as u32 % extent[0], i as u32 / extent[0]);
        let scale = 4.0 * x as f32 / (extent[0] - 1) as f32;
        let h = hues[(y / 8) as usize];
        [h[0] * scale, h[1] * scale, h[2] * scale, 1.0].map(|v| f16::from_f32(v).to_bits())
    });
    let mut random = bytes(11);
    let ui: Vec<[u8; 4]> = Vec::from_fn(n, |i| {
        if i.is_multiple_of(5) {
            return [0; 4];
        }
        let a = random();
        let mut c = || (u32::from(random()) * (u32::from(a) + 1) / 256) as u8;
        [c(), c(), c(), a]
    });

    let source = Target::new(Format::Rgba16Float, extent, "linear");
    let layer = UiLayer::new(gpu, extent).unwrap();
    let mut upload: Allocation<u8> = gpu
        .gpu_malloc(MemoryKind::Upload, (n * 12) as u64, "compose ui inputs")
        .unwrap();
    {
        let mapped = upload.as_mut_slice().unwrap();
        mapped[..n * 8].copy_from_slice(bytemuck::cast_slice(&linear));
        mapped[n * 8..].copy_from_slice(bytemuck::cast_slice(&ui));
    }
    let kernels = OutputKernels::new(&tests::gpu::at_first_use(gpu)).unwrap();
    for (display, format) in displays() {
        let backbuffer = Target::new(format, extent, "backbuffer");
        let presented = Target::new(format, extent, "presented");
        let black = Target::new(format, extent, "ui only");
        let mut roots: Vec<ComposeRoot> = Vec::from_fn(3, |_| ComposeRoot::new(gpu).unwrap());
        let mut view = OutputView::new(gpu, 3).unwrap();
        let queue = gpu.queue(QueueKind::Render).unwrap();
        let mut list = queue.command_list().unwrap();
        list.discard(layer.texture());
        let whole = TextureRegion::whole_mip(source.texture.desc(), 0);
        list.copy_to_texture(&source.texture, &whole, upload.gpu());
        list.copy_to_texture(layer.texture(), &whole, upload.gpu().offset((n * 8) as u64));
        list.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
        let pass = |source, ui, target: &Target| ComposePass {
            source,
            ui,
            target: target.store,
            extent,
            display: &display,
        };
        kernels.compose(
            &mut list,
            &mut roots[0],
            &pass(
                ComposeSource::Linear(source.sampled, Primaries::Rec709),
                None,
                &backbuffer,
            ),
        );
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        let ui_index = Some(layer.index());
        kernels.compose(
            &mut list,
            &mut roots[1],
            &pass(
                ComposeSource::Encoded(backbuffer.sampled),
                ui_index,
                &presented,
            ),
        );
        kernels.compose(
            &mut list,
            &mut roots[2],
            &pass(ComposeSource::Black, ui_index, &black),
        );
        // Display screenshots with UI: over tonemap's output, over the backbuffer (frame 1)
        // and over black (frame 2).
        for (frame, source) in [
            ComposeSource::Linear(source.sampled, Primaries::Rec709),
            ComposeSource::Encoded(backbuffer.sampled),
            ComposeSource::Black,
        ]
        .into_iter()
        .enumerate()
        {
            let capture = CapturePass {
                source,
                ui: ui_index,
                extent,
                display: &display,
                frame: frame as u64,
            };
            kernels.capture(&mut list, &mut view, &capture).unwrap();
        }
        wait(queue.submit(vec![list], &[]).unwrap());
        let shots = view.screenshots(2);
        assert_eq!(shots.iter().map(|s| s.frame).collect::<Vec<_>>(), [0, 1, 2]);

        let (bb_bytes, presented_bytes) = (backbuffer.read(), presented.read());
        let bb = signals(&bb_bytes, format);
        let got = signals(&presented_bytes, format);
        let got_black = signals(&black.read(), format);
        let texel = bb_bytes.len() / n;
        for i in 0..n {
            let u = ui[i].map(|c| f64::from(c) / 255.0);
            let over = |under: [f64; 3]| {
                let under = to_rec709(under, &display);
                let blended =
                    [0, 1, 2].map(|c| srgb_decode(u[c] + (1.0 - u[3]) * srgb_encode(under[c])));
                encode(from_rec709(blended, &display), &display)
            };
            if ui[i] == [0; 4] {
                assert_eq!(
                    presented_bytes[i * texel..(i + 1) * texel],
                    bb_bytes[i * texel..(i + 1) * texel],
                    "{:?} texel {i} without UI changed",
                    display.encoding
                );
            } else {
                let want = over(decode([bb[i][0], bb[i][1], bb[i][2]], &display));
                let g = [got[i][0], got[i][1], got[i][2]];
                assert!(
                    matches(g, want, &display),
                    "{:?} texel {i}: {g:?} against {want:?}",
                    display.encoding
                );
            }
            let under = linear[i].map(|v| f16::from_bits(v).to_f64());
            let want = decode(
                over(from_rec709([under[0], under[1], under[2]], &display)),
                &display,
            );
            let g = &shots[0].rgba[4 * i..4 * i + 4];
            assert!(
                capture_matches(g, want),
                "{:?} capture texel {i}: {g:?} against {want:?}",
                display.encoding
            );
            let want = decode(
                if ui[i] == [0; 4] {
                    [bb[i][0], bb[i][1], bb[i][2]]
                } else {
                    over(decode([bb[i][0], bb[i][1], bb[i][2]], &display))
                },
                &display,
            );
            let g = &shots[1].rgba[4 * i..4 * i + 4];
            assert!(
                capture_matches(g, want),
                "{:?} backbuffer capture texel {i}: {g:?} against {want:?}",
                display.encoding
            );
            let want = over([0.0; 3]);
            let g = &shots[2].rgba[4 * i..4 * i + 4];
            assert!(
                capture_matches(g, decode(want, &display)),
                "{:?} UI-only capture texel {i}: {g:?}",
                display.encoding
            );
            let g = [got_black[i][0], got_black[i][1], got_black[i][2]];
            assert!(
                matches(g, want, &display),
                "{:?} UI-only texel {i}: {g:?} against {want:?}",
                display.encoding
            );
        }
    }
    assert_clean();
}
