//! What the four places are made of.

use std::collections::BTreeMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

use orr::math::{Affine3, Quat, Vec3};
use orr::scene::{Light, Shaping};
use orr_examples::fly::Camera;
use orr_examples::mesh::MeshBuilder;
use orr_examples::rec2020;

use super::people::{OUTFITS, Person, Stroll};
use super::props::{Shape, Texture};

/// Material sections of a place's own mesh. The first four take their textures from
/// [`Place::textures`].
const FLOOR: usize = 0;
const WALL: usize = 1;
const PLASTER: usize = 2;
const WOOD: usize = 3;
pub(super) const TEXTURED: usize = 4;
const STEEL: usize = 4;
const BRASS: usize = 5;
/// Red, blue and cream.
const CLOTH: usize = 6;
const RUBBER: usize = 9;
const PANE: usize = 10;
const WAX: usize = 11;
/// Neon tubes in four colors.
const NEON: usize = 12;

/// Nits, the most that the camera sees of a bulb.
const BULB_NITS: f32 = 600.0;
/// Nits that the camera sees of a flame.
const FLAME_NITS: f32 = 1500.0;

/// Something that moves, by the time in s.
pub(super) struct Mover {
    pub(super) shape: Shape,
    pub(super) at: Box<dyn Fn(f32) -> Affine3>,
}

/// Shapes that shine, each section with a color and nits of its own.
#[derive(Default)]
pub(super) struct Glow {
    pub(super) mesh: MeshBuilder,
    pub(super) sections: Vec<([f32; 3], f32)>,
}

impl Glow {
    fn section(&mut self, color: [f32; 3], nits: f32) -> usize {
        let known = self.sections.iter().position(|&s| s == (color, nits));
        known.unwrap_or_else(|| {
            self.sections.push((color, nits));
            self.sections.len() - 1
        })
    }

    /// A flame `height` tall on a wick at `base`.
    fn flame(&mut self, base: Vec3, height: f32) {
        let section = self.section(FLAME, FLAME_NITS);
        let radius = |t: f32| 0.36 * height * t.sqrt() * (1.0 - t).powf(0.8);
        for k in 0..6u8 {
            let [a, b] = [k, k + 1].map(|k| f32::from(k) / 6.0);
            let at = |t| base + Vec3::Y * height * t;
            self.mesh
                .tube(section, at(a), at(b), radius(a), radius(b), 10, 1);
        }
    }
}

pub(super) struct Place {
    /// What stands still.
    pub(super) mesh: MeshBuilder,
    pub(super) textures: [Texture; TEXTURED],
    /// What the camera sees of the lights that stand still.
    pub(super) glow: Glow,
    /// Where the copies of each downloaded model stand.
    pub(super) props: BTreeMap<&'static str, Vec<Affine3>>,
    pub(super) lights: Vec<Light>,
    pub(super) movers: Vec<Mover>,
    pub(super) people: Vec<Person>,
    /// Lights that move or flicker, by the time in s.
    pub(super) moving: Vec<Box<dyn Fn(f32) -> Light>>,
    pub(super) eye: Camera,
}

impl Place {
    fn new(textures: [Texture; TEXTURED], eye: Camera) -> Self {
        Self {
            mesh: MeshBuilder::in_meters(),
            textures,
            glow: Glow::default(),
            props: BTreeMap::new(),
            lights: Vec::new(),
            movers: Vec::new(),
            people: Vec::new(),
            moving: Vec::new(),
            eye,
        }
    }

    /// Stands `model` at `at`, turned from +z toward +x by `turn`.
    fn stand(&mut self, model: &'static str, at: Vec3, turn: f32) {
        self.put(
            model,
            Affine3::from_rotation_translation(Quat::from_rotation_y(turn), at),
        );
    }

    fn put(&mut self, model: &'static str, at: Affine3) {
        self.props.entry(model).or_default().push(at);
    }

    /// A box with corners at `a` and `b`.
    fn block(&mut self, section: usize, a: Vec3, b: Vec3) {
        self.mesh.cuboid(section, a.min(b), a.max(b), 2);
    }

    /// A round bar.
    fn bar(&mut self, section: usize, a: Vec3, b: Vec3, radius: f32) {
        self.mesh.tube(section, a, b, radius, radius, 10, 1);
    }

    /// A lamp and what the camera sees of it.
    fn bulb(&mut self, at: Vec3, radius: f32, candela: f32, color: [f32; 3]) {
        self.lights.push(bulb(at, radius, candela, color));
        let section = self.glow.section(color, seen_nits(radius, candela));
        self.glow.mesh.sphere(section, at, radius, 8);
    }

    /// A candle's wax, or none if it is 0 tall, and its flame.
    fn candle(&mut self, foot: Vec3, height: f32, candela: f32) {
        let wick = foot + Vec3::Y * height;
        if height > 0.0 {
            let brim = wick - Vec3::Y * 0.004;
            self.mesh.tube(WAX, foot, brim, 0.022, 0.02, 16, 2);
            self.mesh.tube(WAX, brim, wick, 0.02, 0.0, 16, 1);
        }
        self.glow.flame(wick, 0.035);
        let light = bulb(wick + Vec3::Y * 0.03, 0.012, candela, FLAME);
        self.lights.push(light);
    }

    /// A light of `size` around `center` that shines along `edge_x` cross `edge_y`, and what the
    /// camera sees of it.
    fn panel(&mut self, center: Vec3, edge_x: Vec3, edge_y: Vec3, nits: f32, color: [f32; 3]) {
        self.lights.push(panel(center, edge_x, edge_y, nits, color));
        self.pane(center, edge_x, edge_y, nits, color);
    }

    /// What the camera sees of a [`Self::panel`].
    fn pane(&mut self, center: Vec3, edge_x: Vec3, edge_y: Vec3, nits: f32, color: [f32; 3]) {
        let section = self.glow.section(color, nits);
        self.glow
            .mesh
            .quad(section, rect(center, edge_x, edge_y), 1);
    }

    /// The frame, bars and sill of a window whose glass is `center`, `edge_x` and `edge_y`.
    fn window(&mut self, center: Vec3, edge_x: Vec3, edge_y: Vec3, bars: [u8; 2]) {
        let out = edge_x.cross(edge_y).normalize();
        let (x, y) = (0.5 * edge_x, 0.5 * edge_y);
        let (across, up) = (0.07 * x.normalize(), 0.07 * y.normalize());
        for side in [-1.0, 1.0] {
            self.block(
                WOOD,
                center + side * x - y - up,
                center + side * (x + across) + y + up + 0.07 * out,
            );
            self.block(
                WOOD,
                center + side * y - x,
                center + side * (y + up) + x + 0.07 * out,
            );
        }
        let sill = center - y - up;
        self.block(
            WOOD,
            sill - x - 2.0 * across,
            sill + x + 2.0 * across - 0.6 * up + 0.14 * out,
        );
        for k in 1..bars[0] {
            let at = center + (2.0 * f32::from(k) / f32::from(bars[0]) - 1.0) * x + 0.01 * out;
            self.block(
                WOOD,
                at - 0.2 * across - y,
                at + 0.2 * across + y + 0.03 * out,
            );
        }
        for k in 1..bars[1] {
            let at = center + (2.0 * f32::from(k) / f32::from(bars[1]) - 1.0) * y + 0.01 * out;
            self.block(WOOD, at - 0.2 * up - x, at + 0.2 * up + x + 0.03 * out);
        }
    }

    /// Adds a room's floor, ceiling and walls around the inside `min`..`max`, but for the walls named
    /// in `open` (-x, +x, -z, +z), with a skirting board `skirting` tall.
    fn room(&mut self, min: Vec3, max: Vec3, open: [bool; 4], skirting: f32) {
        let t = 0.1;
        let (a, b) = (min - Vec3::splat(t), max + Vec3::splat(t));
        self.mesh.cuboid(FLOOR, a, b.with_y(min.y), 4);
        self.mesh.cuboid(PLASTER, a.with_y(max.y), b, 4);
        let walls = [
            (Vec3::new(a.x, min.y, a.z), Vec3::new(min.x, max.y, b.z)),
            (Vec3::new(max.x, min.y, a.z), Vec3::new(b.x, max.y, b.z)),
            (Vec3::new(a.x, min.y, a.z), Vec3::new(b.x, max.y, min.z)),
            (Vec3::new(a.x, min.y, max.z), Vec3::new(b.x, max.y, b.z)),
        ];
        let inward = [Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z];
        for (((low, high), open), inward) in walls.into_iter().zip(open).zip(inward) {
            if !open {
                self.mesh.cuboid(WALL, low, high, 4);
                if skirting > 0.0 {
                    let shift = 0.015 * inward;
                    let top = min.y + skirting;
                    self.block(WOOD, low + shift, high.with_y(top) + shift);
                }
            }
        }
    }

    /// `word` in neon tubes `height` tall, whose middle is `center`, read along `right`.
    fn neon(&mut self, section: usize, word: &str, center: Vec3, right: Vec3, height: f32) {
        let unit = height / 4.0;
        let width = 3.0 * word.len() as f32 - 1.0;
        for (k, letter) in word.chars().enumerate() {
            for stroke in strokes(letter) {
                let at = |&[x, y]: &[f32; 2]| {
                    let x = 3.0 * k as f32 + x - 0.5 * width;
                    center + unit * (x * right + (y - 2.0) * Vec3::Y)
                };
                for [a, b] in stroke.array_windows() {
                    self.mesh.tube(section, at(a), at(b), 0.009, 0.009, 6, 1);
                }
                for point in *stroke {
                    self.mesh.sphere(section, at(point), 0.009, 3);
                }
            }
        }
    }

    /// Heaps copies of the round `model`, of `radius`, in `layers` over a rectangle that reaches
    /// `half` to each side of `middle`.
    fn heap(
        &mut self,
        model: &'static str,
        middle: Vec3,
        half: [f32; 2],
        radius: f32,
        layers: u8,
        seed: u32,
    ) {
        let mut k = seed;
        for layer in 0..layers {
            let inset = radius * (1.0 + 0.9 * f32::from(layer));
            let [w, d] = half.map(|half| half - inset);
            if w < 0.0 || d < 0.0 {
                return;
            }
            let [columns, rows] = [w, d].map(|half| (half / radius) as u32 + 1);
            for i in 0..columns * rows {
                k += 1;
                let step = |i: u32, n: u32| i as f32 - 0.5 * (n - 1) as f32;
                let off = Vec3::new(step(i % columns, columns), 0.0, step(i / columns, rows));
                let up = radius * (1.0 + 1.5 * f32::from(layer));
                let center = middle + 2.02 * radius * off + Vec3::Y * up;
                let turn = Quat::from_rotation_y(TAU * chance(3 * k))
                    * Quat::from_rotation_x(1.2 * (chance(3 * k + 1) - 0.5));
                let at = Affine3::from_rotation_translation(turn, center);
                self.put(model, at * Affine3::from_translation(-radius * Vec3::Y));
            }
        }
    }
}

/// The corners of a rectangle, counter-clockwise seen from where `edge_x` cross `edge_y` points.
fn rect(center: Vec3, edge_x: Vec3, edge_y: Vec3) -> [Vec3; 4] {
    let (x, y) = (0.5 * edge_x, 0.5 * edge_y);
    [
        center - x - y,
        center + x - y,
        center + x + y,
        center - x + y,
    ]
}

/// The strokes of a letter, 2 wide and 4 tall.
fn strokes(letter: char) -> &'static [&'static [[f32; 2]]] {
    match letter {
        'A' => &[
            &[[0.0, 0.0], [1.0, 4.0], [2.0, 0.0]],
            &[[0.4, 1.6], [1.6, 1.6]],
        ],
        'B' => &[
            &[[0.0, 2.1], [0.0, 4.0], [1.7, 4.0], [1.7, 2.1], [0.0, 2.1]],
            &[[1.7, 2.1], [2.0, 1.9], [2.0, 0.0], [0.0, 0.0], [0.0, 2.1]],
        ],
        'E' => &[
            &[[2.0, 0.0], [0.0, 0.0], [0.0, 4.0], [2.0, 4.0]],
            &[[0.0, 2.0], [1.6, 2.0]],
        ],
        'M' => &[&[[0.0, 0.0], [0.0, 4.0], [1.0, 1.8], [2.0, 4.0], [2.0, 0.0]]],
        'N' => &[&[[0.0, 0.0], [0.0, 4.0], [2.0, 0.0], [2.0, 4.0]]],
        'O' => &[&[[0.0, 0.0], [2.0, 0.0], [2.0, 4.0], [0.0, 4.0], [0.0, 0.0]]],
        'P' => &[&[[0.0, 0.0], [0.0, 4.0], [2.0, 4.0], [2.0, 1.8], [0.0, 1.8]]],
        'R' => &[
            &[[0.0, 0.0], [0.0, 4.0], [2.0, 4.0], [2.0, 1.8], [0.0, 1.8]],
            &[[0.9, 1.8], [2.0, 0.0]],
        ],
        'T' => &[&[[0.0, 4.0], [2.0, 4.0]], &[[1.0, 4.0], [1.0, 0.0]]],
        _ => panic!("no strokes for {letter}"),
    }
}

/// `t`, but back to 0 each time after `span`.
fn to_and_fro(t: f32, span: f32) -> f32 {
    let t = t.rem_euclid(2.0 * span);
    t.min(2.0 * span - t)
}

/// A number in [0, 1) that follows from `n`.
fn chance(n: u32) -> f32 {
    let mut h = n.wrapping_mul(0x9E37_79B1) ^ 0x5bd1_e995;
    h = (h ^ (h >> 15)).wrapping_mul(0x85eb_ca6b);
    ((h ^ (h >> 13)) >> 8) as f32 / (1u32 << 24) as f32
}

fn bulb(at: Vec3, radius: f32, candela: f32, color: [f32; 3]) -> Light {
    Light::Sphere {
        position: at.as_dvec3(),
        radius,
        intensity: rec2020(color) * candela,
        shaping: None,
        shadows: true,
    }
}

/// What the camera sees of a [`bulb`].
fn seen_nits(radius: f32, candela: f32) -> f32 {
    (candela / (PI * radius * radius)).min(BULB_NITS)
}

fn spot(at: Vec3, to: Vec3, angle: f32, candela: f32, color: [f32; 3]) -> Light {
    Light::Sphere {
        position: at.as_dvec3(),
        radius: 0.02,
        intensity: rec2020(color) * candela,
        shaping: Some(Shaping {
            axis: (to - at).normalize(),
            cone_angle: angle,
            cone_softness: 0.3,
            focus: 0.0,
            focus_tint: Vec3::ZERO,
        }),
        shadows: true,
    }
}

fn panel(center: Vec3, edge_x: Vec3, edge_y: Vec3, nits: f32, color: [f32; 3]) -> Light {
    Light::Rect {
        center: center.as_dvec3(),
        edge_x,
        edge_y,
        luminance: rec2020(color) * nits,
        shaping: None,
        shadows: true,
    }
}

const WARM: [f32; 3] = [1.0, 0.72, 0.42];
const COOL: [f32; 3] = [0.8, 0.9, 1.0];
const FLAME: [f32; 3] = [1.0, 0.5, 0.18];

/// A lane between two rows of stalls. Each has three bulbs under its awning, and strings of small
/// colored bulbs hang across. Neon signs and lit windows above, and people who walk by.
pub(super) fn market() -> Place {
    let mut p = Place::new(
        [
            // Wet.
            Texture::new("cobblestone_floor_08", 2.0, 0.35),
            Texture::new("castle_brick_07", 3.0, 1.0),
            Texture::new("worn_plaster_wall", 3.0, 1.0),
            Texture::new("weathered_brown_planks", 1.6, 1.0),
        ],
        Camera::looking(
            "market",
            Vec3::new(0.5, 1.65, 3.0),
            Vec3::new(-0.4, 1.5, -8.0),
            57.0,
        ),
    );
    p.mesh.cuboid(
        FLOOR,
        Vec3::new(-12.0, -0.2, -46.0),
        Vec3::new(12.0, 0.0, 8.0),
        16,
    );
    // The house at the far end.
    p.mesh.cuboid(
        PLASTER,
        Vec3::new(-12.0, 0.0, -48.0),
        Vec3::new(12.0, 9.0, -46.0),
        8,
    );
    for k in 0..8u8 {
        let at = Vec3::new(
            -2.7 + 1.8 * f32::from(k % 4),
            3.6 + 2.6 * f32::from(k / 4),
            -45.98,
        );
        shop_window(&mut p, at, Vec3::X, k % 3 != 0, WARM);
    }
    for side in [-1.0f32, 1.0] {
        for house in 0..5u32 {
            shop_house(&mut p, side, house);
        }
        for stall in 0..18u32 {
            shop_stall(&mut p, side, stall);
        }
    }
    let height = |u: f32| 3.0 + 0.5 * u * u;
    for string in 0..12u32 {
        let z = 2.0 - 3.5 * string as f32;
        let cord = |k: u8| {
            let u = 1.2 * (f32::from(k) / 6.0 - 1.0);
            Vec3::new(3.6 * u, height(u) + 0.035, z)
        };
        for k in 0..12 {
            p.bar(RUBBER, cord(k), cord(k + 1), 0.006);
        }
        for k in 0..10u32 {
            let u = (k as f32 + 0.5) / 5.0 - 1.0;
            let color = [WARM, [1.0, 0.25, 0.2], [0.3, 1.0, 0.35], [0.3, 0.45, 1.0]];
            p.bulb(
                Vec3::new(3.6 * u, height(u), z),
                0.02,
                6.0,
                color[(k + string) as usize % 4],
            );
        }
    }
    // Two rows of walkers, who go around in loops that never meet.
    let stroll = |k: u32| {
        let row = if k % 4 < 2 { -0.95 } else { 0.95 };
        Stroll {
            middle: Vec3::new(row, 0.0, -4.0 - 9.5 * (k / 4) as f32),
            half: 3.6,
            radius: 0.45,
            start: 8.6 * (k % 2) as f32 + 5.0 * chance(k + 500),
            turn: 0.0,
        }
    };
    // One of them reads from a phone.
    const READER: u32 = 2;
    const PHONE: Vec3 = Vec3::new(-0.1, 1.2, 0.36);
    p.people = (0..9)
        .map(|k| Person {
            outfit: k as usize % OUTFITS.len(),
            stroll: stroll(k),
            hand: (k == READER).then_some(PHONE),
        })
        .collect();
    let reader = stroll(READER);
    let hold = Affine3::from_rotation_translation(Quat::from_rotation_x(0.6), PHONE);
    let mut phone = MeshBuilder::default();
    let half = Vec3::new(0.037, 0.075, 0.004);
    phone.cuboid(RUBBER, -half, half, 1);
    let mut screen = Glow::default();
    let section = screen.section(COOL, 150.0);
    let face = rect(-0.0045 * Vec3::Z, -0.068 * Vec3::X, 0.14 * Vec3::Y);
    screen.mesh.quad(section, face, 1);
    for shape in [Shape::Built(phone), Shape::Glow(screen)] {
        p.movers.push(Mover {
            shape,
            at: Box::new(move |t| reader.place(t) * hold),
        });
    }
    // A bulb with a loose contact.
    let loose = Vec3::new(-1.4, 2.6, -3.0);
    p.bar(RUBBER, loose, loose.with_y(height(0.4)), 0.004);
    let on = |t: f32| if (t * 9.0).sin() > -0.3 { 1.0 } else { 0.1 };
    let mut body = Glow::default();
    let section = body.section(COOL, BULB_NITS);
    body.mesh.sphere(section, Vec3::ZERO, 0.03, 8);
    p.movers.push(Mover {
        shape: Shape::Glow(body),
        // Off, it is too small to see.
        at: Box::new(move |t| {
            let size = if on(t) < 1.0 { 0.01 } else { 1.0 };
            Affine3::from_translation(loose) * Affine3::from_scale(Vec3::splat(size))
        }),
    });
    p.moving = vec![
        Box::new(move |t| bulb(loose, 0.03, 120.0 * on(t), COOL)),
        Box::new(move |t| {
            let at = reader.place(t) * hold * Affine3::from_translation(-0.03 * Vec3::Z);
            bulb(at.translation, 0.02, 4.0, COOL)
        }),
    ];
    p
}

/// A window of a house, seen along `right` cross +y, with curtains and light behind it if `lit`.
fn shop_window(p: &mut Place, at: Vec3, right: Vec3, lit: bool, color: [f32; 3]) {
    let (across, up) = (1.1 * right, 1.2 * Vec3::Y);
    let out = right.cross(Vec3::Y);
    if lit {
        p.panel(at, across, up, 60.0, color);
        let [r, g, b] = color;
        for side in [-1.0, 1.0] {
            let curtain = at + 0.36 * side * across + 0.006 * out;
            let faint = [r, 0.7 * g, 0.5 * b];
            p.pane(curtain, 0.28 * across, up, 22.0, faint);
        }
    } else {
        p.mesh.quad(PANE, rect(at, across, up), 1);
    }
    p.window(at, across, up, [2, 2]);
}

fn shop_house(p: &mut Place, side: f32, house: u32) {
    let z = 6.0 - house as f32 * 10.0;
    let seed = house + 10 * u32::from(side > 0.0);
    let h = 6.5 + 4.0 * chance(seed);
    let wall = [WALL, PLASTER][(house as usize + usize::from(side > 0.0)) % 2];
    let (near, far) = (
        Vec3::new(4.4 * side, 0.0, z),
        Vec3::new(9.0 * side, h, z - 9.6),
    );
    p.mesh.cuboid(wall, near.min(far), near.max(far), 4);
    // Ledges between the floors and under the roof, and a drainpipe.
    for (y, deep, tall) in [(3.85, 0.1, 0.12), (6.0, 0.1, 0.12), (h - 0.3, 0.25, 0.3)] {
        let a = Vec3::new(4.4 * side, y, z);
        let b = Vec3::new((4.4 - deep) * side, y + tall, z - 9.6);
        p.block([PLASTER, WOOD][seed as usize % 2], a, b);
    }
    let pipe = Vec3::new(4.32 * side, 0.0, z - 0.3);
    p.bar(STEEL, pipe, pipe.with_y(h), 0.05);
    let right = side * Vec3::Z;
    for w in 0..3u32 {
        let at = Vec3::new(side * 4.38, 4.7, z - 1.8 - 3.0 * w as f32);
        let lit = chance(seed * 7 + w) < 0.6;
        shop_window(p, at, right, lit, if w == 1 { COOL } else { WARM });
        if h > 8.2 {
            shop_window(p, at.with_y(7.0), right, false, WARM);
        }
    }
    if chance(seed + 40) < 0.7 {
        let at = Vec3::new(side * 4.18, 4.3, z - 3.3);
        p.stand("exterior_aircon_unit", at, -side * FRAC_PI_2);
    }
    // A sign over the awnings that sticks out into the lane, read from both sides.
    let at = Vec3::new(3.65 * side, 3.55, z - 4.8 - 2.0 * chance(seed + 90));
    let half = Vec3::new(0.65, 0.25, 0.03);
    p.mesh.cuboid(RUBBER, at - half, at + half, 1);
    let arm = at + 0.27 * Vec3::Y;
    p.bar(STEEL, arm.with_x(4.4 * side), arm.with_x(3.0 * side), 0.015);
    let word = ["OPEN", "BAR", "RAMEN", "TEA"][seed as usize % 4];
    for face in [-1.0f32, 1.0] {
        let front = at + 0.045 * face * Vec3::Z;
        p.neon(NEON + seed as usize % 4, word, front, face * Vec3::X, 0.3);
    }
}

fn shop_stall(p: &mut Place, side: f32, stall: u32) {
    let z = 4.0 - stall as f32 * 2.4;
    let seed = stall + 100 * u32::from(side > 0.0) + 300;
    let spot = |x: f32, y: f32, along: f32| Vec3::new(side * x, y, z - along);
    // The counter, of boards on a frame.
    p.block(WOOD, spot(2.2, 0.8, 0.0), spot(3.0, 0.85, 1.9));
    p.block(WOOD, spot(2.26, 0.08, 0.05), spot(2.28, 0.8, 1.85));
    for along in [0.04, 0.95, 1.86] {
        p.block(
            WOOD,
            spot(2.22, 0.0, along - 0.03),
            spot(2.27, 0.8, along + 0.03),
        );
        p.block(
            WOOD,
            spot(2.92, 0.0, along - 0.03),
            spot(2.98, 0.8, along + 0.03),
        );
    }
    // The striped awning and its valance, which hides the bulbs from most of the lane.
    const STRIPES: u8 = 7;
    let color = CLOTH + seed as usize % 2;
    for k in 0..STRIPES {
        let cloth = if k % 2 == 0 { color } else { CLOTH + 2 };
        let at = |k: f32| 2.1 * k / f32::from(STRIPES) - 0.1;
        let (a, b) = (at(f32::from(k)), at(f32::from(k) + 1.0));
        let front = |along| spot(1.9, 2.3, along);
        let back = |along| spot(4.35, 2.75, along);
        p.mesh
            .quad(cloth, [front(a), front(b), back(b), back(a)], 1);
        // It ends in a rounded tongue.
        let mut above = [front(a), front(b)];
        for (drop, inset) in [(0.14, 0.0), (0.19, 0.04), (0.21, 0.1)] {
            let below = [a + inset, b - inset].map(|along| spot(1.9, 2.3 - drop, along));
            let [c, d] = above;
            p.mesh.quad(cloth, [below[0], below[1], d, c], 1);
            above = below;
        }
    }
    // A curtain between the stalls.
    let fold = |k: u8| {
        let x = 2.65 + 1.7 * f32::from(k) / 60.0;
        let foot = 0.02 + 0.02 * chance(seed + 7 * u32::from(k / 6));
        spot(x, foot, 2.02 + 0.035 * (TAU * f32::from(k) / 6.0).sin())
    };
    for k in 0..60 {
        let (mut a, mut b) = (fold(k), fold(k + 1));
        if side < 0.0 {
            (a, b) = (b, a);
        }
        p.mesh
            .quad(color, [a, b, b.with_y(2.35), a.with_y(2.35)], 1);
    }
    for along in [-0.08, 1.95] {
        p.bar(STEEL, spot(1.97, 0.0, along), spot(1.97, 2.3, along), 0.02);
    }
    for k in 0..3u32 {
        let r = chance(seed * 3 + k);
        let at = spot(2.5, 1.95 + 0.1 * r, 0.3 + 0.65 * k as f32);
        p.bar(RUBBER, at + 0.03 * Vec3::Y, at.with_y(2.41), 0.004);
        let color = if seed % 5 == 0 { COOL } else { WARM };
        p.bulb(at, 0.03, 25.0 + 50.0 * r, color);
    }
    // What it sells.
    let facing = -side * FRAC_PI_2;
    let roughly = |k: u32| facing + 0.5 * (chance(seed * 17 + k) - 0.5);
    match (stall + u32::from(side > 0.0)) % 4 {
        0 => {
            let fruit = [
                ("food_apple_01", 0.046),
                ("food_pomegranate_01", 0.058),
                ("food_lime_01", 0.036),
                ("food_kiwi_01", 0.039),
                ("yellow_onion", 0.04),
            ];
            for k in 0..6u32 {
                let (row, column) = (k % 2, k / 2);
                let at = spot(2.38 + 0.4 * row as f32, 0.85, 0.35 + 0.6 * column as f32);
                p.stand("wicker_basket_01", at, facing);
                let (kind, radius) = fruit[(k + seed) as usize % fruit.len()];
                let middle = at + 0.045 * Vec3::Y;
                p.heap(kind, middle, [0.13, 0.17], radius, 3, 50 * seed + 1000 * k);
            }
        }
        1 => {
            let pots = [
                "ceramic_vase_01",
                "antique_ceramic_vase_01",
                "ceramic_vase_02",
                "ceramic_vase_04",
                "horse_statue_01",
            ];
            for k in 0..9u32 {
                let (row, column) = (k % 2, k / 2);
                let at = spot(2.4 + 0.38 * row as f32, 0.85, 0.25 + 0.36 * column as f32);
                p.stand(pots[(k * 3 + seed) as usize % pots.len()], at, roughly(k));
            }
        }
        2 => {
            let brass = [
                "brass_pot_01",
                "brass_vase_01",
                "brass_pot_02",
                "brass_vase_02",
            ];
            for k in 0..8u32 {
                let (row, column) = (k % 2, k / 2);
                let at = spot(2.42 + 0.36 * row as f32, 0.85, 0.28 + 0.45 * column as f32);
                p.stand(
                    brass[(k + k / 4 + seed) as usize % brass.len()],
                    at,
                    roughly(k),
                );
            }
        }
        _ => {
            for k in 0..4u32 {
                let at = spot(2.42, 0.85, 0.3 + 0.45 * k as f32);
                p.stand("wicker_basket_01", at, facing);
                let middle = at + 0.04 * Vec3::Y;
                p.heap("croissant", middle, [0.14, 0.18], 0.045, 3, 70 * seed + k);
            }
            p.stand("wicker_basket_02", spot(2.8, 0.85, 0.5), facing);
            p.stand("wicker_basket_02", spot(2.8, 0.85, 1.4), facing + 0.6);
        }
    }
    // Its stock in front and behind.
    match seed % 3 {
        0 => {
            p.stand("wooden_crate_01", spot(2.05, 0.0, 0.5), facing);
            p.stand("wooden_crate_01", spot(2.05, 0.35, 0.52), facing + 0.1);
        }
        1 => {
            p.stand("wine_barrel_01", spot(3.7, 0.0, 0.6), 0.0);
            p.stand("cardboard_box_01", spot(2.02, 0.01, 1.4), facing + 0.2);
        }
        _ => p.stand("potted_plant_02", spot(2.02, 0.0, 1.5), 0.0),
    }
}

/// A dim room with candles and a screen. Its door opens onto a bright hall, and rooms as bright, all
/// closed, lie around it.
pub(super) fn door() -> Place {
    let mut p = Place::new(
        [
            Texture::new("herringbone_parquet", 2.0, 0.7),
            Texture::new("painted_plaster_wall", 2.5, 1.0),
            Texture::new("plastered_wall", 2.0, 1.0),
            Texture::new("wood_table_worn", 1.5, 0.8),
        ],
        Camera::looking(
            "door",
            Vec3::new(-1.2, 1.6, 4.7),
            Vec3::new(0.0, 1.0, 0.8),
            66.0,
        ),
    );
    let (open, shut) = (true, false);
    p.room(
        Vec3::new(-3.0, 0.0, 0.0),
        Vec3::new(3.0, 2.8, 5.0),
        [shut, shut, open, shut],
        0.12,
    );
    // The hall behind.
    p.room(
        Vec3::new(-5.0, 0.0, -6.0),
        Vec3::new(5.0, 2.8, -0.1),
        [shut, shut, shut, open],
        0.12,
    );
    // The wall between, with the doorway and its casing.
    let wall = |p: &mut Place, section, a: [f32; 2], b: [f32; 2], proud: f32| {
        p.mesh.cuboid(
            section,
            Vec3::new(a[0], a[1], -0.1 - proud),
            Vec3::new(b[0], b[1], proud),
            4,
        );
    };
    wall(&mut p, WALL, [-5.1, 0.0], [0.3, 2.8], 0.0);
    wall(&mut p, WALL, [1.3, 0.0], [5.1, 2.8], 0.0);
    wall(&mut p, WALL, [0.3, 2.1], [1.3, 2.8], 0.0);
    wall(&mut p, WOOD, [-5.0, 0.0], [0.2, 0.12], 0.015);
    wall(&mut p, WOOD, [1.4, 0.0], [5.0, 0.12], 0.015);
    wall(&mut p, WOOD, [0.2, 0.0], [0.3, 2.1], 0.025);
    wall(&mut p, WOOD, [1.3, 0.0], [1.4, 2.1], 0.025);
    wall(&mut p, WOOD, [0.2, 2.1], [1.4, 2.2], 0.025);
    for x in [-3.2, 0.0, 3.2] {
        let at = Vec3::new(x, 2.78, -3.0);
        p.panel(at, Vec3::X * 1.2, Vec3::Z * 0.6, 6000.0, COOL);
    }
    p.lights.push(spot(
        Vec3::new(0.8, 2.7, -4.8),
        Vec3::new(0.8, 1.0, 0.0),
        0.5,
        2500.0,
        WARM,
    ));
    p.put(
        "fancy_picture_frame_01",
        Affine3::from_translation(Vec3::new(1.0, 1.6, -5.98))
            * Affine3::from_scale(Vec3::splat(1.8)),
    );
    p.stand("painted_wooden_bench", Vec3::new(1.0, 0.0, -5.7), 0.0);
    p.stand("potted_plant_02", Vec3::new(2.0, 0.0, -5.5), 0.4);
    // Closed rooms upstairs and to the sides, lit as brightly.
    for (y, z) in [(3.2, -2.0), (9.6, 7.0)] {
        for x in [-12.0, -4.0, 4.0] {
            let corner = Vec3::new(x, y, z);
            let far = corner + Vec3::new(6.0, 2.8, 6.0);
            p.room(corner, far, [shut; 4], 0.0);
            for x in [1.5, 4.5] {
                let at = corner + Vec3::new(x, 2.75, 3.0);
                p.panel(at, Vec3::X * 1.2, Vec3::Z * 0.6, 5000.0, COOL);
            }
        }
    }
    // Somebody who walks past the door out there.
    p.people.push(Person {
        outfit: 3,
        stroll: Stroll {
            middle: Vec3::new(0.0, 0.0, -2.6),
            half: 3.4,
            radius: 0.5,
            start: 1.0,
            turn: FRAC_PI_2,
        },
        hand: None,
    });
    living_room(&mut p);
    // The leaf of the door, with four sunk panels on each side.
    let mut leaf = MeshBuilder::in_meters();
    let mut board = |a: [f32; 2], b: [f32; 2], sunk: f32| {
        leaf.cuboid(
            WOOD,
            Vec3::new(a[0], a[1], -0.05 + sunk),
            Vec3::new(b[0], b[1], -sunk),
            1,
        );
    };
    board([0.1, 0.1], [0.9, 2.0], 0.014);
    for x in [0.0, 0.45, 0.88] {
        board([x, 0.0], [x + 0.12, 2.1], 0.0);
    }
    for (y, tall) in [(0.0, 0.2), (0.9, 0.18), (1.97, 0.13)] {
        board([0.12, y], [0.45, y + tall], 0.0);
        board([0.57, y], [0.88, y + tall], 0.0);
    }
    for z in [0.0, -0.05] {
        let out = Vec3::Z * if z < 0.0 { -1.0 } else { 1.0 };
        let shaft = Vec3::new(0.94, 1.0, z);
        leaf.tube(BRASS, shaft, shaft + 0.05 * out, 0.011, 0.011, 12, 1);
        leaf.tube(
            BRASS,
            shaft + 0.05 * out + 0.012 * Vec3::X,
            shaft + 0.05 * out - 0.12 * Vec3::X,
            0.011,
            0.009,
            12,
            1,
        );
        leaf.sphere(BRASS, shaft + 0.05 * out - 0.12 * Vec3::X, 0.009, 8);
        leaf.sphere(BRASS, shaft + 0.05 * out + 0.012 * Vec3::X, 0.011, 8);
    }
    p.movers.push(Mover {
        shape: Shape::Built(leaf),
        at: Box::new(|t| {
            // It stays shut for a while, and open too.
            let turn = (1.4 * (to_and_fro(t, 2.5) - 0.25)).clamp(0.0, 1.6);
            Affine3::from_rotation_translation(
                Quat::from_rotation_y(turn),
                Vec3::new(0.3, 0.0, 0.0),
            )
        }),
    });
    p
}

fn living_room(p: &mut Place) {
    let left = FRAC_PI_2;
    let right = -FRAC_PI_2;
    // A rug, with borders that lie a hair above each other.
    for (k, cloth) in (0u8..).zip([CLOTH + 2, CLOTH + 1, CLOTH + 2, CLOTH, CLOTH + 2, CLOTH + 1]) {
        let inset = [0.0, 0.06, 0.22, 0.25, 0.75, 0.78][usize::from(k)];
        let top = 0.006 + 0.001 * f32::from(k);
        p.block(
            cloth,
            Vec3::new(-1.9 + inset, 0.0, 1.0 + inset),
            Vec3::new(1.5 - inset, top, 3.5 - inset),
        );
    }
    // The table with its candles.
    let table = Vec3::new(-0.2, 0.012, 2.2);
    p.stand("CoffeeTable_01", table, 0.0);
    let top = table + 0.525 * Vec3::Y;
    p.stand("brass_candleholders", top - 0.08 * Vec3::X, 0.0);
    // Its wicks, as the model has them.
    for [x, y, z] in [
        [-0.4, 0.345, 0.0],
        [0.0, 0.38, 0.0],
        [-0.106, 0.363, 0.0],
        [0.106, 0.363, 0.0],
        [0.4, 0.812, 0.0],
        [0.314, 0.736, 0.15],
        [0.314, 0.736, -0.15],
        [0.486, 0.736, 0.15],
        [0.486, 0.736, -0.15],
        [0.228, 0.728, 0.0],
        [0.572, 0.728, 0.0],
    ] {
        p.candle(top + Vec3::new(x - 0.08, y, z), 0.0, 0.8);
    }
    p.stand("brass_goblets", top + Vec3::new(-0.2, 0.0, 0.25), 0.3);
    p.stand("sofa_02", Vec3::new(2.45, 0.0, 2.5), right);
    p.stand("ArmChair_01", Vec3::new(-2.1, 0.0, 3.0), left + 0.3);
    // The bookshelf.
    let shelf = Vec3::new(-2.69, 0.0, 1.35);
    p.stand("wooden_bookshelf_worn", shelf, left);
    for (y, z) in [(0.66, 0.6), (0.96, 0.55), (0.96, 0.0), (1.26, 0.1)] {
        p.stand(
            "book_encyclopedia_set_01",
            shelf + Vec3::new(0.0, y, z),
            left,
        );
    }
    for (model, y, z) in [
        ("antique_ceramic_vase_01", 1.65, 0.4),
        ("brass_vase_01", 2.06, -0.35),
        ("horse_statue_01", 1.26, -0.5),
        ("ceramic_vase_02", 0.38, -0.4),
    ] {
        p.stand(model, shelf + Vec3::new(0.02, y, z), left);
    }
    for (y, z) in [(1.65, -0.1), (1.26, 0.3), (0.66, -0.3)] {
        p.candle(shelf + Vec3::new(0.1, y, z), 0.09, 1.5);
    }
    // The screen, on a chest of drawers.
    p.stand("vintage_wooden_drawer_01", Vec3::new(-1.4, 0.0, 0.46), 0.0);
    let screen = Vec3::new(-1.4, 1.53, 0.2);
    let (wide, tall) = (1.1 * Vec3::X, 0.62 * Vec3::Y);
    let back = Vec3::new(0.58, 0.34, 0.03);
    let behind = screen - 0.032 * Vec3::Z;
    p.block(RUBBER, behind - back, behind + back);
    let foot = screen.with_y(1.09);
    p.block(
        RUBBER,
        foot - Vec3::new(0.05, 0.0, 0.05),
        foot + Vec3::new(0.05, 0.12, -0.03),
    );
    p.block(
        RUBBER,
        foot - Vec3::new(0.2, 0.0, 0.1),
        foot + Vec3::new(0.2, 0.012, 0.1),
    );
    p.lights
        .push(panel(screen, wide, tall, 90.0, [0.4, 0.6, 1.0]));
    // A film: the sun over the sea.
    let picture = |p: &mut Place, x: [f32; 2], y: [f32; 2], nits, color| {
        let middle = Vec3::new(x[0] + x[1] - 1.0, y[0] + y[1] - 1.0, 0.0);
        let at = screen + 0.5 * middle * Vec3::new(1.1, 0.62, 0.0);
        let color: [f32; 3] = color;
        p.pane(at, (x[1] - x[0]) * wide, (y[1] - y[0]) * tall, nits, color);
    };
    for k in 0..12u8 {
        let y = f32::from(k) / 12.0;
        let color = if k < 5 {
            [0.1 + 0.3 * y, 0.35 + 0.5 * y, 0.8]
        } else {
            [1.4 - y, 0.55 + 0.1 * y, 0.35 + 0.65 * y]
        };
        picture(p, [0.0, 1.0], [y, y + 1.0 / 12.0], 30.0, color);
    }
    for [y, half] in [[0.42, 0.05], [0.47, 0.06], [0.52, 0.05], [0.57, 0.03]] {
        let sun = [0.62 - half, 0.62 + half];
        let at = screen + 0.002 * Vec3::Z;
        let middle = Vec3::new(sun[0] + sun[1] - 1.0, 2.0 * y - 0.95, 0.0);
        let at = at + 0.5 * middle * Vec3::new(1.1, 0.62, 0.0);
        p.pane(at, 2.0 * half * wide, 0.05 * tall, 120.0, [1.0, 0.8, 0.5]);
    }
    // Right of the door.
    let stand = Vec3::new(1.75, 0.0, 0.3);
    p.stand("side_table_tall_01", stand, 0.0);
    p.candle(stand + Vec3::new(0.06, 0.76, 0.04), 0.16, 1.5);
    p.candle(stand + Vec3::new(-0.07, 0.76, -0.02), 0.1, 1.5);
    p.stand(
        "vintage_grandfather_clock_01",
        Vec3::new(2.5, 0.0, 0.28),
        0.0,
    );
    p.stand("fancy_picture_frame_01", Vec3::new(2.98, 1.6, 2.1), right);
    p.stand("potted_plant_02", Vec3::new(2.5, 0.0, 4.2), 0.9);
}

/// A workshop: a window at dusk and ceiling lamps, small lamps and tiny lights over benches full of
/// tools, a shelf, pipes and a sculpture of metal.
pub(super) fn workshop() -> Place {
    let mut p = Place::new(
        [
            Texture::new("concrete_floor_02", 2.5, 0.6),
            Texture::new("castle_brick_02_red", 2.5, 1.0),
            Texture::new("white_plaster_02", 3.0, 1.0),
            Texture::new("brown_planks_03", 1.6, 1.0),
        ],
        Camera::looking(
            "workshop",
            Vec3::new(0.3, 1.65, 1.9),
            Vec3::new(-0.5, 0.9, -2.0),
            63.0,
        ),
    );
    p.room(
        Vec3::new(-6.0, 0.0, -9.0),
        Vec3::new(6.0, 3.6, 3.0),
        [false; 4],
        0.0,
    );
    for k in 0..5u8 {
        let z = 1.5 - 2.4 * f32::from(k);
        p.block(WOOD, Vec3::new(-6.0, 3.4, z), Vec3::new(6.0, 3.6, z + 0.16));
    }
    // The window and lamps on the ceiling.
    let glass = Vec3::new(5.98, 1.9, -4.0);
    let (across, up) = (4.0 * Vec3::Z, 1.6 * Vec3::Y);
    p.panel(glass, across, up, 45.0, [0.45, 0.6, 1.0]);
    p.window(glass, across, up, [6, 3]);
    for (x, z) in [(-3.0, -2.0), (0.0, -6.0), (3.0, -2.0)] {
        p.stand("caged_hanging_light", Vec3::new(x, 3.6, z), 0.0);
        let at = Vec3::new(x, 2.83, z);
        p.panel(at, Vec3::X * 1.1, Vec3::Z * 0.2, 1100.0, COOL);
    }
    for row in 0..3u32 {
        for side in [-1.0f32, 1.0] {
            workbench(
                &mut p,
                side * 2.4,
                -0.6 - 3.0 * row as f32,
                row * 2 + u32::from(side > 0.0),
            );
        }
    }
    // Pipes along the wall.
    for k in 0..4u8 {
        let y = 2.3 + 0.25 * f32::from(k);
        let radius = 0.07 - 0.012 * f32::from(k);
        let at = |z| Vec3::new(-5.84, y, z);
        p.bar(
            [STEEL, BRASS][usize::from(k % 2)],
            at(-9.0),
            at(3.0),
            radius,
        );
        for z in [-7.5, -4.5, -1.5, 1.5] {
            p.bar(STEEL, at(z), at(z + 0.06), radius + 0.018);
            p.block(
                RUBBER,
                at(z) + Vec3::new(-0.16, -0.02, 0.0),
                at(z) + Vec3::new(0.0, 0.02, 0.05),
            );
        }
    }
    p.stand("steel_frame_shelves_03", Vec3::new(-0.2, 0.0, -8.6), 0.0);
    for (model, at) in [
        ("cardboard_box_01", Vec3::new(-0.9, 1.29, -8.6)),
        ("metal_toolbox", Vec3::new(-0.4, 0.66, -8.6)),
        ("cardboard_box_01", Vec3::new(0.3, 1.09, -8.6)),
        ("brass_pot_01", Vec3::new(0.8, 1.09, -8.6)),
        ("metal_tool_chest", Vec3::new(0.6, 0.66, -8.6)),
        ("utility_box_01", Vec3::new(1.9, 0.0, -8.7)),
        ("cardboard_box_01", Vec3::new(-1.7, 0.01, -8.4)),
        ("cardboard_box_01", Vec3::new(-1.75, 0.35, -8.45)),
    ] {
        p.stand(model, at, 0.0);
    }
    // What is being cleaned, on a stand in the middle.
    let (a, b) = (Vec3::new(-0.35, 0.0, -2.5), Vec3::new(0.35, 0.95, -1.3));
    p.block(WOOD, a.with_y(0.87), b);
    p.block(
        WOOD,
        a + Vec3::new(0.05, 0.2, 0.05),
        b.with_y(0.24) - 0.05 * (Vec3::X + Vec3::Z),
    );
    for x in [a.x + 0.02, b.x - 0.1] {
        for z in [a.z + 0.02, b.z - 0.1] {
            p.block(
                WOOD,
                Vec3::new(x, 0.0, z),
                Vec3::new(x + 0.08, 0.87, z + 0.08),
            );
        }
    }
    p.stand("lion_head", Vec3::new(0.0, 0.95, -2.0), 0.25);
    let hammer = Quat::from_rotation_y(0.8) * Quat::from_rotation_x(FRAC_PI_2);
    p.put(
        "cross_pein_hammer",
        Affine3::from_rotation_translation(hammer, Vec3::new(-0.15, 0.963, -1.5)),
    );
    p.stand("cardboard_box_01", Vec3::new(0.0, 0.25, -1.9), FRAC_PI_2);
    // Somebody who walks around behind it.
    p.people.push(Person {
        outfit: 1,
        stroll: Stroll {
            middle: Vec3::new(0.0, 0.0, -4.9),
            half: 1.4,
            radius: 0.45,
            start: 3.2,
            turn: 0.0,
        },
        hand: None,
    });
    // A lamp that swings on its cable.
    p.movers.push(Mover {
        shape: Shape::Prop("hanging_industrial_lamp"),
        at: Box::new(swinging),
    });
    // Under the lamp's glass, which would bend its light.
    const UNDER: Vec3 = Vec3::new(0.0, -1.39, 0.0);
    let mut body = Glow::default();
    let section = body.section(WARM, BULB_NITS);
    body.mesh.sphere(section, Vec3::ZERO, 0.04, 10);
    p.movers.push(Mover {
        shape: Shape::Glow(body),
        at: Box::new(|t| swinging(t) * Affine3::from_translation(UNDER)),
    });
    p.moving = vec![Box::new(|t| {
        bulb(swinging(t).transform_point3(UNDER), 0.04, 90.0, WARM)
    })];
    p
}

/// Where the workshop's hanging lamp is, from where its cable is fixed.
fn swinging(t: f32) -> Affine3 {
    let angle = 0.35 * (2.6 * t).sin();
    Affine3::from_rotation_translation(Quat::from_rotation_z(angle), Vec3::new(0.0, 3.58, -0.9))
}

/// A bench around `x` whose front is at `z`, with a board behind it that hides its lamps from the
/// next one.
fn workbench(p: &mut Place, x: f32, z: f32, seed: u32) {
    let at = |along: f32, y: f32, back: f32| Vec3::new(x + along, y, z - back);
    p.block(STEEL, at(-1.4, 0.82, 0.9), at(1.4, 0.88, 0.0));
    p.block(WOOD, at(-1.35, 0.3, 0.85), at(1.35, 0.34, 0.1));
    for along in [-1.35, -0.05, 1.25] {
        for back in [0.04, 0.76] {
            p.block(
                WOOD,
                at(along, 0.0, back),
                at(along + 0.1, 0.82, back + 0.1),
            );
        }
    }
    p.block(PLASTER, at(-1.4, 0.88, 0.95), at(1.4, 1.9, 0.9));
    p.block(WOOD, at(-1.45, 1.9, 0.97), at(1.45, 1.95, 0.87));
    for along in [-1.45, 1.4] {
        p.block(WOOD, at(along, 0.88, 0.97), at(along + 0.05, 1.9, 0.87));
    }
    // Tools that hang on the board.
    const TOOLS: [&str; 6] = [
        "adjustable_wrench",
        "cross_pein_hammer",
        "vintage_hand_drill",
        "wooden_hammer_01",
        "pipe_wrench",
        "flathead_screwdriver",
    ];
    for k in 0..7u32 {
        let along = -1.05 + 0.35 * k as f32;
        let tool = TOOLS[(k + seed) as usize % TOOLS.len()];
        let hook = at(along, 1.5, 0.87);
        p.stand(tool, hook, 0.0);
        p.bar(STEEL, hook - 0.03 * Vec3::Z, hook + 0.03 * Vec3::Z, 0.004);
    }
    // Tools and work on the bench.
    let turn = |k: u32| 0.9 * (chance(seed * 9 + k) - 0.5);
    for k in 0..5u32 {
        const WORK: [&str; 8] = [
            "hand_plane_no4",
            "metal_toolbox",
            "Drill_01",
            "brass_vase_02",
            "brass_pot_01",
            "metal_tool_chest",
            "brass_goblets",
            "horse_statue_01",
        ];
        let work = WORK[(3 * k + 2 * seed) as usize % WORK.len()];
        let back = 0.35 + 0.15 * chance(seed * 5 + k);
        p.stand(work, at(-1.05 + 0.52 * k as f32, 0.88, back), turn(k + 1));
    }
    // Two lamps on arms.
    for (along, color) in [(-0.75, WARM), (0.7, COOL)] {
        let foot = at(along, 0.88, 0.8);
        p.stand("desk_lamp_arm_01", foot, PI);
        let bulb = foot + Vec3::new(0.0, 0.64, 0.24);
        p.lights.push(spot(
            bulb,
            bulb + Vec3::new(0.0, -0.64, 0.3),
            0.75,
            160.0,
            color,
        ));
    }
    // The small lights of a power strip.
    let strip = at(0.0, 1.05, 0.88);
    p.block(
        RUBBER,
        strip - Vec3::new(1.15, 0.03, 0.02),
        strip + Vec3::new(1.15, 0.03, 0.01),
    );
    for k in 0..5u32 {
        let color = [[0.2, 1.0, 0.3], [1.0, 0.15, 0.1], [0.3, 0.5, 1.0]];
        p.bulb(
            strip + Vec3::new(-1.0 + 0.5 * k as f32, 0.0, 0.016),
            0.005,
            0.4,
            color[(k + seed) as usize % 3],
        );
    }
    p.stand("metal_toolbox", at(-0.8, 0.34, 0.45), turn(6));
    p.stand("cardboard_box_01", at(0.5, 0.35, 0.45), turn(7));
    p.stand("metal_stool_02", at(0.3, 0.0, -0.35), turn(8));
}

/// A torch carried between the pillars of a dark hall, with weak candles and moonlit windows.
pub(super) fn torch() -> Place {
    let mut p = Place::new(
        [
            Texture::new("slab_tiles", 2.5, 0.6),
            Texture::new("medieval_blocks_03", 2.5, 1.0),
            Texture::new("castle_wall_slates", 3.0, 1.0),
            Texture::new("dark_wooden_planks", 1.6, 1.0),
        ],
        Camera::looking(
            "torch",
            Vec3::new(1.2, 1.7, 3.2),
            Vec3::new(-0.9, 1.4, -6.0),
            57.0,
        ),
    );
    p.room(
        Vec3::new(-6.0, 0.0, -26.0),
        Vec3::new(6.0, 6.0, 4.0),
        [false; 4],
        0.0,
    );
    // A runner down the middle.
    let runner = |half: f32, y| (Vec3::new(-half, 0.0, -24.0), Vec3::new(half, y, 3.0));
    for (cloth, (a, b)) in [(CLOTH + 2, runner(0.8, 0.008)), (CLOTH, runner(0.7, 0.012))] {
        p.block(cloth, a, b);
    }
    for k in 0..8u32 {
        let z = 1.0 - 3.4 * k as f32;
        p.block(
            WOOD,
            Vec3::new(-6.0, 5.7, z - 0.15),
            Vec3::new(6.0, 6.0, z + 0.15),
        );
        for side in [-1.0f32, 1.0] {
            let c = Vec3::new(side * 2.6, 0.0, z);
            pillar(&mut p, c);
            arch(&mut p, c, 3.4);
            let seed = 2 * k + u32::from(side > 0.0);
            hall_stock(&mut p, side, Vec3::new(c.x, 0.0, z - 1.7), seed);
            if seed % 3 == 0 {
                let shield = Vec3::new(c.x, 2.1, z + 0.36);
                p.stand("kite_shield", shield, 0.0);
            }
            if k % 2 == 0 {
                let at = Vec3::new(side * 5.98, 3.6, z - 1.7);
                let (across, up) = (Vec3::Z * side, Vec3::Y * 1.8);
                p.panel(at, across, up, 1.5, [0.55, 0.7, 1.0]);
                p.window(at, across, up, [3, 5]);
            } else {
                // A candle on a bracket.
                let at = Vec3::new(side * 5.75, 1.5, z);
                p.bar(STEEL, at, at.with_x(6.0 * side), 0.012);
                let (dish, rim) = (at - 0.02 * Vec3::Y, at - 0.002 * Vec3::Y);
                p.mesh.tube(STEEL, dish, rim, 0.03, 0.06, 16, 1);
                p.mesh.tube(STEEL, rim, at, 0.06, 0.0, 16, 1);
                p.candle(at, 0.14, 2.0);
            }
        }
    }
    p.put(
        "large_castle_door",
        Affine3::from_translation(Vec3::new(0.05, 0.04, -25.9))
            * Affine3::from_scale(Vec3::splat(1.5)),
    );
    // Toward the camera first, around, and away again.
    let stroll = Stroll {
        middle: Vec3::new(0.0, 0.0, -10.0),
        half: 8.0,
        radius: 0.9,
        start: 30.0,
        turn: 0.0,
    };
    const GRIP: Vec3 = Vec3::new(-0.34, 1.3, 0.36);
    p.people.push(Person {
        outfit: 2,
        stroll,
        hand: Some(GRIP),
    });
    let hold = Affine3::from_rotation_translation(Quat::from_rotation_x(0.2), GRIP);
    let mut stick = MeshBuilder::in_meters();
    let up = |y: f32| Vec3::Y * y;
    stick.tube(WOOD, up(-0.25), up(0.32), 0.014, 0.022, 12, 2);
    stick.tube(CLOTH + 2, up(0.26), up(0.3), 0.024, 0.04, 14, 1);
    stick.tube(CLOTH + 2, up(0.3), up(0.4), 0.04, 0.036, 14, 1);
    stick.tube(CLOTH + 2, up(0.4), up(0.42), 0.036, 0.0, 14, 1);
    p.movers.push(Mover {
        shape: Shape::Built(stick),
        at: Box::new(move |t| stroll.place(t) * hold),
    });
    let top = move |t| (stroll.place(t) * hold).transform_point3(0.38 * Vec3::Y);
    let flicker = |t: f32| 1.0 + 0.12 * (31.0 * t).sin() + 0.08 * (47.0 * t).sin();
    let mut fire = Glow::default();
    fire.flame(Vec3::ZERO, 0.26);
    p.movers.push(Mover {
        shape: Shape::Glow(fire),
        at: Box::new(move |t| {
            // It licks upward and trails behind.
            let lean = Quat::from_rotation_arc(Vec3::Y, {
                let back = -0.25 * stroll.place(t).transform_vector3(Vec3::Z);
                (Vec3::Y + back + 0.08 * (13.0 * t).sin() * Vec3::X).normalize()
            });
            let size = Vec3::new(1.0, flicker(t).powi(2), 1.0);
            Affine3::from_scale_rotation_translation(size, lean, top(t))
        }),
    });
    p.moving = vec![Box::new(move |t| {
        let at = top(t) + 0.12 * Vec3::Y;
        bulb(at, 0.05, 140.0 * flicker(t), FLAME)
    })];
    p
}

/// A round pillar from the floor up to 6 m, with a foot and a head.
fn pillar(p: &mut Place, c: Vec3) {
    let ring = |p: &mut Place, y: [f32; 2], r: [f32; 2]| {
        let [a, b] = y.map(|y| c.with_y(y));
        p.mesh.tube(WALL, a, b, r[0], r[1], 32, 2);
    };
    let half = |r: f32| Vec3::new(r, 0.0, r);
    p.block(WALL, c - half(0.5), c + half(0.5) + 0.3 * Vec3::Y);
    ring(p, [0.3, 0.42], [0.46, 0.34]);
    ring(p, [0.42, 3.3], [0.32, 0.3]);
    ring(p, [3.3, 3.36], [0.36, 0.36]);
    ring(p, [3.36, 3.6], [0.32, 0.46]);
    p.block(
        WALL,
        (c - half(0.48)).with_y(3.6),
        (c + half(0.48)).with_y(3.75),
    );
}

/// The wall on an arch from the pillar at `c` to the next one, `span` further along -z.
fn arch(p: &mut Place, c: Vec3, span: f32) {
    const STEPS: u8 = 16;
    let radius = 0.5 * span - 0.4;
    // Where its curve is at `k`, and the foot of that point of the wall.
    let at = |k: u8, x: f32| {
        let a = PI * f32::from(k) / f32::from(STEPS);
        let along = 0.5 * span - radius * a.cos();
        Vec3::new(c.x + x, 3.75 + radius * a.sin(), c.z - along)
    };
    for k in 0..STEPS {
        let side = |p: &mut Place, x: f32| {
            let (a, b) = (at(k, x), at(k + 1, x));
            let corners = if x > 0.0 {
                [a, b, b.with_y(6.0), a.with_y(6.0)]
            } else {
                [b, a, a.with_y(6.0), b.with_y(6.0)]
            };
            p.mesh.quad(PLASTER, corners, 1);
        };
        side(p, 0.3);
        side(p, -0.3);
        let under = [at(k, 0.3), at(k, -0.3), at(k + 1, -0.3), at(k + 1, 0.3)];
        p.mesh.quad(WALL, under, 1);
    }
    let above = |z: f32| Vec3::new(c.x, 3.75, c.z - z);
    let half = Vec3::new(0.3, 0.0, 0.4);
    p.block(PLASTER, above(0.0) - half, (above(0.0) + half).with_y(6.0));
}

/// What stands between two pillars, around `at`.
fn hall_stock(p: &mut Place, side: f32, at: Vec3, seed: u32) {
    let facing = -side * FRAC_PI_2;
    match seed % 4 {
        0 => {
            for (x, z) in [(0.0, -0.4), (0.15, 0.4)] {
                p.stand("wine_barrel_01", at + Vec3::new(side * x, 0.0, z), 3.0 * z);
            }
        }
        1 => p.stand("treasure_chest", at, facing),
        2 => {
            // A bust on a block of stone.
            let half = Vec3::new(0.24, 0.0, 0.24);
            p.block(WALL, at - half, at + half + 0.9 * Vec3::Y);
            let rim = Vec3::new(0.28, 0.0, 0.28);
            p.block(WALL, at - rim + 0.9 * Vec3::Y, at + rim + Vec3::Y);
            let model = if seed % 8 == 2 {
                "marble_bust_01"
            } else {
                "bull_head"
            };
            p.stand(model, at + Vec3::Y, facing + 0.5 * side);
        }
        _ => {
            p.block(
                WOOD,
                at + Vec3::new(-0.25, 0.4, -0.8),
                at + Vec3::new(0.25, 0.45, 0.8),
            );
            for z in [-0.6, 0.55] {
                p.block(
                    WOOD,
                    at + Vec3::new(-0.2, 0.0, z),
                    at + Vec3::new(0.2, 0.4, z + 0.05),
                );
            }
            p.stand("brass_vase_02", at + 0.45 * Vec3::Y, facing);
            p.stand("brass_pot_01", at + Vec3::new(0.0, 0.45, 0.45), facing);
        }
    }
}
