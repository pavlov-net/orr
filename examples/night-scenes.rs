//! Four places at night that are hard to pick lights for: a market with some 260 lamps, a dim room
//! whose door opens onto a bright hall, a workshop with large lights and small spots over metal, and
//! a torch carried through a dark hall. Something moves in each, and in all but the dim room some
//! lights move or flicker too.
//!
//! `night-scenes [--view market|door|workshop|torch] [--extent WxH] [--frames N] [--headless]
//! [--out file.png]`. Headless runs render 480 x 270 for 90 frames unless told otherwise and write
//! the last frame as a PNG.
//!
//! In a windowed run WASD moves, Q and E sink and rise, shift moves faster and dragging with the
//! right mouse button looks around.

use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::lighting::{SceneLightingSettings, ViewLighting};
use orr::math::{Affine3, DVec3, Quat, Vec3};
use orr::output::{DisplayRequest, ScreenshotRequest, ViewOutput};
use orr::pack::material::Material;
use orr::pack::{AssetId, Target};
use orr::scene::{
    DirectionalLight, DiscProfile, FrameTime, GroupKind, GroupWriter, InstanceFlags, InstancesDesc,
    Lens, Light, LightId, PackSource, Projection, RendererDesc, SceneDesc, Shaping, TextureFilter,
    TransformGroupDesc,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, MeshSettings, Source};
use orr_examples::fly::Camera;
use orr_examples::mesh::MeshBuilder;
use orr_examples::window::Window;
use orr_examples::{
    Capture, Options, Workers, assert_clean, device, enable_reconstruction, fixed_time, mount_at,
    rec2020,
};

const HEADLESS_EXTENT: [u32; 2] = [480, 270];
const HEADLESS_FRAMES: u64 = 90;
/// The frame id the first rendered frame follows, so headless runs repeat exactly.
const FIRST_FRAME: u64 = 60;
/// m/s the keys move at.
const WALK_SPEED: f32 = 2.0;

/// Material sections of every place's mesh.
const FLOOR: usize = 0;
const WALL: usize = 1;
const WOOD: usize = 2;
const STEEL: usize = 3;
const BRASS: usize = 4;
const CLOTH: usize = 5;
const SIGN: usize = 8;

/// Something that moves, by the time in s.
struct Mover {
    mesh: MeshBuilder,
    at: Box<dyn Fn(f32) -> Affine3>,
}

struct Place {
    mesh: MeshBuilder,
    floor_roughness: f32,
    lights: Vec<Light>,
    movers: Vec<Mover>,
    /// Lights that move or flicker, by the time in s.
    moving: Vec<Box<dyn Fn(f32) -> Light>>,
    eye: Camera,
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

/// A light of `size` around `center` that shines along `edge_x` cross `edge_y`.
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

/// Somebody who stands at the origin.
fn person() -> MeshBuilder {
    let mut m = MeshBuilder::default();
    m.cuboid(
        CLOTH,
        Vec3::new(-0.2, 0.75, -0.13),
        Vec3::new(0.2, 1.45, 0.13),
        2,
    );
    m.cuboid(
        CLOTH + 1,
        Vec3::new(-0.18, 0.0, -0.1),
        Vec3::new(-0.02, 0.8, 0.1),
        2,
    );
    m.cuboid(
        CLOTH + 1,
        Vec3::new(0.02, 0.0, -0.1),
        Vec3::new(0.18, 0.8, 0.1),
        2,
    );
    m.sphere(WOOD, Vec3::new(0.0, 1.62, 0.0), 0.12, 24);
    m
}

/// A lane between two rows of stalls. Each has three bulbs under its awning, and strings of small
/// colored bulbs hang across. Shop signs and lit windows above, and people who walk by.
fn market() -> Place {
    let mut m = MeshBuilder::default();
    let mut lights = Vec::new();
    m.cuboid(
        FLOOR,
        Vec3::new(-12.0, -0.2, -46.0),
        Vec3::new(12.0, 0.0, 8.0),
        16,
    );
    for side in [-1.0f32, 1.0] {
        let x = |a: f32, b: f32| ((side * a).min(side * b), (side * a).max(side * b));
        let (from, to) = x(4.4, 9.0);
        for house in 0..5u32 {
            let z = 6.0 - house as f32 * 10.0;
            let seed = house + 10 * u32::from(side > 0.0);
            let h = 6.5 + 4.0 * chance(seed);
            m.cuboid(WALL, Vec3::new(from, 0.0, z - 9.6), Vec3::new(to, h, z), 4);
            for w in 0..3u32 {
                let at = Vec3::new(side * 4.38, 4.6, z - 1.8 - 3.0 * w as f32);
                if chance(seed * 7 + w) < 0.6 {
                    lights.push(panel(
                        at,
                        Vec3::Z * 1.1 * side,
                        Vec3::Y * 1.2,
                        60.0,
                        if w == 1 { COOL } else { WARM },
                    ));
                }
            }
            // A sign over the awnings that sticks out into the lane.
            let (a, b) = x(3.0, 4.3);
            let at = z - 4.8 - 2.0 * chance(seed + 90);
            m.cuboid(
                SIGN + seed as usize % 4,
                Vec3::new(a, 3.3, at - 0.05),
                Vec3::new(b, 3.8, at + 0.05),
                1,
            );
        }
        for stall in 0..18u32 {
            let z = 4.0 - stall as f32 * 2.4;
            let seed = stall + 100 * u32::from(side > 0.0) + 300;
            let (a, b) = x(2.2, 3.0);
            m.cuboid(WOOD, Vec3::new(a, 0.0, z - 1.9), Vec3::new(b, 0.85, z), 2);
            // The awning and its valance, which hides the bulbs from most of the lane.
            let (a, b) = x(1.9, 4.2);
            let cloth = CLOTH + seed as usize % 3;
            m.cuboid(
                cloth,
                Vec3::new(a, 2.3, z - 2.0),
                Vec3::new(b, 2.33, z + 0.1),
                2,
            );
            let (a, b) = x(1.9, 1.92);
            m.cuboid(
                cloth,
                Vec3::new(a, 2.1, z - 2.0),
                Vec3::new(b, 2.33, z + 0.1),
                2,
            );
            // Between stalls.
            let (a, b) = x(2.6, 4.2);
            m.cuboid(
                cloth,
                Vec3::new(a, 0.0, z - 2.02),
                Vec3::new(b, 2.3, z - 2.0),
                2,
            );
            for p in [z + 0.08, z - 1.95] {
                let (a, b) = x(1.95, 1.99);
                m.cuboid(
                    STEEL,
                    Vec3::new(a, 0.0, p - 0.02),
                    Vec3::new(b, 2.3, p + 0.02),
                    1,
                );
            }
            for good in 0..8u32 {
                let r = 0.06 + 0.07 * chance(seed * 11 + good);
                let p = Vec3::new(
                    side * (2.35 + 0.5 * chance(seed * 13 + good)),
                    0.85 + r,
                    z - 0.2 - 1.5 * chance(seed * 17 + good),
                );
                let section = [BRASS, CLOTH, STEEL, CLOTH + 2][good as usize % 4];
                m.sphere(section, p, r, 16);
            }
            for k in 0..3u32 {
                let r = chance(seed * 3 + k);
                lights.push(bulb(
                    Vec3::new(side * 2.5, 1.95 + 0.1 * r, z - 0.3 - 0.65 * k as f32),
                    0.03,
                    25.0 + 50.0 * r,
                    if seed % 5 == 0 { COOL } else { WARM },
                ));
            }
        }
    }
    for string in 0..12u32 {
        let z = 2.0 - 3.5 * string as f32;
        for k in 0..10u32 {
            let u = (k as f32 + 0.5) / 10.0 * 2.0 - 1.0;
            let color = [WARM, [1.0, 0.25, 0.2], [0.3, 1.0, 0.35], [0.3, 0.45, 1.0]];
            lights.push(bulb(
                Vec3::new(3.6 * u, 3.0 + 0.5 * u * u, z),
                0.02,
                6.0,
                color[(k + string) as usize % 4],
            ));
        }
    }
    // Where passer-by `k` is, who walks one way for 4 s and then back.
    let stroll = |k: u32| {
        let ahead = if k.is_multiple_of(2) { -1.0 } else { 1.0 };
        let from = Vec3::new(-1.3 + 2.6 * chance(k + 500), 0.0, -1.5 - 2.6 * k as f32);
        let speed = 1.0 + 0.4 * chance(k);
        move |t: f32| from + Vec3::Z * ahead * speed * to_and_fro(t, 4.0)
    };
    let movers = (0..9).map(|k| {
        let at = stroll(k);
        Mover {
            mesh: person(),
            at: Box::new(move |t| Affine3::from_translation(at(t))),
        }
    });
    let holder = stroll(2);
    Place {
        mesh: m,
        // Wet.
        floor_roughness: 0.25,
        lights,
        movers: movers.collect(),
        // A bulb with a loose contact, and one that somebody holds.
        moving: vec![
            Box::new(|t| {
                let on = if (t * 9.0).sin() > -0.3 { 1.0 } else { 0.1 };
                bulb(Vec3::new(-1.4, 2.6, -3.0), 0.03, 120.0 * on, COOL)
            }),
            Box::new(move |t| {
                let hand = holder(t) + Vec3::new(0.3, 1.1, 0.2);
                bulb(hand, 0.02, 15.0, COOL)
            }),
        ],
        eye: Camera::looking(
            "market",
            Vec3::new(0.5, 1.65, 3.0),
            Vec3::new(-0.4, 1.5, -8.0),
            57.0,
        ),
    }
}

/// Adds a room's floor, ceiling and walls around the inside `min`..`max`, but for the walls named in
/// `open` (-x, +x, -z, +z).
fn room(m: &mut MeshBuilder, min: Vec3, max: Vec3, open: [bool; 4]) {
    let t = 0.1;
    let (a, b) = (min - Vec3::splat(t), max + Vec3::splat(t));
    m.cuboid(FLOOR, a, Vec3::new(b.x, min.y, b.z), 4);
    m.cuboid(WALL, Vec3::new(a.x, max.y, a.z), b, 4);
    let walls = [
        (Vec3::new(a.x, min.y, a.z), Vec3::new(min.x, max.y, b.z)),
        (Vec3::new(max.x, min.y, a.z), Vec3::new(b.x, max.y, b.z)),
        (Vec3::new(a.x, min.y, a.z), Vec3::new(b.x, max.y, min.z)),
        (Vec3::new(a.x, min.y, max.z), Vec3::new(b.x, max.y, b.z)),
    ];
    for ((min, max), open) in walls.into_iter().zip(open) {
        if !open {
            m.cuboid(WALL, min, max, 4);
        }
    }
}

/// A dim room with candles and a screen. Its door opens onto a bright hall, and rooms as bright, all
/// closed, lie around it.
fn door() -> Place {
    let mut m = MeshBuilder::default();
    let mut lights = Vec::new();
    room(
        &mut m,
        Vec3::new(-3.0, 0.0, 0.0),
        Vec3::new(3.0, 2.8, 5.0),
        [false, false, true, false],
    );
    // The hall behind.
    room(
        &mut m,
        Vec3::new(-5.0, 0.0, -6.0),
        Vec3::new(5.0, 2.8, -0.1),
        [false, false, false, true],
    );
    // The wall between, with the doorway.
    let wall = |m: &mut MeshBuilder, a: [f32; 2], b: [f32; 2]| {
        m.cuboid(
            WALL,
            Vec3::new(a[0], a[1], -0.1),
            Vec3::new(b[0], b[1], 0.0),
            4,
        );
    };
    wall(&mut m, [-5.1, 0.0], [0.3, 2.8]);
    wall(&mut m, [1.3, 0.0], [5.1, 2.8]);
    wall(&mut m, [0.3, 2.1], [1.3, 2.8]);
    for x in [-3.2, 0.0, 3.2] {
        let at = Vec3::new(x, 2.78, -3.0);
        lights.push(panel(at, Vec3::X * 1.2, Vec3::Z * 0.6, 6000.0, COOL));
    }
    lights.push(spot(
        Vec3::new(0.8, 2.7, -4.8),
        Vec3::new(0.8, 1.0, 0.0),
        0.5,
        2500.0,
        WARM,
    ));
    // Closed rooms upstairs and to the sides, lit as brightly.
    for k in 0..6u32 {
        let at = Vec3::new(
            -12.0 + 8.0 * (k % 3) as f32,
            3.2 * (k / 3 * 2 + 1) as f32,
            -2.0,
        );
        let at = if k < 3 { at } else { at + Vec3::Z * 9.0 };
        room(&mut m, at, at + Vec3::new(6.0, 2.8, 6.0), [false; 4]);
        for x in [1.5, 4.5] {
            let at = at + Vec3::new(x, 2.75, 3.0);
            lights.push(panel(at, Vec3::X * 1.2, Vec3::Z * 0.6, 5000.0, COOL));
        }
    }
    // The dim room: a table, a shelf, a chest and a screen.
    m.cuboid(
        WOOD,
        Vec3::new(-1.6, 0.7, 1.4),
        Vec3::new(0.0, 0.75, 2.4),
        2,
    );
    for (x, z) in [(-1.55, 1.45), (-0.1, 1.45), (-1.55, 2.3), (-0.1, 2.3)] {
        m.cuboid(
            WOOD,
            Vec3::new(x, 0.0, z),
            Vec3::new(x + 0.05, 0.7, z + 0.05),
            1,
        );
    }
    for y in [0.5, 1.1, 1.7] {
        m.cuboid(
            WOOD,
            Vec3::new(-2.98, y, 0.4),
            Vec3::new(-2.6, y + 0.04, 2.6),
            2,
        );
    }
    m.cuboid(
        CLOTH,
        Vec3::new(1.7, 0.0, 1.6),
        Vec3::new(2.9, 0.45, 3.6),
        2,
    );
    m.cuboid(
        CLOTH,
        Vec3::new(2.6, 0.45, 1.6),
        Vec3::new(2.9, 0.95, 3.6),
        2,
    );
    for k in 0..9u32 {
        let p = Vec3::new(
            -2.8,
            [0.62, 1.22, 1.82][k as usize % 3],
            0.6 + 0.62 * (k / 3) as f32,
        );
        m.sphere([BRASS, STEEL, CLOTH + 1][k as usize % 3], p, 0.08, 20);
    }
    m.sphere(STEEL, Vec3::new(-0.5, 0.87, 1.7), 0.12, 32);
    let candles = [
        Vec3::new(-1.2, 0.95, 1.8),
        Vec3::new(-0.8, 0.9, 2.1),
        Vec3::new(-0.25, 0.92, 2.0),
        Vec3::new(-2.75, 1.3, 1.0),
        Vec3::new(-2.75, 1.3, 2.2),
        Vec3::new(-2.75, 0.7, 1.5),
        Vec3::new(2.7, 1.2, 0.3),
        Vec3::new(1.9, 1.2, 0.2),
    ];
    for at in candles {
        lights.push(bulb(at, 0.012, 1.5, FLAME));
    }
    lights.push(panel(
        Vec3::new(-1.4, 1.5, 0.02),
        Vec3::X * 1.1,
        Vec3::Y * 0.62,
        90.0,
        [0.4, 0.6, 1.0],
    ));
    let mut leaf = MeshBuilder::default();
    leaf.cuboid(
        WOOD,
        Vec3::new(0.0, 0.0, -0.05),
        Vec3::new(1.0, 2.1, 0.0),
        2,
    );
    leaf.sphere(BRASS, Vec3::new(0.92, 1.0, 0.04), 0.035, 16);
    Place {
        mesh: m,
        floor_roughness: 0.35,
        lights,
        movers: vec![Mover {
            mesh: leaf,
            at: Box::new(|t| {
                // It stays shut for a while, and open too.
                let turn = (1.4 * (to_and_fro(t, 2.5) - 0.25)).clamp(0.0, 1.6);
                Affine3::from_rotation_translation(
                    Quat::from_rotation_y(turn),
                    Vec3::new(0.3, 0.0, 0.0),
                )
            }),
        }],
        moving: Vec::new(),
        eye: Camera::looking(
            "door",
            Vec3::new(-1.2, 1.6, 4.7),
            Vec3::new(0.0, 1.0, 0.8),
            66.0,
        ),
    }
}

/// A workshop: a window at dusk and ceiling panels, small lamps and tiny lights over benches,
/// machines, pipes and tools of metal.
fn workshop() -> Place {
    let mut m = MeshBuilder::default();
    let mut lights = Vec::new();
    room(
        &mut m,
        Vec3::new(-6.0, 0.0, -9.0),
        Vec3::new(6.0, 3.6, 3.0),
        [false; 4],
    );
    // The window, and panels of which half are off.
    lights.push(panel(
        Vec3::new(5.98, 1.9, -4.0),
        Vec3::NEG_Z * 4.0,
        Vec3::Y * 1.6,
        45.0,
        [0.45, 0.6, 1.0],
    ));
    for k in 0..6u32 {
        if k % 2 == 0 {
            let at = Vec3::new(
                -3.0 + 3.0 * (k / 2) as f32,
                3.55,
                -2.0 - 4.0 * (k % 4 / 2) as f32,
            );
            lights.push(panel(at, Vec3::X * 1.2, Vec3::Z * 0.3, 700.0, COOL));
        }
    }
    for row in 0..3u32 {
        let z = -0.6 - 3.0 * row as f32;
        for side in [-1.0f32, 1.0] {
            let c = side * 2.4;
            m.cuboid(
                STEEL,
                Vec3::new(c - 1.4, 0.82, z - 0.9),
                Vec3::new(c + 1.4, 0.88, z),
                2,
            );
            m.cuboid(
                WOOD,
                Vec3::new(c - 1.3, 0.0, z - 0.8),
                Vec3::new(c + 1.3, 0.8, z - 0.1),
                2,
            );
            // A board behind the bench, which hides its lamps from the next one.
            m.cuboid(
                WALL,
                Vec3::new(c - 1.4, 0.88, z - 0.95),
                Vec3::new(c + 1.4, 1.9, z - 0.9),
                2,
            );
            let seed = row * 2 + u32::from(side > 0.0) + 700;
            for k in 0..7u32 {
                let r = 0.05 + 0.08 * chance(seed * 5 + k);
                let x = c - 1.2 + 0.38 * k as f32;
                let back = z - 0.15 - 0.55 * chance(seed * 9 + k);
                if k % 3 == 0 {
                    m.sphere(BRASS, Vec3::new(x, 0.88 + r, back), r, 32);
                } else {
                    let half = Vec3::new(r, 0.0, r);
                    let at = Vec3::new(x, 0.88, back);
                    m.cuboid(STEEL, at - half, at + half + Vec3::Y * 3.0 * r, 2);
                }
                m.tube(
                    if k % 2 == 0 { STEEL } else { BRASS },
                    Vec3::new(x, 1.15, z - 0.88),
                    Vec3::new(x + 0.03, 1.7, z - 0.87),
                    0.018,
                    0.012,
                    10,
                    2,
                );
            }
            // Two lamps on arms, and the small lights of the machines.
            for k in [-0.7f32, 0.6] {
                let at = Vec3::new(c + k, 1.45, z - 0.35);
                let to = Vec3::new(c + k + 0.15, 0.88, z - 0.45);
                lights.push(spot(at, to, 0.75, 160.0, if k < 0.0 { WARM } else { COOL }));
            }
            for k in 0..5u32 {
                let color = [[0.2, 1.0, 0.3], [1.0, 0.15, 0.1], [0.3, 0.5, 1.0]];
                lights.push(bulb(
                    Vec3::new(c - 1.1 + 0.5 * k as f32, 1.05, z - 0.86),
                    0.004,
                    0.4,
                    color[(k + seed) as usize % 3],
                ));
            }
        }
    }
    // Pipes along the wall and a lathe.
    for k in 0..4u32 {
        let y = 2.3 + 0.25 * k as f32;
        m.cuboid(
            STEEL,
            Vec3::new(-5.9, y, -8.9),
            Vec3::new(-5.8, y + 0.1, 2.9),
            8,
        );
    }
    m.cuboid(
        STEEL,
        Vec3::new(-0.35, 0.0, -2.6),
        Vec3::new(0.35, 1.1, -1.2),
        4,
    );
    m.sphere(STEEL, Vec3::new(0.0, 1.35, -1.9), 0.25, 48);
    let mut lamp = MeshBuilder::default();
    lamp.cuboid(BRASS, Vec3::splat(-0.05), Vec3::splat(0.05), 1);
    Place {
        mesh: m,
        floor_roughness: 0.4,
        lights,
        movers: vec![
            Mover {
                mesh: person(),
                // Down the aisle and back.
                at: Box::new(|t| {
                    let z = -3.2 - 1.2 * to_and_fro(t, 4.0);
                    Affine3::from_translation(Vec3::new(-0.5, 0.0, z))
                }),
            },
            Mover {
                mesh: lamp,
                at: Box::new(|t| Affine3::from_translation(swinging(t) + Vec3::Y * 0.12)),
            },
        ],
        // A lamp that swings on its cable.
        moving: vec![Box::new(|t| bulb(swinging(t), 0.04, 90.0, WARM))],
        eye: Camera::looking(
            "workshop",
            Vec3::new(0.3, 1.65, 1.9),
            Vec3::new(-0.5, 0.9, -2.0),
            63.0,
        ),
    }
}

/// Where the workshop's hanging lamp is.
fn swinging(t: f32) -> Vec3 {
    let a = 0.35 * (2.6 * t).sin();
    Vec3::new(1.4 * a.sin(), 3.55 - 1.4 * a.cos(), -0.9)
}

/// A torch carried between the pillars of a dark hall, with weak candles and moonlit windows.
fn torch() -> Place {
    let mut m = MeshBuilder::default();
    let mut lights = Vec::new();
    room(
        &mut m,
        Vec3::new(-6.0, 0.0, -26.0),
        Vec3::new(6.0, 6.0, 4.0),
        [false; 4],
    );
    for k in 0..8u32 {
        let z = 1.0 - 3.4 * k as f32;
        for side in [-1.0f32, 1.0] {
            let c = Vec3::new(side * 2.6, 0.0, z);
            let half = Vec3::new(0.35, 0.0, 0.35);
            m.cuboid(WALL, c - half, c + half + Vec3::Y * 6.0, 4);
            let foot = Vec3::new(0.5, 0.0, 0.5);
            m.cuboid(WALL, c - foot, c + foot + Vec3::Y * 0.4, 2);
            m.cuboid(
                WOOD,
                Vec3::new(c.x - 0.6, 0.0, z - 2.2),
                Vec3::new(c.x + 0.6, 0.45, z - 1.4),
                2,
            );
            if k % 2 == 0 {
                lights.push(panel(
                    Vec3::new(side * 5.98, 4.2, z - 1.7),
                    Vec3::Z * side,
                    Vec3::Y * 1.8,
                    1.5,
                    [0.55, 0.7, 1.0],
                ));
            } else {
                lights.push(bulb(Vec3::new(side * 5.7, 1.6, z), 0.012, 2.0, FLAME));
            }
            m.sphere(BRASS, Vec3::new(c.x, 0.6, z - 1.8), 0.15, 24);
        }
    }
    let carried = |t: f32| {
        let z = -3.0 - 1.5 * to_and_fro(t, 14.0);
        Vec3::new(-0.9 + 0.05 * (6.0 * t).sin(), 1.75, z)
    };
    Place {
        mesh: m,
        floor_roughness: 0.3,
        lights,
        movers: vec![Mover {
            mesh: person(),
            at: Box::new(move |t| {
                Affine3::from_translation((carried(t) + Vec3::new(-0.4, 0.0, 0.1)).with_y(0.0))
            }),
        }],
        moving: vec![Box::new(move |t| {
            let flicker = 1.0 + 0.12 * (31.0 * t).sin() + 0.08 * (47.0 * t).sin();
            bulb(carried(t), 0.05, 140.0 * flicker, FLAME)
        })],
        eye: Camera::looking(
            "torch",
            Vec3::new(1.2, 1.7, 3.2),
            Vec3::new(-0.9, 1.4, -6.0),
            57.0,
        ),
    }
}

fn materials(floor_roughness: f32) -> Vec<Material> {
    let rough = |color: [f32; 3], specular_roughness: f32| Material {
        base_color: rec2020(color).to_array(),
        specular_roughness,
        ..Material::default()
    };
    let metal = |color: [f32; 3], specular_roughness: f32| Material {
        base_color: rec2020(color).to_array(),
        metalness: 1.0,
        specular_roughness,
        ..Material::default()
    };
    let sign = |color: [f32; 3]| Material {
        base_color: [0.05; 3],
        emission_color: rec2020(color).to_array(),
        emission_luminance: 250.0,
        ..Material::default()
    };
    vec![
        rough([0.28, 0.27, 0.26], floor_roughness),
        rough([0.6, 0.56, 0.5], 0.8),
        rough([0.36, 0.2, 0.1], 0.5),
        metal([0.6, 0.6, 0.62], 0.2),
        metal([0.85, 0.62, 0.3], 0.12),
        rough([0.6, 0.12, 0.1], 0.9),
        rough([0.12, 0.2, 0.45], 0.9),
        rough([0.75, 0.7, 0.6], 0.9),
        sign([1.0, 0.2, 0.3]),
        sign([0.2, 0.6, 1.0]),
        sign([0.3, 1.0, 0.4]),
        sign([1.0, 0.7, 0.1]),
    ]
}

fn cook(meshes: Vec<MeshBuilder>, floor_roughness: f32) -> Arc<[u8]> {
    let assets = meshes.into_iter().enumerate().map(|(i, mut mesh)| {
        // Every mesh has every section, so that all take the same materials.
        for section in 0..materials(0.5).len() {
            let far = Vec3::new(0.0, -50.0, 0.0);
            mesh.cuboid(section, far, far + Vec3::splat(0.01), 1);
        }
        AssetSpec {
            name: format!("mesh-{i}"),
            source: Source::Mesh {
                mesh: mesh.finish(),
                materials: materials(floor_roughness),
                settings: MeshSettings::default(),
            },
        }
    });
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, assets.collect())],
    };
    orr_cook::cook(&manifest, &Default::default())
        .expect("cook")
        .memory
        .remove(0)
}

fn main() {
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        let path = options.out_path("night-scenes");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    assert_clean();
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
pub(crate) fn run(options: &Options) -> Option<Capture> {
    let gpu = device();
    let mut place = match options.value("--view").unwrap_or("market") {
        "market" => market(),
        "door" => door(),
        "workshop" => workshop(),
        "torch" => torch(),
        name => panic!("--view {name}: expected market, door, workshop or torch"),
    };
    let mut window = (!options.headless).then(|| Window::new("orr night-scenes", 1920, 1080));
    let desc = RendererDesc::default();
    let mut display = window
        .as_ref()
        .map(|w| w.open_display(gpu, &DisplayRequest::default(), desc.frames_in_flight));
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    if !options.headless {
        enable_reconstruction(&mut renderer);
    }
    let _workers = Workers::machine(renderer.loading());
    let mut meshes = vec![std::mem::take(&mut place.mesh)];
    meshes.extend(place.movers.iter_mut().map(|m| std::mem::take(&mut m.mesh)));
    let count = meshes.len() as u32;
    let pack = PackSource::Memory(cook(meshes, place.floor_roughness));
    let (mount, mut frame) = mount_at(&mut renderer, pack, FIRST_FRAME);
    let scene = renderer
        .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);

    let places = |t: f32| {
        let moved = place.movers.iter().map(move |m| (m.at)(t));
        std::iter::once(Affine3::IDENTITY).chain(moved)
    };
    let models: Vec<_> = (0..count)
        .map(|i| {
            let id = AssetId::from_name(&format!("mesh-{i}"));
            renderer.model(mount, id).expect("a model")
        })
        .collect();
    frame += 1;
    let listed = [scene];
    let f = renderer
        .begin_frame(FrameDesc {
            time: fixed_time(frame),
            scenes: &listed,
            display: None,
        })
        .expect("begin frame");
    let mut w = f.scene(scene).expect("scene writer");
    let group = w
        .create_transform_group(&TransformGroupDesc {
            count,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        })
        .expect("transform group");
    let out = w.transforms(group, 0, count).expect("transforms");
    for (to, at) in out.iter_mut().zip(places(0.0)) {
        *to = at.into();
    }
    for (first, model) in (0..).zip(models) {
        w.add_instances(&InstancesDesc {
            model,
            copies: 1,
            transforms: group,
            first,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 1000.0,
            animation_range: 0.0,
            user_tag: 0,
        })
        .expect("instances");
    }
    // The moon, which reaches only the market.
    w.add_light(&Light::Directional(DirectionalLight {
        direction_to_light: Vec3::new(0.3, 0.6, 0.5).normalize(),
        illuminance: rec2020([0.2, 0.22, 0.28]),
        angular_radius: 0.0045,
        disc: DiscProfile::Uniform,
    }))
    .expect("the moon");
    for light in &place.lights {
        w.add_light(light).expect("a light");
    }
    let moving: Vec<LightId> = (place.moving.iter())
        .map(|light| w.add_light(&light(0.0)).expect("a light"))
        .collect();
    drop(w);
    f.end().expect("end frame");
    log::info!("{} lights", place.lights.len() + moving.len());

    let headless_target = options.headless.then(|| {
        let usage = TextureUsage::STORAGE | TextureUsage::SAMPLED;
        let [w, h] = options.extent(HEADLESS_EXTENT);
        gpu.create_texture(
            &TextureDesc::d2(Format::Rgba8Unorm, w, h, usage),
            TextureMemory::Dedicated,
            "night-scenes target",
        )
        .expect("headless target")
    });
    let mut eye = place.eye;
    let capture = options.headless || options.out.is_some();
    let frames = options
        .frames
        .or_else(|| options.headless.then_some(HEADLESS_FRAMES));
    let started = Instant::now();
    let mut previous = 0.0;
    let mut last: Option<(u64, TimelinePoint)> = None;
    for i in 0.. {
        if frames.is_some_and(|n| i >= n) {
            break;
        }
        if let Some(w) = window.as_mut()
            && !w.pump_showing_paths(&renderer)
        {
            break;
        }
        let final_frame = frames.is_some_and(|n| i + 1 == n);
        // Headless runs step a fixed clock, so they repeat exactly.
        let t = if options.headless {
            fixed_time(i + 1).absolute
        } else {
            started.elapsed().as_secs_f64()
        };
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta: (t - previous) as f32,
        };
        previous = t;
        if let Some(w) = window.as_mut() {
            eye.fly(w, WALK_SPEED, time.delta);
        }

        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        let mut w = f.scene(scene).expect("scene writer");
        let out = w.transforms(group, 0, count).expect("transforms");
        for (to, at) in out.iter_mut().zip(places(t as f32)) {
            *to = at.into();
        }
        for (&id, light) in moving.iter().zip(&place.moving) {
            w.set_light(id, &light(t as f32)).expect("a light");
        }
        drop(w);
        let id = f.id();
        let target = match (&headless_target, f.display()) {
            (Some(t), _) => ViewTarget::Texture(t),
            (None, Some(_)) => ViewTarget::Display,
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        f.render_view(
            &LitView {
                scene,
                history,
                position: eye.position,
                rotation: eye.rotation(),
                projection: Projection {
                    fov_y: eye.fov_y,
                    near: 0.05,
                },
                lens: Lens::default(),
                camera_cut: false,
                not_rendering_scene: false,
                screenshot: (capture && final_frame)
                    .then_some(ScreenshotRequest::Display { include_ui: false }),
                texture_filter: TextureFilter::Hardware,
                target,
            },
            &ViewLighting::default(),
            &ViewOutput::default(),
            &mut ViewHooks::default(),
        )
        .expect("render view");
        last = Some((id, f.end().expect("end frame")));
    }

    if let Some(d) = display.as_ref() {
        d.wait_idle();
    }
    if let Some((_, point)) = last {
        gpu.queue(QueueKind::Render)
            .expect("render queue")
            .wait(point, Duration::from_secs(10))
            .expect("wait");
    }
    let captured = last
        .filter(|_| capture)
        .and_then(|(id, _)| renderer.screenshots(history, id).pop())
        .map(|shot| Capture::from_screenshot(&shot));
    drop(headless_target);
    drop(display);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}
