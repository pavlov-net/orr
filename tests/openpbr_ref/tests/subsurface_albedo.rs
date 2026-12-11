//! Regenerates orr_lighting's `src/subsurface_albedo_table.rs`: the single-scattering albedo of a
//! subsurface medium whose walk, entered through the material's own surface from straight above,
//! carries `subsurface_color` back out of a semi-infinite slab, as OpenPBR defines the color. It
//! is stored as van de Hulst's `s = sqrt((1 - albedo) / (1 - g albedo))`, nearly linear in the
//! color, by IOR, specular roughness, anisotropy and color, color fastest.
//!
//! The walk enters along the transmission of adobe's BSDF from the normal, weighted by it, steps
//! by Henyey-Greenstein and leaves at the first crossing of the surface, as orr's walk does: its
//! boundary is index-matched and its exit Lambert. Walks from a fixed set of entry cosines count
//! the scatters before they leave; the BSDF's entries spread over those cosines give, for any
//! albedo `a`, the mean of `a^n` over the walks, which the table inverts.

use std::f64::consts::TAU;
use std::fmt::Write as _;
use std::thread;

use openpbr_ref::{Bsdf, Inputs, Reference};
use shader_math::stats::Rng;

const COLORS: usize = 32;
const ANISOTROPIES: usize = 9;
/// The anisotropy axis spans -`G_MAX` to `G_MAX`, evenly in atanh(g).
const G_MAX: f64 = 0.95;
const ROUGHNESSES: usize = 8;
const IORS: usize = 5;
/// The IOR axis spans 1 - 1/ior^2 evenly from 0 to `IOR_SHARE_MAX`.
const IOR_SHARE_MAX: f64 = 0.8;

/// Entry cosines `k / (COSINES - 1)` the walks start from.
const COSINES: usize = 33;
const WALKS: usize = 1 << 16;
/// Scatters counted one by one; a walk still inside after them counts as leaving there.
const MAX_SCATTERS: usize = 4096;
/// BSDF samples per IOR and roughness for the spread of entry cosines.
const ENTRY_SAMPLES: usize = 1 << 18;

/// Color index `i`.
fn color(i: usize) -> f64 {
    i as f64 / (COLORS - 1) as f64
}

/// Anisotropy index `j` holds tanh(x) for x from -atanh(`G_MAX`) to atanh(`G_MAX`).
fn anisotropy(j: usize) -> f64 {
    let x = G_MAX.atanh();
    (-x + 2.0 * x * j as f64 / (ANISOTROPIES - 1) as f64).tanh()
}

/// Specular roughness index `k`.
fn roughness(k: usize) -> f64 {
    k as f64 / (ROUGHNESSES - 1) as f64
}

/// IOR index `e`, against the outside's.
fn ior(e: usize) -> f64 {
    (1.0 - IOR_SHARE_MAX * e as f64 / (IORS - 1) as f64)
        .sqrt()
        .recip()
}

/// The cosine to the slab's normal of a direction scattered by Henyey-Greenstein `g` from one at
/// cosine `mu`.
fn scatter(mu: f64, g: f64, rng: &mut Rng) -> f64 {
    let u = rng.f64();
    let c = if g.abs() < 1e-3 {
        1.0 - 2.0 * u
    } else {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
        ((1.0 + g * g - s * s) / (2.0 * g)).clamp(-1.0, 1.0)
    };
    let sine = (1.0 - c * c).max(0.0).sqrt();
    let phi = TAU * rng.f64();
    (mu * c + (1.0 - mu * mu).max(0.0).sqrt() * sine * phi.cos()).clamp(-1.0, 1.0)
}

/// The share of walks entered downward at cosine `entry` with anisotropy `g` that leave after
/// each count of scatters.
fn scatters(entry: f64, g: f64, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    let mut counts = vec![0.0; MAX_SCATTERS + 1];
    for _ in 0..WALKS {
        let (mut depth, mut mu) = (0.0f64, -entry);
        let mut n = 0;
        while n < MAX_SCATTERS {
            let t = -(1.0 - rng.f64()).ln();
            if mu > 0.0 && t * mu >= depth {
                break;
            }
            depth -= mu * t;
            n += 1;
            mu = scatter(mu, g, &mut rng);
        }
        counts[n] += 1.0;
    }
    counts.iter().map(|c| c / WALKS as f64).collect()
}

/// The weight of each entry cosine in the transmission of adobe's BSDF of specular `roughness`
/// and `ior` seen from the normal, spread linearly between neighboring cosines and summing to 1.
fn entries(roughness: f64, ior: f64, seed: u64) -> [f64; COSINES] {
    let inputs = Inputs {
        subsurface_weight: 1.0,
        specular_roughness: roughness as f32,
        specular_ior: ior as f32,
        ..Inputs::default()
    };
    let mut bsdf = Reference::new();
    bsdf.prepare(&inputs, [0.0, 0.0, 1.0]);
    let mut rng = Rng::new(seed);
    let mut weights = [0.0; COSINES];
    for _ in 0..ENTRY_SAMPLES {
        let u = [rng.f32(), rng.f32(), rng.f32()];
        let Some(s) = bsdf.sample(u) else { continue };
        if s.wi[2] >= 0.0 {
            continue;
        }
        let w = s.weight.iter().map(|&w| f64::from(w)).sum::<f64>() / 3.0;
        let x = -f64::from(s.wi[2]) * (COSINES - 1) as f64;
        let k = (x as usize).min(COSINES - 2);
        let f = x - k as f64;
        weights[k] += w * (1.0 - f);
        weights[k + 1] += w * f;
    }
    let total: f64 = weights.iter().sum();
    weights.map(|w| w / total)
}

/// The mean of `a^n` over `counts`.
fn albedo(counts: &[f64], a: f64) -> f64 {
    counts.iter().rev().fold(0.0, |sum, &c| sum * a + c)
}

/// The `s` at which walks of anisotropy `g` and scatter `counts` carry `color` out.
fn invert(counts: &[f64], g: f64, color: f64) -> f64 {
    if color <= 0.0 {
        return 1.0;
    }
    if color >= 1.0 {
        return 0.0;
    }
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..48 {
        let s = 0.5 * (lo + hi);
        let a = (1.0 - s * s) / (1.0 - g * s * s);
        if albedo(counts, a) > color {
            lo = s;
        } else {
            hi = s;
        }
    }
    0.5 * (lo + hi)
}

/// Runs `f` over `items` on every thread, in order.
fn parallel<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = thread::available_parallelism().map_or(4, usize::from);
    let per = items.len().div_ceil(threads).max(1);
    thread::scope(|scope| {
        let f = &f;
        let handles: Vec<_> = items
            .chunks(per)
            .map(|chunk| scope.spawn(move || chunk.iter().map(f).collect::<Vec<_>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("simulation thread"))
            .collect()
    })
}

/// The values, `IORS` x `ROUGHNESSES` x `ANISOTROPIES` x `COLORS`.
fn table() -> Vec<f32> {
    let walk_cells: Vec<(usize, usize)> = (0..ANISOTROPIES)
        .flat_map(|j| (0..COSINES).map(move |c| (j, c)))
        .collect();
    let counts = parallel(&walk_cells, |&(j, c)| {
        let entry = c as f64 / (COSINES - 1) as f64;
        scatters(entry, anisotropy(j), (j * COSINES + c) as u64)
    });
    let entry_cells: Vec<(usize, usize)> = (0..IORS)
        .flat_map(|e| (0..ROUGHNESSES).map(move |k| (e, k)))
        .collect();
    let spreads = parallel(&entry_cells, |&(e, k)| {
        entries(roughness(k), ior(e), (e * ROUGHNESSES + k) as u64)
    });
    let cells: Vec<(usize, usize)> = (0..entry_cells.len())
        .flat_map(|ek| (0..ANISOTROPIES).map(move |j| (ek, j)))
        .collect();
    let rows = parallel(&cells, |&(ek, j)| {
        let mut mixed = vec![0.0; MAX_SCATTERS + 1];
        for (c, &w) in spreads[ek].iter().enumerate() {
            for (m, &n) in mixed.iter_mut().zip(&counts[j * COSINES + c]) {
                *m += w * n;
            }
        }
        (0..COLORS)
            .map(|i| invert(&mixed, anisotropy(j), color(i)) as f32)
            .collect::<Vec<_>>()
    });
    rows.concat()
}

/// `v` to 5 significant digits, far below the simulation's noise.
fn rounded(v: f32) -> f32 {
    format!("{v:.4e}").parse().unwrap()
}

/// The text of orr_lighting's `src/subsurface_albedo_table.rs`.
fn source() -> String {
    let mut s = format!(
        "//! The single-scattering albedo of a subsurface medium whose walk, entered through the
//! material's surface from straight above, carries `subsurface_color` back out of a semi-infinite
//! slab, as OpenPBR defines the color: van de Hulst's `s = sqrt((1 - albedo) / (1 - g albedo))`.
//! Indexed by IOR, specular roughness, anisotropy and color, one row per IOR, roughness and
//! anisotropy; `subsurface.slang` gives the axes.
//!
//! Made by simulation: {WALKS} seeded walks from each of {COSINES} entry cosines, spread by
//! {ENTRY_SAMPLES} samples of adobe/openpbr-bsdf's transmission, rounded to 5 significant digits.
//! openpbr_ref's `tests/subsurface_albedo.rs` holds the simulator and checks this file against
//! it, and `cargo run -p xtask -- regen` rewrites it.

pub(crate) const COLORS: u32 = {COLORS};
pub(crate) const ANISOTROPIES: u32 = {ANISOTROPIES};
pub(crate) const G_MAX: f32 = {:?};
pub(crate) const ROUGHNESSES: u32 = {ROUGHNESSES};
pub(crate) const IORS: u32 = {IORS};
pub(crate) const IOR_SHARE_MAX: f32 = {:?};

#[rustfmt::skip]
#[allow(clippy::approx_constant)]
pub(crate) static VALUES: [f32; {}] = [
",
        G_MAX as f32,
        IOR_SHARE_MAX as f32,
        IORS * ROUGHNESSES * ANISOTROPIES * COLORS,
    );
    for row in table().chunks(COLORS) {
        s.push_str("   ");
        for &v in row {
            write!(s, " {:?},", rounded(v)).unwrap();
        }
        s.push('\n');
    }
    s.push_str("];\n");
    s
}

#[test]
#[ignore = "runs the simulation; `xtask regen` rewrites the table"]
fn the_committed_albedo_table_matches_the_simulation() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../crates/orr_lighting/src/subsurface_albedo_table.rs"
    );
    let generated = source();
    // Set by `xtask regen` alone.
    if std::env::var_os("ORR_REGEN").is_some_and(|v| v == "1") {
        std::fs::write(path, generated).unwrap();
        return;
    }
    let committed = std::fs::read_to_string(path).unwrap_or_default();
    let different = generated
        .lines()
        .zip(committed.lines())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| generated.lines().count().min(committed.lines().count()));
    assert!(
        generated == committed,
        "{path} differs from the simulation (first at line {different}); \
         `cargo run -p xtask -- regen` rewrites it"
    );
}
