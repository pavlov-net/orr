//! Plays a sound's echoes from their energy alone.
//!
//! What a listener hears of a source ([`orr::scene::Heard`]) is how much energy each 10 ms of
//! echoes carries, by octave band and direction. No single echo is in it, and a room has more than
//! anyone tells apart, so made-up ones stand for them, in three parts:
//!
//! - The first echoes are a few delays of the source's sound in each 10 ms (Moorer, "About This
//!   Reverberation Business", 1979), each as loud in every band as those 10 ms and from about where
//!   they come from.
//! - Those of a room that echoes on go around in delays that feed each other (Jot and Chaigne,
//!   "Digital Delay Networks for Designing Artificial Reverberators", 1991). Each band loses in every
//!   delay what it loses in that time, so it fades as fast as it was traced to. There are two such
//!   networks, as the sound of a room with an open door fades at two rates, the room's and that of
//!   what is behind the door. Delays ring at pitches, the closer together the longer they all are, and
//!   the slower the sound fades, the more each stands out. So what fades slowly goes around in more and
//!   longer ones, which are too far apart for the start of a short fade.
//! - The echo of a far cliff or wall, which stands out of what comes before and after it, plays as one
//!   of its own.
//!
//! The delays of the first two never change, only how loud each plays, and that moves a little with
//! every sample.
//!
//! Once a sound is over, only what goes around in its networks is left of it. That goes on together with
//! what other sounds left ([`Left`]), so many short sounds cost no more where they echo for long.

use std::f32::consts::{FRAC_1_SQRT_2, LN_10, TAU};
use std::sync::Mutex;

use fearless_simd::{Level as Simd, dispatch};
use orr::math::{Vec2, Vec3};
use orr::pack::sound;
use orr::scene::{Heard, SoundEcho};

/// Octave bands, [`sound::BANDS`].
pub(crate) const BANDS: usize = sound::BANDS.len();
/// The center of the first band, in Hz.
pub(crate) const LOWEST: f32 = sound::BANDS[0];
/// The most speakers a mix has.
pub(crate) const MAX_SPEAKERS: usize = 12;
/// How many of the 10 ms of an energy have echoes of their own, and how many each has.
const EARLY: usize = 12;
const EACH: usize = 2;
const TAPS: usize = EARLY * EACH;
/// How many of the 10 ms in a row sound alike, and how many such tones there are.
const ALIKE: usize = 2;
const TONES: usize = EARLY / ALIKE;
/// Each of the first echoes is a burst of as many, so that a click doesn't rattle.
const BURST: usize = 4;
/// How often each network takes a sound in, over how many ms, and from how long after it on. Most
/// sounds are traced by the time it comes out of the first delay.
const FED_SHORT: usize = 12;
const FED_LONG: usize = 24;
const FED_FOR: f32 = 40.0;
const FED_FROM: [f32; NETWORKS] = [30.0, 0.0];
/// How long the delays of each network are, in ms.
const SHORT: [f32; 8] = [26.7, 31.3, 36.7, 43.3, 50.1, 57.9, 67.3, 77.1];
const LONG: [f32; 16] = [
    85.3, 92.9, 101.1, 109.7, 119.3, 130.1, 141.7, 153.9, 167.3, 182.3, 198.1, 215.3, 234.7, 254.9,
    277.3, 301.3,
];
/// What goes into [`LONG`] first goes through all-pass filters (Schroeder, "Natural Sounding Artificial
/// Reverberation", 1962), as what comes out of delays so long is far apart. Their delays in ms, and
/// their gain.
const SPREAD: [f32; TURNS_IN] = [4.3, 5.3, 6.1, 7.3];
const SPREAD_GAIN: f32 = 0.6;
const NETWORKS: usize = 2;
/// Fades of 60 dB in up to the first, in seconds, go around in [`SHORT`], and in the second and more in
/// [`LONG`].
const LASTING: [f32; 2] = [2.0, 4.0];
/// The most echoes from afar.
const AFAR: usize = 4;
/// What sounds that are over leave goes around in no more than as many pairs of networks, and in one where
/// no band fades faster or slower than in another by more than this share.
const LEFT: usize = 4;
const ALIKE_FADES: f32 = 0.1;
/// Pairs of networks kept for sounds that are yet to start.
const SPARE: usize = 16;
/// What a source's sound is made into: a sound for each tone, and one for each network.
const SOUNDS: usize = TONES + NETWORKS;
/// Where what a delay loses turns from one amount to the next, in Hz.
const TURNS: [f32; 4] = [125.0, 500.0, 2000.0, 5000.0];
/// Each time a network takes the sound in, it goes to one of as many parts of its delays, and the next
/// time to another, so what goes around has no color in common.
const TURNS_IN: usize = 4;
/// A fall by 60 dB of an amplitude, as a natural logarithm.
const FADED: f32 = 3.0 * LN_10;
/// Echoes fade by 60 dB in no less and no more than this, in seconds.
const FASTEST: f32 = 0.05;
const SLOWEST: f32 = 30.0;
/// How long loudness takes to follow, in seconds.
const FOLLOW: f32 = 0.05;
/// The longest a sound waits to be traced, in seconds.
pub(crate) const LATEST: f32 = 0.25;
/// Of the samples a second, the highest pitch in Hz that a filter still works for.
pub(crate) const HIGHEST: f32 = 0.45;
/// Echoes of nothing.
const SILENT: SoundEcho = SoundEcho {
    energy: [0.0; BANDS],
    arrival: Vec3::ZERO,
};
/// Samples worked on at once.
const CHUNK: usize = 64;
/// Samples in a row that are as loud, each a step of less than a hundredth of the way.
const STRIDE: usize = 8;
const STRIDES: usize = CHUNK / STRIDE;

/// A value for each band.
type Bands = [f32; BANDS];

/// A speaker that echoes come from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Speaker {
    /// Its channel in the mix.
    pub(crate) channel: usize,
    /// Where it stands from the listener: x to the right, y up and z to the front.
    pub(crate) direction: Vec3,
}

/// How FMOD mixes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Format {
    /// Samples a second.
    pub(crate) rate: f32,
    /// Samples mixed at once.
    pub(crate) block: usize,
}

/// A small generator (`SplitMix64`), so the echoes are the same everywhere.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    fn sign(&mut self) -> f32 {
        if self.next() < 0.5 { -1.0 } else { 1.0 }
    }
}

/// A complex number over another. [`Vec2::rotate`] is their product.
fn over(a: Vec2, b: Vec2) -> Vec2 {
    Vec2::new(b.x, -b.y).rotate(a) / b.length_squared()
}

/// The delays all sources share, for one mix format.
pub(crate) struct Delays {
    pub(crate) format: Format,
    speakers: Vec<Speaker>,
    /// Samples in each of the 10 ms.
    echo: f32,
    split: Split,
    /// By band and center of a band, what the first gives of a sound there.
    through: [[Vec2; BANDS]; BANDS],
    fading: Fading,
    /// By tone and echo of a burst, its delay and how loud it is.
    bursts: [[(usize, f32); BURST]; TONES],
    /// By tone, how long after the source's own sound it starts.
    starts: [usize; TONES],
    /// By first echo, its delay after the start of its tone, its sign, and a direction it leans to.
    taps: [(usize, f32, Vec3); TAPS],
    /// How long after the start of each network's sound it takes that in, by time it does, and the sign.
    fed_short: [(usize, f32); FED_SHORT],
    fed_long: [(usize, f32); FED_LONG],
    /// By delay, its length, and the sign and share of what goes in.
    short: [(usize, f32); SHORT.len()],
    long: [(usize, f32); LONG.len()],
    /// How long the delays of [`SPREAD`] are.
    spread: [usize; TURNS_IN],
    networks: [Network; NETWORKS],
    simd: Simd,
    /// Blocks that the echoes of a sound are traced over.
    pub(crate) longest: usize,
    /// Silent networks for the next sounds.
    #[expect(
        clippy::vec_box,
        reason = "the mixer takes and gives them without a copy"
    )]
    spare: Mutex<Vec<Box<Pair>>>,
}

/// Times to take a sound in, evenly over [`FED_FOR`], in samples, and the sign of each.
fn feeds<const FED: usize>(rate: f32, random: &mut Random) -> [(usize, f32); FED] {
    std::array::from_fn(|k| {
        let at = (k as f32 + random.next()) / FED as f32 * FED_FOR * 1e-3 * rate;
        (at as usize, random.sign())
    })
}

/// How loud the sound of a network is that takes in 1 and loses nothing.
struct Network {
    /// How long after the source's own sound it starts to take that in.
    fed_from: usize,
    /// The share of what it takes in, in each 10 ms after the sound.
    fed_in: [f32; EARLY],
    /// The energy that comes out in each 10 ms after it went in, and in each from then on.
    out: [f32; EARLY],
    steady: f32,
}

impl Network {
    /// Of `delays`, where each 10 ms are `echo` samples.
    fn new<const N: usize, const FED: usize>(
        delays: &[(usize, f32); N],
        fed: &[(usize, f32); FED],
        fed_from: usize,
        echo: f32,
    ) -> Self {
        let mut fed_in = [0.0; EARLY];
        for (at, _) in fed {
            fed_in[((fed_from + at) as f32 / echo) as usize] += 1.0 / FED as f32;
        }
        // An impulse goes around by itself, from each part.
        let mut out = [0.0; EARLY];
        let length = (EARLY as f32 * echo) as usize;
        for part in 0..TURNS_IN {
            let mut heard = [(); N].map(|()| vec![0.0f32; length]);
            for t in 0..length {
                let mut x: [[f32; 1]; N] = std::array::from_fn(|i| [heard[i][t]]);
                mix(&mut x);
                let energy = x.iter().map(|v| v[0] * v[0]).sum::<f32>();
                out[(t as f32 / echo) as usize] += energy / (N * TURNS_IN) as f32;
                for (i, (delay, sign)) in delays.iter().enumerate() {
                    let goes = if t == 0 && i % TURNS_IN == part {
                        *sign
                    } else {
                        0.0
                    };
                    if let Some(v) = heard[i].get_mut(t + delay) {
                        *v = x[i][0] + goes;
                    }
                }
            }
        }
        Self {
            fed_from,
            fed_in,
            out,
            steady: echo / delays.iter().map(|d| d.0 as f32).sum::<f32>(),
        }
    }
}

/// Filters that split a sound into bands: Linkwitz and Riley's, which are Butterworth's of second order
/// twice. Two cut what is below and two what is above. Bands side by side cross over with opposite phases,
/// so every other one is turned around.
struct Split {
    filters: [[Bands; 5]; 4],
}

impl Split {
    /// And by band and center of a band, what the first lets through there.
    fn new(rate: f32) -> (Self, [[Vec2; BANDS]; BANDS]) {
        let edge = |b: usize| LOWEST * (b as f32 - 0.5).exp2();
        let filter = |hz: f32, high: bool| {
            let w = TAU * (hz / rate).min(HIGHEST);
            let (sin, cos) = w.sin_cos();
            let alpha = sin * FRAC_1_SQRT_2;
            let side = if high { 1.0 + cos } else { 1.0 - cos };
            let b = [side / 2.0, if high { -side } else { side }, side / 2.0];
            [b[0], b[1], b[2], -2.0 * cos, 1.0 - alpha].map(|v| v / (1.0 + alpha))
        };
        let by_band: [[[f32; 5]; 4]; BANDS] = std::array::from_fn(|b| {
            // Nothing is below the first, and nothing above the last.
            let all = [1.0, 0.0, 0.0, 0.0, 0.0];
            let high = if b == 0 { all } else { filter(edge(b), true) };
            let low = if b == BANDS - 1 {
                all
            } else {
                filter(edge(b + 1), false)
            };
            let mut last = low;
            if b % 2 == 1 {
                last[..3].iter_mut().for_each(|v| *v = -*v);
            }
            [high, high, low, last]
        });
        let through = by_band.map(|filters| {
            sound::BANDS.map(|hz| {
                let z = Vec2::from_angle(-TAU * hz / rate);
                let power = |v: [f32; 3]| v[0] * Vec2::X + z.rotate(v[1] * Vec2::X + v[2] * z);
                filters.iter().fold(Vec2::X, |x, [b0, b1, b2, a1, a2]| {
                    over(x.rotate(power([*b0, *b1, *b2])), power([1.0, *a1, *a2]))
                })
            })
        });
        let filters =
            std::array::from_fn(|f| std::array::from_fn(|c| by_band.map(|filters| filters[f][c])));
        (Self { filters }, through)
    }

    /// Splits `input` into `out`.
    #[inline(always)]
    fn run(&self, kept: &mut [[Bands; 2]; 4], input: &[f32], out: &mut [Bands; CHUNK]) {
        // A copy is known to lie apart from the rest, so all bands are worked on at once.
        let mut now = *kept;
        for (v, o) in input.iter().zip(out) {
            let mut x = [*v; BANDS];
            for ([b0, b1, b2, a1, a2], [s1, s2]) in self.filters.iter().zip(&mut now) {
                for b in 0..BANDS {
                    let y = b0[b] * x[b] + s1[b];
                    s1[b] = b1[b] * x[b] - a1[b] * y + s2[b];
                    s2[b] = b2[b] * x[b] - a2[b] * y;
                    x[b] = y;
                }
            }
            *o = x;
        }
        *kept = now;
    }
}

/// How the delays lose sound. Filters of first order at [`TURNS`] split it into [`PARTS`], and each keeps
/// a share of its own.
///
/// What is left of any frequency is a sum of those shares, so on the way from shares that let nothing
/// grow to others that don't, nothing grows either.
struct Fading {
    /// How far each filter moves to its input in a sample.
    moves: [f32; TURNS.len()],
    /// How much of the sound each part is, at the center of each band and halfway to the next.
    parts: [[Vec2; PARTS]; 2 * BANDS],
}

const PARTS: usize = TURNS.len() + 1;

/// How much is left of each part, as natural logarithms.
type Levels = [f32; PARTS];
/// How much is left of everything and, on top, of what is below each of [`TURNS`].
type Shares = [f32; PARTS];

impl Fading {
    fn new(rate: f32) -> Self {
        let moves = TURNS.map(|hz| 1.0 - (-TAU * hz / rate).exp());
        let parts = std::array::from_fn(|i| {
            let hz = (LOWEST * (i as f32 / 2.0).exp2()).min(rate / 2.0);
            let z = Vec2::from_angle(-TAU * hz / rate);
            // What is below each turn, and everything.
            let below = |k: usize| {
                (moves.get(k)).map_or(Vec2::X, |k| over(*k * Vec2::X, Vec2::X + (k - 1.0) * z))
            };
            std::array::from_fn(|k| match k {
                0 => below(0),
                k => below(k) - below(k - 1),
            })
        });
        Self { moves, parts }
    }

    /// What is left at point `i` of `parts` if `kept` is of each, as a natural logarithm, and how that
    /// grows with those of each.
    fn sum(&self, i: usize, kept: &[f32; PARTS]) -> (f32, [f32; PARTS]) {
        let parts: [Vec2; PARTS] = std::array::from_fn(|k| self.parts[i][k] * kept[k]);
        let sum: Vec2 = parts.iter().sum();
        let size = sum.length_squared().max(f32::MIN_POSITIVE);
        (size.ln() * 0.5, parts.map(|p| p.dot(sum) / size))
    }

    /// What is to be left of each part to leave `wanted` of each band, as natural logarithms both.
    fn fit(&self, wanted: &Bands) -> Levels {
        // Starts from the band that each part is closest to, and stays close to that where the bands
        // leave it open.
        let start: Levels =
            std::array::from_fn(|k| wanted[(k * (BANDS - 1) + TURNS.len() / 2) / TURNS.len()]);
        let mut left = start;
        for _ in 0..2 {
            let mut rows = [([0.0; PARTS], 0.0); PARTS];
            let kept = left.map(f32::exp);
            for (b, wanted) in wanted.iter().enumerate() {
                let (sum, slopes) = self.sum(2 * b, &kept);
                // An error counts by how far it puts off the time to fade.
                let counts = (0.1 - wanted).powi(-2);
                for (row, slope) in rows.iter_mut().zip(slopes) {
                    let by = slope * counts;
                    row.0.iter_mut().zip(slopes).for_each(|(v, s)| *v += by * s);
                    row.1 += by * (wanted - sum);
                }
            }
            for (k, row) in rows.iter_mut().enumerate() {
                let hold = 0.01 * row.0[k] + 1e-3;
                row.0[k] += hold;
                row.1 += hold * (start[k] - left[k]);
            }
            let steps = solve(rows);
            (left.iter_mut().zip(steps)).for_each(|(l, s)| *l += s.clamp(-1.5, 1.5));
        }
        // Nothing may be left of more than of the bands, between them either.
        let kept = left.map(f32::exp);
        let most = (0..self.parts.len())
            .map(|i| self.sum(i, &kept).0)
            .chain([left[0], left[PARTS - 1]])
            .fold(f32::MIN, f32::max);
        let over = (most - wanted.iter().copied().fold(f32::MIN, f32::max)).max(0.0);
        left.map(|l| l - over)
    }

    fn shares(left: Levels) -> Shares {
        let left = left.map(f32::exp);
        std::array::from_fn(|k| match k {
            0 => left[PARTS - 1],
            k => left[k - 1] - left[k],
        })
    }
}

/// Solves `rows`, each the factors of the unknowns and what they add up to, which is best conditioned as
/// the normal equations of a fit are.
fn solve<const N: usize>(mut rows: [([f32; N], f32); N]) -> [f32; N] {
    for i in 0..N {
        let (factors, sum) = rows[i];
        for (j, row) in rows.iter_mut().enumerate() {
            let by = row.0[i] / factors[i];
            if i != j {
                row.0
                    .iter_mut()
                    .zip(factors)
                    .for_each(|(v, f)| *v -= by * f);
                row.1 -= by * sum;
            }
        }
    }
    std::array::from_fn(|i| rows[i].1 / rows[i].0[i])
}

/// What a fade of 60 dB in `seconds` leaves of the energy after `time`.
fn left(seconds: f32, time: f32) -> f32 {
    (-2.0 * FADED * time / seconds).exp()
}

/// An energy that fades by 60 dB in `seconds` from `start` in the first 10 ms.
#[derive(Clone, Copy, Debug, Default)]
struct Fade {
    start: f32,
    seconds: f32,
}

/// Two fades that add up to `energy`, past its first [`EARLY`] values, which span `each` seconds each.
fn fades(energy: &[f32; Heard::ECHOES], each: f32) -> [Fade; NETWORKS] {
    // The sum of each value and all that follow, which is as small as they are.
    let mut rest = [0.0; Heard::ECHOES + 1];
    for (i, e) in energy.iter().enumerate().rev() {
        rest[i] = rest[i + 1] + e;
    }
    // The values from `from` on after which a tenth is left of all that follow, or half of those there
    // are, and as many again. Too few say nothing.
    let falls = |from: usize| {
        let most = energy.len().saturating_sub(from) / 2;
        if most < EARLY {
            return None;
        }
        let n = (1..=most).find(|n| *n == most || rest[from + n] <= 0.1 * rest[from])?;
        let sum = |a: usize| rest[a] - rest[a + n];
        let fall = (n, sum(from), sum(from + n));
        (fall.1 > 0.0).then_some(fall)
    };
    let seconds = |(n, a, b): (usize, f32, f32)| {
        // What gets far louder is no fade but an echo from afar, which is over by then.
        let fall = if b > 2.0 * a {
            10.0
        } else {
            -(b / a).clamp(1e-12, 1.0).log10() * 10.0
        };
        (60.0 * n as f32 * each / fall).clamp(FASTEST, SLOWEST)
    };
    let Some(first) = falls(EARLY) else {
        return Default::default();
    };
    let fast = seconds(first);
    let then = EARLY + 2 * first.0;
    let late = falls(then).filter(|l| l.1 > 1e-5 * first.1);
    let slow = late.map_or(fast, seconds).max(fast);
    // The sum over values of what fades from 1.
    let sum = |t: f32, from: usize, n: usize| {
        let q = left(t, each);
        q.powi(from as i32) * (1.0 - q.powi(n as i32)) / (1.0 - q)
    };
    let (a, b) = (first.1 + first.2, 2 * first.0);
    let [fast_early, slow_early] = [fast, slow].map(|t| sum(t, EARLY, b));
    let apart = slow / fast - 1.0;
    let slowly = match late {
        Some((n, c, d)) if apart > 0.2 => {
            let [fast_late, slow_late] = [fast, slow].map(|t| sum(t, then, 2 * n));
            let det = fast_early * slow_late - slow_early * fast_late;
            ((c + d) * fast_early - a * fast_late) / det * slow_early
        }
        // Too close to tell how much each is.
        _ => 2.5 * apart * a,
    };
    let slowly = slowly.clamp(0.0, a);
    let parts = [(a - slowly, fast_early, fast), (slowly, slow_early, slow)];
    let [fast, slow] = parts.map(|(part, sum, seconds)| Fade {
        start: part / sum,
        seconds,
    });
    // What of the faster one lasts goes along with the slower one, as one fade with as much energy left
    // after the first echoes and later on. The further apart the two are, the less one fade does for both.
    let lasts = fast.seconds / (1.0 + apart.min(1.0));
    let share = ((lasts - LASTING[0]) / (LASTING[1] - LASTING[0])).clamp(0.0, 1.0);
    let parts = [
        Fade {
            start: share * fast.start,
            ..fast
        },
        slow,
    ];
    // All the energy from a time on.
    let rest = |from: usize| -> f32 {
        (parts.iter().filter(|f| f.start > 0.0))
            .map(|f| {
                let q = left(f.seconds, each);
                f.start * q.powi(from as i32) / (1.0 - q)
            })
            .sum()
    };
    let (early, late) = (rest(EARLY), rest(then));
    let together = if late > 0.0 {
        let q = (late / early).powf(1.0 / (then - EARLY) as f32);
        Fade {
            start: early * (1.0 - q) / q.powi(EARLY as i32),
            seconds: -2.0 * FADED * each / q.ln(),
        }
    } else {
        Fade::default()
    };
    [
        Fade {
            start: (1.0 - share) * fast.start,
            ..fast
        },
        together,
    ]
}

/// An echo that stands out.
#[derive(Clone, Copy, Debug, Default)]
struct Afar {
    /// Which of the 10 ms it is in, or 0 for none.
    at: usize,
    energy: Bands,
}

/// Takes the loudest echoes that stand out past the first [`EARLY`] from `energy`.
fn take_afar(energy: &mut [[f32; Heard::ECHOES]; BANDS]) -> [Afar; AFAR] {
    // An echo spreads over `WIDE` to either side.
    const WIDE: usize = 2;
    let sums: [f32; Heard::ECHOES] = std::array::from_fn(|i| energy.iter().map(|e| e[i]).sum());
    let least = 1e-4 * sums.iter().sum::<f32>();
    // The sum of all before each, without what stands out.
    let mut before = [0.0f32; Heard::ECHOES + 1];
    let stands: [f32; Heard::ECHOES] = std::array::from_fn(|i| {
        let mut stands = 0.0f32;
        if i >= EARLY {
            // Few paths are as long as a room echoes, so what they carry comes in lumps. What is louder
            // than all lumps of the last half of its time together is not one of them.
            let from = i / 2;
            let to = i - WIDE;
            let room = (before[to] - before[from]).max(f32::MIN_POSITIVE);
            // Little by little, as the energies vary from trace to trace.
            let share = ((sums[i] - least) / room - 1.0).clamp(0.0, 1.0);
            stands = (sums[i] - room / (to - from) as f32).max(0.0) * share;
        }
        before[i + 1] = before[i] + sums[i] - stands;
        stands
    });
    let mut left = stands;
    let mut afar = [Afar::default(); AFAR];
    for afar in &mut afar {
        let (at, most) = (left.iter().enumerate())
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("there are echoes");
        if *most <= 0.0 {
            break;
        }
        afar.at = at;
        left[at - WIDE..(at + WIDE + 1).min(Heard::ECHOES)].fill(0.0);
    }
    for (i, stands) in stands.into_iter().enumerate().filter(|s| s.1 > 0.0) {
        // Those of a crowd go with the closest.
        let close = (afar.iter_mut().filter(|a| a.at > 0))
            .min_by_key(|a| a.at.abs_diff(i))
            .filter(|a| a.at.abs_diff(i) <= 2 * WIDE + 1);
        if let Some(afar) = close {
            for (energy, taken) in energy.iter_mut().zip(&mut afar.energy) {
                let take = energy[i] * stands / sums[i];
                energy[i] -= take;
                *taken += take;
            }
        }
    }
    afar
}

/// For how many of the 10 ms nothing comes before the echoes of `energy`, or 0 if that isn't long.
fn lead(energy: &[f32; Heard::ECHOES]) -> usize {
    let nothing = 1e-3 * energy.iter().sum::<f32>();
    let mut sum = 0.0;
    let lead = (energy.iter()).take_while(|e| {
        sum += **e;
        sum < nothing
    });
    let lead = lead.count();
    if lead < 3 { 0 } else { lead }
}

impl Delays {
    /// For energies of `seconds` each.
    pub(crate) fn new(format: Format, seconds: f32, speakers: Vec<Speaker>) -> Self {
        let Format { rate, block } = format;
        let echo = rate * seconds;
        // Of a hundred, one that colors a click and held notes little.
        let mut random = Random(358);
        let (split, through) = Split::new(rate);
        let between = echo / (EACH * BURST) as f32;
        let bursts = std::array::from_fn(|_| {
            std::array::from_fn(|k| {
                let at = (k as f32 + random.next()) * between;
                (at as usize, (BURST as f32).sqrt().recip() * random.sign())
            })
        });
        let ms = rate * 1e-3;
        let starts = std::array::from_fn(|s| ((s * ALIKE) as f32 * echo) as usize);
        let mut lean = Vec3::ZERO;
        let taps = std::array::from_fn(|k| {
            let at = (k % (ALIKE * EACH)) as f32 * echo / EACH as f32 + random.next() * between;
            // Those of the same 10 ms lean to opposite sides.
            lean = if k % EACH == 0 {
                let y = 2.0 * random.next() - 1.0;
                let (sin, cos) = (TAU * random.next()).sin_cos();
                let r = (1.0 - y * y).sqrt();
                Vec3::new(r * sin, y, r * cos)
            } else {
                -lean
            };
            (at as usize, random.sign(), lean)
        });
        let fed_short = feeds(rate, &mut random);
        let fed_long = feeds(rate, &mut random);
        let mut delay = |length: f32, all: usize| {
            let part = (all / TURNS_IN) as f32;
            (
                (length * ms) as usize | 1,
                part.sqrt().recip() * random.sign(),
            )
        };
        let short = SHORT.map(|l| delay(l, SHORT.len()));
        let long = LONG.map(|l| delay(l, LONG.len()));
        let from = FED_FROM.map(|f| (f * ms) as usize);
        let networks = [
            Network::new(&short, &fed_short, from[0], echo),
            Network::new(&long, &fed_long, from[1], echo),
        ];
        Self {
            format,
            speakers,
            echo,
            split,
            through,
            fading: Fading::new(rate),
            bursts,
            starts,
            taps,
            fed_short,
            fed_long,
            short,
            long,
            // What it takes in again is from before the samples worked on.
            spread: SPREAD.map(|l| ((l * ms) as usize).max(CHUNK)),
            networks,
            simd: Simd::new(),
            longest: ((Heard::ECHOES as f32 * echo) as usize).div_ceil(block),
            spare: Mutex::default(),
        }
    }

    /// A pair of networks with nothing in them.
    fn pair(&self) -> Box<Pair> {
        let spare = self.spare.lock().unwrap().pop();
        if let Some(mut pair) = spare {
            pair.clear();
            return pair;
        }
        Box::new(Pair {
            short: Around::new(&self.short),
            long: Around::new(&self.long),
        })
    }

    /// Keeps `pair` for another sound.
    fn give_back(&self, pair: Box<Pair>) {
        self.spare.lock().unwrap().push(pair);
    }

    /// Frees what more than a few sounds gave back. Not for the mixer, which must not wait.
    pub(crate) fn trim(&self) {
        let over = {
            let mut spare = self.spare.lock().unwrap();
            let kept = spare.len().min(SPARE);
            spare.split_off(kept)
        };
        drop(over);
    }

    /// How much of each band adds up to `wanted` at their centers, as what is next to one leaks into it.
    fn balance(&self, wanted: &Bands) -> Bands {
        // A mix holds nothing above half its rate.
        let held = |hz: f32| hz < HIGHEST * self.format.rate;
        let mut weights: Bands = std::array::from_fn(|b| {
            if held(sound::BANDS[b]) {
                wanted[b]
            } else {
                0.0
            }
        });
        for _ in 0..4 {
            let sums: [Vec2; BANDS] = std::array::from_fn(|c| {
                self.through
                    .iter()
                    .zip(&weights)
                    .map(|(t, w)| t[c] * *w)
                    .sum()
            });
            for ((w, sum), wanted) in weights.iter_mut().zip(sums).zip(wanted) {
                let off = wanted / sum.length().max(f32::MIN_POSITIVE);
                *w = (*w * off.clamp(0.5, 2.0)).min(4.0 * wanted);
            }
        }
        weights
    }

    /// The [`Shares`] that each of `delays` leaves, so that each band fades by 60 dB in `seconds`.
    fn losses<const N: usize>(
        &self,
        delays: &[(usize, f32); N],
        seconds: &Bands,
    ) -> [[f32; N]; PARTS] {
        // What is left after a time is about a power of it, between the shortest and the longest.
        let times = delays.map(|d| d.0 as f32 / self.format.rate);
        let ends = [times[0], times[N - 1]];
        let [a, b] = ends.map(|t| self.fading.fit(&seconds.map(|s| -FADED * t / s)));
        turned(&times.map(|time| {
            let t = (time - ends[0]) / (ends[1] - ends[0]);
            Fading::shares(std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t))
        }))
    }

    /// How loud to play each delay so that they have the energy of `echoes`, the source's own sound at
    /// 1 m being 1. `turn` takes directions of the world to those of [`Speaker::direction`]. Returns
    /// how loud all of them are, as an amplitude.
    pub(crate) fn weigh(
        &self,
        echoes: impl Iterator<Item = SoundEcho>,
        turn: impl Fn(Vec3) -> Vec3,
        out: &mut Weights,
    ) -> f32 {
        let each = self.echo / self.format.rate;
        let mut early = [[0.0; EARLY]; BANDS];
        let mut sounds = [[0.0; BANDS]; SOUNDS];
        let mut networks = [[Fade::default(); BANDS]; NETWORKS];
        let sum = |e: &SoundEcho| e.energy.iter().sum::<f32>();
        let mut traced = [SILENT; Heard::ECHOES];
        (traced.iter_mut().zip(echoes)).for_each(|(t, e)| *t = e);
        let sums = traced.each_ref().map(sum);
        let loudness = (sums.iter().sum::<f32>() / BANDS as f32).sqrt();
        let lead = lead(&sums);
        out.lead = lead;
        // All the rest counts from there.
        traced[..lead].fill(SILENT);
        traced.rotate_left(lead);
        let sums = traced.each_ref().map(sum);
        let mut energy: [[f32; Heard::ECHOES]; BANDS] =
            std::array::from_fn(|b| traced.each_ref().map(|e| e.energy[b]));
        let afar = take_afar(&mut energy);
        for (b, (early, energy)) in early.iter_mut().zip(&energy).enumerate() {
            early.copy_from_slice(&energy[..EARLY]);
            let fades = fades(energy, each);
            // What is left after as many of the 10 ms.
            let lefts = fades.map(|fade| {
                let after_one = left(fade.seconds, each);
                let mut q = [1.0; EARLY];
                (1..EARLY).for_each(|i| q[i] = q[i - 1] * after_one);
                q
            });
            // The networks take in equal parts of the sound, each later than the sound itself. This is
            // what goes around by then, in each 10 ms.
            let around: [f32; NETWORKS] = std::array::from_fn(|n| {
                if fades[n].start <= 0.0 {
                    return 0.0;
                }
                let ahead: f32 = (self.networks[n].fed_in.iter().zip(lefts[n]))
                    .map(|(part, q)| part / q)
                    .sum();
                fades[n].start / ahead
            });
            // What falls steeply would have been far louder before, if it had always fallen so. But no
            // more goes around than there was at any time since, or than adds up to all there is since.
            let since = &energy[(self.networks[0].fed_from as f32 / self.echo) as usize..];
            let most = since[..2 * EARLY].iter().copied().fold(0.0, f32::max);
            let goes: f32 = around.iter().sum();
            let adds_up: f32 = (around.iter().zip(&lefts))
                .map(|(a, q)| a * (1.0 - q[1].powi(since.len() as i32)) / (1.0 - q[1]))
                .sum();
            let share = (most / goes.max(f32::MIN_POSITIVE))
                .max(since.iter().sum::<f32>() / adds_up.max(f32::MIN_POSITIVE))
                .min(1.0);
            for (n, fade) in fades.into_iter().enumerate() {
                networks[n][b] = fade;
                if fade.start <= 0.0 {
                    continue;
                }
                let Network {
                    fed_in,
                    out,
                    steady,
                    ..
                } = &self.networks[n];
                let power = around[n] * share / steady;
                let goes: [f32; EARLY] = std::array::from_fn(|i| out[i] * lefts[n][i]);
                let plays: [f32; EARLY] =
                    std::array::from_fn(|i| (0..=i).map(|m| fed_in[m] * goes[i - m]).sum());
                for (e, plays) in early.iter_mut().zip(plays) {
                    *e = (*e - power * plays).max(0.0);
                }
                sounds[TONES + n][b] = (power / [FED_SHORT, FED_LONG][n] as f32).sqrt();
            }
            for (tone, e) in early.chunks(ALIKE).enumerate() {
                sounds[tone][b] = (e.iter().sum::<f32>() / (ALIKE * EACH) as f32).sqrt();
            }
        }
        for (s, sound) in sounds.iter().enumerate() {
            out.sounds[s] = self.balance(sound);
        }
        for (k, (tap, (_, sign, lean))) in out.taps.iter_mut().zip(&self.taps).enumerate() {
            let i = k / EACH;
            let arrival = turn(traced[i].arrival);
            spread(&self.speakers, arrival, sums[i], *lean * 2.0, tap);
            // Beside the others that sound like it.
            let all = |i: usize| early.iter().map(|e| e[i]).sum::<f32>();
            let mean = (i - i % ALIKE..).take(ALIKE).map(all).sum::<f32>() / ALIKE as f32;
            let beside = (all(i) / mean.max(f32::MIN_POSITIVE)).sqrt();
            tap.iter_mut().for_each(|s| *s *= sign * beside);
        }
        let most = (energy.as_flattened().iter()).fold(f32::MIN_POSITIVE, |m, e| m.max(*e));
        let begins = EARLY as f32 * each;
        let mut lasts = 0.0f32;
        for (n, fades) in networks.iter().enumerate() {
            // A silent band fades as the one below it.
            let first = fades.iter().find(|f| f.start > 0.0);
            let mut last = first.map_or(FASTEST, |f| f.seconds);
            let seconds = fades.map(|f| {
                if f.start > 0.0 {
                    last = f.seconds;
                    // Until it is 60 dB below the loudest.
                    let loud = f.start * left(last, begins);
                    lasts = lasts.max(begins + last * (1.0 + (loud / most).log10() / 6.0));
                }
                last
            });
            out.losses.rates[n] = seconds.map(f32::recip);
            match n {
                0 => out.losses.short = self.losses(&self.short, &seconds),
                _ => out.losses.long = self.losses(&self.long, &seconds),
            }
        }
        let mut ends = lasts;
        for (out, afar) in out.afar.iter_mut().zip(&afar) {
            out.at = lead + afar.at;
            let energy: f32 = afar.energy.iter().sum();
            if energy <= 0.0 {
                out.speakers = [0.0; MAX_SPEAKERS];
                continue;
            }
            ends = ends.max(afar.at as f32 * each);
            let arrival = turn(traced[afar.at].arrival * (energy / sums[afar.at]));
            spread(
                &self.speakers,
                arrival,
                energy,
                Vec3::ZERO,
                &mut out.speakers,
            );
            // Its loudest band is as loud as the speakers play it, and the others less.
            let most = afar.energy.iter().copied().fold(0.0, f32::max);
            out.speakers.iter_mut().for_each(|s| *s *= most.sqrt());
            let wanted = afar.energy.map(|e| 0.5 * (e / most).max(1e-6).ln());
            out.shares = Fading::shares(self.fading.fit(&wanted));
        }
        // What fades slowly is most of what comes last.
        let parts = [EARLY..3 * EARLY, 3 * EARLY..Heard::ECHOES];
        for (speakers, range) in out.networks.iter_mut().zip(parts) {
            let (mut loud, mut arrival) = (0.0, Vec3::ZERO);
            for i in range {
                // Without those from afar.
                let left = energy.iter().map(|e| e[i]).sum::<f32>();
                loud += left;
                arrival += traced[i].arrival * (left / sums[i].max(f32::MIN_POSITIVE));
            }
            spread(&self.speakers, turn(arrival), loud, Vec3::ZERO, speakers);
        }
        let first = if sums.iter().any(|e| *e > 0.0) {
            (lead + 2 * EARLY) as f32 * each
        } else {
            0.0
        };
        out.blocks = ((ends + first) * self.format.rate) as usize / self.format.block;
        loudness
    }
}

/// How loud each of `speakers` plays echoes whose directions times their energies add up to
/// `arrival` of `energy`, and that `lean` besides. Their powers add up to 1.
///
/// Of all ways directions can lie around that mean, the most even is the von Mises-Fisher
/// distribution.
fn spread(
    speakers: &[Speaker],
    arrival: Vec3,
    energy: f32,
    lean: Vec3,
    out: &mut [f32; MAX_SPEAKERS],
) {
    // Past this, speakers 60 degrees apart sound one at a time.
    let mean = (arrival.length() / energy.max(f32::MIN_POSITIVE)).min(0.8);
    let sharp = mean * (3.0 - mean * mean) / (1.0 - mean * mean);
    let toward = arrival.normalize_or_zero() * sharp + lean;
    let mut sum = 0.0;
    for (o, s) in out.iter_mut().zip(speakers) {
        *o = toward.dot(s.direction).exp();
        sum += *o;
    }
    for o in out {
        *o = (*o / sum).sqrt();
    }
}

/// What is known of how a sound carries, from the least to the most.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Known {
    /// Nothing.
    #[default]
    Nothing,
    /// How a sound would where the listener is.
    Guessed,
    /// What was traced.
    Traced,
}

/// How loud to play each delay of a [`Delays`].
#[derive(Clone, Debug, Default)]
pub(crate) struct Weights {
    /// How many of the 10 ms late all of it starts.
    lead: usize,
    /// How much of each band goes into each of [`SOUNDS`].
    sounds: [Bands; SOUNDS],
    /// By first echo and by network, how loud each speaker plays it.
    taps: [[f32; MAX_SPEAKERS]; TAPS],
    networks: [[f32; MAX_SPEAKERS]; NETWORKS],
    losses: Losses,
    afar: [Late; AFAR],
    /// Blocks until the last audible echo has played.
    pub(crate) blocks: usize,
}

/// How the networks fade.
#[derive(Clone, Debug, Default)]
struct Losses {
    /// The [`Shares`] that each delay leaves.
    short: [[f32; SHORT.len()]; PARTS],
    long: [[f32; LONG.len()]; PARTS],
    /// By network and band, how many times a second it fades by 60 dB.
    rates: [Bands; NETWORKS],
}

/// How loud to play an echo from afar, and what of the bands.
#[derive(Clone, Copy, Debug, Default)]
struct Late {
    /// Which of the 10 ms after the source's own sound it is in.
    at: usize,
    speakers: [f32; MAX_SPEAKERS],
    shares: Shares,
}

impl Late {
    fn sounds(&self) -> bool {
        self.speakers.iter().any(|s| *s != 0.0)
    }
}

impl Weights {
    /// With every echo silent.
    fn silent(&self) -> Self {
        let mut silent = self.clone();
        silent.taps = Default::default();
        silent.networks = Default::default();
        (silent.afar.iter_mut()).for_each(|a| a.speakers = [0.0; MAX_SPEAKERS]);
        silent
    }

    /// Moves by `share` of the way to `target`.
    fn follow(&mut self, target: &Self, share: f32) {
        fn go<const N: usize>(now: &mut [[f32; N]], to: &[[f32; N]], share: f32) {
            (now.iter_mut().flatten().zip(to.iter().flatten()))
                .for_each(|(n, t)| *n += (t - *n) * share);
        }
        if self.lead.abs_diff(target.lead) > 1 {
            self.lead = target.lead;
        }
        go(&mut self.sounds, &target.sounds, share);
        go(&mut self.taps, &target.taps, share);
        go(&mut self.networks, &target.networks, share);
        go(&mut self.losses.short, &target.losses.short, share);
        go(&mut self.losses.long, &target.losses.long, share);
        self.losses.rates = target.losses.rates;
        self.blocks = self.blocks.max(target.blocks);
        // Each echo from afar goes on with the one that is there now, or about there, as one that
        // comes from half a bin further on is still the same. The others take the free places.
        let mut new = target.afar.map(Some);
        let goes_on = self.afar.map(|now| {
            (new.iter_mut())
                .find(|n| now.sounds() && n.is_some_and(|n| n.at.abs_diff(now.at) <= 1))
                .and_then(Option::take)
        });
        let mut new = new.into_iter().flatten().filter(Late::sounds);
        for (now, goes_on) in self.afar.iter_mut().zip(goes_on) {
            if let Some(to) = goes_on {
                go(
                    std::slice::from_mut(&mut now.speakers),
                    &[to.speakers],
                    share,
                );
                go(std::slice::from_mut(&mut now.shares), &[to.shares], share);
            } else if now.sounds() {
                // It is over by the end of the block, and its place is free then.
                now.speakers = [0.0; MAX_SPEAKERS];
            } else if let Some(to) = new.next() {
                *now = to;
            }
        }
    }
}

/// From `start` of the way between `old` and `new` on, and by `step` of it every [`STRIDE`].
#[inline(always)]
fn ramps<const N: usize, const M: usize>(
    old: &[[f32; N]; M],
    new: &[[f32; N]; M],
    start: f32,
    step: f32,
) -> [[[f32; N]; M]; 2] {
    let (mut from, mut by) = ([[0.0; N]; M], [[0.0; N]; M]);
    for m in 0..M {
        for n in 0..N {
            by[m][n] = (new[m][n] - old[m][n]) * step;
            from[m][n] = old[m][n] + (new[m][n] - old[m][n]) * start;
        }
    }
    [from, by]
}

#[inline(always)]
fn advance<const N: usize, const M: usize>(now: &mut [[f32; N]; M], more: &[[f32; N]; M]) {
    for m in 0..M {
        for n in 0..N {
            now[m][n] += more[m][n];
        }
    }
}

/// The last moments of `N` sounds, around. Each repeats its first [`CHUNK`] samples at the end, so that
/// any of that many lie side by side.
struct Rings<const N: usize> {
    past: Vec<f32>,
    length: usize,
}

impl<const N: usize> Rings<N> {
    fn new(length: usize) -> Self {
        let length = (length + CHUNK).next_power_of_two();
        Self {
            past: vec![0.0; N * (length + CHUNK)],
            length,
        }
    }

    /// The samples of sound `n` from `delay` before sample `at` on.
    #[inline(always)]
    fn read(&self, n: usize, at: usize, delay: usize) -> &[f32; CHUNK] {
        let from = at.wrapping_sub(delay) & (self.length - 1);
        self.past[n * (self.length + CHUNK) + from..]
            .first_chunk()
            .expect("rings are longer")
    }

    /// Writes the first `count` of `samples` to sound `n`, from `at` on.
    #[inline(always)]
    fn write(&mut self, n: usize, at: usize, samples: &[f32; CHUNK], count: usize) {
        let ring = &mut self.past[n * (self.length + CHUNK)..][..self.length + CHUNK];
        let at = at & (self.length - 1);
        let end = at + count;
        ring[at..end].copy_from_slice(&samples[..count]);
        if at < CHUNK {
            ring.copy_within(at..end.min(CHUNK), self.length + at);
        }
        if end > self.length {
            ring.copy_within(self.length..end, 0);
        }
    }
}

/// Every [`TURNS_IN`]th of `all`, from `first` on.
fn part_of<T: Copy, const N: usize>(all: &[T], first: usize) -> [T; N] {
    std::array::from_fn(|k| all[k * TURNS_IN + first])
}

/// What goes around in a network.
struct Around<const N: usize> {
    lines: Rings<N>,
    /// What is below each turn in each delay.
    below: [[f32; N]; TURNS.len()],
    /// Samples since anything loud enough to hear went around.
    still: usize,
}

impl<const N: usize> Around<N> {
    fn new(delays: &[(usize, f32); N]) -> Self {
        let lines = Rings::new(delays.iter().map(|d| d.0).max().unwrap_or(0));
        Self {
            still: lines.length,
            lines,
            below: [[0.0; N]; TURNS.len()],
        }
    }

    fn clear(&mut self) {
        // What is left of a silent one is far too quiet to hear.
        if self.still < self.lines.length {
            self.lines.past.fill(0.0);
            self.below = [[0.0; N]; TURNS.len()];
            self.still = self.lines.length;
        }
    }

    /// Adds what goes around in `other` at its sample `from` to what does here at `at`.
    fn add(&mut self, delays: &[(usize, f32); N], at: usize, other: &Self, from: usize) {
        if other.still >= other.lines.length {
            return;
        }
        for (n, (delay, _)) in delays.iter().enumerate() {
            for back in (0..*delay).step_by(CHUNK) {
                let back = delay - back;
                let mut now = *self.lines.read(n, at, back);
                let more = other.lines.read(n, from, back);
                now.iter_mut().zip(more).for_each(|(v, m)| *v += m);
                self.lines
                    .write(n, at.wrapping_sub(back), &now, back.min(CHUNK));
            }
        }
        let below = other.below.as_flattened();
        (self.below.as_flattened_mut().iter_mut().zip(below)).for_each(|(v, m)| *v += m);
        self.still = self.still.min(other.still);
    }

    /// Makes the next `count` samples from `at` on, and returns what each speaker plays of them. `feeds`
    /// goes in, and the delays leave the [`Shares`] that the first of `losses` says, and the second more
    /// every [`STRIDE`].
    #[inline(always)]
    fn advance(
        &mut self,
        delays: &[(usize, f32); N],
        moves: &[f32; TURNS.len()],
        [now, more]: [[[f32; N]; PARTS]; 2],
        feeds: &[[f32; CHUNK]; TURNS_IN],
        at: usize,
        count: usize,
    ) -> [[f32; CHUNK]; MAX_SPEAKERS] {
        let mut plays = [[0.0; CHUNK]; MAX_SPEAKERS];
        let fed = feeds.as_flattened().iter().any(|v| *v != 0.0);
        if !fed && self.still >= self.lines.length {
            return plays;
        }
        let mut heard: [[f32; CHUNK]; N] =
            std::array::from_fn(|i| *self.lines.read(i, at, delays[i].0));
        fade(&mut heard, moves, &mut self.below, now, &more, count);
        // Each speaker plays a sum of its own, and past as many as there are delays, one of those.
        for (s, plays) in plays.iter_mut().enumerate().skip(N) {
            *plays = heard[s - N];
        }
        mix(&mut heard);
        plays[..N.min(MAX_SPEAKERS)].copy_from_slice(&heard[..N.min(MAX_SPEAKERS)]);
        let nothing = heard.as_flattened().iter().all(|v| v.abs() < 1e-8);
        self.still = if nothing && !fed {
            self.still + count
        } else {
            0
        };
        for (i, (heard, (_, sign))) in heard.iter().zip(delays).enumerate() {
            let feed = &feeds[i % TURNS_IN];
            let mut one = [0.0; CHUNK];
            for t in 0..CHUNK {
                // Numbers too small to keep their precision are slow.
                one[t] = heard[t] + feed[t] * sign + 1e-20;
            }
            self.lines.write(i, at, &one, count);
        }
        plays
    }
}

/// The networks of a sound.
struct Pair {
    short: Around<{ SHORT.len() }>,
    long: Around<{ LONG.len() }>,
}

impl Pair {
    fn clear(&mut self) {
        self.short.clear();
        self.long.clear();
    }

    /// In which networks anything still goes around.
    fn sounds(&self) -> [bool; NETWORKS] {
        let Self { short, long } = self;
        [
            short.still < short.lines.length,
            long.still < long.lines.length,
        ]
    }

    /// Makes the next `count` samples from `at` on, as loud as `from` says and by `step` of the way to `to`
    /// more every [`STRIDE`], from `start` of it on. Returns what each network plays of them.
    #[inline(always)]
    fn advance(
        &mut self,
        delays: &Delays,
        [from, to]: [&Losses; 2],
        [start, step]: [f32; 2],
        feeds: &[[[f32; CHUNK]; TURNS_IN]; NETWORKS],
        at: usize,
        count: usize,
    ) -> [[[f32; CHUNK]; MAX_SPEAKERS]; NETWORKS] {
        let moves = &delays.fading.moves;
        let losses = ramps(&from.short, &to.short, start, step);
        let short = (self.short).advance(&delays.short, moves, losses, &feeds[0], at, count);
        let losses = ramps(&from.long, &to.long, start, step);
        let long = (self.long).advance(&delays.long, moves, losses, &feeds[1], at, count);
        [short, long]
    }
}

/// What a sound that is over leaves: what still goes around in its networks.
pub(crate) struct Rest {
    pair: Box<Pair>,
    /// Its next sample, and the blocks until it is too quiet to hear.
    at: usize,
    blocks: usize,
    losses: Losses,
    /// By network, how loud each speaker plays it.
    speakers: [[f32; MAX_SPEAKERS]; NETWORKS],
}

impl Rest {
    /// Adds the next block of it to `out`.
    #[inline(always)]
    fn play(&mut self, delays: &Delays, out: &mut [f32], channels: usize) {
        let nothing = [[[0.0; CHUNK]; TURNS_IN]; NETWORKS];
        for out in out.chunks_mut(CHUNK * channels) {
            let count = out.len() / channels;
            let losses = [&self.losses; 2];
            let lines = (self.pair).advance(delays, losses, [0.0; 2], &nothing, self.at, count);
            let mut mixed = [[0.0; CHUNK]; MAX_SPEAKERS];
            let mixed = &mut mixed[..delays.speakers.len()];
            let loud = [self.speakers, [[0.0; MAX_SPEAKERS]; NETWORKS]];
            play_networks(mixed, loud, &lines);
            to_speakers(&delays.speakers, mixed, out, channels);
            self.at = self.at.wrapping_add(count);
        }
    }

    /// The most that a band of `other` fades faster or slower, as a share.
    fn differs(&self, other: &Self) -> f32 {
        let both = (self.pair.sounds().into_iter()).zip(other.pair.sounds());
        (both.zip(self.losses.rates.iter().zip(&other.losses.rates)))
            .filter(|((a, b), _)| *a && *b)
            .flat_map(|(_, (a, b))| a.iter().zip(b))
            .fold(0.0, |most, (a, b)| most.max((a - b).abs() / a.max(*b)))
    }
}

/// What sounds that are over left behind.
#[derive(Default)]
pub(crate) struct Left {
    rests: Vec<Rest>,
}

impl Left {
    /// Whether any of it is still to play.
    pub(crate) fn sounds(&self) -> bool {
        !self.rests.is_empty()
    }

    /// Takes `rest` in, which goes on from the next block on.
    pub(crate) fn take(&mut self, delays: &Delays, rest: Rest) {
        let full = self.rests.len() >= LEFT;
        let nearest = (self.rests.iter_mut())
            .map(|kept| (kept.differs(&rest), kept))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        match nearest {
            Some((differs, kept)) if full || differs <= ALIKE_FADES => {
                let [short, long] = kept.pair.sounds();
                // A network where nothing goes around yet becomes the other's.
                if !short {
                    kept.losses.short = rest.losses.short;
                    (kept.losses.rates[0], kept.speakers[0]) =
                        (rest.losses.rates[0], rest.speakers[0]);
                }
                if !long {
                    kept.losses.long = rest.losses.long;
                    (kept.losses.rates[1], kept.speakers[1]) =
                        (rest.losses.rates[1], rest.speakers[1]);
                }
                let Pair { short, long } = &mut *kept.pair;
                short.add(&delays.short, kept.at, &rest.pair.short, rest.at);
                long.add(&delays.long, kept.at, &rest.pair.long, rest.at);
                kept.blocks = kept.blocks.max(rest.blocks);
                delays.give_back(rest.pair);
            }
            _ => self.rests.push(rest),
        }
    }

    /// Adds a block of it to `out`, which has `channels` channels side by side.
    pub(crate) fn play(&mut self, delays: &Delays, out: &mut [f32], channels: usize) {
        for rest in &mut self.rests {
            dispatch!(delays.simd, _simd => rest.play(delays, out, channels));
            rest.blocks -= 1;
        }
        for over in self.rests.extract_if(.., |r| r.blocks == 0) {
            delays.give_back(over.pair);
        }
    }
}

/// What one source's echoes are made of: its sound of the last moments.
pub(crate) struct Tail {
    /// The source's sound for as long as echoes are traced. All else is made of it.
    dry: Rings<1>,
    split: [[Bands; 2]; 4],
    /// The source's sound in bands, and the tones and what else is made of them.
    bands: Rings<BANDS>,
    tones: Rings<TONES>,
    sounds: Rings<SOUNDS>,
    spread: Rings<TURNS_IN>,
    /// `None` once it was left to others.
    pair: Option<Box<Pair>>,
    /// Samples since anything but silence went into `bands`, and after how many the rings up to
    /// `spread` hold nothing else.
    still: usize,
    empty: usize,
    /// What is below each turn in each echo from afar.
    below_afar: [[f32; AFAR]; TURNS.len()],
    /// The sample to take in next.
    at: usize,
    /// Samples since its first sound.
    age: usize,
    /// Blocks since the last sound went in, and for how many its echoes play.
    silent: usize,
    blocks: usize,
    /// How loud it plays by now, and what is known of that.
    now: Weights,
    known: Known,
}

impl Tail {
    pub(crate) fn new(delays: &Delays) -> Self {
        let longest = |delays: &mut dyn Iterator<Item = usize>| delays.max().unwrap_or(0);
        let starts = delays.starts.iter().copied();
        let bursts = delays.bursts.as_flattened().iter().map(|b| b.0);
        let taps = delays.taps.iter().map(|t| t.0);
        let fed = delays.fed_short.iter().chain(&delays.fed_long).map(|f| f.0);
        let bands = Rings::new(longest(
            &mut starts.chain(delays.networks.iter().map(|n| n.fed_from)),
        ));
        let tones = Rings::new(longest(&mut bursts.into_iter()));
        let sounds = Rings::new(longest(&mut taps.chain(fed)));
        let spread = Rings::new(longest(&mut delays.spread.into_iter()));
        Self {
            dry: Rings::new(
                (Heard::ECHOES as f32 * delays.echo + LATEST * delays.format.rate) as usize,
            ),
            split: Default::default(),
            still: 0,
            // What goes through the all-pass filters is 140 dB down after as many times.
            empty: bands.length + tones.length + sounds.length + 32 * spread.length,
            bands,
            tones,
            sounds,
            spread,
            pair: Some(delays.pair()),
            below_afar: Default::default(),
            at: 0,
            age: 0,
            silent: 0,
            blocks: 0,
            now: Weights::default(),
            known: Known::Nothing,
        }
    }

    /// Whether echoes are still to play.
    pub(crate) fn sounds(&self) -> bool {
        self.silent < self.blocks
    }

    /// Gives away what is left of a sound that is over, once no more than what goes around in its networks
    /// is. Nothing of it is left to play here then.
    pub(crate) fn leave(&mut self, delays: &Delays) -> Option<Rest> {
        let quiet = (self.silent * delays.format.block) as f32 / delays.echo;
        let afar = self
            .now
            .afar
            .iter()
            .any(|a| a.sounds() && quiet < (a.at + 2) as f32);
        // A trace may still come that changes all it was.
        let settled = self.known == Known::Traced || self.age as f32 > LATEST * delays.format.rate;
        if !settled || self.plays_sounds() || afar || !self.sounds() {
            return None;
        }
        let blocks = self.blocks - self.silent;
        self.blocks = 0;
        Some(Rest {
            pair: self.pair.take()?,
            at: self.at,
            blocks,
            losses: self.now.losses.clone(),
            speakers: self.now.networks,
        })
    }

    /// Keeps what it can for the next sound that starts.
    pub(crate) fn give_back(&mut self, delays: &Delays) {
        if let Some(pair) = self.pair.take() {
            delays.give_back(pair);
        }
    }

    /// Forgets the sound taken in so far.
    pub(crate) fn clear(&mut self) {
        if self.age > 0 {
            self.dry.past.fill(0.0);
            self.clear_made();
        }
        self.now = Weights::default();
        self.known = Known::Nothing;
        (self.age, self.blocks) = (0, 0);
    }

    /// Forgets what was made of the sound.
    fn clear_made(&mut self) {
        self.split = Default::default();
        self.bands.past.fill(0.0);
        self.tones.past.fill(0.0);
        self.sounds.past.fill(0.0);
        self.spread.past.fill(0.0);
        if let Some(pair) = &mut self.pair {
            pair.clear();
        }
        self.still = 0;
        self.below_afar = Default::default();
    }

    /// Takes in a block of the source's sound times `gain`, and adds that of its echoes to `out`,
    /// which has `channels` channels side by side. `target` is how loud each delay should be by
    /// now, as far as it is `known`. While nothing is, none plays.
    pub(crate) fn play(
        &mut self,
        delays: &Delays,
        (known, target): (Known, &Weights),
        input: &[f32],
        gain: f32,
        out: &mut [f32],
        channels: usize,
    ) {
        if input.iter().any(|v| *v != 0.0) {
            self.silent = 0;
        } else if self.blocks == 0 {
            return;
        } else {
            self.silent += 1;
        }
        self.blocks = match known {
            Known::Traced => target.blocks,
            // Its own may last as long as any.
            _ => target.blocks.max(delays.longest),
        };
        let start = self.at;
        for (i, input) in input.chunks(CHUNK).enumerate() {
            let mut dry = [0.0; CHUNK];
            (dry.iter_mut().zip(input)).for_each(|(d, v)| *d = v * gain);
            self.dry
                .write(0, start.wrapping_add(i * CHUNK), &dry, input.len());
        }
        let count = input.len();
        let age = self.age;
        self.age += count;
        let none = target.blocks == 0 && self.now.blocks == 0;
        if known == Known::Nothing || none {
            self.known = self.known.max(known);
            self.at = start.wrapping_add(count);
            return;
        }

        let mut from = self.now.clone();
        let late = (LATEST * delays.format.rate) as usize;
        if known > self.known && (self.known == Known::Nothing || age <= late) {
            // The sound so far gets the echoes it would have had, in place of those that it had.
            if self.known != Known::Nothing {
                self.now = from.silent();
                dispatch!(delays.simd, _simd => self.run(delays, &from, count, out, channels));
                self.clear_made();
            }
            self.now = target.clone();
            let again = age.min(late);
            self.at = start.wrapping_sub(again);
            dispatch!(delays.simd, _simd => self.catch_up(delays, target, again));
            from = if age > 0 {
                target.silent()
            } else {
                target.clone()
            };
        } else {
            let share = 1.0 - (-(count as f32) / delays.format.rate / FOLLOW).exp();
            self.now.follow(target, share);
        }
        self.known = self.known.max(known);
        dispatch!(delays.simd, _simd => self.run(delays, &from, count, out, channels));
    }

    /// Goes through the last `count` samples of the sound without playing them.
    #[inline(always)]
    fn catch_up(&mut self, delays: &Delays, weights: &Weights, count: usize) {
        for from in (0..count).step_by(CHUNK) {
            let count = CHUNK.min(count - from);
            self.advance(delays, weights, 0.0, 0.0, count);
            self.at = self.at.wrapping_add(count);
        }
    }

    /// Makes the next `count` samples, and returns what the networks play of them. The rings have
    /// the rest.
    #[inline(always)]
    fn advance(
        &mut self,
        delays: &Delays,
        from: &Weights,
        start: f32,
        step: f32,
        count: usize,
    ) -> [[[f32; CHUNK]; MAX_SPEAKERS]; NETWORKS] {
        let late = |lead: usize| {
            self.dry
                .read(0, self.at, (lead as f32 * delays.echo) as usize)
        };
        let mut dry = *late(self.now.lead);
        if from.lead != self.now.lead {
            for (t, (new, old)) in dry.iter_mut().zip(late(from.lead)).enumerate() {
                let to = start + t as f32 * step / STRIDE as f32;
                *new = old + (*new - old) * to;
            }
        }
        let dry = &dry[..count];
        let nothing = |v: &[f32]| v.iter().all(|v| *v == 0.0);
        if nothing(dry) && nothing(self.split.as_flattened().as_flattened()) {
            self.still = self.still.saturating_add(count);
        } else {
            self.still = 0;
        }
        let mut feeds = [[[0.0f32; CHUNK]; TURNS_IN]; NETWORKS];
        if self.plays_sounds() {
            let mut split = [[0.0; BANDS]; CHUNK];
            delays.split.run(&mut self.split, dry, &mut split);
            settle(self.split.as_flattened_mut().as_flattened_mut());
            for (b, band) in by_sound(&split).iter().enumerate() {
                self.bands.write(b, self.at, band, count);
            }
            let [now, more] = ramps(&from.sounds, &self.now.sounds, start, step);
            let tone = |s: usize, start: usize| {
                let mut tone = [0.0; CHUNK];
                let bands = std::array::from_fn(|b| self.bands.read(b, self.at, start));
                add(&mut tone, &now[s], &more[s], &bands);
                tone
            };
            for (s, (burst, start)) in delays.bursts.iter().zip(delays.starts).enumerate() {
                self.tones.write(s, self.at, &tone(s, start), count);
                let sounds = burst.each_ref().map(|b| self.tones.read(s, self.at, b.0));
                let mut one = [0.0; CHUNK];
                add(&mut one, &burst.map(|b| b.1), &[0.0; BURST], &sounds);
                self.sounds.write(s, self.at, &one, count);
            }
            for (n, network) in delays.networks.iter().enumerate() {
                let one = tone(TONES + n, network.fed_from);
                self.sounds.write(TONES + n, self.at, &one, count);
            }
            let sounds = |n: usize, delay: usize| self.sounds.read(TONES + n, self.at, delay);
            for (i, feed) in feeds[0].iter_mut().enumerate() {
                let fed = part_of::<_, { FED_SHORT / TURNS_IN }>(&delays.fed_short, i);
                add(
                    feed,
                    &fed.map(|f| f.1),
                    &[0.0; _],
                    &fed.map(|f| sounds(0, f.0)),
                );
            }
            for (i, feed) in feeds[1].iter_mut().enumerate() {
                let fed = part_of::<_, { FED_LONG / TURNS_IN }>(&delays.fed_long, i);
                add(
                    feed,
                    &fed.map(|f| f.1),
                    &[0.0; _],
                    &fed.map(|f| sounds(1, f.0)),
                );
                let late = *self.spread.read(i, self.at, delays.spread[i]);
                let mut one = [0.0; CHUNK];
                for t in 0..CHUNK {
                    one[t] = feed[t] + late[t] * SPREAD_GAIN;
                    feed[t] = late[t] - one[t] * SPREAD_GAIN;
                }
                self.spread.write(i, self.at, &one, count);
            }
        }
        (self.pair.get_or_insert_with(|| delays.pair())).advance(
            delays,
            [&from.losses, &self.now.losses],
            [start, step],
            &feeds,
            self.at,
            count,
        )
    }

    /// Whether `sounds` has anything to play.
    fn plays_sounds(&self) -> bool {
        self.still < self.empty
    }

    /// Plays the next `samples` into `out`, from as loud as `from` says to as loud as `now` does.
    #[inline(always)]
    fn run(
        &mut self,
        delays: &Delays,
        from: &Weights,
        samples: usize,
        out: &mut [f32],
        channels: usize,
    ) {
        let speakers = &delays.speakers;
        let step = STRIDE as f32 / samples as f32;
        for (c, out) in out.chunks_mut(CHUNK * channels).enumerate() {
            let count = CHUNK.min(samples - c * CHUNK);
            let start = (c * CHUNK) as f32 / samples as f32;
            let lines = self.advance(delays, from, start, step, count);
            let mut mixed = [[0.0f32; CHUNK]; MAX_SPEAKERS];
            let mixed = &mut mixed[..speakers.len()];
            // The first echoes.
            if self.plays_sounds() {
                let sounds: [_; TAPS] = std::array::from_fn(|k| {
                    (self.sounds).read(k / (EACH * ALIKE), self.at, delays.taps[k].0)
                });
                let [old, new] = [from, &self.now].map(|w| w.taps.each_ref());
                play_from(mixed, old, new, start, step, &sounds);
            }

            if from.afar.iter().chain(&self.now.afar).any(Late::sounds) {
                let mut heard = (self.now.afar)
                    .map(|a| *(self.dry).read(0, self.at, (a.at as f32 * delays.echo) as usize));
                let [old, new] = [from, &self.now].map(|w| w.afar.each_ref());
                let [now, more] =
                    ramps(&old.map(|a| a.shares), &new.map(|a| a.shares), start, step);
                let moves = &delays.fading.moves;
                let below = &mut self.below_afar;
                fade(
                    &mut heard,
                    moves,
                    below,
                    turned(&now),
                    &turned(&more),
                    count,
                );
                settle(below.as_flattened_mut());
                let [old, new] = [old, new].map(|a| a.map(|a| &a.speakers));
                play_from(mixed, old, new, start, step, &heard.each_ref());
            }

            // And those that go around.
            let loud = ramps(&from.networks, &self.now.networks, start, step);
            play_networks(mixed, loud, &lines);
            to_speakers(speakers, mixed, out, channels);
            self.at = self.at.wrapping_add(count);
        }
    }
}

/// Ends what filters keep of a sound that is long over. Numbers too small to keep their precision are slow.
#[inline(always)]
pub(crate) fn settle(kept: &mut [f32]) {
    for v in kept {
        *v = if v.abs() < 1e-15 { 0.0 } else { *v };
    }
}

/// Plays what each of the networks plays in `lines`, as loud as the first of `loud` says, and the second
/// more every [`STRIDE`].
#[inline(always)]
fn play_networks(
    mixed: &mut [[f32; CHUNK]],
    [now, more]: [[[f32; MAX_SPEAKERS]; NETWORKS]; 2],
    lines: &[[[f32; CHUNK]; MAX_SPEAKERS]; NETWORKS],
) {
    for (n, lines) in lines.iter().enumerate() {
        for (s, (mixed, one)) in mixed.iter_mut().zip(lines).enumerate() {
            add(mixed, &[now[n][s]], &[more[n][s]], &[one]);
        }
    }
}

/// Adds what each of `speakers` plays to its channel of `out`.
#[inline(always)]
fn to_speakers(speakers: &[Speaker], mixed: &[[f32; CHUNK]], out: &mut [f32], channels: usize) {
    for (speaker, mixed) in speakers.iter().zip(mixed) {
        for (o, v) in (out.iter_mut().skip(speaker.channel).step_by(channels)).zip(mixed) {
            *o += *v;
        }
    }
}

/// Plays `sounds` from each speaker, from `start` of the way between as loud as `old` and `new` on, and
/// by `step` of it every [`STRIDE`].
#[inline(always)]
fn play_from<const N: usize>(
    mixed: &mut [[f32; CHUNK]],
    old: [&[f32; MAX_SPEAKERS]; N],
    new: [&[f32; MAX_SPEAKERS]; N],
    start: f32,
    step: f32,
    sounds: &[&[f32; CHUNK]; N],
) {
    for (s, mixed) in mixed.iter_mut().enumerate() {
        let by: [f32; N] = std::array::from_fn(|n| new[n][s] - old[n][s]);
        let now = std::array::from_fn(|n| old[n][s] + by[n] * start);
        add(mixed, &now, &by.map(|b| b * step), sounds);
    }
}

fn turned<const N: usize, const M: usize>(rows: &[[f32; N]; M]) -> [[f32; M]; N] {
    std::array::from_fn(|n| std::array::from_fn(|m| rows[m][n]))
}

/// Leaves of `lines` the [`Shares`] that `now` says, and `more` every [`STRIDE`].
#[inline(always)]
fn fade<const N: usize>(
    lines: &mut [[f32; CHUNK]; N],
    moves: &[f32; TURNS.len()],
    below: &mut [[f32; N]; TURNS.len()],
    mut now: [[f32; N]; PARTS],
    more: &[[f32; N]; PARTS],
    count: usize,
) {
    for g in 0..count.div_ceil(STRIDE) {
        for t in g * STRIDE..count.min((g + 1) * STRIDE) {
            let x: [f32; N] = std::array::from_fn(|i| lines[i][t]);
            let mut left = [0.0; N];
            for i in 0..N {
                left[i] = x[i] * now[0][i];
            }
            for k in 0..TURNS.len() {
                for i in 0..N {
                    below[k][i] += (x[i] - below[k][i]) * moves[k];
                    left[i] += below[k][i] * now[k + 1][i];
                }
            }
            for i in 0..N {
                lines[i][t] = left[i];
            }
        }
        advance(&mut now, more);
    }
}

/// Turns samples of every sound into sounds.
#[inline(always)]
fn by_sound<const N: usize>(samples: &[[f32; N]; CHUNK]) -> [[f32; CHUNK]; N] {
    let mut sounds = [[0.0; CHUNK]; N];
    for g in 0..STRIDES {
        // A few at a time, which vector units do at once.
        for (n, sound) in sounds.iter_mut().enumerate() {
            for t in 0..STRIDE {
                sound[g * STRIDE + t] = samples[g * STRIDE + t][n];
            }
        }
    }
    sounds
}

/// Adds each of `sounds` to `mixed`, as loud as `now` and by `more` every [`STRIDE`].
#[inline(always)]
fn add<const N: usize>(
    mixed: &mut [f32; CHUNK],
    now: &[f32; N],
    more: &[f32; N],
    sounds: &[&[f32; CHUNK]; N],
) {
    for g in 0..STRIDES {
        let mut sum = [0.0; STRIDE];
        for n in 0..N {
            let gain = now[n] + more[n] * g as f32;
            for t in 0..STRIDE {
                sum[t] += sounds[n][g * STRIDE + t] * gain;
            }
        }
        for t in 0..STRIDE {
            mixed[g * STRIDE + t] += sum[t];
        }
    }
}

/// What the lines of a network hear of each other: a Hadamard matrix, which keeps the energy.
#[inline(always)]
fn mix<const N: usize, const M: usize>(lines: &mut [[f32; N]; M]) {
    let mut half = 1;
    while half < M {
        for pair in lines.chunks_exact_mut(2 * half) {
            let (a, b) = pair.split_at_mut(half);
            for (a, b) in a.iter_mut().zip(b) {
                for t in 0..N {
                    (a[t], b[t]) = (a[t] + b[t], a[t] - b[t]);
                }
            }
        }
        half *= 2;
    }
    let even = (M as f32).sqrt().recip();
    lines.as_flattened_mut().iter_mut().for_each(|v| *v *= even);
}

#[cfg(test)]
pub(crate) mod tests {
    use std::f32::consts::SQRT_2;

    use realfft::RealFftPlanner;
    use realfft::num_complex::Complex32;

    use super::*;

    pub(crate) const FORMAT: Format = Format {
        rate: 48_000.0,
        block: 1024,
    };

    /// Two speakers, 30 degrees to either side of the front.
    pub(crate) fn stereo(format: Format) -> Delays {
        let speaker = |channel, x| Speaker {
            channel,
            direction: Vec3::new(x, 0.0, 0.75f32.sqrt()),
        };
        Delays::new(format, 0.01, vec![speaker(0, -0.5), speaker(1, 0.5)])
    }

    /// Echoes that fade by 60 dB in `seconds`, with the energy `bands` in the first 10 ms.
    pub(crate) fn fading(seconds: f32, bands: [f32; BANDS]) -> Vec<SoundEcho> {
        let echo = |i| {
            let left = 1e-6f32.powf((i as f32 + 0.5) * 0.01 / seconds);
            SoundEcho {
                energy: bands.map(|e| e * left),
                arrival: Vec3::ZERO,
            }
        };
        (0..200).map(echo).collect()
    }

    fn weights(delays: &Delays, echoes: &[SoundEcho]) -> Weights {
        let mut weights = Weights::default();
        delays.weigh(echoes.iter().copied(), |d| d, &mut weights);
        weights
    }

    /// What a click sounds like by channel, with what `known` says of each block.
    fn click_through<'a>(
        delays: &Delays,
        known: impl Fn(usize) -> (Known, &'a Weights),
    ) -> [Vec<f32>; 2] {
        let mut tail = Tail::new(delays);
        let mut input = vec![0.0; delays.format.block];
        input[0] = 1.0;
        let mut out = [Vec::new(), Vec::new()];
        let mut mixed = vec![0.0; 2 * delays.format.block];
        for block in 0.. {
            mixed.fill(0.0);
            tail.play(delays, known(block), &input, 1.0, &mut mixed, 2);
            input[0] = 0.0;
            for frame in mixed.as_chunks::<2>().0 {
                out[0].push(frame[0]);
                out[1].push(frame[1]);
            }
            if !tail.sounds() {
                break;
            }
        }
        out
    }

    /// What a click sounds like in `echoes`, by channel.
    fn click(delays: &Delays, echoes: &[SoundEcho]) -> [Vec<f32>; 2] {
        let weights = weights(delays, echoes);
        click_through(delays, |_| (Known::Traced, &weights))
    }

    /// The energy from the 10 ms `from` on to those before `to`, a click's being 1.
    fn heard([left, right]: &[Vec<f32>; 2], from: usize, to: usize) -> f32 {
        let sum = |s: &[f32]| s[from * 480..to * 480].iter().map(|v| v * v).sum::<f32>();
        sum(left) + sum(right)
    }

    /// The same, as it was traced.
    fn traced(echoes: &[SoundEcho], from: usize, to: usize) -> f32 {
        let all = echoes[from..to].iter().flat_map(|e| e.energy);
        all.sum::<f32>() / BANDS as f32
    }

    /// The energy by band of `sound`, a click's being 1 in each.
    fn energy(sound: &[f32], rate: f32) -> [f32; BANDS] {
        let transform = RealFftPlanner::new().plan_fft_forward(sound.len());
        let mut spectrum = transform.make_output_vec();
        transform
            .process(&mut sound.to_vec(), &mut spectrum)
            .unwrap();
        std::array::from_fn(|b| {
            let bin = LOWEST * (b as f32).exp2() * sound.len() as f32 / rate;
            let band = &spectrum[(bin * 0.8) as usize..=(bin * 1.25) as usize];
            band.iter().map(Complex32::norm_sqr).sum::<f32>() / band.len() as f32
        })
    }

    fn decibels(a: f32, b: f32) -> f32 {
        10.0 * (a / b).log10()
    }

    #[test]
    fn a_click_echoes_with_the_energy_it_was_traced_with() {
        for block in [480, 1024] {
            let format = Format { block, ..FORMAT };
            let bands = std::array::from_fn(|b| 0.01 * (-(b as f32) / 2.0).exp2());
            let echoes = fading(0.8, bands);
            let [left, right] = click(&stereo(format), &echoes);
            // The first echoes alone, with what goes around, and that alone.
            for (from, to) in [(2, 7), (7, 20), (20, 40), (40, 60)] {
                let range = (from * 480)..(to * 480);
                let (l, r) = (
                    energy(&left[range.clone()], 48e3),
                    energy(&right[range], 48e3),
                );
                // Lower bands have too few waves in so short a time to tell.
                for b in 2..BANDS {
                    let traced: f32 = echoes[from..to].iter().map(|e| e.energy[b]).sum();
                    let off = decibels(l[b] + r[b], traced);
                    assert!(
                        off.abs() < 3.0,
                        "{block}: {from}0 to {to}0 ms, band {b}: {off} dB off"
                    );
                }
            }
            let all = energy(&left, 48e3)
                .into_iter()
                .zip(energy(&right, 48e3))
                .map(|(l, r)| l + r);
            for (b, all) in all.enumerate().skip(2) {
                let off = decibels(all, echoes.iter().map(|e| e.energy[b]).sum());
                assert!(off.abs() < 1.5, "{block}: band {b}: {off} dB off");
            }
        }
    }

    #[test]
    fn echoes_come_from_where_they_arrive() {
        let delays = stereo(FORMAT);
        let mut echoes = fading(0.8, [0.01; BANDS]);
        for (toward, wanted) in [(Vec3::X, 12.0), (Vec3::NEG_X, -12.0), (Vec3::NEG_Z, 0.0)] {
            for e in &mut echoes {
                e.arrival = toward * 0.9 * e.energy.iter().sum::<f32>();
            }
            let sum = |s: &[f32]| s.iter().map(|v| v * v).sum::<f32>();
            let [left, right] = click(&delays, &echoes);
            let apart = decibels(sum(&right), sum(&left));
            if wanted == 0.0 {
                assert!(apart.abs() < 1.0, "from behind: {apart} dB to the right");
            } else {
                assert!(
                    apart / wanted > 1.0,
                    "from {toward}: {apart} dB to the right"
                );
            }
        }
    }

    /// Bands that start and fade far apart, as in a hall behind a wall.
    fn uneven() -> Vec<SoundEcho> {
        let each: [_; BANDS] = std::array::from_fn(|b| {
            let seconds = [3.0, 3.0, 2.8, 2.6, 2.4, 2.0, 1.4, 0.8][b];
            fading(seconds, [0.01 * 0.25f32.powi(b as i32); BANDS])
        });
        (0..Heard::ECHOES)
            .map(|i| SoundEcho {
                energy: std::array::from_fn(|b| each[b][i].energy[b]),
                ..each[0][i]
            })
            .collect()
    }

    #[test]
    fn each_band_fades_on_its_own() {
        let echoes = uneven();
        let [left, right] = click(&stereo(FORMAT), &echoes);
        for (from, to) in [(2, 12), (20, 40), (60, 100)] {
            let range = (from * 480)..(to * 480);
            let (l, r) = (
                energy(&left[range.clone()], 48e3),
                energy(&right[range], 48e3),
            );
            for b in 2..BANDS {
                let traced: f32 = echoes[from..to].iter().map(|e| e.energy[b]).sum();
                let off = decibels(l[b] + r[b], traced);
                // What ends where it is cut off hides what is far quieter than the rest.
                assert!(
                    off.abs() < 4.0 || traced < 1e-4 * l[0].max(r[0]),
                    "{from}0 to {to}0 ms, band {b}: {off} dB off"
                );
            }
        }
    }

    /// What sounds leave when they are over plays on as if they had kept it, and goes around together where
    /// it fades alike.
    #[test]
    fn echoes_outlast_their_sounds_together() {
        let delays = stereo(FORMAT);
        let weights = [3.0, 3.1, 1.0].map(|s| weights(&delays, &fading(s, [0.01; BANDS])));
        let play = |leaves: bool| {
            let mut tails: Vec<_> = weights.iter().map(|_| Tail::new(&delays)).collect();
            let mut left = Left::default();
            let (mut heard, mut most, mut alone) = (Vec::new(), 0, 0);
            for block in 0..80 {
                let mut out = [0.0; 2 * 1024];
                for (i, (tail, weights)) in tails.iter_mut().zip(&weights).enumerate() {
                    let mut input = [0.0; 1024];
                    input[0] = f32::from(block == 4 * i);
                    tail.play(&delays, (Known::Traced, weights), &input, 1.0, &mut out, 2);
                }
                left.play(&delays, &mut out, 2);
                heard.extend(out);
                for tail in tails.iter_mut().filter(|_| leaves) {
                    if let Some(rest) = tail.leave(&delays) {
                        left.take(&delays, rest);
                    }
                }
                most = most.max(left.rests.len());
                alone = tails.iter().filter(|t| t.sounds()).count();
            }
            (heard, most, alone)
        };
        let ((kept, ..), (heard, most, alone)) = (play(false), play(true));
        assert_eq!((most, alone), (2, 0));
        let sum = |s: &[f32]| s.iter().map(|v| v * v).sum::<f32>();
        for (kept, heard) in kept.chunks(20 * 1024).zip(heard.chunks(20 * 1024)) {
            let off: Vec<_> = kept.iter().zip(heard).map(|(a, b)| a - b).collect();
            let off = decibels(sum(&off), sum(kept));
            assert!(off < -20.0, "{off} dB beside what each would have played");
        }
    }

    /// What comes to a place where one network is silent fades there as it did.
    #[test]
    fn echoes_share_a_place_with_one_that_lacks_a_network() {
        let delays = stereo(FORMAT);
        let quiet = fading(6.0, [1e-8; BANDS]);
        let slow = fading(6.0, [1e-5; BANDS]);
        let mut both = fading(0.5, [1e-2; BANDS]);
        for (e, slow) in both.iter_mut().zip(&slow) {
            (e.energy.iter_mut().zip(slow.energy)).for_each(|(e, s)| *e += s);
        }
        let rest = |echoes: &[SoundEcho]| {
            let weights = weights(&delays, echoes);
            let mut tail = Tail::new(&delays);
            let mut blocks = (0..100).filter_map(|block| {
                let mut input = [0.0; 1024];
                input[0] = f32::from(block == 0);
                let mut out = [0.0; 2 * 1024];
                tail.play(&delays, (Known::Traced, &weights), &input, 1.0, &mut out, 2);
                tail.leave(&delays)
            });
            blocks.next().unwrap()
        };
        let energy = |rests: Vec<Rest>| {
            let mut left = Left::default();
            rests.into_iter().for_each(|r| left.take(&delays, r));
            assert_eq!(left.rests.len(), 1);
            let mut out = [0.0; 2 * 1024];
            left.play(&delays, &mut out, 2);
            out.iter().map(|v| v * v).sum::<f32>()
        };
        let alone = energy(vec![rest(&both)]);
        let off = decibels(energy(vec![rest(&quiet), rest(&both)]), alone);
        assert!(off.abs() < 0.5, "{off} dB off");
    }

    #[test]
    fn long_rooms_echo_long() {
        let delays = stereo(FORMAT);
        // A band that falls all at once says nothing about the others.
        let mut steep = fading(1.5, [0.01; BANDS]);
        for e in &mut steep[EARLY + 1..] {
            e.energy[3] *= 0.03;
        }
        for (echoes, least) in [(fading(18.0, [0.01; BANDS]), 17.0), (steep, 1.2)] {
            let blocks = weights(&delays, &echoes).blocks;
            let seconds = blocks as f32 * 1024.0 / FORMAT.rate;
            assert!(seconds > least, "{seconds} s");
        }
    }

    /// In a room that echoes for long, no pitch stands out of those around it.
    #[test]
    fn long_rooms_have_no_pitch() {
        let delays = stereo(FORMAT);
        let [left, _] = click(&delays, &fading(15.0, [0.01; BANDS]));
        let length = 1 << 18;
        let transform = RealFftPlanner::new().plan_fft_forward(length);
        let mut spectrum = transform.make_output_vec();
        transform
            .process(&mut left[..length].to_vec(), &mut spectrum)
            .unwrap();
        for hz in [125.0, 500.0] {
            let bin = hz * length as f32 / FORMAT.rate;
            let octave = &spectrum[(bin * FRAC_1_SQRT_2) as usize..(bin * SQRT_2) as usize];
            let powers = || octave.iter().map(Complex32::norm_sqr);
            let mean = powers().sum::<f32>() / octave.len() as f32;
            // Noise has about 10 dB.
            let stands = decibels(powers().fold(0.0, f32::max), mean);
            assert!(stands < 15.0, "{stands} dB around {hz} Hz");
        }
    }

    /// In one that doesn't, a held note stays as loud as it is.
    #[test]
    fn a_note_holds_in_short_rooms() {
        let delays = stereo(FORMAT);
        let weights = weights(&delays, &fading(1.0, [0.01; BANDS]));
        let mut tail = Tail::new(&delays);
        let levels = [0; 150].map(|_| {
            // 21 periods.
            let input: [f32; 1024] =
                std::array::from_fn(|t| (TAU * 21.0 * t as f32 / 1024.0).sin());
            let mut out = [0.0; 2048];
            tail.play(&delays, (Known::Traced, &weights), &input, 1.0, &mut out, 2);
            out.iter().map(|v| v * v).sum::<f32>()
        });
        let held = &levels[75..];
        let least = held.iter().copied().fold(f32::MAX, f32::min);
        let most = held.iter().copied().fold(0.0, f32::max);
        assert!(decibels(most, least) < 0.5, "{least} to {most}");
    }

    /// Behind an open door echoes get louder at first, and those that last are as loud as traced.
    #[test]
    fn echoes_that_build_up_stay_as_loud() {
        let mut echoes = fading(4.0, [0.01; BANDS]);
        for (i, e) in echoes[..20].iter_mut().enumerate() {
            e.energy = e.energy.map(|v| v * (i as f32 + 1.0) / 20.0);
        }
        let played = click(&stereo(FORMAT), &echoes);
        for (from, to) in [(5, 24), (24, 60), (60, 150)] {
            let by_band =
                (played.iter()).flat_map(|s| energy(&s[from * 480..to * 480], FORMAT.rate));
            let heard = by_band.sum::<f32>() / BANDS as f32;
            let off = decibels(heard, traced(&echoes, from, to));
            assert!(off.abs() < 1.2, "{from}0 to {to}0 ms: {off} dB off");
        }
    }

    /// Echoes that nothing comes before, or that come long after the rest, play when they were traced.
    #[test]
    fn echoes_from_afar_come_late() {
        let delays = stereo(FORMAT);
        for (room, from, to) in [
            (fading(0.1, [0.01; BANDS]), 119, 122),
            (fading(0.3, [0.01; BANDS]), 60, 75),
            (fading(0.3, [0.0; BANDS]), 13, 14),
            (fading(0.3, [0.0; BANDS]), 60, 80),
        ] {
            let mut echoes = room;
            for e in &mut echoes[from..to] {
                e.energy = [1e-4; BANDS];
            }
            let played = click(&delays, &echoes);
            let (before, after) = (from - 3, to + 4);
            let off = decibels(
                heard(&played, before, after),
                traced(&echoes, before, after),
            );
            assert!(off.abs() < 2.0, "{from}0 to {to}0 ms: {off} dB off");
            let off = decibels(
                heard(&played, 0, before),
                traced(&echoes, 0, before).max(1e-6),
            );
            assert!(off < 2.0, "before {from}0 ms: {off} dB off");
        }
    }

    /// The few paths as long as a room echoes carry its energy in lumps, none of which is an echo of
    /// its own.
    #[test]
    fn lumps_are_no_echoes_from_afar() {
        let mut echoes = fading(3.0, [0.01; BANDS]);
        for (i, e) in echoes.iter_mut().enumerate().skip(30) {
            let lump = if i % 12 == 0 { 12.0 } else { 0.0 };
            e.energy = e.energy.map(|e| e * lump);
        }
        let weights = weights(&stereo(FORMAT), &echoes);
        assert!(!weights.afar.iter().any(Late::sounds));
    }

    /// A sound that starts before it was traced echoes on as if it had been.
    #[test]
    fn late_weights_reach_a_sound_that_has_started() {
        let delays = stereo(FORMAT);
        let near = fading(1.5, [0.01; BANDS]);
        let mut far = near.clone();
        far[..10].fill(SILENT);
        let nothing = Weights::default();
        let guessed = weights(&delays, &fading(0.1, [0.001; BANDS]));
        for echoes in [near, far] {
            let own = weights(&delays, &echoes);
            let known = click(&delays, &echoes);
            for (before, late) in [
                ((Known::Nothing, &nothing), 2),
                ((Known::Guessed, &guessed), 2),
                ((Known::Guessed, &guessed), 5),
            ] {
                let played = click_through(&delays, |block| {
                    if block < late {
                        before
                    } else {
                        (Known::Traced, &own)
                    }
                });
                let off = decibels(heard(&played, 20, 80), heard(&known, 20, 80));
                assert!(off.abs() < 1.0, "{late} blocks late: {off} dB off");
            }
        }
    }

    /// An echo from afar stays where it is when others come sooner.
    #[test]
    fn echoes_from_afar_stay() {
        let delays = stereo(FORMAT);
        let mut echoes = fading(0.1, [0.01; BANDS]);
        echoes[60].energy = [1e-3; BANDS];
        let mut later = echoes.clone();
        later[..10].fill(SILENT);
        let [soon, late] = [&echoes, &later].map(|e| weights(&delays, e));
        let played = click_through(&delays, |block| {
            (Known::Traced, if block < 20 { &late } else { &soon })
        });
        let off = decibels(heard(&played, 58, 63), 1e-3);
        assert!(off.abs() < 1.0, "{off} dB off");
    }

    /// However much and often a room changes, its echoes are no louder than in the loudest room.
    #[test]
    fn changes_add_nothing() {
        for rate in [16e3, FORMAT.rate] {
            let delays = stereo(Format { rate, ..FORMAT });
            let mut dead = fading(1.0, [0.01; BANDS]);
            for e in &mut dead[EARLY..] {
                e.energy[5..].fill(0.0);
            }
            // As the first paths trace it, which are short.
            let mut cut = fading(1.0, [0.01; BANDS]);
            for (i, e) in cut[EARLY..].iter_mut().enumerate() {
                e.energy = e.energy.map(|e| e * 0.3f32.powi(i as i32));
            }
            let rooms = [
                fading(1.0, [0.01; BANDS]),
                cut,
                dead,
                uneven(),
                fading(0.05, [0.01; BANDS]),
                Vec::new(),
            ]
            .map(|room| weights(&delays, &room));
            let mut random = Random(1);
            let mut play = |room: &mut dyn FnMut(usize) -> usize| {
                let mut tail = Tail::new(&delays);
                let mut most = 0.0f32;
                for block in 0..200 {
                    let input: Vec<f32> = (0..1024).map(|_| random.sign()).collect();
                    let mut out = [0.0; 2048];
                    let weights = (Known::Traced, &rooms[room(block)]);
                    tail.play(&delays, weights, &input, 1.0, &mut out, 2);
                    let loud = out.iter().map(|v| v * v).sum::<f32>();
                    assert!(loud.is_finite());
                    most = most.max(loud);
                }
                most
            };
            let steady = play(&mut |_| 0);
            for every in [1, 7] {
                let changing = play(&mut |block| block / every % 6);
                assert!(
                    changing < 1.5 * steady,
                    "{rate} Hz: {changing} beside {steady}"
                );
            }
        }
    }
}
