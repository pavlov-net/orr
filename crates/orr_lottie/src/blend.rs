//! Compositing of colors, as the W3C's Compositing and Blending Level 1 defines it, on sRGB
//! encoded values, which 2D players composite in.

/// How a color combines with those under it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Hue,
    Saturation,
    Color,
    Luminosity,
    Add,
}

type Rgb = [f64; 3];

/// Not premultiplied, sRGB encoded.
pub(crate) type Rgba = [f64; 4];

/// Rec.709's luma weights, which Lottie's luma mattes name.
pub(crate) fn luma([r, g, b]: Rgb) -> f64 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// The luminosity of the non-separable blend modes.
fn lum([r, g, b]: Rgb) -> f64 {
    0.3 * r + 0.59 * g + 0.11 * b
}

fn sat(c: Rgb) -> f64 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

fn set_lum(c: Rgb, l: f64) -> Rgb {
    let d = l - lum(c);
    let c = c.map(|v| v + d);
    let (lo, hi) = (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]));
    c.map(|v| {
        if lo < 0.0 {
            l + (v - l) * l / (l - lo)
        } else if hi > 1.0 {
            l + (v - l) * (1.0 - l) / (hi - l)
        } else {
            v
        }
    })
}

fn set_sat(c: Rgb, s: f64) -> Rgb {
    let lo = c[0].min(c[1]).min(c[2]);
    let range = sat(c);
    if range == 0.0 {
        return [0.0; 3];
    }
    c.map(|v| (v - lo) * s / range)
}

impl BlendMode {
    pub(crate) fn from_id(id: f64) -> Option<Self> {
        const MODES: [BlendMode; 17] = [
            BlendMode::Normal,
            BlendMode::Multiply,
            BlendMode::Screen,
            BlendMode::Overlay,
            BlendMode::Darken,
            BlendMode::Lighten,
            BlendMode::ColorDodge,
            BlendMode::ColorBurn,
            BlendMode::HardLight,
            BlendMode::SoftLight,
            BlendMode::Difference,
            BlendMode::Exclusion,
            BlendMode::Hue,
            BlendMode::Saturation,
            BlendMode::Color,
            BlendMode::Luminosity,
            BlendMode::Add,
        ];
        MODES
            .into_iter()
            .enumerate()
            .find_map(|(i, m)| (i as f64 == id).then_some(m))
    }

    /// The blend of source `s` over backdrop `b`.
    fn blend(self, b: Rgb, s: Rgb) -> Rgb {
        let each = |f: fn(f64, f64) -> f64| std::array::from_fn(|i| f(b[i], s[i]));
        fn hard_light(b: f64, s: f64) -> f64 {
            if s <= 0.5 {
                b * 2.0 * s
            } else {
                screen(b, 2.0 * s - 1.0)
            }
        }
        fn screen(b: f64, s: f64) -> f64 {
            b + s - b * s
        }
        match self {
            Self::Normal | Self::Add => s,
            Self::Multiply => each(|b, s| b * s),
            Self::Screen => each(screen),
            Self::Overlay => each(|b, s| hard_light(s, b)),
            Self::Darken => each(f64::min),
            Self::Lighten => each(f64::max),
            Self::ColorDodge => each(|b, s| {
                if b == 0.0 {
                    0.0
                } else if s >= 1.0 {
                    1.0
                } else {
                    (b / (1.0 - s)).min(1.0)
                }
            }),
            Self::ColorBurn => each(|b, s| {
                if b >= 1.0 {
                    1.0
                } else if s <= 0.0 {
                    0.0
                } else {
                    1.0 - ((1.0 - b) / s).min(1.0)
                }
            }),
            Self::HardLight => each(hard_light),
            Self::SoftLight => each(|b, s| {
                if s <= 0.5 {
                    b - (1.0 - 2.0 * s) * b * (1.0 - b)
                } else {
                    let d = if b <= 0.25 {
                        ((16.0 * b - 12.0) * b + 4.0) * b
                    } else {
                        b.sqrt()
                    };
                    b + (2.0 * s - 1.0) * (d - b)
                }
            }),
            Self::Difference => each(|b, s| (b - s).abs()),
            Self::Exclusion => each(|b, s| b + s - 2.0 * b * s),
            Self::Hue => set_lum(set_sat(s, sat(b)), lum(b)),
            Self::Saturation => set_lum(set_sat(b, sat(s)), lum(b)),
            Self::Color => set_lum(s, lum(b)),
            Self::Luminosity => set_lum(b, lum(s)),
        }
    }

    /// `s` composited over `b`.
    pub(crate) fn over(self, b: Rgba, s: Rgba) -> Rgba {
        let ([br, bg, bb, ba], [sr, sg, sb, sa]) = (b, s);
        if self == Self::Add {
            // CSS's plus-lighter.
            let a = (sa + ba).min(1.0);
            if a == 0.0 {
                return [0.0; 4];
            }
            let c = |s: f64, b: f64| (s * sa + b * ba).min(1.0) / a;
            return [c(sr, br), c(sg, bg), c(sb, bb), a].map(|v| v.min(1.0));
        }
        let a = sa + ba * (1.0 - sa);
        if a == 0.0 {
            return [0.0; 4];
        }
        let mixed = self.blend([br, bg, bb], [sr, sg, sb]);
        let c = |i: usize| {
            let source = (1.0 - ba) * s[i] + ba * mixed[i];
            (sa * source + (1.0 - sa) * ba * b[i]) / a
        };
        [c(0), c(1), c(2), a]
    }
}
