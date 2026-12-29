//! The Slang decoders against orr_pack's encoders: normal, tangent and mesh page codes, scalar
//! words and packed colors.

use bytemuck::Zeroable;
use orr_math::DVec4;
use orr_pack::mesh::{self, Cluster, MeshHeader, PageHeader, PageView};
use orr_shaders::abi::METAL_TRIANGLE_BITS;
use shader_math::stats::Rng;
use shader_math::*;

/// Unit vectors that sit on the octahedral map's folds and edges, then random ones.
fn normals(count: usize) -> Vec<[f32; 3]> {
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let mut out = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [-0.0, -0.0, 1.0],
        [-0.0, 0.0, -1.0],
        [s, s, 0.0],
        [-s, s, 0.0],
        [s, 0.0, -s],
        [0.0, -s, -s],
    ];
    let mut rng = Rng::new(1);
    out.extend((0..count).map(|_| rng.unit()));
    out
}

#[test]
fn oct_normal_and_tangent_codes_match_orr_pack_bit_for_bit() {
    for (i, n) in normals(200_000).into_iter().enumerate() {
        assert_eq!(oct_encode_snorm16(n), mesh::oct_encode(n), "{n:?}");
        let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        let (a, b) = (
            oct_encode_tangent(n, sign),
            mesh::oct_encode_tangent(n, sign),
        );
        assert_eq!(a, b, "{n:?} {sign}");
    }
    let mut rng = Rng::new(2);
    let corners = [
        0u32,
        0xFFFF,
        0xFFFF_0000,
        0xFFFF_FFFF,
        0x7FFF_7FFF,
        0x8000_8000,
        0x0000_7FFF,
    ];
    for e in corners
        .into_iter()
        .chain((0..200_000).map(|_| rng.next_u32()))
    {
        let (a, b) = (oct_decode_snorm16(e), mesh::oct_decode(e));
        assert_eq!(
            a.map(f32::to_bits),
            b.map(f32::to_bits),
            "{e:#010x}: {a:?} vs {b:?}"
        );
        let (a, b) = (oct_decode_tangent(e), mesh::oct_decode_tangent(e));
        assert_eq!(
            a.map(f32::to_bits),
            b.map(f32::to_bits),
            "{e:#010x}: {a:?} vs {b:?}"
        );
    }
}

/// A cluster's anchor and its vertices' grid offsets and normal codes.
type TestCluster = ([i32; 3], Vec<([u16; 3], u32)>);

/// One page holding `clusters`.
fn page(clusters: &[TestCluster]) -> Vec<u8> {
    let n = clusters.len();
    let slots: usize = clusters
        .iter()
        .map(|(_, v)| v.len().next_multiple_of(2))
        .sum();
    let positions = size_of::<PageHeader>() + n * size_of::<Cluster>();
    let attrs = positions + slots * 6;
    let len = attrs + slots * 8;
    let header = PageHeader {
        cluster_count: n as u32,
        attr_stride: 8,
        positions_offset: positions as u32,
        highs_offset: attrs as u32,
        attrs_offset: attrs as u32,
        tris_offset: len as u32,
        omm_offset: len as u32,
        len: len as u32,
        ..PageHeader::zeroed()
    };
    let mut out = vec![0u8; len];
    out[..size_of::<PageHeader>()].copy_from_slice(bytemuck::bytes_of(&header));
    let mut first = 0usize;
    for (i, (anchor, vertices)) in clusters.iter().enumerate() {
        let c = Cluster {
            anchor: *anchor,
            vertex_first: first as u32,
            vertex_count: vertices.len() as u16,
            omm_first: Cluster::NO_OMM,
            ..Cluster::zeroed()
        };
        let at = size_of::<PageHeader>() + i * size_of::<Cluster>();
        out[at..at + size_of::<Cluster>()].copy_from_slice(bytemuck::bytes_of(&c));
        for (v, (local, normal)) in vertices.iter().enumerate() {
            let p = positions + (first + v) * 6;
            out[p..p + 6].copy_from_slice(bytemuck::cast_slice(local));
            let a = attrs + (first + v) * 8;
            out[a..a + 4].copy_from_slice(&normal.to_le_bytes());
        }
        first += vertices.len().next_multiple_of(2);
    }
    out
}

#[test]
fn mesh_page_decode_matches_orr_pack_bit_for_bit() {
    let mut rng = Rng::new(3);
    let limit = (1 << 23) - 65536;
    let clusters: Vec<_> = Vec::from_fn(64, |_| {
        let anchor = [0; 3].map(|_: i32| (rng.next_u32() % (2 * limit as u32)) as i32 - limit);
        let count = 1 + rng.next_u32() as usize % 255;
        let vertices = (0..count)
            .map(|_| ([0; 3].map(|_: u16| rng.next_u32() as u16), rng.next_u32()))
            .collect();
        (anchor, vertices)
    });
    let bytes = page(&clusters);
    for k in [-24i8, -13, -7, -1, 0, 3, 8] {
        let mesh_header = MeshHeader {
            position_exponent: k,
            ..MeshHeader::zeroed()
        };
        let view = PageView::new(&bytes, &mesh_header).unwrap();
        let step = grid_step(i32::from(k));
        assert_eq!(step.to_bits(), mesh_header.step().to_bits(), "step 2^{k}");
        for (i, (anchor, vertices)) in clusters.iter().enumerate() {
            let c = view.cluster(i as u32);
            for (v, (local, _)) in vertices.iter().enumerate() {
                let ours = grid_position(*anchor, local.map(u32::from), step);
                let theirs = view.position(&c, v as u32);
                assert_eq!(
                    ours.map(f32::to_bits),
                    theirs.map(f32::to_bits),
                    "cluster {i} vertex {v} k {k}"
                );
                let n = oct_decode_snorm16(vertices[v].1);
                assert_eq!(
                    n.map(f32::to_bits),
                    view.normal(&c, v as u32).map(f32::to_bits)
                );
            }
        }
    }
}

/// The octahedral square point of `n`, in f64.
fn oct_wrap(n: [f32; 3]) -> [f64; 2] {
    let n = n.map(f64::from);
    let sign = |v: f64| if v >= 0.0 { 1.0 } else { -1.0 };
    let l = n[0].abs() + n[1].abs() + n[2].abs();
    let (x, y) = (n[0] / l, n[1] / l);
    if n[2] < 0.0 {
        [(1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y)]
    } else {
        [x, y]
    }
}

/// The unit vector of an octahedral square point, in f64.
fn oct_unwrap(e: [f64; 2]) -> [f64; 3] {
    let sign = |v: f64| if v >= 0.0 { 1.0 } else { -1.0 };
    let (mut x, mut y) = (e[0], e[1]);
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        (x, y) = ((1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y));
    }
    let l = (x * x + y * y + z * z).sqrt();
    [x / l, y / l, z / l]
}

#[test]
fn oct_forms_round_trip_within_their_step() {
    let tangent = |c: u32| {
        [
            (f64::from(c as u16 as i16) / 32767.0).max(-1.0),
            (f64::from(c.cast_signed() >> 17) / 16383.0).max(-1.0),
        ]
    };
    let snorm = |bits: u32, max: f64| {
        move |c: u32| {
            let lane = |v: u32| {
                let q = ((v << (32 - bits)) as i32) >> (32 - bits);
                (f64::from(q) / max).max(-1.0)
            };
            [lane(c), lane(c >> bits)]
        }
    };
    let snorm16 = snorm(16, 32767.0);
    let snorm8 = snorm(8, 127.0);
    type Form<'a> = (
        &'a str,
        fn([f32; 3]) -> u32,
        fn(u32) -> [f32; 3],
        &'a dyn Fn(u32) -> [f64; 2],
        [f64; 2],
    );
    let forms: [Form; 3] = [
        (
            "tangent",
            |n| oct_encode_tangent(n, -1.0),
            |c| {
                let t = oct_decode_tangent(c);
                [t[0], t[1], t[2]]
            },
            &tangent,
            [0.5 / 32767.0, 0.5 / 16383.0],
        ),
        (
            "snorm16",
            oct_encode_snorm16,
            oct_decode_snorm16,
            &snorm16,
            [0.5 / 32767.0; 2],
        ),
        (
            "snorm8",
            oct_encode_snorm8,
            oct_decode_snorm8,
            &snorm8,
            [0.5 / 127.0; 2],
        ),
    ];
    for (name, encode, decode, square, half_step) in forms {
        for n in normals(100_000) {
            let code = encode(n);
            let (want, got) = (oct_wrap(n), square(code));
            for a in 0..2 {
                // f32 evaluation adds up to a few ulps of the scaled value.
                assert!(
                    (want[a] - got[a]).abs() <= half_step[a] + 3e-7,
                    "{name} {n:?}: {want:?} coded as {got:?}"
                );
            }
            let d = decode(code);
            let r = oct_unwrap(got);
            for a in 0..3 {
                assert!(
                    (f64::from(d[a]) - r[a]).abs() < 4e-7,
                    "{name} {code:#x}: {d:?} vs {r:?}"
                );
            }
        }
    }
}

#[test]
fn scalar_words_decode_and_round_trip_within_their_step() {
    for c in 0..=0xFFFFu32 {
        let p = c | (0xFFFF - c) << 16;
        let u = unpack_unorm2x16(p);
        assert_eq!(u, [c as f32 / 65535.0, (0xFFFF - c) as f32 / 65535.0]);
        let s = unpack_snorm2x16(p);
        // -32768 decodes to -1 like -32767 and encodes back as -32767.
        let canonical = |h: u32| if h == 0x8000 { 0x8001 } else { h };
        assert_eq!(
            pack_snorm2x16(s),
            canonical(p & 0xFFFF) | canonical(p >> 16) << 16
        );
    }
    for c in 0..=0xFFu32 {
        let p = c | (0xFF - c) << 8 | (c ^ 0x5A) << 16 | (c.wrapping_mul(7) & 0xFF) << 24;
        assert_eq!(pack_unorm4x8(unpack_unorm4x8(p)), p);
        for (&s, b) in unpack_snorm4x8(p).iter().zip(p.to_le_bytes()) {
            assert_eq!(s, (f32::from(b as i8) / 127.0).max(-1.0));
        }
        assert_eq!(pack_unorm8(unpack_unorm8(c)), c);
        let canonical = if c == 0x80 { 0x81 } else { c };
        assert_eq!(pack_snorm8(unpack_snorm8(c)), canonical);
    }
    let mut rng = Rng::new(4);
    for _ in 0..100_000 {
        let s = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
        let ds = unpack_snorm2x16(pack_snorm2x16(s));
        let u4 = [rng.f32(), rng.f32(), rng.f32(), rng.f32()];
        let du4 = unpack_unorm4x8(pack_unorm4x8(u4));
        for i in 0..2 {
            assert!((ds[i] - s[i]).abs() <= 0.5 / 32767.0 + 1e-7);
        }
        for i in 0..4 {
            assert!((du4[i] - u4[i]).abs() <= 0.5 / 255.0 + 1e-7);
        }
    }
}

#[test]
fn packed_float_color_round_trips() {
    let mut rng = Rng::new(5);
    for _ in 0..200_000 {
        let c = [rng.f32(), rng.f32(), rng.f32()].map(|v| v * 2f32.powf(rng.range(-16.0, 15.0)));
        let d = unpack_rgb9e5(pack_rgb9e5(c));
        let max = c.iter().copied().fold(0.0f32, f32::max);
        // The shared step is 2^(floor(log2 max) - 8), doubled when max rounds up to 512 steps.
        let mut step = 2f64.powf(f64::from(max).log2().floor().max(-16.0) - 8.0);
        if (f64::from(max) / step + 0.5).floor() >= 512.0 {
            step *= 2.0;
        }
        let half_step = step / 2.0;
        for i in 0..3 {
            assert!(
                (f64::from(d[i]) - f64::from(c[i])).abs() <= half_step * (1.0 + 1e-6),
                "{c:?} -> {d:?}"
            );
        }
    }
    assert_eq!(
        unpack_rgb9e5(pack_rgb9e5([1e9, -1.0, f32::NAN])),
        [65408.0, 0.0, 0.0]
    );
}

#[test]
fn signed_shared_exponent_vectors_round_trip() {
    let mut rng = Rng::new(7);
    for _ in 0..200_000 {
        let v = [
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        ]
        .map(|c| c * 2f32.powf(rng.range(-14.0, 15.0)));
        let d = unpack_signed9e5(pack_signed9e5(v));
        let max = v.iter().map(|c| c.abs()).fold(0.0f32, f32::max);
        // The shared step is 2^(floor(log2 max) - 7), no finer than 2^-22, doubled when max
        // rounds up to 256 steps.
        let mut step = 2f64.powf(f64::from(max).log2().floor().max(-15.0) - 7.0);
        if (f64::from(max) / step).round() >= 256.0 {
            step *= 2.0;
        }
        for i in 0..3 {
            assert!(
                (f64::from(d[i]) - f64::from(v[i])).abs() <= step / 2.0 * (1.0 + 1e-6),
                "{v:?} -> {d:?}"
            );
        }
    }
    assert_eq!(pack_signed9e5([0.0; 3]), 0);
    assert_eq!(unpack_signed9e5(0), [0.0; 3]);
    assert_eq!(
        unpack_signed9e5(pack_signed9e5([1e9, -1e9, 0.0])),
        [130560.0, -130560.0, 0.0]
    );
}

/// Signed vectors rounded at random to a shared exponent keep their mean in every component,
/// those whose largest component lies past its last step and those below the smallest exponent
/// too.
#[test]
fn signed_shared_exponents_rounded_at_random_keep_the_mean() {
    // 255 steps of the largest exponent, and the largest draw below 1.
    let most = [130560.0, -130560.0, 0.0];
    let last = 1.0 - f32::EPSILON / 2.0;
    assert_eq!(unpack_signed9e5(pack_signed9e5_by(most, last)), most);
    let mut rng = Rng::new(12);
    for i in 0..2000u32 {
        let top = if i.is_multiple_of(4) {
            255.0 / 128.0 + rng.f32() / 128.0
        } else {
            1.0 + rng.f32()
        };
        let m = 2f32.powi((i % 32) as i32 - 18) * top;
        let v = [m, rng.range(-1.0, 1.0) * m, rng.range(-1.0, 1.0) * m]
            .map(|c| if rng.f32() < 0.5 { -c } else { c });
        let n = 512;
        let mut sum = [0.0f64; 3];
        for k in 0..n {
            let d = unpack_signed9e5(pack_signed9e5_by(v, (k as f32 + 0.5) / n as f32));
            for (s, d) in sum.iter_mut().zip(d) {
                *s += f64::from(d);
            }
        }
        // The coarsest step `v` can take, no finer than the smallest exponent's.
        let step = (f64::from(m) / 127.0).max(2f64.powi(-22));
        for (s, c) in sum.iter().zip(v) {
            let mean = s / f64::from(n);
            assert!(
                (mean - f64::from(c)).abs() <= 1.01 * step / f64::from(n),
                "{v:?} has mean {mean:e} for {c:e}"
            );
        }
    }
}

#[test]
fn rgbe_colors_round_trip_over_every_float_magnitude() {
    let mut rng = Rng::new(6);
    for _ in 0..200_000 {
        let c = [rng.f32(), rng.f32(), rng.f32()].map(|v| v * 2f32.powf(rng.range(-110.0, 120.0)));
        let d = unpack_rgbe(pack_rgbe(c));
        let max = c.iter().copied().fold(0.0f32, f32::max);
        // The shared step is 2^(floor(log2 max) - 7), doubled when max rounds up to 256 steps.
        let mut step = 2f64.powf(f64::from(max).log2().floor() - 7.0);
        if (f64::from(max) / step + 0.5).floor() >= 256.0 {
            step *= 2.0;
        }
        for i in 0..3 {
            assert!(
                (f64::from(d[i]) - f64::from(c[i])).abs() <= step / 2.0 * (1.0 + 1e-6),
                "{c:?} -> {d:?}"
            );
        }
    }
    assert_eq!(unpack_rgbe(pack_rgbe([0.0, -1.0, f32::NAN])), [0.0; 3]);
    assert_eq!(unpack_rgbe(pack_rgbe([1e-37, 0.0, 0.0])), [0.0; 3]);
}

#[test]
fn rotations_decode_like_orr_pack() {
    let mut rng = Rng::new(6);
    for _ in 0..200_000 {
        let q = loop {
            let v = DVec4::from([0; 4].map(|_: u8| f64::from(rng.range(-1.0, 1.0))));
            let l = v.length();
            if l > 1e-3 && l <= 1.0 {
                break (v / l).to_array();
            }
        };
        let code = orr_pack::instance::encode_rotation(q.map(|c| c as f32));
        let d = decode_rotation(code);
        let reference = orr_pack::instance::decode_rotation(code);
        for i in 0..4 {
            // The stored components are exact on both; the dropped one is a square root.
            let bound = if i == (code >> 30) as usize {
                1e-7
            } else {
                0.0
            };
            assert!(
                (d[i] - reference[i]).abs() <= bound,
                "{code:#x}: {d:?} {reference:?}"
            );
        }
        let d = d.map(f64::from);
        let dot = DVec4::from(q).dot(DVec4::from(d));
        let angle = 2.0 * dot.abs().min(1.0).acos().to_degrees();
        assert!(angle <= 0.17, "{q:?} -> {d:?}: {angle} deg");
        let m = instance_rotation(code, false);
        let r = orr_math::DMat3::from_quat(orr_math::DQuat::from_array(d));
        for i in 0..3 {
            for (j, w) in r.row(i).to_array().into_iter().enumerate() {
                assert!((f64::from(m[3 * i + j]) - w).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn exact_axis_rotations_are_the_24_proper_rotations() {
    let mut seen = Vec::new();
    for index in 0..24 {
        let m = instance_rotation(index, true);
        assert_eq!(
            m,
            orr_pack::instance::axis_rotation(index)
                .transpose()
                .to_cols_array()
        );
        assert!(
            m.iter().all(|&v| v == 0.0 || v == 1.0 || v == -1.0),
            "{index}: {m:?}"
        );
        let r = orr_math::Mat3::from_cols_array(&m).transpose();
        assert_eq!(r.determinant(), 1.0, "{index}");
        assert_eq!(r * r.transpose(), orr_math::Mat3::IDENTITY, "{index}");
        assert!(!seen.contains(&m), "{index} repeats");
        seen.push(m);
    }
    assert_eq!(
        instance_rotation(0, true),
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    );
}

/// Colors rounded at random to a shared exponent keep their mean in every channel, those whose
/// brightest channel lies past its last step too.
#[test]
fn shared_exponents_rounded_at_random_keep_the_mean() {
    // 511 steps of the largest exponent, and the largest draw below 1.
    let most = [65408.0, 0.0, 65408.0];
    let last = 1.0 - f32::EPSILON / 2.0;
    assert_eq!(unpack_rgb9e5(pack_rgb9e5_by(most, last)), most);
    let mut rng = Rng::new(11);
    for i in 0..2000u32 {
        let top = if i.is_multiple_of(4) {
            511.0 / 256.0 + rng.f32() / 256.0
        } else {
            1.0 + rng.f32()
        };
        let m = 2f32.powi((i % 24) as i32 - 10) * top;
        let c = [m, m * rng.f32(), m * rng.f32()];
        let n = 512;
        let mut sum = [0.0f64; 3];
        for k in 0..n {
            let d = unpack_rgb9e5(pack_rgb9e5_by(c, (k as f32 + 0.5) / n as f32));
            for (s, d) in sum.iter_mut().zip(d) {
                *s += f64::from(d);
            }
        }
        // The coarsest step `c` can take.
        let step = f64::from(m) / 255.0;
        for (s, v) in sum.iter().zip(c) {
            let mean = s / f64::from(n);
            assert!(
                (mean - f64::from(v)).abs() <= 1.01 * step / f64::from(n),
                "{c:?} has mean {mean:e} for {v:e}"
            );
        }
    }
}

#[test]
fn vector_half_quantization_preserves_each_lanes_rounding_sample() {
    let subnormal_step = 2f32.powi(-24);
    let step_at_one = 2f32.powi(-10);
    let v = [
        -0.0,
        -0.25 * subnormal_step,
        1.0 + 0.75 * step_at_one,
        65_519.0,
    ];
    let u = [0.25, 0.75, 0.0, 0.9];

    let (uniform, per_lane) = quantize_half_vectors(v, u);
    assert_eq!(
        uniform.map(f32::to_bits),
        [-0.0, -0.0, 1.0 + step_at_one].map(f32::to_bits)
    );
    assert_eq!(
        per_lane.map(f32::to_bits),
        [-0.0, -subnormal_step, 1.0, 65_519.0].map(f32::to_bits)
    );
}

/// A value rounded at random to a half keeps its mean, over normal, subnormal and negative halves,
/// and every result is a half.
#[test]
fn quantized_halves_keep_the_mean() {
    let mut rng = Rng::new(9);
    for i in 0..2000u32 {
        let magnitude = 2f32.powi((i % 38) as i32 - 24) * (1.0 + rng.f32());
        let v = if i.is_multiple_of(2) {
            magnitude
        } else {
            -magnitude
        };
        let step = f64::from(half::f16::from_f32(magnitude).to_bits() & 0x7C00);
        let step = 2f64.powi(((step as i32 >> 10).max(1)) - 25);
        let n = 64;
        let mut sum = 0.0;
        for k in 0..n {
            let q = quantize_half(v, (k as f32 + 0.5) / n as f32);
            assert_eq!(half::f16::from_f32(q).to_f32(), q, "{v:e} gives {q:e}");
            assert!(
                (f64::from(q) - f64::from(v)).abs() < 2.0 * step,
                "{v:e} gives {q:e}"
            );
            sum += f64::from(q);
        }
        let mean = sum / f64::from(n);
        assert!(
            (mean - f64::from(v)).abs() <= step * 1.01 / f64::from(n),
            "{v:e} has mean {mean:e}, a step {step:e}"
        );
        let nearest = quantize_half(v, 0.5);
        assert!(
            (f64::from(nearest) - f64::from(v)).abs() <= 0.5 * step * 1.01,
            "{v:e}"
        );
    }
}

#[test]
fn metal_triangle_data_keeps_its_triangle() {
    let vertices = ClusterVertices(std::array::from_fn(|i| [i as f32, 0.5 * i as f32, -1.0]));
    // The most geometry index bits.
    let last = (1 << 20) - 1;
    for (corners, index, cluster, geometry) in [
        ([0, 0, 0], 0, 0, 0),
        ([255, 0, 0], 0, 0, 0),
        ([0, 255, 0], 0, 0, 0),
        ([0, 0, 255], 0, 0, 0),
        ([0, 0, 0], 255, 0, 0),
        ([0, 0, 0], 0, 7, last),
        ([1, 130, 77], 199, i32::MAX, 0x5_1234),
        ([255, 255, 255], 255, i32::MIN, last),
    ] {
        let data = metal_cluster_triangle(&vertices, corners, index, cluster, geometry);
        // SAFETY: `vertices` is live.
        let read = unsafe { metal_triangle(&data) };
        let names = [i32::from(index), cluster, geometry as i32];
        assert_eq!(read, (names, corners.map(|c| vertices.0[usize::from(c)])));
    }
    let corners = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0_f32]];
    let mut data = vec![1_000_000, 0, u32::MAX, METAL_TRIANGLE_BITS[1].1];
    data.extend(corners.iter().flatten().map(|v| v.to_bits()));
    // SAFETY: the corners follow.
    let read = unsafe { metal_triangle(&data) };
    assert_eq!(read, ([1_000_000, -1, 0], corners));
}
