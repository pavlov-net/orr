//! `ParticleField` prims whose kernel is a Gaussian ellipsoid, as fields of splats
//! ([`crate::splats`]) named by their prim paths: `ParticleField3DGaussianSplat`, and any other with
//! `ParticleFieldPositionAttributeAPI` and `ParticleFieldKernelGaussianEllipsoidAPI` applied. What is
//! quoted is `usdVol/schema.usda`. Drawn fields with a surflet kernel or without positions warn.
//!
//! The positions say how many splats there are. Each array is read from its `float` attribute, or from
//! its `half` one where that is empty, at [`UsdSettings::time`](crate::UsdSettings::time); samples at
//! other times warn. One that is too long "will be truncated", and one that is too short "will be
//! ignored", with a warning: the splats are then not turned, of unit scale, opaque, or gray of 0.5.
//!
//! The spherical harmonics of a splat are contiguous, by degree and then by order from the lowest, as
//! hdParticleField evaluates them and OpenUSD's converters write them; the schema's own words for
//! their order exchange the two. A splat's color is that of the color space `UsdColorSpaceAPI` resolves
//! for their attribute. The schema has none for a field without one, which reads as sRGB, as captures
//! are. Another space than Rec.709's sRGB or linear skips the field with a warning.
//!
//! `projectionModeHint` and `sortingModeHint` go unread: "Renderers are free to ignore this". So does
//! a bound material, which a field needs none of.

use openusd::gf::f16;
use openusd::{usd, vt};

use super::read::PrimReader;
use crate::splats::SplatsData;
use crate::texture::color::{ImageColor, Space, Transfer};
use orr_pack::splats::harmonics;

const COEFFICIENTS: &str = "radiance:sphericalHarmonicsCoefficients";

/// What a prim is of a `ParticleField`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Particles {
    /// None.
    No,
    /// One of splats.
    Splats,
    /// One of anything else, which does not cook.
    Other,
}

impl Particles {
    pub(super) fn of(prim: &usd::Prim) -> Result<Self, String> {
        let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", prim.path().as_str());
        if !prim.is_a("ParticleField").map_err(|e| fail(&e))? {
            return Ok(Self::No);
        }
        for api in [
            "ParticleFieldPositionAttributeAPI",
            "ParticleFieldKernelGaussianEllipsoidAPI",
        ] {
            if !prim.has_api_schema(api).map_err(|e| fail(&e))? {
                return Ok(Self::Other);
            }
        }
        Ok(Self::Splats)
    }
}

/// The warning of the field at `path`, which something moves over time.
pub(super) fn at_rest(path: &str) -> String {
    format!("{path}: what moves these splats over time does not; they stand at the time read")
}

/// The splats of the field `r` reads, if it has any in a color space the cook knows.
pub(super) fn field(
    r: &PrimReader<'_>,
    warnings: &mut Vec<String>,
) -> Result<Option<SplatsData>, String> {
    let path = r.path();
    let Some((_, positions)) = held(r, "positions", triples, warnings)? else {
        return Ok(None);
    };
    let count = positions.len();
    let degree = r.numbers("radiance:sphericalHarmonicsDegree")?;
    let degree = degree.and_then(|d| d.first().copied()).unwrap_or(0.0);
    if !(0.0..=f64::from(u8::MAX)).contains(&degree) {
        return Err(format!("{path}: spherical harmonics of degree {degree}"));
    }
    let degree = degree as u32;
    let mut out = SplatsData {
        rotations: each(r, "orientations", quats, count, warnings)?.1,
        scales: each(r, "scales", triples, count, warnings)?.1,
        opacities: each(r, "opacities", singles, count, warnings)?.1,
        positions,
        ..SplatsData::default()
    };
    let stride = harmonics(degree) + 1;
    let (name, coefficients) = each(r, COEFFICIENTS, triples, count * stride, warnings)?;
    if coefficients.is_empty() {
        return Ok(Some(out));
    }
    (out.coefficients, out.degree) = (coefficients, degree);
    let linear = Space {
        transfer: Transfer::Linear,
        ..Space::SRGB
    };
    let space = r.stated_space(&name)?;
    out.linear = match space.as_deref() {
        None | Some("srgb_rec709_display") => false,
        Some("lin_rec709_display") => true,
        Some(space) => match ImageColor::named(space) {
            // It names no space.
            Some(ImageColor::Data) => false,
            Some(ImageColor::Named(s)) if s == Space::SRGB => false,
            Some(ImageColor::Named(s)) if s == linear => true,
            _ => {
                warnings.push(format!("{path}: splats in color space {space}, skipped"));
                return Ok(None);
            }
        },
    };
    Ok(Some(out))
}

/// The array of `name`, or of its `half` counterpart where that holds nothing, and the attribute that
/// holds it; `None` where both hold nothing.
fn held<T>(
    r: &PrimReader<'_>,
    name: &str,
    read: fn(&vt::Value) -> Option<Vec<T>>,
    warnings: &mut Vec<String>,
) -> Result<Option<(String, Vec<T>)>, String> {
    for name in [name.to_owned(), format!("{name}h")] {
        let Some(value) = r.value(&name)? else {
            continue;
        };
        let fail = |e: &str| format!("{} {name}: {e}", r.path());
        let values = read(&value).ok_or_else(|| fail("not an array of its type"))?;
        if values.is_empty() {
            continue;
        }
        if r.varies(&name)? {
            warnings.push(fail("splats that change over time are cooked at one time"));
        }
        return Ok(Some((name, values)));
    }
    Ok(None)
}

/// The first `count` elements of the array [`held`] reads, or none where it has fewer.
fn each<T>(
    r: &PrimReader<'_>,
    name: &str,
    read: fn(&vt::Value) -> Option<Vec<T>>,
    count: usize,
    warnings: &mut Vec<String>,
) -> Result<(String, Vec<T>), String> {
    let (name, mut values) = held(r, name, read, warnings)?.unwrap_or_default();
    if !values.is_empty() && values.len() < count {
        warnings.push(format!(
            "{} {name}: {} elements where the splats need {count}, ignored",
            r.path(),
            values.len()
        ));
        values.clear();
    }
    values.truncate(count);
    Ok((name, values))
}

fn halves<const N: usize>(v: &[[f16; N]]) -> Vec<[f32; N]> {
    v.iter().map(|x| x.map(f16::to_f32)).collect()
}

fn triples(v: &vt::Value) -> Option<Vec<[f32; 3]>> {
    match v {
        vt::Value::Vec3fVec(x) => Some(bytemuck::cast_slice(x).to_vec()),
        vt::Value::Vec3hVec(x) => Some(halves(bytemuck::cast_slice(x))),
        _ => None,
    }
}

/// Quaternions as (x, y, z, w).
fn quats(v: &vt::Value) -> Option<Vec<[f32; 4]>> {
    let mut quats: Vec<[f32; 4]> = match v {
        vt::Value::QuatfVec(x) => bytemuck::cast_slice(x).to_vec(),
        vt::Value::QuathVec(x) => halves(bytemuck::cast_slice(x)),
        _ => return None,
    };
    quats.iter_mut().for_each(|q| q.rotate_left(1));
    Some(quats)
}

fn singles(v: &vt::Value) -> Option<Vec<f32>> {
    match v {
        vt::Value::FloatVec(x) => Some(x.to_vec()),
        vt::Value::HalfVec(x) => Some(x.iter().map(|x| x.to_f32()).collect()),
        _ => None,
    }
}
