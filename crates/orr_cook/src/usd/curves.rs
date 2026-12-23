//! `UsdGeomBasisCurves` as strands ([`crate::groom`]): each curve a polyline of points its basis
//! puts on it, over the segments and phantom points that UsdGeom's `schema.usda` gives it, close
//! enough that the curve stays within [`UsdSettings::strand_error`](super::UsdSettings::strand_error).
//! "Curves with only widths defined are imaged as tubes with radius 'width / 2'", as strands are.
//! Curves with normals are ribbons, which cook as tubes of their width, with a warning. Storm
//! draws curves without widths as lines a pixel wide: with no thickness to cook, they are left
//! out, with a warning, as curves are whose points make no whole number of segments.
//!
//! A `vertex` primvar interpolates by the basis, as the points do, a `varying` one linearly over
//! each segment, and a `uniform` one holds one value per curve. A `varying` array holds a value per
//! segment end, counted as `schema.usda` counts them or as
//! `UsdGeomBasisCurves::ComputeVaryingDataSize` does, which gives the segments that pinning adds
//! no values, so the outermost hold there, and repeats the first of a periodic linear curve. A
//! width that a cubic basis takes below 0 between its points is 0, and one below 0 on a point fails
//! the import.
//!
//! A tube is round, so widths take the mean scale of a transform that scales unevenly, with a
//! warning. Curves that Unreal's groom schemas mark with `primvars:groom_guide` are for simulation
//! and make sections of their own. No one draws them, so they cook whatever their widths, and
//! without any.

use orr_math::{DMat3, DMat4, DVec3, DVec4};
use orr_pack::groom::{Influence, StrandVertex};

use openusd_schemas::geom::{
    self, BasisCurvesSchema, CurveBasis, CurveType, CurveWrap, CurvesSchema, Interpolation,
};

use super::read::{PrimReader, Primvar};
use super::scalp::ScalpMesh;
use super::skel::Influences;
use crate::groom::GroomData;
use crate::import::mean_scale;
use crate::shading::VertexRead;
use crate::skin;

/// The curves of one prim that have segments.
pub(super) struct CurvesPrim {
    pub(super) points: Vec<DVec3>,
    curves: Vec<Curve>,
    /// The basis of cubic curves.
    basis: Option<CurveBasis>,
    periodic: bool,
    /// A phantom point stands before each curve's first point and one past its last.
    pinned: bool,
    /// How many values a `varying` array holds, by either count.
    ends: Ends,
    /// Only guides have none.
    widths: Option<Primvar>,
    uvs: Option<Primvar>,
    /// `primvars:groom_guide`, of curves for simulation.
    guides: Option<Primvar>,
}

/// One curve, and where its values are.
#[derive(Copy, Clone)]
struct Curve {
    /// Its place in `curveVertexCounts`.
    index: usize,
    first: usize,
    points: usize,
    segments: usize,
    /// Its first values in a `varying` array.
    ends: Ends,
}

/// Places in a `varying` array.
#[derive(Copy, Clone, Default)]
struct Ends {
    /// In one of a value per segment end.
    schema: usize,
    /// In one that `ComputeVaryingDataSize` sizes.
    sized: usize,
}

/// A place on a curve.
struct Spot<'a> {
    curve: &'a Curve,
    segment: usize,
    /// How far along the segment, 0 to 1.
    t: f64,
    /// The points it lies between, and their weights.
    points: [(usize, f64); 4],
}

/// The curves of a prim, before they land in the models that hold it.
pub(super) struct PrimStrands {
    pub(super) curves: CurvesPrim,
    /// Scene material.
    pub(super) material: usize,
    /// The model's space from their points, before any copy the model bakes, or its bind space,
    /// before the shift to its origin.
    pub(super) transform: DMat4,
    /// Joints and weights per point, where a skeleton poses the model.
    pub(super) skin: Option<Vec<Influences>>,
    /// The primvars the material reads through the vertex color stream.
    pub(super) reads: Vec<(VertexRead, Option<Primvar>)>,
}

impl CurvesPrim {
    /// The curves of prim `r`, whose uvs are its primvar `uv`; `None` where they have no widths.
    pub(super) fn read(
        r: &PrimReader<'_>,
        uv: &str,
        warnings: &mut Vec<String>,
    ) -> Result<Option<Self>, String> {
        let path = r.path();
        let prim = geom::BasisCurves::from_prim_unchecked(r.prim.clone());
        // "If 'widths' and 'primvars:widths' are both specified, the latter has precedence."
        let widths = r.primvar("widths", 1, Some("widths"))?;
        let guides = r.primvar("groom_guide", 1, None)?;
        let lines = || {
            format!(
                "{path}: curves without widths are lines with no thickness to draw; they are left \
                 out"
            )
        };
        if widths.is_none() && guides.is_none() {
            warnings.push(lines());
            return Ok(None);
        }
        if let Some(held) = &widths
            && let Some(below) = (0..held.len())
                .filter_map(|i| held.element(i))
                .find(|w| w[0] < 0.0)
        {
            return Err(format!("{path}: a width of {}", below[0]));
        }
        if r.primvar("normals", 3, Some("normals"))?.is_some() {
            warnings.push(format!(
                "{path}: curves with normals are ribbons, which cook as tubes of their width"
            ));
        }
        let points = r.points(&prim)?.unwrap_or_default();
        let counts = r.or_fallback("curveVertexCounts", prim.curve_vertex_counts_at(r.time))?;
        let cubic = r.or_fallback("type", prim.type_())? != CurveType::Linear;
        let basis = prim.basis().map_err(|e| format!("{path} basis: {e}"))?;
        let basis = match basis {
            Some(token) => match CurveBasis::from_token(&token) {
                Some(b) if b != CurveBasis::Hermite => b,
                _ => return Err(format!("{path}: basis {} is not cooked", token.as_str())),
            },
            None => CurveBasis::default(),
        };
        let wrap = r.or_fallback("wrap", prim.wrap())?;
        let mut out = Self {
            points,
            curves: Vec::new(),
            basis: cubic.then_some(basis),
            periodic: wrap == CurveWrap::Periodic,
            // "Pinned curves are a special case of nonperiodic curves that only affects the
            // behavior of cubic Bspline and Catmull-Rom curves."
            pinned: wrap == CurveWrap::Pinned && cubic && basis != CurveBasis::Bezier,
            ends: Ends::default(),
            widths,
            uvs: r.primvar(uv, 2, None)?,
            guides,
        };
        let (mut first, mut dropped) = (0, 0);
        for (index, count) in counts.into_iter().enumerate() {
            let points =
                usize::try_from(count).map_err(|_| format!("{path} curveVertexCounts: {count}"))?;
            let curve = Curve {
                index,
                first,
                points,
                segments: out.segments(points),
                ends: out.ends,
            };
            let sized = out.sized(points);
            first += points;
            out.ends.schema += match (curve.segments, out.periodic) {
                (0, false) => sized,
                (0, true) => points / out.step(),
                (n, periodic) => n + usize::from(!periodic),
            };
            out.ends.sized += sized;
            match curve.segments {
                0 => dropped += 1,
                _ => out.curves.push(curve),
            }
        }
        if first > out.points.len() {
            return Err(format!(
                "{path}: curveVertexCounts hold {first} points, of {}",
                out.points.len()
            ));
        }
        if dropped > 0 {
            warnings.push(format!(
                "{path}: the points of {dropped} curves make no whole number of segments; those \
                 curves are left out"
            ));
        }
        if out.widths.is_none() {
            let curves = std::mem::take(&mut out.curves);
            let count = curves.len();
            let guides = curves.into_iter().filter(|c| out.is_guide(c));
            out.curves = guides.collect();
            if out.curves.len() < count {
                warnings.push(lines());
            }
        }
        Ok(Some(out))
    }

    /// Whether curve `c` is for simulation, not for drawing.
    fn is_guide(&self, c: &Curve) -> bool {
        self.guides.as_ref().is_some_and(|held| {
            let marked = self.value(held, &self.spot(c, 0, 0.0));
            marked.is_some_and(|[x]| x != 0.0)
        })
    }

    /// Points from a segment's first to the next one's.
    fn step(&self) -> usize {
        match self.basis {
            Some(CurveBasis::Bezier) => 3,
            _ => 1,
        }
    }

    /// The segments of a curve of `n` points, 0 where they fail its check: "each renderable entry
    /// in the curveVertexCounts vector must pass this check".
    fn segments(&self, n: usize) -> usize {
        let step = self.step();
        match (self.basis, self.periodic) {
            (None, true) if n >= 3 => n,
            (None, false) => n.saturating_sub(1),
            (Some(_), true) if n >= 2 && n.is_multiple_of(step) => n / step,
            (Some(_), false) if self.pinned => n.saturating_sub(1),
            (Some(_), false) if n >= 4 && (n - 4).is_multiple_of(step) => (n - 4) / step + 1,
            _ => 0,
        }
    }

    /// The values `ComputeVaryingDataSize` counts for a curve of `n` points.
    fn sized(&self, n: usize) -> usize {
        match (self.basis, self.periodic) {
            (None, periodic) => n + usize::from(periodic),
            (Some(_), false) => n.saturating_sub(4) / self.step() + 2,
            (Some(_), true) => n / self.step(),
        }
    }

    /// The place at `t` of segment `segment` of `curve`.
    fn spot<'a>(&self, curve: &'a Curve, segment: usize, t: f64) -> Spot<'a> {
        let u = 1.0 - t;
        let weights = match self.basis {
            None => [u, t, 0.0, 0.0],
            Some(basis) => {
                let b = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
                let form = bezier_form(basis);
                [0, 1, 2, 3].map(|k| (0..4).map(|i| b[i] * form[i][k]).sum())
            }
        };
        Spot {
            curve,
            segment,
            t,
            points: self.placed(curve, segment, weights),
        }
    }

    /// The points that weights of a segment's control points fall on.
    fn placed(&self, c: &Curve, segment: usize, mut w: [f64; 4]) -> [(usize, f64); 4] {
        let mut first = segment * self.step();
        let at = |i: usize| {
            c.first
                + if self.periodic {
                    i % c.points
                } else {
                    i.min(c.points - 1)
                }
        };
        if self.pinned {
            // "P[-1] = 2 * P[0] - P[1]" and "P[n] = 2 * P[n-1] - P[n-2]". The first control
            // point is the one before the segment.
            if segment == 0 {
                w = [w[1] + 2.0 * w[0], w[2] - w[0], w[3], 0.0];
                if c.points == 2 {
                    w = [w[0] - w[2], w[1] + 2.0 * w[2], 0.0, 0.0];
                }
            } else {
                first -= 1;
                if segment + 1 == c.segments {
                    w = [w[0], w[1] - w[3], w[2] + 2.0 * w[3], 0.0];
                }
            }
        }
        [0, 1, 2, 3].map(|k| (at(first + k), w[k]))
    }

    /// The first `N` numbers of what `held` holds at a place on a curve, 0 past its width.
    fn value<const N: usize>(&self, held: &Primvar, at: &Spot<'_>) -> Option<[f64; N]> {
        let mut out = [0.0; N];
        let mut add = |i: usize, w: f64| {
            let v = held.element(i)?;
            out.iter_mut().zip(v).for_each(|(o, x)| *o += w * x);
            Some(())
        };
        match held.interp {
            Interpolation::Constant => add(0, 1.0)?,
            Interpolation::Uniform => add(at.curve.index, 1.0)?,
            Interpolation::Vertex => {
                for (i, w) in at.points.into_iter().filter(|p| p.1 != 0.0) {
                    add(i, w)?;
                }
            }
            Interpolation::Varying | Interpolation::FaceVarying => {
                for (k, w) in [(0, 1.0 - at.t), (1, at.t)]
                    .into_iter()
                    .filter(|e| e.1 != 0.0)
                {
                    add(self.end(held, at.curve, at.segment + k), w)?;
                }
            }
        }
        Some(out)
    }

    /// The place in `varying` primvar `held` of the value where segment `k` of curve `c` starts.
    fn end(&self, held: &Primvar, c: &Curve, k: usize) -> usize {
        let len = held.len();
        if len == self.ends.sized && len != self.ends.schema {
            let last = self.sized(c.points) - 1;
            let k = match self.pinned {
                true if k < c.segments => k.saturating_sub(1),
                _ => k,
            };
            return c.ends.sized + k.min(last);
        }
        let k = if self.periodic { k % c.segments } else { k };
        c.ends.schema + k
    }

    /// How many elements of `held` stand nowhere in its array, of those its interpolation asks
    /// for.
    pub(super) fn missing(&self, held: &Primvar) -> usize {
        held.missing(match held.interp {
            Interpolation::Constant => 1,
            Interpolation::Uniform => self.curves.last().map_or(0, |c| c.index + 1),
            Interpolation::Vertex => self.points.len(),
            Interpolation::Varying | Interpolation::FaceVarying => match held.len() {
                len if len == self.ends.sized => len,
                _ => self.ends.schema,
            },
        })
    }

    /// A skin for its points that has each curve follow, as a whole, what `at` gives of where it
    /// starts.
    pub(super) fn rooted(
        &self,
        at: impl Fn(DVec3) -> Option<Influences>,
    ) -> Option<Vec<Influences>> {
        let mut skin = vec![([0; 4], [0; 4]); self.points.len()];
        for c in &self.curves {
            let root = self.spot(c, 0, 0.0).points.into_iter();
            let root = at(root.map(|(i, w)| self.points[i] * w).sum())?;
            skin[c.first..c.first + c.points].fill(root);
        }
        Some(skin)
    }

    /// The straight pieces that keep segment `segment` of `c`, whose prim's points stand at
    /// `points`, within `error` of the curve: a cubic piece of length $1/n$ strays from its chord
    /// by at most $\max\lvert B''\rvert / (8 n^2)$, where $\max\lvert B''\rvert$ is six times the
    /// larger second difference of its Bézier points. Its radius is a coordinate as the others
    /// are.
    fn steps(&self, points: &[DVec3], scale: f64, c: &Curve, segment: usize, error: f64) -> usize {
        let Some(basis) = self.basis else { return 1 };
        let form = bezier_form(basis);
        let bend = |i: usize| {
            let row = |k: usize| form[i][k] - 2.0 * form[i + 1][k] + form[i + 2][k];
            let placed = self.placed(c, segment, [0, 1, 2, 3].map(row));
            let of = |(i, w): (usize, f64)| {
                let widths = self.widths.as_ref();
                let widths = widths.filter(|held| held.interp == Interpolation::Vertex);
                let width = widths
                    .and_then(|held| held.element(i))
                    .map_or(0.0, |v| v[0]);
                points[i].extend(width * scale) * w
            };
            placed.map(of).into_iter().sum::<DVec4>().length()
        };
        let most = 6.0 * bend(0).max(bend(1));
        (most / (8.0 * error)).sqrt().ceil().max(1.0) as usize
    }
}

impl PrimStrands {
    /// Adds the curves of prim `path` to `out`, whose space `transform` takes their points to. No
    /// strand stands off farther than `error` m from its curve.
    pub(super) fn add(
        &self,
        transform: DMat4,
        error: f64,
        out: &mut StrandBuilder,
        path: &str,
    ) -> Result<(), String> {
        let curves = &self.curves;
        // A strand's radius is half its width.
        let scale = mean_scale(DMat3::from_mat4(transform), EVEN).0 / 2.0;
        let points = curves.points.iter();
        let points: Vec<DVec3> = points.map(|&p| transform.transform_point3(p)).collect();
        let far = points
            .iter()
            .fold(0.0, |m: f64, p| m.max(p.abs().max_element()));
        // No closer than an f32 can tell the points of a strand apart.
        let error = error.max(far * f64::from(f32::EPSILON));
        let radius = |spot: &Spot<'_>| {
            let Some(widths) = &curves.widths else {
                return Ok(0.0);
            };
            let [w] = curves
                .value(widths, spot)
                .ok_or_else(|| format!("{path}: widths do not cover curve {}", spot.curve.index))?;
            // NaN stays.
            Ok::<_, String>(if w < 0.0 { 0.0 } else { w * scale })
        };
        for c in &curves.curves {
            let guide = curves.is_guide(c);
            let strands = match guide {
                true => &mut out.groom.guides,
                false => &mut out.groom.strands,
            };
            let first = strands.vertices.len();
            if !guide && !self.reads.is_empty() && strands.colors.is_none() {
                strands.colors = Some(vec![[1.0; 4]; first]);
            }
            for segment in 0..c.segments {
                let steps = curves.steps(&points, scale, c, segment, error);
                // Each segment starts where the one before it ends.
                for k in usize::from(segment > 0)..=steps {
                    let spot = curves.spot(c, segment, k as f64 / steps as f64);
                    let position: DVec3 = spot.points.iter().map(|&(i, w)| points[i] * w).sum();
                    let radius = radius(&spot)?;
                    if !position.is_finite() || !radius.is_finite() {
                        return Err(format!(
                            "{path}: curve {} has a point at {position} of width {}",
                            c.index,
                            radius * 2.0
                        ));
                    }
                    strands.vertices.push(StrandVertex {
                        position: position.as_vec3().to_array(),
                        radius: radius as f32,
                    });
                    if let Some(skin) = &self.skin {
                        let posed = strands.skin.get_or_insert_default();
                        let (joints, weights) = blend(skin, &spot.points);
                        posed.push(Influence { joints, weights });
                    }
                    if guide {
                        continue;
                    }
                    let uv: [f64; 2] = match &curves.uvs {
                        None => [0.0; 2],
                        Some(uvs) => curves
                            .value(uvs, &spot)
                            .map(|[u, v]| [u, 1.0 - v])
                            .ok_or_else(|| format!("{path}: uvs do not cover curve {}", c.index))?,
                    };
                    strands.uvs.push(uv.map(|x| x as f32));
                    if let Some(colors) = &mut strands.colors {
                        let mut color = [1.0; 4];
                        for (read, held) in &self.reads {
                            let held = held.as_ref();
                            let v = held.and_then(|held| curves.value::<4>(held, &spot));
                            read.put(v.as_ref().map(<[f64; 4]>::as_slice), &mut color);
                        }
                        colors.push(color);
                    }
                }
            }
            if !guide && strands.vertices[first..].iter().all(|v| v.radius == 0.0) {
                strands.truncate(first);
                continue;
            }
            let count = (strands.vertices.len() - first) as u32;
            let section = if guide { 0 } else { out.section(self.material) };
            let strands = match guide {
                true => &mut out.groom.guides,
                false => &mut out.groom.strands,
            };
            strands.strands.push([section, count]);
        }
        Ok(())
    }
}

/// The Bézier points of a segment of `basis`, each the weights of its four control points.
fn bezier_form(basis: CurveBasis) -> [[f64; 4]; 4] {
    const S: f64 = 1.0 / 6.0;
    match basis {
        CurveBasis::Bspline => [
            [S, 4.0 * S, S, 0.0],
            [0.0, 4.0 * S, 2.0 * S, 0.0],
            [0.0, 2.0 * S, 4.0 * S, 0.0],
            [0.0, S, 4.0 * S, S],
        ],
        CurveBasis::CatmullRom => [
            [0.0, 1.0, 0.0, 0.0],
            [-S, 1.0, S, 0.0],
            [0.0, S, 1.0, -S],
            [0.0, 0.0, 1.0, 0.0],
        ],
        CurveBasis::Bezier | CurveBasis::Hermite => [0, 1, 2, 3].map(|i| {
            let mut row = [0.0; 4];
            row[i] = 1.0;
            row
        }),
    }
}

/// How far the squares of a transform's scales can be apart and it still scales evenly: the
/// rounding of f32 matrices.
const EVEN: f64 = 64.0 * f32::EPSILON as f64;

/// Whether `linear` scales some directions more than others.
pub(super) fn uneven(linear: DMat3) -> bool {
    !mean_scale(linear, EVEN).1
}

/// The joints that pose a place among points that follow `skin`, given by the points it lies
/// between and their weights.
pub(super) fn blend(skin: &[Influences], at: &[(usize, f64)]) -> Influences {
    let at = at.iter().copied().filter(|p| p.1 != 0.0);
    // The weights add up to 1.
    if let Some((one, _)) = at.clone().next()
        && at.clone().all(|(i, _)| skin[i] == skin[one])
    {
        return skin[one];
    }
    let mut list: Vec<(u16, f32)> = Vec::with_capacity(4);
    for (i, w) in at {
        let (joints, weights) = skin[i];
        for (j, x) in joints.into_iter().zip(weights).filter(|p| p.1 > 0) {
            let x = w as f32 * orr_pack::mesh::unorm16(x);
            match list.iter_mut().find(|(k, _)| *k == j) {
                Some((_, sum)) => *sum += x,
                None => list.push((j, x)),
            }
        }
    }
    // A Catmull-Rom segment's outer points weigh less than nothing.
    list.retain(|(_, w)| *w > 0.0);
    skin::strongest(list)
}

/// The strands of a model being assembled.
#[derive(Default)]
pub(super) struct StrandBuilder {
    groom: GroomData,
    /// Scene material per section.
    materials: Vec<usize>,
    /// The mesh nodes that the groom's scalp holds.
    scalps: Vec<usize>,
}

impl StrandBuilder {
    pub(super) fn is_empty(&self) -> bool {
        self.groom.is_empty()
    }

    /// Adds `mesh` to the groom's scalp, once, by `placing`, the groom's space from its model's.
    pub(super) fn grow_on(&mut self, mesh: &ScalpMesh, placing: DMat4) {
        if !self.scalps.contains(&mesh.node) {
            self.scalps.push(mesh.node);
            mesh.add_to(&mut self.groom.scalp, placing);
        }
    }

    /// The section of `material`'s strands.
    fn section(&mut self, material: usize) -> u32 {
        let found = self.materials.iter().position(|&m| m == material);
        let at = found.unwrap_or_else(|| {
            self.materials.push(material);
            self.materials.len() - 1
        });
        at as u32
    }

    /// The groom, its sections by material, and their materials.
    pub(super) fn finish(self) -> (GroomData, Vec<usize>) {
        let Self {
            mut groom,
            materials,
            ..
        } = self;
        let mut sorted = materials.clone();
        sorted.sort_unstable();
        for [section, _] in &mut groom.strands.strands {
            let at = sorted.binary_search(&materials[*section as usize]);
            *section = at.expect("listed") as u32;
        }
        (groom, sorted)
    }
}
