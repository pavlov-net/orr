//! OpenSubdiv Far through the C shim in `osd.cpp`.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::marker::PhantomData;

use orr_pack::subd::PatchKind;
// The shim calls into the crate's library, which rustc links only for a crate the code names.
use opensubdiv_core_sys as _;

use super::{CageInput, CageValues, Scheme, SubdSettings};

#[repr(C)]
struct Cage {
    is_loop: c_int,
    vertex_count: c_int,
    face_count: c_int,
    face_counts: *const c_int,
    face_indices: *const c_int,
    crease_count: c_int,
    crease_pairs: *const c_int,
    crease_sharpness: *const f32,
    corner_count: c_int,
    corners: *const c_int,
    corner_sharpness: *const f32,
    hole_count: c_int,
    holes: *const c_int,
    left_handed: c_int,
    boundary: c_int,
    uv_linear: c_int,
    triangles: c_int,
    fvar_count: c_int,
    fvar_values: *const c_int,
    fvar_indices: *const c_int,
    isolation: c_int,
    smooth_isolation: c_int,
}

#[repr(C)]
struct Osd {
    _opaque: [u8; 0],
}

#[repr(C)]
struct OsdSurface {
    _opaque: [u8; 0],
}

#[repr(C)]
struct OsdField {
    _opaque: [u8; 0],
}

/// A place on a surface: a ptex face and where on it.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub(super) struct Place {
    ptex: c_int,
    uv: [f64; 2],
}

impl Place {
    pub(super) fn new(ptex: u32, uv: [f64; 2]) -> Self {
        Self {
            ptex: ptex as c_int,
            uv,
        }
    }
}

unsafe extern "C" {
    fn orr_osd_build(cage: *const Cage, error: *mut c_char, error_len: c_int) -> *mut Osd;
    fn orr_osd_surface_new(
        cage: *const Cage,
        error: *mut c_char,
        error_len: c_int,
    ) -> *mut OsdSurface;
    fn orr_osd_surface_free(surface: *mut OsdSurface);
    fn orr_osd_surface_topology(
        surface: *const OsdSurface,
        table: c_int,
        data: *mut *const c_int,
    ) -> c_int;
    fn orr_osd_surface_stencils(
        surface: *const OsdSurface,
        count: c_int,
        places: *const Place,
        error: *mut c_char,
        error_len: c_int,
    ) -> *mut Osd;
    fn orr_osd_field_new(
        surface: *const OsdSurface,
        channel: c_int,
        width: c_int,
        values: *const f64,
        error: *mut c_char,
        error_len: c_int,
    ) -> *mut OsdField;
    fn orr_osd_field_free(field: *mut OsdField);
    fn orr_osd_field_at(
        field: *const OsdField,
        count: c_int,
        places: *const Place,
        slopes: c_int,
        out: *mut f64,
    ) -> c_int;
    fn orr_osd_free(osd: *mut Osd);
    safe fn orr_osd_version() -> c_int;
    fn orr_osd_table(osd: *const Osd, table: c_int, data: *mut *const c_void) -> c_int;
}

const STENCIL_SIZES: c_int = 0;
const PATCH_TYPES: c_int = 3;
/// The sharpness from which on a crease or corner stays sharp for good
/// (`Sdc::Crease::SHARPNESS_INFINITE`).
pub(super) const ENDLESS: f32 = 10.0;

/// The tables of a [`Topology`].
const HOLES: c_int = 0;
const EDGES: c_int = 1;
const SHARP_EDGES: c_int = 2;
const SHARP_POINTS: c_int = 3;
/// What stays sharp however far it refines, in [`Topology`].
pub(super) const ALWAYS: u32 = 31;
/// A channel's stencil and patch tables, which channel `k` has from `TABLES * (k + 1)` on.
const TABLES: c_int = 6;

/// Points as stencils over the cage: point `i` is the sum of `weights[t] x cage[indices[t]]`
/// for `t` in `offsets[i]..offsets[i + 1]`. The first points of a [`Refined`] are the cage's own.
pub(crate) struct Stencils {
    offsets: Vec<u32>,
    pub(super) indices: Vec<u32>,
    pub(super) weights: Vec<f32>,
}

impl Stencils {
    /// The cage points of `point`, each with its weight.
    pub(crate) fn of(&self, point: usize) -> impl Iterator<Item = (usize, f64)> {
        let terms = self.terms(point);
        let indices = self.indices[terms.clone()].iter().map(|&i| i as usize);
        indices.zip(self.weights[terms].iter().map(|&w| f64::from(w)))
    }

    pub(super) fn terms(&self, point: usize) -> std::ops::Range<usize> {
        self.offsets[point] as usize..self.offsets[point + 1] as usize
    }

    pub(super) fn apply<const N: usize>(&self, cage: &[[f32; N]]) -> Vec<[f32; N]> {
        orr_pack::subd::apply_stencils(&self.offsets, &self.indices, &self.weights, cage)
    }
}

/// One patch table side (positions or a face-varying channel): per patch its type, points and
/// Far patch param.
pub(super) struct Patches {
    pub(super) types: Vec<PatchKind>,
    /// Points of patch `p` are `cvs[first[p]..first[p + 1]]`, indices into the stencils.
    pub(super) first: Vec<usize>,
    pub(super) cvs: Vec<u32>,
    /// Far's two packed `PatchParam` words.
    pub(super) params: Vec<[u32; 2]>,
}

pub(super) struct Refined {
    pub(super) stencils: Stencils,
    pub(super) patches: Patches,
    /// Those of each [`CageValues::FaceVarying`] of the cage, uvs then colors, in order.
    pub(super) fvar: Vec<(Stencils, Patches)>,
}

/// The topology arrays the shim reads, kept alive while it runs.
struct Arrays {
    counts: Vec<c_int>,
    indices: Vec<c_int>,
    creases: Vec<c_int>,
    crease_sharpness: Vec<f32>,
    corners: Vec<c_int>,
    corner_sharpness: Vec<f32>,
    holes: Vec<c_int>,
    /// Value count of each face-varying channel, and one after another their value index per face
    /// corner.
    fvar_values: Vec<c_int>,
    fvar_indices: Vec<c_int>,
}

fn int(v: u32) -> c_int {
    v as c_int
}

/// The value count and indices of a face-varying channel.
fn channel<T>(values: &CageValues<T>) -> Option<(usize, &Vec<u32>)> {
    match values {
        CageValues::FaceVarying(f) => Some((f.values.len(), &f.indices)),
        _ => None,
    }
}

impl Arrays {
    /// With the face-varying channels of the cage's uvs, then its colors.
    fn new(cage: &CageInput) -> Self {
        let uvs = cage.uvs.iter().filter_map(|u| channel(&u.values));
        let colors = cage.colors.iter().filter_map(|c| channel(&c.values));
        Self::with(cage, uvs.chain(colors))
    }

    fn with<'a>(cage: &CageInput, channels: impl Iterator<Item = (usize, &'a Vec<u32>)>) -> Self {
        let (mut fvar_values, mut fvar_indices) = (Vec::new(), Vec::new());
        for (values, indices) in channels {
            fvar_values.push(values as c_int);
            fvar_indices.extend(indices.iter().copied().map(int));
        }
        Self {
            counts: cage.face_counts.iter().copied().map(int).collect(),
            indices: cage.face_indices.iter().copied().map(int).collect(),
            creases: cage.creases.iter().flat_map(|c| c.edge.map(int)).collect(),
            crease_sharpness: cage.creases.iter().map(|c| c.sharpness).collect(),
            corners: cage.corners.iter().map(|c| int(c.point)).collect(),
            corner_sharpness: cage.corners.iter().map(|c| c.sharpness).collect(),
            holes: cage.holes.iter().copied().map(int).collect(),
            fvar_values,
            fvar_indices,
        }
    }

    fn cage(&self, cage: &CageInput, scheme: Scheme, settings: &SubdSettings) -> Cage {
        Cage {
            is_loop: c_int::from(scheme == Scheme::Loop),
            vertex_count: cage.positions.len() as c_int,
            face_count: self.counts.len() as c_int,
            face_counts: self.counts.as_ptr(),
            face_indices: self.indices.as_ptr(),
            crease_count: self.crease_sharpness.len() as c_int,
            crease_pairs: self.creases.as_ptr(),
            crease_sharpness: self.crease_sharpness.as_ptr(),
            corner_count: self.corners.len() as c_int,
            corners: self.corners.as_ptr(),
            corner_sharpness: self.corner_sharpness.as_ptr(),
            hole_count: self.holes.len() as c_int,
            holes: self.holes.as_ptr(),
            left_handed: c_int::from(cage.left_handed),
            boundary: c_int::from(cage.boundary.code()),
            uv_linear: c_int::from(cage.uv_linear.code()),
            triangles: c_int::from(cage.smooth_triangles),
            fvar_count: self.fvar_values.len() as c_int,
            fvar_values: self.fvar_values.as_ptr(),
            fvar_indices: self.fvar_indices.as_ptr(),
            isolation: c_int::from(settings.isolation),
            smooth_isolation: c_int::from(settings.smooth_isolation),
        }
    }
}

struct Handle(*mut Osd);

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the handle came from the shim and is freed once.
        unsafe { orr_osd_free(self.0) }
    }
}

/// OpenSubdiv's release, for cook keys.
pub(crate) fn release() -> String {
    format!("OpenSubdiv {}", orr_osd_version())
}

impl Handle {
    /// Table `table` of the shim as `T`: its 4-byte ints, or floats for weight tables.
    fn table<T: bytemuck::Pod>(&self, table: c_int) -> &[T] {
        let mut data = std::ptr::null();
        // SAFETY: the shim returns a pointer to `n` 4-byte values that live as long as the
        // handle.
        let words: &[u32] = unsafe {
            let n = orr_osd_table(self.0, table, &raw mut data);
            slice(data.cast(), n)
        };
        bytemuck::cast_slice(words)
    }

    fn stencils(&self, base: c_int) -> Stencils {
        let mut offsets = vec![0u32];
        for &s in self.table::<u32>(base) {
            offsets.push(offsets.last().unwrap() + s);
        }
        Stencils {
            offsets,
            indices: self.table::<u32>(base + 1).to_vec(),
            weights: self.table::<f32>(base + 2).to_vec(),
        }
    }

    fn patches(&self, base: c_int) -> Patches {
        let types: Vec<PatchKind> = self
            .table::<i32>(base)
            .iter()
            .map(|&t| {
                u8::try_from(t)
                    .ok()
                    .and_then(|t| PatchKind::try_from(t).ok())
                    .expect("the shim stores only the patch kinds it names")
            })
            .collect();
        let raw = self.table::<i32>(base + 1);
        let mut first = Vec::with_capacity(types.len() + 1);
        let mut cvs = Vec::with_capacity(raw.len());
        let mut at = 0;
        for &t in &types {
            first.push(cvs.len());
            let n = t.cv_count();
            let own = &raw[at..at + n];
            // Points beyond a boundary have no weight; keep their index valid.
            let fill = own.iter().copied().find(|&i| i >= 0).unwrap_or(0) as u32;
            cvs.extend(own.iter().map(|&i| if i >= 0 { i as u32 } else { fill }));
            at += n;
        }
        first.push(cvs.len());
        let params = self.table::<[u32; 2]>(base + 2).to_vec();
        Patches {
            types,
            first,
            cvs,
            params,
        }
    }
}

/// What `make` returns, or the error it writes to the buffer it takes with its length.
fn made<T>(make: impl FnOnce(*mut c_char, c_int) -> *mut T) -> Result<*mut T, String> {
    let mut error = [0 as c_char; 512];
    let out = make(error.as_mut_ptr(), error.len() as c_int);
    match out.is_null() {
        true => Err(format!("OpenSubdiv: {}", message(&error))),
        false => Ok(out),
    }
}

/// The `n` values at `data`, which the shim leaves null for none.
///
/// # Safety
///
/// `data` holds `n` values for `'a`.
unsafe fn slice<'a, T>(data: *const T, n: c_int) -> &'a [T] {
    match n {
        0 => &[],
        // SAFETY: the caller's.
        n => unsafe { std::slice::from_raw_parts(data, n as usize) },
    }
}

fn message(buf: &[c_char]) -> String {
    // SAFETY: the shim writes a nul-terminated string into the buffer.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub(super) fn refine(cage: &CageInput, settings: &SubdSettings) -> Result<Refined, String> {
    let arrays = Arrays::new(cage);
    let desc = arrays.cage(cage, Scheme::CatmullClark, settings);
    // SAFETY: `desc` points into `arrays`, which outlives the call.
    let h = made(|error, len| unsafe { orr_osd_build(&raw const desc, error, len) });
    let h = Handle(h?);
    let fvar = (1..=desc.fvar_count).map(|k| {
        let base = TABLES * k;
        (h.stencils(base), h.patches(base + PATCH_TYPES))
    });
    Ok(Refined {
        fvar: fvar.collect(),
        stencils: h.stencils(STENCIL_SIZES),
        patches: h.patches(PATCH_TYPES),
    })
}

/// A cage's limit surface, to evaluate anywhere.
pub(super) struct Surface {
    handle: *mut OsdSurface,
    /// The values a field takes: one per cage point, or per value of each face-varying channel.
    points: usize,
    channels: Vec<usize>,
}

impl Drop for Surface {
    fn drop(&mut self) {
        // SAFETY: the handle came from the shim and is freed once.
        unsafe { orr_osd_surface_free(self.handle) }
    }
}

/// A cage as OpenSubdiv takes it.
#[derive(Copy, Clone)]
pub(super) struct Topology<'a> {
    /// Per face, whether it is no part of the surface: 0 or 1.
    pub(super) holes: &'a [c_int],
    /// Per face corner, the edge from it to the face's next. Two corners name one where their
    /// faces share it.
    pub(super) edges: &'a [u32],
    /// Per edge, how many levels it stays sharp for: [`ALWAYS`] for a crease of the surface.
    pub(super) sharp_edges: &'a [u32],
    /// Per point, how many levels it stays sharp for by a sharpness of its own: [`ALWAYS`] for a
    /// tip of the surface.
    pub(super) sharp_points: &'a [u32],
}

/// What the values of a [`Field`] stand at.
#[derive(Copy, Clone)]
pub(super) enum Basis {
    /// The cage's points.
    Vertex,
    /// The values of the surface's face-varying channel of this index.
    FaceVarying(usize),
}

impl Surface {
    /// The limit surface that `scheme` gives `cage`, its face-varying channels those of `values`
    /// that interpolate so.
    pub(super) fn new<T>(
        cage: &CageInput,
        scheme: Scheme,
        values: &[CageValues<T>],
        settings: &SubdSettings,
    ) -> Result<Self, String> {
        let arrays = Arrays::with(cage, values.iter().filter_map(channel));
        Self::of(cage, scheme, &arrays, settings)
    }

    fn of(
        cage: &CageInput,
        scheme: Scheme,
        arrays: &Arrays,
        settings: &SubdSettings,
    ) -> Result<Self, String> {
        let desc = arrays.cage(cage, scheme, settings);
        // SAFETY: `desc` points into `arrays`, which outlives the call.
        let handle = made(|error, len| unsafe { orr_osd_surface_new(&raw const desc, error, len) });
        Ok(Self {
            handle: handle?,
            points: cage.positions.len(),
            channels: arrays.fvar_values.iter().map(|&n| n as usize).collect(),
        })
    }

    pub(super) fn topology(&self) -> Topology<'_> {
        let table = |table| {
            let mut data = std::ptr::null();
            // SAFETY: the shim returns a pointer to `n` ints that live as long as the handle.
            unsafe {
                let n = orr_osd_surface_topology(self.handle, table, &raw mut data);
                slice(data, n)
            }
        };
        Topology {
            holes: table(HOLES),
            edges: bytemuck::cast_slice(table(EDGES)),
            sharp_edges: bytemuck::cast_slice(table(SHARP_EDGES)),
            sharp_points: bytemuck::cast_slice(table(SHARP_POINTS)),
        }
    }

    /// `values` over the surface, one for each that `basis` has and three or four numbers wide.
    pub(super) fn field<const N: usize>(
        &self,
        basis: Basis,
        values: &[[f64; N]],
    ) -> Result<Field<'_, N>, String> {
        const { assert!(N == 3 || N == 4, "the shim takes no other width") };
        let (channel, count) = match basis {
            Basis::Vertex => (-1, self.points),
            Basis::FaceVarying(k) => (k as c_int, self.channels[k]),
        };
        assert_eq!(values.len(), count);
        // SAFETY: the surface has the channel, `values` holds what the shim reads, and the field
        // borrows the surface.
        let handle = made(|error, len| unsafe {
            let values = values.as_ptr().cast();
            orr_osd_field_new(self.handle, channel, N as c_int, values, error, len)
        });
        Ok(Field {
            handle: handle?,
            _surface: PhantomData,
        })
    }

    /// The surface's points at `places` as stencils over the cage's.
    pub(super) fn stencils(&self, places: &[Place]) -> Result<Stencils, String> {
        let count = places.len() as c_int;
        // SAFETY: the shim reads `count` places.
        let h = made(|error, len| unsafe {
            orr_osd_surface_stencils(self.handle, count, places.as_ptr(), error, len)
        });
        Ok(Handle(h?).stencils(STENCIL_SIZES))
    }
}

/// Values over a [`Surface`], `N` numbers wide.
pub(super) struct Field<'a, const N: usize> {
    handle: *mut OsdField,
    _surface: PhantomData<&'a Surface>,
}

// SAFETY: the shim evaluates a field from any number of threads at once.
unsafe impl<const N: usize> Sync for Field<'_, N> {}

impl<const N: usize> Drop for Field<'_, N> {
    fn drop(&mut self) {
        // SAFETY: the handle came from the shim and is freed once.
        unsafe { orr_osd_field_free(self.handle) }
    }
}

impl<const N: usize> Field<'_, N> {
    /// Its values at `places`.
    pub(super) fn at(&self, places: &[Place]) -> Vec<[f64; N]> {
        let mut out = vec![[0.0; N]; places.len()];
        self.evaluate(places, false, out.as_flattened_mut());
        out
    }

    /// Its values at `places`, each with its derivative along u and that along v.
    pub(super) fn slopes(&self, places: &[Place]) -> Vec<[[f64; N]; 3]> {
        let mut out = vec![[[0.0; N]; 3]; places.len()];
        let flat = out.as_flattened_mut().as_flattened_mut();
        self.evaluate(places, true, flat);
        out
    }

    fn evaluate(&self, places: &[Place], slopes: bool, out: &mut [f64]) {
        assert_eq!(out.len(), places.len() * N * if slopes { 3 } else { 1 });
        let (count, slopes) = (places.len() as c_int, c_int::from(slopes));
        // SAFETY: the shim reads the places, and `out` holds what it writes for them.
        let found = unsafe {
            orr_osd_field_at(
                self.handle,
                count,
                places.as_ptr(),
                slopes,
                out.as_mut_ptr(),
            )
        };
        assert_ne!(found, 0, "a place on no face of the surface");
    }
}

/// The limit at ptex locations `(face, s, t)` of what [`limit`] is asked for.
#[cfg(test)]
pub(super) struct Limit {
    pub(super) points: Vec<[f32; 3]>,
    /// The cage's first face-varying uv and color, where it has them.
    pub(super) uvs: Vec<[f32; 4]>,
    pub(super) colors: Vec<[f32; 4]>,
}

/// OpenSubdiv's own limit of `cage`, whose channels go through it as [`refine`] has them.
#[cfg(test)]
pub(super) fn limit(cage: &CageInput, settings: &SubdSettings, at: &[(u32, f32, f32)]) -> Limit {
    let surface = Surface::of(cage, Scheme::CatmullClark, &Arrays::new(cage), settings).unwrap();
    let place = |&(ptex, s, t): &(u32, f32, f32)| Place::new(ptex, [s, t].map(f64::from));
    let places: Vec<Place> = at.iter().map(place).collect();
    let on_channel = |k: usize, values: &[[f64; 4]]| -> Vec<[f32; 4]> {
        let field = surface.field(Basis::FaceVarying(k), values).unwrap();
        let values = field.at(&places);
        values.iter().map(|v| v.map(|x| x as f32)).collect()
    };
    let points: Vec<[f64; 3]> = cage
        .positions
        .iter()
        .map(|p| p.as_dvec3().to_array())
        .collect();
    let points = surface.field(Basis::Vertex, &points).unwrap().at(&places);
    fn first<T>(values: &CageValues<T>) -> Option<&[T]> {
        match values {
            CageValues::FaceVarying(f) => Some(&f.values),
            _ => None,
        }
    }
    let uvs = cage.uvs.iter().filter_map(|u| first(&u.values));
    let channels = uvs.clone().count();
    let uvs = uvs.take(1).flat_map(|uvs| {
        let wide = uvs.iter().map(|uv| [uv.x, uv.y, 0.0, 0.0].map(f64::from));
        on_channel(0, &wide.collect::<Vec<_>>())
    });
    let colors = cage.colors.iter().filter_map(|c| first(&c.values));
    let colors = colors.take(1).flat_map(|colors| {
        let wide = colors.iter().map(|c| c.as_dvec4().to_array());
        on_channel(channels, &wide.collect::<Vec<_>>())
    });
    Limit {
        points: points.iter().map(|p| p.map(|x| x as f32)).collect(),
        uvs: uvs.collect(),
        colors: colors.collect(),
    }
}
