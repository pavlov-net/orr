//! The splats class: a field of 3D Gaussian splats ([`orr_pack::splats`]), read when it cooks.
//!
//! A field keeps its source's local space, and the layout places it with the source's whole
//! transform. Its splats are stored along a Morton curve through their centers, so near ones compress
//! together. Splats that no ray can meet are dropped, as [`Splats::push`] says, and harmonics past
//! degree 3 are left out.

use orr_pack::splats::{MAX_DEGREE, SCHEMA, Splat, Splats, harmonics};
use orr_pack::{Aabb, ArchiveWriter, BlobIn, Filter, Hash32};

use crate::import::curve;
use crate::par::prelude::*;
use crate::state::{Memo, update};
use crate::{Result, mount};

/// The spherical harmonic of degree 0, which the light at the coefficients' 0.5 adds to.
const DEGREE_0: f32 = 0.282_094_8;

/// Peak bytes of a field's cook per splat, an estimate: the source's numbers of up to 59 floats,
/// the records and what compresses them.
pub(crate) const BYTES_PER_SPLAT: u64 = 500;

/// Splats one task packs.
const BLOCK: usize = 1 << 14;

/// The splats of a field as glTF's `KHR_gaussian_splatting` and USD's `ParticleField` state them.
#[derive(Debug, Default)]
pub(crate) struct SplatsData {
    /// The center of each.
    pub(crate) positions: Vec<[f32; 3]>,
    /// The quaternion (x, y, z, w) of each; empty: none is turned.
    pub(crate) rotations: Vec<[f32; 4]>,
    /// The standard deviations of each along its axes; empty: 1.
    pub(crate) scales: Vec<[f32; 3]>,
    /// The opacity of each at its center; empty: 1.
    pub(crate) opacities: Vec<f32>,
    /// The spherical harmonics of each, one splat after the other, by degree from 0 and then by order
    /// from the lowest; empty: gray of 0.5.
    pub(crate) coefficients: Vec<[f32; 3]>,
    /// The degree `coefficients` go up to.
    pub(crate) degree: u32,
    /// The colors are linear Rec.709, else sRGB.
    pub(crate) linear: bool,
}

type LoadSplats = dyn FnOnce(&Memo) -> Result<SplatsData> + Send + Sync;

/// A field of a scene source, read when its cook starts.
pub(crate) struct SceneSplats {
    /// What names it in its source ([`orr_pack::names::splats`]).
    pub(crate) field: String,
    /// Splats of the source.
    pub(crate) count: u64,
    /// Hash of everything `load` reads.
    pub(crate) source: Hash32,
    pub(crate) load: Box<LoadSplats>,
}

impl SceneSplats {
    /// Field `field` of splats read already.
    pub(crate) fn held(field: String, data: SplatsData) -> Self {
        let mut h = blake3::Hasher::new();
        for bytes in [
            bytemuck::cast_slice(&data.positions),
            bytemuck::cast_slice(&data.rotations),
            bytemuck::cast_slice(&data.scales),
            bytemuck::cast_slice(&data.opacities),
            bytemuck::cast_slice(&data.coefficients),
            &[data.degree as u8, data.linear.into()],
        ] {
            h.update(&(bytes.len() as u64).to_le_bytes());
            update(&mut h, bytes);
        }
        let count = data.positions.len() as u64;
        Self {
            field,
            count,
            source: Hash32(*h.finalize().as_bytes()),
            load: Box::new(move |_| Ok(data)),
        }
    }
}

impl SplatsData {
    /// Its splats, and what to warn of them.
    fn pack(&self) -> (Splats, Vec<String>) {
        let mut bounds = Aabb::EMPTY;
        let finite = |p: &[f32; 3]| p.iter().all(|x| x.is_finite());
        for &p in self.positions.iter().filter(|p| finite(p)) {
            bounds.extend(p);
        }
        let code = curve(&bounds);
        let mut order: Vec<(u64, u32)> = (0..self.positions.len() as u32)
            .into_par_iter()
            .light()
            .map(|i| (code(self.positions[i as usize]), i))
            .collect();
        order.par_sort_unstable();

        let parts = order.par_chunks(BLOCK).map(|order| self.pack_block(order));
        let parts: Vec<_> = parts.collect();
        let mut out = Splats::new(self.degree.min(MAX_DEGREE), self.linear);
        let (mut broken, mut beyond) = (0, 0);
        let mut fields = Vec::with_capacity(parts.len());
        for (field, counts) in parts {
            fields.push(field);
            broken += counts[0];
            beyond += counts[1];
        }
        out.append(&fields);
        let mut warnings = Vec::new();
        if broken > 0 {
            warnings.push(format!(
                "{broken} splats with a number that is not finite are dropped"
            ));
        }
        if beyond > 0 {
            warnings.push(format!(
                "{beyond} splats with an opacity outside 0 to 1 are clamped"
            ));
        }
        if self.degree > MAX_DEGREE {
            warnings.push(format!(
                "spherical harmonics of degree {}, of which degree {MAX_DEGREE} is the last cooked",
                self.degree
            ));
        }
        (out, warnings)
    }
    /// The splats that `order` names by its second numbers; how many hold a number that is not finite,
    /// and how many an opacity outside 0 to 1.
    fn pack_block(&self, order: &[(u64, u32)]) -> (Splats, [usize; 2]) {
        let degree = self.degree.min(MAX_DEGREE);
        let stride = harmonics(self.degree) + 1;
        let mut out = Splats::new(degree, self.linear);
        let zero = vec![[0.0; 3]; harmonics(degree)];
        let (mut broken, mut beyond) = (0, 0);
        for &(_, i) in order {
            let i = i as usize;
            let own = self.coefficients.get(stride * i..stride * (i + 1));
            let base = own.map_or([0.0; 3], |c| c[0]);
            let unturned = [0.0, 0.0, 0.0, 1.0];
            let splat = Splat {
                position: self.positions[i],
                rotation: self.rotations.get(i).copied().unwrap_or(unturned),
                scale: self.scales.get(i).copied().unwrap_or([1.0; 3]),
                opacity: self.opacities.get(i).copied().unwrap_or(1.0),
                color: base.map(|c| 0.5 + DEGREE_0 * c),
            };
            let own = own.map_or(&zero[..], |c| &c[1..][..zero.len()]);
            let numbers = [
                &splat.position[..],
                &splat.rotation,
                &splat.scale,
                &splat.color,
            ];
            let mut numbers = numbers.into_iter().chain([own.as_flattened()]).flatten();
            broken += usize::from(!numbers.all(|x| x.is_finite()) || splat.opacity.is_nan());
            beyond += usize::from(splat.opacity < 0.0 || splat.opacity > 1.0);
            out.push(&splat, own);
        }
        (out, [broken, beyond])
    }
}

/// Adds the entry of the field `data` states; returns what to warn of.
pub(crate) fn cook(
    w: &mut ArchiveWriter,
    name: &str,
    class: u16,
    key: Hash32,
    data: SplatsData,
) -> Result<Vec<String>> {
    let (splats, warnings) = data.pack();
    drop(data);
    let head = splats.header();
    let mut blobs = vec![mount(bytemuck::bytes_of(&head))];
    // The mount takes the splats' boxes from their records.
    blobs.extend((0..head.pages()).map(|p| BlobIn {
        cpu: true,
        filter: Filter::BytePlanes4,
        ..BlobIn::new(bytemuck::cast_slice(splats.page(p).0))
    }));
    if head.degree > 0 {
        // As GDeflate these are no smaller, and NVIDIA's driver 621.47 hangs decompressing some.
        blobs.extend((0..head.pages()).map(|p| BlobIn {
            cpu: true,
            ..BlobIn::new(bytemuck::cast_slice(splats.page(p).1))
        }));
    }
    w.add(name, class, SCHEMA, key, &blobs)?;
    Ok(warnings)
}
