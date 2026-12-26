//! Fields of Gaussian splats: the memory and the acceleration structure of one field, which any
//! number of producer entries place in scenes.
//!
//! A field's splats share one BLAS of a box each. A box holds its splat down to the opacity that
//! rays cut it off at (`splats.slang`).

use std::sync::Arc;
use std::time::Duration;

use bytemuck::Zeroable;
use half::f16;
use orr_gpu::{
    Allocation, ClassicAs, ClassicBuild, ClassicDesc, ClassicGeometry, ClassicKind, Device,
    GpuAddress, Hazards, MemoryKind, MemoryPriority, Queue, QueueKind, RtasFlags, Stages,
};
use orr_math::{Mat3, Quat, Vec3};
use orr_pack::Aabb;

use crate::producer::{Built, scratch_align};
use crate::scene::{InstanceFlags, TransformGroupId};
use crate::shaders::orr_shaders::trace::CLASS_SPLAT;
use crate::shaders::splats::{HARMONIC_WORDS_1, HARMONIC_WORDS_2, HARMONIC_WORDS_3, SPLAT_CUTOFF};
use crate::shaders::types::ProducerStateGpu;
use crate::{Result, SceneFeatures, SplatGpu};

/// Bytes a field uploads at a time.
const STAGING: usize = 64 << 20;
/// How long an upload or a build may take.
const WAIT: Duration = Duration::from_secs(60);
/// The thinnest a splat may be, of its largest standard deviation: below that its shape is lost to
/// the rounding of its rotation.
const THINNEST: f32 = 1e-6;

/// One splat of a [`SplatField`]: a 3D Gaussian of light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Splat {
    /// Its center, in the field's space.
    pub position: [f32; 3],
    /// The quaternion (x, y, z, w) that turns its axes into the field's.
    pub rotation: [f32; 4],
    /// Its standard deviations along its axes, not their logarithms.
    pub scale: [f32; 3],
    /// Its opacity at the center, 0 to 1, not its logit.
    pub opacity: f32,
    /// Its color, to which [`SplatFieldDesc::harmonics`] add. Captures that store a degree-0
    /// coefficient $c$ mean $0.5 + 0.28209479 c$.
    pub color: [f32; 3],
}

/// What a [`SplatField`] holds.
#[derive(Clone, Copy, Debug, Default)]
pub struct SplatFieldDesc<'a> {
    /// The splats. One that no ray can meet is dropped: with an opacity of at most 0.0113, a size
    /// of 0, or a number that is not finite.
    pub splats: &'a [Splat],
    /// Per splat, the coefficients of the real spherical harmonics from degree 1 on, by degree and
    /// then by order from the lowest: none, 3, 8 or 15 of them, the same for every splat. The basis,
    /// its signs and its direction, from the eye to the splat in the field's space, are those of the
    /// reference implementation of 3D Gaussian splatting.
    pub harmonics: &'a [[f32; 3]],
    /// The colors are linear Rec.709. Without it they are sRGB, as captures from photographs are.
    pub linear: bool,
}

/// A field of Gaussian splats in GPU memory, which
/// [`SceneWriter::set_splats`](crate::SceneWriter::set_splats) places in scenes.
pub struct SplatField {
    splats: Allocation<SplatGpu>,
    harmonics: Allocation<u32>,
    harmonic_words: u32,
    linear: bool,
    count: u32,
    /// The box of all of its splats' boxes.
    bounds: Aabb,
    /// None without splats. The memory is held while the structure lives.
    blas: Option<(ClassicAs, Allocation<u8>)>,
}

/// A [`SplatField`]'s place in a scene.
#[derive(Clone, Copy)]
pub struct SplatsDesc<'a> {
    /// The field.
    pub field: &'a Arc<SplatField>,
    /// Group and index of its transform.
    pub transform: (TransformGroupId, u32),
    /// What the field's white emits, in nits. A splat's light is the light it was captured with:
    /// the scene's lights add none to it.
    pub white_nits: f32,
}

impl SplatField {
    /// Uploads `desc` and builds its acceleration structure. This submits to the render queue, so
    /// call it on that queue's owner thread, and blocks until the work has completed. Panics with a
    /// number of harmonics no degree has.
    pub fn new(device: &Device, desc: &SplatFieldDesc<'_>) -> Result<Arc<Self>> {
        let per_splat = desc.harmonics.len() / desc.splats.len().max(1);
        let harmonic_words = match per_splat {
            0 => 0,
            3 => HARMONIC_WORDS_1,
            8 => HARMONIC_WORDS_2,
            15 => HARMONIC_WORDS_3,
            _ => panic!("{per_splat} harmonics per splat; 0, 3, 8 or 15"),
        };
        assert_eq!(
            desc.harmonics.len(),
            per_splat * desc.splats.len(),
            "every splat has the same number of harmonics"
        );
        let mut whole = Aabb::EMPTY;
        let mut splats = Vec::with_capacity(desc.splats.len());
        let mut boxes = Vec::with_capacity(desc.splats.len());
        let mut harmonics = Vec::with_capacity(desc.splats.len() * harmonic_words as usize);
        for (i, splat) in desc.splats.iter().enumerate() {
            let own = &desc.harmonics[per_splat * i..][..per_splat];
            let Some(packed) = pack(splat) else {
                continue;
            };
            if own.iter().flatten().any(|c| !c.is_finite()) {
                continue;
            }
            let around = bounds(&packed);
            whole.union(&around);
            boxes.push(around);
            splats.push(packed);
            pack_harmonics(own, harmonic_words, &mut harmonics);
        }
        let queue = device.queue(QueueKind::Render).expect("render queue");
        Ok(Arc::new(Self {
            harmonics: upload(device, queue, &harmonics, "splat harmonics")?,
            blas: match boxes.is_empty() {
                true => None,
                false => Some(build(device, queue, &boxes)?),
            },
            count: splats.len() as u32,
            splats: upload(device, queue, &splats, "splats")?,
            harmonic_words,
            linear: desc.linear,
            bounds: whole,
        }))
    }

    /// Makes `built`, an entry of nothing, the entry that shows this field, its white of `white_nits`.
    pub(crate) fn fill(self: &Arc<Self>, white_nits: f32, built: &mut Built) {
        built.batch.splats = self.splats.gpu();
        built.batch.harmonics = self.harmonics.gpu();
        built.batch.harmonic_words = self.harmonic_words;
        built.batch.splat_linear = self.linear.into();
        built.batch.splat_nits = white_nits;
        built.record.class_id = CLASS_SPLAT;
        built.record.flags = u32::from((InstanceFlags::RASTER | InstanceFlags::RAY).0);
        built.producer.features |= SceneFeatures::SPLATS;
        built.producer.splats = Some(Arc::clone(self));
        // `producer.slang`'s `ordered`.
        let ordered = |v: [f32; 3]| {
            v.map(|f| match f.to_bits() {
                u if u >> 31 != 0 => !u,
                u => u | 1 << 31,
            })
        };
        built.state = ProducerStateGpu {
            lo: ordered(self.bounds.min),
            clusters: self.count,
            hi: ordered(self.bounds.max),
            blas: self.blas.as_ref().map_or(0, |(blas, _)| blas.address().0),
            ..Zeroable::zeroed()
        };
    }
}

/// `splat` as rays read it; none where they can't meet it.
fn pack(splat: &Splat) -> Option<SplatGpu> {
    let rotation = Quat::from_array(splat.rotation);
    let scale = Vec3::from_array(splat.scale).abs();
    let size = scale.max_element();
    let color = splat.color.map(f16::from_f32);
    let finite = Vec3::from_array(splat.position).is_finite()
        && color.iter().all(|c| c.is_finite())
        && rotation.is_finite()
        && scale.is_finite();
    let opacity = (splat.opacity.clamp(0.0, 1.0) * 65535.0).round() as u32;
    if !(finite && size > 0.0 && rotation.length_squared() > 0.0 && opacity > SPLAT_CUTOFF) {
        return None;
    }
    let turn = rotation
        .normalize()
        .to_array()
        .map(|c| u32::from((c * 32767.0).round() as i16 as u16));
    let [r, g, b] = color.map(|c| u32::from(c.to_bits()));
    Some(SplatGpu {
        position: splat.position,
        rotation: [turn[0] | turn[1] << 16, turn[2] | turn[3] << 16],
        scale: scale.max(Vec3::splat(size * THINNEST)).to_array(),
        color: [r | g << 16, b | opacity << 16],
    })
}

/// Appends a splat's `coefficients` in `words` words, as `splats.slang`'s `harmonic` reads them.
fn pack_harmonics(coefficients: &[[f32; 3]], words: u32, out: &mut Vec<u32>) {
    let largest = coefficients
        .iter()
        .flatten()
        .fold(0.0f32, |m, c| m.max(c.abs()));
    // The power of two at or above the largest.
    let exponent = (largest.log2().ceil() as i32).clamp(-126, 127);
    let step = 2f32.powi(exponent) / 127.0;
    let mut bytes = [0u8; 4 * HARMONIC_WORDS_3 as usize];
    bytes[0] = (exponent + 128) as u8;
    for (to, c) in bytes[1..].iter_mut().zip(coefficients.iter().flatten()) {
        *to = (c / step).round().clamp(-127.0, 127.0) as i8 as u8;
    }
    let words = &bytes[..4 * words as usize];
    out.extend(words.as_chunks().0.iter().map(|&w| u32::from_le_bytes(w)));
}

/// The box around splat `g` where its opacity is above the cutoff.
fn bounds(g: &SplatGpu) -> Aabb {
    let [x, y, z, w] = [
        g.rotation[0],
        g.rotation[0] >> 16,
        g.rotation[1],
        g.rotation[1] >> 16,
    ]
    .map(|c| f32::from(c as u16 as i16));
    let axes = Mat3::from_quat(Quat::from_xyzw(x, y, z, w).normalize());
    let over = (g.color[1] >> 16) as f32 / SPLAT_CUTOFF as f32;
    // Wider than the shader's rounding of a response at the cutoff.
    let reach = (2.0 * over.ln()).sqrt() + 1e-3;
    let half = Mat3::from_diagonal(Vec3::from_array(g.scale) * reach).mul_mat3(&axes.transpose());
    let half = Vec3::new(
        half.x_axis.length(),
        half.y_axis.length(),
        half.z_axis.length(),
    );
    let center = Vec3::from_array(g.position);
    Aabb {
        min: (center - half).to_array().map(f32::next_down),
        max: (center + half).to_array().map(f32::next_up),
    }
}

/// Device-local memory of `values`, there when this returns.
fn upload<T: bytemuck::Pod>(
    device: &Device,
    queue: &Queue,
    values: &[T],
    name: &str,
) -> Result<Allocation<T>> {
    let out = device.gpu_malloc::<T>(MemoryKind::DeviceLocal, values.len().max(1) as u64, name)?;
    let bytes: &[u8] = bytemuck::cast_slice(values);
    if bytes.is_empty() {
        return Ok(out);
    }
    let room = bytes.len().min(STAGING);
    let mut staging = device.gpu_malloc::<u8>(MemoryKind::Upload, room as u64, "splat upload")?;
    for (i, chunk) in bytes.chunks(room).enumerate() {
        staging.as_mut_slice().expect("upload memory is mapped")[..chunk.len()]
            .copy_from_slice(chunk);
        let mut list = queue.command_list()?;
        let to = out.gpu().cast::<u8>().offset((i * room) as u64);
        list.copy(to, staging.gpu(), chunk.len() as u64);
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        queue.wait(queue.submit(vec![list], &[])?, WAIT)?;
    }
    Ok(out)
}

/// The BLAS of `boxes`, compacted.
fn build(device: &Device, queue: &Queue, boxes: &[Aabb]) -> Result<(ClassicAs, Allocation<u8>)> {
    let boxes_gpu = upload(device, queue, boxes, "splat boxes")?;
    let desc = ClassicDesc {
        kind: ClassicKind::Blas,
        flags: RtasFlags::FAST_TRACE,
        geometry: ClassicGeometry::Aabbs {
            boxes: boxes_gpu.gpu().cast(),
            count: boxes.len() as u32,
            opaque: false,
        },
    };
    let create = |bytes: u64| -> Result<(ClassicAs, Allocation<u8>)> {
        let memory = device.gpu_malloc_with_priority(
            MemoryKind::DeviceLocal,
            MemoryPriority::High,
            bytes,
            "splat BLAS",
        )?;
        let blas = device.create_classic_as(ClassicKind::Blas, bytes, &memory, 0)?;
        Ok((blas, memory))
    };
    let sizes = device.classic_sizes(&desc);
    let (full, _memory) = create(sizes.result_max)?;
    let align = scratch_align(device);
    let scratch = device.gpu_malloc::<u8>(
        MemoryKind::DeviceLocal,
        sizes.scratch + align,
        "splat BLAS scratch",
    )?;
    let compacted = device.gpu_malloc::<u64>(MemoryKind::Readback, 1, "splat BLAS size")?;
    let mut list = queue.command_list()?;
    list.build_classic(&ClassicBuild {
        desc: &desc,
        dst: &full,
        scratch: GpuAddress(scratch.gpu().address().0.next_multiple_of(align)),
    });
    list.classic_compacted_size(&full, compacted.gpu());
    list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
    queue.wait(queue.submit(vec![list], &[])?, WAIT)?;
    // A large field's boxes and scratch go before its second structure comes.
    drop((boxes_gpu, scratch));
    device.collect_garbage();
    let small = create(compacted.as_slice().expect("readback memory is mapped")[0])?;
    let mut list = queue.command_list()?;
    list.compact_classic(&small.0, &full);
    queue.wait(queue.submit(vec![list], &[])?, WAIT)?;
    Ok(small)
}
