//! Skinned pools: copies of one rig in a scene, their placement, their palettes and the
//! frame's pose jobs.

use orr::gpu::{Allocation, Device, GpuPtr, Hazards, MemoryKind, SpecData, Stages};
use orr::math::{Affine3, DVec3, Mat3, Vec3};
use orr::pack::AffineRows;
use orr::scene::{
    GroupKind, GroupWriter, InstanceFlags, InstanceRange, ModelId, PipelineId, SceneCompute,
    SceneId, SceneWriter, SkeletonRef, SkinnedDesc, TransformGroupDesc, TransformGroupId,
};
use orr::{Renderer, Result};
use orr_shaders::bytemuck::{Pod, Zeroable};

use crate::blend::Sample;
use crate::rig::Rig;
use crate::shaders::joints;
use crate::shaders::pose::{self, ClipGpu, JobGpu, PieceGpu, PoolGpu, SampleGpu};
use crate::slots::{Slot, SlotId, Slots, Source};

/// Slots of a pool: the pose kernel takes one row of workgroups per job.
pub const MAX_SLOTS: u32 = 0xffff;

/// The pipelines of the pose kernel and of [`JointReads`](crate::JointReads), shared by every pool
/// of a renderer.
#[derive(Clone, Copy, Debug)]
pub struct PoseKernels {
    sample: PipelineId,
    chain: PipelineId,
    palette: PipelineId,
    pub(crate) joints: PipelineId,
}

impl PoseKernels {
    /// Creates the pipelines in the renderer whose scenes the pools live in.
    pub fn new(renderer: &mut Renderer) -> Result<Self> {
        let mut create =
            |module, entry| renderer.compute_pipeline(module, entry, SpecData::default());
        Ok(Self {
            sample: create(&pose::MODULE, "sample")?,
            chain: create(&pose::MODULE, "chain")?,
            palette: create(&pose::MODULE, "palette")?,
            joints: create(&joints::MODULE, "main")?,
        })
    }
}

/// One skinned mesh of a pool's rig.
#[derive(Clone, Copy, Debug)]
pub struct PieceDesc<'a> {
    /// A model with a skinned mesh, resident in the scene's renderer.
    pub model: ModelId,
    /// The skeleton the model was cooked with ([`orr::Renderer::model_skeleton`]), whose inverse
    /// binds its palette entries take. orr spaces the copies' palette entries by the model's own
    /// joint count, so another skeleton here poses the copies wrongly, unseen by the pool.
    pub skeleton: SkeletonRef,
    /// For each joint of `skeleton`, the rig joint that poses it ([`crate::joint_remap`]).
    /// None for a model skinned to the rig's own skeleton.
    pub remap: Option<&'a [u16]>,
    /// As [`SkinnedDesc::material_set`].
    pub material_set: Option<u32>,
    /// As [`SkinnedDesc::flags`]: whether the copies raster and are traced.
    pub flags: InstanceFlags,
    /// As [`SkinnedDesc::rt_range`].
    pub rt_range: f32,
}

/// A pool of skinned copies of one rig. Of its scene's capacities ([`orr::scene::SceneDesc`]) it
/// takes two transform groups, and [`Self::capacity`] instances and skinned copies for each piece.
#[derive(Clone, Copy)]
pub struct PoolDesc<'a> {
    /// The scene the pool is made in: the one the writer given with this writes.
    pub scene: SceneId,
    /// The rig. The pool poses on the GPU with the clips the rig holds now.
    pub rig: &'a Rig,
    /// The rig's skeleton, resident for as long as the pool is recorded.
    pub skeleton: SkeletonRef,
    /// The meshes a copy is made of, at least one. They share the rig's model space.
    pub pieces: &'a [PieceDesc<'a>],
    /// Slots, at least 1 and at most [`MAX_SLOTS`].
    pub capacity: u32,
    /// The world position the copies' transforms are stored relative to at first, which
    /// [`SkinnedPool::move_anchor`] moves. Copies far from it lose precision.
    pub anchor: DVec3,
}

/// The pose a slot was given since the last record: a blend, or model-space transforms.
#[derive(Default)]
struct Staged {
    samples: Vec<SampleGpu>,
    model: Vec<AffineRows>,
}

/// `values` in mapped memory of their own, which a kernel reads in place; an empty table
/// still has an address.
fn table<T: Pod>(device: &Device, values: &[T], name: &str) -> Result<Allocation<T>> {
    let count = values.len().max(1) as u64;
    let mut table = device.gpu_malloc::<T>(MemoryKind::Upload, count, name)?;
    table.as_mut_slice().expect("upload is mapped")[..values.len()].copy_from_slice(values);
    Ok(table)
}

/// A copy's transform relative to `anchor`, for its placement in the world.
fn relative(anchor: DVec3, origin: Vec3, position: DVec3, linear: Mat3) -> AffineRows {
    // The copies' palettes and meshes stand in the rig's skeleton space, whose origin lies
    // `origin` from the cooked model's.
    let offset = (position - anchor).as_vec3() + linear * origin;
    Affine3::from_mat3_translation(linear, offset).into()
}

/// A pool of skinned copies of one rig: their instances, placement and palettes.
///
/// A slot is one character: a copy of every piece of the rig, placed by one transform. Each
/// frame a held slot takes its pose from clips sampled on the GPU ([`Self::pose_gpu`]) or
/// from joint transforms computed on the CPU ([`Self::pose_cpu`]), and a slot given neither
/// keeps the pose it has. Either way the pose reaches a buffer of model-space joint
/// transforms on the GPU, and the pose kernel writes the palette entries of every slot from
/// that buffer each frame. The palette group is GPU-written, so its previous transforms are
/// the entries of the frame before, whichever way they were posed: motion vectors follow a
/// copy through a change of path, a held pose and a paused frame. A slot's first pose and
/// first transform, and those of a [`Self::teleport`], are written without motion.
///
/// Free slots and held slots not yet posed have unset palette entries, which hides their
/// copies and skips their skinning.
///
/// Each frame the pool's scene is updated: [`Self::write`] before [`orr::Frame::update_scenes`],
/// and [`Self::record`] once in the scene's turn of it.
pub struct SkinnedPool {
    scene: SceneId,
    joints: u32,
    /// Palette entries of one slot, over its pieces.
    entries: u32,
    /// The instances of each piece's copies.
    pieces: Vec<InstanceRange>,
    anchor: DVec3,
    /// The rig's skeleton origin ([`Rig::origin`]), which every placement carries.
    origin: Vec3,
    transforms: TransformGroupId,
    palette: TransformGroupId,
    /// Per clip of the rig: whether it is resident for the kernel.
    resident: Vec<bool>,
    header: Allocation<PoolGpu>,
    _clips: Allocation<ClipGpu>,
    _remap: Allocation<u32>,
    _piece_table: Allocation<PieceGpu>,
    /// Per slot, per rig joint: its model-space transform.
    model: Allocation<AffineRows>,
    slots: Slots,
    /// Per slot: where its holder placed it, and with what rotation and scale.
    places: Vec<(DVec3, Mat3)>,
    /// Per slot: the place the scene has for it, which a [`Self::write`] sent.
    sent: Vec<Option<(DVec3, Mat3)>>,
    /// Per slot: the pose its holder gave since the last record.
    staged: Vec<Staged>,
    sample_stage: Vec<SampleGpu>,
    job_stage: Vec<JobGpu>,
    /// One run of neighboring slots' uploaded model transforms.
    model_stage: Vec<AffineRows>,
}

impl SkinnedPool {
    /// Creates the pool in the scene `w` writes: a transform group for the copies' placement, a
    /// GPU-written palette group, and [`PoolDesc::capacity`] skinned copies of each piece, all
    /// hidden until a slot is held and posed.
    ///
    /// Fails as [`SceneWriter::add_skinned`] does, among others for a piece whose model is not
    /// resident, and as it does panics for a model without a skinned mesh; a failure leaves
    /// nothing of the pool in the scene. Panics if the description is outside its limits, or
    /// if a skeleton or remap does not fit the rig.
    pub fn new(device: &Device, w: &mut SceneWriter<'_>, desc: &PoolDesc<'_>) -> Result<Self> {
        let rig = desc.rig;
        let joints = rig.joint_count() as u32;
        let capacity = desc.capacity;
        assert!(
            (1..=MAX_SLOTS).contains(&capacity),
            "a pool holds 1 to {MAX_SLOTS} slots, not {capacity}"
        );
        assert!(!desc.pieces.is_empty(), "a rig has at least one piece");
        assert!(joints > 0, "the rig has no joints");
        assert_eq!(
            desc.skeleton.joint_count, joints,
            "the resident skeleton is not the rig's"
        );
        let per_slot: u64 = desc
            .pieces
            .iter()
            .map(|p| u64::from(p.skeleton.joint_count))
            .sum();
        assert!(
            u64::from(capacity) * per_slot <= u64::from(u32::MAX),
            "{capacity} slots of {per_slot} palette entries pass a transform group's count"
        );

        // Every piece's remap in one table, and each piece's record but for its place in it.
        let mut remap = Vec::new();
        let mut remap_first = Vec::with_capacity(desc.pieces.len());
        let mut records = Vec::with_capacity(desc.pieces.len());
        let mut entries = 0;
        for (p, piece) in desc.pieces.iter().enumerate() {
            let count = piece.skeleton.joint_count;
            let first = remap.len();
            match piece.remap {
                Some(joints) => remap.extend(joints.iter().map(|&j| u32::from(j))),
                None => remap.extend(0..joints),
            }
            let own = &remap[first..];
            assert!(
                own.len() == count as usize && own.iter().all(|&j| j < joints),
                "piece {p} of {count} joints does not map onto the rig's {joints}"
            );
            remap_first.push(first as u64);
            records.push(PieceGpu {
                skeleton: piece.skeleton.blob,
                remap: GpuPtr::NULL,
                palette_first: capacity * entries,
                joints: count,
                entry_first: entries,
                _pad: 0,
            });
            entries += count;
        }
        let remap = table(device, &remap, "pose remaps")?;
        for (record, &first) in records.iter_mut().zip(&remap_first) {
            record.remap = remap.gpu().offset(first);
        }
        let piece_table = table(device, &records, "pose pieces")?;
        let clips: Vec<ClipGpu> = rig
            .clips
            .iter()
            .map(|c| {
                c.gpu.as_ref().map_or_else(Zeroable::zeroed, |c| ClipGpu {
                    header: c.header,
                    samples: c.samples,
                })
            })
            .collect();
        let clips = table(device, &clips, "pose clips")?;
        let mut header = device.gpu_malloc::<PoolGpu>(MemoryKind::Upload, 1, "pose pool")?;
        let model = device.gpu_malloc::<AffineRows>(
            MemoryKind::DeviceLocal,
            u64::from(capacity) * u64::from(joints),
            "pose model transforms",
        )?;

        let transforms = w.create_transform_group(&TransformGroupDesc {
            count: capacity,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: desc.anchor,
        })?;
        let palette = w
            .create_transform_group(&TransformGroupDesc {
                count: capacity * entries,
                writer: GroupWriter::Gpu,
                kind: GroupKind::Poses,
                anchor: DVec3::ZERO,
            })
            .inspect_err(|_| w.remove_transform_group(transforms))?;
        header.as_mut_slice().expect("upload is mapped")[0] = PoolGpu {
            skeleton: desc.skeleton.blob,
            model: model.gpu().cast(),
            clips: clips.gpu(),
            pieces: piece_table.gpu(),
            joints,
            entries,
            palette_group: palette.0,
            _pad: 0,
        };
        let mut pieces: Vec<InstanceRange> = Vec::with_capacity(records.len());
        for (record, d) in records.iter().zip(desc.pieces) {
            let added = w.add_skinned(&SkinnedDesc {
                model: d.model,
                copies: capacity,
                transforms,
                first: 0,
                palette,
                palette_first: record.palette_first,
                material_set: d.material_set,
                flags: d.flags,
                rt_range: d.rt_range,
                user_tag: 0,
            });
            match added {
                Ok(range) => pieces.push(range),
                Err(e) => {
                    pieces.iter().for_each(|&range| w.remove(range));
                    w.remove_transform_group(palette);
                    w.remove_transform_group(transforms);
                    return Err(e.into());
                }
            }
        }

        Ok(Self {
            scene: desc.scene,
            joints,
            entries,
            pieces,
            anchor: desc.anchor,
            origin: desc.skeleton.origin.as_vec3(),
            transforms,
            palette,
            resident: rig.clips.iter().map(|c| c.gpu.is_some()).collect(),
            header,
            _clips: clips,
            _remap: remap,
            _piece_table: piece_table,
            model,
            slots: Slots::new(capacity),
            places: vec![(DVec3::ZERO, Mat3::ZERO); capacity as usize],
            sent: vec![None; capacity as usize],
            staged: (0..capacity).map(|_| Staged::default()).collect(),
            sample_stage: Vec::new(),
            job_stage: Vec::new(),
            model_stage: Vec::new(),
        })
    }

    /// Removes the pool's copies and transform groups from the scene `w` writes, in place of
    /// the frame's [`Self::write`] and [`Self::record`]: a frame that recorded the pool reads
    /// its memory until it is submitted. A pool dropped without it leaves its copies in the
    /// scene with nothing writing their palettes.
    pub fn remove(self, w: &mut SceneWriter<'_>) {
        for &range in &self.pieces {
            w.remove(range);
        }
        w.remove_transform_group(self.palette);
        w.remove_transform_group(self.transforms);
    }

    /// Moves the world position the copies' transforms are stored relative to, so copies
    /// placed near `anchor` keep their precision, and writes every placed slot's transform
    /// relative to it into the scene `w` writes. The copies stay where they are, and their
    /// motion this frame is the motion they were given.
    ///
    /// Fails as [`SceneWriter::move_transform_group`] does, leaving the pool as it was, or as
    /// [`Self::write`] does, with the anchor moved and the transforms left for the next
    /// write.
    pub fn move_anchor(&mut self, w: &mut SceneWriter<'_>, anchor: DVec3) -> Result<()> {
        w.move_transform_group(self.transforms, anchor)?;
        self.anchor = anchor;
        for s in self.slots.iter_mut() {
            s.moved |= s.placed;
        }
        self.write(w)
    }

    /// Takes a free slot, or `None` when every slot is held. The slot shows nothing until
    /// it is posed, and its copies are placed by an all-zero transform until
    /// [`Self::set_transform`].
    pub fn alloc(&mut self) -> Option<SlotId> {
        self.slots.alloc()
    }

    /// Frees a held slot: its copies hide from the next record on, and its id names nothing
    /// from now on. Panics for an id that names no held slot of this pool, as every call
    /// that takes an id does.
    pub fn free(&mut self, id: SlotId) {
        self.slots.free(id);
        self.staged[id.index()].samples.clear();
        self.staged[id.index()].model.clear();
    }

    /// Whether `id` names a held slot of this pool.
    pub fn contains(&self, id: SlotId) -> bool {
        self.slots.contains(id)
    }

    /// Places the slot's copies: the origin of the space their model was cooked in at
    /// `position` in the world, with `linear` as rotation and scale. The next [`Self::write`] sends it.
    pub fn set_transform(&mut self, id: SlotId, position: DVec3, linear: Mat3) {
        let s = self.slots.get_mut(id);
        s.placed = true;
        s.moved = true;
        self.places[id.index()] = (position, linear);
    }

    /// Places the slot's copies as [`Self::set_transform`] does, and makes that transform
    /// and the pose of the next [`Self::record`] count as where the slot was last frame too,
    /// so the jump shows no motion.
    pub fn teleport(&mut self, id: SlotId, position: DVec3, linear: Mat3) {
        self.set_transform(id, position, linear);
        let s = self.slots.get_mut(id);
        s.still = true;
        s.placed_still = true;
    }

    /// Poses the slot this frame from clips sampled on the GPU: `samples` is a blend, as
    /// [`Animator::samples`](crate::Animator::samples) lists one.
    ///
    /// Panics if the blend names a clip that was not resident in the rig when the pool was
    /// made.
    pub fn pose_gpu(&mut self, id: SlotId, samples: &[Sample]) {
        for s in samples {
            let resident = self.resident.get(s.clip.0 as usize);
            assert!(
                resident.is_some_and(|&gpu| gpu),
                "{:?} is not a resident clip of the pool's rig",
                s.clip
            );
        }
        self.slots.get_mut(id).source = Source::Sampled;
        let staged = &mut self.staged[id.index()].samples;
        staged.clear();
        staged.extend(samples.iter().map(Sample::gpu));
    }

    /// Poses the slot this frame with `model`, the model-space transform of every rig joint,
    /// as [`PoseMut::model`](crate::PoseMut::model) holds them.
    pub fn pose_cpu(&mut self, id: SlotId, model: &[Affine3]) {
        assert_eq!(
            model.len(),
            self.joints as usize,
            "a pose holds one transform per rig joint"
        );
        self.slots.get_mut(id).source = Source::Uploaded;
        let staged = &mut self.staged[id.index()].model;
        staged.clear();
        staged.extend(model.iter().map(|&m| AffineRows::from(m)));
    }

    /// Writes the transforms that changed since the last call into the scene `w` writes.
    pub fn write(&mut self, w: &mut SceneWriter<'_>) -> Result<()> {
        // Whether a slot's transform goes out, and if so whether without motion: one its
        // holder gave it in a teleport or for the first time, not the clearing of the
        // holder before.
        let send = |s: &Slot| s.moved.then_some(s.placed && s.placed_still);
        let mut first = 0;
        let slots = self.slots.iter_mut().into_slice();
        for run in slots.chunk_by_mut(|a, b| send(a) == send(b)) {
            let (at, count) = (first as u32, run.len() as u32);
            let out = match send(&run[0]) {
                None => None,
                Some(false) => Some(w.transforms(self.transforms, at, count)?),
                Some(true) => Some(w.transforms_without_motion(self.transforms, at, count)?),
            };
            if let Some(out) = out {
                for ((o, s), &(position, linear)) in
                    out.iter_mut().zip(&*run).zip(&self.places[first..])
                {
                    *o = if s.placed {
                        relative(self.anchor, self.origin, position, linear)
                    } else {
                        AffineRows::zeroed()
                    };
                }
            }
            // Settled run by run, so a failed write leaves only the runs it didn't send.
            for (i, s) in run.iter_mut().enumerate() {
                if s.moved {
                    self.sent[first + i] = s.placed.then_some(self.places[first + i]);
                }
                // A slot not yet placed still waits for its first transform.
                if s.moved && s.placed {
                    s.placed_still = false;
                }
                s.moved = false;
            }
            first += run.len();
        }
        Ok(())
    }

    /// Records the frame's posing for the scene `c` hands over: the uploads of the poses
    /// given since the last record, and the kernel that writes the palette entries of every
    /// held and every newly freed slot. Its writes are visible to every later stage of the
    /// list. It opens no pass; a caller that wants the posing timed records its pools inside
    /// a pass of its own.
    ///
    /// Call it once in each [`orr::Frame::update_scenes`] that updates the scene, from the frame
    /// after the pool is made at the latest, whether or not any slot was posed: orr swaps the
    /// palette group's two buffers every such frame, and a frame without a record shows the entries
    /// of two frames before.
    pub fn record(&mut self, c: &mut SceneCompute<'_, '_>, kernels: &PoseKernels) -> Result<()> {
        assert_eq!(c.scene, self.scene, "the pool is recorded in its own scene");
        let (staged, stage) = (&self.staged, &mut self.sample_stage);
        stage.clear();
        let sampled = self.slots.jobs(&mut self.job_stage, |slot| {
            let samples = &staged[slot as usize].samples;
            let first = stage.len() as u32;
            stage.extend_from_slice(samples);
            (first, samples.len() as u32)
        });
        if !self.job_stage.is_empty()
            && let Err(e) = self.dispatch(c, kernels, sampled)
        {
            self.slots.unsettle();
            return Err(e);
        }
        self.slots.commit();
        for job in &self.job_stage {
            let staged = &mut self.staged[job.slot as usize];
            staged.samples.clear();
            staged.model.clear();
        }
        Ok(())
    }

    /// Records the uploads and the kernel for the staged jobs, the first `sampled` of which
    /// sample.
    fn dispatch(
        &mut self,
        c: &mut SceneCompute<'_, '_>,
        kernels: &PoseKernels,
        sampled: u32,
    ) -> Result<()> {
        let job_count = self.job_stage.len() as u32;
        // The kernels read the jobs and samples in the upload window.
        let jobs = c.put_slice(&self.job_stage)?;
        let samples = c.put_slice(&self.sample_stage)?;
        // Each run of neighboring slots posed on the CPU goes into the model buffer in one
        // copy.
        let (transfer, compute) = (Stages::TRANSFER, Stages::COMPUTE);
        let joints = u64::from(self.joints);
        let mut copied = false;
        let mut first = 0;
        let slots = self.slots.iter().as_slice();
        for run in slots.chunk_by(|a, b| a.source == b.source) {
            if run[0].source == Source::Uploaded {
                self.model_stage.clear();
                for staged in &self.staged[first..first + run.len()] {
                    self.model_stage.extend_from_slice(&staged.model);
                }
                let src = c.put_slice(&self.model_stage)?;
                let dst = self.model.gpu().offset(first as u64 * joints);
                let bytes = size_of_val(self.model_stage.as_slice()) as u64;
                c.cmd.copy(dst.cast(), src.cast(), bytes);
                copied = true;
            }
            first += run.len();
        }
        if copied {
            c.cmd.barrier(transfer, compute, Hazards::empty());
        }
        let root = c.put_root(&pose::Root {
            scene: c.root,
            pool: self.header.gpu(),
            jobs,
            samples,
            sampled,
            _pad0: 0,
            _pad1: 0,
        })?;
        if sampled > 0 {
            let groups = [self.joints.div_ceil(64), sampled, 1];
            c.cmd.dispatch(c.pipeline(kernels.sample), root, groups);
            c.cmd.barrier(compute, compute, Hazards::empty());
            let groups = [sampled.div_ceil(64), 1, 1];
            c.cmd.dispatch(c.pipeline(kernels.chain), root, groups);
            c.cmd.barrier(compute, compute, Hazards::empty());
        }
        let groups = [self.entries.div_ceil(64), job_count, 1];
        c.cmd.dispatch(c.pipeline(kernels.palette), root, groups);
        c.cmd.barrier(compute, Stages::ALL, Hazards::empty());
        Ok(())
    }

    /// What takes a point of the slot's model-space pose to the world, a translation and a linear
    /// part, as the scene has it: `None` until the slot's place is written and a record has posed
    /// it.
    pub(crate) fn shown_at(&self, id: SlotId) -> Option<(DVec3, Mat3)> {
        let posed = self.slots.posed(id);
        let (position, linear) = self.sent[id.index()].filter(|_| posed)?;
        Some((position + (linear * self.origin).as_dvec3(), linear))
    }

    /// Per slot, per rig joint: its model-space transform.
    pub(crate) fn model(&self) -> GpuPtr<AffineRows> {
        self.model.gpu()
    }

    /// The entry of [`Self::model`] of the slot's joint `joint`.
    pub(crate) fn model_entry(&self, id: SlotId, joint: usize) -> u32 {
        let joints = self.joints as usize;
        assert!(joint < joints, "joint {joint} of a rig of {joints}");
        (id.index() * joints + joint) as u32
    }

    /// The CPU-written group that places the copies: entry `i` places slot `i`'s copies,
    /// relative to the pool's anchor.
    pub fn placements(&self) -> TransformGroupId {
        self.transforms
    }

    /// The GPU-written group of the copies' palette entries. The entries of a piece of
    /// `joints` joints start after `capacity` times the joints of the pieces before it, and
    /// slot `i`'s are the `joints` entries from $i \times \mathit{joints}$ there, in the piece's
    /// own joint order.
    pub fn palette(&self) -> TransformGroupId {
        self.palette
    }
}
