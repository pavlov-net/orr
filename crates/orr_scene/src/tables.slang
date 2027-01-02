/// The scene tables every pass reads through one `SceneRoot` pointer.
module tables;

import orr_shaders.abi;
import orr_shaders.debug;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.trace;
import orr_pack.instance;
import orr_scene.air;
__exported import orr_scene.cut;
__exported import orr_scene.decal;
__exported import orr_scene.medium_proxy;
import orr_scene.material;
import orr_scene.lights;
import orr_scene.producer;
import orr_scene.scene_may;
import orr_scene.view;
#include "orr_debug.h"

/// `InstanceGpu.flags`.
public static const uint INSTANCE_RASTER = 1;      ///< the camera sees it
/// the rays a path scatters and shadow rays meet it
[Host] public static const uint INSTANCE_RAY = 2;
/// the camera does not see its opaque clusters
public static const uint INSTANCE_CAST_ONLY = 4;
/// Set by orr on copies from `add_skinned`: `pose_group` is the palette group and
/// `pose_index` the copy's entry in `SceneRoot.skinned`.
[Host] public static const uint INSTANCE_SKINNED = 8;
/// Its opaque clusters are hidden from the rays a path scatters, from shadow rays, from camera
/// rays: a copy or producer entry traced by some kinds of ray and not by others.
public static const uint INSTANCE_NO_SCATTER = 16;
public static const uint INSTANCE_NO_SHADOW = 32; ///< hidden from shadow rays
public static const uint INSTANCE_NO_CAMERA = 64; ///< hidden from camera rays
/// `CopyGpu.page_flags`: the page's aggregate stands in for the copy far off
/// (`GroupGpu.aggregate_start`).
[Host] public static const uint PAGE_COPY_AGGREGATED = 1;
/// `CopyGpu.page_flags`: its flags were set since it was placed, so a page's records leave them
[Host] public static const uint PAGE_COPY_FLAGGED = 2;
/// `CopyGpu.page_flags`: the slot holds a copy, which its flags may hide
[Host] public static const uint COPY_PLACED = 4;
/// `CopyGpu.page_flags`: a cooked page placed it, and `CopyGpu.own` is its rank among the records of
/// its prototype
[Host] public static const uint COPY_PAGED = 8;
/// `CopyGpu.page_flags`: it shows the model a kernel chose, whose ModelId `CopyGpu.own` is
[Host] public static const uint COPY_CHOSEN = 16;

/// The kinds of ray the opaque clusters of a copy or producer entry with instance flags `flags`
/// meet, as their instance mask's bits (MASK_OPAQUE_KINDS).
public uint opaque_ray_mask(uint flags)
{
    uint hidden = (flags & INSTANCE_RAY) == 0 ? INSTANCE_NO_SCATTER | INSTANCE_NO_SHADOW : flags;
    return ((hidden & INSTANCE_NO_SCATTER) != 0 ? 0u : MASK_OPAQUE) | ((hidden & INSTANCE_NO_SHADOW) != 0 ? 0u : MASK_SHADOW)
        | (opaque_rastered(flags) ? MASK_CAMERA : 0u);
}

/// Whether the TLAS may hold a copy or producer entry with instance flags `flags`: some ray meets it.
public bool ray_traced(uint flags)
{
    return (flags & INSTANCE_RAY) != 0 || opaque_rastered(flags);
}

/// Whether candidate class `c` is a dielectric or presence layer's: its clusters raster into
/// the layer tiles instead of the visibility buffer.
public bool layer_class(uint c)
{
    return c == CLASS_DIELECTRIC || c == CLASS_PRESENCE;
}

/// Whether rays, the camera's among them, meet the dielectric and presence clusters of a copy with
/// instance flags `flags`.
public bool layer_traced(uint flags)
{
    return (flags & INSTANCE_RAY) != 0;
}

/// Whether the camera sees the opaque clusters of a copy with instance flags `flags`: they raster,
/// and camera rays meet them.
public bool opaque_rastered(uint flags)
{
    return (flags & INSTANCE_RASTER) != 0 && (flags & (INSTANCE_CAST_ONLY | INSTANCE_NO_CAMERA)) == 0;
}

/// Whether a cluster of class `c` of a copy with instance flags `flags` raster.
public bool class_rastered(uint c, uint flags)
{
    return layer_class(c) ? layer_traced(flags) : opaque_rastered(flags);
}

/// `InstanceGpu.material_base` when the copy uses its model's section materials.
public static const uint NO_MATERIAL_SET = 0xffffffff;
/// Set in an `InstanceGpu.material_base` that counts from `SceneRoot.page_material_sets`.
public static const uint PAGE_MATERIAL_SET = 0x80000000;
/// `InstanceGpu.first_emissive` of a copy with no emissive list entries.
public static const uint NO_EMISSIVE = 0xffffffff;

/// `GroupGpu.format`.
public static const uint GROUP_AFFINE3X4_F32 = 0;
/// a page of quantized instance records (`orr_pack.instance`)
public static const uint GROUP_QUANTIZED_PAGE = 1;

/// What an instance slot holds of its copy alone; `slot_record` adds what the copy shares with others.
/// A slot whose flags are 0 is empty.
public struct CopyGpu
{
    uint placed;        ///< its entry of `SceneRoot.placed`; 0 for an empty slot
    uint group_index;   ///< the copy's transform in its group
    uint8_t flags;      ///< INSTANCE_*
    uint8_t page_flags; ///< PAGE_COPY_* and COPY_*
    uint16_t debug_lod; ///< 0 none; DEBUG_LOD_LEVEL | level; else the f16 bits of an error threshold scale
    uint own;           ///< its rank with COPY_PAGED, its ModelId with COPY_CHOSEN, else its variant (`InstanceGpu.variant`)
}

/// What copies placed alike share: those of one call, or of one prototype of a cooked page.
public struct PlacedGpu
{
    uint group;         ///< transform group; 0 is the null group
    uint model;         ///< their ModelId; with COPY_CHOSEN the first in `SceneRoot.choices` of the models a kernel chooses from
    uint material_base; ///< `InstanceGpu.material_base`
    uint pose_group;    ///< `InstanceGpu.pose_group`
    uint pose_index;    ///< `InstanceGpu.pose_index`, for a skinned copy past its slot, modulo $2^{32}$
    uint16_t rt_range;  ///< f16 bits, m
    uint16_t animation_range; ///< f16 bits, m
    uint16_t pose_variants;   ///< `InstanceGpu.pose_variants`
    uint16_t pose_stride;     ///< `InstanceGpu.pose_stride`
    uint user_tag;      ///< never read by orr
    /// Where the emissive list entries of slot 0 would start, or with COPY_PAGED those of rank 0, modulo $2^{32}$.
    uint first_emissive;
    uint emissive_count; ///< entries per copy
    uint run;           ///< `InstanceGpu.run`
    uint shared;        ///< with COPY_PAGED the copies' variant, with COPY_CHOSEN how many models a kernel chooses from
}

/// One copy of a model in an instance slot (`slot_record`).
public struct InstanceGpu
{
    uint group;         ///< transform group; 0 is the null group
    uint group_index;   ///< the copy's transform in its group
    uint model;               ///< its ModelId
    uint material_base; ///< in the scene's material sets, with PAGE_MATERIAL_SET its page's, or NO_MATERIAL_SET
    uint pose_group;    ///< 0: no animated parts
    uint pose_index;    ///< its pose block in the pose group, or its entry in `SceneRoot.skinned`
    uint16_t rt_range;  ///< f16 bits, m from the nearest focus (`instance_rt_range`)
    uint16_t animation_range; ///< f16 bits, m (`instance_animation_range`)
    uint8_t flags;      ///< INSTANCE_*
    uint8_t page_flags; ///< PAGE_COPY_* and COPY_*
    uint16_t pose_variants;   ///< pose variants per pose block (`part_pose`)
    uint16_t pose_stride;  ///< pose blocks between consecutive transforms of its group (`part_pose`)
    uint16_t debug_lod; ///< 0 none; DEBUG_LOD_LEVEL | level; else the f16 bits of an error threshold scale
    uint user_tag;      ///< never read by orr
    uint variant;       ///< pose u8, material set u8, section mask u16 (bit set = hidden)
    uint first_emissive; ///< in SceneRoot.emissive, or NO_EMISSIVE
    /// Entries from it: one per emissive section rank of its model, then one per caster rank.
    uint emissive_count;
    uint run;           ///< with a material set, the first run of the row its set shows (`orr_scene.runs`)
}

/// Writes the emissive list entries of the copy in slot `slot` as new.
public void write_entries(SceneRoot* s, uint slot)
{
    InstanceGpu inst = slot_record(s, slot);
    for (uint k = 0; k < inst.emissive_count; k++)
    {
        EmissiveGpu e = EmissiveGpu();
        e.kind = EMISSIVE_INSTANCE;
        e.source = slot;
        e.rank = k;
        e.set = NO_SET;
        s.emissive[inst.first_emissive + k] = e;
    }
}

/// The model the copy in slot `slot` shows at chain step 0.
public uint slot_model(SceneRoot* s, uint slot)
{
    CopyGpu* c = s.copies + slot;
    return (c.page_flags & COPY_CHOSEN) != 0 ? c.own : s.placed[c.placed].model;
}

/// The copy in slot `slot`, at chain step 0.
public InstanceGpu slot_record(SceneRoot* s, uint slot)
{
    CopyGpu c = s.copies[slot];
    PlacedGpu p = s.placed[c.placed];
    bool paged = (c.page_flags & COPY_PAGED) != 0;
    bool chosen = (c.page_flags & COPY_CHOSEN) != 0;
    InstanceGpu r;
    r.group = p.group;
    r.group_index = c.group_index;
    r.model = chosen ? c.own : p.model;
    r.material_base = p.material_base;
    r.pose_group = p.pose_group;
    r.pose_index = p.pose_index + ((c.flags & INSTANCE_SKINNED) != 0 ? slot : 0);
    r.rt_range = p.rt_range;
    r.animation_range = p.animation_range;
    r.flags = c.flags;
    r.page_flags = c.page_flags;
    r.pose_variants = p.pose_variants;
    r.pose_stride = p.pose_stride;
    r.debug_lod = c.debug_lod;
    r.user_tag = p.user_tag;
    r.variant = paged ? p.shared : chosen ? 0 : c.own;
    r.first_emissive = p.emissive_count != 0 ? p.first_emissive + (paged ? c.own : slot) * p.emissive_count : NO_EMISSIVE;
    r.emissive_count = p.emissive_count;
    r.run = p.run;
    return r;
}

/// The distance, m from the nearest focus, within which rays other than the camera's meet instance
/// `inst`.
public float instance_rt_range(InstanceGpu inst)
{
    return unpack_half(inst.rt_range);
}

/// The instance flags of a copy with flags `flags` as rays meet its PTLAS instance, by its slot's
/// `rt_flags`: past its rt_range it is one without INSTANCE_RAY.
public uint ranged_flags(uint flags, uint rt_flags)
{
    return (rt_flags & RT_PAST_RANGE) != 0 ? flags & ~INSTANCE_RAY : flags;
}

/// The distance, m, within which instance `inst` animates.
public float instance_animation_range(InstanceGpu inst)
{
    return unpack_half(inst.animation_range);
}

/// The sections instance `inst` hides, a bit each; only the first 16 can.
public uint hidden_sections(InstanceGpu inst)
{
    return inst.variant >> 16;
}

/// `InstanceGpu.debug_lod` holding the copy at one DAG level, in its low byte.
public static const uint DEBUG_LOD_LEVEL = 0x8000;

/// `SlotStateGpu.rt_flags`.
[Host] public static const uint RT_WRITTEN = 1;    // its PTLAS instance holds a BLAS
public static const uint RT_GLOBAL = 2;     ///< written into the global partition
[Host] public static const uint RT_IN_RANGE = 4;   ///< inside rt_range at the last decision
public static const uint RT_SEEN = 8;       ///< the PTLAS kernel has run over the slot
[Host] public static const uint RT_ANIMATED = 16;  ///< inside animation_range: raster takes the pose
public static const uint RT_WAS_ANIMATED = 32; ///< RT_ANIMATED of the previous frame
[Host] public static const uint RT_FADING = 64;    ///< its PTLAS instance was written for a chain fade
public static const uint RT_INTERIOR = 128; ///< its PTLAS instance may show dielectric-class geometry (MASK_INTERIOR)
public static const uint RT_RELEVEL = 2048; ///< its part level changed this frame (`held_part_level`)
/// Its PTLAS instance was written past its rt_range, for camera rays alone (`ranged_flags`).
public static const uint RT_PAST_RANGE = 4096;
[Host] public static const uint RT_STOOD_IN = 8192; ///< neither drawn nor traced this frame: its page's aggregate stands in for it, or it is an aggregate standing in for nothing
[Host] public static const uint RT_STEP_SHIFT = 8; ///< 2 bits: the chain step its PTLAS instance holds
/// The pool refused its near run, and its PTLAS instance holds the `ModelGpu.stand_in` of that step's model.
public static const uint RT_REFUSED = 16384;
/// 16 bits, PART_LEVEL_*: the part level a posed copy's pose is written for this frame, and the one
/// the animation pass chose for the next (`held_part_level`).
[Host] public static const uint RT_LEVEL_SHIFT = 16;

/// `SlotStateGpu.chain_step`: the step a copy is at, or fades to, in bits 0-1; the step it
/// fades from in bits 2-3 while `fade` is not 0.
public static const uint CHAIN_STEP_MASK = 3;
public static const uint CHAIN_FROM_SHIFT = 2; ///< the bits of the step it fades from
[Host] public static const uint CHAIN_SEEN = 0x80; ///< a step has been decided for the copy

/// A model and up to 3 farther models.
public static const uint CHAIN_STEPS = 4;
/// Frames a step change cross-fades over.
[Host] public static const uint CHAIN_FADE_FRAMES = 16;
/// how far past a switch distance a copy moves to the farther step
public static const float CHAIN_HYSTERESIS = 1.15;

/// An instance slot with this bit names the slot's farther chain step while it fades between
/// two; without it, its nearer step, its only one outside a fade. Visible clusters, surface
/// inputs and resolved hits name copies this way.
[Host] public static const uint COPY_FAR = 0x80000000;

/// `HeldRun.start`: the run's first pool instance in the low 24 bits, and its size class from
/// RUN_CLASS_SHIFT.
public static const uint RUN_START = 0xffffff;
public static const uint RUN_CLASS_SHIFT = 24; ///< where `HeldRun.start` holds its size class
/// `HeldRun.flags`.
public static const uint RUN_POSED = 1;     ///< written posed: its elements and parts take their parts' poses
public static const uint RUN_ELEMENTS = 2;  ///< written with its mesh's elements after its body
public static const uint RUN_STALE = 4;     ///< took no write for what it holds: rewrite it
public static const uint RUN_INTERIOR = 8;  ///< some instance of it may show dielectric-class geometry (MASK_INTERIOR)
public static const uint RUN_BODY = 16;     ///< its first instance is its step's body
public static const uint RUN_STEP_SHIFT = 5; ///< 2 bits: the chain step it holds
[Host] public static const uint RUN_CUT_SHIFT = 8;  ///< 8 bits: the cut it was written with
public static const uint RUN_MOVED = 65536; ///< its last job wrote some instance of it
/// `RunStateGpu.runs`: the record of the nearer chain step a copy shows, and of the farther
/// one while it fades.
public static const uint RUN_NEAR = 0; ///< the nearer step's run
public static const uint RUN_FAR = 1;  ///< the farther step's run, held while it fades

/// A run of PTLAS instances a copy holds from its scene's pool for one chain step it shows, in the
/// partition its copy's instance takes: the step's body where RUN_BODY, its elements, then its
/// posed parts. A near run's body instance stays null: the slot's own instance traces the body.
/// Named in `part_slots` by the copy's slot, with COPY_FAR for the far run.
public struct HeldRun
{
    uint start;     ///< first pool instance (`RUN_START`) and size class
    uint count;     ///< instances it traces, its body's included; 0: none held
    uint partition; ///< the partition its instances were last written into
    uint model;     ///< the model it was written with
    uint run;       ///< the first run of the hit records it was written with (`copy_run`)
    uint flags;     ///< RUN_*, with the step and the cut it was written with
}

/// The cut run record `r` was written with.
public uint run_cut(HeldRun r)
{
    return (r.flags >> RUN_CUT_SHIFT) & 0xff;
}

/// The chain step run record `r` holds.
public uint run_step(HeldRun r)
{
    return (r.flags >> RUN_STEP_SHIFT) & CHAIN_STEP_MASK;
}

/// The instances ahead of run record `r`'s elements: 1 with a body, else 0.
public uint run_body(HeldRun r)
{
    return (r.flags & RUN_BODY) != 0 ? 1 : 0;
}

/// `SlotStateGpu.marks`.
[Host] public static const uint MARK_STANDS = 1;    ///< a page's aggregate standing in for the page's copies this frame (`aggregates`)
public static const uint MARK_SEEN = 2;      ///< a part instance of its near run reached COVERAGE_PIXELS this frame
public static const uint MARK_SEEN_LAST = 4; ///< MARK_SEEN of the previous frame
public static const uint MARK_REFUSED = 8;   ///< `animate` found no run state for it this frame: the table was full
/// The 12 bits from here: the frame a sway writer last measured its joints in (`measure_frame`).
static const uint MARK_FRAME_SHIFT = 4;
static const uint MARK_FRAME_MASK = 0xfff;
/// The high 16 bits: how far its joints turned past the cook's nominal angle bounds in that frame, as
/// an f16: the largest ratio of a joint's turn to its bound, less 1, at least 0 (`joint_exceed`).
public static const uint MARK_EXCEED_SHIFT = 16;

// Frame `frame_index` as `SlotStateGpu.marks` holds it: its low bits under a bit always set, so
// marks without a measure name no frame.
uint measure_frame(uint frame_index)
{
    return (frame_index | 0x800) & MARK_FRAME_MASK;
}

/// `marks` with a measure of 0 taken in frame `frame_index`, for `exceed_joints` to raise.
public uint begin_measure(uint marks, uint frame_index)
{
    return (marks & ((1 << MARK_FRAME_SHIFT) - 1)) | (measure_frame(frame_index) << MARK_FRAME_SHIFT);
}

/// Whether the measure in `marks` is of frame `frame_index`.
public bool measured(uint marks, uint frame_index)
{
    return ((marks >> MARK_FRAME_SHIFT) & MARK_FRAME_MASK) == measure_frame(frame_index);
}

/// The runs and the motion state of a copy that can hold runs (`may_hold_runs`), in
/// `SceneRoot.run_states`: a copy takes one the first frame it is posed or takes a run, and gives it
/// back once it holds no run and takes no pose.
public struct RunStateGpu
{
    HeldRun runs[2];         ///< by RUN_NEAR and RUN_FAR
    uint behind;             ///< 1 where the pose may have moved instances of the near run since their last write
    uint _pad0;              ///< padding to a cache line: each ray that hits a run reads its state
    uint _pad1;              ///< padding
    uint _pad2;              ///< padding
}

/// The pose of the part that moves a pool instance, as the instance was last written: one the views
/// missed keeps it while its pose group moves on.
public struct HeldPoseGpu
{
    float3x4 pose;           ///< mesh space from the part's
    float3x4 previous;       ///< the one before it, traced in the frame before `frame`
    uint frame;              ///< SceneRoot.frame_index of the frame that wrote it
}

/// `SceneRoot.run_state_free`: run states handed out from the table's room, then the free stack's
/// height and the stack, which `recycle_run_states` refills from `SceneRoot.run_state_released`.
public static const uint RUN_STATE_BUMP = 0;     ///< run states handed out from the table's room
public static const uint RUN_STATE_TOP = 1;      ///< the free stack's height
public static const uint RUN_STATE_RELEASED = 2; ///< how many `SceneRoot.run_state_released` holds
[Host] public static const uint RUN_STATE_STACK = 4; ///< the free stack's first word

/// Frames without a transform change after which a copy counts as at rest and returns to its cell's
/// PTLAS partition.
public static const uint MOVER_FRAMES = 30;

/// `SceneRoot.blocks`: the instance slots in blocks of SLOT_BLOCK, of which the kernels over the slots
/// walk those that are awake (`awake_slot`). A block sleeps while each of its slots is empty, or holds
/// a PAGE_COPY_AGGREGATED copy that is hidden or stands aside for its page's aggregate, and nothing is
/// left to do for it. A block with one slot to walk, such as the aggregate's, sleeps too, and the
/// kernels walk that lone slot after the blocks. The tables that hold what a frame finds for each slot
/// (`CutGpu.slots`) have room for the awake blocks, the lone slots and the blocks that hidden copies
/// may wake.
[Host] public static const uint SLOT_BLOCK = 64;
public static const uint BLOCK_COUNT = 0;         ///< blocks listed so far this frame
[Host] public static const uint BLOCK_LISTED = 1; ///< blocks the frame's kernels walk
public static const uint BLOCK_ASKED = 2;         ///< blocks the frame would walk with room for all
public static const uint BLOCK_TAKEN = 3;         ///< blocks with room: those listed, the lone slots' and BLOCK_HELD
[Host] public static const uint BLOCK_ARGS = 4;   ///< the indirect dispatch over them, a workgroup each
/// sleeping blocks of pages whose copies are in, for the hidden ones among them
public static const uint BLOCK_HELD = 7;
public static const uint BLOCK_LONE_COUNT = 8;    ///< lone slots listed so far this frame
public static const uint BLOCK_LONE_LISTED = 9;   ///< lone slots the frame's kernels walk
public static const uint BLOCK_LAST = 10;         ///< one past the highest block listed so far this frame, or with a lone slot
public static const uint BLOCK_END = 11;          ///< BLOCK_LAST of the whole frame
/// Words per block from BLOCK_FIRST: the BLOCK_* state of block $i$, the $i$th listed block, the
/// BLOCK_WORK of block $i$, and the $i$th lone slot.
[Host] public static const uint BLOCK_WORDS = 4;
[Host] public static const uint BLOCK_FIRST = 12; ///< the first block's words
/// The low bits of a block's state word.
[Host] public static const uint BLOCK_STATE = 3;
[Host] public static const uint BLOCK_ASLEEP = 0; ///< not listed unless one of its copies wakes it
public static const uint BLOCK_AWAKE = 1;  ///< listed this frame
[Host] public static const uint BLOCK_LONE = 2; ///< asleep but for one lone slot
/// Beside the state of a sleeping block: BLOCK_ASKED counts it this frame.
public static const uint BLOCK_WANTED = 4;
/// From this bit up, the place of a listed block, or of a block's lone slot, in the frame's list.
[Host] public static const uint BLOCK_PLACE_SHIFT = 3;

/// What a block's slots have for the next frame, a sum: per slot that must be walked, BLOCK_WORK and
/// the slot's place in the block; per hidden copy, BLOCK_HIDDEN.
public static const uint BLOCK_WORK = 1 << 16;
public static const uint BLOCK_HIDDEN = 1 << 24; ///< a block's hidden copies, counted from this bit up

/// The state word of block `b`.
public uint* block_state(SceneRoot* s, uint b)
{
    return s.blocks + BLOCK_FIRST + BLOCK_WORDS * b;
}

/// The $i$th block the frame lists.
public uint* listed_block(SceneRoot* s, uint i)
{
    return s.blocks + BLOCK_FIRST + BLOCK_WORDS * i + 1;
}

/// The BLOCK_WORK of block `b`, which decides whether the next frame walks it.
public uint* block_work(SceneRoot* s, uint b)
{
    return s.blocks + BLOCK_FIRST + BLOCK_WORDS * b + 2;
}

/// The $i$th lone slot the frame lists.
public uint* lone_slot(SceneRoot* s, uint i)
{
    return s.blocks + BLOCK_FIRST + BLOCK_WORDS * i + 3;
}

/// Where the tables of the awake blocks hold slot `slot`, which the frame walks.
public uint awake_place(SceneRoot* s, uint slot)
{
    uint state = *block_state(s, slot / SLOT_BLOCK);
    uint at = state >> BLOCK_PLACE_SHIFT;
    if ((state & BLOCK_STATE) == BLOCK_LONE)
        return s.blocks[BLOCK_LISTED] * SLOT_BLOCK + at;
    return at * SLOT_BLOCK + slot % SLOT_BLOCK;
}

/// The slot whose entry is number `place` of the tables of the awake blocks.
public uint placed_slot(SceneRoot* s, uint place)
{
    uint listed = s.blocks[BLOCK_LISTED];
    if (place >= listed * SLOT_BLOCK)
        return *lone_slot(s, place - listed * SLOT_BLOCK);
    return *listed_block(s, place / SLOT_BLOCK) * SLOT_BLOCK + place % SLOT_BLOCK;
}

/// This frame's cut of slot `slot`, which the frame walks.
public SlotCutGpu* slot_cut(SceneRoot* s, uint slot)
{
    return s.cut.slots + awake_place(s, slot);
}

/// Per-slot state written only by the GPU. Handing out a slot zeroes every field before `runs`,
/// whose run state outlives its slot until the PTLAS kernels release its runs. The `rt_` fields
/// describe what the slot's PTLAS instance holds, with `SlotPtlasGpu`.
public struct SlotStateGpu
{
    uint8_t rt_lod;          ///< the mesh cut it was written or updated with, RT_CUT_BUILT for a BLAS built that frame
    uint8_t stable_frames;   ///< frames since its transform last moved, saturating; from MOVER_FRAMES on for one new to rays
    uint8_t chain_step;      ///< CHAIN_*
    uint8_t fade;            ///< frames into a chain fade, 1 to CHAIN_FADE_FRAMES - 1; 0: none
    uint last_visible_frame; ///< the last frame a view drew one of its clusters
    uint rt_flags;           ///< RT_*
    uint16_t rt_age;         ///< frames its pending PTLAS work has waited
    uint16_t rt_mask;        ///< the section mask of the BLAS it holds while RT_WRITTEN (`section_mask`)
    uint rt_model;           ///< the model it holds while RT_WRITTEN
    /// A pixel chain's copy: the views' camera rays and first bounces met it in this many pixels
    /// (`count_traced_pixel`, `count_drawn_pixel`), with PIXELS_DRAWN, last frame's in the high 16 bits, this frame's in the low.
    uint pixels;
    uint marks;              ///< MARK_*
    uint runs;               ///< 1 + its entry of `SceneRoot.run_states`; 0: none
}

/// What only the PTLAS kernels read of what a slot's PTLAS instance holds, zeroed as a slot is handed
/// out.
public struct SlotPtlasGpu
{
    uint64_t blas;           ///< 0 while null-written
    uint2 key;               ///< hash of the transform, model and shown sections it was written with
    uint partition;          ///< cell partition, or the partition count for the global one
    uint run;                ///< the first run of the hit records it was written with (`copy_run`)
}

/// How far the joints of the copy of slot state `st` turn past their bounds in frame `frame_index`
/// (`MARK_EXCEED_SHIFT`), before `animate`: 0 where no sway writer measured them, as for a copy whose
/// range is not swayed or which takes no pose.
public float joint_exceed(SlotStateGpu st, uint frame_index)
{
    return measured(st.marks, frame_index) ? f16tof32(st.marks >> MARK_EXCEED_SHIFT) : 0.0;
}

/// The run state of a copy whose slot state's `runs` is `runs`, or null where it holds none
/// (`take_run_state`).
public RunStateGpu* run_state(SceneRoot* s, uint runs)
{
    if (!may2(MAY2_ZONES) || runs == 0)
        return nullptr;
    return s.run_states + (runs - 1);
}

/// Run `which` of run state `r`; none where `r` is null.
public HeldRun held_run(RunStateGpu* r, uint which)
{
    return r != nullptr ? r.runs[which] : HeldRun();
}

/// Run `which` of a copy with slot state `st`; none where it holds no run state.
public HeldRun held_run(SceneRoot* s, SlotStateGpu st, uint which)
{
    return held_run(run_state(s, st.runs), which);
}

/// Whether a copy `inst` of `model`, as its slot has it, may hold runs.
public bool may_hold_runs(InstanceGpu inst, ModelGpu* model)
{
    return (model.chain_flags & (inst.pose_group != 0 ? CHAIN_RUNS : CHAIN_STILL_RUNS)) != 0;
}

/// The run state of the copy of slot state `st`, taking a zeroed one from the free stack, or else
/// from the table's room, where it holds none; null when the table is full.
public RunStateGpu* take_run_state(SceneRoot* s, SlotStateGpu* st)
{
    if (st.runs != 0)
        return s.run_states + (st.runs - 1);
    uint* free = s.run_state_free;
    uint top;
    InterlockedAdd(free[RUN_STATE_TOP], uint(-1), top);
    uint entry;
    if (int(top) > 0)
    {
        entry = free[RUN_STATE_STACK + top - 1];
    }
    else
    {
        InterlockedAdd(free[RUN_STATE_BUMP], 1, entry);
        if (entry >= s.run_state_capacity)
        {
            InterlockedAdd(free[RUN_STATE_BUMP], uint(-1));
            return nullptr;
        }
    }
    s.run_states[entry] = RunStateGpu();
    st.runs = entry + 1;
    return s.run_states + entry;
}

/// How fast what a transform places turns, for motion blur. Two transforms leave a turn past half a
/// revolution between them, or none of a whole one, untold.
public struct SpinGpu
{
    /// A point on the axis, in the space the transform takes.
    float3 pivot;
    /// rad/s about the axis along it, right-handed, in the space the transform gives; 0 takes the
    /// turn from the transforms.
    float3 rate;
}

/// The transforms a group holds: this frame's, last frame's and those of the frame before it. A bool
/// that asks for the previous ones is one of the first two.
public static const uint FRAME_NOW = 0;
public static const uint FRAME_LAST = 1;   ///< last frame's
public static const uint FRAME_BEFORE = 2; ///< of the frame before last, where kept

/// The transforms of `group` that `frame` names; null where it keeps none.
public uint8_t* frame_transforms(GroupGpu* group, uint frame)
{
    return frame == FRAME_NOW ? group.current : frame == FRAME_LAST ? group.previous : group.before;
}

/// A transform group: `count` transforms relative to the group's anchor. A null `current`
/// or an all-zero transform hides the instances that use it.
public struct GroupGpu
{
    uint8_t* current;   ///< this frame's transforms
    uint8_t* previous;  ///< last frame's transforms; equals `current` when unchanged
                               /// or `anew`, though `frame` can still move them
    /// The transforms of the frame before last, relative to the anchor now; null where the group
    /// keeps none (`ViewConstants.open_half`).
    uint8_t* before;
    /// Per transform, how fast it turns where its transforms alone don't say; null where nothing
    /// said so.
    SpinGpu* spins;
    uint count;         ///< its transforms
    uint format;        ///< GROUP_*
    int3 anchor_cell;      ///< the anchor's world cell
    float3 anchor_offset;  ///< m, the anchor's offset in its cell
    float3 origin;      ///< GROUP_QUANTIZED_PAGE: cell-relative position grid
    float3 step;           ///< GROUP_QUANTIZED_PAGE: the position grid's step per axis
    float log2_scale_min;  ///< GROUP_QUANTIZED_PAGE: log2 scale of scale code 0
    float log2_scale_step; ///< GROUP_QUANTIZED_PAGE: log2 scale step between codes
    /// A group hung from a joint: the palette group holding the joint, as the bytes from this
    /// record to that group's in the group table, and its entry there, which takes every entry
    /// from its bind space to its pose. 0 for none. A record is read where the table holds it.
    int64_t frame;
    uint frame_index;       ///< the joint's entry in its palette group
    float3 frame_origin;    ///< the group's anchor in the palette's space
    /// GROUP_QUANTIZED_PAGE: m off per foliage pixel at one pixel per radian past which, from
    /// its box, its last record, the page's aggregate, stands in for the PAGE_COPY_AGGREGATED
    /// copies (`aggregates`); 0: none.
    float aggregate_start;
    uint anew;              ///< 1 where this frame wrote it without memory to keep last frame's transforms
}

/// Whether transform `m` is all zero, as an entry nothing wrote or that hides its part is.
public bool palette_unset(float3x4 m)
{
    return all(m[0] == 0.0) && all(m[1] == 0.0) && all(m[2] == 0.0);
}

/// Whether a copy's `count` skinning palette entries from `first` in `entries` hold a pose. A
/// palette nothing wrote is all zero, as a new group starts, and hides the copy, as an all-zero
/// transform hides a rigid one. A pose zeroes an entry whose joint it scales to nothing at the
/// origin, which collapses only what that joint carries; one that zeroes them all collapses
/// every vertex there, which shows as little as a hidden copy.
public bool palette_written(uint8_t* entries, uint first, uint count)
{
    float3x4* p = (float3x4*)entries + first;
    for (uint j = 0; j < count; j++)
    {
        if (!palette_unset(p[j]))
            return true;
    }
    return false;
}

/// Whether the `count` palette entries from `first` of transform group `group` are written, which
/// shows the copy they pose. One that nothing poses, of no entries, shows.
public bool palette_shown(SceneRoot* scene, uint group, uint first, uint count)
{
    if (count == 0)
        return true;
    GroupGpu* palette = scene.groups + group;
    return palette.current != nullptr && first + count <= palette.count && palette_written(palette.current, first, count);
}

/// The weighted sum of the palette entries of `joints` (clamped to the `count` from `first`),
/// this frame's or, with `previous`, last frame's.
public float3x4 palette_blend(GroupGpu* palette, uint first, uint count, uint4 joints, float4 weights, bool previous)
{
    float3x4* entries = (float3x4*)(previous ? palette.previous : palette.current);
    float3x4 m = float3x4(0.0);
    for (uint i = 0; i < 4; i++)
    {
        if (weights[i] <= 0.0)
            continue;
        m += weights[i] * entries[first + min(joints[i], count - 1)];
    }
    return m;
}

/// A discrete level of a mesh: its error and its range of mesh cluster indices.
public struct MeshLevel
{
    float error;            ///< m, mesh space
    uint first;             ///< its first mesh cluster index
    uint count;             ///< its clusters
}

/// A resident cluster, named by its cluster id: the id its CLAS carries, its page's base in
/// `SceneRoot.mesh_page_bases` plus its index in the page.
public struct ClusterRef
{
    uint8_t* page;          ///< its resident page
    uint local;             ///< index in the page
    uint mesh_cluster;      ///< mesh cluster index
}

/// One cut of a mesh that ray tracing can use: the cluster BLAS over its clusters, the
/// largest error among them, and for a cut with animated part clusters the BLAS of its body
/// (the clusters without CLUSTER_ANIMATED_PART) and of each animated part.
public struct RtCutGpu
{
    uint64_t blas;          ///< every cluster at rest pose; 0 where its elements' shape meshes hold them all, or for a finer cut not yet built
    float error;            ///< m, mesh space
    uint clusters;          ///< clusters in the cut
    uint64_t body;          ///< `blas` when the cut has no animated part clusters; 0 when its body is empty
    uint64_t* parts;        ///< per animated part, 0 where it has no clusters; null without animated part clusters
    uint64_t* groups;       ///< per `MeshGpu.part_groups` entry, 0 where it has no clusters; null without
    uint2 hash;             ///< cut_hash over its clusters
    uint row;               ///< its row of the mesh's cooked sets
    uint _pad;              ///< zero
}

/// An animated part: its rest bounds in mesh space and the sections its clusters use.
public struct PartGpu
{
    float3 bounds_min;      ///< rest bounds, mesh space
    uint sections;          ///< bit per section a mask can hide, below 16; bit 16 for those it can't
    float3 bounds_max;      ///< rest bounds, mesh space
    uint joint;             ///< the skeleton joint that moves it
}

/// `ElementGpu.part` of an element that moves with its copy as a whole.
public static const uint ELEMENT_BODY = 0xffffffff;
/// An element index naming none: a cluster drawn or traced where its copy places it.
[Host] public static const uint NO_ELEMENT = 0xffffffff;

/// A placement of a shape mesh (orr_pack.mesh Element): mesh space from the shape mesh's, the shape
/// mesh, which sections of its mesh the shape mesh's show, the part whose pose moves it and the
/// scale its shape mesh's errors grow by.
public struct ElementGpu
{
    float3x4 placement;     ///< mesh space from the shape mesh's
    uint mesh;              ///< the shape mesh, in SceneRoot.meshes
    uint sections;          ///< its first entry of `MeshGpu.shape_sections`, one per section of the shape mesh
    uint part;              ///< the part whose pose moves it, or ELEMENT_BODY
    float scale;            ///< of `placement`
}

/// A card set a mesh's card clusters name (orr_pack.mesh CardSetRef): the set's region, whose
/// cards a card cluster's micromap indices name (orr_pack.cards), and per section of the set the
/// section of the mesh it is.
public struct CardSetGpu
{
    uint8_t* region;        ///< the set's region: its micromap entries, card entries, states and shading
    uint* sections;         ///< MeshHeader.card_sections from the set's first
    uint cards;             ///< the set's cards
    uint _pad;              ///< zero
}

/// orr_pack.mesh JointRest: a joint's pivot, mesh space, and its parent (low 16 bits, 0xffff
/// for a root), depth (bits 16 to 23) and flags (`JOINT_LEAF`, from bit 24).
public struct JointRestGpu
{
    float3 pivot;           ///< the point it turns about, mesh space
    uint packed;            ///< parent, depth and flags
}

public static const uint JOINT_NO_PARENT = 0xffff; ///< the parent of a root joint
public static const uint JOINT_LEAF = 1u << 24; ///< a joint with no children

/// The BLAS of a mesh with some sections hidden: `blas[cut]` over every remaining cluster,
/// `blas[rt_cut_count + cut]` over the remaining body clusters; 0 where none remain.
public struct MaskGpu
{
    uint mask;              ///< section bits, below the mesh's section count and 16
    uint _pad;              ///< zero
    uint64_t* blas;         ///< per cut, then per cut over the body
}

/// A group an edit holds at level 0, for the consumer kernel that writes it: clusters
/// `first_cluster..first_cluster + cluster_count` of page `page` of mesh `mesh`, the edit's own
/// or one of its private shape meshes.
public struct EditGroupGpu
{
    uint page;          ///< page of `mesh`
    uint first_cluster; ///< its first cluster in the page
    uint cluster_count; ///< its clusters
    uint mesh;          ///< the mesh whose page it is, in SceneRoot.meshes
}

/// What an edit's mesh pins to level 0: the whole mesh, or what meets its spheres (mesh space),
/// and its elements. The elements it chose, by expanding them or copying their shape meshes, are
/// the ones its kernels may move: they have rows of their own and its copies trace them in placed
/// clusters of their gathered cut, the finest level of their shape meshes placed in mesh space.
/// Every other element keeps its source's row, which nothing writes, and traces on a run as a
/// copy of the source's would; the edit's rest cut (its one cached cut) holds them in placed
/// clusters of their own, built once, for copies whose run the pool refuses.
public struct EditGpu
{
    float4* spheres;        ///< center and radius, mesh space
    EditGroupGpu* groups;   ///< the groups held at level 0, the edit's mesh's first
    uint8_t* pages;         ///< the pages it holds a copy of, its private shape meshes' too, in one block
    uint64_t pages_bytes;   ///< their copy of last frame's state follows them at this offset
    uint sphere_count;      ///< entries of `spheres`
    uint group_count;       ///< entries of `groups` of the edit's own mesh
    uint whole;             ///< not 0: every cluster
    uint placed_base;       ///< the cluster id of its first placed element cluster
    uint* placed_elements;  ///< per placed element cluster, its element
    uint placed_count;      ///< placed element clusters
    uint placed_moving;     ///< of them the first, the chosen elements', which its copies gather
    uint* chosen;           ///< per element of the mesh, its row among the chosen ones, or NO_ELEMENT
    uint rows;              ///< SceneRoot.elements of the first chosen row; as they stood before this frame's kernels, `chosen_count` past
    uint chosen_count;      ///< chosen elements
}

/// Whether `page` is one of the copies an edit of `mesh` holds.
public bool edit_copy(MeshGpu* mesh, uint8_t* page)
{
    EditGpu* e = mesh.edit;
    return e != nullptr && (uint64_t)page - (uint64_t)e.pages < e.pages_bytes;
}

/// A mesh page as it stood before this frame's kernels: an edited page
/// keeps a copy of last frame's state, and no kernel writes any other page.
public uint8_t* previous_page(MeshGpu* mesh, uint8_t* page)
{
    return edit_copy(mesh, page) ? (uint8_t*)((uint64_t)page + mesh.edit.pages_bytes) : page;
}

/// The cooked sets of one purpose, in blob 0 (`orr_pack::mesh::ClusterSets`).
public struct SetTablesGpu
{
    uint8_t* sets;          ///< ClusterSet per row * count + rank
    uint* ranks;            ///< per section: its rank, or NO_RANK
    uint* clusters;         ///< mesh clusters in tree leaf order
    uint* cdf;              ///< inclusive fixed point, the last of a set 0xffffffff
    uint2* index;           ///< (mesh cluster, position in the set), ascending by cluster
    uint8_t* nodes;         ///< SetNode table
    uint count;             ///< ranks
    /// 1 when copies of the mesh trace cached cuts only: a cut can hold more clusters of one
    /// section than a gathered list keeps.
    uint cached;
}

/// A mesh made resident from a mounted pack, or an edit of one.
public struct MeshGpu
{
    float2* projections;    ///< MeshHeader.projections, absent on live edits
    uint* page_clusters;    ///< first mesh cluster index per page, then the cluster count
    MeshLevel* levels;      ///< finest first; none in DAG mode
    uint page_count;          ///< mesh pages
    uint node_page_count;     ///< node pages
    uint cluster_count;       ///< mesh clusters
    uint level_count;       ///< 0: DAG mode
    float position_step;    ///< m: the position grid step
    uint attributes;        ///< orr_pack.mesh MESH_*
    float merge_error;      ///< DAG mode: the error from which the merged stage serves; infinity without one
    uint group_count;         ///< groups in the DAG
    uint rt_cut_count;      ///< 0: not traced
    uint part_count;        ///< transforms per pose block: the mesh's parts, at least 1
    RtCutGpu* rt_cuts;      ///< finest first
    PartGpu* parts;         ///< per animated part
    MaskGpu* masks;         ///< section-mask BLAS, `mask_count` entries ascending by mask, one per mask its copies name
    uint first_animated;    ///< the first animated part; animated parts follow it
    uint animated_parts;    ///< 0: no part is animated
    uint mask_count;          ///< entries of `masks`
    uint animated_sections; ///< the sections of every animated part, as `PartGpu.sections`
    uint8_t* nodes;         ///< DAG mode: the Node table of a resident hierarchy, else null
    uint8_t* node_table;    ///< DAG mode: the NodePage table of a paged hierarchy, else null
    uint8_t* groups;        ///< DAG mode: the Group table
    uint* roots;            ///< DAG mode: MeshHeader.roots
    uint root_count;          ///< DAG mode: entries of `roots`
    uint pinned_pages;      ///< pages resident from mount, all of them unless pages stream
    SkinMeshGpu* skin;      ///< MESH_SKIN meshes: what skinned copies build from, else null
    EditGpu* edit;          ///< an edit's mesh: what stays at level 0; its copies always gather their cut
    uint pages;             ///< its first entry of SceneRoot.mesh_pages, one per MeshHeader page; an edit's own, of its copies and its source's other pages
    uint node_pages;        ///< its first entry per MeshHeader node page, an entry per finer cut following them
    uint fine_cuts;         ///< the first `fine_cuts` cached cuts need streamed pages: built once wanted, BLAS 0 until then
    uint section_count;     ///< sections of the mesh, which a model's cage sections follow
    uint opaque_sections;   ///< the sections of opaque class, as `PartGpu.sections`
    uint layer_sections;    ///< the sections of dielectric or presence class, likewise
    uint dielectric_sections; ///< the sections of dielectric class, likewise
    float still_arc;        ///< orr_pack.mesh MeshHeader.still_arc
    SetTablesGpu emissive;  ///< the sections that emit
    SetTablesGpu casters;   ///< the sections light leaves as a caustic
    float* motion_levels;   ///< MeshHeader.motion_levels: per part level, m of swing it loses
    float* joint_motion;    ///< MeshHeader.joint_motion: lean, sway, still sway and shaft end per level and joint
    uint16_t* survivors;    ///< MeshHeader.survivors: the joint each joint moves with per level
    uint motion_level_count; ///< part levels; 0 for a model that does not sway
    uint motion_joints;     ///< joints per part level
    JointRestGpu* joints;   ///< MeshHeader.joints: per joint, at rest
    uint deepest_joint;     ///< MeshHeader.deepest_joint
    uint run_parts;         ///< part instances a posed copy's run holds past its elements at most: `animated_parts` where they have clusters, else 0
    /// The animated parts each part level moves together, by the joint they move with there,
    /// level after level; null where no level merges parts.
    PartGroupGpu* part_groups;
    /// Per part level its first entry of `part_groups`, then their count, then per part level and
    /// animated part the part's group among its level's.
    uint* level_groups;
    uint* shape_sections;   ///< orr_pack.mesh MeshHeader.shape_sections: per section of each shape mesh, the section of this mesh it shows
    float* bounds;          ///< MeshHeader.bounds: rest bounds, min then max, mesh space
    uint elements;          ///< its first entry of SceneRoot.elements; an edit's are its source's (`element_row`)
    uint element_count;     ///< its entries of SceneRoot.elements
    /// Its discrete levels from it on hold its elements' copies in their clusters: a copy tracing
    /// one of their cuts holds no run for elements. `level_count` where none does, as without
    /// elements and on an edit, whose rest cut holds them in clusters of their own (`EditGpu`).
    uint element_levels;
    uint card_sets;         ///< its first entry of SceneRoot.card_sets, one per entry of MeshHeader.card_sets
    uint selectable;        ///< the levels, or the cached cuts of a DAG, that a copy picks among by error: from the finest on, all but a level only there for copies refused their run
    uint whole_cut;         ///< with elements and no `ModelGpu.stand_in`, the finest cached cut that holds them in its clusters, which a copy refused its run traces
}

/// Animated parts a part level moves together: their rest bounds in mesh space, the sections
/// their clusters use and the first of them, whose pose they take.
public struct PartGroupGpu
{
    float3 bounds_min;      ///< rest bounds, mesh space
    uint sections;          ///< as `PartGpu.sections`
    float3 bounds_max;      ///< rest bounds, mesh space
    uint part;              ///< among the mesh's animated parts
}

/// Whether `mesh` has sections of dielectric or presence class.
public bool mesh_has_layers(MeshGpu* mesh)
{
    return mesh.layer_sections != 0;
}

/// Whether `mesh` has sections of opaque class.
public bool mesh_has_opaque(MeshGpu* mesh)
{
    return mesh.opaque_sections != 0;
}

/// Whether some ray meets a copy of `mesh` with instance flags `flags`, `in_range` of its rt_range
/// or past it, where the camera alone sees its opaque clusters.
public bool copy_traced(MeshGpu* mesh, uint flags, bool in_range)
{
    return in_range ? ray_traced(flags) : opaque_rastered(flags) && mesh_has_opaque(mesh);
}

/// What skinned copies of a MESH_SKIN mesh read: each cluster's place in a copy's vertex
/// arrays, its cluster template, and the cuts a copy takes, finest first.
public struct SkinMeshGpu
{
    uint* vertex_first;     ///< per mesh cluster: its first vertex in a copy's arrays, then the total
    uint64_t* templates;    ///< per mesh cluster: its cluster template; 0 without cluster AS
    uint* cut_clusters;     ///< the mesh clusters of each cut, ascending, cut after cut
    uint* cut_first;        ///< per cut: its first entry in `cut_clusters`, then the total
    float* cut_error;       ///< per cut: the largest error of its clusters, m, mesh space
    uint* cut_row;          ///< per cut: its row of the mesh's cooked sets
    uint cut_count;         ///< cuts
    float bound;            ///< the largest deformation bound of its clusters, m; 0: unbounded
}

/// A skinned copy (`add_skinned`): its vertex arrays, rewritten every frame its scene is
/// updated, and where its joint palette lives. An unused entry is all zero.
public struct SkinnedGpu
{
    float3* positions;      ///< per vertex: skinned by this frame's palette, mesh space
    float3* previous;       ///< per vertex: skinned by last frame's palette
    uint* normals;          ///< per vertex: unit normal, oct_encode_snorm16
    uint* tangents;         ///< per vertex: unit tangent and bitangent sign, oct_encode_tangent
    float* boxes;           ///< per mesh cluster: min xyz, max xyz of its skinned vertices
    uint slot;              ///< its instance slot
    uint palette_group;     ///< the transform group of its joint palette
    uint palette_first;     ///< the palette entry of joint 0
    uint joint_count;       ///< joints it takes from the palette
}

/// Skinned copies and posed grooms that no view sees (`hidden_from_views`) and no ray hit for
/// REST_AFTER updates rest: they take their pose in one of REST_PERIOD updates only, until
/// something sees them.
[Host] public static const uint REST_AFTER = 32;
[Host] public static const uint REST_PERIOD = 8; ///< as REST_AFTER says

/// `SkinStateGpu.cut` before a copy has taken one.
public static const uint SKIN_NO_CUT = 0xffffffff;

/// What the frame's skinning made of a skinned copy, written by the GPU.
public struct SkinStateGpu
{
    uint3 lo;               ///< bounds of its skinned clusters, mesh space, as `ordered` floats
    uint cut;               ///< the cut it takes, or SKIN_NO_CUT
    uint3 hi;               ///< upper bounds, as `lo`
    uint clusters;          ///< clusters skinned this frame; 0: neither drawn nor traced
    uint64_t blas;          ///< its cluster BLAS this frame; 0: not traced
    uint first;             ///< its first skinning work item
    uint job;               ///< its BLAS build record
    uint previous;          ///< 1: last frame's palette is written, which its motion takes
    uint bucket;            ///< the distance bucket its skinning was admitted by (`skin.slang`)
    uint unseen;            ///< updates in a row that nothing saw it
    uint rests;             ///< 1: it skipped this frame's skinning, and `lo` and `hi` are of its last
    uint asked;             ///< clusters it asked room for when it last skinned
    float3 joints;          ///< where its palette had it when it was last placed (`palette_middle`), mesh space
}

/// A model made resident from a mounted pack: its mesh, the material of each section and its
/// representation chain.
public struct ModelGpu
{
    uint mesh;            ///< in SceneRoot.meshes
    uint section_count;      ///< mesh sections
    uint materials;       ///< first of its MaterialId per mesh section in SceneRoot.model_materials
    uint chain_flags;     ///< CHAIN_PIXELS, CHAIN_POSED, CHAIN_RUNS, CHAIN_STILL_RUNS
    float3 bounds_min;       ///< mesh space
    float3 bounds_max;       ///< mesh space
    uint chain_count;     ///< farther models, below CHAIN_STEPS
    uint chain[3];        ///< ModelId of steps 1 to chain_count
    /// Where each of those steps starts, ascending: m from the nearest focus, or with CHAIN_PIXELS
    /// m of the step's error per pixel at one pixel per radian (`chain_reach`).
    float chain_distance[3];
    /// The step rays trace of a copy that draws each step: 2 bits per drawn step, the traced step
    /// exclusive-or the drawn one, so 0 traces every step as drawn (`traced_step`).
    uint chain_traced;
    /// With CHAIN_PIXELS: copies sway nearer than where this, m per pixel at one pixel per radian
    /// as `chain_distance`, does; past it they stand still. 0 without.
    float still_distance;
    /// With CHAIN_PIXELS: the pixels of swing a copy's part level may lose (`part_level`).
    float motion_pixels;
    /// The model without elements a copy traces while the pool refuses the run its mesh's elements
    /// take, or NO_MODEL where a level of the mesh holds them (`MeshGpu.whole_cut`).
    uint stand_in;
}

/// `ModelGpu.stand_in` of a model without one.
[Host] public static const uint NO_MODEL = 0xffffffff;

/// `ModelGpu.chain_flags`: the chain switches by its steps' projected error, out-of-view copies
/// at CHAIN_UNSEEN_SCALE, without hysteresis or a fade.
[Host] public static const uint CHAIN_PIXELS = 1;
/// `ModelGpu.chain_flags`: steps whose mesh has the model's parts take the copy's pose, and the
/// chain switches without a fade.
[Host] public static const uint CHAIN_POSED = 2;
/// `ModelGpu.chain_flags`: a copy of the model that takes a pose may hold runs (`HeldRun`): some
/// step of its chain has elements or animated parts, or the chain fades. Such copies take
/// partitions of the scene's zone tree, and a run state (`RunStateGpu`).
[Host] public static const uint CHAIN_RUNS = 4;
/// `ModelGpu.chain_flags`: so may a copy that takes none: some step has elements, or the chain
/// fades.
[Host] public static const uint CHAIN_STILL_RUNS = 8;
/// Out-of-view copies of a CHAIN_PIXELS chain take their step as this much farther off.
public static const float CHAIN_UNSEEN_SCALE = 8.0;
/// How much farther than its animation range or still distance a copy that took its pose keeps it.
public static const float ANIMATION_HYSTERESIS = 1.15;
/// Pixels the views must meet a pixel chain's copy in for its part run to follow its pose and for
/// it to leave a step it traces as one instance for a finer step past the model's own.
public static const uint COVERAGE_PIXELS = 2;
/// The same for the model's own step.
public static const uint SOURCE_COVERAGE_PIXELS = 400;
/// Where a count of pixels (`SlotStateGpu.pixels`) stops, well short of PIXELS_DRAWN.
public static const uint PIXELS_MAX = 0x3fff;
/// The count in each half of `SlotStateGpu.pixels`.
public static const uint PIXELS_COUNT = 0x7fff;
/// `SlotStateGpu.pixels`, beside the count of the low half: the raster drew some of the copy's
/// pixels, which name no part instance, so all of its part instances count as seen.
public static const uint PIXELS_DRAWN = 0x8000;
/// A part level word: the level in bits 0 to 5, what follows it in bits 6 and 7, and the blend
/// toward that in 1/255 in bits 8 to 15. What follows is the next level of its mesh, the first
/// level of the next chain step's (`PART_LEVEL_TO_STEP`) or rest (`PART_LEVEL_TO_REST`).
/// The mask is one less than orr_pack::mesh::MAX_MOTION_LEVELS, which the crate checks.
[Host] public static const uint PART_LEVEL_MASK = 0x3f;
public static const uint PART_LEVEL_TO_STEP = PART_LEVEL_MASK + 1; ///< blends toward the next chain step's first level
public static const uint PART_LEVEL_TO_REST = PART_LEVEL_TO_STEP << 1; ///< blends toward the rest pose
public static const uint PART_LEVEL_BLEND_SHIFT = 8; ///< where the 8-bit blend starts

static const float NO_REPRESENTATION = 3.4028235e38;

// Where the `i`th representation of a pixel chain's copy of `model` starts, in pixel measure: its
// chain steps in order, each a representation per part level it reaches where the step poses;
// NO_REPRESENTATION past the last.
float representation_start(SceneRoot* s, ModelGpu* model, uint i)
{
    uint last = chain_last(model);
    uint n = 0;
    float per_pixel = 1.0 / model.motion_pixels;
    for (uint t = 0; t <= last; t++)
    {
        float lo = t == 0 ? 0.0 : model.chain_distance[t - 1];
        float hi = t < last ? model.chain_distance[t] : NO_REPRESENTATION;
        MeshGpu* mesh = s.meshes + (t == 0 ? model.mesh : s.models[model.chain[t - 1]].mesh);
        bool posed = t == 0 ? mesh.animated_parts > 0 : step_posed(s, model, model.chain[t - 1]);
        uint levels = posed ? max(mesh.motion_level_count, 1u) : 1u;
        for (uint l = 0; l < levels; l++)
        {
            float start = l == 0 ? lo : max(lo, mesh.motion_levels[l] * per_pixel);
            float end = l + 1 < levels ? min(hi, mesh.motion_levels[l + 1] * per_pixel) : hi;
            if (start >= end)
                continue;
            if (n++ == i)
                return start;
        }
    }
    return NO_REPRESENTATION;
}

// The representation (`representation_start`) a copy of `model` at pixel measure `reach` takes.
uint representation_at(SceneRoot* s, ModelGpu* model, float reach)
{
    uint e = 0;
    for (;;)
    {
        float next = representation_start(s, model, e + 1);
        if (next == NO_REPRESENTATION || next > reach)
            return e;
        e++;
    }
}

/// Whether a copy of `model` at pixel measure `reach` is short of its last representation and
/// `CHAIN_UNSEEN_SCALE` times `reach` passes the end of the one it takes: where the frustum
/// test can change its representation.
public bool unseen_changes(SceneRoot* s, ModelGpu* model, float reach)
{
    float end = representation_start(s, model, representation_at(s, model, reach) + 1);
    return end != NO_REPRESENTATION && reach * CHAIN_UNSEEN_SCALE > end;
}

/// Pixel measure `reach` of a copy whose joints turn past the cook's nominal angle bounds by
/// `exceed` (`joint_exceed`): scaled down by the largest factor by which any of them
/// passes its bound, so that the merges and steps it takes lose no more motion on screen than the
/// budgets allow (van Antwerpen et al. 2026, §7).
public float exceeded_reach(float reach, float exceed)
{
    return reach / (1.0 + exceed);
}

/// A dome of the scene (`SceneWriter::add_dome`): light from a distant environment, `map` looked
/// up at `from_world` of a world direction, times `color`. Its matrix and vectors start on 16-byte
/// boundaries, as Metal lays them out.
public struct DomeGpu
{
    TextureIndex map;       ///< a cooked equal-area octahedral map; IMAGE_NONE for `color` from every direction
    SamplerIndex sampler;   ///< the map's sampler
    uint2 _pad;             ///< zero
    float3x4 from_world;    ///< rotates world directions into map space, rows [R | 0]
    float3 color;           ///< multiplies the map's texels into nits, linear Rec.2020
    uint primaries;         ///< the map's TextureHeader primaries; texels convert to Rec.2020 at sampling
}

/// One run of `SceneRoot.runs` (`orr_scene.runs`' ROW_*).
public struct RunGpu
{
    uint source;            ///< by ROW_*: an entry of the table that holds its material, or a producer entry
    uint word;              ///< ROW_*, and a copy's cooked class or a producer's material slot
}

/// A scene's tables, as kernels read it.
public struct SceneRoot
{
    CopyGpu* copies;          ///< by instance slot (`slot_record`)
    PlacedGpu* placed;        ///< what copies share, by `CopyGpu.placed`
    SlotStateGpu* slot_state;         ///< by instance slot
    SlotPtlasGpu* slot_ptlas;         ///< by instance slot
    GroupGpu* groups;                 ///< by transform group; 0 is the null group
    ModelGpu* models;         ///< global, by ModelId
    MeshGpu* meshes;          ///< global
    MaterialGpu* materials;   ///< global
    ClusterRef* clusters;     ///< global, by cluster id
    uint64_t* cluster_clas;   ///< global, by cluster id: its CLAS, 0 where the device builds none
    uint64_t* mesh_pages;     ///< global, each mesh's entries from MeshGpu.pages and node_pages: where the page or node page is resident, or 0
    uint* mesh_page_bases;    ///< global, beside `mesh_pages`: per resident mesh page, the cluster id of its first cluster
    uint* model_materials;    ///< global, each model's section materials from ModelGpu.materials
    ElementGpu* elements;     ///< global, each mesh's elements from MeshGpu.elements
    CardSetGpu* card_sets;    ///< global, each mesh's card sets from MeshGpu.card_sets
    uint* material_sets;      ///< the consumer's: MaterialId per model section per set
    uint* page_material_sets; ///< the placed pages': MaterialId per model section
    uint* choices;            ///< the ModelIds kernels choose from (`PlacedGpu.model`)
    LightGpu* lights;                 ///< by LightId, `light_capacity` entries
    EmissiveGpu* emissive;    ///< `emissive_capacity` entries
    ProducerGpu* producers;   ///< `producer_capacity` entries
    ProducerBatch* batches;   ///< by producer entry: what is drawn and traced; a tessellated entry's generated clusters
    ProducerBatch* patches;   ///< by producer entry: the patches a tessellated entry's kernel emits; zero for others
    ProducerStateGpu* producer_state; ///< by producer entry, written by the GPU
    TessStateGpu* tess_state; ///< by producer entry, written by the GPU
    SkyStats* sky_stats;              ///< the environment's statistics
    uint64_t environment;     ///< consumer data for the linked environment
    uint64_t medium;          ///< consumer data for the linked medium
    uint64_t surface_data;    ///< consumer data for linked surfaces whose material has none
    AirGpu* air;              ///< the air, in render space
    AirGpu* air_before;       ///< the air of the scene's update before, in this frame's render space
    /// The scene's PTLAS, or the device's empty TLAS. Each update builds it after scene compute, whose
    /// kernels cannot trace it: it may not have been built at all yet.
    Tlas tlas;
    /// The render-space box of every instance the PTLAS holds that may show dielectric-class
    /// geometry (MASK_INTERIOR), its low corner's coordinates in the first three lanes of two
    /// uint4s and its high one's in the second's, as `ordered` floats, which the PTLAS kernels
    /// rebuild every frame they run.
    uint* interior;
    uint* part_slots;         ///< per pool instance: the slot of the copy whose run holds it, with COPY_FAR for a far run
    uint* part_pixels;        ///< per pool instance of a pixel chain's copy: the pixels hits met it in this frame, as `SlotStateGpu.pixels` counts the copy's
    HeldPoseGpu* part_poses;  ///< per pool instance a part moves: the part's pose as rays meet it
    /// Beside `part_poses`, for one written this frame: the pose traced two frames before it, all zero
    /// where unknown. Null until a view has had motion blur.
    float3x4* part_poses_before;
    int4 origin_cell;         ///< render origin cell, w = cell_log2
    float delta_time;         ///< s since the last frame
    uint frame_index;         ///< the scene's frame, by a count of those submitted
    uint skinned_capacity;    ///< entries of `skinned`
    uint light_capacity;      ///< entries of `lights`
    uint producer_capacity;   ///< entries of `producers`
    uint emissive_capacity;   ///< entries of `emissive`
    float near_range;         ///< m
    uint part_base;           ///< PTLAS index of pool instance 0; those before it are the instance slots'
    uint part_capacity;       ///< pool instances the PTLAS holds, from which copies take their runs
    uint producer_base;       ///< PTLAS index of producer entry 0, the entries the PTLAS holds ending at `proxy_base`; also how `SurfaceInput`, `GSurface` and `VisibleCluster` name producer entries
    CutGpu* cut;              ///< the frame's cuts
    SkinnedGpu* skinned;      ///< skinned copies, `skinned_capacity` entries
    SkinStateGpu* skin_state; ///< per skinned copy, written by the GPU
    uint2* skin_work;         ///< this frame's skinning work items: skinned copy, mesh cluster
    DecalGpu* decals;         ///< by DecalId
    DecalBinGpu* decal_bins;  ///< `decal_bin_slots` entries
    uint* decal_refs;         ///< the global decals' (rank, id) pairs, then each bin's run
    uint decal_globals;       ///< decals too large for bins, listed first in `decal_refs`
    uint decal_bin_slots;     ///< a power of two; 0 without binned decals
    /// bins are $2^{\mathit{decal\_bin\_log2}}\,\mathrm{m}$ cubes on the world cell grid
    uint decal_bin_log2;
    uint proxy_base;          ///< PTLAS index of medium proxy 0
    MediumProxyGpu* proxies;  ///< by MediumProxyId
    uint proxy_capacity;      ///< entries of `proxies`
    uint light_base;          ///< PTLAS index of the proxy of LightId 0
    uint* emissive_lists;     ///< per entry of `emissive`: an instance entry's gathered list (`gathered_list`)
    RunGpu* runs;             ///< the runs of the scene's hit tables (orr_scene.runs)
    uint* model_runs;         ///< by ModelId: the first run of the model's own row in this scene
    DomeGpu* domes;           ///< `dome_count` entries, whose light adds to the linked environment's
    uint dome_count;          ///< entries of `domes`
    uint focus_count;         ///< entries of `foci`; 0 before the scene's first focus
    FocusGpu* foci;           ///< the focus set this frame's geometry is chosen for, the render origin's anchor first
    float focus_pixels;       ///< the largest pixels per radian of `foci`
    /// What pixel chains' measures and the cut limits of meshes with elements divide by: 1, down
    /// to 0.5 while the pool of run instances is at its cap and nearly full or refusing runs
    /// (`copy_reach`).
    float part_throttle;
    RunStateGpu* run_states;  ///< `run_state_capacity` entries, named by `SlotStateGpu.runs`
    uint* run_state_free;     ///< RUN_STATE_*, then the free stack of `run_states` entries
    uint* run_state_released; ///< `run_states` entries given back this frame
    uint run_state_capacity;  ///< entries of `run_states`
    uint spins;               ///< 1 where some group has `GroupGpu.spins`
    /// m, by instance slot: of a copy in the scene's zone tree, the largest component of the
    /// translation the PTLAS holds it at from its partition's anchor; 0 for any other copy. Null
    /// where the PTLAS has no zone tree.
    float* zone_frames;
    uint* blocks;             ///< BLOCK_*
    /// By PTLAS instance: not 0 where a ray hit it since `take_met` last asked. Null while the views see
    /// every skinned copy and posed groom, and in a new PTLAS's first frame.
    uint8_t* met;
}

/// A focus of the scene's set: a point the scene chooses geometry for, and the detail of the
/// view there. Every choice takes the finest result over the set.
public struct FocusGpu
{
    int4 cell;                ///< xyz: world cell; w: foliage pixels per radian, float bits (`foliage_measure`)
    float4 offset;            ///< xyz: m in the cell; w: pixels per radian
    float4 render;            ///< xyz: render-space position; w: `SceneRoot.focus_pixels` over this focus's pixels per radian
}

/// Focus `k` of the scene's set, or with none the origin of world cell 0.
public FocusGpu scene_focus(SceneRoot* s, uint k)
{
    return k < s.focus_count ? s.foci[k] : FocusGpu();
}

/// m from render-space point `p` to the nearest focus of the scene's set, or to `fallback`
/// while the set is empty.
public float nearest_focus(SceneRoot* s, float3 p, float3 fallback)
{
    if (s.focus_count == 0)
        return length(p - fallback);
    float d = length(p - s.foci[0].render.xyz);
    for (uint k = 1; k < s.focus_count; k++)
        d = min(d, length(p - s.foci[k].render.xyz));
    return d;
}

/// The entry of `SceneRoot.emissive` that producer entry `p` holds; false where the producer
/// table holds no entry.
public bool producer_emissive(SceneRoot* s, uint p, out uint entry)
{
    entry = s.producers[p].emissive;
    EmissiveGpu e = s.emissive[entry];
    return e.kind == EMISSIVE_PRODUCER && e.source == p;
}

/// The medium proxy a PTLAS instance index of class CLASS_MEDIUM names.
public MediumProxyGpu scene_proxy(SceneRoot* s, uint instance_index)
{
    return s.proxies[instance_index - s.proxy_base];
}

/// Render-space center of proxy `p`'s box.
public float3 proxy_render_center(SceneRoot* s, MediumProxyGpu p)
{
    return float3((p.cell - s.origin_cell.xyz) << uint(s.origin_cell.w)) + p.offset;
}

/// Notes that a ray hit PTLAS instance `index`, for the skinned copies and grooms that rest while
/// nothing sees them (`REST_AFTER`). Its size alone costs time in kernels that trace often, so it
/// marks the instance without asking what it is.
public void mark_met(SceneRoot* s, uint index)
{
    if (!(may2(MAY2_SKINNING) || may2(MAY2_STRANDS)) || s.met == nullptr)
        return;
    // The read keeps rays from writing one byte over and over.
    uint8_t* met = s.met + index;
    if (*met == 0)
        *met = 1;
}

/// Whether a ray hit PTLAS instance `index` since the last call, as far as `mark_met` notes it.
public bool take_met(SceneRoot* s, uint index)
{
    if (s.met == nullptr || index >= s.proxy_base || s.met[index] == 0)
        return false;
    s.met[index] = 0;
    return true;
}

/// The producer entry of PTLAS instance or visible-cluster index `index`; false for slots
/// and part instances.
public bool hit_producer(SceneRoot* s, uint index, out uint entry)
{
    entry = index - s.producer_base;
    return may2(MAY2_PRODUCERS) && index >= s.producer_base && index < s.proxy_base;
}

/// The slot copy of PTLAS instance `index`: slot instances name themselves, the instances of a
/// near run their copy's slot, and those of a fading copy's far run its slot with COPY_FAR.
/// False for producer entries (`hit_producer`).
public bool hit_copy(SceneRoot* s, uint index, out uint copy)
{
    copy = index;
    if (index < s.part_base)
        return true;
    if (index < s.producer_base)
    {
        copy = s.part_slots[index - s.part_base];
        return true;
    }
    return false;
}

/// The slot a copy names.
public uint copy_slot(uint copy)
{
    return copy & ~COPY_FAR;
}

// A slot's `chain_step` in bits 0-7 and `fade` in bits 8-15.
uint chain_word(SlotStateGpu st)
{
    return uint(st.chain_step) | (uint(st.fade) << 8);
}

// The same word read with one load.
uint slot_chain_word(SceneRoot* s, uint slot)
{
    return ((uint*)(s.slot_state + slot))[0] >> 16;
}

// The step a copy with chain word `w` is at or fades to, and the one it fades from.
uint word_to(uint w)
{
    return w & CHAIN_STEP_MASK;
}

uint word_from(uint w)
{
    return (w >> 8) != 0 ? (w >> CHAIN_FROM_SHIFT) & CHAIN_STEP_MASK : word_to(w);
}

// The step of a copy with chain word `w`: its nearer, or with `far` its farther.
uint word_step(uint w, bool far)
{
    return far ? max(word_to(w), word_from(w)) : min(word_to(w), word_from(w));
}

/// The farthest step a copy of `model` can take.
public uint chain_last(ModelGpu* model)
{
    return min(model.chain_count, CHAIN_STEPS - 1);
}

// The step at `distance` m without hysteresis.
uint fresh_step(ModelGpu* model, float distance)
{
    uint n = chain_last(model);
    uint k = 0;
    while (k < n && distance >= model.chain_distance[k])
        k++;
    return k;
}

// The step at `distance` m for a copy at step `current`.
uint chain_step_at(ModelGpu* model, uint current, float distance)
{
    uint n = chain_last(model);
    uint k = current;
    while (k < n && distance > model.chain_distance[k] * CHAIN_HYSTERESIS)
        k++;
    while (k > 0 && distance < model.chain_distance[k - 1])
        k--;
    return k;
}

// The step the copy takes this frame and its fade, from what it held. A pixel chain's copy that
// the views met in `pixels` last frame, fewer than the fresh step asks (`COVERAGE_PIXELS`),
// keeps a coarser step it held, up to the one past the fresh step, unless the fresh step is the
// last, as the paper refines a plant's LOD by its screen coverage last frame. ~0 never holds.
void decide_step(ModelGpu* model, float distance, uint pixels, inout uint step, inout uint fade)
{
    if ((model.chain_flags & (CHAIN_PIXELS | CHAIN_POSED)) != 0)
    {
        // Steps a chain switches without a fade; a pixel chain without hysteresis too.
        uint held = step & CHAIN_STEP_MASK;
        bool lost = (step & CHAIN_SEEN) == 0 || held > chain_last(model);
        uint next = lost || (model.chain_flags & CHAIN_PIXELS) != 0 ? fresh_step(model, distance) : chain_step_at(model, held, distance);
        if (!lost && next < chain_last(model) && pixels < (next == 0 ? SOURCE_COVERAGE_PIXELS : COVERAGE_PIXELS))
            next = clamp(held, next, next + 1);
        step = next | CHAIN_SEEN;
        fade = 0;
        return;
    }
    bool seen = (step & CHAIN_SEEN) != 0;
    uint to = step & CHAIN_STEP_MASK;
    uint from = (step >> CHAIN_FROM_SHIFT) & CHAIN_STEP_MASK;
    uint n = chain_last(model);
    if (!seen || to > n)
    {
        // A copy seen for the first time, or whose chain lost its step, takes its step now.
        step = fresh_step(model, distance) | CHAIN_SEEN;
        fade = 0;
        return;
    }
    // A fade from a step the chain lost ends on the step it fades to, which keeps its
    // hysteresis. Outside a fade `from` is 0.
    if (from > n)
        fade = 0;
    if (fade != 0)
        fade = fade + 1 >= CHAIN_FADE_FRAMES ? 0 : fade + 1;
    uint next = chain_step_at(model, to, distance);
    if (next != to)
    {
        if (fade != 0 && next == from)
        {
            from = to;
            fade = CHAIN_FADE_FRAMES - fade;
        }
        else
        {
            // Past a fade's halfway point the step it fades to is the one that stays.
            from = fade != 0 && fade < CHAIN_FADE_FRAMES / 2 ? from : to;
            fade = from != next ? 1 : 0;
        }
        to = next;
    }
    step = to | (fade != 0 ? from << CHAIN_FROM_SHIFT : 0) | CHAIN_SEEN;
}

/// The chain step a copy of `model` with slot state `st` (as the animation pass finds it) takes
/// this frame, and its fade: by `reach` for a pixel chain and `distance` for others, a pixel
/// chain's copy the views met in too few pixels last frame staying coarser (`decide_step`), and one
/// measured without a focus taking its step anew once there is one. Step 0 where it is not placed
/// or has no chain. The sway writer, which runs before that pass, poses a copy for the step this
/// gives.
public void frame_chain_step(SceneRoot* s, SlotStateGpu st, ModelGpu* model, bool placed, float reach, float distance, out uint step, out uint fade)
{
    step = 0;
    fade = 0;
    if (!placed || model.chain_count == 0)
        return;
    step = st.chain_step;
    fade = st.fade;
    decide_step(model, (model.chain_flags & CHAIN_PIXELS) != 0 ? reach : distance, copy_pixels(st, model), step, fade);
    if ((model.chain_flags & CHAIN_PIXELS) != 0 && s.focus_count == 0)
        step &= ~CHAIN_SEEN;
}

/// Whether a pixel chain's copy with slot state `st` (as the animation pass finds it) was met in
/// fewer than COVERAGE_PIXELS pixels last frame, which keeps its part level. Its pixels count every
/// instance it traces as and what the raster drew of it, as the paper takes a plant's screen
/// coverage.
public bool copy_unseen(SlotStateGpu st, ModelGpu* model)
{
    return (model.chain_flags & CHAIN_PIXELS) != 0 && (st.pixels & PIXELS_COUNT) < COVERAGE_PIXELS;
}

// The pixels the views met a pixel chain's copy with slot state `st` in last frame; ~0 for
// others.
uint copy_pixels(SlotStateGpu st, ModelGpu* model)
{
    return (model.chain_flags & CHAIN_PIXELS) != 0 ? st.pixels & PIXELS_COUNT : ~0u;
}

/// Whether the animation pass may pose a copy `distance` m from the focus with pixel measure
/// `reach`: inside its animation range, and for a pixel chain within its still distance, both
/// widened by `hysteresis` so a copy at the edge doesn't flicker between posed and still.
public bool pose_in_reach(InstanceGpu inst, ModelGpu* model, float distance, float reach, float hysteresis)
{
    bool near = distance <= instance_animation_range(inst) * hysteresis;
    if ((model.chain_flags & CHAIN_PIXELS) != 0)
        return near && reach <= model.still_distance * hysteresis;
    return near;
}

/// The nearer and the farther of the steps a copy shows; the same outside a fade.
public uint chain_near(SlotStateGpu st)
{
    return word_step(chain_word(st), false);
}

/// `chain_near` and `chain_far` of the slot state at `st`, reading only its step and fade.
public uint chain_near(SlotStateGpu* st)
{
    return word_step(uint(st.chain_step) | (uint(st.fade) << 8), false);
}
/// `chain_far` of the slot state at `st`, reading only its step and fade.
public uint chain_far(SlotStateGpu* st)
{
    return word_step(uint(st.chain_step) | (uint(st.fade) << 8), true);
}

/// The farther of the steps a copy shows, as `chain_near` describes.
public uint chain_far(SlotStateGpu st)
{
    return word_step(chain_word(st), true);
}

/// What the emissive entries of slot `slot` sample: the cooked row of the cut its PTLAS
/// instance holds of `mesh`, its record `inst`'s mesh at its nearer step, or with `gathered`
/// the list its traversal gathered for the BLAS built this frame. A skinned copy's skinning cut
/// names its row, and an edit's copies gather level 0, which cut 0 stands for. False when the
/// instance holds another step or model: a chain can name its own model, whose record past
/// step 0 shows other sections and materials.
public bool traced_row(SceneRoot* s, uint slot, InstanceGpu inst, MeshGpu* mesh, out uint row, out bool gathered)
{
    SlotStateGpu st = s.slot_state[slot];
    row = 0;
    gathered = false;
    if ((st.rt_flags & RT_WRITTEN) == 0 || ((st.rt_flags >> RT_STEP_SHIFT) & CHAIN_STEP_MASK) != chain_near(st)
        || st.rt_model != inst.model)
        return false;
    if (may2(MAY2_SKINNING) && (inst.flags & INSTANCE_SKINNED) != 0)
    {
        if (inst.pose_index >= s.skinned_capacity || mesh.skin == nullptr)
            return false;
        SkinStateGpu k = s.skin_state[inst.pose_index];
        if (st.rt_lod != RT_CUT_BUILT || k.blas == 0 || k.cut >= mesh.skin.cut_count)
            return false;
        row = mesh.skin.cut_row[k.cut];
        return true;
    }
    if (mesh.edit != nullptr)
    {
        row = mesh.rt_cuts[0].row;
        return mesh.rt_cut_count > 0;
    }
    if (st.rt_lod == RT_CUT_BUILT)
    {
        gathered = true;
        return true;
    }
    row = mesh.rt_cuts[st.rt_lod].row;
    return true;
}

/// The step slot copy `copy` draws and traces.
public uint copy_step(SceneRoot* s, uint copy)
{
    return word_step(slot_chain_word(s, copy_slot(copy)), (copy & COPY_FAR) != 0);
}

/// Whether slot copy `copy` is in a fade between two steps.
public bool copy_fading(SceneRoot* s, uint copy)
{
    return (slot_chain_word(s, copy_slot(copy)) >> 8) != 0;
}

// Turns copy record `inst` into its record at chain step `step`: past step 0 the chain's
// model with that model's own materials and every section shown, rigid unless `step_posed`.
void to_step(SceneRoot* s, inout InstanceGpu inst, uint step)
{
    if (step == 0)
        return;
    ModelGpu* model = s.models + inst.model;
    uint pose_group = inst.pose_group;
    uint variant = inst.variant & 0xff;
    to_model(inst, model.chain[step - 1]);
    // A posed chain's step with the model's parts keeps the copy's pose and its pose variant.
    if (step_posed(s, model, inst.model))
    {
        inst.pose_group = pose_group;
        inst.variant = variant;
    }
}

// Turns copy record `inst` into one of `model` at rest, with that model's own materials and every
// section shown.
void to_model(inout InstanceGpu inst, uint model)
{
    inst.model = model;
    inst.material_base = NO_MATERIAL_SET;
    inst.pose_group = 0;
    inst.variant = 0;
}

/// Has the copy in `slot` show another of the models its range was added with
/// (`SceneWriter::add_chosen_instances`) from this frame on, by its place `choice` among them, from
/// a kernel in scene compute. A copy that enters or moves far takes its new transform for
/// `previous` too (`GroupGpu`).
public void choose_model(SceneRoot* s, uint slot, uint choice)
{
    CopyGpu* c = s.copies + slot;
    PlacedGpu* p = s.placed + c.placed;
    uint count = (c.page_flags & COPY_CHOSEN) != 0 ? p.shared : 0;
    if (choice >= count)
    {
        // A slot that an unmount emptied has nothing to choose from.
        orr_assert(c.flags == 0, "slot %u has %u models to choose from, not number %u", slot, count, choice);
        return;
    }
    uint model = s.choices[p.model + choice];
    if (c.own == model)
        return;
    c.own = model;
    // The step it was at is one of the other model's chain.
    s.slot_state[slot].chain_step = uint8_t(0);
    s.slot_state[slot].fade = uint8_t(0);
}

/// Record `inst` of a copy at the chain step it traces as the record its slot's PTLAS instance
/// holds, by the slot's `rt_flags`: that of the model that stands in for it while RT_REFUSED.
public InstanceGpu held_record(SceneRoot* s, InstanceGpu inst, uint rt_flags)
{
    InstanceGpu r = inst;
    if (may2(MAY2_ELEMENTS) && (rt_flags & RT_REFUSED) != 0)
        to_model(r, s.models[inst.model].stand_in);
    return r;
}

/// Whether a copy of `model` at the chain step of model `step` takes its pose there: the chain
/// is CHAIN_POSED and the step's mesh has the same animated parts.
public bool step_posed(SceneRoot* s, ModelGpu* model, uint step)
{
    MeshGpu* own = s.meshes + model.mesh;
    MeshGpu* at = s.meshes + s.models[step].mesh;
    return (model.chain_flags & CHAIN_POSED) != 0 && at.animated_parts > 0 && at.part_count == own.part_count
        && at.first_animated == own.first_animated && at.animated_parts == own.animated_parts;
}

/// The part level word (`PART_LEVEL_MASK`) of a posed copy of `model` at chain step `near`, whose
/// mesh is `mesh`, at pixel measure `reach` (`copy_reach`): the coarsest level of the mesh whose
/// lost swing projects within `ModelGpu.motion_pixels`, blending toward what follows it from where
/// the level starts to where that does. Its last representation sways whole until it stands still.
/// Level 0 without part levels or a pixel chain.
public uint part_level(SceneRoot* s, ModelGpu* model, MeshGpu* mesh, uint near, float reach)
{
    if ((model.chain_flags & CHAIN_PIXELS) == 0 || mesh.motion_level_count == 0)
        return PART_LEVEL_TO_REST;
    float per_pixel = 1.0 / model.motion_pixels;
    uint last = mesh.motion_level_count - 1;
    uint level = 0;
    while (level < last && mesh.motion_levels[level + 1] * per_pixel <= reach)
        level++;
    // A step's first level starts where the step does.
    float start = mesh.motion_levels[level] * per_pixel;
    if (near > 0)
        start = max(start, model.chain_distance[near - 1]);
    float end = model.still_distance;
    uint follows = PART_LEVEL_TO_REST;
    if (level < last && mesh.motion_levels[level + 1] * per_pixel < end)
    {
        end = mesh.motion_levels[level + 1] * per_pixel;
        follows = 0;
    }
    uint steps = chain_last(model);
    if (near < steps && model.chain_distance[near] < end)
    {
        end = model.chain_distance[near];
        follows = step_posed(s, model, model.chain[near]) ? PART_LEVEL_TO_STEP : PART_LEVEL_TO_REST;
    }
    float blend = end > start ? saturate((reach - start) / (end - start)) : 1.0;
    if (near == steps && level == last)
        blend = 0.0;
    return level | follows | (uint(blend * 255.0 + 0.5) << PART_LEVEL_BLEND_SHIFT);
}

/// The part level word (`part_level`) a posed copy of `model` with slot state `st`, as the
/// animation pass finds it, takes this frame at chain step `near`, whose mesh is `mesh`, at pixel
/// measure `reach`: the one it holds where it was posed at that step and keeps its level
/// (`copy_unseen`).
public uint frame_part_level(SceneRoot* s, ModelGpu* model, MeshGpu* mesh, SlotStateGpu st, uint near, float reach)
{
    if ((st.rt_flags & RT_ANIMATED) != 0 && chain_near(st) == near && copy_unseen(st, model))
        return held_part_level(st);
    return part_level(s, model, mesh, near, reach);
}

/// The part level word (`part_level`) that the copy of slot state `st` holds; 0 while it takes no
/// pose.
public uint held_part_level(SlotStateGpu st)
{
    return st.rt_flags >> RT_LEVEL_SHIFT;
}

/// The first `MeshGpu.part_groups` entry of the part level a posed copy with part level word
/// `part_level` and sections `hidden` hidden takes at cached cut `cut`, and their count; none
/// (`groups` 0) where it takes one instance per animated part: an edit's gathered cut, a mesh or
/// cut without part groups, and a copy hiding an animated section, which only the parts' own BLAS
/// can hide.
public uint part_groups(MeshGpu* mesh, uint part_level, uint cut, uint hidden, out uint groups)
{
    groups = 0;
    if (cut >= mesh.rt_cut_count || mesh.part_groups == nullptr || mesh.rt_cuts[cut].groups == nullptr
        || (mesh.animated_sections & hidden) != 0)
        return 0;
    uint level = min(part_level & PART_LEVEL_MASK, mesh.motion_level_count - 1);
    uint first = mesh.level_groups[level];
    groups = mesh.level_groups[level + 1] - first;
    return first;
}

/// The element instances a run holds at cut `cut`, ahead of its part instances: one per element
/// of `mesh` where the cut places them, a discrete level before they merge into its clusters
/// (`MeshGpu.element_levels`), or on an edit that chose only some its gathered cut, past its one
/// cached cut, which holds them all (`EditGpu`), the chosen ones' instances null; else none. No
/// cut holds the elements at rest, so a copy whose cut places them traces them from a run
/// whether it is posed or not.
public uint run_elements(MeshGpu* mesh, uint cut)
{
    if (!may2(MAY2_ELEMENTS))
        return 0;
    EditGpu* edit = mesh.edit;
    bool placed = edit != nullptr ? cut >= mesh.rt_cut_count && edit.chosen_count < mesh.element_count : cut < mesh.element_levels;
    return placed ? mesh.element_count : 0;
}

/// Element `e` of the copy's mesh `own`, as SceneRoot.elements holds it.
public ElementGpu mesh_element(SceneRoot* s, MeshGpu* own, uint e)
{
    return element_row(s, own, e, false);
}

/// Element `e` of the copy's mesh `own` as it stood this frame or, with `previous`, before this
/// frame's kernels: an edit's kernels move the elements it chose, whose rows are its own and
/// whose rows as they stood follow them; every other element's row is its source's.
public ElementGpu element_row(SceneRoot* s, MeshGpu* own, uint e, bool previous)
{
    EditGpu* edit = own.edit;
    if (edit != nullptr)
    {
        uint c = edit.chosen[e];
        if (c != NO_ELEMENT)
            return s.elements[edit.rows + c + (previous ? edit.chosen_count : 0)];
    }
    return s.elements[own.elements + e];
}

/// The element whose placed clusters hold cluster id `cluster` of a copy of edit mesh `mesh`, which
/// has elements; NO_ELEMENT for a cluster of its own.
public uint placed_element(MeshGpu* mesh, uint cluster)
{
    EditGpu* e = mesh.edit;
    uint i = cluster - e.placed_base;
    return i < e.placed_count ? e.placed_elements[i] : NO_ELEMENT;
}

/// The level of its shape mesh `shape` that element `e` of mesh `own` places for a copy at cut
/// `cut` of `own`: the coarsest whose error, grown by the element's scale, is within the cut's; on
/// an edit, whose copies place its elements at one level, the finest.
public uint element_level(MeshGpu* own, MeshGpu* shape, uint cut, ElementGpu e)
{
    if (cut >= own.level_count || own.edit != nullptr)
        return 0;
    float error = own.levels[cut].error;
    uint level = 0;
    for (uint j = 1; j < shape.level_count; j++)
    {
        if (shape.levels[j].error * e.scale <= error)
            level = j;
    }
    return level;
}

/// The mesh holding the clusters a copy's element places, and which of the copy's sections its
/// sections show (`cluster_mesh`).
public struct ClusterMesh
{
    MeshGpu* mesh;          ///< the mesh holding the clusters
    uint* sections;         ///< per section of `mesh`, the copy's model's section it shows; null where `mesh` is the model's own

    /// The section of the copy's model that section `section` of `mesh` shows.
    uint section(uint section)
    {
        return sections != nullptr ? sections[section] : section;
    }
}

/// The mesh holding a cluster of a copy of `model` that element `element` of its mesh places: the
/// element's shape mesh, whose sections show those `MeshGpu.shape_sections` names, or for
/// NO_ELEMENT the model's own mesh. Every decode of a cluster a raster or a ray met takes its mesh
/// from here, as a shape mesh's clusters are in no copy's own mesh.
public ClusterMesh cluster_mesh(SceneRoot* s, ModelGpu* model, uint element)
{
    ClusterMesh c = { s.meshes + model.mesh, nullptr };
    if (may2(MAY2_ELEMENTS) && element != NO_ELEMENT)
    {
        ElementGpu e = mesh_element(s, c.mesh, element);
        c.sections = c.mesh.shape_sections + e.sections;
        c.mesh = s.meshes + e.mesh;
    }
    return c;
}

/// The elements a run record with `flags` holds after its body, as it was last written
/// (`RUN_ELEMENTS`): a write the PTLAS kernel could not make leaves the run as it was.
public uint held_elements(MeshGpu* mesh, uint flags)
{
    return may2(MAY2_ELEMENTS) && (flags & RUN_ELEMENTS) != 0 ? mesh.element_count : 0;
}

/// The instances a copy's run holds past its body at cut `cut`: its elements (`run_elements`),
/// then where it is `posed` and the cut has animated part clusters one per part group of its
/// part level (`part_level`), else `MeshGpu.run_parts`.
public uint run_size(MeshGpu* mesh, uint part_level, uint cut, uint hidden, bool posed)
{
    uint groups;
    part_groups(mesh, part_level, cut, hidden, groups);
    uint parts = groups != 0 ? groups : mesh.run_parts;
    bool parted = cut >= mesh.rt_cut_count || mesh.rt_cuts[cut].parts != nullptr;
    return run_elements(mesh, cut) + (posed && parted ? parts : 0);
}

/// The position in the near run of slot state `st` of the instance tracing animated part `part`
/// (among the mesh's animated parts) of a posed copy with sections `hidden` hidden.
public uint run_position(SceneRoot* s, MeshGpu* mesh, SlotStateGpu st, uint part, uint hidden)
{
    HeldRun r = held_run(s, st, RUN_NEAR);
    uint elements = run_body(r) + held_elements(mesh, r.flags);
    uint groups;
    uint part_level = held_part_level(st);
    part_groups(mesh, part_level, st.rt_lod, hidden, groups);
    if (groups == 0 || elements + groups != r.count)
        return elements + part;
    uint level = min(part_level & PART_LEVEL_MASK, mesh.motion_level_count - 1);
    uint levels = mesh.motion_level_count;
    return elements + mesh.level_groups[levels + 1 + level * mesh.animated_parts + part];
}

/// Copy record `inst` as its record at chain step `step`: past step 0 the chain's model with that
/// model's own materials and every section shown, rigid unless `step_posed`.
public InstanceGpu step_record(SceneRoot* s, InstanceGpu inst, uint step)
{
    InstanceGpu r = inst;
    to_step(s, r, step);
    return r;
}

/// The chain step rays trace of a copy of `model` that draws step `step`: the same, or the one
/// the model's chain gives rays there.
public uint traced_step(SceneRoot* s, uint model, uint step)
{
    return step ^ ((s.models[model].chain_traced >> (2 * step)) & CHAIN_STEP_MASK);
}

/// The record rays trace of a copy with record `inst` that draws chain step `step`. A step
/// traced where another is drawn traces rigid, as the steps past the model itself do.
public InstanceGpu traced_step_record(SceneRoot* s, InstanceGpu inst, uint step)
{
    uint traced = traced_step(s, inst.model, step);
    InstanceGpu r = inst;
    to_step(s, r, traced);
    if (traced != step)
        r.pose_group = 0;
    return r;
}

/// The record rays trace of slot copy `copy`: what its PTLAS instance holds, and so what a hit on
/// it, its hit records and its emissive entries name.
public InstanceGpu traced_record(SceneRoot* s, uint copy)
{
    uint slot = copy_slot(copy);
    InstanceGpu inst = traced_step_record(s, slot_record(s, slot), copy_step(s, copy));
    // A fading copy's farther step is on its far run.
    if (!may2(MAY2_ELEMENTS) || (copy & COPY_FAR) != 0)
        return inst;
    return held_record(s, inst, s.slot_state[slot].rt_flags);
}

/// The record slot copy `copy` draws and traces.
public InstanceGpu copy_record(SceneRoot* s, uint copy)
{
    InstanceGpu inst = slot_record(s, copy_slot(copy));
    to_step(s, inst, copy_step(s, copy));
    return inst;
}

/// Whether the raster takes some cluster of slot `slot`'s copy, of record `inst`: dielectric and
/// presence clusters raster into the layer tiles wherever camera rays may meet them.
public bool copy_rastered(SceneRoot* s, uint slot, InstanceGpu inst)
{
    if (inst.flags == 0 || (s.slot_state[slot].rt_flags & RT_STOOD_IN) != 0)
        return false;
    MeshGpu* mesh = s.meshes + s.models[inst.model].mesh;
    return (mesh_has_layers(mesh) && layer_traced(inst.flags)) || (mesh_has_opaque(mesh) && opaque_rastered(inst.flags));
}

/// How much of chain step `step` a copy shows: 1 at its step outside a fade; while fading,
/// its share of the fade, `fade / CHAIN_FADE_FRAMES` for the step it fades to.
public float step_presence(SlotStateGpu st, uint step)
{
    uint w = chain_word(st);
    float share = float(st.fade) / float(CHAIN_FADE_FRAMES);
    if (st.fade == 0)
        return step == word_to(w) ? 1.0 : 0.0;
    return step == word_to(w) ? share : step == word_from(w) ? 1.0 - share : 0.0;
}

/// Whether slot copy `copy` is present for the uniform draw `u`: always outside a fade; while
/// fading, the step it fades to below its share and the step it fades from above it, so one
/// draw shared by both steps sees exactly one.
public bool copy_present(SceneRoot* s, uint copy, float u)
{
    uint w = slot_chain_word(s, copy_slot(copy));
    uint fade = w >> 8;
    if (fade == 0)
        return true;
    bool to = word_step(w, (copy & COPY_FAR) != 0) == word_to(w);
    return to == (u < float(fade) / float(CHAIN_FADE_FRAMES));
}

/// Where page `page` of `mesh` is resident, or 0.
public uint64_t mesh_page(SceneRoot* s, MeshGpu* mesh, uint page)
{
    return s.mesh_pages[mesh.pages + page];
}

/// Where node page `page` of `mesh` is resident, or 0.
public uint64_t mesh_node_page(SceneRoot* s, MeshGpu* mesh, uint page)
{
    return s.mesh_pages[mesh.node_pages + page];
}

/// The cluster id of the first cluster of page `page` of `mesh`, which is resident.
public uint mesh_page_base(SceneRoot* s, MeshGpu* mesh, uint page)
{
    return s.mesh_page_bases[mesh.pages + page];
}

/// The page of `mesh` holding mesh cluster `cluster`.
public uint cluster_page(MeshGpu* mesh, uint cluster)
{
    uint lo = 0;
    uint hi = mesh.page_count;
    while (hi - lo > 1)
    {
        uint mid = (lo + hi) / 2;
        if (mesh.page_clusters[mid] <= cluster)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

/// The cluster id of mesh cluster `cluster` of `mesh`, whose page is resident. A mounted mesh's
/// pinned pages take one run of ids from page 0's; an edit's own pages take ids of the edit's.
public uint mesh_cluster_id(SceneRoot* s, MeshGpu* mesh, uint cluster)
{
    if (mesh.edit == nullptr && cluster < mesh.page_clusters[mesh.pinned_pages])
        return mesh_page_base(s, mesh, 0) + cluster;
    uint page = cluster_page(mesh, cluster);
    return mesh_page_base(s, mesh, page) + cluster - mesh.page_clusters[page];
}

// Entry `index` of the transforms in `transforms` as a row-major [L | t] relative to the group's
// anchor. A page's exact table follows its records.
float3x4 stored_entry(GroupGpu* group, uint8_t* transforms, uint index)
{
    if (group.format == GROUP_QUANTIZED_PAGE)
    {
        InstanceRecord* records = (InstanceRecord*)transforms;
        ExactRow* table = (ExactRow*)(records + group.count);
        return decode_record(group.origin, group.step, group.log2_scale_min, group.log2_scale_step, table, records[index]);
    }
    return ((float3x4*)transforms)[index];
}

/// The palette group that `group` hangs from (`GroupGpu.frame`); `group` itself where it hangs from
/// none.
public GroupGpu* group_palette(GroupGpu* group)
{
    return (GroupGpu*)((uint64_t)group + (uint64_t)group.frame);
}

/// Entry `index` of the group's transforms of `frame` (FRAME_*), as `stored_entry`, posed by the
/// joint it hangs from. A joint without a pose hides it, as an all-zero entry does.
public float3x4 group_entry(GroupGpu* group, uint frame, uint index)
{
    float3x4 m = stored_entry(group, frame_transforms(group, frame), index);
    if (!may2(MAY2_SKINNING) || group.frame == 0 || palette_unset(m))
        return m;
    GroupGpu* palette = group_palette(group);
    uint8_t* joints = frame_transforms(palette, frame);
    float3x4 zero = float3x4(float4(0.0), float4(0.0), float4(0.0));
    if (joints == nullptr || group.frame_index >= palette.count)
        return zero;
    float3x4 joint = ((float3x4*)joints)[group.frame_index];
    if (palette_unset(joint))
        return zero;
    // The joint poses the palette's space, of which the group's anchor is a point.
    float3 o = group.frame_origin;
    float3 moved = mul(affine_linear(joint), o) + affine_translation(joint) - o;
    return affine_mul(affine(affine_linear(joint), moved), m);
}

/// This frame's transform `index` of group `group`, as `group_entry` gives it.
public float3x4 group_transform(GroupGpu* group, uint index)
{
    return group_entry(group, FRAME_NOW, index);
}

/// Last frame's transform `index` of group `group`, as `group_entry` gives it.
public float3x4 previous_group_transform(GroupGpu* group, uint index)
{
    return group_entry(group, FRAME_LAST, index);
}

/// An order-free hash of a set of mesh clusters: the sum of two hashes of each.
public uint2 cluster_hash(uint mesh_cluster)
{
    uint a = mesh_cluster * 0x9e3779b1u + 0x7f4a7c15u;
    a ^= a >> 16;
    a *= 0x85ebca6bu;
    a ^= a >> 13;
    a *= 0xc2b2ae35u;
    a ^= a >> 16;
    uint b = (mesh_cluster ^ 0x5bd1e995u) * 0x27d4eb2fu;
    b ^= b >> 15;
    b *= 0x165667b1u;
    b ^= b >> 13;
    return uint2(a, b);
}

/// The translation from `eye` to the point at `cell` + `offset`, exact in its cell part for
/// every cell delta below $2^{24 - \mathit{cell\_log2}}$ cells.
public float3 view_relative(int3 cell, float3 offset, int3 eye_cell, float3 eye_offset, uint cell_log2)
{
    return float3((cell - eye_cell) << cell_log2) + (offset - eye_offset);
}

/// Where the anchor of `g` lies in the render space of `s`.
public float3 anchor_in_render_space(SceneRoot* s, GroupGpu* g)
{
    return view_relative(g.anchor_cell, g.anchor_offset, s.origin_cell.xyz, float3(0.0), uint(s.origin_cell.w));
}
