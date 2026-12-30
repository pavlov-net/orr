//! A PTLAS's stand-in that is updated in place (`entries.slang`), on backends whose builds take their
//! instance count from the GPU.
//!
//! It has two structures. A frame updates the one traces take and builds the other from nothing,
//! unless the GPU finds that the entries have to be given out anew: then the other is built from
//! them, and traces take it. A frame the CPU asks to build in does only that. From a report some
//! frames later the CPU learns what the GPU decided and how many instances there was no room for.
//!
//! Structures take memory by the entries they have room for, and few of a large scene's instances may
//! have a BLAS. So a large PTLAS starts with room for all of them in one structure, built every
//! frame, until the reports tell how many it needs. It is given other room when that changes much.

use std::mem::offset_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use orr_shaders::bytemuck::Zeroable;

use super::{
    BlasBuild, Geometry, Kept, Kernel, LAYOUT, MAX_INSTANCES, Recorder, Structure, TABLES,
    TlasBuild, Triangles, WIDE_ALIGN, allocate, entries, pointer, ptlas_kernels, work_memory,
};
use crate::backend::Allocation;
use crate::shaders::clusters::entries::Counters;
use crate::shaders::rtas::{PTLAS_TRANSLATE, PTLAS_UPDATE, PTLAS_WRITE};
use crate::{ClassicKind, Error, GpuAddress, GpuPtr, Hazards, MemoryKind, RtasFlags, Stages};

/// Entries that a PTLAS always has room for in both structures, if it can need them.
const LEAST_ROOM: u32 = 1 << 18;
/// Frames whose reports tell how many entries a PTLAS needs.
const WATCHED: u32 = 64;
/// Frames whose instances may not have come to more before a PTLAS gives up the room it has for all.
const STEADY: u32 = 4;
/// Reports kept, more than frames can be in flight.
const REPORTS: u32 = 8;
/// Frames between two builds at most: updates that only move instances slow rays down too.
const MOST_UPDATES: u32 = 64;
/// A build is due once one instance in this many and this many more have taken a spare entry, or this
/// many are far from any place built for them.
const TURNOVER: u32 = 32;
const TURNOVER_MORE: u32 = 64;
const MOST_FAR: u32 = 8;
/// log2 of the instances per spare entry at first, and at least and at most. Spare entries slow rays
/// down, needed or not, and a build that lacks them costs more. So there are twice as many after one
/// that ran short before SHORT frames, and half as many after one that lasted.
const FIRST_SHARE: u32 = 5;
const SHARES_LOG2: [u32; 2] = [2, 6];
const SHORT: u32 = 32;
/// The instances that the cells in use are to hold on average.
const FULL_CELL: f32 = 90.0;
/// log2 of a cell's edge in meters at first, and at least and at most.
const FIRST_CELL: i32 = 4;
const CELLS_LOG2: [i32; 2] = [-6, 16];

/// Bytes that `entries.slang` keeps of an entry, and beside the entries.
const ENTRY_BYTES: u64 = 20;
const FIXED_BYTES: u64 =
    entries::COUNTERS_BYTES as u64 + entries::CELL_BYTES as u64 * (entries::CELLS as u64 + 1);
const _: () = assert!(size_of::<Counters>() <= entries::COUNTERS_BYTES as usize);

/// Where a frame's report is.
fn slot(frame: u32) -> usize {
    (frame % REPORTS) as usize
}

/// The memory a room takes.
struct Room {
    entries: u32,
    memory: Allocation<u8>,
    scratch: Allocation<u8>,
    structures: [Option<Arc<Structure>>; 2],
}

impl Room {
    fn both(&self) -> bool {
        self.structures[1].is_some()
    }
}

pub(super) struct Updated {
    instances: u32,
    room: Option<Room>,
    reports: Option<Allocation<Counters>>,
    /// A BLAS of one triangle, for the entries without an instance. Each PTLAS has its own: the build
    /// of one shared could run after lists of other threads that need it.
    nothing: Option<Arc<Structure>>,
    /// The number of the next frame.
    frame: u32,
    /// The structure traces take, as far as the CPU knows, and the first frame whose report counts
    /// from its build.
    current: usize,
    since: u32,
    /// The most instances with a BLAS that reports tell of from the frame `watched` on.
    most: u32,
    watched: u32,
    /// The frames in a row, while there is one structure, whose reports tell of no more such instances
    /// than the one before, but for an eighth.
    steady: u32,
    cell_log2: i32,
    share_log2: u32,
    /// The list that brings it up to the last frame ended without running.
    lost: Arc<AtomicBool>,
}

impl Updated {
    pub(super) fn new(instances: u32) -> Self {
        Self {
            instances,
            room: None,
            reports: None,
            nothing: None,
            // A report of 0s is of no frame.
            frame: 1,
            current: 0,
            since: 1,
            most: 0,
            watched: 1,
            steady: 0,
            cell_log2: FIRST_CELL,
            share_log2: FIRST_SHARE,
            lost: Arc::default(),
        }
    }

    /// The report of the last frame that has surely run: one after it has too.
    fn report(&self) -> Option<Counters> {
        let reports = self.reports.as_ref()?.mapped_ptr().unwrap();
        // SAFETY: the mapping holds REPORTS reports, which the GPU only copies to.
        let read = |frame: u32| unsafe { reports.add(slot(frame)).read_volatile() };
        let ran = |frame: u32| read(frame).frame == frame;
        let first = self.since.max(self.frame.saturating_sub(REPORTS));
        let frame = (first..self.frame).rev().find(|&f| ran(f) && ran(f + 1));
        frame.map(read)
    }

    /// Takes in what `r` says of the entries given out last; returns whether a build is due.
    fn follow(&mut self, r: &Counters) -> bool {
        let live = r.live + r.lost;
        let both = self.room.as_ref().is_some_and(Room::both);
        if !both {
            // The first frames of a scene can hold many more than those after them, and the very
            // first of them many fewer.
            self.steady = if live > self.most + self.most / 8 {
                0
            } else {
                self.steady + 1
            };
            self.most = live;
            return true;
        }
        self.most = self.most.max(live);
        let lasted = self.frame - self.since;
        if r.current as usize != self.current {
            // The frames since have built it again, so what they report is of no use.
            self.current = r.current as usize;
            self.since = self.frame;
            if lasted < SHORT {
                self.share_log2 = (self.share_log2 - 1).max(SHARES_LOG2[0]);
            }
            return false;
        }
        if lasted > MOST_UPDATES {
            self.share_log2 = (self.share_log2 + 1).min(SHARES_LOG2[1]);
            return true;
        }
        r.took > r.live / TURNOVER + TURNOVER_MORE || r.far + r.apart > MOST_FAR
    }

    /// The room to have from now on, where that isn't what there is: its entries, and whether both
    /// structures have it.
    fn next_room(&mut self, r: Option<&Counters>) -> Option<(u32, bool)> {
        let all = self.instances.max(1);
        // Room for the spare entries and for instances to come.
        let around = |n: u32| (n + n / 2).saturating_add(4096).min(MAX_INSTANCES);
        let Some(room) = &self.room else {
            let both = around(all) <= LEAST_ROOM;
            return Some((if both { around(all) } else { all }, both));
        };
        let r = r?;
        let wanted = (around(self.most).max(LEAST_ROOM)).min(around(all));
        let watched = self.frame - self.watched > WATCHED;
        if watched {
            (self.most, self.watched) = (r.live, self.frame);
        }
        let both = room.both();
        if both && r.lost != 0 && room.entries < all {
            return Some((all, false));
        }
        let changes = if both {
            wanted > room.entries / 4 * 5 || (watched && wanted < room.entries / 2)
        } else {
            watched || (self.steady > STEADY && wanted <= all / 4)
        };
        changes.then_some((wanted, true))
    }

    /// Fits the cells of the next build to what the last one put in them.
    fn fit_cell(&mut self, r: &Counters) {
        if r.cells != 0 {
            // Instances mostly lie on a surface.
            let step = (FULL_CELL * r.cells as f32 / r.live.max(1) as f32).log2() / 2.0;
            self.cell_log2 =
                (self.cell_log2 + step.round() as i32).clamp(CELLS_LOG2[0], CELLS_LOG2[1]);
        }
    }
}

impl Recorder<'_, '_> {
    /// Room for `count` entries, with one structure or `both`.
    fn room(&mut self, instances: u32, count: u32, both: bool) -> Result<Room, Error> {
        let (n, m) = (u64::from(instances), u64::from(count));
        let build = TlasBuild::Updatable(GpuPtr::NULL);
        let bytes = (LAYOUT.instance + LAYOUT.entry + ENTRY_BYTES) * m + FIXED_BYTES + 4 * n;
        let scratch = self.shared.tlas_sizes(count, build).scratch + u64::from(WIDE_ALIGN);
        let kind = MemoryKind::DeviceLocal;
        Ok(Room {
            entries: count,
            memory: allocate(&self.shared, kind, bytes, "PTLAS entries")?,
            scratch: allocate(&self.shared, kind, scratch, "PTLAS scratch")?,
            structures: [
                Some(self.tlas(count, build)?),
                both.then(|| self.tlas(count, build)).transpose()?,
            ],
        })
    }

    /// Applies the commands to the PTLAS of `state` and brings its TLAS up to date, from nothing
    /// where the PTLAS is made `anew`.
    pub(super) fn update_tlas(
        &mut self,
        u: &mut Updated,
        state: &ptlas_kernels::Root,
        anew: bool,
    ) -> Result<(), Error> {
        let report = u.report();
        let lost = u.lost.swap(false, Ordering::Relaxed);
        self.list.when_lost(&u.lost);
        if lost {
            // The builds recorded last never ran.
            u.nothing = None;
        }
        let mut forced = anew || lost;
        if let Some(r) = &report {
            forced |= u.follow(r);
        }
        if let Some((count, both)) = u.next_room(report.as_ref()) {
            u.room = Some(self.room(u.instances, count, both)?);
            (u.since, u.watched, u.current) = (u.frame, u.frame, 1);
            (u.most, u.steady) = (0, 0);
            forced = true;
        }
        let Some(room) = &u.room else {
            unreachable!("made above")
        };
        let both = room.both();
        forced |= !both;
        let target = if both { 1 - u.current } else { 0 };
        let structures = room.structures.each_ref().map(Option::as_ref);
        let ids = structures.map(|s| s.map_or(0, |s| s.accel.id()));
        let [to, from] = [target, 1 - target].map(|i| structures[i].map(Arc::clone));
        let scratch = room.scratch.gpu().address().0;
        let scratch = GpuAddress(scratch.next_multiple_of(u64::from(WIDE_ALIGN)));
        let (count, records) = (room.entries, room.memory.gpu().address().0);
        if forced && both {
            if let Some(r) = &report {
                u.fit_cell(r);
            }
            (u.current, u.since) = (target, u.frame);
        }

        let nothing = match &u.nothing {
            Some(n) => n,
            None => u.nothing.insert(self.nothing()?),
        };
        let nothing = nothing.accel.id();
        let table = records + LAYOUT.instance * u64::from(count);
        let counters = table + LAYOUT.entry * u64::from(count);
        let mut root = entries::Root {
            commands: state.commands,
            count: state.count,
            translations: state.translations,
            kept: state.kept,
            header: state.header,
            records,
            table: pointer(table),
            counters: pointer(counters),
            nothing,
            structure: ids[target],
            other: ids[1 - target],
            instances: state.instances,
            partitions: state.partitions,
            room: count,
            op: 0,
            target: target as u32,
            forced: forced.into(),
            whole: TABLES.into(),
            frame: u.frame,
            cell: (u.cell_log2 as f32).exp2(),
            share: if both { 1 << u.share_log2 } else { 0 },
        };
        let at = |offset: usize| pointer::<u32>(counters + offset as u64);
        let place = at(offset_of!(Counters, place_grid));
        let cells = at(offset_of!(Counters, cells_grid));
        let instances = at(offset_of!(Counters, instances_grid));

        let mut state = *state;
        self.dispatch(Kernel::Begin, &root, [1, 1, 1]);
        for op in [PTLAS_TRANSLATE, PTLAS_WRITE, PTLAS_UPDATE] {
            let args = self.apply(&mut state, op);
            self.compute_after(Stages::COMPUTE);
            if !forced && op != PTLAS_TRANSLATE {
                root.op = op;
                self.dispatch_at(Kernel::Settle, &root, args);
                self.compute_after(Stages::COMPUTE);
            }
        }
        if !forced {
            self.dispatch_at(Kernel::PlaceEntries, &root, place);
            self.compute_after(Stages::COMPUTE);
        }
        self.dispatch(Kernel::Decide, &root, [1, 1, 1]);
        for (kernel, args) in [
            (Kernel::EmptyCells, cells),
            (Kernel::Enter, instances),
            (Kernel::Spare, cells),
        ] {
            self.compute_after(Stages::COMPUTE);
            self.dispatch_at(kernel, &root, args);
        }
        self.compute_after(Stages::COMPUTE);
        self.dispatch(Kernel::Finish, &root, [1, 1, 1]);
        self.compute_after(Stages::COMPUTE);
        self.dispatch_at(Kernel::PlaceEntries, &root, place);

        let reports = match &u.reports {
            Some(r) => r,
            None => {
                let (kind, n) = (MemoryKind::Readback, REPORTS.into());
                let mut m = allocate(&self.shared, kind, n, "PTLAS reports")?;
                m.as_mut_slice().unwrap().fill(Counters::zeroed());
                u.reports.insert(m)
            }
        };
        let to_build = Stages::TRANSFER | Stages::AS_BUILD;
        self.list
            .barrier(Stages::COMPUTE, to_build, Hazards::DRAW_ARGUMENTS);
        self.list.copy(
            reports.gpu().offset(slot(u.frame) as u64).cast(),
            pointer(counters),
            size_of::<Counters>() as u64,
        );
        self.list
            .barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
        let built = |i: usize| at(offset_of!(Counters, built) + 4 * i);
        let mut build = |s: Option<Arc<Structure>>, i, kind: fn(GpuPtr<u32>) -> TlasBuild| {
            let s = s.expect("a structure to build");
            self.list.build_tlas(
                &s.accel,
                GpuAddress(records),
                count,
                kind(built(i)),
                scratch,
            );
            self.list
                .barrier(Stages::AS_BUILD, Stages::AS_BUILD, Hazards::empty());
        };
        if !forced {
            build(from, 1 - target, TlasBuild::Update);
        }
        build(to, target, TlasBuild::Updatable);
        u.frame += 1;
        Ok(())
    }

    /// A BLAS of one triangle.
    fn nothing(&mut self) -> Result<Arc<Structure>, Error> {
        let corners = self.upload(&[[0.0_f32; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])?;
        let data = self.upload(&[0_u32; LAYOUT.triangle_words as usize])?;
        let geometries = [Geometry {
            index: 0,
            opaque: true,
            first: 0,
            triangles: 1,
            data_words: LAYOUT.triangle_words,
        }];
        let sizes = self.shared.blas_sizes(&geometries, RtasFlags::empty());
        let kind = MemoryKind::DeviceLocal;
        let name = "empty BLAS";
        let memory = Arc::new(allocate(&self.shared, kind, sizes.result_max, name)?);
        let size = sizes.result_max;
        let place = (memory, 0..size);
        let s = self.structure(ClassicKind::Blas, size, place, name, Kept::Stays)?;
        let scratch = work_memory(&mut self.memory, sizes.scratch)?;
        let build = BlasBuild {
            flags: RtasFlags::empty(),
            dst: &s.accel,
            geometries: &geometries,
            triangles: Triangles {
                corners: corners.address().0,
                data: data.address().0,
            },
            scratch: GpuAddress(scratch),
        };
        self.list.build_blas(&[build]);
        self.list
            .barrier(Stages::AS_BUILD, Stages::AS_BUILD, Hazards::empty());
        Ok(s)
    }
}
