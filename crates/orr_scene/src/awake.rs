//! How many of a scene's blocks of instance slots the tables of its awake blocks have room for
//! (`SceneRoot.blocks`).
//!
//! Blocks wake for two reasons. The CPU writes copies that no page's aggregate stands in for: it
//! knows of those before the frame, and gives them room. Pages whose copies come in for their
//! aggregate wake theirs on the GPU, which lets them take what the frame opens and leaves the
//! others' aggregates standing until the CPU has read what they asked for. So the CPU knows the
//! most blocks that can be awake in a frame, and the blocks awake already always keep their room.
//!
//! The lone slots of sleeping blocks take a block's room per 64 of them, so a block takes no more
//! room asleep than awake. One whose block wakes keeps its place for the frame ([`most_room`]).

use std::collections::VecDeque;

use crate::shaders::tables::SLOT_BLOCK;
use crate::table::with_quarter;
use crate::{Error, InstanceRange, Result};

/// The room a scene's tables hold at least, where it has as many blocks: every block of the slots
/// its slot tables double to.
const FIRST_ROOM: u32 = most_room(1 << 16);

/// Frames that wanted less before the tables, or the PTLAS, give memory back.
pub(crate) const GIVE_BACK_FRAMES: u32 = 120;

/// The most blocks' room that `slots` slots take: every block awake, and the places of lone slots
/// whose blocks all woke this frame.
pub(crate) const fn most_room(slots: u32) -> u32 {
    let blocks = slots.div_ceil(SLOT_BLOCK);
    blocks + blocks.div_ceil(SLOT_BLOCK)
}

/// Blocks that hold a slot of `range`.
pub(crate) fn blocks_of(range: InstanceRange) -> u32 {
    if range.count == 0 {
        return 0;
    }
    (range.first + range.count).div_ceil(SLOT_BLOCK) - range.first / SLOT_BLOCK
}

/// What may be awake in a frame that no figures have been read of.
struct Pending {
    frame: u64,
    /// The blocks its writes may wake.
    woken: u32,
    /// The blocks that pages whose records have landed may wake as it writes their copies.
    landed: u32,
    /// The blocks awake up to which it lets pages wake theirs.
    open: u32,
    /// The most that the slot tables' blocks take ([`most_room`]).
    total: u32,
}

/// What a completed frame's kernels counted of the blocks.
#[derive(Clone, Copy)]
pub(crate) struct Woken {
    /// The blocks awake.
    pub(crate) awake: u32,
    /// Those that would have been with room for all.
    pub(crate) asked: u32,
    /// One past the highest block awake, or with a lone slot.
    pub(crate) end: u32,
}

pub(crate) struct Awake {
    /// The blocks the frames want room for.
    wanted: u32,
    /// The blocks awake in the last frame whose figures were read.
    awake: u32,
    /// That frame, and one past the highest block it walked.
    read: (u64, u32),
    /// The last frame whose removed copies gave their slots back.
    freed: u64,
    /// The frames since, oldest first.
    pending: VecDeque<Pending>,
    /// The frame of the last write and the last block it woke.
    last: Option<(u64, u32)>,
    /// The most blocks a frame of the current window asked for, and the frames it has seen.
    peak: u32,
    frames: u32,
    /// The frame from which room that found no memory may be asked for again.
    pub(crate) retry: u64,
}

impl Awake {
    pub(crate) fn new() -> Self {
        Self {
            wanted: FIRST_ROOM,
            awake: 0,
            read: (0, 0),
            freed: 0,
            pending: VecDeque::new(),
            last: None,
            peak: 0,
            frames: 0,
            retry: 0,
        }
    }

    fn frame(&mut self, frame: u64) -> &mut Pending {
        if self.pending.back().is_none_or(|p| p.frame != frame) {
            self.pending.push_back(Pending {
                frame,
                woken: 0,
                landed: 0,
                open: 0,
                total: u32::MAX,
            });
        }
        self.pending.back_mut().expect("pushed above")
    }

    /// `frame` writes copies to `range` that wake their blocks.
    pub(crate) fn wake(&mut self, frame: u64, range: InstanceRange) {
        if range.count == 0 {
            return;
        }
        self.frame(frame).woken += self.blocks(frame, range);
        self.last = Some((frame, (range.first + range.count - 1) / SLOT_BLOCK));
    }

    /// The blocks that copies `frame` writes to `range` wake, past the one its last write woke.
    pub(crate) fn blocks(&self, frame: u64, range: InstanceRange) -> u32 {
        let again = self.last == Some((frame, range.first / SLOT_BLOCK));
        blocks_of(range).saturating_sub(u32::from(again))
    }

    /// `frame` writes the copies of a page whose records have landed, which wake `blocks` blocks at
    /// most.
    pub(crate) fn land(&mut self, frame: u64, blocks: u32) {
        self.frame(frame).landed += blocks;
    }

    /// The slot tables grow past those whose blocks take `total` at most, all that the writes so far
    /// can have woken.
    pub(crate) fn grow(&mut self, total: u32) {
        let over = self.most().saturating_sub(total);
        if let Some(p) = self.pending.back_mut() {
            p.woken = p.woken.saturating_sub(over);
        }
    }

    /// `frame` was never submitted. Its writes stay for the next, which lands its pages again.
    pub(crate) fn lost(&mut self, frame: u64) {
        let p = self.frame(frame);
        (p.landed, p.open, p.total) = (0, 0, u32::MAX);
    }

    /// The most blocks that can be awake after the frames recorded and the writes made so far.
    pub(crate) fn most(&self) -> u32 {
        self.pending.iter().fold(self.awake, |n, p| {
            let written = p.woken.saturating_add(p.landed);
            n.max(p.open).saturating_add(written).min(p.total)
        })
    }

    /// Whether tables that hold `held` blocks, where the scene's take `total` at most, have room for
    /// every block that can be awake once writes wake `more`.
    pub(crate) fn fits(&self, held: u32, total: u32, more: u32) -> bool {
        self.most().saturating_add(more).min(total) <= held
    }

    /// Has `make` give tables that hold `held` blocks the room they should have where the scene's
    /// take `total` at most and writes are to wake `more`, if that differs. Without the device
    /// memory it asks for no more than the blocks that can be awake need, and returns what the
    /// larger tables lacked; fails without room for those blocks.
    pub(crate) fn fit(
        &mut self,
        held: u32,
        total: u32,
        more: u32,
        mut make: impl FnMut(u32) -> Result<()>,
    ) -> Result<Option<Error>> {
        let most = self.most().saturating_add(more).min(total);
        let wanted = if most > held {
            self.wanted.max(with_quarter(most))
        } else {
            self.wanted
        };
        let room = wanted.min(total);
        if room == held || room < most {
            return Ok(None);
        }
        if let Err(e) = make(room) {
            if !e.is_out_of_memory() || (held < most && most == room) {
                return Err(e);
            }
            if held < most {
                make(most)?;
            }
            return Ok(Some(e));
        }
        if wanted > self.wanted {
            self.wanted = wanted;
            self.peak = 0;
            self.frames = 0;
        }
        Ok(None)
    }

    /// The blocks awake up to which `frame`, whose tables hold `room` of `total` blocks, lets pages
    /// wake theirs: some way below what the tables hold, so that the writes of the next frames
    /// find room before the figures of this one are read.
    pub(crate) fn open(&mut self, frame: u64, room: u32, total: u32) -> u32 {
        let wanted = self.wanted;
        let p = self.frame(frame);
        p.total = total;
        p.open = if room < total {
            opened(wanted.min(room)).min(room - p.woken - p.landed)
        } else if wanted < total {
            opened(wanted)
        } else {
            total
        };
        p.open
    }

    /// The copies removed in `frame`, which has completed, have given their slots back.
    pub(crate) fn freed(&mut self, frame: u64) {
        self.freed = frame;
    }

    /// The slots the kernels must walk of a scene whose highest copy is in slot `taken` - 1. A
    /// removed copy's block stays awake for a few frames after the one that removes it, until
    /// nothing is left to do for it: past the copies, the kernels walk as far as they did in the last
    /// frame read, and everywhere until that is the one that removed the last of them.
    pub(crate) fn walked(&self, taken: u32) -> u32 {
        let (read, end) = self.read;
        if read < self.freed {
            return u32::MAX;
        }
        taken.max(end.saturating_mul(SLOT_BLOCK))
    }

    /// `frame` has completed, and its kernels counted the blocks as `woken`.
    pub(crate) fn read(&mut self, frame: u64, woken: Woken) {
        let Woken { awake, asked, end } = woken;
        while self.pending.pop_front_if(|p| p.frame <= frame).is_some() {}
        self.awake = awake;
        self.read = (frame, end);
        self.peak = self.peak.max(asked);
        self.frames += 1;
        let wanted = with_quarter(self.peak).max(FIRST_ROOM);
        let grows = asked > opened(self.wanted);
        let shrinks = self.frames >= GIVE_BACK_FRAMES && wanted < self.wanted / 4 * 3;
        if grows || shrinks {
            self.wanted = wanted;
        }
        if grows || self.frames >= GIVE_BACK_FRAMES {
            self.peak = 0;
            self.frames = 0;
        }
    }
}

/// The blocks awake up to which tables with room for `room` let pages wake theirs.
fn opened(room: u32) -> u32 {
    room - room / 8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(first: u32, count: u32) -> InstanceRange {
        InstanceRange { first, count }
    }

    /// Plays frames whose pages ask for all they may take, read three frames late, and checks that
    /// no frame has more blocks awake than its tables hold.
    #[test]
    fn the_tables_hold_every_block_that_can_wake() {
        for total in [100_000, 31_000] {
            stream_through(total);
        }
    }

    fn stream_through(total: u32) {
        let mut a = Awake::new();
        let (mut held, mut awake) = (0, 0);
        let mut read = VecDeque::new();
        for frame in 1..2000 {
            // Copies stream in, stop coming, and most then go.
            let woken = if frame < 300 { 90 } else { 0 };
            let pages = if frame < 1000 { 30_000 } else { 500 };
            if frame == 1000 {
                awake = 600;
            }
            a.fit(held, total, woken, |room| {
                held = room;
                Ok(())
            })
            .unwrap();
            assert!(a.fits(held, total, woken));
            a.land(frame, woken);
            let open = a.open(frame, held, total);
            let asked = (awake.max(pages) + woken).min(total);
            awake = (awake.max(pages.min(open)) + woken).min(total);
            assert!(awake <= a.most(), "frame {frame}: {awake} awake");
            read.push_back((frame, awake, asked));
            if read.len() > 3 {
                let (frame, awake, asked) = read.pop_front().unwrap();
                let end = 0;
                a.read(frame, Woken { awake, asked, end });
            }
            if frame == 900 {
                assert!(awake >= pages, "every page's copies came in");
                assert!(held < 2 * awake, "{held} held for {awake}");
            }
        }
        assert_eq!(held, FIRST_ROOM, "the memory went back");
    }

    /// Without device memory for what pages ask, copies placed by hand find the room kept for them,
    /// and then as much as the device still has.
    #[test]
    fn copies_find_room_where_pages_ask_for_more_than_the_device_has() {
        const LIMIT: u32 = 2000;
        let total = 100_000;
        let mut a = Awake::new();
        let (mut held, mut awake) = (0, 0);
        let mut fit = |a: &mut Awake, more| {
            let found = a.fit(held, total, more, |room| {
                if room > LIMIT {
                    let kind = orr_gpu::MemoryKind::DeviceLocal;
                    return Err(orr_gpu::Error::no_memory("test", "t", 0, kind).into());
                }
                held = room;
                Ok(())
            });
            (held, found.is_ok())
        };
        for frame in 1..=20 {
            fit(&mut a, 0);
            let (held, fits) = fit(&mut a, 1);
            assert!(fits, "frame {frame}: no room for a copy");
            a.land(frame, 1);
            awake = (awake + 1).max(a.open(frame, held, total));
            let asked = 30_000;
            a.read(
                frame,
                Woken {
                    awake,
                    asked,
                    end: 0,
                },
            );
        }
        let (held, fits) = fit(&mut a, LIMIT - awake);
        assert!(fits && held == LIMIT, "{held} held, {awake} awake");
        assert!(!fit(&mut a, LIMIT - awake + 1).1);
    }

    /// A scene whose blocks all have room has it still as its slot tables grow, however often its
    /// writes were counted.
    #[test]
    fn blocks_have_no_more_awake_than_the_slot_tables_they_were_written_to() {
        let mut a = Awake::new();
        a.land(1, 500);
        a.open(1, 500, 500);
        a.wake(2, range(0, 60 * SLOT_BLOCK));
        assert!(a.fits(500, 500, 0));
        a.grow(500);
        assert!(a.fits(500, 1000, 0) && !a.fits(500, 1000, 1));
    }

    #[test]
    fn copies_placed_one_by_one_wake_each_block_once() {
        let mut a = Awake::new();
        for slot in 60..200 {
            a.wake(1, range(slot, 1));
        }
        assert_eq!(a.most(), 4);
        a.wake(2, range(199, 1));
        assert_eq!(a.most(), 5);
    }
}
