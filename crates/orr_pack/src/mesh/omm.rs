//! A page's opacity micromaps: the resident bytes from
//! [`omm_offset`](super::PageHeader::omm_offset) to the end of the page.
//!
//! ```text
//! MicromapEntry[E]       at omm_offset; E is the sum of PageHeader::card_usage and
//!                        PageHeader::omm_usage, the 2-state card entries first
//! CardEntry[C]           one per card entry; C is the sum of PageHeader::card_usage
//! per cluster with micromaps, at omm_offset + omm_first (4-aligned):
//!     i16 index per triangle from alpha_first to tri_count: an entry of this page,
//!     or a special index (OMM_TRANSPARENT .. OMM_UNKNOWN_OPAQUE); a card entry on
//!     Cluster::CARDS clusters, which have alpha_first 0, and a 4-state one elsewhere
//! entry data             2 bits (4-state) or 1 bit (2-state) per micro-triangle in the
//!                        micromap's own order, lowest bits first
//! per card, at CardEntry::blocks (4-aligned):
//!     CardBlock per 32 shading fragments, then [CardRecord; 2] per fragment with a record
//! ```
//!
//! A card's micromap has `4^(level + CARD_SUPER_SAMPLE)` micro-triangles, and each aligned run
//! of `4^CARD_SUPER_SAMPLE` is one of its `4^level` shading fragments, numbered alike. A
//! fragment without a record shades with the next fragment of its block that has one, or the
//! block's last when none follows; a block without records leaves the hit to the card's own
//! geometry.
//!
//! A page with micromaps has `omm_offset` a multiple of [`OMM_ALIGN`], so a page placed at
//! a 256-byte aligned address builds its micromap in place: the entries are the triangle
//! array and [`data_offset`](MicromapEntry::data_offset) counts from the same address.

use bytemuck::{Pod, Zeroable};

use super::{Cluster, PageView};
use crate::blob::read;
use crate::{Error, Result};

/// Alignment of [`omm_offset`](super::PageHeader::omm_offset) in a page that has micromaps.
pub const OMM_ALIGN: u32 = 256;

/// Special micromap index: the whole triangle is transparent.
pub const OMM_TRANSPARENT: i16 = -1;
/// The whole triangle is opaque.
pub const OMM_OPAQUE: i16 = -2;
/// The whole triangle is unknown, treated as transparent where an any-hit test is skipped.
pub const OMM_UNKNOWN_TRANSPARENT: i16 = -3;
/// The whole triangle is unknown, treated as opaque where an any-hit test is skipped.
pub const OMM_UNKNOWN_OPAQUE: i16 = -4;

/// Micro-triangle state of the 4-state format: transparent.
pub const OMM_STATE_TRANSPARENT: u8 = 0;
/// Opaque.
pub const OMM_STATE_OPAQUE: u8 = 1;
/// Unknown: an any-hit test decides; transparent where it is skipped.
pub const OMM_STATE_UNKNOWN_TRANSPARENT: u8 = 2;
/// Unknown: an any-hit test decides; opaque where it is skipped.
pub const OMM_STATE_UNKNOWN_OPAQUE: u8 = 3;

/// Highest subdivision level a page may hold.
const OMM_MAX_LEVEL: u16 = 12;

/// One micromap of a page, laid out as `VkMicromapTriangleEXT`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct MicromapEntry {
    /// Bytes from [`omm_offset`](super::PageHeader::omm_offset) to the entry's states.
    pub data_offset: u32,
    /// Subdivision level: the micromap has $4^{\mathit{level}}$ micro-triangles.
    pub level: u16,
    /// [`Self::TWO_STATE`] for card entries, [`Self::FOUR_STATE`] for the rest.
    pub format: u16,
}

impl MicromapEntry {
    /// `VK_OPACITY_MICROMAP_FORMAT_2_STATE_EXT`.
    pub const TWO_STATE: u16 = 1;
    /// `VK_OPACITY_MICROMAP_FORMAT_4_STATE_EXT`.
    pub const FOUR_STATE: u16 = 2;
}

/// Subdivision levels from a card's shading fragments down to its micro-triangles.
pub const CARD_SUPER_SAMPLE: u16 = 2;

/// What shades a card entry's hits.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct CardEntry {
    /// Bytes from [`omm_offset`](super::PageHeader::omm_offset) to the card's blocks.
    pub blocks: u32,
    /// The section that a record's material counts from.
    pub section: u16,
    /// Shading level: the card has $4^{\mathit{level}}$ shading fragments.
    pub level: u8,
    /// The triangle's corner `j` is the card's corner `(j + rotation) % 3`, 0 to 2. The card's
    /// fragments and frame count from its own corners: its tangent runs from its corner 0 to its
    /// corner 1. The micromap's states are in the triangle's order.
    pub rotation: u8,
}

/// 32 shading fragments of a card: which of them have records, and where the first is.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CardBlock {
    /// Index of the block's first record among the card's records.
    pub first: u32,
    /// A bit per fragment of the block that has a record.
    pub mask: u32,
}

/// One side of a fragment as the source looked from the card: its nearest hit along the card's
/// normal (front) or its farthest (back).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CardRecord {
    /// Shading normal in the card's frame, octahedral, 13 bits per axis (x low);
    /// [`CARD_SOURCE_BACK`] where the side the record sees of the source is its back; and in the
    /// top 4 bits the section offset from [`CardEntry::section`].
    pub normal_section: u32,
    /// Uv set 0, 12 bits per axis over the unit square (u low), and in the top 8 bits the
    /// source's ambient occlusion over the card's, in units of [`CARD_AO_SCALE`] / 255 and at
    /// least 1; 0 where the record holds none and the card's own traced lighting stands.
    pub uv_ao: u32,
}

/// The normal bits of [`CardRecord::normal_section`] of a record without a shading normal.
pub const CARD_NO_NORMAL: u32 = 0x03ff_ffff;

/// The bit of [`CardRecord::normal_section`] set where the source triangle the record shades
/// from shows its back, which picks a two-sided material's back.
pub const CARD_SOURCE_BACK: u32 = 1 << 26;

/// The largest occlusion ratio a [`CardRecord`] holds.
pub const CARD_AO_SCALE: f32 = 4.0;

impl CardEntry {
    /// Its micromap's level.
    pub fn micromap_level(self) -> u16 {
        u16::from(self.level) + CARD_SUPER_SAMPLE
    }

    /// The number of its blocks.
    pub fn block_count(self) -> usize {
        (1usize << (2 * u32::from(self.level))).div_ceil(32)
    }
}

/// Bytes of one micromap of `format` at `level`: 2 or 1 bits for each of its
/// $4^{\mathit{level}}$ micro-triangles.
fn micromap_len(format: u16, level: u16) -> usize {
    let bits: usize = if format == MicromapEntry::TWO_STATE {
        1
    } else {
        2
    };
    (bits << (2 * level)).div_ceil(8)
}

/// The checked micromaps of a resident page.
#[derive(Copy, Clone)]
pub struct Micromaps<'a> {
    region: &'a [u8],
    count: u32,
    cards: u32,
}

impl Micromaps<'_> {
    /// The number of micromaps.
    pub fn entry_count(&self) -> u32 {
        self.count
    }

    /// The number of card micromaps, entries `0..card_count`.
    pub fn card_count(&self) -> u32 {
        self.cards
    }

    /// What shades card entry `i`. Panics if `i` is not below [`Self::card_count`].
    pub fn card(&self, i: u32) -> CardEntry {
        assert!(i < self.cards);
        let at = (self.count as usize) * size_of::<MicromapEntry>()
            + i as usize * size_of::<CardEntry>();
        read(self.region, at).unwrap()
    }

    /// The blocks of card entry `i`, then its records.
    pub fn card_data(&self, i: u32) -> (Vec<CardBlock>, Vec<[CardRecord; 2]>) {
        let c = self.card(i);
        let blocks: Vec<CardBlock> = (0..c.block_count())
            .map(|b| read(self.region, c.blocks as usize + b * size_of::<CardBlock>()).unwrap())
            .collect();
        let at = c.blocks as usize + blocks.len() * size_of::<CardBlock>();
        let n: u32 = blocks.iter().map(|b| b.mask.count_ones()).sum();
        let records = (0..n as usize)
            .map(|r| read(self.region, at + r * size_of::<[CardRecord; 2]>()).unwrap())
            .collect();
        (blocks, records)
    }

    /// Micromap `i`. Panics if `i` is not below [`Self::entry_count`].
    pub fn entry(&self, i: u32) -> MicromapEntry {
        assert!(i < self.count);
        read(self.region, i as usize * size_of::<MicromapEntry>()).unwrap()
    }

    /// State of micro-triangle `m` of entry `i`, an `OMM_STATE_*` value; a 2-state entry's
    /// states are transparent and opaque.
    pub fn state(&self, i: u32, m: u32) -> u8 {
        let e = self.entry(i);
        assert!(m < 1 << (2 * e.level));
        if e.format == MicromapEntry::TWO_STATE {
            let byte = self.region[e.data_offset as usize + m as usize / 8];
            return byte >> (m % 8) & 1;
        }
        let byte = self.region[e.data_offset as usize + m as usize / 4];
        byte >> (2 * (m % 4)) & 3
    }
}

impl<'a> PageView<'a> {
    /// Checks the page's micromap region against its usage counts and every cluster's
    /// indices, then reads it.
    pub fn micromaps(&self) -> Result<Micromaps<'a>> {
        let bad = |what| Err(Error::Malformed(what));
        let h = &self.header;
        let region = &self.page[h.omm_offset as usize..];
        let sum = |u: &[u32; 13]| u.iter().map(|&u| u64::from(u)).sum::<u64>();
        let cards = sum(&h.card_usage);
        let count = cards + sum(&h.omm_usage);
        let clusters = (0..self.cluster_count()).map(|i| self.cluster(i));
        if region.is_empty() {
            if count != 0 || clusters.clone().any(|c| c.omm_first != Cluster::NO_OMM) {
                return bad("micromaps without a micromap region");
            }
            return Ok(Micromaps {
                region,
                count: 0,
                cards: 0,
            });
        }
        let table =
            count * size_of::<MicromapEntry>() as u64 + cards * size_of::<CardEntry>() as u64;
        if !h.omm_offset.is_multiple_of(OMM_ALIGN) || table > region.len() as u64 {
            return bad("micromap region");
        }
        let maps = Micromaps {
            region,
            count: count as u32,
            cards: cards as u32,
        };
        let (mut usage, mut card_usage) = ([0u32; 13], [0u32; 13]);
        for i in 0..maps.count {
            let e = maps.entry(i);
            let card = i < maps.cards;
            let format = if card {
                MicromapEntry::TWO_STATE
            } else {
                MicromapEntry::FOUR_STATE
            };
            let fits = (e.data_offset as usize)
                .checked_add(micromap_len(format, e.level.min(OMM_MAX_LEVEL)))
                .is_some_and(|end| end <= region.len());
            if e.format != format
                || e.level > OMM_MAX_LEVEL
                || u64::from(e.data_offset) < table
                || !fits
            {
                return bad("micromap entry");
            }
            if card {
                let c = maps.card(i);
                let blocks = c.block_count() * size_of::<CardBlock>();
                let fits = (c.blocks as usize)
                    .checked_add(blocks)
                    .is_some_and(|end| end <= region.len());
                if c.micromap_level() != e.level
                    || c.rotation > 2
                    || !c.blocks.is_multiple_of(4)
                    || u64::from(c.blocks) < table
                    || !fits
                {
                    return bad("card entry");
                }
                let mut records = 0u32;
                for b in 0..c.block_count() {
                    let block: CardBlock =
                        read(region, c.blocks as usize + b * size_of::<CardBlock>()).unwrap();
                    if block.first != records {
                        return bad("card block");
                    }
                    records += block.mask.count_ones();
                }
                let end =
                    c.blocks as usize + blocks + records as usize * size_of::<[CardRecord; 2]>();
                if end > region.len() {
                    return bad("card records");
                }
                card_usage[usize::from(e.level)] += 1;
            } else {
                usage[usize::from(e.level)] += 1;
            }
        }
        if usage != h.omm_usage || card_usage != h.card_usage {
            return bad("micromap usage counts");
        }
        for c in clusters.filter(|c| c.omm_first != Cluster::NO_OMM) {
            let n = usize::from(c.tri_count - c.alpha_first);
            let at = c.omm_first as usize;
            let card = c.flags & Cluster::CARDS != 0;
            if n == 0
                || !at.is_multiple_of(4)
                || at + 2 * n > region.len()
                || card && c.alpha_first != 0
            {
                return bad("cluster micromap indices");
            }
            for t in 0..n {
                let i: i16 = read(region, at + 2 * t).unwrap();
                let fits = if card {
                    i >= 0 && (i as u32) < maps.cards
                } else {
                    i >= OMM_UNKNOWN_OPAQUE
                        && (i < 0 || (i as u32) >= maps.cards)
                        && i32::from(i) < count as i32
                };
                if !fits {
                    return bad("cluster micromap index");
                }
            }
        }
        Ok(maps)
    }
}
