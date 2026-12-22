//! Card set class: the opacity micromaps and shading records of baked cards, which the cards
//! meshes of a pack share ([`CardSetRef`](crate::mesh::CardSetRef)). Van Antwerpen et al.,
//! "Real-time Path Tracing of Massive Dynamic Foliage" (HPG 2026) §3 stores micromaps in an array
//! of their own that triangles of several acceleration structures reference, so that plant models
//! whose cards come from common geometry share them (§7). Cards meshes baking the same cards name
//! the same entry, by the hash of what it holds ([`names::cards`](crate::names::cards)).
//!
//! Blob 0 is a mount blob: a [`CardSetHeader`], then the region the GPU reads and builds the set's
//! micromap from in place, offsets counting from its start:
//!
//! ```text
//! MicromapEntry[N]       2-state; N is the sum of CardSetHeader::usage
//! CardEntry[N]           what shades entry i
//! entry data             1 bit per micro-triangle in the micromap's own order, lowest bits first
//! per card, at CardEntry::blocks (4-aligned):
//!     CardBlock per 32 shading fragments, then [CardRecord; 2] per fragment with a record
//! ```
//!
//! A card's micromap has `4^(level + CARD_SUPER_SAMPLE)` micro-triangles, and each aligned run of
//! `4^CARD_SUPER_SAMPLE` is one of its `4^level` shading fragments, numbered alike. A fragment
//! without a record shades with the next fragment of its block that has one, or the block's last
//! when none follows; a block without records leaves the hit to the card's own geometry. A card
//! triangle stores the card's corners in order, so the micromap's states, its fragments and its
//! frame all count from the card's corner 0, its tangent running from its corner 0 to its corner 1.

use bytemuck::{Pod, Zeroable};

use crate::blob::read;
use crate::mesh::{MicromapEntry, OMM_MAX_LEVEL, micromap_len};
use crate::{Error, Result};

/// The card set class's format version, the [`Entry::schema`](crate::Entry::schema) of its
/// entries.
pub const SCHEMA: u16 = 1;

/// Subdivision levels from a card's shading fragments down to its micro-triangles.
pub const CARD_SUPER_SAMPLE: u16 = 2;

/// The most cards a set holds: a cluster names them by its i16 micromap indices.
pub const MAX_CARDS: usize = 1 << 15;

/// Blob 0 header; the region follows it.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct CardSetHeader {
    /// Card micromaps per subdivision level, for the micromap build.
    pub usage: [u32; 13],
    /// The sections its records name, counted in the set: a card's [`CardEntry::section`] plus a
    /// record's offset is below it. A mesh naming the set maps them to its own
    /// ([`CardSetRef::sections`](crate::mesh::CardSetRef::sections)).
    pub sections: u32,
    /// Zero.
    pub _pad: [u32; 2],
}

const _: () = assert!(size_of::<CardSetHeader>() == 64);

/// What shades a card's hits.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct CardEntry {
    /// Bytes from the region's start to the card's blocks.
    pub blocks: u32,
    /// The section of the set that a record's offset counts from.
    pub section: u16,
    /// Shading level: the card has $4^{\mathit{level}}$ shading fragments.
    pub level: u8,
    /// Zero.
    pub _pad: u8,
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
    /// Uv set 0, 16 bits per axis over the unit square (u low).
    pub uv: u32,
}

/// The normal bits of [`CardRecord::normal_section`] of a record without a shading normal.
pub const CARD_NO_NORMAL: u32 = 0x03ff_ffff;

/// The bit of [`CardRecord::normal_section`] set where the source triangle the record shades
/// from shows its back, which picks a two-sided material's back.
pub const CARD_SOURCE_BACK: u32 = 1 << 26;

impl CardEntry {
    /// Its micromap's level.
    fn micromap_level(self) -> u16 {
        u16::from(self.level) + CARD_SUPER_SAMPLE
    }

    /// The number of its blocks.
    pub fn block_count(self) -> usize {
        (1usize << (2 * u32::from(self.level))).div_ceil(32)
    }
}

/// One card of a set to [`encode`].
pub struct CardIn<'a> {
    /// Shading level.
    pub level: u8,
    /// The section of the set its records' offsets count from.
    pub section: u16,
    /// A bit per micro-triangle of its micromap, lowest first.
    pub states: &'a [u8],
    /// Its blocks, then its records.
    pub shading: &'a [u8],
}

/// Blob 0 of the card set of `cards`, whose records name `sections` sections. Panics with more
/// than [`MAX_CARDS`].
pub fn encode(cards: &[CardIn<'_>], sections: u32) -> Vec<u8> {
    assert!(cards.len() <= MAX_CARDS, "{} cards in one set", cards.len());
    let n = cards.len();
    let table = n * (size_of::<MicromapEntry>() + size_of::<CardEntry>());
    let states: usize = cards.iter().map(|c| c.states.len()).sum();
    let shading_start = (table + states).next_multiple_of(4);
    let shading: usize = cards.iter().map(|c| c.shading.len()).sum();
    let mut region = vec![0u8; shading_start + shading];
    let mut header = CardSetHeader {
        usage: [0; 13],
        sections,
        _pad: [0; 2],
    };
    let (mut states_at, mut shading_at) = (table, shading_start);
    for (i, c) in cards.iter().enumerate() {
        let card = CardEntry {
            blocks: shading_at as u32,
            section: c.section,
            level: c.level,
            _pad: 0,
        };
        let level = card.micromap_level();
        debug_assert_eq!(
            c.states.len(),
            micromap_len(MicromapEntry::TWO_STATE, level)
        );
        header.usage[usize::from(level)] += 1;
        let entry = MicromapEntry {
            data_offset: states_at as u32,
            level,
            format: MicromapEntry::TWO_STATE,
        };
        let at = i * size_of::<MicromapEntry>();
        region[at..at + 8].copy_from_slice(bytemuck::bytes_of(&entry));
        let at = n * size_of::<MicromapEntry>() + i * size_of::<CardEntry>();
        region[at..at + 8].copy_from_slice(bytemuck::bytes_of(&card));
        region[states_at..states_at + c.states.len()].copy_from_slice(c.states);
        states_at += c.states.len();
        region[shading_at..shading_at + c.shading.len()].copy_from_slice(c.shading);
        shading_at += c.shading.len();
    }
    [bytemuck::bytes_of(&header), &region[..]].concat()
}

/// A checked card set.
#[derive(Copy, Clone)]
pub struct CardSet<'a> {
    header: CardSetHeader,
    region: &'a [u8],
    count: u32,
}

impl<'a> CardSet<'a> {
    /// Reads blob 0, checking every entry, card, block and record against the region and the
    /// header's counts.
    pub fn parse(blob: &'a [u8]) -> Result<Self> {
        let bad = |what| Err(Error::Malformed(what));
        let header: CardSetHeader = read(blob, 0).ok_or(Error::Malformed("card set header"))?;
        let region = &blob[size_of::<CardSetHeader>()..];
        let count: u64 = header.usage.iter().map(|&u| u64::from(u)).sum();
        let table = count * (size_of::<MicromapEntry>() + size_of::<CardEntry>()) as u64;
        if count == 0 || count > MAX_CARDS as u64 || table > region.len() as u64 {
            return bad("card set region");
        }
        let set = Self {
            header,
            region,
            count: count as u32,
        };
        let mut usage = [0u32; 13];
        for i in 0..set.count {
            let e = set.entry(i);
            let fits = (e.data_offset as usize)
                .checked_add(micromap_len(e.format, e.level.min(OMM_MAX_LEVEL)))
                .is_some_and(|end| end <= region.len());
            if e.format != MicromapEntry::TWO_STATE
                || e.level > OMM_MAX_LEVEL
                || u64::from(e.data_offset) < table
                || !fits
            {
                return bad("card micromap entry");
            }
            let c = set.card(i);
            // The level sets the block count, so it is checked first.
            if c.micromap_level() != e.level {
                return bad("card entry");
            }
            let blocks = c.block_count() * size_of::<CardBlock>();
            let fits = (c.blocks as usize)
                .checked_add(blocks)
                .is_some_and(|end| end <= region.len());
            if !c.blocks.is_multiple_of(4) || u64::from(c.blocks) < table || !fits {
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
            let at = c.blocks as usize + blocks;
            if at + records as usize * size_of::<[CardRecord; 2]>() > region.len() {
                return bad("card records");
            }
            let named = (0..records as usize).all(|r| {
                let pair: [CardRecord; 2] =
                    read(region, at + r * size_of::<[CardRecord; 2]>()).unwrap();
                pair.iter()
                    .all(|r| u32::from(c.section) + (r.normal_section >> 28) < header.sections)
            });
            if !named || u32::from(c.section) >= header.sections {
                return bad("card section");
            }
            usage[usize::from(e.level)] += 1;
        }
        if usage != header.usage {
            return bad("card micromap usage counts");
        }
        Ok(set)
    }

    /// Its header.
    pub fn header(&self) -> &CardSetHeader {
        &self.header
    }

    /// The region the GPU reads: the blob past the header.
    pub fn region(&self) -> &'a [u8] {
        self.region
    }

    /// The number of cards.
    pub fn card_count(&self) -> u32 {
        self.count
    }

    /// The micromap of card `i`. Panics if `i` is not below [`Self::card_count`].
    pub fn entry(&self, i: u32) -> MicromapEntry {
        assert!(i < self.count);
        read(self.region, i as usize * size_of::<MicromapEntry>()).unwrap()
    }

    /// What shades card `i`. Panics if `i` is not below [`Self::card_count`].
    pub fn card(&self, i: u32) -> CardEntry {
        assert!(i < self.count);
        let at =
            self.count as usize * size_of::<MicromapEntry>() + i as usize * size_of::<CardEntry>();
        read(self.region, at).unwrap()
    }

    /// The micromap states of card `i`, a bit per micro-triangle, lowest first.
    pub fn states(&self, i: u32) -> &'a [u8] {
        let e = self.entry(i);
        let at = e.data_offset as usize;
        &self.region[at..at + micromap_len(e.format, e.level)]
    }

    /// State of micro-triangle `m` of card `i`: 1 where it is opaque.
    pub fn state(&self, i: u32, m: u32) -> u8 {
        let e = self.entry(i);
        assert!(m < 1 << (2 * e.level));
        self.region[e.data_offset as usize + m as usize / 8] >> (m % 8) & 1
    }

    /// The blocks of card `i`, then its records.
    pub fn card_data(&self, i: u32) -> (Vec<CardBlock>, Vec<[CardRecord; 2]>) {
        let blocks = self.card(i).block_count() * size_of::<CardBlock>();
        let (blocks, records) = self.shading(i).split_at(blocks);
        (
            bytemuck::pod_collect_to_vec(blocks),
            bytemuck::pod_collect_to_vec(records),
        )
    }

    /// The shading bytes of card `i` as [`CardIn::shading`] takes them: its blocks, then its
    /// records.
    pub fn shading(&self, i: u32) -> &'a [u8] {
        let c = self.card(i);
        let at = c.blocks as usize;
        let block =
            |b: usize| -> CardBlock { read(self.region, at + b * size_of::<CardBlock>()).unwrap() };
        let records: u32 = (0..c.block_count())
            .map(|b| block(b).mask.count_ones())
            .sum();
        let len = c.block_count() * size_of::<CardBlock>()
            + records as usize * size_of::<[CardRecord; 2]>();
        &self.region[at..at + len]
    }
}
