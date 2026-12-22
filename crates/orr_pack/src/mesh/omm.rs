//! A page's opacity micromaps: the resident bytes from
//! [`omm_offset`](super::PageHeader::omm_offset) to the end of the page.
//!
//! ```text
//! MicromapEntry[E]       at omm_offset; E is the sum of PageHeader::omm_usage, 4-state
//! per cluster with micromaps, at omm_offset + omm_first (4-aligned):
//!     i16 index per triangle from alpha_first to tri_count: an entry of this page, or a
//!     special index (OMM_TRANSPARENT .. OMM_UNKNOWN_OPAQUE); on Cluster::CARDS clusters,
//!     which have alpha_first 0, a card of the cluster's card set (crate::cards)
//! entry data             2 bits per micro-triangle in the micromap's own order, lowest bits first
//! ```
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

/// Highest subdivision level a micromap may have.
pub(crate) const OMM_MAX_LEVEL: u16 = 12;

/// One micromap of a page or a card set ([`crate::cards`]), laid out as `VkMicromapTriangleEXT`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct MicromapEntry {
    /// Bytes from [`omm_offset`](super::PageHeader::omm_offset), or a card set's region, to the
    /// entry's states.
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

/// Bytes of one micromap of `format` at `level`: 2 or 1 bits for each of its
/// $4^{\mathit{level}}$ micro-triangles.
pub(crate) fn micromap_len(format: u16, level: u16) -> usize {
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
}

impl Micromaps<'_> {
    /// The number of micromaps.
    pub fn entry_count(&self) -> u32 {
        self.count
    }

    /// Micromap `i`. Panics if `i` is not below [`Self::entry_count`].
    pub fn entry(&self, i: u32) -> MicromapEntry {
        assert!(i < self.count);
        read(self.region, i as usize * size_of::<MicromapEntry>()).unwrap()
    }

    /// State of micro-triangle `m` of entry `i`, an `OMM_STATE_*` value.
    pub fn state(&self, i: u32, m: u32) -> u8 {
        let e = self.entry(i);
        assert!(m < 1 << (2 * e.level));
        let byte = self.region[e.data_offset as usize + m as usize / 4];
        byte >> (2 * (m % 4)) & 3
    }
}

impl<'a> PageView<'a> {
    /// Checks the page's micromap region against its usage counts and every cluster's
    /// indices, a card cluster's against its card set, which has `card_sets[i]` cards for the
    /// mesh's card set `i`, then reads it.
    pub fn micromaps(&self, card_sets: &[u32]) -> Result<Micromaps<'a>> {
        let bad = |what| Err(Error::Malformed(what));
        let h = &self.header;
        let region = &self.page[h.omm_offset as usize..];
        let count: u64 = h.omm_usage.iter().map(|&u| u64::from(u)).sum();
        let clusters = (0..self.cluster_count()).map(|i| self.cluster(i));
        for c in clusters.clone() {
            let card = c.flags & Cluster::CARDS != 0;
            if card
                && (c.omm_first == Cluster::NO_OMM || usize::from(c.card_set) >= card_sets.len())
                || !card && c.card_set != 0
            {
                return bad("cluster card set");
            }
        }
        if region.is_empty() {
            if count != 0 || clusters.clone().any(|c| c.omm_first != Cluster::NO_OMM) {
                return bad("micromaps without a micromap region");
            }
            return Ok(Micromaps { region, count: 0 });
        }
        let table = count * size_of::<MicromapEntry>() as u64;
        if !h.omm_offset.is_multiple_of(OMM_ALIGN) || table > region.len() as u64 {
            return bad("micromap region");
        }
        let maps = Micromaps {
            region,
            count: count as u32,
        };
        let mut usage = [0u32; 13];
        for i in 0..maps.count {
            let e = maps.entry(i);
            let fits = (e.data_offset as usize)
                .checked_add(micromap_len(e.format, e.level.min(OMM_MAX_LEVEL)))
                .is_some_and(|end| end <= region.len());
            if e.format != MicromapEntry::FOUR_STATE
                || e.level > OMM_MAX_LEVEL
                || u64::from(e.data_offset) < table
                || !fits
            {
                return bad("micromap entry");
            }
            usage[usize::from(e.level)] += 1;
        }
        if usage != h.omm_usage {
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
                    i >= 0 && (i as u32) < card_sets[usize::from(c.card_set)]
                } else {
                    i >= OMM_UNKNOWN_OPAQUE && i32::from(i) < count as i32
                };
                if !fits {
                    return bad("cluster micromap index");
                }
            }
        }
        Ok(maps)
    }

    /// Checks the page's micromap region as [`Self::micromaps`] does, taking each of the mesh's
    /// `sets` card sets to hold every card its clusters name, and returns per card set one more
    /// than the highest card they name: a reader that has the sets only later checks that against
    /// their card counts.
    pub fn card_reach(&self, sets: usize) -> Result<Vec<u32>> {
        let maps = self.micromaps(&vec![crate::cards::MAX_CARDS as u32; sets])?;
        let mut reach = vec![0; sets];
        let clusters = (0..self.cluster_count()).map(|i| self.cluster(i));
        for c in clusters.filter(|c| c.flags & Cluster::CARDS != 0) {
            let r = &mut reach[usize::from(c.card_set)];
            for t in 0..usize::from(c.tri_count) {
                let i: i16 = read(maps.region, c.omm_first as usize + 2 * t).unwrap();
                *r = (*r).max(i as u32 + 1);
            }
        }
        Ok(reach)
    }
}
