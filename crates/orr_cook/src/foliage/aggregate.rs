//! An instance page's aggregate: its foliage copies' three-card proxies placed in the page's
//! space as one cards mesh, which stands in for them all far off, as NVIDIA's forest sample
//! merges a group's proxies (vk_forest_ray_tracing, Apache 2.0:
//! plant_lod_omm_proxy.cpp `createGroupOmmGeometry`). Each proxy's cards keep their cooked
//! micromaps and shading: the aggregate names the proxies' card sets, and a mirrored copy's a
//! mirrored set.

use std::sync::{Arc, OnceLock};

use orr_math::{DAffine3, DVec3, Vec3};
use orr_pack::AssetId;
use orr_pack::cards::{
    CARD_NO_NORMAL, CardBlock, CardIn, CardRecord, CardSet as CardSetView, encode,
};
use orr_pack::mesh::{Cluster, MeshInfo, PageView};
use rustc_hash::FxHashMap;

use super::bake::NORMAL_BITS;
use super::carded::{CardSet, Cards, PlacedCard};
use crate::mesh::{CookedCards, MapSpec, MeshData, SectionData};

/// A cooked proxy's cards, read back from its pages and card sets.
pub(crate) struct ProxyCards {
    /// Per card triangle, its corners in mesh space in their cooked order, the card's.
    pub(crate) triangles: Vec<[[f32; 3]; 3]>,
    /// Per card triangle, its card: an entry of `sets` and a card there.
    pub(crate) cards: Vec<PlacedCard>,
    /// Its card sets, each with the proxy's section per section of the set.
    pub(crate) sets: Vec<ProxySet>,
    /// The flags of the proxy's sections: its source's, then its cards'.
    pub(crate) sections: Vec<u8>,
    /// The error it stands in at, m.
    pub(crate) error: f32,
    /// [`MeshHeader::aggregate_reach`](orr_pack::mesh::MeshHeader::aggregate_reach).
    pub(crate) reach: f32,
}

/// A proxy's card set, and its [`mirrored_set`] once a copy mirrors it.
pub(crate) struct ProxySet {
    set: CardSet,
    mirrored: OnceLock<Arc<CookedCards>>,
}

impl ProxySet {
    /// The set as a copy names it.
    fn cards(&self, mirror: bool) -> Arc<CookedCards> {
        let cards = &self.set.cards;
        if !mirror {
            return Arc::clone(cards);
        }
        let new = || Arc::new(CookedCards::new(mirrored_set(&cards.blob)));
        Arc::clone(self.mirrored.get_or_init(new))
    }
}

/// The cards of cooked proxy mesh `info`, whose decoded pages `page` gives and whose card sets'
/// blobs 0 `set` gives.
pub(crate) fn read_proxy(
    info: &MeshInfo,
    mut page: impl FnMut(usize) -> Result<Vec<u8>, String>,
    mut set: impl FnMut(AssetId) -> Result<Vec<u8>, String>,
) -> Result<ProxyCards, String> {
    let mut sets = Vec::with_capacity(info.card_sets.len());
    let mut counts = Vec::with_capacity(info.card_sets.len());
    for r in &info.card_sets {
        let blob = set(r.set)?;
        let view = CardSetView::parse(&blob).map_err(|e| e.to_string())?;
        if view.header().sections != r.sections.count {
            return Err("a card set's sections differ from the proxy's".into());
        }
        counts.push(view.card_count());
        let span = r.sections.first as usize..(r.sections.first + r.sections.count) as usize;
        let sections = info.card_sections[span].iter().map(|&s| s as u16).collect();
        let cards = Arc::new(CookedCards::new(blob));
        sets.push(ProxySet {
            set: CardSet { cards, sections },
            mirrored: OnceLock::new(),
        });
    }
    let mut out = ProxyCards {
        triangles: Vec::new(),
        cards: Vec::new(),
        sets,
        sections: info.sections.iter().map(|s| s.flags).collect(),
        error: info.levels.first().map_or(0.0, |l| l.error),
        reach: info.header.aggregate_reach,
    };
    for p in 0..info.pages.len() {
        let bytes = page(p)?;
        let view = PageView::new(&bytes, &info.header).map_err(|e| e.to_string())?;
        view.micromaps(&counts).map_err(|e| e.to_string())?;
        for c in (0..view.cluster_count()).map(|i| view.cluster(i)) {
            if c.flags & Cluster::CARDS == 0 {
                continue;
            }
            for t in 0..u32::from(c.tri_count) {
                let corners = view.triangle(&c, t).map(u32::from);
                let card = view.omm_index(&c, t).expect("a card triangle has a card") as u32;
                out.triangles.push(corners.map(|v| view.position(&c, v)));
                out.cards.push(PlacedCard {
                    set: u32::from(c.card_set),
                    card,
                    uvs: corners.map(|v| view.uv(&c, v, 0)),
                });
            }
        }
    }
    if out.triangles.is_empty() {
        return Err("the proxy has no cards".into());
    }
    Ok(out)
}

/// One copy of a proxy on a page: the proxy, its sections' first in the aggregate, and its
/// placement in the page's space.
pub(crate) struct Copy<'a> {
    pub(crate) proxy: &'a ProxyCards,
    pub(crate) first_section: u16,
    pub(crate) placement: DAffine3,
}

/// The aggregate of `copies`, whose sections have these flags, the last its cards', and its
/// cards: the copies' card triangles placed in the page's space, naming the proxies' card sets
/// with the copies' sections.
pub(crate) fn aggregate(copies: &[Copy<'_>], sections: &[u8]) -> (MeshData, Cards) {
    let mut m = MeshData {
        positions: Vec::new(),
        normals: Vec::new(),
        tangents: None,
        uvs: vec![Vec::new()],
        colors: None,
        indices: Vec::new(),
        sections: Vec::new(),
        skin: None,
        parts: None,
        min_exponent: None,
    };
    let mut cards = Cards {
        sets: Vec::new(),
        placed: Vec::new(),
    };
    // Per proxy set, first section and mirroring, its set in the aggregate.
    let mut set_of: FxHashMap<(*const ProxyCards, u32, u16, bool), u32> = FxHashMap::default();
    for copy in copies {
        let linear = copy.placement.matrix3;
        let mirror = linear.determinant() < 0.0;
        for (corners, card) in copy.proxy.triangles.iter().zip(&copy.proxy.cards) {
            let key = (&raw const *copy.proxy, card.set, copy.first_section, mirror);
            let set = *set_of.entry(key).or_insert_with(|| {
                let source = &copy.proxy.sets[card.set as usize];
                cards.sets.push(CardSet {
                    cards: source.cards(mirror),
                    sections: (source.set.sections.iter())
                        .map(|s| s + copy.first_section)
                        .collect(),
                });
                cards.sets.len() as u32 - 1
            });
            let p = corners.map(|c| {
                copy.placement
                    .transform_point3(DVec3::from(c.map(f64::from)))
            });
            let n = (p[1] - p[0])
                .cross(p[2] - p[0])
                .normalize_or(linear * DVec3::Z)
                .as_vec3()
                .to_array();
            let id = cards.placed.len() as f32;
            for (k, q) in p.iter().enumerate() {
                m.indices.push(m.positions.len() as u32);
                m.positions.push(q.as_vec3().to_array());
                m.normals.push(n);
                m.uvs[0].push([id, k as f32]);
            }
            cards.placed.push(PlacedCard { set, ..*card });
        }
    }
    m.min_exponent = position_exponent(&m.positions);
    let last = sections.len() - 1;
    m.sections = sections
        .iter()
        .enumerate()
        .map(|(s, &flags)| SectionData {
            indices: if s == last { 0..m.indices.len() } else { 0..0 }.into(),
            flags,
            subsurface: false,
            maps: MapSpec::default(),
            frame: None,
        })
        .collect();
    (m, cards)
}

/// The card set of blob 0 `blob` for copies that mirror its cards: each card's shading
/// [`mirrored`].
fn mirrored_set(blob: &[u8]) -> Vec<u8> {
    let set = CardSetView::parse(blob).expect("the proxy's sets parsed");
    let shading: Vec<Vec<u8>> = (0..set.card_count())
        .map(|i| mirrored(set.shading(i), set.card(i).block_count()))
        .collect();
    let cards: Vec<CardIn<'_>> = (0..set.card_count())
        .map(|i| CardIn {
            level: set.card(i).level,
            section: set.card(i).section,
            states: set.states(i),
            shading: &shading[i as usize],
        })
        .collect();
    encode(&cards, set.header().sections)
}

/// The bits of an aggregate's positions within its largest extent. NVIDIA's sample divides its
/// baked groups' positions by that extent and keeps 7 mantissa bits
/// (`positionBitReductionBakedGroups` 16): steps of 1/256 of it over the far half of the box,
/// finer toward its near corner. The grid here is uniform at that step.
const POSITION_BITS: i32 = 8;

/// The exponent of the grid step that keeps [`POSITION_BITS`] of `positions` within their
/// largest extent, `None` for none.
fn position_exponent(positions: &[[f32; 3]]) -> Option<i8> {
    let b = crate::mesh::position_bounds(positions);
    let extent = (Vec3::from(b.max) - Vec3::from(b.min)).max_element();
    (extent > 0.0).then(|| (extent.log2().floor() as i32 - POSITION_BITS).clamp(-128, 127) as i8)
}

/// A card's shading (`shading`, its `blocks` blocks then its records) for a copy whose placement
/// mirrors it. The placed corners keep their order, so the card's normal, which their winding
/// sets, turns to the side its back records saw, while its tangent and bitangent stay the placed
/// source's: each fragment's records swap sides, and their normals, in the card's frame turned to
/// the side seen, flip across the normal.
fn mirrored(shading: &[u8], blocks: usize) -> Vec<u8> {
    let mut out = shading.to_vec();
    let records = &mut out[blocks * size_of::<CardBlock>()..];
    let records: &mut [[CardRecord; 2]] = bytemuck::cast_slice_mut(records);
    let mask = (1u32 << NORMAL_BITS) - 1;
    let max_q = mask >> 1;
    let flip = |r: CardRecord| {
        let oct = r.normal_section & CARD_NO_NORMAL;
        if oct == CARD_NO_NORMAL {
            return r;
        }
        let (x, y) = (oct & mask, oct >> NORMAL_BITS);
        CardRecord {
            normal_section: (r.normal_section & !CARD_NO_NORMAL)
                | (2 * max_q - x)
                | ((2 * max_q - y) << NORMAL_BITS),
            ..r
        }
    };
    for r in records {
        *r = [flip(r[1]), flip(r[0])];
    }
    out
}

#[cfg(test)]
mod tests {
    use orr_pack::cards::CARD_SOURCE_BACK;

    use super::*;

    /// A mirrored copy's records, read as card shading reads them through the frame its placed
    /// corners give, name the source's shading normals mirrored, on the sides they faced.
    #[test]
    fn mirrored_records_shade_as_the_mirrored_source() {
        let mask = (1u32 << NORMAL_BITS) - 1;
        let max_q = f64::from(mask >> 1);
        let decode = |oct: u32| {
            let mut x = f64::from(oct & mask) - max_q;
            let mut y = f64::from(oct >> NORMAL_BITS) - max_q;
            let z = max_q - x.abs() - y.abs();
            if z < 0.0 {
                (x, y) = (
                    (max_q - y.abs()) * x.signum(),
                    (max_q - x.abs()) * y.signum(),
                );
            }
            DVec3::new(x, y, z).normalize()
        };
        let encode = |x: u32, y: u32| x | (y << NORMAL_BITS);
        // A front whose normal leans over the card, a back below the octahedron's equator.
        let (front, back) = (encode(4500, 3000), encode(7500, 500));
        let record = |oct: u32| CardRecord {
            normal_section: oct | (3 << 28),
            uv: 0,
        };
        let mut shading = vec![0u8; size_of::<CardBlock>()];
        // The back record saw the source's back, which stays the side it sees.
        let seen_back = CardRecord {
            normal_section: record(back).normal_section | CARD_SOURCE_BACK,
            ..record(back)
        };
        shading.extend_from_slice(bytemuck::cast_slice(&[[record(front), seen_back]]));
        let out = mirrored(&shading, 1);
        let r: &[[CardRecord; 2]] = bytemuck::cast_slice(&out[size_of::<CardBlock>()..]);
        assert!(r[0].iter().all(|r| r.normal_section >> 28 == 3));
        let backs = r[0].map(|r| r.normal_section & CARD_SOURCE_BACK != 0);
        assert_eq!(backs, [true, false]);

        // As card shading builds a card's frame from its corners, turned over on its back.
        let shade = |corners: [DVec3; 3], r: &[CardRecord; 2], seen_front: bool| {
            let face = (corners[1] - corners[0])
                .cross(corners[2] - corners[0])
                .normalize();
            let along = (corners[1] - corners[0]).normalize();
            let across = face.cross(along);
            let n = decode(r[usize::from(!seen_front)].normal_section & CARD_NO_NORMAL);
            let side = if seen_front { 1.0 } else { -1.0 };
            side * (n.x * along + n.y * across + n.z * face)
        };
        let corners = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0, 0.2, 0.1),
            DVec3::new(0.3, 1.0, -0.2),
        ];
        let mirror = DVec3::new(-1.0, 1.0, 1.0);
        let placed = corners.map(|c| c * mirror);
        let source = [record(front), record(back)];
        for seen_front in [true, false] {
            // The placed card's front faces where the source card's back did.
            let want = shade(corners, &source, !seen_front) * mirror;
            let got = shade(placed, &r[0], seen_front);
            assert!(
                (got - want).length() < 1e-9,
                "{seen_front}: {got} vs {want}"
            );
        }
    }
}
