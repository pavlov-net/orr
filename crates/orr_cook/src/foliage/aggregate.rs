//! An instance page's aggregate: its foliage copies' three-card proxies placed in the page's
//! space as one cards mesh, which stands in for them all far off, as NVIDIA's forest sample
//! merges a group's proxies (vk_forest_ray_tracing, Apache 2.0:
//! plant_lod_omm_proxy.cpp `createGroupOmmGeometry`). Each proxy's cards keep their cooked
//! micromaps and shading, which the page's micromap region then holds once.

use orr_math::{DAffine3, DVec3};
use orr_pack::mesh::{Cluster, MeshInfo, PageView};

use super::CardMap;
use crate::mesh::{MapSpec, MeshData, SectionData};

/// A cooked proxy's cards, read back from its pages.
pub(crate) struct ProxyCards {
    /// Per card triangle, its corners in mesh space in their cooked order.
    pub(crate) triangles: Vec<[[f32; 3]; 3]>,
    /// Per card triangle, its card, its states and shading as cooked.
    pub(crate) cards: Vec<CardMap>,
    /// The flags of the proxy's sections: its source's, then its cards'.
    pub(crate) sections: Vec<u8>,
    /// The error it stands in at, m.
    pub(crate) error: f32,
    /// [`MeshHeader::aggregate_reach`](orr_pack::mesh::MeshHeader::aggregate_reach).
    pub(crate) reach: f32,
}

/// The cards of cooked proxy mesh `info`, whose decoded pages `page` gives.
pub(crate) fn read_proxy(
    info: &MeshInfo,
    mut page: impl FnMut(usize) -> Result<Vec<u8>, String>,
) -> Result<ProxyCards, String> {
    let mut out = ProxyCards {
        triangles: Vec::new(),
        cards: Vec::new(),
        sections: info.sections.iter().map(|s| s.flags).collect(),
        error: info.levels.first().map_or(0.0, |l| l.error),
        reach: info.header.aggregate_reach,
    };
    for p in 0..info.pages.len() {
        let bytes = page(p)?;
        let view = PageView::new(&bytes, &info.header).map_err(|e| e.to_string())?;
        let maps = view.micromaps().map_err(|e| e.to_string())?;
        for c in (0..view.cluster_count()).map(|i| view.cluster(i)) {
            if c.flags & Cluster::CARDS == 0 {
                continue;
            }
            for t in 0..u32::from(c.tri_count) {
                let corners = view.triangle(&c, t).map(u32::from);
                let i = view
                    .omm_index(&c, t)
                    .and_then(|i| u32::try_from(i).ok())
                    .filter(|&i| i < maps.card_count())
                    .ok_or("a card triangle without a card")?;
                let entry = maps.entry(i);
                let card = maps.card(i);
                let mut states = vec![0u8; (1usize << (2 * entry.level)).div_ceil(8)];
                for m in 0..1u32 << (2 * entry.level) {
                    states[m as usize / 8] |= maps.state(i, m) << (m % 8);
                }
                let (blocks, records) = maps.card_data(i);
                let mut shading: Vec<u8> = bytemuck::cast_slice(&blocks).to_vec();
                shading.extend_from_slice(bytemuck::cast_slice(&records));
                out.triangles.push(corners.map(|v| view.position(&c, v)));
                out.cards.push(CardMap {
                    level: entry.level as u8,
                    states,
                    section: card.section,
                    shading_level: card.level,
                    shading,
                    uvs: corners.map(|v| view.uv(&c, v, 0)),
                    rotation: card.rotation,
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
/// cards in the order of that section's triangles: the copies' card triangles placed in the
/// page's space.
pub(crate) fn aggregate(copies: &[Copy<'_>], sections: &[u8]) -> (MeshData, Vec<CardMap>) {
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
    let mut cards = Vec::new();
    for copy in copies {
        let linear = copy.placement.matrix3;
        for (corners, card) in copy.proxy.triangles.iter().zip(&copy.proxy.cards) {
            let p = corners.map(|c| {
                copy.placement
                    .transform_point3(DVec3::from(c.map(f64::from)))
            });
            let n = (p[1] - p[0])
                .cross(p[2] - p[0])
                .normalize_or(linear * DVec3::Z)
                .as_vec3()
                .to_array();
            let id = cards.len() as f32;
            for (k, q) in p.iter().enumerate() {
                m.indices.push(m.positions.len() as u32);
                m.positions.push(q.as_vec3().to_array());
                m.normals.push(n);
                m.uvs[0].push([id, k as f32]);
            }
            cards.push(CardMap {
                section: card.section + copy.first_section,
                states: card.states.clone(),
                shading: card.shading.clone(),
                ..*card
            });
        }
    }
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
