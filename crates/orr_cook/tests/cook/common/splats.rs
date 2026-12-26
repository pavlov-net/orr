//! Splat fields read back from an archive.

use orr_pack::layout::{LayoutInfo, SplatsSource};
use orr_pack::splats::{SplatGpu, SplatsHeader};
use orr_pack::{Archive, AssetId, Blob, Class, names};

use super::dag;

/// A field as its entry holds it.
#[derive(Debug, PartialEq)]
pub(crate) struct Field {
    pub(crate) header: SplatsHeader,
    pub(crate) records: Vec<SplatGpu>,
    pub(crate) harmonics: Vec<u32>,
}

impl From<orr_pack::splats::Splats> for Field {
    fn from(s: orr_pack::splats::Splats) -> Self {
        Self {
            header: s.header(),
            records: s.records().to_vec(),
            harmonics: s.harmonics().to_vec(),
        }
    }
}

fn read<T: bytemuck::Pod>(a: &Archive, b: &Blob) -> Vec<T> {
    bytemuck::pod_collect_to_vec(&dag::read(a, b))
}

/// Field `field` of asset `asset`, if it cooked.
pub(crate) fn field(a: &Archive, asset: &str, field: &str) -> Option<Field> {
    let e = a.find(AssetId::from_name(&names::splats(asset, field)))?;
    assert_eq!(e.class, Class::Splats as u16);
    let blobs = a.blobs(e);
    let header = SplatsHeader::parse(&read::<u8>(a, &blobs[0])).unwrap();
    let records = (0..header.pages()).flat_map(|p| read(a, &blobs[header.records_blob(p)]));
    let harmonics = (0..header.pages())
        .filter_map(|p| header.harmonics_blob(p))
        .flat_map(|b| read(a, &blobs[b]));
    Some(Field {
        header,
        records: records.collect(),
        harmonics: harmonics.collect(),
    })
}

/// The copies of fields in the layout of asset `asset`.
pub(crate) fn placed(a: &Archive, asset: &str) -> Vec<SplatsSource> {
    let e = a.find(AssetId::from_name(&names::layout(asset))).unwrap();
    let layout = LayoutInfo::parse(&read::<u8>(a, &a.blobs(e)[0])).unwrap();
    layout
        .partitions
        .into_iter()
        .flat_map(|p| p.splats)
        .collect()
}
