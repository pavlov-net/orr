//! Model class: one blob holding a [`ModelHeader`] and its material table ([`ModelInfo`]).

use bytemuck::{Pod, Zeroable};

use crate::blob::{put_table, read, table};
use crate::{Aabb, AssetId, Error, Result, Span};

/// The model class's format version, the [`Entry::schema`](crate::Entry::schema) of its entries.
pub const SCHEMA: u16 = 3;

/// Spans name tables in the same blob: [`first`](crate::Span::first) is a byte offset,
/// [`count`](crate::Span::count) a record count.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct ModelHeader {
    /// [`Self::MODEL`].
    pub kind: u8,
    /// Zero.
    pub _pad: [u8; 3],
    /// Rest-pose bounds of the mesh, cage and groom, model space.
    pub bounds: Aabb,
    /// The model's mesh, [`AssetId::NONE`] for none.
    pub mesh: AssetId,
    /// The model's subdivision cage ([`crate::subd`]), [`AssetId::NONE`] for none.
    pub subd: AssetId,
    /// The model's strands ([`crate::groom`]), [`AssetId::NONE`] for none.
    pub groom: AssetId,
    /// [`AssetId::NONE`] for a model without a skeleton.
    pub skeleton: AssetId,
    /// The model a copy traces while its mesh's [elements](crate::mesh::Element) find no room for
    /// their instances: one of the same place and size without elements of its own.
    /// [`AssetId::NONE`] for none; a mesh with elements then has a level that holds them in its
    /// clusters ([`MeshHeader::merge_level`](crate::mesh::MeshHeader::merge_level)).
    pub stand_in: AssetId,
    /// Material [`AssetId`] per mesh section, then per subdivision cage section, then per groom
    /// section.
    pub materials: Span,
}

impl ModelHeader {
    /// The only kind: a mesh, cage and groom with a material per section.
    pub const MODEL: u8 = 0;
}

/// A model blob: the header and its material table.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelInfo {
    /// The header.
    pub header: ModelHeader,
    /// The [`ModelHeader::materials`] table.
    pub materials: Vec<AssetId>,
}

impl ModelInfo {
    /// Reads a model blob, checking that its material table lies in it.
    pub fn parse(blob: &[u8]) -> Result<Self> {
        let header: ModelHeader = read(blob, 0).ok_or(Error::Malformed("model header"))?;
        Ok(Self {
            materials: table(blob, header.materials)?,
            header,
        })
    }

    /// Blob bytes; the header's material span is set from the table.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut h = self.header;
        let mut out = vec![0; size_of::<ModelHeader>()];
        h.materials = put_table(&mut out, &self.materials);
        out[..size_of::<ModelHeader>()].copy_from_slice(bytemuck::bytes_of(&h));
        out
    }
}
