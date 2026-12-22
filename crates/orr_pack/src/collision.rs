//! Collision class: geometry a physics shape collides with, [`CollisionGeometry`], in one payload
//! blob: triangles with a material slot each, or convex hulls.
//!
//! Its points are in meters in the space of the shapes that name it
//! ([`Geometry::Mesh`](crate::physics::Geometry::Mesh)), with their scale applied, so shapes of one
//! size share an entry wherever they stand. An entry is named by what it holds
//! ([`names::collision`](crate::names::collision)). It is no engine's own shape format: an engine
//! builds its shapes from it.
//!
//! [`CollisionGeometry::to_bytes`] writes the blob and [`CollisionGeometry::parse`] reads it.

use bytemuck::{Pod, Zeroable};

use crate::blob::{put_table, read, span, table};
use crate::{Error, Result, Span};

/// The collision class's format version, the [`Entry::schema`](crate::Entry::schema) of its
/// entries.
pub const SCHEMA: u16 = 1;

/// [`CollisionHeader::kind`] of [`CollisionGeometry::Triangles`].
const TRIANGLES: u32 = 1;
/// [`CollisionHeader::kind`] of [`CollisionGeometry::Hulls`].
const HULLS: u32 = 2;

// The spans name tables in the same blob, `first` a byte offset and `count` a record count.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CollisionHeader {
    kind: u32,
    _pad: u32,
    /// Three `f32` each.
    points: Span,
    /// [`TRIANGLES`]: three `u32` point indices each.
    triangles: Span,
    /// [`TRIANGLES`]: a `u16` each.
    slots: Span,
    /// [`HULLS`]: a [`Span`] of the points each.
    hulls: Span,
}

/// What a physics shape collides with.
#[derive(Clone, Debug, PartialEq)]
pub enum CollisionGeometry {
    /// A triangle mesh.
    Triangles {
        /// Its points.
        points: Vec<[f32; 3]>,
        /// Three points each, counter-clockwise from outside.
        triangles: Vec<[u32; 3]>,
        /// Per triangle, the index into the shape's materials
        /// ([`Shape::materials`](crate::physics::Shape::materials)).
        slots: Vec<u16>,
    },
    /// The union of convex hulls, each around its points.
    Hulls(Vec<Vec<[f32; 3]>>),
}

impl CollisionGeometry {
    /// Reads a collision blob, checking every span and index.
    pub fn parse(blob: &[u8]) -> Result<Self> {
        let h: CollisionHeader = read(blob, 0).ok_or(Error::Malformed("collision header"))?;
        let points: Vec<[f32; 3]> = table(blob, h.points)?;
        match h.kind {
            TRIANGLES => {
                let triangles: Vec<[u32; 3]> = table(blob, h.triangles)?;
                let slots: Vec<u16> = table(blob, h.slots)?;
                if slots.len() != triangles.len() {
                    return Err(Error::Malformed("collision triangle slots"));
                }
                if triangles
                    .iter()
                    .flatten()
                    .any(|&i| i as usize >= points.len())
                {
                    return Err(Error::Malformed("collision triangle index"));
                }
                Ok(Self::Triangles {
                    points,
                    triangles,
                    slots,
                })
            }
            HULLS => table::<Span>(blob, h.hulls)?
                .into_iter()
                .map(|s| Some(span(&points, s)?.to_vec()))
                .collect::<Option<_>>()
                .map(Self::Hulls)
                .ok_or(Error::Malformed("collision hull span")),
            _ => Err(Error::Malformed("collision kind")),
        }
    }

    /// Blob bytes. Panics unless there is a slot per triangle.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut h = CollisionHeader::zeroed();
        let mut out = vec![0; size_of::<CollisionHeader>()];
        match self {
            Self::Triangles {
                points,
                triangles,
                slots,
            } => {
                assert_eq!(slots.len(), triangles.len(), "a slot per triangle");
                h.kind = TRIANGLES;
                h.points = put_table(&mut out, points);
                h.triangles = put_table(&mut out, triangles);
                h.slots = put_table(&mut out, slots);
            }
            Self::Hulls(hulls) => {
                let mut points = Vec::new();
                let spans: Vec<Span> = hulls
                    .iter()
                    .map(|hull| {
                        let first = points.len() as u32;
                        points.extend_from_slice(hull);
                        Span {
                            first,
                            count: hull.len() as u32,
                        }
                    })
                    .collect();
                h.kind = HULLS;
                h.points = put_table(&mut out, &points);
                h.hulls = put_table(&mut out, &spans);
            }
        }
        out[..size_of::<CollisionHeader>()].copy_from_slice(bytemuck::bytes_of(&h));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square() -> CollisionGeometry {
        CollisionGeometry::Triangles {
            points: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            slots: vec![1, 0],
        }
    }

    #[test]
    fn round_trips() {
        let hulls = CollisionGeometry::Hulls(vec![vec![[0.0; 3], [1.0, 2.0, 3.0]], vec![[4.0; 3]]]);
        for g in [square(), hulls] {
            assert_eq!(CollisionGeometry::parse(&g.to_bytes()).unwrap(), g);
        }
    }

    #[test]
    fn bad_blobs_are_errors() {
        let good = square().to_bytes();
        for n in 0..good.len() {
            assert!(CollisionGeometry::parse(&good[..n]).is_err(), "{n} bytes");
        }
        let mut far = square();
        let CollisionGeometry::Triangles { triangles, .. } = &mut far else {
            unreachable!()
        };
        triangles[1][2] = 4;
        assert!(CollisionGeometry::parse(&far.to_bytes()).is_err());
    }
}
