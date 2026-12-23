//! Groom class: the strands of hair, fur and other thin curves of a model, and what a simulation
//! moves them by.
//!
//! Blob 0 holds a [`GroomHeader`] and its sections ([`GroomInfo`]), each a run of strands with one
//! material. Blob 1 holds the strands ([`Strands`]), as the GPU reads them (`orr_pack.groom`): each
//! is a polyline of vertices with a position and a radius, which a sphere sweeps from one vertex to
//! the next. Blob 2 holds the [`Simulation`], for a groom with guides or a scalp.

use bytemuck::{Pod, Zeroable};
use orr_math::{Affine3, Vec3};

use crate::blob::{put_table, put_table_aligned, read, records, table};
use crate::{Aabb, Error, Result, Span};

/// The groom class's format version, the [`Entry::schema`](crate::Entry::schema) of its entries.
pub const SCHEMA: u16 = 1;

/// Blob 0 header. Spans name tables: [`first`](crate::Span::first) is a byte offset,
/// [`count`](crate::Span::count) a record count.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct GroomHeader {
    /// Rest-pose bounds of the strands with their radii, model space.
    pub bounds: Aabb,
    /// [`GroomSection`] per material slot, in blob 0.
    pub sections: Span,
    /// u32 per strand plus one, in blob 1: strand `i`'s vertices are `strands[i]..strands[i + 1]`,
    /// two or more.
    pub strands: Span,
    /// [`StrandVertex`] per vertex, in blob 1.
    pub vertices: Span,
    /// `[f32; 2]` per vertex or, where they don't change along the strands, per strand, in blob 1;
    /// top-left origin.
    pub uvs: Span,
    /// `[u16; 4]` per vertex, in blob 1: the vertex color stream's half floats; empty for a groom
    /// without one.
    pub colors: Span,
    /// [`Influence`] per vertex or, where each strand moves as a whole, per strand, in blob 1; empty
    /// for a groom that no skeleton poses.
    pub skin: Span,
}

impl GroomHeader {
    /// Whether `table` holds a record per vertex. A strand has two vertices or more, so a table of a
    /// record per strand is shorter.
    pub fn per_vertex(&self, table: Span) -> bool {
        table.count == self.vertices.count
    }
}

/// A run of strands with one material.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct GroomSection {
    /// Rest-pose bounds of its strands with their radii, model space.
    pub bounds: Aabb,
    /// Its strands.
    pub strands: Span,
    /// The vertices of its strands.
    pub vertices: Span,
}

impl GroomSection {
    /// The segments between the vertices of its strands.
    pub fn segments(&self) -> u32 {
        self.vertices.count - self.strands.count
    }
}

/// A point of a strand.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct StrandVertex {
    /// Rest position, model space.
    pub position: [f32; 3],
    /// The strand's radius there, m.
    pub radius: f32,
}

/// A point's skin: four skeleton joints and unorm16 weights ([`crate::mesh::unorm16`]) that sum
/// to 65535.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Influence {
    /// Skeleton joints.
    pub joints: [u16; 4],
    /// Unorm16 weights of [`Self::joints`].
    pub weights: [u16; 4],
}

/// Blob 0: the header and its sections.
#[derive(Clone, Debug, PartialEq)]
pub struct GroomInfo {
    /// The header.
    pub header: GroomHeader,
    /// The [`GroomHeader::sections`] table, whose strands and vertices follow each other.
    pub sections: Vec<GroomSection>,
}

impl GroomInfo {
    /// Reads blob 0, checking that its sections cover the groom's strands and vertices in order.
    pub fn parse(blob: &[u8]) -> Result<Self> {
        let header: GroomHeader = read(blob, 0).ok_or(Error::Malformed("groom header"))?;
        let sections: Vec<GroomSection> = table(blob, header.sections)?;
        let mut next = [0u64; 2];
        for s in &sections {
            let two_each = u64::from(s.vertices.count) >= 2 * u64::from(s.strands.count);
            if [s.strands, s.vertices].map(|s| u64::from(s.first)) != next || !two_each {
                return Err(Error::Malformed("groom section"));
            }
            next = [s.strands, s.vertices].map(|s| u64::from(s.first) + u64::from(s.count));
        }
        let [strands, vertices] = next;
        let of = |s: Span, counts: &[u64]| counts.contains(&u64::from(s.count));
        if !of(header.strands, &[strands + 1])
            || !of(header.vertices, &[vertices])
            || !of(header.uvs, &[strands, vertices])
            || !of(header.colors, &[0, vertices])
            || !of(header.skin, &[0, strands, vertices])
        {
            return Err(Error::Malformed("groom tables"));
        }
        Ok(Self { header, sections })
    }

    /// Blob bytes; the header's sections span is set from the table.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut h = self.header;
        let mut out = vec![0; size_of::<GroomHeader>()];
        h.sections = put_table(&mut out, &self.sections);
        out[..size_of::<GroomHeader>()].copy_from_slice(bytemuck::bytes_of(&h));
        out
    }
}

/// Blob 1: the strands of every section.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Strands {
    /// The [`GroomHeader::strands`] table.
    pub strands: Vec<u32>,
    /// The [`GroomHeader::vertices`] table.
    pub vertices: Vec<StrandVertex>,
    /// The [`GroomHeader::uvs`] table.
    pub uvs: Vec<[f32; 2]>,
    /// The [`GroomHeader::colors`] table.
    pub colors: Vec<[u16; 4]>,
    /// The [`GroomHeader::skin`] table.
    pub skin: Vec<Influence>,
}

impl Strands {
    /// Reads blob 1 of a groom, checking it as [`check`](Self::check) does.
    pub fn parse(info: &GroomInfo, blob: &[u8]) -> Result<Self> {
        Self::check(info, blob)?;
        let h = &info.header;
        Ok(Self {
            strands: table(blob, h.strands)?,
            vertices: table(blob, h.vertices)?,
            uvs: table(blob, h.uvs)?,
            colors: table(blob, h.colors)?,
            skin: table(blob, h.skin)?,
        })
    }

    /// Checks blob 1 of a groom: that it holds its tables, and that each strand has two vertices or
    /// more.
    pub fn check(info: &GroomInfo, blob: &[u8]) -> Result<()> {
        let h = &info.header;
        records::<StrandVertex>(blob, h.vertices)?;
        records::<[f32; 2]>(blob, h.uvs)?;
        records::<[u16; 4]>(blob, h.colors)?;
        records::<Influence>(blob, h.skin)?;
        let starts: Vec<u32> = table(blob, h.strands)?;
        let mut firsts = info
            .sections
            .iter()
            .map(|s| (s.strands.first, s.vertices.first));
        let held = firsts.all(|(s, v)| starts.get(s as usize) == Some(&v));
        match held && runs(&starts, h.vertices.count) {
            true => Ok(()),
            false => Err(Error::Malformed("groom strands")),
        }
    }

    /// Blob bytes, with `header`'s spans of them set.
    pub fn to_bytes(&self, header: &mut GroomHeader) -> Vec<u8> {
        let mut out = Vec::new();
        header.vertices = put_table_aligned(&mut out, &self.vertices, 16);
        header.uvs = put_table_aligned(&mut out, &self.uvs, 8);
        header.colors = put_table_aligned(&mut out, &self.colors, 8);
        header.skin = put_table_aligned(&mut out, &self.skin, 8);
        header.strands = put_table(&mut out, &self.strands);
        out
    }

    /// The vertices posed by a skinning palette (`model[j] * inverse_binds[j]` per joint).
    pub fn posed(&self, palette: &[Affine3]) -> Vec<[f32; 3]> {
        let whole = self.skin.len() < self.vertices.len();
        let strands = self.strands.windows(2).enumerate();
        let vertices = strands.flat_map(|(s, w)| (w[0]..w[1]).map(move |v| (s, v as usize)));
        let posed = vertices.map(|(strand, v)| {
            let p = Vec3::from(self.vertices[v].position);
            let s = &self.skin[if whole { strand } else { v }];
            let joints = s.joints.iter().zip(&s.weights);
            let moved = joints.map(|(&j, &w)| {
                crate::mesh::unorm16(w) * palette[usize::from(j)].transform_point3(p)
            });
            moved.sum::<Vec3>().to_array()
        });
        posed.collect()
    }
}

/// Whether `starts` splits `vertices` vertices into strands of two or more.
fn runs(starts: &[u32], vertices: u32) -> bool {
    starts.first().is_none_or(|&s| s == 0)
        && starts.last().map_or(0, |&s| s) == vertices
        && starts.windows(2).all(|w| w[1] >= w[0].saturating_add(2))
}

/// Blob 2: what a simulation moves the strands by, in the pose the strands are in.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Simulation {
    /// Strands that a simulation moves for the drawn ones to follow, without uvs and colors.
    pub guides: Strands,
    /// The surface that the strands grow from.
    pub scalp: Scalp,
}

/// Blob 2 header, its spans as [`GroomHeader`]'s: the guides' tables, then the scalp's.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SimulationHeader {
    strands: Span,
    vertices: Span,
    skin: Span,
    points: Span,
    triangles: Span,
    scalp_skin: Span,
}

impl Simulation {
    /// Reads blob 2, checking that each guide has two vertices or more and that the scalp's
    /// triangles name its points.
    pub fn parse(blob: &[u8]) -> Result<Self> {
        let h: SimulationHeader = read(blob, 0).ok_or(Error::Malformed("simulation header"))?;
        let guides = Strands {
            strands: table(blob, h.strands)?,
            vertices: table(blob, h.vertices)?,
            skin: table(blob, h.skin)?,
            ..Strands::default()
        };
        let scalp = Scalp {
            points: table(blob, h.points)?,
            triangles: table(blob, h.triangles)?,
            skin: table(blob, h.scalp_skin)?,
        };
        let skinned = [0, h.strands.count.saturating_sub(1), h.vertices.count];
        if !runs(&guides.strands, h.vertices.count) || !skinned.contains(&h.skin.count) {
            return Err(Error::Malformed("groom guides"));
        }
        let corners = scalp.triangles.as_flattened();
        if corners.iter().any(|&p| p >= h.points.count)
            || ![0, h.points.count].contains(&h.scalp_skin.count)
        {
            return Err(Error::Malformed("scalp"));
        }
        Ok(Self { guides, scalp })
    }

    /// Blob bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0; size_of::<SimulationHeader>()];
        let Self { guides, scalp } = self;
        let header = SimulationHeader {
            strands: put_table(&mut out, &guides.strands),
            vertices: put_table(&mut out, &guides.vertices),
            skin: put_table(&mut out, &guides.skin),
            points: put_table(&mut out, &scalp.points),
            triangles: put_table(&mut out, &scalp.triangles),
            scalp_skin: put_table(&mut out, &scalp.skin),
        };
        out[..size_of::<SimulationHeader>()].copy_from_slice(bytemuck::bytes_of(&header));
        out
    }
}

/// The surface that strands grow from; empty where the source names none.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scalp {
    /// Rest position per point, model space.
    pub points: Vec<[f32; 3]>,
    /// The points of each triangle, counter-clockwise from outside.
    pub triangles: Vec<[u32; 3]>,
    /// The joints that move each point; empty for a scalp that no skeleton poses.
    pub skin: Vec<Influence>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three strands of two materials.
    fn groom() -> (GroomInfo, Strands) {
        let vertex = |i: u32| StrandVertex {
            position: [i as f32, 0.5, -1.0],
            radius: 0.1 * i as f32,
        };
        let strands = Strands {
            strands: vec![0, 2, 5, 7],
            vertices: (0..7).map(vertex).collect(),
            uvs: vec![[0.25, 0.5]; 3],
            colors: vec![[1, 2, 3, 4]; 7],
            skin: vec![Influence::default(); 3],
        };
        let section = |strands: [u32; 2], vertices: [u32; 2]| GroomSection {
            bounds: Aabb::EMPTY,
            strands: Span {
                first: strands[0],
                count: strands[1],
            },
            vertices: Span {
                first: vertices[0],
                count: vertices[1],
            },
        };
        let mut info = GroomInfo {
            header: Zeroable::zeroed(),
            sections: vec![section([0, 2], [0, 5]), section([2, 1], [5, 2])],
        };
        strands.to_bytes(&mut info.header);
        (info, strands)
    }

    fn simulation() -> Simulation {
        let (_, strands) = groom();
        Simulation {
            guides: Strands {
                uvs: Vec::new(),
                colors: Vec::new(),
                ..strands
            },
            scalp: Scalp {
                points: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                triangles: vec![[0, 1, 2]],
                skin: vec![Influence::default(); 3],
            },
        }
    }

    #[test]
    fn round_trips() {
        let (mut info, strands) = groom();
        let blob = strands.to_bytes(&mut info.header);
        let read = GroomInfo::parse(&info.to_bytes()).unwrap();
        assert_eq!(read.sections, info.sections);
        assert_eq!(
            read.sections
                .iter()
                .map(GroomSection::segments)
                .sum::<u32>(),
            4
        );
        let h = &read.header;
        assert!(h.per_vertex(h.colors) && !h.per_vertex(h.uvs) && !h.per_vertex(h.skin));
        assert_eq!(Strands::parse(&read, &blob).unwrap(), strands);

        let simulation = simulation();
        let bytes = simulation.to_bytes();
        assert_eq!(Simulation::parse(&bytes).unwrap(), simulation);
    }

    #[test]
    fn bad_blobs_are_errors() {
        let (info, strands) = groom();
        let mut gap = info.clone();
        gap.sections[1].strands.first = 1;
        assert!(GroomInfo::parse(&gap.to_bytes()).is_err());
        let mut short = info.clone();
        short.header.uvs.count = 2;
        assert!(GroomInfo::parse(&short.to_bytes()).is_err());

        let mut header = info.header;
        let good = strands.to_bytes(&mut header);
        for n in 0..good.len() {
            assert!(Strands::check(&info, &good[..n]).is_err(), "{n} bytes");
        }
        let mut single = strands;
        single.strands[1] = 1;
        assert!(Strands::check(&info, &single.to_bytes(&mut header)).is_err());

        let mut lone = simulation();
        lone.guides.strands[1] = 1;
        assert!(Simulation::parse(&lone.to_bytes()).is_err());
        let mut far = simulation();
        far.scalp.triangles[0][2] = 3;
        assert!(Simulation::parse(&far.to_bytes()).is_err());
    }
}
