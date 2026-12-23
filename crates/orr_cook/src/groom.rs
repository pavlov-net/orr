//! Grooms ([`orr_pack::groom`]) from a model's strands: a section per material, its strands in
//! Morton order of their roots, so that what is drawn and traced together lies together.

use orr_math::Vec3;
use orr_pack::groom::{
    GroomHeader, GroomInfo, GroomSection, Influence, Scalp, Simulation, StrandVertex, Strands,
};
use orr_pack::instance::{POSITION_BITS, morton};
use orr_pack::{Aabb, Span};

use crate::import::grown;
use crate::key::Key;
use crate::shading::stream_holds;

/// The strands of a model.
#[derive(Default)]
pub(crate) struct GroomData {
    pub(crate) strands: StrandData,
    /// The strands that a simulation moves for the others to follow, all of section 0.
    pub(crate) guides: StrandData,
    pub(crate) scalp: Scalp,
}

/// Strands in the order their source has them.
#[derive(Default)]
pub(crate) struct StrandData {
    /// Per strand its section and how many vertices it has, two or more.
    pub(crate) strands: Vec<[u32; 2]>,
    pub(crate) vertices: Vec<StrandVertex>,
    /// Per vertex, top-left origin; empty for guides.
    pub(crate) uvs: Vec<[f32; 2]>,
    /// The vertex color stream per vertex, if a material reads it.
    pub(crate) colors: Option<Vec<[f32; 4]>>,
    /// The joints that pose each vertex, if a skeleton does.
    pub(crate) skin: Option<Vec<Influence>>,
}

impl GroomData {
    /// `key` with what the cook of the strands reads.
    pub(crate) fn hash(&self, key: Key) -> Key {
        let key = self.guides.hash(self.strands.hash(key));
        let scalp = &self.scalp;
        key.bytes(bytemuck::cast_slice(&scalp.points))
            .bytes(bytemuck::cast_slice(&scalp.triangles))
            .bytes(bytemuck::cast_slice(&scalp.skin))
    }

    /// Whether it has no strands.
    pub(crate) fn is_empty(&self) -> bool {
        self.strands.strands.is_empty() && self.guides.strands.is_empty()
    }

    /// The vertices of its strands and guides.
    pub(crate) fn vertices(&self) -> impl Iterator<Item = &StrandVertex> {
        self.strands.vertices.iter().chain(&self.guides.vertices)
    }

    /// Bytes its strands hold, about.
    pub(crate) fn size(&self) -> u64 {
        self.strands.size() + self.guides.size()
    }
}

impl StrandData {
    fn hash(&self, key: Key) -> Key {
        let Self {
            strands,
            vertices,
            uvs,
            colors,
            skin,
        } = self;
        key.bytes(bytemuck::cast_slice(strands))
            .bytes(bytemuck::cast_slice(vertices))
            .bytes(bytemuck::cast_slice(uvs))
            .bytes(colors.as_deref().map_or_default(bytemuck::cast_slice))
            .bytes(skin.as_deref().map_or_default(bytemuck::cast_slice))
    }

    /// Drops the vertices from `first` on.
    pub(crate) fn truncate(&mut self, first: usize) {
        self.vertices.truncate(first);
        self.uvs.truncate(first);
        if let Some(c) = &mut self.colors {
            c.truncate(first);
        }
        if let Some(s) = &mut self.skin {
            s.truncate(first);
        }
    }

    fn size(&self) -> u64 {
        let vertex = size_of::<StrandVertex>()
            + size_of::<[f32; 2]>()
            + self.colors.as_ref().map_or(0, |_| size_of::<[f32; 4]>())
            + self.skin.as_ref().map_or(0, |_| size_of::<Influence>());
        (self.vertices.len() * vertex + self.strands.len() * size_of::<[u32; 2]>()) as u64
    }

    /// Its strands as an entry holds them, and their sections.
    fn laid(&self) -> Result<(Strands, Vec<GroomSection>), String> {
        let total = self.vertices.len();
        u32::try_from(total).map_err(|_| format!("{total} strand vertices, past a u32"))?;
        let finite = |v: &StrandVertex| {
            Vec3::from(v.position).is_finite() && v.radius.is_finite() && v.radius >= 0.0
        };
        let mut uvs = self.uvs.as_flattened().iter();
        if !self.vertices.iter().all(finite) || !uvs.all(|x| x.is_finite()) {
            return Err("a strand vertex that is not finite, or of negative radius".into());
        }
        let mut colors = self.colors.iter().flatten().flatten();
        if !colors.all(|&x| stream_holds(x)) {
            return Err("a vertex color past what the stream's half floats hold".into());
        }

        let mut next = 0;
        let ranges = self.strands.iter().map(|&[_, count]| {
            let first = next;
            next += count as usize;
            first..next
        });
        let ranges: Vec<std::ops::Range<usize>> = ranges.collect();
        let root = |s: usize| self.vertices[ranges[s].start].position;
        let mut roots = Aabb::EMPTY;
        (0..ranges.len()).for_each(|s| roots.extend(root(s)));
        let min = roots.min.map(f64::from);
        let across = (0..3).map(|k| f64::from(roots.max[k]) - min[k]);
        let across = across.fold(f64::MIN_POSITIVE, f64::max);
        let cells = f64::from((1u32 << POSITION_BITS) - 1);
        let cell = |s: usize| {
            let at = root(s);
            morton([0, 1, 2].map(|k| ((f64::from(at[k]) - min[k]) / across * cells) as u32))
        };
        let mut order: Vec<usize> = (0..ranges.len()).collect();
        order.sort_by_cached_key(|&s| (self.strands[s][0], cell(s)));

        let mut out = Strands {
            strands: Vec::with_capacity(order.len() + 1),
            vertices: Vec::with_capacity(total),
            uvs: per_strand_or_vertex(&self.uvs, &ranges, &order),
            colors: Vec::new(),
            skin: per_strand_or_vertex(self.skin.as_deref().unwrap_or_default(), &ranges, &order),
        };
        out.strands.push(0);
        let empty = GroomSection {
            bounds: Aabb::EMPTY,
            strands: Span::default(),
            vertices: Span::default(),
        };
        let sections = self.strands.iter().map(|s| s[0] as usize + 1).max();
        let mut sections = vec![empty; sections.unwrap_or(0)];
        for &s in &order {
            let r = ranges[s].clone();
            let section = &mut sections[self.strands[s][0] as usize];
            for v in &self.vertices[r.clone()] {
                let point = Aabb {
                    min: v.position,
                    max: v.position,
                };
                section.bounds.union(&grown(&point, v.radius.into()));
            }
            section.strands.count += 1;
            section.vertices.count += r.len() as u32;
            out.vertices.extend(&self.vertices[r.clone()]);
            if let Some(c) = &self.colors {
                let half = |c: &[f32; 4]| c.map(|x| half::f16::from_f32(x).to_bits());
                out.colors.extend(c[r].iter().map(half));
            }
            out.strands.push(out.vertices.len() as u32);
        }
        let (mut strand, mut vertex) = (0, 0);
        for s in &mut sections {
            (s.strands.first, s.vertices.first) = (strand, vertex);
            strand += s.strands.count;
            vertex += s.vertices.count;
        }
        Ok((out, sections))
    }
}

/// `table`, a value per vertex of the strands at `ranges`, in the `order` of the strands: one per
/// strand where it changes along none.
fn per_strand_or_vertex<T: Copy + PartialEq>(
    table: &[T],
    ranges: &[std::ops::Range<usize>],
    order: &[usize],
) -> Vec<T> {
    if table.is_empty() {
        return Vec::new();
    }
    let whole = ranges.iter().all(|r| {
        let strand = &table[r.clone()];
        strand.iter().all(|x| *x == strand[0])
    });
    let of = |&s: &usize| match whole {
        true => ranges[s].start..ranges[s].start + 1,
        false => ranges[s].clone(),
    };
    order
        .iter()
        .map(of)
        .flat_map(|r| &table[r])
        .copied()
        .collect()
}

/// The blobs of a groom entry.
pub(crate) struct Cooked {
    pub(crate) info: Vec<u8>,
    pub(crate) strands: Vec<u8>,
    pub(crate) simulation: Option<Vec<u8>>,
}

pub(crate) fn cook(g: &GroomData) -> Result<Cooked, String> {
    let (strands, sections) = g.strands.laid()?;
    let mut bounds = Aabb::EMPTY;
    sections.iter().for_each(|s| bounds.union(&s.bounds));
    let mut info = GroomInfo {
        header: GroomHeader {
            bounds,
            ..bytemuck::Zeroable::zeroed()
        },
        sections,
    };
    let strands = strands.to_bytes(&mut info.header);
    let simulation = Simulation {
        guides: g.guides.laid()?.0,
        scalp: g.scalp.clone(),
    };
    let moved = !g.guides.strands.is_empty() || !g.scalp.points.is_empty();
    Ok(Cooked {
        info: info.to_bytes(),
        strands,
        simulation: moved.then(|| simulation.to_bytes()),
    })
}
