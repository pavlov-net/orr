//! Plants from SpeedTree's raw XML export (`SpeedTreeRaw`): branches as they stand, and twigs and
//! leaves as references that place shared meshes, every piece on a bone.
//!
//! The file is in meters with z up and does not state its handedness, which differs from one
//! export to another. Its closed tubes tell, since their triangles wind counter-clockwise seen from
//! outside in the space they were made in: a file whose tubes wind the other way is mirrored.

use std::collections::{HashMap, HashSet};
use std::num::ParseFloatError;
use std::path::Path;
use std::str::FromStr;

use orr::math::{DAffine3, DQuat, DVec3, Vec2, Vec3};
use orr::pack::Span;
use orr::pack::skeleton::NO_PARENT;
use orr_cook::{MeshCopies, MeshInput, MeshJoints, MeshParts};
use roxmltree::{Document, Node, ParsingOptions};

/// A plant, in meters with y up and x as in the file.
pub struct SpeedTree {
    pub materials: Vec<TreeMaterial>,
    bones: Vec<Bone>,
    branches: Vec<Branch>,
    meshes: Vec<LeafMesh>,
    leaves: Vec<Leaf>,
}

/// A material's maps, by their names in the file (`Color`, `Normal`, `Roughness`), as file names
/// beside it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeMaterial {
    id: u32,
    pub maps: HashMap<String, String>,
    /// Leaves; bark otherwise.
    pub two_sided: bool,
}

struct Bone {
    id: u32,
    parent: Option<u32>,
    start: Vec3,
}

#[derive(Default)]
struct Shape {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
}

struct Branch {
    material: u32,
    shape: Shape,
    /// Per vertex, its bone's id.
    bones: Vec<u32>,
}

struct LeafMesh {
    id: u32,
    material: u32,
    shape: Shape,
}

struct Leaf {
    mesh: u32,
    bone: u32,
    placement: DAffine3,
}

type Result<T> = std::result::Result<T, String>;

fn child<'a, 'd>(n: Node<'a, 'd>, tag: &str) -> Result<Node<'a, 'd>> {
    n.children()
        .find(|c| c.has_tag_name(tag))
        .ok_or_else(|| format!("{} has no {tag}", n.tag_name().name()))
}

fn all<'a, 'd>(n: Node<'a, 'd>, tag: &str) -> impl Iterator<Item = Node<'a, 'd>> {
    n.children().filter(move |c| c.has_tag_name(tag))
}

/// The numbers `tag` lists in `n`.
fn list<T: FromStr<Err = ParseFloatError>>(n: Node<'_, '_>, tag: &str) -> Result<Vec<T>> {
    child(n, tag)?
        .text()
        .unwrap_or_default()
        .split_ascii_whitespace()
        .map(|v| v.parse().map_err(|e| format!("{tag} {v}: {e}")))
        .collect()
}

/// [`list`] of ids, which the format writes as decimals.
fn ids(n: Node<'_, '_>, tag: &str) -> Result<Vec<u32>> {
    Ok(list::<f64>(n, tag)?.into_iter().map(|v| v as u32).collect())
}

fn vectors(n: Node<'_, '_>, tags: [&str; 3]) -> Result<Vec<Vec3>> {
    let [x, y, z] = tags.map(|t| list(n, t));
    let (y, z) = (y?, z?);
    let rows = x?.into_iter().zip(y).zip(z);
    Ok(rows.map(|((x, y), z)| Vec3::new(x, y, z)).collect())
}

/// Uvs with v up, as the file states them, turned to run down the image.
fn uvs(n: Node<'_, '_>) -> Result<Vec<Vec2>> {
    let (u, v) = (list::<f32>(n, "TexcoordU")?, list::<f32>(n, "TexcoordV")?);
    let pairs = u.into_iter().zip(v);
    Ok(pairs.map(|(u, v)| Vec2::new(u, 1.0 - v)).collect())
}

fn attribute<T: FromStr>(n: Node<'_, '_>, name: &str) -> Result<T> {
    let v = n
        .attribute(name)
        .ok_or_else(|| format!("{} has no {name}", n.tag_name().name()))?;
    let bad = |_| format!("{} {name} {v}", n.tag_name().name());
    v.parse().map_err(bad)
}

/// A position's bits, one value for either zero.
fn key(p: Vec3) -> [u32; 3] {
    (p + Vec3::ZERO).to_array().map(f32::to_bits)
}

impl Shape {
    /// How many of the shape's connected pieces are closed tubes, open at most at their ends, that
    /// wind counter-clockwise seen from outside, less those that wind clockwise.
    fn winding(&self) -> i32 {
        let mut points: HashMap<[u32; 3], u32> = HashMap::new();
        let place: Vec<u32> = (self.positions.iter())
            .map(|&p| {
                let next = points.len() as u32;
                *points.entry(key(p)).or_insert(next)
            })
            .collect();
        let mut piece: Vec<u32> = (0..points.len() as u32).collect();
        fn find(piece: &mut [u32], mut i: u32) -> u32 {
            while piece[i as usize] != i {
                piece[i as usize] = piece[piece[i as usize] as usize];
                i = piece[i as usize];
            }
            i
        }
        let mut edges = HashSet::new();
        for t in self.indices.as_chunks::<3>().0 {
            let t = t.map(|i| place[i as usize]);
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                edges.insert((a, b));
                let (a, b) = (find(&mut piece, a), find(&mut piece, b));
                piece[b as usize] = a;
            }
        }
        #[derive(Default)]
        struct Piece {
            edges: u32,
            open: u32,
            volume: f64,
            origin: Option<DVec3>,
        }
        let mut pieces: HashMap<u32, Piece> = HashMap::new();
        for &(a, b) in &edges {
            let p = pieces.entry(find(&mut piece, a)).or_default();
            p.edges += 1;
            p.open += u32::from(!edges.contains(&(b, a)));
        }
        for t in self.indices.as_chunks::<3>().0 {
            let p = pieces
                .entry(find(&mut piece, place[t[0] as usize]))
                .or_default();
            let at = t.map(|i| self.positions[i as usize].as_dvec3());
            let o = *p.origin.get_or_insert(at[0]);
            p.volume += (at[0] - o).dot((at[1] - o).cross(at[2] - o));
        }
        (pieces.values())
            .filter(|p| p.open * 8 <= p.edges && p.volume != 0.0)
            .map(|p| if p.volume > 0.0 { 1 } else { -1 })
            .sum()
    }

    /// Fills in the normals: per vertex the mean of its triangles', then of those of the vertices
    /// that stand on the same point within 60 degrees of it, which uv seams split.
    fn smooth(&mut self) {
        let mut normals = vec![Vec3::ZERO; self.positions.len()];
        for t in self.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| self.positions[i as usize]);
            let n = (b - a).cross(c - a).normalize_or_zero();
            for &i in t {
                normals[i as usize] += n;
            }
        }
        for n in &mut normals {
            *n = n.normalize_or(Vec3::Y);
        }
        let mut points: HashMap<[u32; 3], Vec<u32>> = HashMap::new();
        for (i, &p) in self.positions.iter().enumerate() {
            points.entry(key(p)).or_default().push(i as u32);
        }
        self.normals.clone_from(&normals);
        for split in points.values().filter(|s| s.len() > 1) {
            for &i in split {
                let own = normals[i as usize];
                let alike = split.iter().map(|&j| normals[j as usize]);
                let sum: Vec3 = alike.filter(|n| n.dot(own) >= 0.5).sum();
                self.normals[i as usize] = sum.normalize();
            }
        }
    }

    fn map(&mut self, f: impl Fn(Vec3) -> Vec3) {
        self.positions.iter_mut().for_each(|p| *p = f(*p));
    }
}

impl SpeedTree {
    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let options = ParsingOptions {
            nodes_limit: u32::MAX,
            ..ParsingOptions::default()
        };
        let doc = Document::parse_with_options(text, options).map_err(|e| e.to_string())?;
        let root = doc.root_element();

        let mut materials = Vec::new();
        for m in all(child(root, "Materials")?, "Material") {
            let mut maps = HashMap::new();
            for map in all(m, "Map") {
                if let Some(file) = map.attribute("File") {
                    maps.insert(attribute(map, "Name")?, file.to_owned());
                }
            }
            materials.push(TreeMaterial {
                id: attribute(m, "ID")?,
                maps,
                two_sided: m.attribute("TwoSided") == Some("1"),
            });
        }

        let mut meshes = Vec::new();
        for m in all(child(root, "Meshes")?, "Mesh") {
            // The first level of detail is the whole mesh.
            let lod = child(m, "LOD")?;
            let vertices = child(lod, "Vertices")?;
            meshes.push(LeafMesh {
                id: attribute(m, "ID")?,
                material: attribute(m, "Material")?,
                shape: Shape {
                    positions: vectors(vertices, ["X", "Y", "Z"])?,
                    uvs: uvs(vertices)?,
                    indices: ids(lod, "TriangleIndices")?,
                    ..Shape::default()
                },
            });
        }

        let mut bones = Vec::new();
        for b in all(child(root, "Bones")?, "Bone") {
            let [x, y, z] = ["StartX", "StartY", "StartZ"].map(|a| attribute(b, a));
            let parent: i64 = attribute(b, "ParentID")?;
            bones.push(Bone {
                id: attribute(b, "ID")?,
                parent: u32::try_from(parent).ok(),
                start: Vec3::new(x?, y?, z?),
            });
        }

        let mut branches = Vec::new();
        let mut leaves = Vec::new();
        for object in all(child(root, "Objects")?, "Object") {
            if let Ok(points) = child(object, "Points") {
                let points = vectors(points, ["X", "Y", "Z"])?;
                let vertices = child(object, "Vertices")?;
                let (bone, uv) = (ids(vertices, "BoneID")?, uvs(vertices)?);
                for t in all(object, "Triangles") {
                    let mut b = Branch {
                        material: attribute(t, "Material")?,
                        shape: Shape::default(),
                        bones: Vec::new(),
                    };
                    let mut made = HashMap::new();
                    let corners = ids(t, "PointIndices")?;
                    for corner in corners.into_iter().zip(ids(t, "VertexIndices")?) {
                        b.shape.indices.push(*made.entry(corner).or_insert_with(|| {
                            let (p, v) = (corner.0 as usize, corner.1 as usize);
                            b.shape.positions.push(points[p]);
                            b.shape.uvs.push(uv[v]);
                            b.bones.push(bone[v]);
                            b.bones.len() as u32 - 1
                        }));
                    }
                    branches.push(b);
                }
            }
            for l in all(object, "LeafReferences") {
                let at = vectors(l, ["X", "Y", "Z"])?;
                let axis = vectors(l, ["RotAxisX", "RotAxisY", "RotAxisZ"])?;
                let (angle, scale) = (list::<f32>(l, "RotAngle")?, list::<f32>(l, "Scale")?);
                let (mesh, bone) = (ids(l, "MeshID")?, ids(l, "BoneID")?);
                for i in 0..at.len() {
                    let axis = axis[i].as_dvec3().normalize_or(DVec3::Z);
                    leaves.push(Leaf {
                        mesh: mesh[i],
                        bone: bone[i],
                        placement: DAffine3::from_scale_rotation_translation(
                            DVec3::splat(scale[i].into()),
                            DQuat::from_axis_angle(axis, f64::from(angle[i]).to_radians()),
                            at[i].as_dvec3(),
                        ),
                    });
                }
            }
        }

        let mut tree = Self {
            materials,
            bones,
            branches,
            meshes,
            leaves,
        };
        tree.stand();
        Ok(tree)
    }

    /// Turns z up into y up, a mirrored file's by a mirror, and gives every shape its normals.
    fn stand(&mut self) {
        let shapes =
            (self.branches.iter().map(|b| &b.shape)).chain(self.meshes.iter().map(|m| &m.shape));
        let mirrored = shapes.map(Shape::winding).sum::<i32>() < 0;
        let side = if mirrored { 1.0 } else { -1.0 };
        let turn = |p: Vec3| Vec3::new(p.x, p.z, side * p.y);
        for shape in (self.branches.iter_mut().map(|b| &mut b.shape))
            .chain(self.meshes.iter_mut().map(|m| &mut m.shape))
        {
            shape.map(turn);
            shape.smooth();
        }
        for b in &mut self.bones {
            b.start = turn(b.start);
        }
        let turn = DAffine3::from_cols(DVec3::X, DVec3::Z * f64::from(side), DVec3::Y, DVec3::ZERO);
        for l in &mut self.leaves {
            l.placement = turn * l.placement * turn.inverse();
        }
    }

    /// The plant as a mesh to cook, its leaves copies of the meshes they place, and per section
    /// its material's index. Part value 0 is a joint at the plant's root from which the first
    /// bones hang; bone `i` is value `i + 1`.
    pub fn mesh(&self) -> Result<(MeshInput, Vec<usize>)> {
        let mut value = HashMap::new();
        let mut parents = vec![NO_PARENT];
        let mut pivots = vec![Vec3::ZERO];
        for b in &self.bones {
            let parent = match b.parent {
                None => 0,
                Some(p) => *value
                    .get(&p)
                    .ok_or_else(|| format!("bone {} comes before its parent {p}", b.id))?,
            };
            value.insert(b.id, parents.len() as u16);
            parents.push(parent);
            pivots.push(b.start);
        }
        let joint = |bone: u32| {
            let found = value.get(&bone);
            found.copied().ok_or_else(|| format!("no bone {bone}"))
        };
        let meshes: HashMap<u32, &LeafMesh> = self.meshes.iter().map(|m| (m.id, m)).collect();
        let mesh = |leaf: &Leaf| {
            let found = meshes.get(&leaf.mesh);
            found
                .copied()
                .ok_or_else(|| format!("no mesh {}", leaf.mesh))
        };

        let placed = self.leaves.iter().map(mesh).collect::<Result<Vec<_>>>()?;
        let shapes =
            (self.branches.iter().map(|b| &b.shape)).chain(placed.iter().map(|m| &m.shape));
        let (vertices, indices) = shapes.fold((0, 0), |(v, i), s| {
            (v + s.positions.len(), i + s.indices.len())
        });
        let mut m = MeshInput {
            positions: Vec::with_capacity(vertices),
            normals: Vec::with_capacity(vertices),
            uvs: Some(Vec::with_capacity(vertices)),
            indices: Vec::with_capacity(indices),
            ..MeshInput::default()
        };
        let mut values = Vec::with_capacity(vertices);
        let mut of = Vec::with_capacity(vertices);
        let mut materials = Vec::new();
        let append = |m: &mut MeshInput, s: &Shape, at: Option<&DAffine3>| {
            let base = m.positions.len() as u32;
            match at {
                None => {
                    m.positions.extend_from_slice(&s.positions);
                    m.normals.extend_from_slice(&s.normals);
                }
                Some(a) => {
                    let turn = a.to_scale_rotation_translation().1;
                    let place = |p: &Vec3| a.transform_point3(p.as_dvec3()).as_vec3();
                    m.positions.extend(s.positions.iter().map(place));
                    let turned = |n: &Vec3| (turn * n.as_dvec3()).as_vec3();
                    m.normals.extend(s.normals.iter().map(turned));
                }
            }
            m.uvs.get_or_insert_default().extend_from_slice(&s.uvs);
            m.indices.extend(s.indices.iter().map(|i| base + i));
        };
        for (i, material) in self.materials.iter().enumerate() {
            let first = m.indices.len() as u32;
            for b in self.branches.iter().filter(|b| b.material == material.id) {
                append(&mut m, &b.shape, None);
                for &bone in &b.bones {
                    values.push(joint(bone)?);
                }
                of.resize(values.len(), MeshCopies::NONE);
            }
            for (copy, (leaf, mesh)) in self.leaves.iter().zip(&placed).enumerate() {
                if mesh.material == material.id {
                    append(&mut m, &mesh.shape, Some(&leaf.placement));
                    values.resize(m.positions.len(), joint(leaf.bone)?);
                    of.resize(m.positions.len(), copy as u32);
                }
            }
            let count = m.indices.len() as u32 - first;
            if count > 0 {
                m.sections.push(Span { first, count });
                materials.push(i);
            }
        }
        m.parts = Some(MeshParts {
            values,
            count: parents.len() as u16,
            joints: Some(MeshJoints { parents, pivots }),
            copies: Some(MeshCopies {
                of,
                sources: self.leaves.iter().map(|l| l.mesh).collect(),
                placements: self.leaves.iter().map(|l| l.placement).collect(),
            }),
            ..MeshParts::default()
        });
        Ok((m, materials))
    }
}
