//! Cooked grooms, ready for Jolt to simulate.

use std::array;

use jolt::{
    GpuGroom, Groom, GroomSettings, HairVertex, JointWeight, ObjectLayer, Scalp, ScalpSkin,
};
use orr::gpu::Device;
use orr::math::{Mat4, Vec3};
use orr::pack::groom::{self, GroomInfo, Influence, Strands};
use orr::pack::mesh::unorm16;
use orr::pack::{Aabb, Archive, AssetId, Class};

use super::device::{Allocator, Buffer};
use super::hulls;
use crate::{Result, asset};

/// The most points that Jolt takes for a strand.
const MOST_POINTS: usize = 255;

/// How far the corners of the triangle that holds a root are from it, in m. The triangles of roots
/// next to each other shouldn't touch, and shorter edges leave less precision for how it turns.
const HOLD: f32 = 1e-3;

/// How far a strand can be from the closest guide of its section, in m, before some of those around
/// it are simulated too. It would swing with something else beyond that.
const REACH: f32 = 0.03;

/// How a [`HairAsset`] is simulated.
#[derive(Clone, Debug)]
pub struct HairDesc {
    /// The size that the hair is shown at, as a multiple of that in the groom's model.
    pub scale: f32,
    /// Jolt's own settings. The [`materials`](GroomSettings::materials) are either one for all of
    /// the hair, or one for each section of the groom.
    ///
    /// The [`strand_materials`](GroomSettings::strand_materials) and the
    /// [`scalp`](GroomSettings::scalp) come from the groom instead. Hair collides with nothing if the
    /// world of the simulation doesn't have its [`layer`](GroomSettings::layer).
    pub settings: GroomSettings,
}

impl Default for HairDesc {
    /// Human hair at its own size.
    fn default() -> Self {
        Self {
            scale: 1.0,
            settings: GroomSettings::default(),
        }
    }
}

/// The hair of a cooked model as Jolt simulates it. Show it on any number of characters with
/// [`Simulation::show_hair`](crate::Simulation::show_hair).
///
/// Jolt simulates the guides that the source has for the groom. Where a section has none within
/// 3 cm, it simulates a share of the strands
/// ([`HairMaterial::simulated_fraction`](jolt::HairMaterial::simulated_fraction)). Every strand
/// follows the three of its section's that grow closest to it.
pub struct HairAsset {
    pub(super) gpu: Device,
    pub(super) groom: GpuGroom<Buffer>,
    pub(super) vertices: u32,
    pub(super) sections: usize,
    pub(super) scale: f32,
    /// The joints of the skeleton that move the roots, as Jolt numbers them, the one that moves the
    /// most of them first.
    pub(super) joints: Vec<u32>,
    /// Holds what the hair can collide with.
    pub(super) bounds: Aabb,
    /// What it collides with in the world of a simulation.
    pub(super) layer: ObjectLayer,
}

impl HairAsset {
    /// Reads the groom entry `id` of `archive`. `id` is that of
    /// [`ModelName::groom`](orr::pack::names::ModelName::groom).
    ///
    /// Large grooms take a while, so run this on a thread that you lend to orr's loading side, as
    /// with [`PhysicsAsset::load`](crate::PhysicsAsset::load).
    pub fn load(gpu: &Device, archive: &Archive, id: AssetId, desc: &HairDesc) -> Result<Self> {
        let blobs = asset::read_all(archive, id, Class::Groom)?;
        let info = GroomInfo::parse(&blobs[0])?;
        let strands = Strands::parse(&info, &blobs[1])?;
        let simulation = match blobs.get(2) {
            Some(blob) => groom::Simulation::parse(blob)?,
            None => groom::Simulation::default(),
        };
        let guides = Guides::new(&info, &strands, &simulation.guides, desc);
        let (groom, joints) = simulated(&info, &strands, &guides, desc)?;
        Ok(Self {
            gpu: gpu.clone(),
            groom: GpuGroom::new(&mut Allocator(gpu), groom)?,
            vertices: strands.vertices.len() as u32,
            sections: info.sections.len(),
            scale: desc.scale,
            joints,
            bounds: guides.bounds(desc.settings.bounds_padding),
            layer: desc.settings.layer,
        })
    }
}

/// What Jolt simulates, and the joints of its scalp.
fn simulated(
    info: &GroomInfo,
    strands: &Strands,
    guides: &Guides,
    desc: &HairDesc,
) -> Result<(Groom, Vec<u32>)> {
    let joints = guides.joints();
    let settings = GroomSettings {
        strand_materials: match desc.settings.materials.len() {
            1 => Vec::new(),
            _ => guides.all.iter().map(|guide| guide.section as u8).collect(),
        },
        scalp: (!joints.is_empty()).then(|| guides.scalp(&joints)),
        layer: hulls::LAYER,
        ..desc.settings.clone()
    };
    let points = guides.all.iter().map(|guide| &*guide.points);
    let points = points.collect::<Vec<_>>();
    let vertices = guides.followers(info, strands, desc.scale);
    Ok((Groom::with_guides(&points, &vertices, &settings)?, joints))
}

/// The strands that Jolt simulates.
struct Guides {
    all: Vec<Guide>,
}

struct Guide {
    points: Vec<Vec3>,
    section: u32,
    /// The joints that move its root, if any do.
    skin: Influence,
}

impl Guide {
    /// Strand `index` of `strands`, unless it has no length.
    fn new(strands: &Strands, index: usize, section: u32, scale: f32) -> Option<Self> {
        let points = points(strands, index).map(|point| point * scale);
        let mut points = points.collect::<Vec<_>>();
        points.dedup();
        let last = points.len() - 1;
        if last >= MOST_POINTS {
            let picks = 0..MOST_POINTS;
            points = picks
                .map(|i| points[i * last / (MOST_POINTS - 1)])
                .collect();
        }
        let root = strands.strands[index] as usize;
        let guide = Self {
            points,
            section,
            skin: strands.influence(index, root).copied().unwrap_or_default(),
        };
        (last > 0).then_some(guide)
    }
}

impl Guides {
    /// Those of the source, and some of the strands that are far from those of their section.
    fn new(info: &GroomInfo, strands: &Strands, cooked: &Strands, desc: &HairDesc) -> Self {
        let mut sections = info.sections.iter().map(|_| Vec::new()).collect::<Vec<_>>();
        if cooked.strands.len() > 1 {
            // A guide moves like the strands around it.
            let roots = (0..strands.strands.len() - 1).map(|strand| root(strands, strand));
            let roots = Nearest::new(roots.zip(0..));
            for guide in 0..cooked.strands.len() - 1 {
                let [Some(near)] = roots.to(root(cooked, guide)) else {
                    continue;
                };
                let section = info
                    .sections
                    .partition_point(|section| section.strands.range().end <= near as usize);
                sections[section].extend(Guide::new(cooked, guide, section as u32, desc.scale));
            }
        }
        for (section, guides) in sections.iter_mut().enumerate() {
            let more = picked(info, strands, section, guides, desc);
            guides.extend(more);
        }
        Self {
            all: sections.into_iter().flatten().collect(),
        }
    }

    /// Around all of them, by `padding`.
    fn bounds(&self, padding: Vec3) -> Aabb {
        let mut bounds = Aabb::EMPTY;
        for point in self.all.iter().flat_map(|guide| &guide.points) {
            bounds.extend((point - padding).to_array());
            bounds.extend((point + padding).to_array());
        }
        bounds
    }

    /// The joints that move the roots, the one that moves the most of them first.
    fn joints(&self) -> Vec<u32> {
        let mut moved = Vec::<(u32, u64)>::new();
        for influence in self.all.iter().map(|guide| guide.skin) {
            for (&joint, &weight) in influence.joints.iter().zip(&influence.weights) {
                let (joint, weight) = (u32::from(joint), u64::from(weight));
                match moved.iter_mut().find(|(of, _)| *of == joint) {
                    Some((_, sum)) => *sum += weight,
                    None if weight > 0 => moved.push((joint, weight)),
                    None => {}
                }
            }
        }
        moved.sort_by_key(|&(joint, weight)| (std::cmp::Reverse(weight), joint));
        moved.into_iter().map(|(joint, _)| joint).collect()
    }

    /// A triangle around each root that `joints` move by skinning matrices.
    fn scalp(&self, joints: &[u32]) -> Scalp {
        let corners = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(-0.5, 0.75f32.sqrt(), 0.0),
            Vec3::new(-0.5, -0.75f32.sqrt(), 0.0),
        ];
        let around = |guide: &Guide| corners.map(|corner| guide.points[0] + corner * HOLD);
        let vertices = self.all.iter().flat_map(around);
        let weights = self.all.iter().flat_map(|guide| {
            let weights: [_; 4] = array::from_fn(|i| {
                let joint = u32::from(guide.skin.joints[i]);
                JointWeight {
                    // A joint that isn't among them has no weight here.
                    joint: joints.iter().position(|&of| of == joint).unwrap_or(0) as u32,
                    weight: unorm16(guide.skin.weights[i]),
                }
            });
            [weights; 3]
        });
        Scalp {
            vertices: vertices.map(|vertex| vertex.to_array()).collect(),
            triangles: (0..self.all.len() as u32)
                .map(|guide| [0, 1, 2].map(|corner| 3 * guide + corner))
                .collect(),
            skin: Some(ScalpSkin {
                inverse_binds: vec![Mat4::IDENTITY.to_cols_array(); joints.len()],
                weights: weights.flatten().collect(),
            }),
        }
    }

    /// The vertices of all strands, each following the closest vertex of each of its strand's
    /// guides.
    fn followers(&self, info: &GroomInfo, strands: &Strands, scale: f32) -> Vec<HairVertex> {
        let firsts = self.all.iter().scan(0, |at, guide| {
            let first = *at;
            *at += guide.points.len() as u32;
            Some(first)
        });
        let firsts = firsts.collect::<Vec<_>>();
        let closest = |guide: u32, at: Vec3| {
            let points = self.all[guide as usize].points.iter().zip(0..);
            let distances = points.map(|(point, index)| (point.distance_squared(at), index));
            let (_, index) = distances
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .expect("two points");
            firsts[guide as usize] + index
        };
        let mut vertices = Vec::with_capacity(strands.vertices.len());
        for (section, index) in info.sections.iter().zip(0..) {
            // Strands without any have no length, and can follow those of another section.
            let any = !self.all.iter().any(|guide| guide.section == index);
            let guides = self.all.iter().zip(0..);
            let guides = guides.filter(|(guide, _)| any || guide.section == index);
            let roots = Nearest::new(guides.map(|(guide, index)| (guide.points[0], index)));
            for strand in section.strands.range() {
                let near: [_; 3] = roots.to(root(strands, strand) * scale);
                vertices.extend(points(strands, strand).map(|point| {
                    let at = point * scale;
                    HairVertex {
                        position: at.to_array(),
                        guides: near.map(|guide| guide.map(|guide| closest(guide, at))),
                    }
                }));
            }
        }
        vertices
    }
}

/// Some of the strands of `section` that are far from all of its `guides`, for the others there to
/// follow.
fn picked(
    info: &GroomInfo,
    strands: &Strands,
    section: usize,
    guides: &[Guide],
    desc: &HairDesc,
) -> Vec<Guide> {
    let roots = Nearest::new(guides.iter().map(|guide| guide.points[0]).zip(0..));
    let far = |&strand: &usize| {
        let at = root(strands, strand) * desc.scale;
        let [near] = roots.to(at);
        near.is_none_or(|near| guides[near as usize].points[0].distance(at) > REACH)
    };
    let far = info.sections[section].strands.range().filter(far);
    let far = far.collect::<Vec<_>>();
    let materials = &desc.settings.materials;
    let material = materials.get(section).or_else(|| materials.first());
    let share = material.map_or(1.0, |material| material.simulated_fraction);
    let picks = (far.len() as f32 * share).ceil() as usize;
    let picks = picks.max(1).min(far.len());
    // Strands next to each other in a section are close to each other on the scalp too. The share
    // bounds the cost, so a patch of only a few strands can go without one.
    let start = |pick| pick * far.len() / picks;
    let picks = (0..picks).filter_map(|pick| {
        let mut around = far[start(pick)..start(pick + 1)].iter();
        around.find_map(|&strand| Guide::new(strands, strand, section as u32, desc.scale))
    });
    picks.collect()
}

fn points(strands: &Strands, index: usize) -> impl Iterator<Item = Vec3> {
    let vertices = strands.strands[index] as usize..strands.strands[index + 1] as usize;
    let vertices = strands.vertices[vertices].iter();
    vertices.map(|vertex| vertex.position.into())
}

fn root(strands: &Strands, index: usize) -> Vec3 {
    strands.vertices[strands.strands[index] as usize]
        .position
        .into()
}

/// Points by their x, with a number for each.
struct Nearest(Vec<(Vec3, u32)>);

impl Nearest {
    fn new(points: impl Iterator<Item = (Vec3, u32)>) -> Self {
        let mut points = points.collect::<Vec<_>>();
        points.sort_by(|(a, _), (b, _)| a.x.total_cmp(&b.x));
        Self(points)
    }

    /// The numbers of those closest to `at`, the closest first.
    fn to<const COUNT: usize>(&self, at: Vec3) -> [Option<u32>; COUNT] {
        let mut near = [(f32::INFINITY, None); COUNT];
        let middle = self.0.partition_point(|(point, _)| point.x < at.x);
        let (below, above) = self.0.split_at(middle);
        // None beyond the first that is too far along x alone can be closer.
        let mut take = |(point, number): &(Vec3, u32)| {
            let distance = point.distance_squared(at);
            let place = near.partition_point(|&(other, _)| other <= distance);
            if place < COUNT {
                near[place..].rotate_right(1);
                near[place] = (distance, Some(*number));
            }
            (point.x - at.x).powi(2) <= near[COUNT - 1].0
        };
        let _ = below.iter().rev().all(&mut take);
        let _ = above.iter().all(&mut take);
        near.map(|(_, number)| number)
    }
}

#[cfg(test)]
mod tests {
    use bytemuck::Zeroable;
    use jolt::{CpuHair, HairMaterial, World};
    use orr::math::{Affine3, Quat};
    use orr::pack::Span;
    use orr::pack::groom::{GroomHeader, GroomSection, StrandVertex};

    use super::*;

    /// Numbers from 0 to 1.
    fn numbers() -> impl FnMut() -> f32 {
        let mut state = 1u32;
        move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1 << 24) as f32
        }
    }

    #[test]
    fn the_nearest_points_are_those_of_a_full_search() {
        let mut number = numbers();
        let mut point = || Vec3::new(number(), number(), number());
        for count in [0, 1, 2, 3, 100] {
            let points = (0..count).map(|_| point()).collect::<Vec<_>>();
            let nearest = Nearest::new(points.iter().copied().zip(0..));
            for _ in 0..100 {
                let at = point() * 1.2 - 0.1;
                let mut all = (0..count as u32).collect::<Vec<_>>();
                let distance = |&index: &u32| points[index as usize].distance_squared(at);
                all.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
                let expected: [_; 3] = array::from_fn(|i| all.get(i).copied());
                assert_eq!(nearest.to(at), expected, "{at} among {count}");
            }
        }
    }

    /// One section with strands on a line of 0.4 m, and a guide at the first of them.
    #[test]
    fn strands_far_from_the_guides_of_their_section_get_more() {
        const STRANDS: u32 = 200;
        let point = |x: f32, y: f32| StrandVertex {
            position: [x, y, 0.0],
            radius: 1e-4,
        };
        let line = |count: u32| Strands {
            strands: (0..=count).map(|strand| 2 * strand).collect(),
            vertices: (0..count)
                .flat_map(|strand| [0.0, 0.1].map(|y| point(strand as f32 * 0.002, y)))
                .collect(),
            ..Strands::default()
        };
        let section = GroomSection {
            bounds: Aabb::zeroed(),
            strands: Span {
                first: 0,
                count: STRANDS,
            },
            vertices: Span {
                first: 0,
                count: 2 * STRANDS,
            },
        };
        let mut info = GroomInfo {
            header: GroomHeader::zeroed(),
            sections: vec![section],
        };
        let desc = HairDesc::default();
        let (strands, cooked) = (line(STRANDS), line(1));
        let guides = Guides::new(&info, &strands, &cooked, &desc);
        let roots = guides.all.iter().map(|guide| guide.points[0].x);
        let mut roots = roots.collect::<Vec<_>>();
        roots.push(0.4);
        assert_eq!(roots[0], 0.0);
        assert!(roots[1] > REACH, "one next to the guide of the source");
        assert!(roots.windows(2).all(|next| next[1] - next[0] < 2.0 * REACH));

        // Guides alone are no hair.
        info.sections.clear();
        let strands = line(0);
        let guides = Guides::new(&info, &strands, &cooked, &desc);
        assert!(simulated(&info, &strands, &guides, &desc).is_err());
    }

    /// Two sections in the same place, one on each of two joints. Only the first has guides, and some
    /// strands of the other have no length.
    #[test]
    fn strands_go_along_with_the_guides_of_their_section() {
        const STRANDS: u32 = 200;
        const JOINTS: [u16; 2] = [5, 3];
        const SCALE: f32 = 2.0;
        /// How many strands there are for each that is simulated.
        const SHARE: u32 = 10;
        let mut number = numbers();
        let mut strands = Strands {
            strands: vec![0],
            ..Strands::default()
        };
        let mut sections = Vec::new();
        for (joint, first) in JOINTS.into_iter().zip([0, STRANDS]) {
            let start = strands.vertices.len() as u32;
            for strand in 0..STRANDS {
                let root = Vec3::new(number(), 0.0, number()) * 0.2;
                let way = match first > 0 && strand % SHARE < 3 {
                    true => Vec3::ZERO,
                    false => Vec3::Y * 0.02,
                };
                for i in 0..3 + (number() * 4.0) as u32 {
                    strands.vertices.push(StrandVertex {
                        position: (root + way * i as f32).to_array(),
                        radius: 1e-4,
                    });
                }
                strands.strands.push(strands.vertices.len() as u32);
                strands.skin.push(Influence {
                    joints: [joint, 0, 0, 0],
                    weights: [u16::MAX, 0, 0, 0],
                });
            }
            sections.push(GroomSection {
                bounds: Aabb::zeroed(),
                strands: Span {
                    first,
                    count: STRANDS,
                },
                vertices: Span {
                    first: start,
                    count: strands.vertices.len() as u32 - start,
                },
            });
        }
        let info = GroomInfo {
            header: GroomHeader::zeroed(),
            sections,
        };
        let mut cooked = Strands {
            strands: vec![0],
            ..Strands::default()
        };
        for strand in (0..STRANDS as usize).step_by(SHARE as usize) {
            let vertices = strands.strands[strand] as usize..strands.strands[strand + 1] as usize;
            cooked.vertices.extend(&strands.vertices[vertices]);
            cooked.strands.push(cooked.vertices.len() as u32);
            cooked.skin.push(strands.skin[strand]);
        }
        // Holds the strands to the pose of their roots.
        let material = HairMaterial {
            collision: false,
            rest_pose: 1.0.into(),
            rest_pose_follows_scalp: 1.0.into(),
            simulated_fraction: 1.0 / SHARE as f32,
            ..HairMaterial::default()
        };
        let desc = HairDesc {
            scale: SCALE,
            settings: GroomSettings {
                materials: vec![material],
                ..GroomSettings::default()
            },
        };
        let guides = Guides::new(&info, &strands, &cooked, &desc);
        let (groom, joints) = simulated(&info, &strands, &guides, &desc).unwrap();
        let mut hair = CpuHair::new(groom).unwrap();
        let moved = |joint: u32| {
            let turn = Quat::from_rotation_x(0.1 * joint as f32);
            Affine3::from_rotation_translation(turn, Vec3::X * joint as f32)
        };
        let matrices = joints.iter().map(|&joint| moved(joint));
        let matrices = matrices.map(|joint| Mat4::from(joint).to_cols_array());
        hair.set_joints(&matrices.collect::<Vec<_>>()).unwrap();
        hair.step(&World::new(), 0.0).unwrap();
        let positions = hair.positions().unwrap();
        // Jolt packs a guide's rotation into 32 bits, off by up to 0.005 rad, and a strand is less
        // than 0.4 m from its guides.
        let tolerance = 0.005 * 0.4;
        for (section, joint) in info.sections.iter().zip(JOINTS) {
            for index in section.vertices.range() {
                let rest = Vec3::from(strands.vertices[index].position) * SCALE;
                let expected = moved(joint.into()).transform_point3(rest);
                let position = Vec3::from(positions[index]);
                assert!(
                    position.abs_diff_eq(expected, tolerance),
                    "vertex {index} is at {position}, not {expected}"
                );
            }
        }
    }
}
