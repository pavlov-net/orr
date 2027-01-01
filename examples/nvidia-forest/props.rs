//! What lies on the ground around the camera: stones, branches, ferns and wild grass, scattered by
//! the sample's rules over cells of half a meter, each prop as far as it shows.

use std::collections::{BTreeMap, HashSet};
use std::f64::consts::TAU;
use std::path::{Path, PathBuf};

use orr::math::{Affine3, DVec3, Quat, Vec3};
use orr::pack::Archive;
use orr::scene::MountId;
use orr::{Renderer, SceneWriter};
use orr_cook::{
    AssetSpec, FoliageSettings, FoliageSize, GltfNormals, GltfSettings, InputChannels, LodMode,
    MaterialPatch, MeshSettings, Source, TextureOverride, TextureRules,
};
use orr_examples::rec2020;
use rayon::prelude::*;

use crate::config::{Config, Scattered};
use crate::cover::{Cover, Kind};
use crate::ground::Ground;
use crate::planting::{self, Copy, Lattice, bits};

/// m
const CELL: f64 = 0.5;
/// m, whole cells.
const TILE: f64 = 16.0;
/// The share of cells that hold a prop at most, off the verges.
const DENSITY: f64 = 0.75;
/// The most a road's verge grows over its density.
const VERGE: f64 = 6.0;
/// m from a road's edge that its verge reaches, half as far with all its weight.
const VERGE_REACH: f64 = 2.0 * 2.2 * 5000.0 / 2048.0;
/// Rows of view pixels to a prop's bounding radius where it is last placed.
const LAST_PIXELS: f64 = 24.0;
/// m that a prop shows from at least.
const LEAST_REACH: f64 = 12.0;
/// How many rings lie between a distance and twice that. More of them thin the props out in smaller
/// steps.
const RINGS: f64 = 3.0;
/// The share of a prop's height that its model stands in the ground.
const SUNK: f32 = 0.15;
/// Folders whose normal maps have their green up the image, as glTF has it; the others' run down
/// it.
const GREEN_UP: [&str; 2] = ["bark_debris_01", "rock_moss_set_01"];
/// Folders whose files state one normal, straight up, for most of their vertices whichever way
/// those face.
const NO_NORMALS: [&str; 9] = [
    "Dead_Branch_A",
    "Dead_Trunk_A1_01",
    "Fern_B",
    "Rock_Forest_A1_1",
    "Rock_Forest_A2_1",
    "Rock_Forest_A3_1",
    "Rock_Forest_Pebbles",
    "dead_tree_trunk_02",
    "dry_branches_medium_01",
];
/// Folders whose files wind their triangles against their normals.
const WOUND_BACK: [&str; 2] = ["Bramble_A", "Nettles_A"];
/// Degrees between two faces that their normals smooth over.
const CREASE: f32 = 60.0;
/// What light through a leaf leaves it as, linear Rec.709: a leaf's green, which glTF has no
/// texture slot for.
const LEAF_THROUGH: [f32; 3] = [0.10, 0.17, 0.03];
/// How much of what a leaf scatters passes through it, as the plants' maps say of leaf blades.
const LEAF_WEIGHT: f32 = 0.4;
const TEXTURE_SIZE: u32 = 2048;
/// The map of the boulders on cliffs, whose roughness is of polished stone as the bedrock's is.
/// They take its occlusion, which is near 1 all over, for their roughness.
const POLISHED: &str = "cliff_rock_ORM";
/// Raised whenever the same files are to cook to other props.
pub(crate) const RECIPE: u64 = 1;
/// Props per square meter of a kind that the cook plans a foliage model's far forms by.
const FOLIAGE_DENSITY: f32 = 0.1;

/// The model a prop cooks to: its file within the pack's props, without its extension.
fn model_name(config: &Config, file: &Path) -> String {
    let within = file
        .strip_prefix(&config.scatter_dir)
        .expect("a prop of the pack");
    let name = within.with_extension("");
    let parts: Vec<_> = name.iter().map(|p| p.to_string_lossy()).collect();
    parts.join("/")
}

/// The props' files, each whether it is foliage: all of a directory are where one is.
fn files(config: &Config) -> BTreeMap<PathBuf, bool> {
    let all = || config.scatter.iter().flat_map(|(_, s)| s);
    let foliage: HashSet<_> = (all().filter(|s| s.foliage))
        .map(|s| s.path.parent())
        .collect();
    all()
        .map(|s| (s.path.clone(), foliage.contains(&s.path.parent())))
        .collect()
}

/// The archive of the props.
pub(crate) fn assets(config: &Config) -> Vec<AssetSpec> {
    let assets = files(config).into_iter().map(|(path, foliage)| {
        let folder = path.parent().and_then(Path::file_name);
        let among = |names: &[&str]| folder.is_some_and(|f| names.iter().any(|n| f == *n));
        let green_up = among(&GREEN_UP);
        let normals = if among(&NO_NORMALS) {
            GltfNormals::Smooth(CREASE)
        } else if among(&WOUND_BACK) {
            GltfNormals::Facing
        } else {
            GltfNormals::Stated
        };
        let mesh = if foliage {
            MeshSettings {
                foliage: Some(FoliageSettings {
                    density: Some(FOLIAGE_DENSITY),
                    size: FoliageSize::GroundCover,
                    ..FoliageSettings::default()
                }),
                ..MeshSettings::default()
            }
        } else {
            MeshSettings {
                lod: LodMode::Dag,
                ..MeshSettings::default()
            }
        };
        let mut patch = MaterialPatch {
            // Their maps hold none beyond the noise of their JPEGs, which would have orr look for
            // caustics off every stone.
            metalness: Some(0.0),
            double_sided: Some(1),
            ..MaterialPatch::default()
        };
        if foliage {
            patch.thin_walled = Some(1);
            patch.subsurface_weight = Some(LEAF_WEIGHT);
            patch.subsurface_color = Some(rec2020(LEAF_THROUGH).to_array());
            patch.subsurface_scatter_anisotropy = Some(1.0);
        }
        AssetSpec {
            name: model_name(config, &path),
            source: Source::Gltf {
                path,
                settings: GltfSettings {
                    // A brown on every vertex of most files, which the sample leaves unread.
                    ignore_colors: true,
                    normals,
                    join_instances: true,
                    mesh,
                    textures: TextureRules {
                        max_size: Some(TEXTURE_SIZE),
                        overrides: vec![
                            (
                                String::new(),
                                TextureOverride {
                                    green_down: Some(!green_up),
                                    ..TextureOverride::default()
                                },
                            ),
                            (
                                POLISHED.into(),
                                TextureOverride {
                                    channels: InputChannels {
                                        roughness: Some(0),
                                        ..InputChannels::default()
                                    },
                                    ..TextureOverride::default()
                                },
                            ),
                        ],
                        ..TextureRules::default()
                    },
                    material_overrides: vec![(String::new(), patch)],
                    ..GltfSettings::default()
                },
            },
        }
    });
    assets.collect()
}

/// A prop's model, read before it is mounted.
pub(crate) struct Model {
    file: PathBuf,
    name: String,
    foliage: bool,
    /// From the model's origin to where it stands on the ground: under the middle of its box.
    foot: Vec3,
    /// m from there to the farthest corner of its box, level with the ground, and up.
    radius: f64,
    footprint: f64,
    tall: f64,
}

pub(crate) fn read(config: &Config, archive: &Archive) -> Vec<Model> {
    let models = files(config).into_iter().map(|(file, foliage)| {
        let name = model_name(config, &file);
        let [low, high] = planting::bounds(archive, &name);
        let middle = 0.5 * (low + high);
        let foot = middle.with_y(low.y + SUNK * (high.y - low.y));
        let corner = (foot - low).max(high - foot).as_dvec3();
        Model {
            file,
            name,
            foliage,
            foot,
            radius: corner.length(),
            footprint: corner.with_y(0.0).length(),
            tall: corner.y,
        }
    });
    models.collect()
}

/// A prop that a kind of ground may hold.
struct Prop {
    /// What to place, with its place left open.
    copy: Copy,
    foot: Vec3,
    radius: f64,
    footprint: f64,
    tall: f64,
    scale: f64,
    foliage: bool,
    cliff: bool,
}

/// The props a kind of ground may hold, with the sum of their weights up to each.
#[derive(Default)]
struct Set {
    props: Vec<Prop>,
    sums: Vec<f64>,
}

impl Set {
    /// The prop at `unit` of 0 to 1 of the weights.
    fn pick(&self, unit: f64) -> Option<&Prop> {
        let at = unit * self.sums.last()?;
        self.props.get(self.sums.partition_point(|&s| s <= at))
    }
}

/// The props there are, and what decides where they lie.
struct Scatter<'a> {
    cover: &'a Cover,
    ground: &'a Ground,
    /// By [`Kind`], on dry and on wet ground.
    sets: BTreeMap<(u8, bool), Set>,
    /// Tiles whose cells may lie on a road's verge.
    verges: HashSet<[i32; 2]>,
    /// m a prop shows from per meter of its radius, by the last view.
    reach: f64,
    /// m the foliage reaches at most; stones reach twice as far.
    radius: f64,
}

pub(crate) struct Props<'a> {
    scatter: Scatter<'a>,
    /// Per [`ring`], the props whose own reach ends in it, on the tiles nearer than its end. A
    /// tile's stage is the [`Scatter::reach`] it was planted for.
    rings: Vec<Lattice<f64>>,
}

/// m from the camera at which ring `i` begins and ends. The nearest ends at the least reach.
fn ring(i: usize) -> [f64; 2] {
    [i as f64 - 1.0, i as f64].map(|i| LEAST_REACH * (i / RINGS).exp2())
}

/// A number of 0 to 1 that is always the same for (`x`, `z`, `salt`).
fn unit(x: i32, z: i32, salt: u32) -> f64 {
    (bits(x, z, salt) >> 11) as f64 / (1u64 << 53) as f64
}

fn mix(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// How thickly props lie at (`x`, `z`) in patches of `size` m, as a factor of 1 on average. As in
/// the sample, [`DENSITY`] stays the most there is: where the factor is over 1 it changes nothing.
fn clump(x: f64, z: f64, size: f64, strength: f64, salt: u32) -> f64 {
    let ([x, z], corner) = ([x, z].map(|v| v / size), |v: f64| v.floor() as i32);
    let smooth = |v: f64| {
        let f = v - v.floor();
        f * f * (3.0 - 2.0 * f)
    };
    let at = |i: i32, j: i32| unit(corner(x) + i, corner(z) + j, salt);
    let row = |j: i32| mix(at(0, j), at(1, j), smooth(x));
    let value = mix(row(0), row(1), smooth(z));
    let shaped = ((value - 0.5) / (1.0 - strength) + 0.5).clamp(0.0, 1.0);
    mix(1.0, 2.0 * shaped, strength)
}

/// m along the edge of the tiles that hold ring `i`'s props: a few times as large far off, where the
/// ring is as much wider.
fn edge(i: usize) -> f64 {
    TILE * (ring(i)[1] / (8.0 * TILE))
        .log2()
        .floor()
        .clamp(0.0, 2.0)
        .exp2()
}

impl<'a> Props<'a> {
    /// The props of `mount`.
    pub(crate) fn new(
        renderer: &mut Renderer,
        (mount, models): (MountId, Vec<Model>),
        config: &Config,
        (cover, ground): (&'a Cover, &'a Ground),
    ) -> Self {
        let mounted: BTreeMap<PathBuf, _> = models
            .into_iter()
            .map(|m| {
                let model = if m.foliage {
                    planting::foliage(renderer, mount, &m.name)[0]
                } else {
                    planting::model(renderer, mount, &m.name)
                };
                (m.file.clone(), (model, m))
            })
            .collect();
        // A model named at several scales takes its largest everywhere.
        let mut scales = BTreeMap::<&Path, f64>::new();
        for s in config.scatter.iter().flat_map(|(_, s)| s) {
            let scale = scales.entry(&s.path).or_default();
            *scale = scale.max(s.scale);
        }
        let set = |entries: Vec<&Scattered>| {
            let mut set = Set::default();
            for s in entries {
                let (model, m) = &mounted[&s.path];
                set.props.push(Prop {
                    copy: Copy {
                        model: *model,
                        block: 0,
                        at: Affine3::IDENTITY,
                    },
                    foot: m.foot,
                    radius: m.radius,
                    footprint: m.footprint,
                    tall: m.tall,
                    scale: scales[&*s.path],
                    foliage: m.foliage,
                    cliff: s.cliff,
                });
                set.sums.push(set.sums.last().unwrap_or(&0.0) + s.weight);
            }
            set
        };
        let mut sets = BTreeMap::new();
        for (kind, entries) in &config.scatter {
            let (wet, dry): (Vec<_>, Vec<_>) = entries.iter().partition(|s| s.wet);
            let wet = if wet.is_empty() { dry.clone() } else { wet };
            sets.insert((*kind as u8, false), set(dry));
            sets.insert((*kind as u8, true), set(wet));
        }
        let mut verges = HashSet::new();
        for (x, z, _) in cover.cells().filter(|c| c.2.kind == Kind::Road) {
            let tile = |v: f64| (v / TILE).floor() as i32;
            // From the cell's edge on.
            let reach = VERGE_REACH + 0.5 * cover.cell();
            let [xs, zs] = [x, z].map(|v| tile(v - reach)..=tile(v + reach));
            verges.extend(zs.flat_map(|z| xs.clone().map(move |x| [x, z])));
        }
        Self {
            scatter: Scatter {
                cover,
                ground,
                sets,
                verges,
                reach: 0.0,
                radius: config.scatter_radius,
            },
            rings: (0..)
                .take_while(|&i| ring(i)[0] < 2.0 * config.scatter_radius)
                .map(|_| Lattice::new())
                .collect(),
        }
    }
}

impl Scatter<'_> {
    /// How much the ground grows over its density at (`x`, `z`) for the edge of a road nearby.
    fn verge(&self, x: f64, z: f64, kind: Kind) -> f64 {
        let step = 0.5 * VERGE_REACH;
        let other = |dx: f64, dz: f64| {
            let there = self.cover.at(x + dx * step, z + dz * step);
            there.is_some_and(|p| (p.kind == Kind::Road) != (kind == Kind::Road))
        };
        let near = (0..9).filter(|&i| i != 4 && other(f64::from(i % 3 - 1), f64::from(i / 3 - 1)));
        let far = [(2.0, 0.0), (0.0, 2.0), (-2.0, 0.0), (0.0, -2.0)];
        let far = far.iter().filter(|(x, z)| other(*x, *z));
        let hits = near.count() as f64 + 0.5 * far.count() as f64;
        mix(1.0, VERGE, (hits / 1.5).min(1.0))
    }

    /// The props on the tile of index `at` and edge [`TILE`] that show from within `ring`, from
    /// `anchor` on.
    fn tile(
        &self,
        at: [i32; 2],
        ring: [f64; 2],
        anchor: DVec3,
    ) -> impl Iterator<Item = Copy> + use<'_> {
        let cells = (TILE / CELL) as i32;
        let verges = self.verges.contains(&at);
        (0..cells * cells).filter_map(move |c| {
            let cell = [at[0] * cells + c % cells, at[1] * cells + c / cells];
            self.prop(cell, verges, ring, anchor)
        })
    }

    /// The prop in cell (`i`, `j`) if it shows from farther than `least` m and no farther than
    /// `farthest`, from `anchor` on.
    fn prop(
        &self,
        [i, j]: [i32; 2],
        verges: bool,
        [least, farthest]: [f64; 2],
        anchor: DVec3,
    ) -> Option<Copy> {
        let chance = unit(i, j, 0);
        let along = |i: i32, salt: u32, c: (i32, i32)| (f64::from(i) + unit(c.0, c.1, salt)) * CELL;
        let (x, z) = (along(i, 1, (i, j)), along(j, 2, (i, j)));
        let place = self.cover.at(x, z)?;
        let verge = if verges {
            self.verge(x, z, place.kind)
        } else {
            1.0
        };
        if chance > DENSITY * verge {
            return None;
        }
        // On a verge most of the props are a meadow's.
        let grass = (verge - 1.0) / (VERGE - 1.0) * 0.7;
        let set = if unit(i, j, 3) < grass {
            &self.sets[&(Kind::LowVegetation as u8, false)]
        } else {
            &self.sets[&(place.kind as u8, place.wet)]
        };
        let mut prop = set.pick(unit(i, j, 4))?;
        // A patch of plants is mostly of one species, and a scatter of stones of one stone.
        let (size, strength, salt) = if prop.foliage {
            (4.0, 0.75, 8)
        } else {
            (7.0, 0.35, 16)
        };
        let patch = |v: f64| (v / size).floor() as i32;
        let common = set.pick(unit(patch(x), patch(z), salt + 1))?;
        if (common.foliage, common.cliff) == (prop.foliage, prop.cliff) && common.footprint <= 0.9 {
            prop = common;
        }
        let mut scale = prop.scale * (0.5 + unit(i, j, 5));
        let most = if prop.foliage {
            self.radius
        } else {
            2.0 * self.radius
        };
        let reach = |scale: f64| {
            let kind = match place.kind {
                Kind::LowVegetation | Kind::MediumVegetation => 0.7,
                Kind::HighVegetation => 0.6,
                _ => 1.0,
            };
            let reach = prop.radius * scale * self.reach * kind;
            reach.max(LEAST_REACH).min(most)
        };
        if reach(scale) <= least {
            return None;
        }

        let normal = self.ground.normal(x, z);
        let slope = 1.0 - normal.y;
        if prop.cliff && slope < 0.42 || !prop.cliff && slope > 0.45 {
            return None;
        }
        if !prop.cliff {
            scale *= mix(1.0, 0.35, slope);
        }
        let shows = reach(scale);
        if shows <= least || shows > farthest {
            return None;
        }
        let steep = if prop.cliff {
            1.0
        } else {
            mix(1.0, 0.15, (2.2 * slope).min(1.0))
        };
        let thick = if verge > 1.0 {
            mix(steep, 1.0, 0.8)
        } else {
            steep * clump(x, z, size, strength, salt)
        };
        if chance > DENSITY * verge * thick {
            return None;
        }

        // It rests on the plane through the ground around it, sunk in a little.
        let radius = prop.radius * scale;
        let wide = prop.footprint * scale;
        let [west, east, north, south] = [(-wide, 0.0), (wide, 0.0), (0.0, -wide), (0.0, wide)]
            .map(|(dx, dz)| self.ground.height(x + dx, z + dz));
        let height = (0.25 * (west + east + north + south)).min(self.ground.height(x, z));
        let mut at = DVec3::new(x, height, z);
        let mut up = DVec3::new(west - east, 2.0 * wide, north - south).normalize();
        if prop.cliff {
            up = normal;
            at -= normal * 0.35 * radius;
        } else {
            at.y -= (0.03 + 0.03 * wide).min(0.35).min(0.16 * radius);
        }
        // What is taller than it is wide stands up, whatever lies does as the ground.
        let slim = ((prop.footprint / prop.tall - 0.6) / 0.6).clamp(0.0, 1.0);
        let slim = 1.0 - slim * slim * (3.0 - 2.0 * slim);
        let upright = if prop.foliage { 0.75 } else { 0.2 } * slim;
        let up = up.lerp(DVec3::Y, upright).normalize();
        let yaw = Quat::from_rotation_y((unit(i, j, 6) * TAU) as f32);
        let turn = Quat::from_rotation_arc(Vec3::Y, up.as_vec3()) * yaw;
        let stand = Affine3::from_scale_rotation_translation(
            Vec3::splat(scale as f32),
            turn,
            (at - anchor).as_vec3(),
        );
        Some(Copy {
            at: stand * Affine3::from_translation(-prop.foot),
            ..prop.copy
        })
    }
}

impl Props<'_> {
    /// Places the props around `eye` and takes away those that no longer show, at most `most` tiles
    /// of a ring at once, in a view of `rows` pixels and a vertical field of view of `fov_y`
    /// radians. Returns whether anything changed.
    pub(crate) fn update(
        &mut self,
        w: &mut SceneWriter<'_>,
        eye: DVec3,
        (rows, fov_y): (u32, f32),
        most: usize,
    ) -> bool {
        let Self { scatter, rings } = self;
        scatter.reach = f64::from(rows) / (0.5 * f64::from(fov_y)).tan() / LAST_PIXELS;
        let scatter = &*scatter;
        let mut changed = false;
        for (i, tiles) in rings.iter_mut().enumerate() {
            let (ring, edge) = (ring(i), edge(i));
            let reach = ring[1].min(2.0 * scatter.radius);
            changed |= tiles.update(
                w,
                &scatter.ground.near(eye, edge, reach),
                most,
                |_| Some(scatter.reach),
                |at| {
                    let anchor = scatter.ground.anchor(edge, at);
                    let across = (edge / TILE) as i32;
                    let props = (0..across * across).into_par_iter().flat_map_iter(|t| {
                        let tile = [at[0] * across + t % across, at[1] * across + t / across];
                        scatter.tile(tile, ring, anchor)
                    });
                    (anchor, props.collect())
                },
                |_| None,
            );
        }
        changed
    }

    pub(crate) fn copies(&self) -> u32 {
        self.rings.iter().map(Lattice::copies).sum()
    }
}
