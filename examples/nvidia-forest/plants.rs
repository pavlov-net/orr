//! The forest's plants: SpeedTree models cooked as foliage, a species to an archive or several,
//! with the pages that hold its large and medium plants over the whole terrain. Near the camera the
//! pages give way to copies planted by hand, which sway, and the small plants and the ground cover
//! grow there alone.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use orr::math::{Affine3, DVec3, Quat, Vec3};
use orr::pack::instance::InstancePageInfo;
use orr::pack::material::{Material, slot};
use orr::pack::{Archive, AssetId, Class};
use orr::scene::{
    InstanceFlags, InstancePageRef, InstanceRange, MountId, PageId, SceneCompute, Swaying,
};
use orr::{Renderer, SceneWriter};
use orr_cook::{
    AssetSpec, FoliageSettings, FoliageSize, Instances, Linear, MeshMaker, MeshSettings, Placement,
    PrototypeSpec, Source, TextureSettings, Usage,
};
use orr_examples::speedtree::{SpeedTree, TreeMaterial};
use orr_examples::vegetation::Rng;
use orr_examples::{read_blob, rec2020};
use rayon::prelude::*;

use crate::config::Config;
use crate::cover::{Cover, Kind};
use crate::ground::Ground;
use crate::planting::{self, Copy, Lattice, bits};

/// log2 m of the pages' cells.
pub(crate) const CELL_LOG2: u8 = 7;
/// m
const CELL: f64 = (1u32 << CELL_LOG2) as f64;
/// m, the edge of the squares that the plants are counted over, whole parts of a cell.
const SQUARE: f64 = 32.0;
/// m, the edge of the patches the ground cover and the small plants grow in, by [`Size`], whole
/// parts of a [`SQUARE`].
const PATCH: [f64; 2] = [8.0, 16.0];
/// m from the camera within which trees are planted by hand and sway.
const TREES_SWAY: f64 = 60.0;
/// m from the camera within which the ground cover and the small plants sway.
const COVER_SWAY: f64 = 16.0;
/// m from the camera to which the ground cover stands as densely as the configuration says, and
/// to which it thins out, by [`Size`].
const COVER_REACH: [[f64; 2]; 2] = [[40.0, 120.0], [120.0, 250.0]];
/// Layers in which the ground cover and the small plants grow, each to a reach of its own, so they
/// thin out in as many steps.
const LAYERS: u32 = 16;
/// The share of its height that a plant stands in the ground.
const SUNK: f64 = 0.02;
/// Tries at a place that grows a plant within its square.
const TRIES: usize = 20;
const TEXTURE_SIZE: u32 = 4096;
/// Of the files of an archive's plants, which the cook holds all at once.
const ARCHIVE_BYTES: u64 = 200_000_000;
/// The page source of each archive.
const PAGES: &str = "forest";
/// What light through a leaf takes on over what it reflects: the sample's tint of a leaf lit from
/// behind, linear Rec.709, over its largest channel.
const LEAF_TINT: [f32; 3] = [0.63, 1.0, 0.333];

/// The sizes the pack sorts its plants in, by how many of them stand on a hectare.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Size {
    GroundCover,
    Small,
    Medium,
    Large,
}

impl Size {
    pub(crate) const ALL: [Self; 4] = [Self::GroundCover, Self::Small, Self::Medium, Self::Large];

    /// The category's name in the pack.
    pub(crate) fn name(self) -> &'static str {
        ["groundcover", "small", "medium", "large"][self as usize]
    }

    /// The configuration's key for how many of them stand on a hectare.
    pub(crate) fn per_hectare(self) -> &'static str {
        [
            "maxPlantsPerHectareGroundCover",
            "maxPlantsPerHectareSmall",
            "maxPlantsPerHectareMedium",
            "maxPlantsPerHectareLarge",
        ][self as usize]
    }

    fn foliage(self) -> FoliageSize {
        match self {
            Self::GroundCover => FoliageSize::GroundCover,
            Self::Small => FoliageSize::Small,
            Self::Medium => FoliageSize::Medium,
            Self::Large => FoliageSize::Large,
        }
    }

    /// Whether it stands on the pages.
    fn paged(self) -> bool {
        matches!(self, Self::Medium | Self::Large)
    }

    fn grows_on(self, kind: Kind) -> bool {
        match kind {
            Kind::HighVegetation => true,
            Kind::MediumVegetation => self != Self::Large,
            Kind::LowVegetation => !self.paged(),
            _ => false,
        }
    }

    /// How densely it grows under high, medium and low vegetation of these densities.
    fn density(self, [high, medium, low]: [f32; 3]) -> f32 {
        match self {
            Self::Large => high,
            Self::Medium => high.max(medium),
            Self::Small | Self::GroundCover => high.max(medium).max(low),
        }
    }
}

/// A plant of its size's list, by its index there.
struct Stand {
    plant: usize,
    at: DVec3,
    yaw: f32,
    scale: f32,
}

/// How many plants of each size stand in each square.
pub(crate) struct Layout<'a> {
    cover: &'a Cover,
    ground: &'a Ground,
    /// Per size, the plants there are of it.
    plants: [usize; 4],
    /// Squares from the terrain's middle to its edge.
    half: i32,
    /// Per size, the plants to expect in each square, rows along x.
    expected: [Vec<f32>; 4],
    /// Per size, the square meters of each square that it grows on.
    grown: [Vec<f32>; 4],
}

impl<'a> Layout<'a> {
    /// Spreads each size's plants, so many per hectare it can grow on. The sample picks a square by
    /// its mean density and a place in it at random, and starts over where nothing of that size
    /// grows, so the share of the square that grows it counts twice.
    pub(crate) fn new(config: &Config, cover: &'a Cover, ground: &'a Ground) -> Self {
        let half = (0.5 * config.size / SQUARE).ceil() as i32;
        let side = 2 * half as usize;
        let mut area = Size::ALL.map(|_| vec![0u32; side * side]);
        let mut density = Size::ALL.map(|_| vec![0f32; side * side]);
        let mut cells = vec![0u32; side * side];
        for (x, z, place) in cover.cells() {
            let square = |v: f64| ((v / SQUARE).floor() as i32 + half) as usize;
            let i = square(z) * side + square(x);
            cells[i] += 1;
            for size in Size::ALL {
                if size.grows_on(place.kind) {
                    area[size as usize][i] += 1;
                    density[size as usize][i] += size.density(place.density);
                }
            }
        }
        let hectares = cover.cell().powi(2) / 1e4;
        let expected = Size::ALL.map(|size| {
            let (area, density) = (&area[size as usize], &density[size as usize]);
            let weights = (cells.iter().zip(area).zip(density)).map(|((&n, &a), &d)| {
                if n == 0 {
                    0.0
                } else {
                    f64::from(d) * f64::from(a) / f64::from(n)
                }
            });
            let weights: Vec<f64> = weights.collect();
            let total: f64 = weights.iter().sum();
            if total == 0.0 || config.plants[size as usize].is_empty() {
                return vec![0.0; weights.len()];
            }
            let grown: u64 = area.iter().map(|&a| u64::from(a)).sum();
            let plants = config.plants_per_hectare[size as usize] * hectares * grown as f64;
            let scale = plants / total;
            weights.iter().map(|w| (w * scale) as f32).collect()
        });
        let of_cell = cover.cell().powi(2) as f32;
        Self {
            cover,
            ground,
            plants: config.plants.each_ref().map(Vec::len),
            half,
            expected,
            grown: area.map(|a| a.into_iter().map(|a| a as f32 * of_cell).collect()),
        }
    }

    fn grows(&self, size: Size, x: f64, z: f64) -> bool {
        self.cover.at(x, z).is_some_and(|p| size.grows_on(p.kind))
    }

    /// The share of the square of edge `edge` from (`x`, `z`) on that `size` can grow on.
    fn share(&self, size: Size, [x, z]: [f64; 2], edge: f64) -> f64 {
        let n = (edge / self.cover.cell()).ceil() as usize;
        let at = |i: usize| (i as f64 + 0.5) / n as f64 * edge;
        let grown = (0..n * n).filter(|i| self.grows(size, x + at(i % n), z + at(i / n)));
        grown.count() as f64 / (n * n) as f64
    }

    /// The plants of `size` that stand in the square of index `at` in the lattice of squares of
    /// `edge` m, a whole part of [`SQUARE`], in layer `layer` of `layers` that hold as many each:
    /// the same every time.
    fn stands(&self, size: Size, [layer, layers]: [u32; 2], edge: f64, at: [i32; 2]) -> Vec<Stand> {
        let corner = at.map(|i| f64::from(i) * edge);
        let [x, z] = corner.map(|c| (c / SQUARE).floor() as i32 + self.half);
        let side = 2 * self.half;
        if !(0..side).contains(&x) || !(0..side).contains(&z) {
            return Vec::new();
        }
        let square = (z * side + x) as usize;
        let mut expected = f64::from(self.expected[size as usize][square]);
        if expected == 0.0 {
            return Vec::new();
        }
        if edge < SQUARE {
            expected *= self.share(size, corner, edge) * edge * edge
                / f64::from(self.grown[size as usize][square]);
        }
        let salt = size as u32 + Size::ALL.len() as u32 * layer;
        let mut rng = Rng::new(bits(at[0], at[1], salt));
        let count = (expected / f64::from(layers) + f64::from(rng.unit())) as usize;
        let mut stands = Vec::with_capacity(count);
        for _ in 0..count {
            let plant = (rng.unit() * self.plants[size as usize] as f32) as usize;
            let [scale, yaw] = [0.8 + 0.2 * rng.unit(), rng.unit() * std::f32::consts::TAU];
            let place = (0..TRIES)
                .map(|_| corner.map(|c| c + f64::from(rng.unit()) * edge))
                .find(|&[x, z]| self.grows(size, x, z));
            if let Some([x, z]) = place {
                stands.push(Stand {
                    plant,
                    at: DVec3::new(x, self.ground.height(x, z), z),
                    yaw,
                    scale,
                });
            }
        }
        stands
    }
}

/// The species a plant's file belongs to, the first directory under the pack's plants.
fn species_of(config: &Config, file: &Path) -> String {
    let within = file
        .strip_prefix(&config.biome)
        .expect("a plant of the pack");
    let first = within.components().next().expect("a species' directory");
    first.as_os_str().to_string_lossy().into_owned()
}

/// The plants each archive holds, by its name, with their sizes and their indices in the size's
/// list: a species, or as much of one as [`ARCHIVE_BYTES`] allows.
pub(crate) fn groups(config: &Config) -> BTreeMap<String, Vec<(Size, usize)>> {
    let mut all = BTreeMap::<_, Vec<_>>::new();
    let mut species = BTreeMap::<_, (usize, u64)>::new();
    for size in Size::ALL {
        for (index, file) in config.plants[size as usize].iter().enumerate() {
            let about = std::fs::metadata(file);
            let bytes = about
                .unwrap_or_else(|e| panic!("{}: {e}", file.display()))
                .len();
            let name = species_of(config, file);
            let (groups, held) = species.entry(name.clone()).or_default();
            if *groups == 0 || *held + bytes > ARCHIVE_BYTES {
                (*groups, *held) = (*groups + 1, 0);
            }
            *held += bytes;
            let group = if *groups == 1 {
                name
            } else {
                format!("{name}.{groups}")
            };
            all.entry(group).or_default().push((size, index));
        }
    }
    all
}

/// The model a plant's file cooks to.
fn model_name(file: &Path) -> String {
    let stem = file.file_stem().expect("a plant's file name");
    stem.to_string_lossy().into_owned()
}

/// The OpenPBR material of `m`, whose maps lie in `dir`, with the textures it binds, named by their
/// paths among the pack's plants. Its third map holds occlusion, roughness and, on leaves, how much
/// light they let through; on bark the last is metalness, which no bark has beyond the noise of its
/// JPEGs and which would have orr look for caustics off every tree. Leaves are as rough as the
/// configuration says. The pack ships no opacity maps, as its leaves are cut out as geometry.
fn material(
    m: &TreeMaterial,
    dir: &Path,
    config: &Config,
    textures: &mut BTreeMap<String, AssetSpec>,
) -> Material {
    let mut out = Material {
        base_color: [1.0; 3],
        ..Material::default()
    };
    let mut bind = |map: &str, usage: Usage, to: &[(usize, u8)]| {
        let Some(file) = m.maps.get(map) else {
            return;
        };
        let path = dir.join(file);
        let within = path.strip_prefix(&config.biome).expect("a plant's map");
        let within: Vec<_> = within.iter().map(|p| p.to_string_lossy()).collect();
        let name = within.join("/");
        for &(slot, channel) in to {
            out.textures[slot].texture = AssetId::from_name(&name);
            out.textures[slot].channels = channel;
        }
        textures.entry(name.clone()).or_insert_with(|| AssetSpec {
            name,
            source: Source::Texture {
                path,
                settings: TextureSettings {
                    green_down: usage == Usage::Normal,
                    usage,
                    max_size: Some(TEXTURE_SIZE),
                    ..TextureSettings::default()
                },
            },
        });
    };
    bind("Normal", Usage::Normal, &[(slot::NORMAL, 0)]);
    if m.two_sided {
        let color = [(slot::BASE_COLOR, 0), (slot::SUBSURFACE_COLOR, 0)];
        bind("Color", Usage::Color, &color);
        bind("Roughness", Usage::Linear4, &[(slot::SUBSURFACE_WEIGHT, 2)]);
        out.specular_roughness = config.leaf_roughness;
        out.double_sided = 1;
        out.thin_walled = 1;
        out.subsurface_weight = 1.0;
        out.subsurface_color = rec2020(LEAF_TINT).to_array();
        // Straight on through the leaf, which reflects by its base alone.
        out.subsurface_scatter_anisotropy = 1.0;
    } else {
        bind("Color", Usage::Color, &[(slot::BASE_COLOR, 0)]);
        bind("Roughness", Usage::Linear4, &[(slot::ROUGHNESS, 1)]);
        out.specular_roughness = 1.0;
    }
    out
}

/// An archive of `plants`, one of [`groups`]: their models with their textures, and the pages of
/// those that are [`Size::paged`].
pub(crate) fn assets(
    config: &Config,
    plants: &[(Size, usize)],
    layout: &Layout<'_>,
) -> Vec<AssetSpec> {
    let mut textures = BTreeMap::new();
    let mut models = Vec::new();
    // By size and index in its list, the paged plants' prototypes and heights.
    let mut paged = HashMap::new();
    let mut prototypes = Vec::new();
    for &(size, index) in plants {
        let list = &config.plants[size as usize];
        let file = &list[index];
        let started = std::time::Instant::now();
        let tree = SpeedTree::read(file).unwrap_or_else(|e| panic!("{e}"));
        let (mesh, sections) = tree
            .mesh()
            .unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        let dir = file.parent().expect("a plant's directory");
        let materials = sections.iter().map(|&s| &tree.materials[s]);
        let materials = materials
            .map(|m| material(m, dir, config, &mut textures))
            .collect();
        let name = model_name(file);
        log::info!(
            "{name}: {:.1} M triangles, {} joints, read in {:.1} s",
            mesh.indices.len() as f64 / 3e6,
            mesh.parts.as_ref().map_or(0, |p| p.count),
            started.elapsed().as_secs_f64()
        );
        if size.paged() {
            paged.insert(
                (size, index),
                (prototypes.len() as u16, height(&mesh.positions)),
            );
            prototypes.push(PrototypeSpec {
                model: name.clone(),
                ..PrototypeSpec::default()
            });
        }
        let per_hectare = config.plants_per_hectare[size as usize];
        models.push(AssetSpec {
            name,
            source: Source::MakeMesh {
                make: MeshMaker::new(move || tree.mesh().expect("made once already").0),
                materials,
                settings: MeshSettings {
                    foliage: Some(FoliageSettings {
                        density: Some((per_hectare / 1e4) as f32 / list.len() as f32),
                        size: size.foliage(),
                        ..FoliageSettings::default()
                    }),
                    ..MeshSettings::default()
                },
            },
        });
    }
    let mut assets: Vec<AssetSpec> = textures.into_values().collect();
    assets.extend(models);
    if !prototypes.is_empty() {
        let mut records = Vec::new();
        for size in Size::ALL.into_iter().filter(|s| s.paged()) {
            let side = 2 * layout.half;
            let place = |s: Stand| {
                let &(prototype, height) = paged.get(&(size, s.plant))?;
                Some(Placement {
                    position: s.foot(height).to_array(),
                    linear: Linear::Scaled {
                        rotation: Quat::from_rotation_y(s.yaw).to_array(),
                        scale: [s.scale; 3],
                    },
                    prototype,
                })
            };
            let square = |i| {
                let at = [i % side, i / side].map(|v| v - layout.half);
                layout
                    .stands(size, [0, 1], SQUARE, at)
                    .into_iter()
                    .filter_map(place)
            };
            records.par_extend((0..side * side).into_par_iter().flat_map_iter(square));
        }
        log::info!("{} plants on pages", records.len());
        assets.push(AssetSpec {
            name: PAGES.into(),
            source: Source::Instances(Instances {
                records,
                prototypes,
                ..Instances::default()
            }),
        });
    }
    assets
}

/// How high the points stand, from the lowest up.
fn height(points: &[Vec3]) -> f32 {
    let (low, high) = points.iter().fold((f32::MAX, f32::MIN), |(low, high), p| {
        (low.min(p.y), high.max(p.y))
    });
    high - low
}

impl Stand {
    /// Where the origin of a plant `height` m high stands.
    fn foot(&self, height: f32) -> DVec3 {
        self.at - DVec3::Y * SUNK * f64::from(height * self.scale)
    }
}

/// A plant mounted.
struct Plant {
    /// What to plant, with its place left open.
    copy: Copy,
    height: f32,
}

/// A page of trees. It stays placed, so that it is loaded by the time it shows.
struct Page {
    id: PageId,
    /// Its cell's index along x and z.
    column: [i32; 2],
    trees: u32,
    placed: Option<InstanceRange>,
    /// Whether it shows; otherwise its trees are planted by hand.
    shown: bool,
}

/// Every plant there is, and where it stands.
struct Stock<'a> {
    layout: Layout<'a>,
    /// By [`Size`].
    plants: [Vec<Plant>; 4],
    /// By [`Size`], m from a plant's foot to the farthest point of the sphere around its box, by
    /// which orr measures how far off it is: the most there is.
    spread: [f64; 4],
}

/// The plants in a scene.
pub(crate) struct Plants<'a> {
    stock: Stock<'a>,
    pages: Vec<Page>,
    /// Trees planted by hand, whether they sway.
    trees: Lattice<bool>,
    cover: Vec<CoverLayer>,
}

/// One of the [`LAYERS`] of the ground cover or the small plants.
struct CoverLayer {
    size: Size,
    index: u32,
    /// m from the camera to which it stands.
    reach: f64,
    /// Whether they sway.
    patches: Lattice<bool>,
}

/// What a species' archive holds for the renderer, read before it is mounted.
pub(crate) struct Species {
    /// Per model its size, its index in the size's list, its name and the corners of its box.
    models: Vec<(Size, usize, String, [Vec3; 2])>,
    /// Per page its cell's index along x and z, and how many trees it holds.
    pages: Vec<(AssetId, [i32; 2], u32)>,
}

impl Species {
    pub(crate) fn read(config: &Config, plants: &[(Size, usize)], archive: &Archive) -> Self {
        let models = plants.iter().map(|&(size, index)| {
            let name = model_name(&config.plants[size as usize][index]);
            let bounds = planting::bounds(archive, &name);
            (size, index, name, bounds)
        });
        let pages = (archive.entries().iter())
            .filter(|e| e.class == Class::InstancePage as u16)
            .map(|e| {
                let info = InstancePageInfo::parse(&read_blob(archive, e, 0)).expect("page");
                let [x, _, z] = info.header.cell;
                // Its last record, where it has an aggregate, is that and no tree.
                let aggregate = info.header.aggregate_start > 0.0;
                let trees = u32::from(info.header.record_count) - u32::from(aggregate);
                (e.id, [x, z], trees)
            });
        Self {
            models: models.collect(),
            pages: pages.collect(),
        }
    }
}

impl<'a> Plants<'a> {
    pub(crate) fn new(
        renderer: &mut Renderer,
        species: Vec<(MountId, Species)>,
        layout: Layout<'a>,
    ) -> Self {
        let mut plants = Size::ALL.map(|_| Vec::new());
        let mut spread = [0.0; 4];
        let mut pages = Vec::new();
        for (mount, s) in species {
            for (size, index, name, [low, high]) in s.models {
                let forms = planting::foliage(renderer, mount, &name);
                let block = forms.map(|m| renderer.pose_block(m).expect("a pose block"));
                let most: &mut f64 = &mut spread[size as usize];
                *most = most.max(0.5 * f64::from((low + high).length() + (high - low).length()));
                plants[size as usize].push((
                    index,
                    Plant {
                        copy: Copy {
                            model: forms[0],
                            block: block[0].max(block[1]),
                            at: Affine3::IDENTITY,
                        },
                        height: high.y - low.y,
                    },
                ));
            }
            pages.extend(s.pages.into_iter().map(|(id, column, trees)| Page {
                id: renderer.instance_page(mount, id).expect("a page of trees"),
                column,
                trees,
                placed: None,
                shown: false,
            }));
        }
        let plants = plants.map(|mut p| {
            p.sort_unstable_by_key(|p| p.0);
            p.into_iter().map(|p| p.1).collect()
        });
        Self {
            stock: Stock {
                layout,
                plants,
                spread,
            },
            pages,
            trees: Lattice::new(),
            cover: [Size::GroundCover, Size::Small]
                .into_iter()
                .flat_map(|size| (0..LAYERS).map(move |index| (size, index)))
                .map(|(size, index)| {
                    let [whole, none] = COVER_REACH[size as usize];
                    CoverLayer {
                        size,
                        index,
                        reach: none - f64::from(index) / f64::from(LAYERS) * (none - whole),
                        patches: Lattice::new(),
                    }
                })
                .collect(),
        }
    }
}

impl Stock<'_> {
    /// The copies of the plants of `size` in `layer` ([`Layout::stands`]) of the square of edge
    /// `edge` and index `at`, their places from `anchor` on.
    fn copies(
        &self,
        size: Size,
        layer: [u32; 2],
        edge: f64,
        at: [i32; 2],
        anchor: DVec3,
    ) -> impl Iterator<Item = Copy> {
        let stands = self.layout.stands(size, layer, edge, at).into_iter();
        stands.map(move |s| {
            let plant = &self.plants[size as usize][s.plant];
            let mut turn = Quat::from_rotation_y(s.yaw);
            if size == Size::GroundCover {
                let up = self.layout.ground.normal(s.at.x, s.at.z).as_vec3();
                turn = Quat::from_rotation_arc(Vec3::Y, up) * turn;
            }
            let foot = (s.foot(plant.height) - anchor).as_vec3();
            Copy {
                at: Affine3::from_scale_rotation_translation(Vec3::splat(s.scale), turn, foot),
                ..plant.copy
            }
        })
    }
}

impl Plants<'_> {
    /// Plants what stands around `eye`, and takes away what no longer does; at most `most` patches
    /// of trees and of each layer of the others, the nearest first.
    pub(crate) fn update(&mut self, w: &mut SceneWriter<'_>, eye: DVec3, most: usize) {
        let Self {
            stock,
            pages,
            trees,
            cover,
        } = self;
        let ground = stock.layout.ground;
        const TREES: [Size; 2] = [Size::Medium, Size::Large];
        // Past these a tree is out of its range wherever on a square it stands.
        let [.., medium, large] = stock.spread;
        let sway = TREES_SWAY + medium.max(large);
        let cell = (CELL / SQUARE) as i32;
        let squares = |[x, z]: [i32; 2]| {
            (0..cell * cell).map(move |i| [x * cell + i % cell, z * cell + i / cell])
        };
        let near = (ground.near(eye, CELL, sway).into_keys().flat_map(squares))
            .map(|at| (at, ground.distance(eye, SQUARE, at)))
            .collect();

        let planted = trees.update(
            w,
            &near,
            most,
            |d| Some(d < sway),
            |at| {
                let anchor = ground.anchor(SQUARE, at);
                let of = |s| stock.copies(s, [0, 1], SQUARE, at, anchor);
                (anchor, TREES.into_iter().flat_map(of).collect())
            },
            |&sways| sways.then_some(TREES_SWAY as f32),
        );
        // A page gives way once all its squares are planted, and shows again as they go.
        let pages = pages.iter_mut().filter(|p| planted || p.placed.is_none());
        for page in pages {
            let shown = !squares(page.column).all(|at| trees.stands(at));
            let flags = if shown {
                InstanceFlags::RASTER | InstanceFlags::RAY
            } else {
                InstanceFlags(0)
            };
            match page.placed {
                Some(range) if shown != page.shown => w.set_instance_flags(range, flags),
                Some(_) => {}
                None => {
                    let placed = w.add_instance_page(&InstancePageRef {
                        page: page.id,
                        frame: None,
                        poses: &[],
                        material_sets: &[],
                        flags,
                        rt_range: f32::INFINITY,
                        animation_range: 0.0,
                        user_tag: 0,
                    });
                    page.placed = Some(placed.expect("a page of trees"));
                }
            }
            page.shown = shown;
        }

        let near = [0, 1].map(|size| ground.near(eye, PATCH[size], COVER_REACH[size][1]));
        for layer in cover {
            let (size, reach, edge) = (layer.size, layer.reach, PATCH[layer.size as usize]);
            let sway = COVER_SWAY + stock.spread[size as usize];
            layer.patches.update(
                w,
                &near[size as usize],
                most,
                |d| (d < reach).then_some(d < sway),
                |at| {
                    let anchor = ground.anchor(edge, at);
                    let copies = stock.copies(size, [layer.index, LAYERS], edge, at, anchor);
                    (anchor, copies.collect())
                },
                |&sways| sways.then_some(COVER_SWAY as f32),
            );
        }
    }

    /// Sways the copies planted by hand.
    pub(crate) fn sway(&self, c: &mut SceneCompute<'_, '_>) {
        let cover = self.cover.iter().flat_map(|l| l.patches.swaying());
        let copies: Vec<Swaying> = self.trees.swaying().chain(cover).collect();
        c.sway(&copies, None).expect("sway");
    }

    /// How many plants of each kind stand: by hand, and the pages.
    pub(crate) fn status(&self) -> String {
        let pages = self.pages.iter().filter(|p| p.shown);
        format!(
            "{} trees and {} other plants by hand, {} trees on {} pages",
            self.trees.copies(),
            self.cover.iter().map(|l| l.patches.copies()).sum::<u32>(),
            pages.clone().map(|p| p.trees).sum::<u32>(),
            pages.count()
        )
    }
}
