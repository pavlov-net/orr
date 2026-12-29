//! Materials for `orr_terrain`'s ground out of photographed textures, and the ground of a
//! [`region`](crate::region) that shows them: a square of fine heights over the region's own ground.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use orr::gpu::{Allocation, Device, GpuAddress, GpuPtr, MemoryKind, MeshPipeline};
use orr::math::{DVec3, IVec2, Mat4, Vec3};
use orr::pack::material::{Material, TextureBinding, slot};
use orr::pack::{AssetId, Target};
use orr::scene::{
    MaterialWriter, MeshPipelineId, MountId, OpaquePass, ProducerId, SceneCompute, SceneId,
};
use orr::{Renderer, SceneWriter};
use orr_cook::{
    ArchiveSpec, AssetSpec, CookOptions, Manifest, MeshSettings, Source, TextureSettings, Usage,
};
use orr_terrain::grass::{self, Grass, GrassDesc, GrassSettings, Palette, SiteData, Sun};
use orr_terrain::ground::{
    FrameInput, Ground, GroundDesc, GroundSettings, HeightGrid, HeightMap, LandData, Layer,
    Pipelines, Relief, Stones,
};
use serde::Deserialize;

use crate::fetch::download_all;
use crate::linked_planet::{displacement, drawn, surface};
use crate::mesh::MeshBuilder;
use crate::sea;

/// Where Poly Haven keeps a texture set's images.
const FILES_URL: &str = "https://dl.polyhaven.org/file/ph-assets/Textures/";
/// The images of a layer: its name in a directory of materials, and its ending in a Poly Haven set.
pub const MAPS: [(&str, &str); 4] = [
    ("albedo", "diff"),
    ("normal", "nor_gl"),
    ("roughness", "rough"),
    ("height", "disp"),
];
/// m from the eye a region's ground reaches.
const RANGE: f32 = 512.0;

/// The meadows' grass: lush in the hollows, and hay on the heights and where the ground is thin.
pub const MEADOW: [Palette; 2] = [
    Palette {
        live: [0.134, 0.201, 0.06],
        dry: [0.32, 0.296, 0.196],
        dead_share: 0.12,
        color_jitter: 0.14,
        height_variance: 0.35,
        dead_patch_size: 5.0,
        root: [0.255, 0.294, 0.138],
        tip_dryness: 0.7,
        roughness: [0.5, 0.85],
    },
    Palette {
        live: [0.205, 0.244, 0.097],
        dry: [0.368, 0.336, 0.234],
        dead_share: 0.5,
        color_jitter: 0.14,
        height_variance: 0.4,
        dead_patch_size: 9.0,
        root: [0.297, 0.307, 0.167],
        tip_dryness: 0.9,
        roughness: [0.6, 0.85],
    },
];
/// How the highest of a region's grass stands to the blades' own height.
const TALLEST: f32 = 1.6;
/// How much brighter the sun lights grass than the sky does, where it is drawn without tracing.
const SUN_OVER_SKY: f32 = 4.0;

/// The photographs of a ground layer.
pub struct Photographs {
    /// Its images, by [`MAPS`].
    pub images: [PathBuf; 4],
    /// m: how wide one repeat of them is.
    pub size: f32,
    /// A factor on its color.
    pub tint: [f32; 3],
}

/// The images of the Poly Haven texture sets `sets`, by [`MAPS`], downloaded once.
pub fn poly_haven(sets: &[&str]) -> Vec<[PathBuf; 4]> {
    let names: Vec<[String; 4]> = sets
        .iter()
        .map(|set| {
            MAPS.map(|(_, map)| {
                let ending = if map == "disp" { "png" } else { "jpg" };
                format!("{ending}/2k/{set}/{set}_{map}_2k.{ending}")
            })
        })
        .collect();
    let dir = download_all("terrain", FILES_URL, names.as_flattened());
    names
        .iter()
        .map(|set| set.each_ref().map(|name| dir.join(name)))
        .collect()
}

/// The materials of `layers` on a small mesh, by [`material`], with what the heights of each come to.
pub fn cook(layers: &[Photographs], cache: Option<PathBuf>) -> (Arc<[u8]>, Vec<Relief>) {
    let usages = [
        Usage::Color,
        Usage::Normal,
        Usage::Linear1,
        Usage::Displacement,
    ];
    let slots = [
        slot::BASE_COLOR,
        slot::NORMAL,
        slot::ROUGHNESS,
        slot::DISPLACEMENT,
    ];
    let mut assets = Vec::new();
    let mut materials = Vec::new();
    let mut reliefs = Vec::new();
    let mut mesh = MeshBuilder::default();
    for (section, layer) in layers.iter().enumerate() {
        let [_, normal, _, height] = &layer.images;
        reliefs.push(crate::measure_relief(height, normal, layer.size));
        let mut material = Material {
            base_color: layer.tint,
            specular_roughness: 1.0,
            // The ground takes its heights by the layer's relief.
            displacement_scale: 0.0,
            ..Material::default()
        };
        for ((path, usage), slot) in layer.images.iter().zip(usages).zip(slots) {
            let name = format!("{section}/{slot}");
            material.textures[slot] = TextureBinding {
                texture: AssetId::from_name(&name),
                ..bytemuck::Zeroable::zeroed()
            };
            assets.push(AssetSpec {
                name,
                source: Source::Texture {
                    path: path.clone(),
                    settings: TextureSettings {
                        usage,
                        ..TextureSettings::default()
                    },
                },
            });
        }
        materials.push(material);
        let x = section as f32;
        let corner = |x: f32, z: f32| Vec3::new(x, 0.0, z);
        mesh.quad(
            section,
            [
                corner(x, 1.0),
                corner(x + 1.0, 1.0),
                corner(x + 1.0, 0.0),
                corner(x, 0.0),
            ],
            1,
        );
    }
    assets.push(AssetSpec {
        name: "layers".into(),
        source: Source::Mesh {
            mesh: mesh.finish(),
            materials,
            settings: MeshSettings::default(),
        },
    });
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, assets)],
    };
    let options = CookOptions {
        cache,
        ..CookOptions::default()
    };
    let pack = orr_cook::cook(&manifest, &options)
        .expect("cook")
        .memory
        .remove(0);
    (pack, reliefs)
}

/// The name in the pack of layer `i`'s material.
pub fn material(i: usize) -> AssetId {
    AssetId::from_name(&format!("layers/material/{i}"))
}

/// A region's ground, as its description gives it. Its first four layers lie on it by its shares; the
/// rest are for stones.
#[derive(Clone, Deserialize)]
pub struct Description {
    /// The square's corner with the least x and z of the region's frame, m.
    pub corner: [i32; 2],
    /// m along a side.
    pub size: f64,
    /// Heights along a side, a power of two.
    pub side: u32,
    /// A file of little-endian `f32`s in the region's directory: the heights above the sea, m, by
    /// rows from the north.
    pub heights: PathBuf,
    /// An RGBA image of as many pixels there: the shares of the first four layers.
    pub shares: PathBuf,
    pub layers: Vec<Lie>,
    #[serde(default)]
    pub grass: Option<Growth>,
}

/// The grass on a region's ground.
#[derive(Clone, Copy, Deserialize)]
pub struct Growth {
    /// How thick it grows on each of the first four layers, 0 to 1.
    pub thickness: [f32; 4],
    /// Its height over what the blades have by themselves.
    pub height: f32,
    /// The color of the soil between the blades, linear Rec.2020.
    pub soil: [f32; 3],
}

/// One of its layers.
#[derive(Clone, Deserialize)]
pub struct Lie {
    pub textures: Textures,
    /// m: how wide one repeat of its textures is.
    pub size: f32,
    #[serde(default = "white")]
    pub tint: [f32; 3],
    #[serde(default)]
    pub stones: Option<Loose>,
}

/// Where a layer's textures come from.
#[derive(Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Textures {
    /// A Poly Haven texture set.
    PolyHaven(String),
    /// Images in the region's directory, by [`MAPS`].
    Images([PathBuf; 4]),
}

/// The loose stones in a layer, as [`Stones`] has them.
#[derive(Clone, Copy, Deserialize)]
pub struct Loose {
    pub of: u32,
    pub size: f32,
    pub share: f32,
}

fn white() -> [f32; 3] {
    [1.0; 3]
}

impl Description {
    /// The pack of its materials, and what their heights come to.
    pub fn cook(&self, dir: &Path) -> (Arc<[u8]>, Vec<Relief>) {
        let photographs: Vec<Photographs> = self
            .layers
            .iter()
            .map(|l| Photographs {
                images: match &l.textures {
                    Textures::PolyHaven(set) => poly_haven(&[set]).remove(0),
                    Textures::Images(images) => images.each_ref().map(|i| dir.join(i)),
                },
                size: l.size,
                tint: l.tint,
            })
            .collect();
        cook(&photographs, None)
    }
}

/// A region's ground in a scene, and the grass on it. The scene's kernels link `GrownGroundSurface`,
/// `GroundHeight` and the grass's surfaces over `CoastSite`.
pub struct RegionGround {
    ground: Ground,
    map: HeightMap,
    rows: Allocation<f32>,
    shares: Allocation<u32>,
    /// The ground's and the grass's in turn, whose origins differ, for each frame in flight and one
    /// more.
    lands: Allocation<Coast>,
    grass: Option<(Grass, Growth)>,
    filling: Option<Box<dyn std::any::Any>>,
}

impl RegionGround {
    /// The ground `description` gives, whose materials and their `reliefs` are of its
    /// [`cook`](Description::cook), mounted at `mount`.
    pub fn new(
        gpu: &Device,
        renderer: &mut Renderer,
        (dir, description): (&Path, &Description),
        (mount, reliefs): (MountId, &[Relief]),
        (scene, producer, grown): (SceneId, ProducerId, ProducerId),
        frames_in_flight: u32,
    ) -> Self {
        let layers: Vec<Layer> = (description.layers.iter().zip(reliefs).enumerate())
            .map(|(i, (lie, relief))| Layer {
                relief: Some(*relief),
                stones: lie.stones.map(|s| Stones {
                    of: s.of,
                    size: s.size,
                    share: s.share,
                }),
                ..Layer::new(
                    renderer
                        .material(mount, material(i))
                        .expect("a layer's material"),
                    lie.size,
                )
            })
            .collect();
        let pipelines = Pipelines::new(renderer).expect("ground pipelines");
        let desc = GroundDesc {
            scene,
            producer,
            pipelines,
            surface: surface::GROUND,
            displacement: displacement::GROUND,
            chart: sea::chart(),
            settings: GroundSettings {
                range: RANGE,
                ..GroundSettings::default()
            },
            frames_in_flight,
        };
        let ground = Ground::new(renderer, &desc, &layers).expect("the region's ground");
        let grid = HeightGrid {
            corner: IVec2::from(description.corner),
            size: description.size,
            side: description.side,
        };
        let map = HeightMap::new(gpu, grid).expect("the ground's heights");
        let count = u64::from(description.side).pow(2);
        let path = dir.join(&description.heights);
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let (heights, rest) = bytes.as_chunks::<4>();
        assert!(
            rest.is_empty() && heights.len() as u64 == count,
            "{}: the ground's heights",
            path.display()
        );
        let mut rows = gpu
            .gpu_malloc::<f32>(MemoryKind::Upload, count, "ground rows")
            .expect("ground rows");
        for (to, from) in rows
            .as_mut_slice()
            .expect("mapped memory")
            .iter_mut()
            .zip(heights)
        {
            *to = f32::from_le_bytes(*from);
        }
        let path = dir.join(&description.shares);
        let image = image::open(&path)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
            .into_rgba8();
        assert_eq!(
            [image.width(), image.height()],
            [description.side; 2],
            "{}: a pixel for each height",
            path.display()
        );
        let mut shares = gpu
            .gpu_malloc::<u32>(MemoryKind::Upload, count, "ground shares")
            .expect("ground shares");
        for (to, from) in
            (shares.as_mut_slice().expect("mapped memory").iter_mut()).zip(image.pixels())
        {
            *to = u32::from_le_bytes(from.0);
        }
        let lands = gpu
            .gpu_malloc(
                MemoryKind::Upload,
                2 * (u64::from(frames_in_flight) + 1),
                "ground land",
            )
            .expect("ground land");
        let grass = description.grass.map(|growth| {
            let desc = GrassDesc {
                scene,
                producer: grown,
                surface: surface::GRASS,
                traced_surface: Some(surface::TRACED_GRASS),
                drawn: drawn::GRASS,
                pipelines: grass::Pipelines::new(renderer).expect("grass pipelines"),
                settings: GrassSettings {
                    cover_height_max: TALLEST,
                    ..GrassSettings::default()
                },
                frames_in_flight,
                profile_capacity: 0,
            };
            let mut field = Grass::new(gpu, &desc).expect("grass");
            field.set_palettes(&MEADOW).expect("a palette table");
            field.look.soil = growth.soil;
            (field, growth)
        });
        Self {
            ground,
            map,
            rows,
            shares,
            lands,
            grass,
            filling: None,
        }
    }

    /// The frame's write phase, for the view `seen`.
    pub fn write(
        &mut self,
        materials: &mut MaterialWriter<'_>,
        scene: &mut SceneWriter<'_>,
        frame: u64,
        seen: &Seen,
    ) {
        let turn = 2 * (frame % (self.lands.len() / 2));
        let (heights, shares) = (self.map.gpu(), self.shares.gpu());
        let growth = self.grass.as_ref().map(|(_, growth)| *growth);
        let ground = match growth {
            Some(_) => self.ground.address(frame),
            None => GpuAddress(0),
        };
        let mut land = |place: u64, origin: DVec3| -> GpuPtr<Coast> {
            let origin = origin.as_ivec3();
            let at = turn + place;
            self.lands.as_mut_slice().expect("mapped memory")[at as usize] = Coast {
                heights,
                shares,
                origin_x: origin.x,
                origin_y: origin.y,
                origin_z: origin.z,
                grass_height: growth.map_or(0.0, |g| g.height),
                ground,
                grass: growth.map_or([0.0; 4], |g| g.thickness),
            };
            self.lands.gpu().offset(at)
        };
        let field = self.grass.as_mut().map(|(field, _)| {
            let input = grass::FrameInput {
                frame,
                eye: seen.eye,
                forward: seen.forward,
                clip_from_eye: seen.clip_from_eye,
                sun: Sun {
                    direction: seen.to_sun,
                    over_sky: SUN_OVER_SKY,
                },
                site: land(1, field.origin(seen.eye)),
            };
            (field.write(materials, scene, &input)).expect("write the region's grass")
        });
        let input = FrameInput {
            frame,
            eye: seen.eye,
            land: land(0, self.ground.origin(seen.eye)),
            grass: field,
        };
        self.ground
            .write(materials, scene, &input)
            .expect("write the region's ground");
    }

    /// The frame's kernels, at the scene's turn in `update_scenes`.
    pub fn record(&mut self, gpu: &Device, cx: &mut SceneCompute<'_, '_>) {
        if self.filling.is_none() {
            let filling = self.map.fill(gpu, cx.cmd, self.rows.gpu());
            self.filling = Some(Box::new(filling.expect("the ground's heights")));
        }
        self.ground.record(cx).expect("ground kernels");
        if let Some((grass, _)) = &mut self.grass {
            grass.record(cx).expect("grass kernels");
        }
    }

    /// The pipeline that [`draw`](Self::draw) takes, where grass grows.
    pub fn drawn_by(&self) -> Option<MeshPipelineId> {
        self.grass.as_ref().map(|(grass, _)| grass.pipeline())
    }

    /// Draws the grass's blades in a view's opaque hook.
    pub fn draw(&self, pass: &mut OpaquePass<'_, '_>, pipeline: &MeshPipeline) {
        if let Some((grass, _)) = &self.grass {
            grass.draw(pass, pipeline).expect("the grass's draw");
        }
    }
}

/// What a frame's ground and grass take of the view that sees them.
pub struct Seen {
    pub eye: DVec3,
    /// The way it looks.
    pub forward: Vec3,
    /// From directions about the eye to clip space.
    pub clip_from_eye: Mat4,
    /// Toward the sun.
    pub to_sun: Vec3,
}

/// The record the earth example's land reads: `Coast` of `shaders/coast.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Coast {
    pub heights: orr_terrain::gpu::HeightMap,
    /// Null for bare ground.
    pub shares: GpuPtr<u32>,
    pub origin_x: i32,
    pub origin_y: i32,
    pub origin_z: i32,
    /// Of the grass, as `Cover.height`.
    pub grass_height: f32,
    /// The frame's ground on the land; null where no grass grows on it.
    pub ground: GpuAddress,
    /// How thick grass grows on each of the four layers, 0 to 1.
    pub grass: [f32; 4],
}

impl LandData for Coast {
    const TYPE: &'static str = "CoastLand";
}

impl SiteData for Coast {
    const TYPE: &'static str = "CoastSite";
}
