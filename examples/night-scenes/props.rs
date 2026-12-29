//! The models and textures of the places, which Poly Haven gives away under CC0, and the cook of
//! everything in them.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use orr::pack::material::{Material, TextureBinding, slot};
use orr::pack::{AssetId, Target};
use orr::scene::InstanceFlags;
use orr_cook::{
    ArchiveSpec, AssetSpec, CookOptions, GltfSettings, Manifest, MeshSettings, Source,
    TextureSettings, Usage,
};
use orr_examples::fetch::{download_all, download_as};
use orr_examples::mesh::MeshBuilder;
use orr_examples::rec2020;
use serde_json::Value;

use super::places::Glow;

/// Material sections of a place's own mesh, in the order that [`surfaces`] has them. The first four take their textures from
/// the [`Texture`]s of the place.
pub(super) const FLOOR: usize = 0;
pub(super) const WALL: usize = 1;
pub(super) const PLASTER: usize = 2;
pub(super) const WOOD: usize = 3;
pub(super) const TEXTURED: usize = 4;
pub(super) const STEEL: usize = 4;
pub(super) const BRASS: usize = 5;
/// Red, blue and cream.
pub(super) const CLOTH: usize = 6;
pub(super) const RUBBER: usize = 9;
pub(super) const PANE: usize = 10;
pub(super) const WAX: usize = 11;
/// Neon tubes in four colors.
pub(super) const NEON: usize = 12;

const EXAMPLE: &str = "night-scenes";
const FILES_URL: &str = "https://dl.polyhaven.org/file/ph-assets/";
/// The maps of a texture set: their name, usage and slot.
const MAPS: [(&str, Usage, usize); 3] = [
    ("diff", Usage::Color, slot::BASE_COLOR),
    ("nor_gl", Usage::Normal, slot::NORMAL),
    ("rough", Usage::Linear1, slot::ROUGHNESS),
];

/// A texture set for a surface of a place.
#[derive(Clone, Copy)]
pub(super) struct Texture {
    set: &'static str,
    /// m that it covers.
    size: f32,
    /// Scales the roughness of its map.
    roughness: f32,
}

impl Texture {
    pub(super) const fn new(set: &'static str, size: f32, roughness: f32) -> Self {
        Self {
            set,
            size,
            roughness,
        }
    }

    fn file(&self, map: &str) -> String {
        format!("Textures/jpg/1k/{0}/{0}_{map}_1k.jpg", self.set)
    }
}

/// Downloads `models` and returns their glTF files.
fn download_models(models: &[&str]) -> Vec<PathBuf> {
    let name = |model: &str| format!("Models/gltf/1k/{model}/{model}_1k.gltf");
    let files: Vec<String> = models.iter().map(|model| name(model)).collect();
    let dir = download_all(EXAMPLE, FILES_URL, &files);
    let files: Vec<PathBuf> = files.iter().map(|file| dir.join(file)).collect();
    // The images they name are in another folder of the site.
    let named = models.iter().zip(&files).flat_map(|(model, file)| {
        let bytes = std::fs::read(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        let gltf: Value = serde_json::from_slice(&bytes).expect("glTF JSON");
        let uris = |key: &str| {
            let all = gltf[key].as_array().cloned().unwrap_or_default();
            all.into_iter()
                .map(|v| v["uri"].as_str().expect("a file uri").to_owned())
        };
        let folder = format!("Models/gltf/1k/{model}/");
        let buffers =
            uris("buffers").map(|uri| (format!("{folder}{uri}"), format!("{folder}{uri}")));
        let images = uris("images").map(|uri| {
            let image = uri.rsplit('/').next().expect("a file name");
            let kind = image.rsplit('.').next().expect("an extension");
            let from = format!("Models/{kind}/1k/{model}/{image}");
            (from, format!("{folder}{uri}"))
        });
        buffers.chain(images).collect::<Vec<_>>()
    });
    // Some files name an image twice.
    let mut named: Vec<_> = named.collect();
    named.sort_unstable();
    named.dedup();
    download_as(EXAMPLE, FILES_URL, &named);
    files
}

/// The material of each section of a place's own mesh, and the assets of its `textures`.
fn surfaces(textures: Option<&[Texture; TEXTURED]>) -> (Vec<Material>, Vec<AssetSpec>) {
    let rough = |color: [f32; 3], specular_roughness: f32| Material {
        base_color: rec2020(color).to_array(),
        specular_roughness,
        ..Material::default()
    };
    let metal = |color, specular_roughness| Material {
        metalness: 1.0,
        ..rough(color, specular_roughness)
    };
    // Lets some of the light through that falls on its other side.
    let cloth = |color| Material {
        double_sided: 1,
        thin_walled: 1,
        subsurface_weight: 0.4,
        subsurface_color: rec2020(color).to_array(),
        subsurface_scatter_anisotropy: 1.0,
        ..rough(color, 0.9)
    };
    let neon = |color: [f32; 3]| Material {
        base_color: [0.05; 3],
        emission_color: rec2020(color).to_array(),
        emission_luminance: 1500.0,
        ..Material::default()
    };
    let mut materials = vec![
        rough([0.28, 0.27, 0.26], 0.3),
        rough([0.6, 0.56, 0.5], 0.8),
        rough([0.5, 0.5, 0.48], 0.8),
        rough([0.36, 0.2, 0.1], 0.5),
        metal([0.6, 0.6, 0.62], 0.25),
        metal([0.85, 0.62, 0.3], 0.12),
        cloth([0.36, 0.05, 0.04]),
        cloth([0.05, 0.09, 0.2]),
        cloth([0.62, 0.55, 0.42]),
        rough([0.02, 0.02, 0.022], 0.45),
        rough([0.01, 0.012, 0.015], 0.05),
        rough([0.85, 0.8, 0.68], 0.4),
        neon([1.0, 0.2, 0.3]),
        neon([0.2, 0.6, 1.0]),
        neon([0.3, 1.0, 0.4]),
        neon([1.0, 0.7, 0.1]),
    ];
    let Some(textures) = textures else {
        return (materials, Vec::new());
    };
    let files: Vec<String> = textures
        .iter()
        .flat_map(|t| MAPS.map(|(map, ..)| t.file(map)))
        .collect();
    let dir = download_all(EXAMPLE, FILES_URL, &files);
    let mut assets = Vec::new();
    for (texture, material) in textures.iter().zip(&mut materials) {
        material.base_color = [1.0; 3];
        material.specular_roughness = texture.roughness;
        for (map, usage, slot) in MAPS {
            let name = format!("{}/{map}", texture.set);
            material.textures[slot] = TextureBinding {
                texture: AssetId::from_name(&name),
                ..bytemuck::Zeroable::zeroed()
            };
            let scale = 1.0 / texture.size - 1.0;
            material.uv_transforms[slot] = [scale, 0.0, 0.0, 0.0, scale, 0.0];
            assets.push(AssetSpec {
                name,
                source: Source::Texture {
                    path: dir.join(texture.file(map)),
                    settings: TextureSettings {
                        usage,
                        ..TextureSettings::default()
                    },
                },
            });
        }
    }
    (materials, assets)
}

/// What a [`cook`] makes models of.
pub(super) enum Shape {
    Built(MeshBuilder),
    /// What only the camera sees of a light: orr does not show it the lights themselves.
    Glow(Glow),
    /// A downloaded model.
    Prop(&'static str),
}

/// Cooks `shapes` and `people` into a pack in memory, with `textures` on the shapes built here.
/// Returns it with the model of each shape and the flags of its instances.
pub(super) fn cook(
    shapes: Vec<Shape>,
    textures: Option<&[Texture; TEXTURED]>,
    people: Vec<AssetSpec>,
) -> (Arc<[u8]>, Vec<(AssetId, InstanceFlags)>) {
    let started = Instant::now();
    let (materials, mut assets) = surfaces(textures);
    assets.extend(people);
    let built = |name, mesh: MeshBuilder, mut materials: Vec<Material>| {
        let mesh = mesh.finish();
        // A mesh has the sections up to the last that it uses.
        materials.truncate(mesh.sections.len());
        AssetSpec {
            name,
            source: Source::Mesh {
                mesh,
                materials,
                settings: MeshSettings::default(),
            },
        }
    };
    let mut props = Vec::new();
    let mut models = Vec::new();
    for (index, shape) in shapes.into_iter().enumerate() {
        let name = format!("shape-{index}");
        let id = AssetId::from_name(&name);
        let all = InstanceFlags::RASTER | InstanceFlags::RAY;
        models.push(match shape {
            Shape::Built(mesh) => {
                assets.push(built(name, mesh, materials.clone()));
                (id, all)
            }
            Shape::Glow(glow) => {
                let shine = glow.sections.iter().map(|&(color, nits)| Material {
                    base_color: [0.0; 3],
                    specular_weight: 0.0,
                    emission_color: rec2020(color).to_array(),
                    emission_luminance: nits,
                    ..Material::default()
                });
                let shine = shine.collect();
                assets.push(built(name, glow.mesh, shine));
                // In no reflection, without a shadow, and no light by itself.
                (id, InstanceFlags::RASTER)
            }
            Shape::Prop(model) => {
                props.push(model);
                (AssetId::from_name(model), all)
            }
        });
    }
    props.sort_unstable();
    props.dedup();
    let files = download_models(&props);
    let props = props.into_iter().zip(files).map(|(model, path)| AssetSpec {
        name: model.to_owned(),
        source: Source::Gltf {
            path,
            settings: GltfSettings::default(),
        },
    });
    assets.extend(props);
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, assets)],
    };
    let options = CookOptions {
        // Keeps what a run cooks of the downloads for the next ones.
        cache: textures.map(|_| std::env::temp_dir().join("orr-night-scenes-cooked")),
        cache_cap: Some(1 << 30),
        ..CookOptions::default()
    };
    let pack = orr_cook::cook(&manifest, &options)
        .expect("cook")
        .memory
        .remove(0);
    log::info!("cooked in {:.1} s", started.elapsed().as_secs_f64());
    (pack, models)
}
