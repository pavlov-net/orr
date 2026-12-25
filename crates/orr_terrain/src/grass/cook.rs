//! The patches as sources for a cook.

use orr::pack::Span;
use orr::pack::material::Material;
use orr_cook::{AssetSpec, FoliageSettings, FoliageSize, MeshInput, MeshSettings, Source};

use super::field::Grass;
use super::levels::LEVELS;
use super::patches::{PIECE, mesh, name, variants};
use super::settings::GrassSettings;

/// How far in m a card may lie from the blades it stands for, in patches of size 1: cards take over
/// where that is a pixel.
const CARDS_ERROR: f32 = 0.02;

/// The assets of a field of `settings`: its patches of blades, for an archive the application
/// cooks as it starts or ahead of time and mounts for the field
/// ([`GrassDesc::mount`](super::GrassDesc::mount)). `surface` is the id the blades' surface
/// (`BladeSurface`) is linked under.
pub fn patches(settings: &GrassSettings, surface: u8) -> crate::Result<Vec<AssetSpec>> {
    settings.check()?;
    let cooked = MeshSettings {
        foliage: Some(FoliageSettings {
            cards_error: Some(CARDS_ERROR),
            size: FoliageSize::GroundCover,
            ..FoliageSettings::default()
        }),
        // A blade is a few mm wide.
        position_step_log2: -13,
        // Which blades stand changes with the ground, which no cooked map of theirs can hold.
        omm: None,
        ..MeshSettings::default()
    };
    let mut assets = Vec::new();
    let patches = (0..LEVELS).flat_map(|l| (0..variants(l)).map(move |v| (l, v)));
    for ((level, variant), piece) in patches.flat_map(|p| PIECE.iter().map(move |k| (p, k))) {
        let m = mesh(settings, level, variant, piece);
        let input = MeshInput {
            sections: vec![Span {
                first: 0,
                count: m.indices.len() as u32,
            }],
            positions: m.positions,
            normals: m.normals,
            uvs: Some(m.uvs),
            indices: m.indices,
            ..MeshInput::default()
        };
        assets.push(AssetSpec {
            name: name(level, variant, piece),
            source: Source::Mesh {
                mesh: input,
                materials: vec![Material {
                    alpha_mode: if piece.tested {
                        Material::MASK
                    } else {
                        Material::OPAQUE
                    },
                    ..Grass::material(surface)
                }],
                settings: cooked.clone(),
            },
        });
    }
    Ok(assets)
}
