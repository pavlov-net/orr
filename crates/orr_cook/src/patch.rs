//! Partial overrides of materials and mesh settings: every field optional, applied over a
//! value field by field.

use orr_pack::material::Material;
use orr_pack::sound::SoundMaterial;
use serde::Deserialize;

use crate::assembly::AssemblySettings;
use crate::foliage::FoliageSettings;
use crate::mesh::{LodMode, MeshSettings, OmmSettings, StaticDisplacement};

macro_rules! patch {
    ($(#[$doc:meta])* $name:ident for $target:ty { $($field:ident: $ty:ty,)* }) => {
        $(#[$doc])*
        #[derive(Clone, Debug, Default, PartialEq, Deserialize)]
        #[serde(default, deny_unknown_fields)]
        pub struct $name {
            $(
                #[doc = concat!(
                    "Replaces [`", stringify!($target), "::", stringify!($field), "`] when set."
                )]
                pub $field: Option<$ty>,
            )*
        }

        impl $name {
            /// Sets every field this patch names.
            pub fn apply(&self, to: &mut $target) {
                $(if let Some(v) = &self.$field {
                    to.$field = v.clone().into();
                })*
            }
        }
    };
}

patch! {
    /// Any [`Material`] field but the texture bindings, as the source states it: a glTF or
    /// UsdPreviewSurface material's in that model, which the cook converts to OpenPBR with the
    /// rest of the material. glTF has no source for the subsurface radius, the scatter and
    /// anisotropy fields or the linked surface id, so those come only from here. Colors are
    /// linear Rec.2020, lengths meters.
    MaterialPatch for Material {
        base_color: [f32; 3],
        base_weight: f32,
        specular_color: [f32; 3],
        specular_weight: f32,
        emission_color: [f32; 3],
        emission_luminance: f32,
        transmission_color: [f32; 3],
        transmission_depth: f32,
        transmission_scatter: [f32; 3],
        transmission_scatter_anisotropy: f32,
        subsurface_color: [f32; 3],
        subsurface_weight: f32,
        subsurface_radius_scale: [f32; 3],
        subsurface_radius: f32,
        coat_color: [f32; 3],
        coat_weight: f32,
        fuzz_color: [f32; 3],
        fuzz_weight: f32,
        specular_roughness: f32,
        specular_ior: f32,
        specular_anisotropy: f32,
        specular_rotation: f32,
        metalness: f32,
        diffuse_roughness: f32,
        transmission_weight: f32,
        subsurface_scatter_anisotropy: f32,
        coat_roughness: f32,
        coat_ior: f32,
        coat_darkening: f32,
        coat_anisotropy: f32,
        coat_rotation: f32,
        fuzz_roughness: f32,
        thin_film_weight: f32,
        thin_film_thickness: f32,
        thin_film_ior: f32,
        geometry_opacity: f32,
        alpha_cutoff: f32,
        transmission_dispersion_scale: f32,
        transmission_dispersion_abbe_number: f32,
        displacement_scale: f32,
        displacement_offset: f32,
        displacement_min: f32,
        displacement_max: f32,
        displacement_tangent: [[f32; 4]; 2],
        alpha_mode: u8,
        double_sided: u8,
        thin_walled: u8,
        surface: u8,
        sound: SoundMaterial,
        priority: i32,
    }
}

patch! {
    /// Any [`MeshSettings`] field.
    MeshPatch for MeshSettings {
        lod: LodMode,
        max_vertices: u16,
        max_vertices_foliage: u16,
        max_triangles: u16,
        position_step_log2: i8,
        deformation_bound: f32,
        merge_level: Option<u8>,
        merge_error: Option<f32>,
        foliage: Option<FoliageSettings>,
        dilate_double_sided: bool,
        hierarchy_resident_max: u32,
        omm: Option<OmmSettings>,
        displace_static: Option<StaticDisplacement>,
        assemblies: Option<AssemblySettings>,
        group_static: bool,
        tangent_error_max: Option<f32>,
    }
}

/// The patches of `overrides` whose pattern `name` contains, in order.
pub(crate) fn matching<'a, P>(
    overrides: &'a [(String, P)],
    name: &'a str,
) -> impl Iterator<Item = &'a P> {
    let found = overrides
        .iter()
        .filter(|(pattern, _)| name.contains(pattern.as_str()));
    found.map(|(_, p)| p)
}

/// Applies the patches of [`matching`].
pub(crate) fn apply_matching<T, P>(
    overrides: &[(String, P)],
    name: &str,
    to: &mut T,
    apply: impl Fn(&P, &mut T),
) {
    for p in matching(overrides, name) {
        apply(p, to);
    }
}
