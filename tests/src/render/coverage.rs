//! Which scenes exercise each field of what orr cooks from a scene: its models, lights, domes,
//! cameras and materials, by scene path. Each type is destructured without `..`, so a field added
//! to one fails to build here until it is placed, with the scenes that set it away from its
//! default or the reason none does.

use orr::orr_pack::layout::{CameraFrame, EnvironmentSource, LightSource, ShapingSource};
use orr::orr_pack::material::Material;
use orr::orr_pack::model::ModelHeader;

/// What covers a field.
#[derive(Clone, Copy, Debug)]
pub enum Cover {
    /// Every scene sets it.
    Every,
    /// The paths of the scenes that set it away from its default.
    By(&'static [&'static str]),
    /// Why no scene does, for whoever reads the table.
    Uncovered(&'static str),
}

use Cover::{By, Every, Uncovered};

/// `Type { field: cover }` or `Type::Variant { field: cover }`, every field named, as
/// `("Type::Variant.field", cover)` pairs.
macro_rules! fields {
    ($ty:ident $(:: $variant:ident)? { $($field:ident: $cover:expr),* $(,)? }) => {{
        #[allow(irrefutable_let_patterns, clippy::redundant_pattern_matching)]
        let _ = |v: $ty| if let $ty $(:: $variant)? { $($field: _),* } = v {};
        let ty = concat!(stringify!($ty) $(, "::", stringify!($variant))?);
        vec![$((format!("{ty}.{}", stringify!($field)), $cover)),*]
    }};
}

const NO_SCENE: &str = "no scene sets it yet";
/// Why the subdivision scene renders nothing of its own yet.
const HULLS: &str = "the cook gives geometry/subdivision's cages as their hulls until orr draws \
                     cages as ordinary instances";
/// The scenes whose materials displace their meshes. The render area's cook bakes their
/// displacement into the meshes, so these scenes check the fields the bake reads.
const DISPLACED: &[&str] = &[
    "geometry/displacement",
    "geometry/displacement_scale",
    "geometry/displacement_seams",
    "geometry/displacement_vector",
    "temporal/displacement_range",
];

/// Scenes the render area doesn't render yet, each with why. A run counts them not assessed.
pub const WAITING: &[(&str, &str)] = &[("geometry/subdivision", HULLS)];

/// Why the render area doesn't render the scene at `path` yet, if it doesn't.
pub fn waiting(path: &str) -> Option<&'static str> {
    WAITING
        .iter()
        .find(|(p, _)| *p == path)
        .map(|(_, why)| *why)
}
const UNSHAPED: &str = "no scene shapes a light";
const NO_EMITTER: &str = "scenes light by UsdLux lights alone";
const SHADOWED: &str = "no scene turns a light's shadows off";
/// The scenes with a rect light.
const RECT: &[&str] = &[
    "calibration/rect",
    "glass/windows",
    "lights/rect",
    "materials/coat",
    "materials/film",
    "materials/fuzz",
    "materials/specular",
    "temporal/cut_and_reset",
    "temporal/light_step",
    "transport/cornell",
];
/// The scenes with a distant light.
const SUN: &[&str] = &[
    "calibration/dome",
    "calibration/sun",
    "geometry/alpha",
    "glass/interiors",
    "glass/nested",
    "glass/thin_wall",
    "glass/window_texture",
    "lights/distant",
    "materials/color_chart",
    "materials/thin_walled",
    "temporal/moving_shadow",
    "temporal/occluder_reveal",
];
/// The scenes with a dome light.
const DOMES: &[&str] = &[
    "calibration/dome",
    "furnace/lobes",
    "geometry/alpha",
    "glass/interiors",
    "glass/nested",
    "glass/window_texture",
    "glass/windows",
    "lights/dome",
    "materials/coat",
    "materials/film",
    "materials/fuzz",
    "materials/specular",
    "materials/thin_walled",
];
/// The light scenes, whose black sphere has no base.
const LIGHTS: &[&str] = &[
    "lights/distant",
    "lights/dome",
    "lights/point",
    "lights/rect",
    "lights/sphere",
];
const PLACEMENT: &str = "where a texture or mesh frame applies, which no scene tests yet";

/// Every field, with what covers it.
pub fn table() -> Vec<(String, Cover)> {
    // A new variant fails to build here.
    let _ = |l: LightSource| match l {
        LightSource::Directional { .. }
        | LightSource::Point { .. }
        | LightSource::Sphere { .. }
        | LightSource::Rect { .. } => {}
    };
    let _ = |f: CameraFrame| match f {
        CameraFrame::Fov { .. } | CameraFrame::Film { .. } => {}
    };
    [
        fields!(ModelHeader {
            kind: Uncovered("a model is the only kind"),
            _pad: Uncovered("padding"),
            bounds: Every,
            mesh: Every,
            subd: Uncovered(HULLS),
            skeleton: Uncovered(NO_SCENE),
            materials: Every,
        }),
        fields!(LightSource::Directional {
            direction_to_light: By(SUN),
            illuminance: By(SUN),
            angular_radius: By(SUN),
        }),
        fields!(LightSource::Point {
            position: By(&["lights/point"]),
            intensity: By(&["lights/point"]),
            shaping: Uncovered(UNSHAPED),
            shadows: Uncovered(SHADOWED),
        }),
        fields!(LightSource::Sphere {
            position: By(&["lights/sphere"]),
            radius: By(&["lights/sphere"]),
            intensity: By(&["lights/sphere"]),
            shaping: Uncovered(UNSHAPED),
            shadows: Uncovered(SHADOWED),
        }),
        fields!(LightSource::Rect {
            center: By(RECT),
            edge_x: By(RECT),
            edge_y: By(RECT),
            luminance: By(RECT),
            shaping: Uncovered(UNSHAPED),
            shadows: Uncovered(SHADOWED),
        }),
        fields!(ShapingSource {
            axis: Uncovered(UNSHAPED),
            cone_angle: Uncovered(UNSHAPED),
            cone_softness: Uncovered(UNSHAPED),
            focus: Uncovered(UNSHAPED),
            focus_tint: Uncovered(UNSHAPED),
        }),
        fields!(EnvironmentSource {
            texture: By(&["calibration/dome"]),
            rotation: By(&["calibration/dome"]),
            color: By(DOMES),
        }),
        fields!(CameraFrame::Fov {
            fov_y: Uncovered("scenes are USD, whose cameras have a film back"),
            aspect: Uncovered("scenes are USD, whose cameras have a film back"),
        }),
        fields!(CameraFrame::Film {
            focal_length: Every,
            aperture: Every,
            f_stop: Uncovered("depth of field has no scene yet"),
            focus_distance: Uncovered("depth of field has no scene yet"),
        }),
        fields!(Material {
            base_color: By(&[
                "calibration/dome",
                "calibration/rect",
                "calibration/sun",
                "furnace/lobes",
                "geometry/alpha",
                "glass/interiors",
                "glass/nested",
                "glass/window_texture",
                "glass/windows",
                "materials/coat",
                "materials/color_chart",
                "materials/film",
                "materials/fuzz",
                "materials/specular",
                "materials/thin_walled",
                "temporal/cut_and_reset",
                "temporal/light_step",
                "temporal/moving_shadow",
                "temporal/occluder_reveal",
                "transport/cornell",
            ]),
            base_weight: By(LIGHTS),
            specular_color: By(&[
                "materials/coat",
                "materials/film",
                "materials/fuzz",
                "materials/specular",
            ]),
            specular_weight: By(&[
                "calibration/dome",
                "calibration/rect",
                "calibration/sun",
                "furnace/lobes",
                "geometry/alpha",
                "glass/interiors",
                "glass/nested",
                "glass/thin_wall",
                "glass/window_texture",
                "glass/windows",
                "lights/distant",
                "lights/dome",
                "lights/point",
                "lights/rect",
                "lights/sphere",
                "materials/coat",
                "materials/color_chart",
                "materials/film",
                "materials/fuzz",
                "materials/specular",
                "materials/thin_walled",
                "temporal/cut_and_reset",
                "temporal/light_step",
                "temporal/moving_shadow",
                "temporal/occluder_reveal",
                "transport/cornell",
            ]),
            emission_color: Uncovered(NO_EMITTER),
            emission_luminance: Uncovered(NO_EMITTER),
            transmission_color: By(&["glass/interiors", "glass/nested", "materials/thin_walled"]),
            transmission_depth: By(&["glass/interiors", "glass/nested"]),
            transmission_scatter: By(&["glass/interiors"]),
            transmission_scatter_anisotropy: By(&["glass/interiors"]),
            subsurface_color: By(&["materials/thin_walled"]),
            subsurface_weight: By(&["materials/thin_walled"]),
            subsurface_radius_scale: Uncovered(NO_SCENE),
            subsurface_radius: Uncovered(NO_SCENE),
            coat_color: By(&["materials/coat"]),
            coat_weight: By(&["furnace/lobes", "materials/coat", "materials/fuzz"]),
            fuzz_color: By(&["materials/fuzz"]),
            fuzz_weight: By(&["furnace/lobes", "materials/fuzz"]),
            specular_roughness: By(&[
                "furnace/lobes",
                "glass/interiors",
                "glass/nested",
                "glass/thin_wall",
                "glass/window_texture",
                "glass/windows",
                "materials/coat",
                "materials/film",
                "materials/fuzz",
                "materials/specular",
                "materials/thin_walled",
                "temporal/occluder_reveal",
            ]),
            specular_ior: By(&[
                "glass/interiors",
                "glass/nested",
                "materials/coat",
                "materials/thin_walled",
            ]),
            specular_anisotropy: Uncovered(NO_SCENE),
            specular_rotation: Uncovered(NO_SCENE),
            metalness: By(&[
                "furnace/lobes",
                "materials/coat",
                "materials/film",
                "materials/fuzz",
                "materials/specular",
            ]),
            diffuse_roughness: By(&["materials/fuzz", "materials/specular"]),
            transmission_weight: By(&[
                "furnace/lobes",
                "glass/interiors",
                "glass/nested",
                "glass/thin_wall",
                "glass/window_texture",
                "glass/windows",
                "materials/thin_walled",
            ]),
            subsurface_scatter_anisotropy: Uncovered(NO_SCENE),
            coat_roughness: By(&["furnace/lobes", "materials/coat", "materials/fuzz"]),
            coat_ior: By(&["materials/coat"]),
            coat_darkening: By(&["materials/coat"]),
            coat_anisotropy: Uncovered(NO_SCENE),
            coat_rotation: Uncovered(NO_SCENE),
            fuzz_roughness: By(&["materials/fuzz"]),
            thin_film_weight: By(&["furnace/lobes", "materials/film", "materials/thin_walled"]),
            thin_film_thickness: By(&["materials/film"]),
            thin_film_ior: By(&["materials/film"]),
            geometry_opacity: By(&["glass/windows"]),
            alpha_cutoff: Uncovered("geometry/alpha cuts at the default"),
            transmission_dispersion_scale: Uncovered(NO_SCENE),
            transmission_dispersion_abbe_number: Uncovered(NO_SCENE),
            displacement_scale: By(DISPLACED),
            displacement_offset: By(&["geometry/displacement"]),
            displacement_min: By(DISPLACED),
            displacement_max: By(DISPLACED),
            displacement_tangent: By(&["geometry/displacement_vector"]),
            alpha_mode: By(&["geometry/alpha", "glass/windows"]),
            double_sided: By(&[
                "geometry/alpha",
                "glass/thin_wall",
                "glass/window_texture",
                "glass/windows",
                "materials/thin_walled",
            ]),
            thin_walled: By(&[
                "furnace/lobes",
                "geometry/alpha",
                "glass/thin_wall",
                "glass/window_texture",
                "materials/thin_walled",
            ]),
            surface: Uncovered("only the standard surface exists"),
            frame_uv: Uncovered(PLACEMENT),
            object_normals: Uncovered(PLACEMENT),
            displacement_world: Uncovered(
                "the render area bakes displacement in each mesh's own space"
            ),
            coat_frame_uv: Uncovered(PLACEMENT),
            _pad: Uncovered("padding"),
            back: Uncovered(NO_SCENE),
            object_frame: Uncovered(PLACEMENT),
            textures: By(&[
                "geometry/alpha",
                "glass/window_texture",
                "materials/color_chart",
            ]),
            uv_transforms: Uncovered(PLACEMENT),
        }),
    ]
    .into_iter()
    .flatten()
    .collect()
}
