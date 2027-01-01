//! Which scenes exercise each field of what orr cooks from a scene: its models, lights, domes,
//! cameras and materials, by scene path. Each type is destructured without `..`, so a field added
//! to one fails to build here until it is placed, with the scenes that set it away from its
//! default or the reason none does.

use orr::pack::layout::{CameraFrame, EnvironmentSource, LightSource, ShapingSource};
use orr::pack::material::Material;
use orr::pack::model::ModelHeader;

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

const NO_CAGES: &str = "the render area cooks subdivision surfaces as triangles, not as cages";
const NO_STAND_INS: &str = "the render area cooks no foliage, whose far forms alone have \
    stand-ins, and a copy traces one only while the scene's part instances have no room";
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
pub const WAITING: &[(&str, &str)] = &[];

/// Why the render area doesn't render the scene at `path` yet, if it doesn't.
pub fn waiting(path: &str) -> Option<&'static str> {
    WAITING
        .iter()
        .find(|(p, _)| *p == path)
        .map(|(_, why)| *why)
}
/// The scenes with a point light.
const POINT: &[&str] = &["lights/point", "lights/shaped", "lights/unshadowed"];
/// The scenes with a sphere light.
const SPHERE: &[&str] = &[
    "lights/shaped",
    "lights/sphere",
    "lights/unshadowed",
    "materials/anisotropy",
];
/// The scenes with a rect light.
const RECT: &[&str] = &[
    "calibration/rect",
    "geometry/posed",
    "glass/windows",
    "lights/rect",
    "lights/shaped",
    "lights/unshadowed",
    "materials/anisotropy",
    "materials/coat",
    "materials/film",
    "materials/fuzz",
    "materials/normal_maps",
    "materials/specular",
    "materials/subsurface",
    "materials/two_sided",
    "temporal/cut_and_reset",
    "temporal/light_step",
    "temporal/pan_and_dolly",
    "transport/cornell",
];
/// The scenes with a distant light.
const SUN: &[&str] = &[
    "calibration/dome",
    "calibration/sun",
    "camera/depth_of_field",
    "geometry/alpha",
    "geometry/alpha_transform",
    "geometry/displacement",
    "geometry/displacement_scale",
    "geometry/displacement_seams",
    "geometry/displacement_vector",
    "geometry/strands",
    "glass/dispersion",
    "glass/interiors",
    "glass/nested",
    "glass/thin_wall",
    "glass/window_texture",
    "lights/distant",
    "materials/color_chart",
    "materials/fur",
    "materials/hair",
    "materials/normal_maps",
    "materials/thin_walled",
    "materials/vertex_colors",
    "temporal/displacement_range",
    "temporal/moving_shadow",
    "temporal/occluder_reveal",
];
/// The scenes with a dome light.
const DOMES: &[&str] = &[
    "calibration/dome",
    "camera/depth_of_field",
    "furnace/lobes",
    "furnace/subsurface",
    "geometry/alpha",
    "geometry/alpha_transform",
    "geometry/displacement",
    "geometry/displacement_scale",
    "geometry/displacement_seams",
    "geometry/displacement_vector",
    "geometry/posed",
    "geometry/strands",
    "glass/dispersion",
    "glass/interiors",
    "glass/nested",
    "glass/window_texture",
    "glass/windows",
    "lights/dome",
    "lights/shaped",
    "materials/anisotropy",
    "materials/coat",
    "materials/film",
    "materials/fur",
    "materials/fuzz",
    "materials/hair",
    "materials/normal_maps",
    "materials/specular",
    "materials/subsurface",
    "materials/thin_walled",
    "materials/two_sided",
    "materials/vertex_colors",
    "temporal/displacement_range",
    "temporal/pan_and_dolly",
];
/// The scenes with a shaped light.
const SHAPED: &[&str] = &["lights/shaped"];
/// The scenes with a light whose shadows are off.
const UNSHADOWED: &[&str] = &["lights/unshadowed"];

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
            subd: Uncovered(NO_CAGES),
            groom: By(&["geometry/strands", "materials/fur", "materials/hair"]),
            skeleton: By(&["geometry/posed"]),
            stand_in: Uncovered(NO_STAND_INS),
            materials: Every,
        }),
        fields!(LightSource::Directional {
            direction_to_light: By(SUN),
            illuminance: By(SUN),
            angular_radius: By(SUN),
        }),
        fields!(LightSource::Point {
            position: By(POINT),
            intensity: By(POINT),
            shaping: By(SHAPED),
            shadows: By(UNSHADOWED),
        }),
        fields!(LightSource::Sphere {
            position: By(SPHERE),
            radius: By(SPHERE),
            intensity: By(SPHERE),
            shaping: By(SHAPED),
            shadows: By(UNSHADOWED),
        }),
        fields!(LightSource::Rect {
            center: By(RECT),
            edge_x: By(RECT),
            edge_y: By(RECT),
            luminance: By(RECT),
            shaping: By(SHAPED),
            shadows: By(UNSHADOWED),
        }),
        fields!(ShapingSource {
            axis: By(SHAPED),
            cone_angle: By(SHAPED),
            cone_softness: By(SHAPED),
            focus: By(SHAPED),
            focus_tint: By(SHAPED),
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
            f_stop: By(&["camera/depth_of_field"]),
            focus_distance: By(&["camera/depth_of_field"]),
        }),
        fields!(Material {
            base_color: By(&[
                "calibration/dome",
                "calibration/rect",
                "calibration/sun",
                "camera/depth_of_field",
                "furnace/lobes",
                "geometry/alpha",
                "geometry/alpha_transform",
                "geometry/displacement",
                "geometry/displacement_scale",
                "geometry/displacement_seams",
                "geometry/displacement_vector",
                "geometry/posed",
                "geometry/strands",
                "glass/dispersion",
                "glass/interiors",
                "glass/nested",
                "glass/window_texture",
                "glass/windows",
                "materials/anisotropy",
                "materials/coat",
                "materials/color_chart",
                "materials/film",
                "materials/fur",
                "materials/fuzz",
                "materials/hair",
                "materials/normal_maps",
                "materials/specular",
                "materials/subsurface",
                "materials/thin_walled",
                "materials/two_sided",
                "materials/vertex_colors",
                "temporal/cut_and_reset",
                "temporal/displacement_range",
                "temporal/light_step",
                "temporal/moving_shadow",
                "temporal/occluder_reveal",
                "temporal/pan_and_dolly",
                "transport/cornell",
            ]),
            // The light scenes' black spheres and wall, and the emitters, have no base.
            base_weight: By(&[
                "lights/distant",
                "lights/dome",
                "lights/point",
                "lights/rect",
                "lights/sphere",
                "lights/unshadowed",
                "materials/emission",
            ]),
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
                "camera/depth_of_field",
                "furnace/lobes",
                "geometry/alpha",
                "geometry/alpha_transform",
                "geometry/displacement",
                "geometry/displacement_scale",
                "geometry/displacement_seams",
                "geometry/displacement_vector",
                "geometry/posed",
                "geometry/strands",
                "glass/dispersion",
                "glass/interiors",
                "glass/nested",
                "glass/thin_wall",
                "glass/window_texture",
                "glass/windows",
                "lights/distant",
                "lights/dome",
                "lights/point",
                "lights/rect",
                "lights/shaped",
                "lights/sphere",
                "lights/unshadowed",
                "materials/anisotropy",
                "materials/coat",
                "materials/color_chart",
                "materials/emission",
                "materials/film",
                "materials/fur",
                "materials/fuzz",
                "materials/hair",
                "materials/normal_maps",
                "materials/specular",
                "materials/subsurface",
                "materials/thin_walled",
                "materials/two_sided",
                "materials/vertex_colors",
                "temporal/cut_and_reset",
                "temporal/displacement_range",
                "temporal/light_step",
                "temporal/moving_shadow",
                "temporal/occluder_reveal",
                "temporal/pan_and_dolly",
                "transport/cornell",
            ]),
            emission_color: By(&["materials/emission"]),
            emission_luminance: By(&["materials/emission"]),
            transmission_color: By(&["glass/interiors", "glass/nested", "materials/thin_walled"]),
            transmission_depth: By(&["glass/interiors", "glass/nested"]),
            transmission_scatter: By(&["glass/interiors"]),
            transmission_scatter_anisotropy: By(&["glass/interiors"]),
            subsurface_color: By(&[
                "furnace/subsurface",
                "materials/subsurface",
                "materials/thin_walled",
            ]),
            subsurface_weight: By(&[
                "furnace/subsurface",
                "materials/subsurface",
                "materials/thin_walled",
            ]),
            subsurface_radius_scale: By(&["furnace/subsurface", "materials/subsurface"]),
            subsurface_radius: By(&["furnace/subsurface", "materials/subsurface"]),
            coat_color: By(&["materials/coat"]),
            coat_weight: By(&[
                "camera/depth_of_field",
                "furnace/lobes",
                "furnace/subsurface",
                "materials/anisotropy",
                "materials/coat",
                "materials/emission",
                "materials/fuzz",
                "materials/normal_maps",
            ]),
            fuzz_color: By(&["materials/fuzz"]),
            fuzz_weight: By(&["furnace/lobes", "materials/fuzz"]),
            specular_roughness: By(&[
                "furnace/lobes",
                "furnace/subsurface",
                "geometry/displacement",
                "geometry/displacement_vector",
                "geometry/posed",
                "geometry/strands",
                "glass/dispersion",
                "glass/interiors",
                "glass/nested",
                "glass/thin_wall",
                "glass/window_texture",
                "glass/windows",
                "materials/anisotropy",
                "materials/coat",
                "materials/film",
                "materials/fuzz",
                "materials/normal_maps",
                "materials/specular",
                "materials/thin_walled",
                "materials/two_sided",
                "materials/vertex_colors",
                "temporal/displacement_range",
                "temporal/occluder_reveal",
                "temporal/pan_and_dolly",
            ]),
            specular_ior: By(&[
                "glass/interiors",
                "glass/nested",
                "materials/coat",
                "materials/thin_walled",
            ]),
            specular_anisotropy: By(&["materials/anisotropy"]),
            specular_rotation: By(&["materials/anisotropy"]),
            metalness: By(&[
                "furnace/lobes",
                "materials/anisotropy",
                "materials/coat",
                "materials/film",
                "materials/fuzz",
                "materials/normal_maps",
                "materials/specular",
                "materials/two_sided",
                "temporal/pan_and_dolly",
            ]),
            diffuse_roughness: By(&["materials/fuzz", "materials/specular"]),
            transmission_weight: By(&[
                "furnace/lobes",
                "glass/dispersion",
                "glass/interiors",
                "glass/nested",
                "glass/thin_wall",
                "glass/window_texture",
                "glass/windows",
                "materials/thin_walled",
            ]),
            subsurface_scatter_anisotropy: By(&["furnace/subsurface", "materials/subsurface"]),
            coat_roughness: By(&[
                "camera/depth_of_field",
                "furnace/lobes",
                "furnace/subsurface",
                "materials/anisotropy",
                "materials/coat",
                "materials/fuzz",
                "materials/normal_maps",
            ]),
            coat_ior: By(&["materials/coat", "materials/emission"]),
            coat_darkening: By(&["materials/coat"]),
            coat_anisotropy: By(&["materials/anisotropy"]),
            coat_rotation: By(&["materials/anisotropy"]),
            fuzz_roughness: By(&["materials/fuzz"]),
            thin_film_weight: By(&["furnace/lobes", "materials/film", "materials/thin_walled"]),
            thin_film_thickness: By(&["materials/film"]),
            thin_film_ior: By(&["materials/film"]),
            geometry_opacity: By(&["glass/windows"]),
            alpha_cutoff: By(&["geometry/alpha_transform"]),
            transmission_dispersion_scale: By(&["glass/dispersion"]),
            transmission_dispersion_abbe_number: By(&["glass/dispersion"]),
            displacement_scale: By(DISPLACED),
            displacement_offset: By(&["geometry/displacement"]),
            displacement_min: By(DISPLACED),
            displacement_max: By(DISPLACED),
            displacement_tangent: By(&["geometry/displacement_vector"]),
            alpha_mode: By(&[
                "geometry/alpha",
                "geometry/alpha_transform",
                "glass/windows",
            ]),
            double_sided: By(&[
                "geometry/alpha",
                "geometry/alpha_transform",
                "glass/thin_wall",
                "glass/window_texture",
                "glass/windows",
                "materials/thin_walled",
                "materials/two_sided",
            ]),
            thin_walled: By(&[
                "furnace/lobes",
                "geometry/alpha",
                "glass/thin_wall",
                "glass/window_texture",
                "materials/thin_walled",
            ]),
            priority: By(&["glass/nested"]),
            surface: Uncovered("only the standard surface exists"),
            // The cook sets it on every material; materials/normal_maps alone follows uv set 1.
            frame_uv: Every,
            object_normals: By(&["materials/normal_maps"]),
            coat_frame_uv: By(&["materials/normal_maps"]),
            hair: By(&["materials/fur", "materials/hair"]),
            sound: Uncovered("pictures hold no sound"),
            _pad: Uncovered("padding"),
            back: By(&["materials/two_sided"]),
            strands: By(&["materials/fur", "materials/hair"]),
            object_frame: By(&["materials/normal_maps"]),
            textures: By(&[
                "geometry/alpha",
                "geometry/alpha_transform",
                "geometry/strands",
                "glass/dispersion",
                "glass/window_texture",
                "materials/color_chart",
                "materials/hair",
                "materials/normal_maps",
                "materials/vertex_colors",
            ]),
            uv_transforms: By(&["geometry/alpha_transform"]),
        }),
    ]
    .into_iter()
    .flatten()
    .collect()
}
