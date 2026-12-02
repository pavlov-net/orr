//! Which scenes exercise each field of what orr cooks from a scene: its lights, domes, cameras
//! and materials, by scene path. Each type is destructured without `..`, so a field added to one
//! fails to build here until it is placed, with the scenes that set it away from its default or
//! the reason none does.

use orr::orr_pack::layout::{CameraFrame, EnvironmentSource, LightSource, ShapingSource};
use orr::orr_pack::material::Material;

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
const UNSHAPED: &str = "no scene shapes a light";
const NO_EMITTER: &str = "scenes light by UsdLux lights alone";
const NO_MEDIUM: &str = "no scene fills a transmissive interior";
const SHADOWED: &str = "no scene turns a light's shadows off";
/// The scenes with a rect light.
const RECT: &[&str] = &[
    "glass/windows",
    "lights/rect",
    "materials/specular",
    "transport/cornell",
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
        fields!(LightSource::Directional {
            direction_to_light: By(&["glass/thin_wall", "lights/distant"]),
            illuminance: By(&["glass/thin_wall", "lights/distant"]),
            angular_radius: By(&["glass/thin_wall", "lights/distant"]),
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
            texture: Uncovered("domes are untextured"),
            rotation: Uncovered("an untextured dome looks the same turned"),
            color: By(&[
                "furnace/lobes",
                "glass/windows",
                "lights/dome",
                "materials/specular"
            ]),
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
                "furnace/lobes",
                "glass/windows",
                "materials/specular",
                "transport/cornell",
            ]),
            base_weight: By(LIGHTS),
            specular_color: By(&["furnace/lobes", "materials/specular"]),
            specular_weight: By(&[
                "furnace/lobes",
                "glass/thin_wall",
                "glass/windows",
                "lights/distant",
                "lights/dome",
                "lights/point",
                "lights/rect",
                "lights/sphere",
                "materials/specular",
            ]),
            emission_color: Uncovered(NO_EMITTER),
            emission_luminance: Uncovered(NO_EMITTER),
            transmission_color: By(&["furnace/lobes"]),
            transmission_depth: Uncovered(NO_MEDIUM),
            transmission_scatter: Uncovered(NO_MEDIUM),
            transmission_scatter_anisotropy: Uncovered(NO_MEDIUM),
            subsurface_color: Uncovered(NO_SCENE),
            subsurface_weight: Uncovered(NO_SCENE),
            subsurface_radius_scale: Uncovered(NO_SCENE),
            subsurface_radius: Uncovered(NO_SCENE),
            coat_color: By(&["furnace/lobes"]),
            coat_weight: By(&["furnace/lobes"]),
            fuzz_color: By(&["furnace/lobes"]),
            fuzz_weight: By(&["furnace/lobes"]),
            specular_roughness: By(&[
                "furnace/lobes",
                "glass/thin_wall",
                "glass/windows",
                "materials/specular",
            ]),
            specular_ior: Uncovered(NO_SCENE),
            specular_anisotropy: Uncovered(NO_SCENE),
            specular_rotation: Uncovered(NO_SCENE),
            metalness: By(&["furnace/lobes", "materials/specular"]),
            diffuse_roughness: By(&["materials/specular"]),
            transmission_weight: By(&["furnace/lobes", "glass/thin_wall", "glass/windows"]),
            subsurface_scatter_anisotropy: Uncovered(NO_SCENE),
            coat_roughness: By(&["furnace/lobes"]),
            coat_ior: Uncovered(NO_SCENE),
            coat_darkening: Uncovered(NO_SCENE),
            coat_anisotropy: Uncovered(NO_SCENE),
            coat_rotation: Uncovered(NO_SCENE),
            fuzz_roughness: By(&["furnace/lobes"]),
            thin_film_weight: By(&["furnace/lobes"]),
            thin_film_thickness: By(&["furnace/lobes"]),
            thin_film_ior: By(&["furnace/lobes"]),
            geometry_opacity: By(&["glass/windows"]),
            alpha_cutoff: Uncovered(NO_SCENE),
            transmission_dispersion_scale: Uncovered(NO_SCENE),
            transmission_dispersion_abbe_number: Uncovered(NO_SCENE),
            displacement_scale: Uncovered(NO_SCENE),
            displacement_offset: Uncovered(NO_SCENE),
            displacement_min: Uncovered(NO_SCENE),
            displacement_max: Uncovered(NO_SCENE),
            displacement_tangent: Uncovered(NO_SCENE),
            alpha_mode: Uncovered(NO_SCENE),
            double_sided: By(&["glass/thin_wall", "glass/windows"]),
            thin_walled: By(&["furnace/lobes", "glass/thin_wall"]),
            surface: Uncovered("only the standard surface exists"),
            frame_uv: Uncovered(PLACEMENT),
            object_normals: Uncovered(PLACEMENT),
            displacement_world: Uncovered(NO_SCENE),
            coat_frame_uv: Uncovered(PLACEMENT),
            _pad: Uncovered("padding"),
            back: Uncovered(NO_SCENE),
            object_frame: Uncovered(PLACEMENT),
            textures: By(&["materials/color_chart"]),
            uv_transforms: Uncovered(PLACEMENT),
        }),
    ]
    .into_iter()
    .flatten()
    .collect()
}
