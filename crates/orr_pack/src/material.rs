//! Material class: one blob holding a [`Material`].

use bytemuck::{Pod, Zeroable};

use crate::mesh::SurfaceClass;
use crate::sound::SoundMaterial;
use crate::{AssetId, Error, Result};

/// The material class's format version, the [`Entry::schema`](crate::Entry::schema) of its entries.
pub const SCHEMA: u16 = 4;

/// Roughness below which a lobe carries light on as a caustic instead of scattering it.
pub const CHAIN_ROUGHNESS: f32 = 0.25;

/// A texture bound to a material slot.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct TextureBinding {
    /// A texture, or a [`TextureTiles`](crate::tiles::TextureTiles) set of them; the rest of the
    /// binding then holds for each tile, read at the point's place in its unit square. Where no
    /// tile lies the slot reads [`Self::outside`]. [`AssetId::NONE`] when the slot is unbound.
    pub texture: AssetId,
    /// Texture channel the slot reads, 0..15.
    pub channels: u8,
    /// 0 or 1.
    pub uv_set: u8,
    /// What u and v read past 0..1, as [`wrap`] values.
    pub wrap: [u8; 2],
    /// [`filter`] bits.
    pub filter: u8,
    /// One more than the first channel of the vertex color stream that multiplies what the slot
    /// reads, bound or not; 0 for none. A color reads three from it, a scalar one, and multiplies
    /// channel by channel in linear Rec.709. A mesh without the stream reads 1.
    pub vertex: u8,
    /// Nonzero: the slot reads $1 - 2^{\mathit{vertex\_complement} - 1} v$ of the stream's `v` in
    /// place of `v`, held to 0..1, so a mesh without the stream reads 0 at 1. Past 1 the power of
    /// two stands for what the field does for a slot that multiplies: the stream's half floats hold
    /// `v` over it.
    pub vertex_complement: u8,
    /// Zero.
    pub _pad: [u8; 1],
    /// What the slot reads, from its first channel on, past 0..1 on an axis of
    /// [`wrap::CONSTANT`] and where a tile set has no tile, in the units its texels sample as.
    pub outside: [f32; 4],
}

/// [`TextureBinding::wrap`] values.
pub mod wrap {
    /// Tiles past 0..1.
    pub const REPEAT: u8 = 0;
    /// Reads the edge texel past 0..1.
    pub const CLAMP: u8 = 1;
    /// Tiles past 0..1, every other copy flipped.
    pub const MIRROR: u8 = 2;
    /// Transparent black past 0..1, filtered in with the edge texels.
    pub const BORDER: u8 = 3;
    /// [`TextureBinding::outside`](super::TextureBinding::outside) past 0..1, and [`CLAMP`]
    /// within it.
    pub const CONSTANT: u8 = 4;
}

/// [`TextureBinding::filter`] bits. Without any, a slot filters trilinearly and anisotropically.
pub mod filter {
    /// Magnifies with the nearest texel instead of bilinearly.
    pub const MAG_NEAREST: u8 = 1 << 0;
    /// Minifies with the nearest texel instead of bilinearly.
    pub const MIN_NEAREST: u8 = 1 << 1;
    /// Takes the nearest mip instead of blending two.
    pub const MIP_NEAREST: u8 = 1 << 2;
    /// Reads mip 0 alone, whatever the footprint; [`MIP_NEAREST`] is set with it.
    pub const ONE_MIP: u8 = 1 << 3;
}

/// How a hair material's strands scatter light: as rough dielectric cylinders that absorb inside,
/// which MaterialX's `chiang_hair_bsdf` states. A strand reflects light (R), lets it through (TT)
/// and reflects it once inside (TRT); what stays in longer goes with TRT. Colors are linear
/// Rec.2020 and angles in radians.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct Hair {
    /// Scales the light a strand reflects.
    pub tint_r: [f32; 3],
    /// Index of refraction of a strand.
    pub ior: f32,
    /// Scales the light that passes through a strand.
    pub tint_tt: [f32; 3],
    /// Angle by which a strand's scales tilt the light along it: twice this for R, and the other
    /// way by this for TT and four times this for TRT.
    pub tilt: f32,
    /// Scales the light a strand reflects inside.
    pub tint_trt: [f32; 3],
    /// A strand of color `C` absorbs this times `ln(C)` squared over its radius.
    pub absorption: f32,
    /// Roughness of R as the BSDF takes it, 0.001 to 1: its variance along the strand, and the
    /// logistic scale of its spread around it before the BSDF's own factor of sqrt(pi / 8).
    pub roughness_r: [f32; 2],
    /// Roughness of TT.
    pub roughness_tt: [f32; 2],
    /// Roughness of TRT.
    pub roughness_trt: [f32; 2],
}

/// OpenPBR 1.1.2 parameters of one material, as authored: colors linear Rec.2020, lengths
/// in world space meters, thin-film thickness in nanometers, emission luminance in nits, angles
/// in radians. The displacement fields are the exception: lengths of the space before the
/// transform a mesh section or cage section bakes ([`crate::mesh::MeshInfo::frames`]), which a
/// placement's scale also stretches.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct Material {
    /// Diffuse albedo, and the color of a metal at normal incidence. Of a hair material, the color
    /// its strands absorb light toward ([`Hair::absorption`]).
    pub base_color: [f32; 3],
    /// Scales the base's diffuse and metallic lobes, 0..1.
    pub base_weight: f32,
    /// Tints the dielectric specular lobe's reflection at normal incidence, and a metal's at
    /// grazing angles.
    pub specular_color: [f32; 3],
    /// Scales the specular reflectance of the dielectric (through its IOR) and of the metal, 0
    /// and up.
    pub specular_weight: f32,
    /// Color of the emitted light.
    pub emission_color: [f32; 3],
    /// Emitted luminance, in nits, of a surface whose [`Self::emission_color`] is white.
    pub emission_luminance: f32,
    /// Color of light through a transmissive dielectric: a tint at the surface when
    /// [`Self::transmission_depth`] is 0, else the medium's color at that depth.
    pub transmission_color: [f32; 3],
    /// Depth in meters at which light through the interior medium takes
    /// [`Self::transmission_color`]; 0 makes the color a surface tint and the medium clear.
    pub transmission_depth: f32,
    /// Scattering of the interior medium, with a depth above 0: its scattering coefficient times
    /// [`Self::transmission_depth`].
    pub transmission_scatter: [f32; 3],
    /// Phase function anisotropy of the interior medium, -1..1.
    pub transmission_scatter_anisotropy: f32,
    /// Subsurface albedo: the color the surface takes from light scattered beneath it.
    pub subsurface_color: [f32; 3],
    /// Mix of subsurface scattering into the dielectric base, 0..1.
    pub subsurface_weight: f32,
    /// Scales [`Self::subsurface_radius`] per channel of linear Rec.2020.
    pub subsurface_radius_scale: [f32; 3],
    /// Mean free path of the subsurface medium, in meters.
    pub subsurface_radius: f32,
    /// Tint of light passing through the coat.
    pub coat_color: [f32; 3],
    /// Coverage of the coat, 0..1.
    pub coat_weight: f32,
    /// Color of the fuzz layer.
    pub fuzz_color: [f32; 3],
    /// Coverage of the fuzz layer, 0..1.
    pub fuzz_weight: f32,
    /// Roughness of the specular lobes, 0..1.
    pub specular_roughness: f32,
    /// Index of refraction of the dielectric base.
    pub specular_ior: f32,
    /// Specular anisotropy, 0 (isotropic) to 1.
    pub specular_anisotropy: f32,
    /// Radians from the mesh tangent toward the bitangent of the anisotropy's direction.
    pub specular_rotation: f32,
    /// Mix of a metal into the base, 0..1.
    pub metalness: f32,
    /// Oren-Nayar roughness of the diffuse lobe, 0..1.
    pub diffuse_roughness: f32,
    /// Mix of transmission into the dielectric base, 0..1.
    pub transmission_weight: f32,
    /// Phase function anisotropy of the subsurface medium, -1..1.
    pub subsurface_scatter_anisotropy: f32,
    /// Roughness of the coat, 0..1.
    pub coat_roughness: f32,
    /// Index of refraction of the coat.
    pub coat_ior: f32,
    /// How much the coat darkens and saturates the base through internal reflection, 0..1.
    pub coat_darkening: f32,
    /// Coat anisotropy, 0 (isotropic) to 1.
    pub coat_anisotropy: f32,
    /// Radians from the mesh tangent toward the bitangent, as [`Self::specular_rotation`].
    pub coat_rotation: f32,
    /// Roughness of the fuzz layer, 0..1.
    pub fuzz_roughness: f32,
    /// Coverage of the thin film over the specular lobes, 0..1.
    pub thin_film_weight: f32,
    /// Thickness of the thin film, in nanometers.
    pub thin_film_thickness: f32,
    /// Index of refraction of the thin film.
    pub thin_film_ior: f32,
    /// Coverage of the surface, 0..1, which [`Self::alpha_mode`] tests or blends.
    pub geometry_opacity: f32,
    /// Coverage below which an alpha-tested surface is cut out; used with [`Self::MASK`].
    pub alpha_cutoff: f32,
    /// 0 means no dispersion.
    pub transmission_dispersion_scale: f32,
    /// Abbe number of the dispersion, at [`Self::transmission_dispersion_scale`] 1.
    pub transmission_dispersion_abbe_number: f32,
    /// Multiplies the displacement map's value.
    pub displacement_scale: f32,
    /// Added to the scaled displacement value.
    pub displacement_offset: f32,
    /// Declared displacement range, used for bounds.
    pub displacement_min: f32,
    /// Declared highest displacement, used for bounds.
    pub displacement_max: f32,
    /// Of the displacement along the surface's u and v directions, [`slot::DISPLACEMENT_U`] and
    /// [`slot::DISPLACEMENT_V`]: scale, offset, declared lowest and highest.
    pub displacement_tangent: [[f32; 4]; 2],
    /// Which solid is there where two overlap: the one of the higher priority, whose surface is
    /// then the boundary between them, while the other's surface inside it shows nothing. Of two
    /// with the same priority it is the one that a path entered last. Meshes of water and a glass
    /// that overlap a little so touch without a gap or a doubled face.
    pub priority: i32,
    /// [`Self::OPAQUE`], [`Self::MASK`] or [`Self::BLEND`].
    pub alpha_mode: u8,
    /// By default (0), back faces are not drawn and do not emit light, but rays still hit them,
    /// shade them as a double-sided surface's back, and they cast shadows. Nonzero draws both
    /// sides and both sides emit. Transparent surfaces and strands show both sides either way.
    pub double_sided: u8,
    /// Nonzero: the surface is a thin shell with no interior, lit and seen from both sides.
    pub thin_walled: u8,
    /// Linked surface id; 0 is the standard surface.
    pub surface: u8,
    /// What the tangent frame follows: [`Self::FRAME_NORMAL_MAP`] by default.
    pub frame_uv: u8,
    /// Which normal maps hold mesh space directions, through [`Self::object_frame`]:
    /// [`Self::OBJECT_NORMAL`] and [`Self::OBJECT_COAT_NORMAL`]. Such a map stores a direction in
    /// its first three channels as `texture::object_normal` says, and the mesh's tangents have
    /// no part in it.
    pub object_normals: u8,
    /// What the coat's normal map and tangent follow where they part from the tangent frame:
    /// [`Self::FRAME_UV0`] or [`Self::FRAME_UV1`]. [`Self::FRAME_NORMAL_MAP`] shares the frame.
    pub coat_frame_uv: u8,
    /// Nonzero: the material's strands scatter light as [`Self::strands`] states, and of the
    /// parameters here take only the base color, the emission and the coverage. Its other geometry
    /// takes all of them.
    pub hair: u8,
    /// What the surface is made of, as sound meets it: a [`SoundMaterial`].
    pub sound: u8,
    /// Zero.
    pub _pad: [u8; 3],
    /// The material of the surface's back, double-sided as this one is; [`AssetId::NONE`] where
    /// both sides read this one.
    pub back: AssetId,
    /// What takes such a map's directions to the mesh's space, where an importer baked a transform
    /// into its vertices: rows of its normal matrix, up to a positive scale, as their difference
    /// from the identity so that zero is the identity.
    pub object_frame: [[f32; 3]; 3],
    /// How the strands of a hair material scatter light.
    pub strands: Hair,
    /// Indexed by the [`slot`] constants.
    pub textures: [TextureBinding; slot::COUNT],
    /// Per slot, the affine map from mesh uv to the uv its texture is sampled at, stored
    /// as its difference from the identity so that zero is the identity: `[a - 1, b, c, d,
    /// e - 1, f]` for `u' = a u + b v + c`, `v' = d u + e v + f`.
    pub uv_transforms: [[f32; 6]; slot::COUNT],
}

impl Material {
    /// The tangent frame follows the uv set the normal map reads, else the coat's.
    pub const FRAME_NORMAL_MAP: u8 = 0;
    /// The tangent frame follows uv set 0.
    pub const FRAME_UV0: u8 = 1;
    /// The tangent frame follows uv set 1.
    pub const FRAME_UV1: u8 = 2;
    /// It follows uvs a mesh doesn't carry: only a tangent stream holds it.
    pub const FRAME_OTHER: u8 = 3;
    /// [`Self::tangent_set`] of [`Self::FRAME_OTHER`].
    pub const TANGENT_SET_OTHER: u8 = 2;

    /// [`slot::NORMAL`] holds mesh space directions.
    pub const OBJECT_NORMAL: u8 = 1 << 0;
    /// [`slot::COAT_NORMAL`] holds mesh space directions.
    pub const OBJECT_COAT_NORMAL: u8 = 1 << 1;

    /// Whether [`slot::NORMAL`] or [`slot::COAT_NORMAL`] `s` holds mesh space directions.
    pub fn object_normal(&self, s: usize) -> bool {
        let flag = if s == slot::NORMAL {
            Self::OBJECT_NORMAL
        } else {
            Self::OBJECT_COAT_NORMAL
        };
        self.object_normals & flag != 0
    }

    /// Whether [`slot::NORMAL`] or [`slot::COAT_NORMAL`] `s` binds a map the tangent frame turns.
    pub fn tangent_map(&self, s: usize) -> bool {
        self.textures[s].texture != AssetId::NONE && !self.object_normal(s)
    }

    /// What the coat's frame follows, as [`Self::tangent_set`].
    pub fn coat_tangent_set(&self) -> u8 {
        match self.coat_frame_uv {
            Self::FRAME_NORMAL_MAP => self.tangent_set(),
            f => f - 1,
        }
    }

    /// How far the declared displacement ranges can move a point of the surface, in any direction.
    pub fn displacement_reach(&self) -> f32 {
        let reach = |lo: f32, hi: f32| lo.abs().max(hi.abs());
        let across = self.displacement_tangent.map(|[.., lo, hi]| reach(lo, hi));
        reach(self.displacement_min, self.displacement_max) + across[0] + across[1]
    }

    /// The uv set the tangent frame follows, 0 or 1, or [`Self::TANGENT_SET_OTHER`].
    pub fn tangent_set(&self) -> u8 {
        let map = [slot::NORMAL, slot::COAT_NORMAL]
            .into_iter()
            .find(|&s| self.tangent_map(s));
        match self.frame_uv {
            Self::FRAME_NORMAL_MAP => map.map_or_default(|s| self.textures[s].uv_set & 1),
            f => f - 1,
        }
    }
}

pub mod slot {
    //! Texture slots. All but [`NORMAL`], [`COAT_NORMAL`], [`EMISSION`], [`EMISSION_LUMINANCE`],
    //! [`SPECULAR_WEIGHT`], [`SPECULAR_IOR`], [`COAT_IOR`], [`THIN_FILM_IOR`],
    //! [`THIN_FILM_THICKNESS`], [`SUBSURFACE_RADIUS`], [`TRANSMISSION_DEPTH`], [`DISPERSION_ABBE`],
    //! the three of displacement, [`TANGENT`], [`COAT_TANGENT`], [`SUBSURFACE_ANISOTROPY`] and
    //! [`TRANSMISSION_SCATTER_ANISOTROPY`] read values of 0..1. Nothing clamps what they sample: a
    //! signed texture bound to one is the caller's responsibility. A value multiplies its field,
    //! but for `TANGENT` and `COAT_TANGENT`, which hold the components of a direction in the
    //! tangent plane in their first two channels, on top of the field's rotation.
    //! `SUBSURFACE_ANISOTROPY` and `TRANSMISSION_SCATTER_ANISOTROPY` read anisotropies of -1..1.
    //! What describes an interior medium, these slots and [`TRANSMISSION_COLOR`] under a depth
    //! above 0, reads where a path enters the medium: it is homogeneous, and each entry point
    //! states its own.

    /// [`Material::base_color`](super::Material::base_color).
    pub const BASE_COLOR: usize = 0;
    /// [`Material::geometry_opacity`](super::Material::geometry_opacity).
    pub const OPACITY: usize = 1;
    /// The normal map, of tangent space or mesh space directions
    /// ([`Material::object_normals`](super::Material::object_normals)).
    pub const NORMAL: usize = 2;
    /// [`Material::metalness`](super::Material::metalness).
    pub const METALNESS: usize = 3;
    /// [`Material::specular_roughness`](super::Material::specular_roughness).
    pub const ROUGHNESS: usize = 4;
    /// [`Material::emission_color`](super::Material::emission_color).
    pub const EMISSION: usize = 5;
    /// [`Material::specular_weight`](super::Material::specular_weight).
    pub const SPECULAR_WEIGHT: usize = 6;
    /// [`Material::subsurface_color`](super::Material::subsurface_color).
    pub const SUBSURFACE_COLOR: usize = 7;
    /// Displacement along the normal, scaled by
    /// [`Material::displacement_scale`](super::Material::displacement_scale) and offset by
    /// [`Material::displacement_offset`](super::Material::displacement_offset).
    pub const DISPLACEMENT: usize = 8;
    /// [`Material::coat_weight`](super::Material::coat_weight).
    pub const COAT: usize = 9;
    /// [`Material::transmission_weight`](super::Material::transmission_weight).
    pub const TRANSMISSION: usize = 10;
    /// [`Material::specular_color`](super::Material::specular_color).
    pub const SPECULAR_COLOR: usize = 11;
    /// [`Material::specular_ior`](super::Material::specular_ior).
    pub const SPECULAR_IOR: usize = 12;
    /// [`Material::base_weight`](super::Material::base_weight).
    pub const BASE_WEIGHT: usize = 13;
    /// [`Material::diffuse_roughness`](super::Material::diffuse_roughness).
    pub const DIFFUSE_ROUGHNESS: usize = 14;
    /// [`Material::specular_anisotropy`](super::Material::specular_anisotropy).
    pub const ANISOTROPY: usize = 15;
    /// The specular anisotropy's direction.
    pub const TANGENT: usize = 16;
    /// [`Material::transmission_color`](super::Material::transmission_color).
    pub const TRANSMISSION_COLOR: usize = 17;
    /// [`Material::subsurface_weight`](super::Material::subsurface_weight).
    pub const SUBSURFACE_WEIGHT: usize = 18;
    /// [`Material::subsurface_radius`](super::Material::subsurface_radius).
    pub const SUBSURFACE_RADIUS: usize = 19;
    /// [`Material::subsurface_radius_scale`](super::Material::subsurface_radius_scale).
    pub const SUBSURFACE_RADIUS_SCALE: usize = 20;
    /// [`Material::subsurface_scatter_anisotropy`](super::Material::subsurface_scatter_anisotropy).
    pub const SUBSURFACE_ANISOTROPY: usize = 21;
    /// [`Material::fuzz_weight`](super::Material::fuzz_weight).
    pub const FUZZ_WEIGHT: usize = 22;
    /// [`Material::fuzz_color`](super::Material::fuzz_color).
    pub const FUZZ_COLOR: usize = 23;
    /// [`Material::fuzz_roughness`](super::Material::fuzz_roughness).
    pub const FUZZ_ROUGHNESS: usize = 24;
    /// [`Material::coat_color`](super::Material::coat_color).
    pub const COAT_COLOR: usize = 25;
    /// [`Material::coat_roughness`](super::Material::coat_roughness).
    pub const COAT_ROUGHNESS: usize = 26;
    /// [`Material::coat_ior`](super::Material::coat_ior).
    pub const COAT_IOR: usize = 27;
    /// [`Material::coat_darkening`](super::Material::coat_darkening).
    pub const COAT_DARKENING: usize = 28;
    /// [`Material::coat_anisotropy`](super::Material::coat_anisotropy).
    pub const COAT_ANISOTROPY: usize = 29;
    /// The coat's normal map ([`Material::object_normals`](super::Material::object_normals) says
    /// whether of mesh space).
    pub const COAT_NORMAL: usize = 30;
    /// The coat anisotropy's direction.
    pub const COAT_TANGENT: usize = 31;
    /// [`Material::thin_film_weight`](super::Material::thin_film_weight).
    pub const THIN_FILM_WEIGHT: usize = 32;
    /// [`Material::thin_film_thickness`](super::Material::thin_film_thickness).
    pub const THIN_FILM_THICKNESS: usize = 33;
    /// [`Material::thin_film_ior`](super::Material::thin_film_ior).
    pub const THIN_FILM_IOR: usize = 34;
    /// [`Material::emission_luminance`](super::Material::emission_luminance).
    pub const EMISSION_LUMINANCE: usize = 35;
    /// Displacement along the surface's u direction
    /// ([`Material::displacement_tangent`](super::Material::displacement_tangent)).
    pub const DISPLACEMENT_U: usize = 36;
    /// Displacement along the surface's v direction
    /// ([`Material::displacement_tangent`](super::Material::displacement_tangent)).
    pub const DISPLACEMENT_V: usize = 37;
    /// [`Material::transmission_depth`](super::Material::transmission_depth).
    pub const TRANSMISSION_DEPTH: usize = 38;
    /// [`Material::transmission_scatter`](super::Material::transmission_scatter).
    pub const TRANSMISSION_SCATTER: usize = 39;
    /// [`Material::transmission_scatter_anisotropy`](super::Material::transmission_scatter_anisotropy).
    pub const TRANSMISSION_SCATTER_ANISOTROPY: usize = 40;
    /// [`Material::transmission_dispersion_scale`](super::Material::transmission_dispersion_scale).
    pub const DISPERSION_SCALE: usize = 41;
    /// [`Material::transmission_dispersion_abbe_number`](super::Material::transmission_dispersion_abbe_number).
    pub const DISPERSION_ABBE: usize = 42;
    /// The number of slots.
    pub const COUNT: usize = 43;
    /// Slots from here on read only for a material that binds one of them.
    pub const MORE: usize = SPECULAR_COLOR;
}

impl Material {
    /// Not see-through: coverage is neither tested nor blended.
    pub const OPAQUE: u8 = 0;
    /// Alpha tested: the surface is cut out where its coverage is below [`Material::alpha_cutoff`].
    pub const MASK: u8 = 1;
    /// Coverage blends: the surface is seen through in proportion to its coverage.
    pub const BLEND: u8 = 2;

    /// Reads a material blob, which must be exactly one [`Material`].
    pub fn from_bytes(blob: &[u8]) -> Result<Self> {
        if blob.len() != size_of::<Self>() {
            return Err(Error::Malformed("material size"));
        }
        let material: Self = bytemuck::pod_read_unaligned(blob);
        SoundMaterial::from_u8(material.sound)?;
        Ok(material)
    }

    /// Whether the material emits light.
    pub fn emits(&self) -> bool {
        self.emission_luminance > 0.0 && self.emission_color.iter().any(|&c| c > 0.0)
    }

    fn bound(&self, slot: usize) -> bool {
        self.textures[slot].texture != AssetId::NONE
    }

    /// Whether its opacity can be less than 1 anywhere.
    pub fn has_opacity(&self) -> bool {
        self.geometry_opacity < 1.0
            || self.bound(slot::OPACITY)
            || self.textures[slot::OPACITY].vertex != 0
    }

    /// The class of a section drawn with the material; transmission wins over blending.
    pub fn class(&self) -> SurfaceClass {
        if self.transmission_weight > 0.0 {
            SurfaceClass::Dielectric
        } else if self.alpha_mode == Self::BLEND && self.has_opacity() {
            SurfaceClass::Presence
        } else {
            SurfaceClass::Opaque
        }
    }

    /// Whether light can leave a surface of the material as a caustic: a dielectric or metal whose
    /// roughness may fall below [`CHAIN_ROUGHNESS`]. Textures only scale
    /// [`metalness`](Self::metalness) and [`specular_roughness`](Self::specular_roughness) down.
    pub fn casts(&self) -> bool {
        let lobe = self.class() == SurfaceClass::Dielectric || self.metalness > 0.0;
        lobe && (self.specular_roughness < CHAIN_ROUGHNESS || self.bound(slot::ROUGHNESS))
    }
}

/// The defaults of MaterialX's `chiang_hair_bsdf`, for a strand that absorbs nothing.
impl Default for Hair {
    fn default() -> Self {
        Self {
            tint_r: [1.0; 3],
            ior: 1.55,
            tint_tt: [1.0; 3],
            tilt: 0.0,
            tint_trt: [1.0; 3],
            absorption: 0.0,
            roughness_r: [0.1; 2],
            roughness_tt: [0.05; 2],
            roughness_trt: [0.2; 2],
        }
    }
}

/// The OpenPBR 1.1.2 defaults, opaque, single-sided, no textures.
impl Default for Material {
    fn default() -> Self {
        Self {
            base_color: [0.8; 3],
            base_weight: 1.0,
            specular_color: [1.0; 3],
            specular_weight: 1.0,
            emission_color: [1.0; 3],
            emission_luminance: 0.0,
            transmission_color: [1.0; 3],
            transmission_depth: 0.0,
            transmission_scatter: [0.0; 3],
            transmission_scatter_anisotropy: 0.0,
            subsurface_color: [0.8; 3],
            subsurface_weight: 0.0,
            subsurface_radius_scale: [1.0, 0.5, 0.25],
            subsurface_radius: 0.01,
            coat_color: [1.0; 3],
            coat_weight: 0.0,
            fuzz_color: [1.0; 3],
            fuzz_weight: 0.0,
            specular_roughness: 0.3,
            specular_ior: 1.5,
            specular_anisotropy: 0.0,
            specular_rotation: 0.0,
            metalness: 0.0,
            diffuse_roughness: 0.0,
            transmission_weight: 0.0,
            subsurface_scatter_anisotropy: 0.0,
            coat_roughness: 0.0,
            coat_ior: 1.6,
            coat_darkening: 1.0,
            coat_anisotropy: 0.0,
            coat_rotation: 0.0,
            fuzz_roughness: 0.5,
            thin_film_weight: 0.0,
            thin_film_thickness: 500.0,
            thin_film_ior: 1.4,
            geometry_opacity: 1.0,
            alpha_cutoff: 0.5,
            transmission_dispersion_scale: 0.0,
            transmission_dispersion_abbe_number: 20.0,
            displacement_scale: 1.0,
            displacement_offset: 0.0,
            displacement_min: 0.0,
            displacement_max: 0.0,
            displacement_tangent: [[0.0; 4]; 2],
            alpha_mode: Self::OPAQUE,
            double_sided: 0,
            thin_walled: 0,
            surface: 0,
            frame_uv: Self::FRAME_NORMAL_MAP,
            coat_frame_uv: Self::FRAME_NORMAL_MAP,
            hair: 0,
            sound: SoundMaterial::Unknown as u8,
            priority: 0,
            _pad: [0; 3],
            object_normals: 0,
            back: AssetId::NONE,
            object_frame: [[0.0; 3]; 3],
            strands: Hair::default(),
            textures: [TextureBinding::zeroed(); slot::COUNT],
            uv_transforms: [[0.0; 6]; slot::COUNT],
        }
    }
}
