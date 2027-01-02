//! The global material table and its writer.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::{Pod, Zeroable};
use orr_color::Primaries;
use orr_gpu::{
    AddressMode, Allocation, Device, Filter, GpuPtr, MemoryKind, MemoryPriority, SamplerDesc,
    SamplerIndex, TextureIndex,
};
use orr_pack::material::{Material, TextureBinding, filter, slot, wrap};
use orr_pack::mesh::SurfaceClass;

use crate::features::{MaterialFeatures, SceneFeatures};
use crate::memory::UploadWindow;
use crate::table::Table;
use crate::upload::Record;
use crate::{MaterialGpu, Result, TextureSamplerGpu, TextureStreamEntry};

/// An index in the global material table.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Pod, Zeroable)]
pub struct MaterialId(pub u32);

/// [`MaterialGpu::flags`] bits.
pub mod material_flags {
    /// It tests alpha: it is cut out where its coverage falls below
    /// [`MaterialGpu::alpha_cutoff`](crate::MaterialGpu::alpha_cutoff).
    pub const ALPHA_TESTED: u32 = 1 << 0;
    /// Both sides draw and emit.
    pub const DOUBLE_SIDED: u32 = 1 << 1;
    /// A thin wall with no interior.
    pub const THIN_WALLED: u32 = 1 << 2;
    /// Drawn and traced by dielectric rays only.
    pub const DIELECTRIC: u32 = 1 << 3;
    /// As [`DIELECTRIC`], its coverage the presence.
    pub const PRESENCE: u32 = 1 << 4;
    /// It emits.
    pub const EMISSIVE: u32 = 1 << 5;
    /// It shows its emission only.
    pub const UNLIT: u32 = 1 << 6;
    /// It scatters below its surface.
    pub const SUBSURFACE: u32 = 1 << 7;
    /// Its mesh is displaced.
    pub const DISPLACED: u32 = 1 << 8;
    /// It has a coat.
    pub const COAT: u32 = 1 << 9;
    /// It has fuzz.
    pub const FUZZ: u32 = 1 << 10;
    /// It has a thin film.
    pub const THIN_FILM: u32 = 1 << 11;
    /// The specular lobe is anisotropic.
    pub const ANISOTROPY: u32 = 1 << 12;
    /// The ray origin policy, 0-2 (default, surface, triangle), in bits 13-14.
    pub const ORIGIN_SHIFT: u32 = 13;
    /// The ray origin policy's bits.
    pub const ORIGIN_MASK: u32 = 3 << ORIGIN_SHIFT;
    /// What it is made of as sound meets it, a
    /// [`SoundMaterial`](orr_pack::sound::SoundMaterial), in bits 16-21.
    pub const SOUND_SHIFT: u32 = 16;
    /// The sound material's bits.
    pub const SOUND_MASK: u32 = 63 << SOUND_SHIFT;
    /// It binds a slot past the transmission slot, which hits on other materials don't look at.
    pub const MORE_TEXTURES: u32 = 1 << 22;
    /// Its strands scatter light as hair, as `MaterialGpu::hair` states. A linked surface type
    /// shades them itself instead.
    pub const HAIR: u32 = 1 << 23;
    /// Its surface may have hits show another material: its linked type has `ISurface.pick`. The
    /// material table sets it on the records it stores.
    pub const PICKS: u32 = 1 << 27;
    /// A slot reads the vertex color stream.
    pub const VERTEX: u32 = 1 << 24;
    /// The normal map holds mesh space directions.
    pub const OBJECT_NORMAL: u32 = 1 << 25;
    /// The coat's normal map holds mesh space directions.
    pub const OBJECT_COAT_NORMAL: u32 = 1 << 26;
    /// `MaterialGpu::back` is the material of the surface's back.
    pub const HAS_BACK: u32 = 1 << 28;
    /// Light leaves the surface as a caustic where its roughness falls below
    /// `CHAIN_ROUGHNESS`: [`Material::casts`](orr_pack::material::Material::casts).
    pub const CASTER: u32 = 1 << 29;
    /// Displacement reads `TEXTURE_DISPLACEMENT_U` and `TEXTURE_DISPLACEMENT_V` too.
    pub const DISPLACED_TANGENT: u32 = 1 << 30;
    /// `material_medium` or `material_dispersion` reads textures.
    pub const MEDIUM_TEXTURED: u32 = 1 << 31;
}

/// [`MaterialGpu::lobes`] bits (`material.slang`'s `MATERIAL_LOBE_*`): what a material's surface
/// may show beyond the plain part. The material table sets them on every record it stores: from the
/// weights of the record and of those its surface may pick ([`MaterialWriter::set_picks`]),
/// which the standard surface shades by, and from what the record's linked surface type declares.
pub mod material_lobes {
    /// It transmits.
    pub const TRANSMISSION: u32 = 1 << 0;
    /// It scatters below its surface.
    pub const SUBSURFACE: u32 = 1 << 1;
    /// It has a coat.
    pub const COAT: u32 = 1 << 2;
    /// It has fuzz.
    pub const FUZZ: u32 = 1 << 3;
    /// It has a thin film.
    pub const THIN_FILM: u32 = 1 << 4;
    /// It emits.
    pub const EMISSION: u32 = 1 << 5;
    /// The specular lobe is anisotropic.
    pub const ANISOTROPY: u32 = 1 << 6;
    /// It shows its emission alone ([`UNLIT`](super::material_flags::UNLIT)).
    pub const UNLIT: u32 = 1 << 7;
    /// The lobes a path's rich stages hold.
    pub const RICH: u32 = SUBSURFACE | COAT | FUZZ | THIN_FILM;
}

/// `TEXTURE_TILED`, beside the filter bits in `TextureSamplerGpu::modes`.
pub(crate) const TILED: u32 = 1 << 10;
/// `TEXTURE_UV_SET`, `TEXTURE_CHANNEL_SHIFT` and `TEXTURE_PRIMARIES_SHIFT`.
pub(crate) const UV_SET: u32 = 1 << 11;
const CHANNEL_SHIFT: u32 = 12;
const PRIMARIES_SHIFT: u32 = 16;
const VERTEX_SHIFT: u32 = 18;
const VERTEX_COMPLEMENT_SHIFT: u32 = 21;

/// A texture bound to a cooked material: its heap index, its
/// [`TextureHeader::primaries`](orr_pack::texture::TextureHeader::primaries) and the sampler of
/// its binding, from [`binding_sampler`]. A tile set has the primaries its tiles share, any index
/// but [`TextureIndex::NONE`], and [`tiles`](BoundTexture::tiles): the table `texture_tile` reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundTexture {
    /// The texture's heap index; any but [`TextureIndex::NONE`] for a tile set.
    pub index: TextureIndex,
    /// The texture's [`TextureHeader::primaries`](orr_pack::texture::TextureHeader::primaries).
    pub primaries: u8,
    /// The sampler of the binding.
    pub sampler: SamplerIndex,
    /// A tile set's tile table, which `texture_tile` reads; null for a whole texture.
    pub tiles: GpuPtr<u32>,
}

impl BoundTexture {
    /// No texture.
    pub const NONE: Self = Self {
        index: TextureIndex::NONE,
        primaries: Primaries::Rec709.id(),
        sampler: SamplerIndex(0),
        tiles: GpuPtr::NULL,
    };
}

/// The hardware sampler of binding `b`. Anisotropy stays off under any filter but the default:
/// it can override a nearest filter, and on NVIDIA GPUs it takes a nearest mip filter at level
/// 0.25 to mip 1.
pub fn binding_sampler(b: &TextureBinding) -> SamplerDesc {
    let address = |w: u8| match w {
        wrap::CLAMP | wrap::CONSTANT => AddressMode::ClampToEdge,
        wrap::MIRROR => AddressMode::MirroredRepeat,
        wrap::BORDER => AddressMode::ClampToBorder,
        _ => AddressMode::Repeat,
    };
    let chosen = |bit: u8| {
        if b.filter & bit != 0 {
            Filter::Nearest
        } else {
            Filter::Linear
        }
    };
    SamplerDesc {
        mag: chosen(filter::MAG_NEAREST),
        min: chosen(filter::MIN_NEAREST),
        mip: chosen(filter::MIP_NEAREST),
        address: [address(b.wrap[0]), address(b.wrap[1]), AddressMode::Repeat],
        max_anisotropy: if b.filter == 0 { 16.0 } else { 1.0 },
        ..SamplerDesc::default()
    }
}

/// `TextureSamplerGpu::modes` of binding `b` to `t`. Stray bits of a binding stay out of the fields
/// past theirs, where they could claim a tile table `t` doesn't have.
fn binding_modes(b: &TextureBinding, t: &BoundTexture) -> u32 {
    let tiled = if t.tiles == GpuPtr::NULL { 0 } else { TILED };
    let uv_set = if b.uv_set & 1 != 0 { UV_SET } else { 0 };
    u32::from(b.wrap[0] & 7)
        | u32::from(b.wrap[1] & 7) << 3
        | u32::from(b.filter & 15) << 6
        | tiled
        | uv_set
        | u32::from(b.channels & 15) << CHANNEL_SHIFT
        | u32::from(t.primaries & 3) << PRIMARIES_SHIFT
        | u32::from(b.vertex & 7) << VERTEX_SHIFT
        | u32::from(b.vertex_complement) << VERTEX_COMPLEMENT_SHIFT
}

impl MaterialGpu {
    /// The slots a surface evaluation reads ([`surface_slots`](MaterialGpu::surface_slots)), and
    /// those of them that read what the slot before them did
    /// ([`shared_slots`](MaterialGpu::shared_slots)): a packed texture's other channels.
    fn read_slots(&self) -> [[u32; 2]; 2] {
        const { assert!(slot::COUNT < 64) };
        let mut mask = [0; 2];
        let mut shared = [0; 2];
        let mut before = None;
        // Depth comes first because it determines whether transmission color reads a texel.
        // The other slots keep their order, including coat before its tangent.
        for (i, texture) in self.textures.iter().enumerate() {
            let modes = self.samplers[i].modes;
            let vertex = self.flags & material_flags::VERTEX != 0
                && modes & ((7 << VERTEX_SHIFT) | (255 << VERTEX_COMPLEMENT_SHIFT)) != 0;
            if *texture != TextureIndex::NONE || vertex {
                let bit = if i == slot::TRANSMISSION_DEPTH {
                    0
                } else {
                    i + 1
                };
                mask[bit / 32] |= 1 << (bit % 32);
                if before.is_some_and(|b| self.same_texel(b, i)) {
                    shared[bit / 32] |= 1 << (bit % 32);
                }
                before = Some(i);
            }
        }
        [mask, shared]
    }

    /// Whether every hit reads one texel for slots `a` and `b`: both always read, at one place of
    /// one texture.
    fn same_texel(&self, a: usize, b: usize) -> bool {
        // The slots a hit may leave unread, reads at another footprint or reads out of order
        // (`standard_surface`).
        let apart = |s| {
            matches!(
                s,
                slot::OPACITY
                    | slot::EMISSION
                    | slot::EMISSION_LUMINANCE
                    | slot::DISPLACEMENT
                    | slot::DISPLACEMENT_U
                    | slot::DISPLACEMENT_V
                    | slot::ANISOTROPY
                    | slot::TANGENT
                    | slot::COAT_TANGENT
                    | slot::TRANSMISSION_COLOR
                    | slot::TRANSMISSION_DEPTH
                    | slot::TRANSMISSION_SCATTER
                    | slot::TRANSMISSION_SCATTER_ANISOTROPY
                    | slot::DISPERSION_SCALE
                    | slot::DISPERSION_ABBE
            )
        };
        // How a slot reads beside its channels and what becomes of them.
        let place = |s: usize| {
            let t = &self.samplers[s];
            (
                self.textures[s],
                t.sampler,
                t.modes & ((1 << CHANNEL_SHIFT) - 1),
                &self.uv_transforms[6 * s..6 * s + 6],
            )
        };
        let wraps = self.samplers[a].modes;
        let constant = u32::from(wrap::CONSTANT);
        !apart(a)
            && !apart(b)
            && self.textures[a] != TextureIndex::NONE
            && wraps & TILED == 0
            && wraps & 7 != constant
            && wraps >> 3 & 7 != constant
            && place(a) == place(b)
    }

    /// The lobes a scene's material table gives the record where no surface type links
    /// ([`lobes`](MaterialGpu::lobes)): those its own weights give it.
    pub fn standard_lobes(&self) -> u32 {
        record_lobes(self, &[0], 0)
    }

    /// The record of a cooked material whose slots read `textures`. A color slot's factor
    /// multiplies its texels in the texture's primaries; the flags follow the parameters.
    pub fn new(m: &Material, textures: &[BoundTexture; slot::COUNT]) -> Self {
        use material_flags as f;
        let bound = |s: usize| textures[s].index != TextureIndex::NONE;
        let mut flags = 0;
        let mut set = |on: bool, flag: u32| {
            if on {
                flags |= flag;
            }
        };
        let thin = m.thin_walled != 0;
        let class = m.class();
        let dielectric = class == SurfaceClass::Dielectric;
        let presence = class == SurfaceClass::Presence;
        let subsurface = m.subsurface_weight > 0.0 && !thin && !dielectric;
        set(m.alpha_mode == Material::MASK, f::ALPHA_TESTED);
        set(m.double_sided != 0, f::DOUBLE_SIDED);
        set(thin, f::THIN_WALLED);
        set(dielectric, f::DIELECTRIC);
        set(presence, f::PRESENCE);
        set(m.emission_luminance > 0.0, f::EMISSIVE);
        set(m.casts(), f::CASTER);
        set(subsurface, f::SUBSURFACE);
        set(bound(slot::DISPLACEMENT), f::DISPLACED);
        set(
            bound(slot::DISPLACEMENT_U) || bound(slot::DISPLACEMENT_V),
            f::DISPLACED_TANGENT,
        );
        // A thin wall has no medium, but its IOR still disperses.
        let tinted = bound(slot::TRANSMISSION_COLOR) && m.transmission_depth > 0.0;
        let medium = (slot::TRANSMISSION_DEPTH..=slot::TRANSMISSION_SCATTER_ANISOTROPY).any(bound);
        let dispersion = bound(slot::DISPERSION_SCALE) || bound(slot::DISPERSION_ABBE);
        set(
            dispersion || (!thin && (medium || tinted)),
            f::MEDIUM_TEXTURED,
        );
        set(m.coat_weight > 0.0, f::COAT);
        set(m.fuzz_weight > 0.0, f::FUZZ);
        set(m.thin_film_weight > 0.0, f::THIN_FILM);
        set(m.specular_anisotropy > 0.0, f::ANISOTROPY);
        set(m.hair != 0 && m.surface == 0, f::HAIR);
        set(m.textures.iter().any(|b| b.vertex != 0), f::VERTEX);
        set(
            m.object_normals & Material::OBJECT_NORMAL != 0,
            f::OBJECT_NORMAL,
        );
        set(
            m.object_normals & Material::OBJECT_COAT_NORMAL != 0,
            f::OBJECT_COAT_NORMAL,
        );
        set(
            (slot::MORE..slot::DISPLACEMENT_U).any(bound),
            f::MORE_TEXTURES,
        );
        flags |= u32::from(m.sound) << f::SOUND_SHIFT;
        let mut record = Self {
            base_color: m.base_color,
            base_weight: m.base_weight,
            specular_color: m.specular_color,
            specular_weight: m.specular_weight,
            emission_color: m.emission_color,
            emission_luminance: m.emission_luminance,
            transmission_color: m.transmission_color,
            transmission_depth: m.transmission_depth,
            transmission_scatter: m.transmission_scatter,
            transmission_scatter_anisotropy: m.transmission_scatter_anisotropy,
            subsurface_color: m.subsurface_color,
            subsurface_weight: m.subsurface_weight,
            subsurface_radius_scale: m.subsurface_radius_scale,
            subsurface_radius: m.subsurface_radius,
            coat_color: m.coat_color,
            coat_weight: m.coat_weight,
            fuzz_color: m.fuzz_color,
            fuzz_weight: m.fuzz_weight,
            specular_roughness: m.specular_roughness,
            specular_ior: m.specular_ior,
            specular_anisotropy: m.specular_anisotropy,
            specular_rotation: m.specular_rotation,
            metalness: m.metalness,
            diffuse_roughness: m.diffuse_roughness,
            transmission_weight: m.transmission_weight,
            subsurface_scatter_anisotropy: m.subsurface_scatter_anisotropy,
            coat_roughness: m.coat_roughness,
            coat_ior: m.coat_ior,
            coat_darkening: m.coat_darkening,
            coat_anisotropy: m.coat_anisotropy,
            coat_rotation: m.coat_rotation,
            fuzz_roughness: m.fuzz_roughness,
            thin_film_weight: m.thin_film_weight,
            thin_film_thickness: m.thin_film_thickness,
            thin_film_ior: m.thin_film_ior,
            geometry_opacity: m.geometry_opacity,
            alpha_cutoff: m.alpha_cutoff,
            flags,
            displacement_scale: m.displacement_scale,
            displacement_offset: m.displacement_offset,
            object_frame: m.object_frame.concat().try_into().expect("nine entries"),
            displacement_tangent: [
                m.displacement_tangent[0][0],
                m.displacement_tangent[0][1],
                m.displacement_tangent[1][0],
                m.displacement_tangent[1][1],
            ],
            textures: textures.map(|t| t.index),
            samplers: std::array::from_fn(|i| TextureSamplerGpu {
                sampler: textures[i].sampler,
                modes: binding_modes(&m.textures[i], &textures[i]),
            }),
            surface: u32::from(m.surface),
            tangent_set: u32::from(m.tangent_set()),
            coat_tangent_set: u32::from(m.coat_tangent_set()),
            transmission_dispersion_scale: m.transmission_dispersion_scale,
            transmission_dispersion_abbe_number: m.transmission_dispersion_abbe_number,
            back: 0,
            priority: m.priority,
            lobes: 0,
            picked_light: 0.0,
            surface_slots: [0; 2],
            shared_slots: [0; 2],
            _pad: 0,
            data: 0,
            texture_streams: GpuPtr::NULL,
            tiles: textures.map(|t| t.tiles),
            uv_transforms: std::array::from_fn(|i| m.uv_transforms[i / 6][i % 6]),
            outside: std::array::from_fn(|i| m.textures[i / 4].outside[i % 4]),
            hair: m.strands,
        };
        [record.surface_slots, record.shared_slots] = record.read_slots();
        record
    }
}

pub(crate) struct MaterialTable {
    pub(crate) table: Table<MaterialGpu>,
    /// What taps read of each texture's stream by its heap index, zero for textures that do not
    /// stream; every record written points `MaterialGpu::texture_streams` at it.
    pub(crate) streams: Allocation<TextureStreamEntry>,
    /// What each record may show a path.
    features: Mutex<MaterialFeatures>,
    /// What each record gives the hit records of the runs that show it (`hit_key`).
    hit_keys: Mutex<HashMap<u32, [u32; 4]>>,
    /// What each record brings to the hits of one that picks it.
    shown: Mutex<HashMap<u32, Shown>>,
    /// Which materials' surfaces pick which. Locked before the others.
    picks: Mutex<Picks>,
    /// Counts the records whose `hit_key` changed: a hit table written before then is rewritten
    /// whole.
    hit_epoch: AtomicU64,
    /// What each linked surface type declares (`KernelSet::surface_declares`), by id from 1.
    declares: &'static [u32],
    /// By material, the materials that name it as their back.
    fronts: Mutex<HashMap<u32, HashSet<u32>>>,
}

/// The materials that linked surfaces show at hits on others ([`MaterialWriter::set_picks`]).
#[derive(Default)]
struct Picks {
    /// By material whose linked type picks: the record it was given and the materials it may pick.
    of: HashMap<u32, (MaterialGpu, Vec<MaterialId>)>,
    /// By material that may be picked, those whose surfaces may.
    by: HashMap<u32, BTreeSet<u32>>,
}

impl Picks {
    /// Material `id` holds `m`, whose surface may pick `picks`.
    fn set(&mut self, id: MaterialId, m: &MaterialGpu, picks: Vec<MaterialId>) {
        self.unset(id);
        for p in &picks {
            self.by.entry(p.0).or_default().insert(id.0);
        }
        self.of.insert(id.0, (*m, picks));
    }

    /// Material `id` is of no type that picks.
    fn unset(&mut self, id: MaterialId) {
        for p in self
            .of
            .remove(&id.0)
            .into_iter()
            .flat_map(|(_, picks)| picks)
        {
            if let Some(by) = self.by.get_mut(&p.0) {
                by.remove(&id.0);
                if by.is_empty() {
                    self.by.remove(&p.0);
                }
            }
        }
    }

    /// Material `id` is gone: it picks none, and none picks it.
    fn free(&mut self, id: MaterialId) {
        self.unset(id);
        for by in self.by.remove(&id.0).into_iter().flatten() {
            let (_, picks) = self.of.get_mut(&by).expect("a material that picks");
            picks.retain(|p| *p != id);
        }
    }
}

/// What materials bring to the hits of one whose surface picks them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Shown {
    /// `weight_lobes`.
    pub(crate) lobes: u32,
    /// The luminance of the brightest's emission, nits.
    light: f32,
    dielectric: bool,
    /// One has a coat that is anisotropic.
    pub(crate) anisotropic_coat: bool,
}

impl Shown {
    fn of(m: &MaterialGpu) -> Self {
        Self {
            lobes: weight_lobes(m),
            light: if m.flags & material_flags::EMISSIVE != 0 {
                let color = m
                    .emission_color
                    .map(|c| f64::from(c * m.emission_luminance).max(0.0));
                orr_color::luminance(color) as f32
            } else {
                0.0
            },
            dielectric: m.flags & material_flags::DIELECTRIC != 0,
            anisotropic_coat: m.coat_weight > 0.0 && m.coat_anisotropy > 0.0,
        }
    }

    /// What these and `other` bring.
    fn with(self, other: Self) -> Self {
        Self {
            lobes: self.lobes | other.lobes,
            light: self.light.max(other.light),
            dielectric: self.dielectric || other.dielectric,
            anisotropic_coat: self.anisotropic_coat || other.anisotropic_coat,
        }
    }
}

/// What `orr_scene.runs`' `hit_data` and `sbt.slang`'s pin read of a record: the flags they test,
/// its back, its linked surface id and the lobes that `HIT_LOBED`, `HIT_EMITS` and `HIT_UNLIT` name.
fn hit_key(m: &MaterialGpu) -> [u32; 4] {
    use {material_flags as f, material_lobes as l};
    let flags =
        f::ALPHA_TESTED | f::THIN_WALLED | f::DIELECTRIC | f::PRESENCE | f::HAS_BACK | f::HAIR;
    [
        m.flags & flags,
        m.back,
        m.surface,
        m.lobes & (l::RICH | l::EMISSION | l::UNLIT),
    ]
}

/// Whether pixels of `m` may use the extended G-buffer targets: by its record where the
/// standard surface shades it, and by the lobes its linked surface type declares among
/// `declares` and those of what it may pick, `picked`.
pub(crate) fn needs_extended(m: &MaterialGpu, declares: &[u32], picked: u32) -> bool {
    use {material_flags as f, material_lobes as l};
    let picked = if always_shades(declares, m.surface) {
        0
    } else {
        picked
    };
    let linked = declared_lobes(declares, m.surface) | picked;
    let subsurface = m.subsurface_weight > 0.0 || linked & l::SUBSURFACE != 0;
    let thin_sss = m.flags & f::THIN_WALLED != 0 && subsurface;
    let lobes = f::SUBSURFACE | f::COAT | f::FUZZ | f::THIN_FILM | f::ANISOTROPY;
    thin_sss || m.flags & lobes != 0 || linked & (l::RICH | l::ANISOTROPY) != 0
}

/// What the linked type of surface id `surface` declares among `declares`, the types' by id
/// from 1; nothing for id 0 and an id nothing links, which the standard surface shades.
fn declared(declares: &[u32], surface: u32) -> u32 {
    (surface as usize)
        .checked_sub(1)
        .and_then(|i| declares.get(i))
        .copied()
        .unwrap_or(0)
}

/// The lobes that the linked type of surface id `surface` declares.
pub(crate) fn declared_lobes(declares: &[u32], surface: u32) -> u32 {
    use {material_lobes as l, orr_shaders::surface_declares as d};
    let declared = declared(declares, surface);
    [
        (d::TRANSMISSION, l::TRANSMISSION),
        (d::SUBSURFACE, l::SUBSURFACE),
        (d::COAT, l::COAT),
        (d::FUZZ, l::FUZZ),
        (d::THIN_FILM, l::THIN_FILM),
        (d::EMISSION, l::EMISSION),
        (d::ANISOTROPY, l::ANISOTROPY),
    ]
    .into_iter()
    .filter(|(bit, _)| declared & bit != 0)
    .fold(0, |lobes, (_, lobe)| lobes | lobe)
}

/// `MaterialGpu::lobes` of record `m`: the lobes it has where the standard surface shades it
/// ([`shown_lobes`]), and those its linked type declares.
pub(crate) fn record_lobes(m: &MaterialGpu, declares: &[u32], picked: u32) -> u32 {
    shown_lobes(m, declares, picked) | declared_lobes(declares, m.surface)
}

/// Whether surface id `surface` names a linked type among `declares`, the types' by id from 1.
pub(crate) fn linked_type(declares: &[u32], surface: u32) -> bool {
    (surface as usize)
        .checked_sub(1)
        .is_some_and(|i| i < declares.len())
}

/// Whether the linked type of surface id `surface` picks what its hits show.
fn type_picks(declares: &[u32], surface: u32) -> bool {
    declared(declares, surface) & orr_shaders::surface_declares::PICK != 0
}

/// `m` with what the table says of its surface, which may pick what brings `picked`.
fn told(m: &MaterialGpu, declares: &[u32], picked: Shown) -> MaterialGpu {
    let picks = type_picks(declares, m.surface);
    let flag = if picks { material_flags::PICKS } else { 0 };
    let lobes = record_lobes(m, declares, picked.lobes);
    MaterialGpu {
        flags: m.flags & !material_flags::PICKS | flag,
        lobes,
        picked_light: if picks && lobes & material_lobes::EMISSION != 0 {
            Shown::of(m).with(picked).light
        } else {
            0.0
        },
        ..*m
    }
}

/// Whether the linked type of surface id `surface` shades every hit itself.
fn always_shades(declares: &[u32], surface: u32) -> bool {
    declared(declares, surface) & orr_shaders::surface_declares::ALWAYS_SHADES != 0
}

/// The lobes that record `m`'s own weights and `picked`, those of the materials its surface may
/// pick, give a hit: where the standard surface shades it, which a linked type that shades every
/// hit itself (`always_shades`) never leaves it.
pub(crate) fn shown_lobes(m: &MaterialGpu, declares: &[u32], picked: u32) -> u32 {
    if always_shades(declares, m.surface) {
        return 0;
    }
    weight_lobes(m) | picked
}

/// The lobes the standard surface gives a hit on record `m`.
fn weight_lobes(m: &MaterialGpu) -> u32 {
    use {material_flags as f, material_lobes as l};
    [
        (m.transmission_weight > 0.0, l::TRANSMISSION),
        (m.subsurface_weight > 0.0, l::SUBSURFACE),
        (m.coat_weight > 0.0, l::COAT),
        (m.fuzz_weight > 0.0, l::FUZZ),
        (m.thin_film_weight > 0.0, l::THIN_FILM),
        (m.emission_luminance != 0.0, l::EMISSION),
        (m.flags & f::ANISOTROPY != 0, l::ANISOTROPY),
        (m.flags & f::UNLIT != 0, l::UNLIT),
    ]
    .into_iter()
    .filter(|(on, _)| *on)
    .fold(0, |lobes, (_, lobe)| lobes | lobe)
}

/// Whether a material of surface id `front` may have one of surface id `back` as its back:
/// hit shaders made for one linked type shade neither side of another's, so the two are one id
/// or a linked type among them declares its other side.
fn sides(declares: &[u32], front: u32, back: u32) -> bool {
    // An id nothing links is the standard surface's, as id 0 is.
    let linked = |id: u32| if id as usize <= declares.len() { id } else { 0 };
    let (front, back) = (linked(front), linked(back));
    let either = declared(declares, front) | declared(declares, back);
    front == back || either & orr_shaders::surface_declares::OTHER_SIDE != 0
}

impl MaterialTable {
    pub(crate) fn new(device: &Device, declares: &'static [u32]) -> Result<Self> {
        Ok(Self {
            declares,
            fronts: Mutex::new(HashMap::new()),
            table: Table::new(device, MemoryPriority::Normal, "materials")?,
            streams: device.gpu_malloc(
                MemoryKind::DeviceLocal,
                u64::from(device.image_slots()),
                "texture streams",
            )?,
            features: Mutex::new(MaterialFeatures::default()),
            hit_keys: Mutex::new(HashMap::new()),
            shown: Mutex::new(HashMap::new()),
            picks: Mutex::new(Picks::default()),
            hit_epoch: AtomicU64::new(0),
        })
    }

    /// `m` as the table stores it: pointing at the texture stream table, with what its surface may
    /// show where it may pick what brings `picked`.
    fn record(&self, m: &MaterialGpu, picked: Shown) -> MaterialGpu {
        let [surface_slots, shared_slots] = m.read_slots();
        MaterialGpu {
            texture_streams: self.streams.gpu(),
            surface_slots,
            shared_slots,
            ..told(m, self.declares, picked)
        }
    }

    /// The record of a new material `id` holding `m`, which picks no other yet.
    pub(crate) fn mount(&self, id: MaterialId, m: &MaterialGpu) -> Result<MaterialGpu> {
        let record = self.record(m, Shown::default());
        self.check_sides(id, &record)?;
        if type_picks(self.declares, m.surface) {
            self.picks.lock().unwrap().set(id, m, vec![]);
        }
        self.note(id, &record, Shown::default());
        Ok(record)
    }

    /// Fails where `m` as material `id` would share a triangle with a material of another
    /// surface id that neither linked type declares ([`sides`]): as the front of its back, or
    /// as the back of the materials that name it.
    fn check_sides(&self, id: MaterialId, m: &MaterialGpu) -> Result<()> {
        use material_flags as f;
        let keys = self.hit_keys.lock().unwrap();
        if m.flags & f::HAS_BACK != 0 {
            let back = if m.back == id.0 {
                Some(m.surface)
            } else {
                keys.get(&m.back).map(|k| k[2])
            };
            if back.is_some_and(|back| !sides(self.declares, m.surface, back)) {
                return Err(crate::Error::UndeclaredOtherSide {
                    front: id,
                    back: MaterialId(m.back),
                });
            }
        }
        let fronts = self.fronts.lock().unwrap();
        for &front in fronts.get(&id.0).into_iter().flatten() {
            if front != id.0 && !sides(self.declares, keys[&front][2], m.surface) {
                return Err(crate::Error::UndeclaredOtherSide {
                    front: MaterialId(front),
                    back: id,
                });
            }
        }
        Ok(())
    }

    /// Material `id` names `back` as its back in place of `was`.
    fn note_back(&self, id: u32, was: Option<u32>, back: Option<u32>) {
        if was == back {
            return;
        }
        let mut fronts = self.fronts.lock().unwrap();
        if let Some(was) = was
            && let Some(set) = fronts.get_mut(&was)
        {
            set.remove(&id);
            if set.is_empty() {
                fronts.remove(&was);
            }
        }
        if let Some(back) = back {
            fronts.entry(back).or_default().insert(id);
        }
    }

    /// Records what material `id` now holds: `m`, as [`Self::record`] gave it for `picked` and
    /// [`Self::check_sides`] passed it.
    fn note(&self, id: MaterialId, m: &MaterialGpu, picked: Shown) {
        self.features
            .lock()
            .unwrap()
            .set(id.0, SceneFeatures::of_material(m, self.declares, picked));
        self.shown.lock().unwrap().insert(id.0, Shown::of(m));
        let key = hit_key(m);
        let was = self.hit_keys.lock().unwrap().insert(id.0, key);
        let back = |k: [u32; 4]| (k[0] & material_flags::HAS_BACK != 0).then_some(k[1]);
        self.note_back(id.0, was.and_then(back), back(key));
        if was != Some(key) {
            self.hit_epoch.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Counts the records whose hit records changed (`hit_key`).
    pub(crate) fn hit_epoch(&self) -> u64 {
        self.hit_epoch.load(Ordering::Relaxed)
    }

    /// What any material may show a path.
    pub(crate) fn features(&self) -> SceneFeatures {
        self.features.lock().unwrap().any()
    }

    pub(crate) fn any_emits<'a>(&self, ids: impl IntoIterator<Item = &'a MaterialId>) -> bool {
        let features = self.features.lock().unwrap();
        ids.into_iter().any(|id| features.emits(id.0))
    }

    /// Whether material `id`'s record bounds an interior (`MaterialFeatures::bounds_interior`).
    pub(crate) fn bounds_interior(&self, id: MaterialId) -> bool {
        self.features.lock().unwrap().bounds_interior(id.0)
    }

    /// Whether any of `ids` casts caustics.
    pub(crate) fn any_casts<'a>(&self, ids: impl IntoIterator<Item = &'a MaterialId>) -> bool {
        let features = self.features.lock().unwrap();
        features.casts() && ids.into_iter().any(|id| features.casting(id.0))
    }

    pub(crate) fn alloc(&self, device: &Device) -> Result<MaterialId> {
        self.table.alloc(device, 1).map(MaterialId)
    }

    /// Returns `id` for reuse; its record stays until a new material overwrites it.
    pub(crate) fn free(&self, id: MaterialId) {
        // Held until nothing says the material is there, so that none comes to pick it.
        let mut picks = self.picks.lock().unwrap();
        picks.free(id);
        self.features.lock().unwrap().free(id.0);
        self.shown.lock().unwrap().remove(&id.0);
        let was = self.hit_keys.lock().unwrap().remove(&id.0);
        let back = |k: [u32; 4]| (k[0] & material_flags::HAS_BACK != 0).then_some(k[1]);
        self.note_back(id.0, was.and_then(back), None);
        self.table.free(id.0, 1);
    }
}

/// Writes material records into the frame's upload window. Send: one per thread.
pub struct MaterialWriter<'f> {
    pub(crate) device: &'f Device,
    pub(crate) table: &'f MaterialTable,
    pub(crate) window: &'f UploadWindow,
    pub(crate) seq: &'f AtomicU64,
    pub(crate) records: &'f Mutex<Vec<Record>>,
}

impl MaterialWriter<'_> {
    /// A new material holding `m`.
    pub fn create(&mut self, m: &MaterialGpu) -> Result<MaterialId> {
        let id = self.table.alloc(self.device)?;
        if let Err(e) = self.update(id, m) {
            self.table.free(id);
            return Err(e);
        }
        Ok(id)
    }

    /// Gives back material `id`, one of [`create`](Self::create)'s, whose place a new one may take:
    /// nothing shows it from this frame on.
    pub fn remove(&mut self, id: MaterialId) {
        self.table.free(id);
    }

    /// Replaces material `id` from this frame on. Its triangles stay as opaque or micromapped in
    /// traversal as their mount cooked them: coverage that changes at run time goes through a
    /// linked surface's `coverage`. A tessellated entry's `displacement_reach` must cover what its
    /// materials displace as updated. While its linked type picks what hits show (`ISurface.pick`)
    /// it may pick what [`set_picks`](Self::set_picks) last named.
    ///
    /// Fails, changing nothing, where a dielectric could then show at hits on a material that is
    /// none, as one of those it may pick or as one that may pick it.
    pub fn update(&mut self, id: MaterialId, m: &MaterialGpu) -> Result<()> {
        assert!(
            id.0 < self.table.table.capacity(),
            "{id:?} is outside the material table"
        );
        let mut all = self.table.picks.lock().unwrap();
        let picks = all.of.get(&id.0).map_or(vec![], |(_, picks)| picks.clone());
        self.replace(&mut all, id, m, picks)
    }

    /// The materials that the linked surface of material `id` may have hits show in its place
    /// (`ISurface.pick`), in place of those named before. They may change afterwards.
    ///
    /// Fails where `id` is of no linked type that picks, where one of `picks` is no material, and
    /// where one is a dielectric and `id` is none.
    pub fn set_picks(&mut self, id: MaterialId, picks: &[MaterialId]) -> Result<()> {
        let mut all = self.table.picks.lock().unwrap();
        let Some((m, _)) = all.of.get(&id.0) else {
            return Err(crate::Error::UndeclaredPick(id));
        };
        let m = *m;
        let others = picks.iter().copied().filter(|&p| p != id).collect();
        self.replace(&mut all, id, &m, others)
    }

    fn replace(
        &self,
        all: &mut Picks,
        id: MaterialId,
        m: &MaterialGpu,
        picks: Vec<MaterialId>,
    ) -> Result<()> {
        let may_pick = type_picks(self.table.declares, m.surface);
        let picks = if may_pick { picks } else { vec![] };
        let now = Shown::of(m);
        let was = self.table.shown.lock().unwrap().get(&id.0).copied();
        // All that can fail comes before anything changes.
        let mut ready = vec![self.prepare(id, m, &picks, (id, now))?];
        if was != Some(now) {
            // Those that may pick it show what it does.
            for &by in all.by.get(&id.0).into_iter().flatten() {
                let (m, picks) = &all.of[&by];
                ready.push(self.prepare(MaterialId(by), m, picks, (id, now))?);
            }
        }
        if may_pick {
            all.set(id, m, picks);
        } else {
            all.unset(id);
        }
        for p in ready {
            self.commit(&p);
        }
        Ok(())
    }

    /// The record of `m` as material `id`, whose surface may pick `picks`, where material `new.0`
    /// is about to show `new.1`.
    fn prepare(
        &self,
        id: MaterialId,
        m: &MaterialGpu,
        picks: &[MaterialId],
        new: (MaterialId, Shown),
    ) -> Result<Prepared> {
        let mut all = Shown::default();
        for &picked in picks {
            let shown = if picked == new.0 {
                new.1
            } else {
                let there = self.table.shown.lock().unwrap().get(&picked.0).copied();
                there.ok_or(crate::Error::UnknownMaterial(picked))?
            };
            if shown.dielectric && !Shown::of(m).dielectric {
                return Err(crate::Error::PickedDielectric { by: id, picked });
            }
            all = all.with(shown);
        }
        let record = self.table.record(m, all);
        self.table.check_sides(id, &record)?;
        let src = self.window.put(self.device, &record)?;
        Ok(Prepared {
            id,
            record,
            picked: all,
            src,
        })
    }

    fn commit(&self, p: &Prepared) {
        self.table.note(p.id, &p.record, p.picked);
        let dst = self.table.table.entry(p.id.0);
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        self.records
            .lock()
            .unwrap()
            .push(Record::values(seq, dst, p.src, 1));
    }
}

/// A material's record in the frame's upload window, not yet the material's.
struct Prepared {
    id: MaterialId,
    record: MaterialGpu,
    /// What its surface may pick brings.
    picked: Shown,
    src: GpuPtr<MaterialGpu>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A linked record shows the lobes of its type's lobe methods and of its own weights and
    /// no others, walks only off a thin wall, and stands back to back with another surface id
    /// only where one of the two types declares its other side.
    #[test]
    fn a_linked_record_shows_what_its_type_declares() {
        use orr_shaders::surface_declares as d;
        use {SceneFeatures as F, material_flags as f};
        let declares = [
            0,
            d::SUBSURFACE | d::EMISSION,
            d::OTHER_SIDE | d::ALWAYS_SHADES,
            d::COAT,
            d::PICK,
            d::PICK | d::ALWAYS_SHADES,
        ];
        let picking = |surface: u32, edit: fn(&mut MaterialGpu), picked: fn(&mut MaterialGpu)| {
            let mut m: MaterialGpu = Zeroable::zeroed();
            m.surface = surface;
            edit(&mut m);
            let mut other: MaterialGpu = Zeroable::zeroed();
            picked(&mut other);
            let picked = Shown::of(&other);
            F::of_material(&told(&m, &declares, picked), &declares, picked)
        };
        let features = |surface, edit| picking(surface, edit, |_| {});
        // A linked type may read the vertex color stream and uv set 1 itself.
        let linked = F::LINKED_SURFACES | F::VERTEX_COLORS | F::SECOND_UVS;
        assert_eq!(features(1, |_| {}), linked);
        // A type that may leave a hit to the standard surface shows its record's weights there.
        assert_eq!(
            features(1, |m| m.coat_weight = 0.5),
            linked | F::COAT | F::LINKED_LOBE_FACTORS
        );
        assert_eq!(
            features(1, |m| (m.coat_weight, m.coat_anisotropy) = (0.5, 0.5)),
            linked | F::COAT | F::LINKED_LOBE_FACTORS | F::ANISOTROPY
        );
        // So it does those of the materials it may pick.
        let picks = linked | F::PICKS;
        assert_eq!(features(5, |_| {}), picks);
        let coated: fn(&mut MaterialGpu) = |m| m.coat_weight = 0.5;
        let coat = picks | F::COAT | F::LINKED_LOBE_FACTORS | F::EXTENDED;
        assert_eq!(picking(5, |_| {}, coated), coat);
        assert_eq!(
            picking(
                5,
                |_| {},
                |m| (m.coat_weight, m.coat_anisotropy) = (0.5, 0.5)
            ),
            coat | F::ANISOTROPY
        );
        let glowing: fn(&mut MaterialGpu) = |m| {
            m.flags = f::EMISSIVE;
            (m.emission_luminance, m.emission_color) = (9.0, [1.0; 3]);
        };
        let lit = picks | F::PICKED_LIGHT | F::EMISSIVE;
        assert_eq!(
            picking(5, |_| {}, glowing),
            lit | F::LINKED_EMISSION_FACTORS
        );
        // One that shades every hit itself never does.
        assert_eq!(picking(6, |_| {}, coated), picks);
        assert_eq!(picking(6, |_| {}, glowing), picks);
        assert_eq!(features(3, |m| m.coat_weight = 0.5), linked);
        assert_eq!(features(3, |m| m.emission_luminance = 2.0), linked);
        assert_eq!(
            features(2, |_| {}),
            linked | F::SUBSURFACE | F::EMISSIVE | F::WALKING | F::EXTENDED
        );
        assert_eq!(
            features(2, |m| m.flags = f::THIN_WALLED),
            linked | F::SUBSURFACE | F::EMISSIVE | F::EXTENDED
        );
        assert_eq!(
            features(4, |_| {}),
            linked | F::COAT | F::EXTENDED | F::ANISOTROPY,
            "a declared coat may be anisotropic"
        );
        assert_eq!(features(7, |_| {}), linked, "an id nothing links");
        assert_eq!(
            features(7, |m| m.coat_weight = 0.5),
            linked | F::COAT | F::LOBE_FACTORS,
            "an id nothing links is the standard's"
        );

        assert!(sides(&declares, 1, 1));
        assert!(!sides(&declares, 1, 0) && !sides(&declares, 0, 2) && !sides(&declares, 1, 2));
        assert!(sides(&declares, 0, 3) && sides(&declares, 3, 1));
        assert!(
            sides(&declares, 0, 7),
            "an id nothing links is the standard's"
        );
    }

    /// A material that is gone picks none and is picked by none, whatever takes its id.
    #[test]
    fn picks_follow_the_materials_that_are_there() {
        let m: MaterialGpu = Zeroable::zeroed();
        let [a, b, c, d] = [0, 1, 2, 3].map(MaterialId);
        let mut picks = Picks::default();
        picks.set(a, &m, vec![c, d]);
        picks.set(b, &m, vec![c]);
        assert_eq!(picks.by[&c.0], BTreeSet::from([a.0, b.0]));
        picks.free(c);
        assert!(!picks.by.contains_key(&c.0) && picks.of[&b.0].1.is_empty());
        assert_eq!(picks.of[&a.0].1, [d]);
        picks.set(a, &m, vec![b]);
        assert!(!picks.by.contains_key(&d.0));
        picks.free(a);
        assert!(!picks.of.contains_key(&a.0) && picks.by.is_empty());
    }

    #[test]
    fn cooked_materials_take_their_flags_and_slot_bits() {
        let record = |m: &Material| MaterialGpu::new(m, &[BoundTexture::NONE; slot::COUNT]);
        let base = Material::default();
        let coat = Material {
            coat_weight: 0.5,
            ..base
        };
        assert_ne!(record(&coat).flags & material_flags::COAT, 0);
        let glass = Material {
            transmission_weight: 1.0,
            subsurface_weight: 1.0,
            ..coat
        };
        let flags = record(&glass).flags;
        assert_ne!(flags & material_flags::DIELECTRIC, 0);
        assert_eq!(
            flags & material_flags::SUBSURFACE,
            0,
            "transmission wins over subsurface"
        );
        let skin = Material {
            subsurface_weight: 1.0,
            ..base
        };
        assert_ne!(record(&skin).flags & material_flags::SUBSURFACE, 0);
        let mut veil = Material {
            alpha_mode: Material::BLEND,
            ..base
        };
        veil.textures[slot::OPACITY].vertex = 1;
        assert_eq!(veil.class(), SurfaceClass::Presence);
        assert_ne!(record(&veil).flags & material_flags::PRESENCE, 0);

        let mut m = base;
        m.textures[slot::DISPLACEMENT].channels = 3;
        m.textures[slot::NORMAL].uv_set = 1;
        let mut textures = [BoundTexture::NONE; slot::COUNT];
        textures[slot::DISPLACEMENT] = BoundTexture {
            index: TextureIndex(4),
            primaries: Primaries::Rec2020.id(),
            sampler: SamplerIndex(7),
            ..BoundTexture::NONE
        };
        let g = MaterialGpu::new(&m, &textures);
        assert_ne!(g.flags & material_flags::DISPLACED, 0);
        let modes = g.samplers[slot::DISPLACEMENT].modes;
        assert_eq!(modes >> CHANNEL_SHIFT & 15, 3);
        assert_eq!(
            modes >> PRIMARIES_SHIFT & 3,
            u32::from(Primaries::Rec2020.id())
        );
        assert_ne!(g.samplers[slot::NORMAL].modes & UV_SET, 0);
        assert_eq!(modes & UV_SET, 0);
        assert_eq!(g.textures[slot::DISPLACEMENT], TextureIndex(4));
        m.textures[slot::NORMAL].wrap = [0xff; 2];
        m.textures[slot::NORMAL].filter = 0xff;
        let stray = MaterialGpu::new(&m, &textures);
        assert_eq!(stray.samplers[slot::NORMAL].modes & TILED, 0);
    }
}
