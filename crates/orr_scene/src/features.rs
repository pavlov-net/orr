//! What a scene may hold that its paths' kernels are compiled for.

use std::collections::HashMap;
use std::ops::{BitOr, BitOrAssign};

use orr_gpu::SpecEntry;

use crate::MaterialGpu;
use crate::material::{Shown, TILED, UV_SET, material_flags as f};
use crate::shaders::scene_may::{MAY3_MEDIUM_LAYER, MAY3_PRIORITIES, MAY3_SECOND_UVS};

/// The specialization constants of a kernel made for a [`SceneFeatures::surface_may`] alone.
pub(crate) const SURFACE_MAY: [SpecEntry; 2] = [
    SpecEntry {
        constant_id: SceneFeatures::SURFACE_MAY_IDS[0],
        offset: 0,
        size: 4,
    },
    SpecEntry {
        constant_id: SceneFeatures::SURFACE_MAY_IDS[1],
        offset: 4,
        size: 4,
    },
];

/// What a scene may hold that decides which stages a ray tracing pipeline's hit groups have, and
/// that no shader tests.
pub mod stage_may {
    /// A material may emit by its own emission factor.
    pub const MAY_EMISSION_FACTORS: u32 = 1 << 0;
    /// A material of a linked surface id may emit by its emission factor.
    pub const MAY_LINKED_EMISSION_FACTORS: u32 = 1 << 1;
    /// A material's own weights may give it a coat, fuzz, thin film or subsurface.
    pub const MAY_LOBE_FACTORS: u32 = 1 << 2;
    /// The weights of a material of a linked surface id may give it a coat, fuzz, thin film or
    /// subsurface.
    pub const MAY_LINKED_LOBE_FACTORS: u32 = 1 << 3;
    /// A material of a linked type that may leave a hit to the standard surface transmits by its
    /// own weight.
    pub const MAY_LINKED_TRANSMISSION_FACTORS: u32 = 1 << 4;
    /// A projected emitter can light a hit in any material's group.
    pub const MAY_EMISSIVE_DECALS: u32 = 1 << 5;
}

/// What a scene may hold in a frame. A bit is set wherever the scene cannot rule its feature
/// out: from the records in the material table, which every scene shares, and from what the
/// scene itself holds. A kernel compiled without a feature runs only while its bit is clear.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SceneFeatures(pub u64);

impl SceneFeatures {
    /// Nothing.
    pub const NONE: Self = Self(0);
    /// Paths through a material may take a random walk: through its subsurface medium or its
    /// dense scattering interior.
    pub const WALKING: Self = Self(1 << 0);
    /// A material's surfaces bound an interior: a dielectric that is not thin-walled. Without
    /// one no point lies in an interior a view does not name.
    pub const INTERIORS: Self = Self(1 << 1);
    /// One of those interiors scatters, read without a surface point: its material's
    /// transmission depth and scatter are above 0.
    pub const SCATTERING_INTERIORS: Self = Self(1 << 2);
    /// A material's transmission has a dispersion scale and an Abbe number above 0.
    pub const DISPERSIVE: Self = Self(1 << 3);
    /// The scene holds a medium proxy.
    pub const MEDIUM_PROXIES: Self = Self(1 << 4);
    /// The scene holds a directional light.
    pub const DIRECTIONAL_LIGHTS: Self = Self(1 << 5);
    /// The scene holds a sphere, point or rect light.
    pub const LOCAL_LIGHTS: Self = Self(1 << 6);
    /// The scene holds a smoke entry: a view's [`RasterView::smoke_args`](crate::RasterView)
    /// is then set.
    pub const SMOKE: Self = Self(1 << 7);
    /// A material has a coat weight above 0.
    pub const COAT: Self = Self(1 << 8);
    /// A material has a fuzz weight above 0.
    pub const FUZZ: Self = Self(1 << 9);
    /// A material has a thin film weight above 0.
    pub const THIN_FILM: Self = Self(1 << 10);
    /// A material has a subsurface weight above 0.
    pub const SUBSURFACE: Self = Self(1 << 11);
    /// Geometry may have the class of a dielectric or a presence layer: a material that gave
    /// a mesh its class was one, or a producer entry is.
    pub const LAYERS: Self = Self(1 << 12);
    /// Geometry may hold triangles that are not opaque in traversal, particles apart: a
    /// material that a mesh was built with tested alpha, was a presence layer or a thin
    /// dielectric, a producer entry is not opaque, or a model has a chain, whose copies fade
    /// between its steps with every triangle a candidate.
    pub const COVERAGE: Self = Self(1 << 13);
    /// The scene holds a particle or smoke entry.
    pub const PARTICLES: Self = Self(1 << 14);
    /// A material emits.
    pub const EMISSIVE: Self = Self(1 << 15);
    /// A material scales a slot by its meshes' vertex color stream, or is of a linked surface
    /// type, which may read the stream itself.
    pub const VERTEX_COLORS: Self = Self(1 << 16);
    /// A material's texture slot reads a tile set.
    pub const TILED_TEXTURES: Self = Self(1 << 17);
    /// A material binds a texture slot past the transmission slot.
    pub const MORE_TEXTURES: Self = Self(1 << 24);
    /// The scene lists a decal.
    pub const DECALS: Self = Self(1 << 18);
    /// A texture has streamed: one may read no finer than its resident tiles and report the
    /// level it wants.
    pub const STREAMED_TEXTURES: Self = Self(1 << 25);
    /// A neural texture set has stood in for a texture: the material resolve may decode one.
    pub const NEURAL_TEXTURES: Self = Self(1 << 30);
    /// The scene holds a producer entry.
    pub const PRODUCERS: Self = Self(1 << 19);
    /// The scene holds a strand entry.
    pub const STRANDS: Self = Self(1 << 20);
    /// The scene holds a point entry, whose points rays test as spheres.
    pub const POINTS: Self = Self(1 << 43);
    /// The scene has held a skinned copy or a group hung from a palette's joint.
    pub const SKINNING: Self = Self(1 << 21);
    /// A sampled emitter's side may pass its light through a coat or fuzz.
    pub const COATED_EMITTERS: Self = Self(1 << 22);
    /// Geometry of the dielectric class may show a material that bounds no interior: a
    /// thin-walled dielectric, a record rewritten under a mesh built as glass, a consumer's
    /// material set over a section cooked as one, a page's set that puts such a material on
    /// one, or a dielectric producer entry's other material.
    pub const THIN_DIELECTRICS: Self = Self(1 << 23);
    /// The scene may hold a caustic caster: a copy of a model with a caster section, or a
    /// producer entry of clusters that rays trace with a material that casts.
    pub const CASTERS: Self = Self(1 << 26);
    /// A photon may meet a caster at an opaque vertex, where its chain goes on: a copy of a
    /// model with a caster section of the opaque class, or a producer entry that rays trace as
    /// geometry other than a layer while one of its materials casts. Without one a photon
    /// meets at most one opaque vertex, the surface it deposits on.
    pub const OPAQUE_CASTERS: Self = Self(1 << 29);
    /// The scene's environment may radiate: the scene's kernels link one that is not the
    /// default map, its map is set, or the scene holds a dome.
    pub const ENVIRONMENT: Self = Self(1 << 27);
    /// The scene holds a dome, whose light adds to the linked environment's.
    pub const DOMES: Self = Self(1 << 42);
    /// A record has the caster flag, which on a producer entry that rays trace makes
    /// [`Self::CASTERS`].
    const CASTING: Self = Self(1 << 28);
    /// A material is of a linked surface type, which shades its hits.
    pub const LINKED_SURFACES: Self = Self(1 << 33);
    /// A material the standard surface shades emits by its own emission factor.
    pub const EMISSION_FACTORS: Self = Self(1 << 34);
    /// As [`Self::EMISSION_FACTORS`], of a material of a linked type that may leave a hit to
    /// the standard surface: one that does not declare that it shades every hit itself.
    pub const LINKED_EMISSION_FACTORS: Self = Self(1 << 35);
    /// A material the standard surface shades has a coat, fuzz, thin film or subsurface by its
    /// own weights.
    pub const LOBE_FACTORS: Self = Self(1 << 36);
    /// As [`Self::LOBE_FACTORS`], of a material of a linked type that may leave a hit to the
    /// standard surface.
    pub const LINKED_LOBE_FACTORS: Self = Self(1 << 37);
    /// A material of a linked type that may leave a hit to the standard surface transmits by
    /// its own weight.
    pub const LINKED_TRANSMISSION_FACTORS: Self = Self(1 << 38);
    /// The environment's exact radiance is a draw ([`crate::EnvironmentData::DRAWN`]), which
    /// the accumulation reference takes by its paths' rays alone.
    pub const DRAWN_ENVIRONMENT: Self = Self(1 << 39);
    /// The scene holds a light surfaces cast no shadow from.
    pub const UNSHADOWED_LIGHTS: Self = Self(1 << 40);
    /// The scene holds a light whose emission a cone or focus shapes.
    pub const SHAPED_LIGHTS: Self = Self(1 << 41);
    /// A material's pixels may use the extended G-buffer targets.
    pub const EXTENDED: Self = Self(1 << 44);
    /// A medium's transmission or dispersion reads textures at the entry point.
    pub const MEDIUM_TEXTURES: Self = Self(1 << 45);
    /// A decal may write emission on a surface whose own material does not emit.
    pub const EMISSIVE_DECALS: Self = Self(1 << 46);
    /// A material binds a texture in its surface slots.
    pub const SURFACE_TEXTURES: Self = Self(1 << 47);
    /// The scene holds a strand entry that rays trace as triangle tubes.
    pub const STRAND_TUBES: Self = Self(1 << 48);
    /// A mounted mesh holds clusters of cards, whose hits shade by their records.
    pub const CARDS: Self = Self(1 << 49);
    /// A model has a pixel chain, whose copies' hits count their pixels.
    pub const PIXEL_CHAINS: Self = Self(1 << 50);
    /// A mounted mesh holds elements, whose copies trace and draw a shape placed per element.
    pub const ELEMENTS: Self = Self(1 << 51);
    /// A copy sits in the PTLAS's zone tree: one whose place a kernel writes, or one that may hold
    /// runs of pool instances, as some step of its model's chain has elements, or animated parts
    /// where the copy takes a pose, or the chain fades.
    pub const ZONES: Self = Self(1 << 52);
    /// A copy hides sections. The PTLAS kernels alone are made for it, by a constant of their own,
    /// so no other kernel's mask holds it.
    pub const SECTION_MASKS: Self = Self(1 << 53);
    /// A material's strands scatter light as hair.
    pub const HAIR: Self = Self(1 << 54);
    /// A material's normal map, or its coat's, holds directions of mesh space.
    pub const OBJECT_NORMALS: Self = Self(1 << 55);
    /// The scene holds a field of Gaussian splats.
    pub const SPLATS: Self = Self(1 << 56);
    /// A material's specular lobe or coat is anisotropic.
    pub const ANISOTROPY: Self = Self(1 << 57);
    /// A material's linked surface type may have its hits show other materials.
    pub const PICKS: Self = Self(1 << 58);
    /// Such a surface may show a material that emits.
    pub const PICKED_LIGHT: Self = Self(1 << 59);
    /// Such a surface may be of solid glass, which keeps how it bends light.
    pub const PICKING_GLASS: Self = Self(1 << 60);
    /// A material's texture slot or tangent frame reads uv set 1, or a material is of a linked
    /// surface type, which may read the set itself.
    pub const SECOND_UVS: Self = Self(1 << 61);
    /// The scene's medium data is [`LAYERED`](crate::MediumData::LAYERED).
    pub const MEDIUM_LAYER: Self = Self(1 << 62);
    /// A material with an interior has a [`MaterialGpu::priority`] other than 0.
    pub const PRIORITIES: Self = Self(1 << 63);
    /// What a mesh keeps from the material it was built with, whatever the record holds now:
    /// once a record has shown one of these, the table keeps it.
    const BUILT: Self = Self(Self::LAYERS.0 | Self::COVERAGE.0);

    /// The ids of `scene_may.slang`'s `path_may2` and `path_may3`.
    pub const SURFACE_MAY_IDS: [u32; 2] = [111, 115];

    /// The values of `scene_may.slang`'s `path_may2`, in the low word, and `path_may3` for a
    /// scene that may hold these: each of their bits clear only where the feature is ruled out,
    /// and every bit they do not define set.
    pub fn surface_may(self) -> u64 {
        let mut ruled_out = self.rules_out(&[
            (Self::VERTEX_COLORS, 1 << 0),
            (Self::TILED_TEXTURES, 1 << 1),
            (Self::STREAMED_TEXTURES, 1 << 2),
            (Self::DECALS, 1 << 3),
            (Self::MORE_TEXTURES, 1 << 4),
            (Self::PRODUCERS, 1 << 5),
            (Self::STRANDS, 1 << 6),
            (Self::SKINNING, 1 << 7),
            (Self::COATED_EMITTERS, 1 << 8),
            (Self::THIN_DIELECTRICS, 1 << 9),
            (Self::NEURAL_TEXTURES, 1 << 10),
            (Self::LINKED_SURFACES, 1 << 11),
            (Self::SPLATS, 1 << 13),
            (Self::PICKS, 1 << 14),
            (Self::PICKED_LIGHT, 1 << 15),
            (Self::PICKING_GLASS, 1 << 16),
            (Self::UNSHADOWED_LIGHTS, 1 << 17),
            (Self::SHAPED_LIGHTS, 1 << 18),
            (Self::DOMES, 1 << 20),
            (Self::POINTS, 1 << 21),
            (Self::EXTENDED, 1 << 22),
            (Self::MEDIUM_TEXTURES, 1 << 23),
            (Self::OBJECT_NORMALS, 1 << 24),
            (Self::SURFACE_TEXTURES, 1 << 25),
            (Self::STRAND_TUBES, 1 << 26),
            (Self::CARDS, 1 << 27),
            (Self::PIXEL_CHAINS, 1 << 28),
            (Self::ELEMENTS, 1 << 29),
            (Self::ZONES, 1 << 30),
            (Self::SECOND_UVS, u64::from(MAY3_SECOND_UVS) << 32),
            (Self::MEDIUM_LAYER, u64::from(MAY3_MEDIUM_LAYER) << 32),
            (Self::PRIORITIES, u64::from(MAY3_PRIORITIES) << 32),
        ]);
        // Manifold walks take a directional, sphere, point or rect light through the surfaces of
        // the interiors' solid glass.
        let lights = self.contains(Self::DIRECTIONAL_LIGHTS) || self.contains(Self::LOCAL_LIGHTS);
        if !(self.contains(Self::INTERIORS) && lights) {
            ruled_out |= 1 << 19;
        }
        // Only a strand shows its material as hair.
        if !(self.contains(Self::HAIR) && self.contains(Self::STRANDS)) {
            ruled_out |= 1 << 12;
        }
        !ruled_out
    }

    /// The bits of [`stage_may`] for a scene that may hold these, as [`Self::surface_may`]'s.
    pub fn stage_may(self) -> u32 {
        let bits = [
            (Self::EMISSION_FACTORS, stage_may::MAY_EMISSION_FACTORS),
            (
                Self::LINKED_EMISSION_FACTORS,
                stage_may::MAY_LINKED_EMISSION_FACTORS,
            ),
            (Self::LOBE_FACTORS, stage_may::MAY_LOBE_FACTORS),
            (
                Self::LINKED_LOBE_FACTORS,
                stage_may::MAY_LINKED_LOBE_FACTORS,
            ),
            (
                Self::LINKED_TRANSMISSION_FACTORS,
                stage_may::MAY_LINKED_TRANSMISSION_FACTORS,
            ),
            (Self::EMISSIVE_DECALS, stage_may::MAY_EMISSIVE_DECALS),
        ];
        !(self.rules_out(&bits.map(|(feature, bit)| (feature, bit.into()))) as u32)
    }

    /// The bits of `bits` whose features these don't hold.
    fn rules_out(self, bits: &[(Self, u64)]) -> u64 {
        bits.iter()
            .filter(|&&(feature, _)| !self.contains(feature))
            .fold(0, |out, &(_, bit)| out | bit)
    }

    /// [`SURFACE_MAY`]'s bytes for scenes that may hold anything but `self`.
    pub(crate) fn ruled_out(self) -> [u8; 8] {
        Self(!self.0).surface_may().to_le_bytes()
    }

    /// Whether every feature of `other` is in `self`.
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// What record `m`, as the material table stores it, may show: the lobes of its record and
    /// of its linked surface type (`MaterialGpu::lobes`), and what its flags and its own medium
    /// decide, with the linked types' `declares` by id from 1. `picked` is what the materials its
    /// surface may pick bring.
    pub(crate) fn of_material(m: &MaterialGpu, declares: &[u32], picked: Shown) -> Self {
        use crate::material::material_lobes as l;
        let lobe = |lobe: u32| m.lobes & lobe != 0;
        let thin = m.flags & f::THIN_WALLED != 0;
        let scatters =
            m.transmission_depth > 0.0 && m.transmission_scatter.iter().any(|&c| c > 0.0);
        let bounds = m.flags & (f::DIELECTRIC | f::THIN_WALLED) == f::DIELECTRIC;
        let walks = !thin && (lobe(l::SUBSURFACE) || (lobe(l::TRANSMISSION) && scatters));
        let disperses =
            m.transmission_dispersion_scale > 0.0 && m.transmission_dispersion_abbe_number > 0.0;
        // What the standard surface shows of it, and whether a linked type shades it.
        let own = crate::material::shown_lobes(m, declares, picked.lobes);
        let linked = crate::material::linked_type(declares, m.surface);
        let factors = own & l::RICH != 0;
        let emits = own & l::EMISSION != 0;
        // Light sampling reads the record's emission, and that of the materials its surface may
        // pick, whatever a linked surface makes of it. The coat and fuzz belong to the same side
        // as the sample.
        let picks = m.flags & f::PICKS != 0;
        let picked_light = picks && m.picked_light > 0.0;
        let emissive = lobe(l::EMISSION) || m.flags & f::EMISSIVE != 0 || picked_light;
        // A linked type that declares a coat may make it anisotropic.
        let declared = crate::material::declared_lobes(declares, m.surface);
        let anisotropic = lobe(l::ANISOTROPY)
            || declared & l::COAT != 0
            || own & l::COAT != 0 && (m.coat_anisotropy > 0.0 || picked.anisotropic_coat);
        let mut out = Self::NONE;
        for (on, bit) in [
            (walks, Self::WALKING),
            (bounds, Self::INTERIORS),
            (bounds && m.priority != 0, Self::PRIORITIES),
            (bounds && scatters, Self::SCATTERING_INTERIORS),
            (disperses, Self::DISPERSIVE),
            (lobe(l::COAT), Self::COAT),
            (lobe(l::FUZZ), Self::FUZZ),
            (lobe(l::THIN_FILM), Self::THIN_FILM),
            (anisotropic, Self::ANISOTROPY),
            (lobe(l::SUBSURFACE), Self::SUBSURFACE),
            (m.flags & (f::DIELECTRIC | f::PRESENCE) != 0, Self::LAYERS),
            (
                m.flags & (f::ALPHA_TESTED | f::PRESENCE) != 0
                    || m.flags & (f::DIELECTRIC | f::THIN_WALLED) == f::DIELECTRIC | f::THIN_WALLED,
                Self::COVERAGE,
            ),
            (emissive, Self::EMISSIVE),
            (emissive && lobe(l::COAT | l::FUZZ), Self::COATED_EMITTERS),
            (
                m.flags & f::VERTEX != 0 || m.surface != 0,
                Self::VERTEX_COLORS,
            ),
            (
                m.samplers.iter().any(|s| s.modes & UV_SET != 0)
                    || m.tangent_set == 1
                    || m.coat_tangent_set == 1
                    || m.surface != 0,
                Self::SECOND_UVS,
            ),
            (m.flags & f::MORE_TEXTURES != 0, Self::MORE_TEXTURES),
            (
                m.textures.iter().any(|&t| t != orr_gpu::TextureIndex::NONE),
                Self::SURFACE_TEXTURES,
            ),
            (m.flags & f::MEDIUM_TEXTURED != 0, Self::MEDIUM_TEXTURES),
            (
                m.samplers.iter().any(|s| s.modes & TILED != 0),
                Self::TILED_TEXTURES,
            ),
            (m.flags & f::CASTER != 0, Self::CASTING),
            (
                m.flags & (f::DIELECTRIC | f::THIN_WALLED) == f::DIELECTRIC | f::THIN_WALLED,
                Self::THIN_DIELECTRICS,
            ),
            (m.surface != 0, Self::LINKED_SURFACES),
            (picks, Self::PICKS),
            (picked_light, Self::PICKED_LIGHT),
            (picks && bounds, Self::PICKING_GLASS),
            (m.flags & f::HAIR != 0, Self::HAIR),
            (
                m.flags & (f::OBJECT_NORMAL | f::OBJECT_COAT_NORMAL) != 0,
                Self::OBJECT_NORMALS,
            ),
            (
                crate::material::needs_extended(m, declares, picked.lobes),
                Self::EXTENDED,
            ),
            (emits && !linked, Self::EMISSION_FACTORS),
            (emits && linked, Self::LINKED_EMISSION_FACTORS),
            (factors && !linked, Self::LOBE_FACTORS),
            (factors && linked, Self::LINKED_LOBE_FACTORS),
            (
                own & l::TRANSMISSION != 0 && linked,
                Self::LINKED_TRANSMISSION_FACTORS,
            ),
        ] {
            if on {
                out |= bit;
            }
        }
        out
    }
}

impl BitOr for SceneFeatures {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOrAssign for SceneFeatures {
    fn bitor_assign(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

/// The features of each record of the material table, and how many records hold each.
pub(crate) struct MaterialFeatures {
    held: HashMap<u32, u64>,
    counts: [u32; 64],
    /// The [`SceneFeatures::BUILT`] features any record has held, and
    /// [`SceneFeatures::THIN_DIELECTRICS`] once a record that was a dielectric has been
    /// rewritten as one that is none.
    built: u64,
}

impl Default for MaterialFeatures {
    fn default() -> Self {
        Self {
            held: HashMap::new(),
            counts: [0; 64],
            built: 0,
        }
    }
}

impl MaterialFeatures {
    /// Records that material `id` now holds `features`.
    pub(crate) fn set(&mut self, id: u32, features: SceneFeatures) {
        let was = self.replace(id, features);
        self.built |= features.0 & SceneFeatures::BUILT.0;
        // A mesh built as glass keeps the dielectric class under the new record.
        let glass = SceneFeatures::INTERIORS.0 | SceneFeatures::THIN_DIELECTRICS.0;
        if was & glass != 0 && features.0 & glass == 0 {
            self.built |= SceneFeatures::THIN_DIELECTRICS.0;
        }
    }

    /// Records that material `id` is freed: its record stays as it is until a new material
    /// overwrites it.
    pub(crate) fn free(&mut self, id: u32) {
        self.replace(id, SceneFeatures::NONE);
    }

    /// Counts `features` for `id` in place of what it held, which it returns.
    fn replace(&mut self, id: u32, features: SceneFeatures) -> u64 {
        let was = if features.0 == 0 {
            self.held.remove(&id)
        } else {
            self.held.insert(id, features.0)
        }
        .unwrap_or(0);
        for (bit, count) in self.counts.iter_mut().enumerate() {
            let mask = 1 << bit;
            *count = *count + u32::from(features.0 & mask != 0) - u32::from(was & mask != 0);
        }
        was
    }

    /// Whether material `id`'s record bounds an interior: a dielectric that is not thin-walled.
    pub(crate) fn bounds_interior(&self, id: u32) -> bool {
        self.held
            .get(&id)
            .is_some_and(|&f| f & SceneFeatures::INTERIORS.0 != 0)
    }

    /// The features any record holds.
    pub(crate) fn any(&self) -> SceneFeatures {
        let mut out = 0;
        for (bit, &count) in self.counts.iter().enumerate() {
            if count > 0 {
                out |= 1 << bit;
            }
        }
        SceneFeatures((out & !SceneFeatures::CASTING.0) | self.built)
    }

    pub(crate) fn emits(&self, id: u32) -> bool {
        self.held
            .get(&id)
            .is_some_and(|&f| f & SceneFeatures::EMISSIVE.0 != 0)
    }

    /// Whether any record has the caster flag.
    pub(crate) fn casts(&self) -> bool {
        self.counts[SceneFeatures::CASTING.0.trailing_zeros() as usize] > 0
    }

    /// Whether material `id`'s record has the caster flag.
    pub(crate) fn casting(&self, id: u32) -> bool {
        self.held
            .get(&id)
            .is_some_and(|&f| f & SceneFeatures::CASTING.0 != 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A feature stays while any record holds it, a rewritten or freed record gives its own
    /// back, and what a mesh was built with stays for good.
    #[test]
    fn the_table_holds_what_its_records_hold_and_keeps_what_meshes_were_built_with() {
        let mut t = MaterialFeatures::default();
        let (coat, layers) = (SceneFeatures::COAT, SceneFeatures::LAYERS);
        t.set(3, coat | SceneFeatures::WALKING);
        t.set(7, coat | layers);
        assert_eq!(t.any(), coat | SceneFeatures::WALKING | layers);
        t.set(3, SceneFeatures::NONE);
        assert_eq!(t.any(), coat | layers);
        t.set(7, SceneFeatures::DISPERSIVE);
        assert_eq!(t.any(), SceneFeatures::DISPERSIVE | layers);
        t.set(7, SceneFeatures::NONE);
        assert_eq!(t.any(), layers);
    }

    fn record(edit: impl FnOnce(&mut MaterialGpu)) -> SceneFeatures {
        let mut m: MaterialGpu = bytemuck::Zeroable::zeroed();
        edit(&mut m);
        m.lobes = crate::material::record_lobes(&m, &[0], 0);
        SceneFeatures::of_material(&m, &[0], Shown::default())
    }

    /// Each surface feature a record decides is set by the flag or sampler mode the shaders
    /// test for it, and by nothing a plain record holds.
    #[test]
    fn a_record_shows_the_surface_features_its_flags_and_samplers_name() {
        assert_eq!(record(|_| {}), SceneFeatures::NONE);
        let vertex = record(|m| m.flags = f::VERTEX);
        assert_eq!(vertex, SceneFeatures::VERTEX_COLORS);
        let textured = record(|m| m.textures[3] = orr_gpu::TextureIndex(1));
        assert_eq!(textured, SceneFeatures::SURFACE_TEXTURES);
        for flag in [f::OBJECT_NORMAL, f::OBJECT_COAT_NORMAL] {
            assert_eq!(record(|m| m.flags = flag), SceneFeatures::OBJECT_NORMALS);
        }
        let tiled = record(|m| m.samplers[3].modes = TILED);
        assert_eq!(tiled, SceneFeatures::TILED_TEXTURES);
        let second = record(|m| m.samplers[3].modes = UV_SET);
        assert_eq!(second, SceneFeatures::SECOND_UVS);
        for frame in [
            record(|m| m.tangent_set = 1),
            record(|m| m.coat_tangent_set = 1),
        ] {
            assert_eq!(frame, SceneFeatures::SECOND_UVS);
        }
        let thin = record(|m| m.flags = f::DIELECTRIC | f::THIN_WALLED);
        assert!(thin.contains(SceneFeatures::THIN_DIELECTRICS));
        assert!(!thin.contains(SceneFeatures::INTERIORS));
        let solid = record(|m| m.flags = f::DIELECTRIC);
        assert!(!solid.contains(SceneFeatures::THIN_DIELECTRICS));
        // A priority tells solids apart, which a thin wall is none of.
        assert!(!solid.contains(SceneFeatures::PRIORITIES));
        let ranked = |flags| {
            record(|m| {
                m.flags = flags;
                m.priority = -1;
            })
        };
        assert!(ranked(f::DIELECTRIC).contains(SceneFeatures::PRIORITIES));
        assert!(!ranked(f::DIELECTRIC | f::THIN_WALLED).contains(SceneFeatures::PRIORITIES));
        // Which surface a record's weights are shaded by, and of what kind.
        let shading = |r: SceneFeatures| {
            let kinds = SceneFeatures::LINKED_SURFACES
                | SceneFeatures::EMISSION_FACTORS
                | SceneFeatures::LINKED_EMISSION_FACTORS
                | SceneFeatures::LOBE_FACTORS
                | SceneFeatures::LINKED_LOBE_FACTORS
                | SceneFeatures::LINKED_TRANSMISSION_FACTORS;
            SceneFeatures(r.0 & kinds.0)
        };
        // An emission factor is the standard surface's emitter, and on a record of a linked type
        // that may leave a hit to it, its type's.
        let emits = record(|m| m.emission_luminance = 2.0);
        assert_eq!(shading(emits), SceneFeatures::EMISSION_FACTORS);
        assert!(emits.contains(SceneFeatures::EMISSIVE));
        let linked = record(|m| {
            m.emission_luminance = 2.0;
            m.surface = 1;
        });
        assert_eq!(
            shading(linked),
            SceneFeatures::LINKED_SURFACES | SceneFeatures::LINKED_EMISSION_FACTORS
        );
        // So is a coat, fuzz, thin film or subsurface the record's weights give it.
        let coated = record(|m| m.coat_weight = 1.0);
        assert_eq!(shading(coated), SceneFeatures::LOBE_FACTORS);
        let skin = record(|m| {
            m.subsurface_weight = 1.0;
            m.surface = 1;
        });
        assert_eq!(
            shading(skin),
            SceneFeatures::LINKED_SURFACES | SceneFeatures::LINKED_LOBE_FACTORS
        );
        // An id nothing links is the standard surface's.
        let unlinked = record(|m| {
            m.subsurface_weight = 1.0;
            m.surface = 2;
        });
        assert_eq!(
            shading(unlinked),
            SceneFeatures::LINKED_SURFACES | SceneFeatures::LOBE_FACTORS
        );
        // A linked record's transmission shows where its type leaves hits to the standard
        // surface, which may be dielectrics.
        let glass = record(|m| {
            m.transmission_weight = 1.0;
            m.surface = 1;
        });
        assert_eq!(
            shading(glass),
            SceneFeatures::LINKED_SURFACES | SceneFeatures::LINKED_TRANSMISSION_FACTORS
        );
    }

    /// An emitter's light passes a coat or fuzz only where its own record has one.
    /// Geometry built as glass shows a material that bounds no interior once its
    /// record is rewritten as something else; a freed record changes nothing it showed.
    #[test]
    fn the_table_finds_coated_emitters_and_glass_that_stopped_bounding_an_interior() {
        let coated = record(|m| m.coat_weight = 1.0);
        let emits = record(|m| m.emission_luminance = 1.0);
        let fuzzy_light = record(|m| {
            m.fuzz_weight = 1.0;
            m.emission_luminance = 1.0;
        });
        let (emitters, thin) = (
            SceneFeatures::COATED_EMITTERS,
            SceneFeatures::THIN_DIELECTRICS,
        );
        let mut t = MaterialFeatures::default();
        t.set(1, coated);
        assert!(!t.any().contains(emitters));
        t.set(2, emits);
        assert!(!t.any().contains(emitters));
        t.free(1);
        assert!(!t.any().contains(emitters));
        t.set(1, fuzzy_light);
        assert!(t.any().contains(emitters));
        t.set(1, coated);
        assert!(!t.any().contains(emitters));
        // A linked type's own coat passes its emitters' light; a record's coat does not where
        // its type shades every hit itself.
        let emitter_of = |declares: u32, coat_weight: f32| {
            let mut m: MaterialGpu = bytemuck::Zeroable::zeroed();
            m.surface = 1;
            m.emission_luminance = 1.0;
            m.coat_weight = coat_weight;
            m.flags = f::EMISSIVE;
            m.lobes = crate::material::record_lobes(&m, &[declares], 0);
            SceneFeatures::of_material(&m, &[declares], Shown::default())
        };
        use orr_shaders::surface_declares as d;
        let mut t = MaterialFeatures::default();
        t.set(
            1,
            emitter_of(d::SURFACE | d::ALWAYS_SHADES | d::EMISSION, 1.0),
        );
        assert!(!t.any().contains(emitters));
        t.set(1, emitter_of(d::COAT, 0.0));
        assert!(t.any().contains(emitters));
        t.set(1, emitter_of(d::SURFACE | d::ALWAYS_SHADES | d::COAT, 0.0));
        assert!(t.any().contains(emitters));

        let solid = record(|m| m.flags = f::DIELECTRIC);
        let mut t = MaterialFeatures::default();
        t.set(5, solid);
        t.free(5);
        t.set(5, solid);
        assert!(!t.any().contains(thin));
        t.set(5, record(|m| m.flags = f::DIELECTRIC | f::THIN_WALLED));
        assert!(t.any().contains(thin));
        t.set(5, solid);
        assert!(!t.any().contains(thin));
        t.set(5, coated);
        assert!(t.any().contains(thin));
        t.free(5);
        assert!(t.any().contains(thin));
    }
}
