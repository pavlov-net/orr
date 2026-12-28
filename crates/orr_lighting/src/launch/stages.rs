//! The pipeline of the path tracer: its stage table for what its paths may meet, each stage
//! folded with that and measured by what it hands the driver, its hit groups, and its creation.

use std::collections::HashMap;
use std::ffi::CString;
use std::sync::Arc;
use std::time::Instant;

use orr_gpu::{
    Call, CompileThreads, Device, HitGroup, RayPipeline, RayPipelineDesc, RayPipelineFlags,
    RaygenRecord, Reach, ShaderRecord, ShaderStage, SpecData, SpecEntry, handed_instructions,
};
use orr_scene::{HitGroups, Loading, SceneFeatures, Urgency};
use orr_shaders::{Variant, surface_declares};

use crate::mask_sets::{Members, driver_cost};
use crate::shaders::path::common::{
    PATH_SOURCE_BACKGROUND, PATH_SOURCE_FROXEL, PATH_SOURCE_PHOTON, PATH_SOURCE_UPDATE,
    PATH_SOURCE_VIEW,
};
use crate::shaders::path::{every, hair, layer, plain, rich, walk};
use crate::specialize::{
    MAY_ALL, MAY_BACKGROUND, MAY_CAUSTICS, MAY_DEBUG, MAY_DISPERSION, MAY_EMISSIVE, MAY_EMITTER,
    MAY_FROXELS, MAY_GO_ON, MAY_INTERIORS, MAY_LAYERS, MAY_LOBES, MAY_LOCAL_LIGHTS, MAY_MEDIUM,
    MAY_PARTICLES, MAY_PHOTON, MAY_PROXIES, MAY_REFERENCE, MAY_SCATTERING, MAY_SOURCES, MAY_UPDATE,
    MAY_VIEW, MAY_WALK, may_manifolds, scene_bit, splits_bounce, splits_first,
};
use crate::{Error, KernelSet};

/// What a stage does in the pipeline.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    /// The raygen of a path source, which starts its paths.
    Raygen,
    /// A miss shader: of a path ray that leaves the scene, or of a shadow ray that nothing
    /// blocks.
    Miss,
    /// A closest-hit shader or the first vertex's callable, which run a whole vertex.
    Hit,
    /// An any-hit shader of a candidate that is not opaque.
    AnyHit,
    /// The callable of a path's vertex in an interior's medium: at a scatter, or where a walk
    /// stopped at its cap leaves the interior.
    Medium,
    /// The callable of the vertex where an interior's real-time walk meets its surface.
    Meets,
    /// The callable of the vertex where a subsurface walk leaves.
    Exit,
    /// The callable that weighs a coated emitter's light by what its coat and fuzz pass.
    View,
    /// The stage of manifold walks, which the raygens invoke as a miss and which traces their
    /// rays.
    ManifoldWalk,
    /// The callable of a manifold walk's step at a surface.
    ManifoldFace,
    /// The callable of a manifold walk's step at the chain's end.
    ManifoldEnd,
    /// The closest-hit of a manifold walk's face ray on solid glass, which the face ray's hit
    /// object runs from its run's record of the shadow ray type: the surface's resolve and the
    /// call of the step at it.
    FaceHit,
    /// The callable that takes what a path's ray meets on its way to its hit: particles, the
    /// proxies of sphere and rect lights, and the march of the linked medium's in-scatter.
    Front,
    /// The any-hit that marks a path ray's payload where it met a particle or a light's proxy.
    FrontAnyHit,
    /// The intersection shader of a light's proxy under a path ray.
    LightBox,
    /// A point's intersection shaders, which test its sphere.
    PointBox,
    /// A point's any-hit under a shadow ray.
    PointAnyHit,
    /// A Gaussian splat's intersection shader, which draws whether the ray stops at it.
    SplatBox,
    /// The closest-hit of a path ray that stopped at a Gaussian splat.
    SplatHit,
    /// A medium proxy's intersection shader under a shadow ray.
    ProxyBox,
    /// A medium proxy's any-hit under a shadow ray.
    ProxyAnyHit,
    /// The callable of the marches of the medium proxies with a volume that a shadow ray passed.
    ProxyMarch,
    /// The raygen of the frame's caustic photons.
    PhotonRaygen,
    /// The callable that starts a caustic photon from a caster.
    PhotonStart,
    /// The callable of a caustic photon's deposit.
    Deposit,
    /// The callable of the caustic photons' gather from the scene's grid at a path's vertex.
    Gather,
    /// The callable of the caustic photons' gather from a reference view's map at a path's
    /// vertex.
    MapGather,
    /// The callable that weighs a dispersive layer's companion wavelengths.
    Disperse,
    /// The callable of the linked environment's exact radiance, which the reference reads.
    Sky,
}

/// The geometry a hit group's shaders run on, which their stages are made for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Geometry {
    /// Copies' clusters, cooked or skinned.
    Copies,
    /// Producer entries' clusters, not strands.
    Producers,
    /// Either of those.
    Triangles,
    /// Strand entries' segments, linear swept spheres.
    Strands,
}

impl Geometry {
    fn label(self) -> &'static str {
        match self {
            Self::Copies => ".copies",
            Self::Producers => ".producers",
            Self::Triangles => ".triangles",
            Self::Strands => ".strands",
        }
    }

    /// The `path_may2` bits its stages are made without. Every one of them keeps the hair bit: a
    /// path's ray may come from a strand of hair, whatever it meets.
    fn without(self) -> u128 {
        let producers = scene_bit(SceneFeatures::PRODUCERS);
        let strands = scene_bit(SceneFeatures::STRANDS) & !scene_bit(SceneFeatures::HAIR);
        match self {
            Self::Copies => producers | strands,
            Self::Producers | Self::Triangles => strands,
            Self::Strands => 0,
        }
    }
}

/// The kernel a stage comes from: the one whose BSDF has the plain lobes alone, the one
/// with a coat, a fuzz, a thin film and a thin wall's transmission too, that one with the
/// subsurface lobe and its walks, which takes its place where the scene's surfaces may walk, the
/// dielectric class's, whose BSDF transmits and whose vertex crosses interiors, the one of the
/// hair BSDF, or the one with every lobe, whose stages shade a surface of any material.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kernel {
    Plain,
    Rich,
    Walk,
    Layer,
    Hair,
    Every,
}

impl Kernel {
    fn own(self) -> &'static orr_shaders::ShaderModule {
        match self {
            Self::Plain => &plain::MODULE,
            Self::Rich => &rich::MODULE,
            Self::Walk => &walk::MODULE,
            Self::Layer => &layer::MODULE,
            Self::Hair => &hair::MODULE,
            Self::Every => &every::MODULE,
        }
    }
}

/// A stage of the table: its entry in its kernel, its role, and the constants it is made
/// with: what it may meet (`path_may` in the low word, `path_may2` and `stage_may` in the next two)
/// and the linked surface id its shader is made for.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Spec {
    kernel: Kernel,
    entry: &'static str,
    role: Role,
    /// The geometry of the hit group the stage serves; none for a stage no group holds.
    geometry: Option<Geometry>,
    may: u128,
    hit_surface: u32,
}

impl Spec {
    /// The name a driver's tools show the stage by: its entry, the geometry it is made for, the
    /// linked surface id it is made for and whether it shades emitters, so a trace tells stages
    /// of one entry apart.
    fn label(&self) -> CString {
        let surface = match (self.geometry, self.hit_surface) {
            (None, _) => String::new(),
            (Some(_), u32::MAX) => ".any".into(),
            (Some(_), id) => format!(".surface{id}"),
        };
        let geometry = self.geometry.map_or("", Geometry::label);
        let emitter = if self.geometry.is_some() && self.may & MAY_EMITTER != 0 {
            ".emitter"
        } else {
            ""
        };
        let rich = match self.kernel {
            Kernel::Plain => "",
            Kernel::Rich => ".rich",
            Kernel::Walk => ".walk",
            Kernel::Layer => ".layer",
            Kernel::Hair => ".hair",
            Kernel::Every => ".every",
        };
        let ends = if self.may & MAY_GO_ON == 0 {
            ".ends"
        } else {
            ""
        };
        CString::new(format!(
            "{}{geometry}{surface}{rich}{emitter}{ends}",
            self.entry
        ))
        .expect("no nul in a label")
    }

    /// Whether the stage is made for a linked surface type, or for any of them.
    fn linked(&self, surfaces: u32) -> bool {
        surfaces != 0 && self.hit_surface != 0 && self.geometry.is_some()
    }

    fn constants(&self) -> ([u8; 32], &'static [SpecEntry]) {
        let (may, may2) = (self.may as u32, (self.may >> 32) as u32);
        macro_rules! spec {
            ($kernel:ident) => {{
                let s = $kernel::Spec {
                    path_may: may,
                    path_may2: may2,
                    hit_surface: self.hit_surface,
                    ..$kernel::Spec::default()
                };
                (s.bytes(), $kernel::Spec::ENTRIES)
            }};
        }
        match self.kernel {
            Kernel::Plain => spec!(plain),
            Kernel::Rich => spec!(rich),
            Kernel::Walk => spec!(walk),
            Kernel::Layer => spec!(layer),
            Kernel::Hair => spec!(hair),
            Kernel::Every => spec!(every),
        }
    }
}

/// The stages of a pipeline, each once, with its hit groups and what the scene's hit records
/// name of them.
struct Table {
    specs: Vec<Spec>,
    /// The raygen stage of each source by its id, where the pipeline runs the source.
    raygens: [Option<u32>; 5],
    /// The raygen stages of the first vertices of a view's paths and of its update paths, by their
    /// source, where a launch of their own runs them.
    firsts: [Option<u32>; 5],
    /// Those of a view's paths' bounces, where launches of their own run them.
    bounce: Option<Bounce<u32>>,
    /// The closest-hit stages that run in place of the records' where a launch only finds which
    /// paths go on past the world cache.
    ends: Vec<Call>,
    /// The miss stages: of a path's ray, of its shadow ray and, where the paths may walk a
    /// manifold walk, the walks' stage.
    misses: Vec<u32>,
    /// The callable of a path's first vertex, where the pipeline runs paths of a view, and where
    /// it may show a debug view, the one of a debug view of the first vertex alone.
    first: Option<u32>,
    first_view: Option<u32>,
    /// The callable of a path's first vertex on a strand of hair, where the scene may have one.
    first_hair: Option<u32>,
    /// The callable that starts a path in the interiors around the eye, where the paths may lie
    /// in one.
    eye_interior: Option<u32>,
    /// The callable of a path's vertex at a scatter in an interior's medium, where one may scatter.
    medium: Option<u32>,
    /// The callable of the vertex where a subsurface walk leaves, where surfaces may walk.
    walk_exit: Option<u32>,
    /// The callable that weighs a coated emitter's light by its coat and fuzz, where an emitter
    /// may have one.
    emitter_view: Option<u32>,
    /// The callables of a manifold walk's steps, where a directional light may reach the paths
    /// through the surfaces of solid glass: at a surface, from the layer kernel, whose BSDF holds
    /// transmission, and at the chain's end.
    manifold_face: Option<u32>,
    manifold_end: Option<u32>,
    /// The callable that takes what a path's ray meets on its way to its hit, where the paths may
    /// meet particles, sphere and rect lights or a linked medium.
    front: Option<u32>,
    /// The callable that marches the medium proxies with a volume a shadow ray passed, where the
    /// scene may hold medium proxies.
    proxy_march: Option<u32>,
    /// The callable that starts a thin lens's path in the interiors at the lens's point, where the
    /// view traces its camera rays through one and the paths may lie in an interior.
    eye_lens: Option<u32>,
    /// The callable of the caustic photons' gather, where paths of a view may gather them, and
    /// those of a photon's start and of its deposit, where the pipeline runs photons.
    gather: Option<u32>,
    photon_start: Option<u32>,
    deposit: Option<u32>,
    /// The callable of the reference map's gather, where paths of a view may gather one.
    map_gather: Option<u32>,
    /// The callable that weighs a dispersive layer's companion wavelengths, where the paths may
    /// meet a layer and split by wavelength.
    disperse: Option<u32>,
    /// The callable of the vertex where an interior's real-time walk meets its surface, where an
    /// interior's medium may scatter.
    walk_meets: Option<u32>,
    /// The callable of the linked environment's exact radiance, where the paths may be the
    /// reference's.
    sky: Option<u32>,
    hit_groups: Vec<HitGroup>,
    groups: HitGroups,
}

/// What each launch over a bounce of a view's paths has, in the order they run.
#[derive(Clone, Copy)]
pub(super) struct Bounce<T> {
    /// The one that traces the paths' shadow jobs and rays.
    pub(super) rays: T,
    /// The one that ends the paths that go no further and lists the others.
    pub(super) ends: T,
    /// The one that runs the vertices of those it lists.
    pub(super) vertices: T,
}

/// What the launches of a raygen run, as a [`Reach`].
struct Launched {
    traces: bool,
    calls: Vec<Call>,
}

/// `stages`, each run by its own records.
fn calls<const N: usize>(stages: [Option<u32>; N]) -> Vec<Call> {
    stages.into_iter().flatten().map(Call::new).collect()
}

impl Table {
    /// What the launch of the first vertices of `source`'s paths runs.
    fn first_launch(&self, source: u32) -> Launched {
        // An update path may start in the interiors around its surface, and at a scatter in the
        // medium around the eye.
        let update = |stage: Option<u32>| stage.filter(|_| source == PATH_SOURCE_UPDATE);
        Launched {
            traces: false,
            calls: calls([
                self.first,
                self.first_hair,
                update(self.eye_interior),
                update(self.medium),
                self.gather,
                self.emitter_view,
            ]),
        }
    }

    /// What each launch over a bounce of a view's paths runs.
    fn bounce_launches(&self) -> Bounce<Launched> {
        let mut ends = calls([Some(self.misses[0])]);
        ends.extend(&self.ends);
        let mut vertices = calls([self.gather, self.emitter_view]);
        vertices.extend(self.ends.iter().map(|c| Call::new(c.stage)));
        Bounce {
            rays: Launched {
                traces: true,
                calls: calls([self.front, self.proxy_march]),
            },
            ends: Launched {
                traces: false,
                calls: ends,
            },
            vertices: Launched {
                traces: false,
                calls: vertices,
            },
        }
    }

    /// What the launch that takes `source`'s paths on to their ends runs of the pipeline's
    /// `stages`, where launches of their own run the first vertices of paths that may meet `may`.
    fn loop_launch(&self, source: u32, may: u128, stages: &[ShaderStage<'_>]) -> Launched {
        // It runs the first vertex of a view's path behind its pixel's layers (`runs_first`), and
        // runs one again whose shadow job bent (`BENT_FIRST`).
        let first = match source {
            PATH_SOURCE_VIEW => may & (MAY_LAYERS | may_manifolds()) != 0,
            PATH_SOURCE_UPDATE => may & may_manifolds() != 0,
            _ => false,
        };
        let runs = |s: &u32| {
            stages[*s as usize].entry.stage.called()
                && self.specs[*s as usize].may & MAY_GO_ON != 0
                && (first || ![self.first, self.first_hair].contains(&Some(*s)))
        };
        Launched {
            traces: true,
            calls: (0..stages.len() as u32)
                .filter(runs)
                .map(Call::new)
                .collect(),
        }
    }

    /// The stage of each callable record, by the index shaders call it by (`CALL_*`).
    fn callables(&self) -> [Option<u32>; 19] {
        [
            self.first,
            self.first_view,
            self.eye_interior,
            self.medium,
            self.walk_exit,
            self.emitter_view,
            self.manifold_face,
            self.front,
            self.proxy_march,
            self.eye_lens,
            self.gather,
            self.photon_start,
            self.deposit,
            self.map_gather,
            self.disperse,
            self.walk_meets,
            self.sky,
            self.manifold_end,
            self.first_hair,
        ]
    }

    /// The index of the stage `spec`.
    fn stage(specs: &mut Vec<Spec>, spec: Spec) -> u32 {
        let at = specs.iter().position(|s| *s == spec);
        at.unwrap_or_else(|| {
            specs.push(spec);
            specs.len() - 1
        }) as u32
    }

    /// The table of a pipeline whose paths may meet `may`, with the linked surface types of
    /// `kernels`.
    fn new(may: u128, kernels: &KernelSet) -> Self {
        let may = may | MAY_GO_ON;
        let surfaces = kernels.surfaces;
        // A triangle of two surface ids is shaded by the groups that serve any id, which only
        // a type that declares its other side can stand on.
        let two_sided = kernels
            .surface_declares
            .iter()
            .any(|d| d & surface_declares::OTHER_SIDE != 0);
        let mut specs = Vec::new();
        let mut groups = HitGroups {
            surfaces,
            ..HitGroups::default()
        };
        // The pipeline that may meet everything stands in while a scene's own compiles, and runs a
        // view that specializes nothing: each pin's group shades its surfaces with the stage that
        // serves any id, so the table holds one per kind and not one per linked type. A scene's
        // own mask is never all of it.
        let general = may == MAY_ALL && surfaces != 0;
        // Whether it runs paths of a view (its own, its background layer's or its update paths),
        // whose stages a pipeline that runs caustic photons alone holds none of.
        let viewed = may & (MAY_VIEW | MAY_BACKGROUND | MAY_UPDATE) != 0;
        let photons = may & MAY_PHOTON != 0;
        let emits = may & MAY_EMISSIVE != 0;
        let splats = may & scene_bit(SceneFeatures::SPLATS) != 0;
        // The stages made for surfaces that may emit are the only ones with `MAY_EMITTER`: among them
        // those that start on the G-buffer, which splats' light is in too.
        let first_emitter = if emits || splats { MAY_EMITTER } else { 0 };
        let may = may & !MAY_EMITTER;
        // Whether the scene's surfaces may have a coat, a fuzz, a thin film or subsurface, and the
        // kernel of those lobes: the one that walks where they may.
        let lobes = may & MAY_LOBES != 0;
        let rich = if may & MAY_WALK != 0 {
            Kernel::Walk
        } else {
            Kernel::Rich
        };
        let folded = |entry, role| Spec {
            kernel: Kernel::Plain,
            entry,
            role,
            geometry: None,
            may,
            hit_surface: plain::Spec::default().hit_surface,
        };
        let mut raygens = [None; 5];
        // The root's source selects the raygen record even in a pipeline shared by several
        // sources. Froxel walks use the view bit and have their own record.
        let raygen = |entry, role, bit| Spec {
            may: (may & !MAY_SOURCES) | bit,
            ..folded(entry, role)
        };
        for (source, bit, entry, role) in [
            (PATH_SOURCE_VIEW, MAY_VIEW, "paths", Role::Raygen),
            (
                PATH_SOURCE_BACKGROUND,
                MAY_BACKGROUND,
                "backgrounds",
                Role::Raygen,
            ),
            (PATH_SOURCE_UPDATE, MAY_UPDATE, "updates", Role::Raygen),
            (
                PATH_SOURCE_PHOTON,
                MAY_PHOTON,
                "photons",
                Role::PhotonRaygen,
            ),
        ] {
            if may & bit != 0 {
                raygens[source as usize] = Some(Self::stage(&mut specs, raygen(entry, role, bit)));
            }
        }
        // The froxels' walks run in a view's pipeline whose paths read froxels and may walk.
        if may & MAY_VIEW != 0 && may & MAY_FROXELS != 0 && may & may_manifolds() != 0 {
            raygens[PATH_SOURCE_FROXEL as usize] = Some(Self::stage(
                &mut specs,
                raygen("froxel_walks", Role::Raygen, MAY_VIEW),
            ));
        }
        let mut firsts = [None; 5];
        if splits_first(may) {
            for (source, bit) in [
                (PATH_SOURCE_VIEW, MAY_VIEW),
                (PATH_SOURCE_UPDATE, MAY_UPDATE),
            ] {
                firsts[source as usize] = (may & bit != 0)
                    .then(|| Self::stage(&mut specs, raygen("firsts", Role::Raygen, bit)));
            }
        }
        let bounce = splits_bounce(may).then(|| {
            let mut stage = |entry| Self::stage(&mut specs, raygen(entry, Role::Raygen, MAY_VIEW));
            Bounce {
                rays: stage("bounce_rays"),
                ends: stage("bounce_ends"),
                vertices: stage("bounce_vertices"),
            }
        });
        let mut misses = vec![
            Self::stage(&mut specs, folded("miss_scatter", Role::Miss)),
            Self::stage(&mut specs, folded("miss_shadow", Role::Miss)),
        ];
        if may & may_manifolds() != 0 {
            misses.push(Self::stage(
                &mut specs,
                folded("manifold_walk", Role::ManifoldWalk),
            ));
        }
        // Reference views trace the first surface. A covering pipeline with updates can
        // also serve real-time views, which can start at any surface of the G-buffer.
        let reference_only = may & MAY_REFERENCE != 0 && may & MAY_UPDATE == 0;
        let first = (viewed && !reference_only).then(|| {
            Self::stage(
                &mut specs,
                Spec {
                    kernel: if lobes { rich } else { Kernel::Plain },
                    may: may | first_emitter,
                    ..folded("first_vertex", Role::Hit)
                },
            )
        });
        let hair = may & scene_bit(SceneFeatures::HAIR) != 0;
        let first_hair = (first.is_some() && hair).then(|| {
            Self::stage(
                &mut specs,
                Spec {
                    kernel: Kernel::Hair,
                    may: may | first_emitter,
                    ..folded("first_vertex", Role::Hit)
                },
            )
        });
        let first_view = (viewed && may & MAY_DEBUG != 0).then(|| {
            Self::stage(
                &mut specs,
                Spec {
                    kernel: Kernel::Every,
                    ..folded("first_view", Role::Hit)
                },
            )
        });
        let eye_interior = (viewed && may & MAY_INTERIORS != 0)
            .then(|| Self::stage(&mut specs, folded("eye_interior", Role::Hit)));
        let eye_lens = (viewed && may & MAY_INTERIORS != 0 && may & MAY_REFERENCE != 0)
            .then(|| Self::stage(&mut specs, folded("eye_lens", Role::Hit)));
        // A photon scatters in no medium and walks no surface. The reference's paths fly through
        // the linked medium in the medium vertex's callable.
        let linked = MAY_REFERENCE | MAY_MEDIUM;
        let medium = (viewed && (may & MAY_SCATTERING != 0 || may & linked == linked))
            .then(|| Self::stage(&mut specs, folded("medium_vertex", Role::Medium)));
        let walk_exit = (viewed && may & MAY_WALK != 0).then(|| {
            Self::stage(
                &mut specs,
                Spec {
                    kernel: Kernel::Walk,
                    ..folded("walk_leaves", Role::Exit)
                },
            )
        });
        let coated = emits && lobes && may & scene_bit(SceneFeatures::COATED_EMITTERS) != 0;
        let emitter_view = coated.then(|| {
            Self::stage(
                &mut specs,
                Spec {
                    kernel: rich,
                    ..folded("emitter_view", Role::View)
                },
            )
        });
        // A photon's deposit walks to ask whether an estimate owns its light.
        let manifolds = may & may_manifolds() != 0;
        let manifold_face = manifolds.then(|| {
            Self::stage(
                &mut specs,
                Spec {
                    kernel: Kernel::Layer,
                    ..folded("manifold_face", Role::ManifoldFace)
                },
            )
        });
        let manifold_end =
            manifolds.then(|| Self::stage(&mut specs, folded("manifold_end", Role::ManifoldEnd)));
        let gather = (viewed && may & MAY_CAUSTICS != 0)
            .then(|| Self::stage(&mut specs, folded("gather", Role::Gather)));
        let photon_start =
            photons.then(|| Self::stage(&mut specs, folded("caster_photon", Role::PhotonStart)));
        let deposit = photons.then(|| Self::stage(&mut specs, folded("deposit", Role::Deposit)));
        let map_gather =
            (viewed && may & MAY_CAUSTICS != 0 && may & MAY_REFERENCE != 0).then(|| {
                Self::stage(
                    &mut specs,
                    Spec {
                        kernel: Kernel::Every,
                        ..folded("map_gather", Role::MapGather)
                    },
                )
            });
        let disperse = (may & MAY_DISPERSION != 0 && may & MAY_LAYERS != 0).then(|| {
            Self::stage(
                &mut specs,
                Spec {
                    kernel: Kernel::Layer,
                    ..folded("disperse", Role::Disperse)
                },
            )
        });
        let walk_meets = (viewed && may & MAY_SCATTERING != 0).then(|| {
            Self::stage(
                &mut specs,
                Spec {
                    kernel: Kernel::Layer,
                    ..folded("walk_meets", Role::Meets)
                },
            )
        });
        let sky = (viewed && may & MAY_REFERENCE != 0)
            .then(|| Self::stage(&mut specs, folded("sky", Role::Sky)));
        let front = (may & (MAY_PARTICLES | MAY_LOCAL_LIGHTS | MAY_MEDIUM) != 0)
            .then(|| Self::stage(&mut specs, folded("front", Role::Front)));
        let proxies = may & MAY_PROXIES != 0;
        let proxy_march =
            proxies.then(|| Self::stage(&mut specs, folded("volume_march", Role::ProxyMarch)));
        // `hit_surface` of the hit shaders of each pin: any id, then each id from 0 on. Where
        // no surface links every material shows id 0. A closest-hit reaches a linked type only
        // through its shading and an any-hit only through its coverage, so the shader of a type
        // that declares neither is the standard surface's, made for id 0.
        let reaches = |role| match role {
            Role::Hit | Role::FaceHit => surface_declares::SHADING,
            _ => surface_declares::COVERAGE,
        };
        let pinned = |entry, role, pin: u32, geometry: Geometry| Spec {
            kernel: Kernel::Plain,
            entry,
            role,
            geometry: Some(geometry),
            may: may & !geometry.without(),
            hit_surface: if surfaces == 0 {
                0
            } else if pin == 0 {
                u32::MAX
            } else if pin >= 2 && kernels.surface_declares[pin as usize - 2] & reaches(role) == 0 {
                0
            } else {
                pin - 1
            },
        };
        // Whether the closest-hit of pin `pin` shades a surface that may emit, where it is the
        // one made for materials that may (`emissive`). A linked type that declares its emission
        // has it in its one stage, which every material of its id takes. The standard surface's
        // materials that emit by their own factor take a stage of their own, so the others' holds
        // none of it; a linked type's that do share their type's, unless the type shades every
        // hit itself, where no factor of its records shows. A decal adds its emission to any.
        let factors = may & scene_bit(SceneFeatures::EMISSION_FACTORS) != 0;
        let linked_factors = may & scene_bit(SceneFeatures::LINKED_EMISSION_FACTORS) != 0;
        let projected = may & scene_bit(SceneFeatures::EMISSIVE_DECALS) != 0;
        // A photon takes no light of what it meets: a pipeline of photons alone shades an emitter as
        // any other surface.
        let emitter = |pin: u32, emissive: bool| {
            if !emits || !viewed {
                false
            } else if projected {
                true
            } else if surfaces == 0 || pin == 1 {
                emissive && factors
            } else if pin == 0 {
                true
            } else {
                let declared = kernels.surface_declares[pin as usize - 2];
                let falls_back = declared & surface_declares::ALWAYS_SHADES == 0;
                declared & surface_declares::EMISSION != 0 || falls_back && linked_factors
            }
        };
        // Whether the closest-hit of pin `pin` comes from the kernel with the rich lobes, where
        // it is the one made for materials that may have one (`rich`): as its emission, a linked
        // type that declares a lobe has it in its one stage, and the standard surface's
        // materials whose weights give them one take a stage of their own.
        let factors = may & scene_bit(SceneFeatures::LOBE_FACTORS) != 0;
        let linked_factors = may & scene_bit(SceneFeatures::LINKED_LOBE_FACTORS) != 0;
        let rich_lobes = surface_declares::SUBSURFACE
            | surface_declares::COAT
            | surface_declares::FUZZ
            | surface_declares::THIN_FILM;
        let lobed = |pin: u32, rich: bool| {
            if !lobes {
                false
            } else if surfaces == 0 || pin == 1 {
                rich && factors
            } else if pin == 0 {
                true
            } else {
                let declared = kernels.surface_declares[pin as usize - 2];
                let falls_back = declared & surface_declares::ALWAYS_SHADES == 0;
                declared & rich_lobes != 0 || falls_back && linked_factors
            }
        };
        // Whether pin `pin` may shade a dielectric layer: the standard surface, any id, a linked
        // type that declares its transmission, and one that leaves hits to the standard surface
        // where such a type's records transmit by their own weights.
        let layers = may & MAY_LAYERS != 0;
        let linked_transmits = may & scene_bit(SceneFeatures::LINKED_TRANSMISSION_FACTORS) != 0;
        let transmits = |pin: u32| {
            if surfaces == 0 || pin <= 1 {
                true
            } else {
                let declared = kernels.surface_declares[pin as usize - 2];
                let falls_back = declared & surface_declares::ALWAYS_SHADES == 0;
                declared & surface_declares::TRANSMISSION != 0 || falls_back && linked_transmits
            }
        };
        let producers = may & scene_bit(SceneFeatures::PRODUCERS) != 0;
        let strands = producers && may & scene_bit(SceneFeatures::STRANDS) != 0;
        let points =
            producers && may & scene_bit(SceneFeatures::POINTS) != 0 && may & MAY_PARTICLES != 0;
        let mut hit_groups = Vec::new();
        let pins = groups.pins();
        // Each pinned kind's groups one after another by pin, the first named in `groups`.
        // Each kind: its groups, shaders and geometry, whether the table holds it, whether its
        // materials may emit and may have a rich lobe, whether they are layers, and whether its
        // closest-hit is a face ray's, beside the shadow's any-hit. A rich material that emits
        // takes the rich kind.
        for (first, hit, any_hit, geometry, linked, emissive, lobed_kind, layer, face) in [
            (
                &mut groups.path,
                Some("surface_hit"),
                Some("cover_hit"),
                Geometry::Copies,
                true,
                false,
                false,
                false,
                false,
            ),
            (
                &mut groups.emissive_path,
                Some("surface_hit"),
                Some("cover_hit"),
                Geometry::Copies,
                emits,
                true,
                false,
                false,
                false,
            ),
            (
                &mut groups.rich_path,
                Some("surface_hit"),
                Some("cover_hit"),
                Geometry::Copies,
                lobes,
                true,
                true,
                false,
                false,
            ),
            (
                &mut groups.producer_path,
                Some("surface_hit"),
                Some("cover_hit"),
                Geometry::Producers,
                producers,
                false,
                false,
                false,
                false,
            ),
            (
                &mut groups.producer_emissive_path,
                Some("surface_hit"),
                Some("cover_hit"),
                Geometry::Producers,
                producers && emits,
                true,
                false,
                false,
                false,
            ),
            (
                &mut groups.producer_rich_path,
                Some("surface_hit"),
                Some("cover_hit"),
                Geometry::Producers,
                producers && lobes,
                true,
                true,
                false,
                false,
            ),
            (
                &mut groups.layer_path,
                Some("surface_hit"),
                Some("cover_hit"),
                Geometry::Copies,
                layers,
                true,
                false,
                true,
                false,
            ),
            (
                &mut groups.producer_layer_path,
                Some("surface_hit"),
                Some("cover_hit"),
                Geometry::Producers,
                producers && layers,
                true,
                false,
                true,
                false,
            ),
            // A strand is opaque: its rays take no any-hit. Its kind serves all of its materials,
            // which may emit or have a rich lobe.
            (
                &mut groups.strand_path,
                Some("strand_hit"),
                None,
                Geometry::Strands,
                strands,
                true,
                true,
                false,
                false,
            ),
            (
                &mut groups.shadow,
                None,
                Some("shadow_hit"),
                Geometry::Triangles,
                true,
                false,
                false,
                false,
                false,
            ),
            // Solid glass under shadow rays, whose records a face ray's hit object runs.
            (
                &mut groups.layer_shadow,
                Some("face_hit"),
                Some("shadow_hit"),
                Geometry::Copies,
                layers && manifolds,
                false,
                false,
                true,
                true,
            ),
            (
                &mut groups.producer_layer_shadow,
                Some("face_hit"),
                Some("shadow_hit"),
                Geometry::Producers,
                producers && layers && manifolds,
                false,
                false,
                true,
                true,
            ),
        ] {
            if !linked {
                continue;
            }
            *first = Some(hit_groups.len() as u32);
            // The producer stage also handles copies. Share its closest-hit code across
            // both records while keeping the shorter copy any-hit for traversal.
            let hit_geometry = match geometry {
                Geometry::Copies | Geometry::Producers if producers => Geometry::Triangles,
                _ => geometry,
            };
            for pin in 0..pins {
                // The pin keeps its place among the kind's groups, with no shader.
                if surfaces != 0 && pin == 0 && !two_sided {
                    hit_groups.push(HitGroup {
                        closest_hit: None,
                        any_hit: None,
                        intersection: None,
                    });
                    continue;
                }
                let pin = if general { 0 } else { pin };
                // A face ray's closest-hit resolves a surface that transmits; on any other a face
                // ray's step finds nothing, which a record with no closest-hit answers.
                let hit = hit.filter(|_| !face || transmits(pin));
                let any_geometry = if face { Geometry::Triangles } else { geometry };
                hit_groups.push(HitGroup {
                    closest_hit: hit.map(|e| {
                        let role = if face { Role::FaceHit } else { Role::Hit };
                        let spec = pinned(e, role, pin, hit_geometry);
                        let bit = if !face && emitter(pin, emissive) {
                            MAY_EMITTER
                        } else {
                            0
                        };
                        let kernel = if layer && transmits(pin) {
                            Kernel::Layer
                        } else if lobed(pin, lobed_kind || layer) {
                            rich
                        } else {
                            Kernel::Plain
                        };
                        Self::stage(
                            &mut specs,
                            Spec {
                                kernel,
                                may: spec.may | bit,
                                ..spec
                            },
                        )
                    }),
                    any_hit: any_hit.map(|e| {
                        Self::stage(&mut specs, pinned(e, Role::AnyHit, pin, any_geometry))
                    }),
                    intersection: None,
                });
            }
        }
        // Only the standard surface's materials scatter as hair, whichever pin a record names.
        if strands && hair {
            let hit = Self::stage(
                &mut specs,
                Spec {
                    kernel: Kernel::Hair,
                    may: may | if emitter(1, true) { MAY_EMITTER } else { 0 },
                    ..pinned("strand_hit", Role::Hit, 1, Geometry::Strands)
                },
            );
            groups.hair_path = Some(hit_groups.len() as u32);
            hit_groups.extend((0..pins).map(|_| HitGroup {
                closest_hit: Some(hit),
                any_hit: None,
                intersection: None,
            }));
        }
        // A path ray whose mask takes particles or lights' proxies marks its payload where it meets
        // one, and goes on.
        if may & MAY_PARTICLES != 0 {
            groups.front = Some(hit_groups.len() as u32);
            hit_groups.push(HitGroup {
                closest_hit: None,
                any_hit: Some(Self::stage(
                    &mut specs,
                    folded("front_met_hit", Role::FrontAnyHit),
                )),
                intersection: None,
            });
        }
        if may & MAY_LOCAL_LIGHTS != 0 {
            groups.light_front = Some(hit_groups.len() as u32);
            hit_groups.push(HitGroup {
                closest_hit: None,
                any_hit: Some(Self::stage(
                    &mut specs,
                    folded("light_met_hit", Role::FrontAnyHit),
                )),
                intersection: Some(Self::stage(
                    &mut specs,
                    folded("light_box_hit", Role::LightBox),
                )),
            });
        }
        // A point is a box whose intersection tests its sphere: marked under path rays as a
        // particle is, taken by its opacity under shadow rays.
        if points {
            let point_box = Self::stage(&mut specs, folded("point_box_hit", Role::PointBox));
            groups.point_front = Some(hit_groups.len() as u32);
            hit_groups.push(HitGroup {
                closest_hit: None,
                any_hit: Some(Self::stage(
                    &mut specs,
                    folded("light_met_hit", Role::FrontAnyHit),
                )),
                intersection: Some(point_box),
            });
            let point_shadow_box =
                Self::stage(&mut specs, folded("point_shadow_box_hit", Role::PointBox));
            groups.point_shadow = Some(hit_groups.len() as u32);
            hit_groups.push(HitGroup {
                closest_hit: None,
                any_hit: Some(Self::stage(
                    &mut specs,
                    folded("point_shadow_hit", Role::PointAnyHit),
                )),
                intersection: Some(point_shadow_box),
            });
        }
        // A splat is a box whose intersection stops the ray by chance.
        if splats {
            let splat_box = Self::stage(&mut specs, folded("splat_box_hit", Role::SplatBox));
            groups.splat_path = Some(hit_groups.len() as u32);
            hit_groups.push(HitGroup {
                closest_hit: Some(Self::stage(&mut specs, folded("splat_hit", Role::SplatHit))),
                any_hit: None,
                intersection: Some(splat_box),
            });
            groups.splat_shadow = Some(hit_groups.len() as u32);
            hit_groups.push(HitGroup {
                closest_hit: None,
                any_hit: None,
                intersection: Some(splat_box),
            });
        }
        // A medium proxy is a box under shadow rays alone.
        if proxies {
            groups.medium_shadow = Some(hit_groups.len() as u32);
            hit_groups.push(HitGroup {
                closest_hit: None,
                any_hit: Some(Self::stage(
                    &mut specs,
                    folded("proxy_shadow_hit", Role::ProxyAnyHit),
                )),
                intersection: Some(Self::stage(
                    &mut specs,
                    folded("box_medium_hit", Role::ProxyBox),
                )),
            });
        }
        let mut ends: Vec<Call> = Vec::new();
        if bounce.is_some() {
            for hit in hit_groups.iter().filter_map(|g| g.closest_hit) {
                if ends.iter().any(|c| c.stage == hit) {
                    continue;
                }
                let whole = specs[hit as usize];
                let spec = Spec {
                    may: (whole.may & !(MAY_GO_ON | MAY_SOURCES)) | MAY_VIEW,
                    ..whole
                };
                ends.push(Call {
                    stage: hit,
                    runs: Self::stage(&mut specs, spec),
                });
            }
        }
        Self {
            specs,
            raygens,
            firsts,
            bounce,
            ends,
            misses,
            first,
            first_view,
            first_hair,
            eye_interior,
            medium,
            walk_exit,
            emitter_view,
            manifold_face,
            manifold_end,
            front,
            proxy_march,
            eye_lens,
            gather,
            photon_start,
            deposit,
            map_gather,
            disperse,
            walk_meets,
            sky,
            hit_groups,
            groups,
        }
    }
}

/// A stage of a path pipeline as the driver is handed it.
#[derive(Clone, Debug)]
pub struct StageSize {
    /// The stage's entry point name.
    pub entry: &'static str,
    /// What the stage does in the pipeline.
    pub role: Role,
    /// The geometry of the hit group it serves, as its label names it; empty for a stage no
    /// group holds.
    pub geometry: &'static str,
    /// The linked surface id the stage is made for; [`u32::MAX`] for any.
    pub hit_surface: u32,
    /// The Slang type linked as that id, where it is one linked type's.
    pub surface_type: Option<&'static str>,
    /// Whether it comes from a kernel with the coat, fuzz, thin film and thin wall lobes.
    pub rich: bool,
    /// Instructions the driver is handed for the stage, as
    /// [`handed_instructions`](orr_gpu::handed_instructions) counts them.
    pub instructions: u32,
    /// What the kernels' linked types add to it: its size beyond the same stage of orr's
    /// kernels with nothing linked, where a stage made for a linked surface is the standard
    /// surface's. None for those kernels themselves.
    pub linked: Option<i64>,
    /// Of a stage made for a linked surface, what it holds beyond the stage of its entry,
    /// geometry and constants made for the standard surface: the surface's own code, less the
    /// standard code it replaces.
    pub own: Option<i64>,
}

/// The pipeline's stages, with SPIR-V folded when the backend or diagnostics need it.
struct Folded {
    table: Table,
    /// Each stage's code as the driver is handed it; none where that is its module's code.
    code: Vec<Option<Vec<u32>>>,
    sizes: Vec<StageSize>,
}

impl Folded {
    /// Folds the stages on `threads`, in the code of `variant`: the table's, and with `compare`
    /// those they are measured against. Metal takes its stages unfolded, so there it folds only
    /// with `compare`, for the sizes.
    fn new(
        kernels: &KernelSet,
        may: u128,
        variant: Variant,
        threads: CompileThreads<'_>,
        compare: bool,
    ) -> Result<Self, Error> {
        let table = Table::new(may, kernels);
        let specs = &table.specs;
        let modules: Vec<&'static orr_shaders::ShaderModule> = specs
            .iter()
            .map(|spec| kernels.module(spec.kernel.own()))
            .collect::<Result<_, _>>()?;
        // The folds, each once: the table's stages, then the stages they are measured against.
        let mut folds: Vec<_> = modules.iter().copied().zip(specs.iter().copied()).collect();
        let mut fold = |module: &'static orr_shaders::ShaderModule, spec: Spec| {
            let at = folds
                .iter()
                .position(|&(m, s)| std::ptr::eq(m, module) && s == spec);
            at.unwrap_or_else(|| {
                folds.push((module, spec));
                folds.len() - 1
            })
        };
        // Kernels that link a type compile the path stages anew, with the types' code in them:
        // a stage is measured against the same stage of orr's own kernel for the standard surface.
        let plain: Vec<Option<usize>> = specs
            .iter()
            .enumerate()
            .map(|(at, spec)| {
                let own = spec.kernel.own();
                let standard = Spec {
                    hit_surface: match spec.geometry {
                        Some(_) => 0,
                        None => spec.hit_surface,
                    },
                    ..*spec
                };
                (compare && !std::ptr::eq(modules[at], own)).then(|| fold(own, standard))
            })
            .collect();
        // A stage made for a linked surface is measured against the standard surface's stage of
        // the same constants, which the table need not hold: the standard surface's materials
        // may emit by no factor where a linked type emits.
        let standard: Vec<Option<usize>> = specs
            .iter()
            .map(|spec| {
                (compare && spec.linked(kernels.surfaces))
                    .then(|| {
                        let standard = Spec {
                            hit_surface: 0,
                            ..*spec
                        };
                        Ok(fold(kernels.module(standard.kernel.own())?, standard))
                    })
                    .transpose()
            })
            .collect::<Result<_, Error>>()?;
        // The code of each module once, in parallel: a module no kernel store has compiles.
        let mut unique: Vec<&'static orr_shaders::ShaderModule> = Vec::new();
        for &(m, _) in &folds {
            if !unique.iter().any(|&u| std::ptr::eq(u, m)) {
                unique.push(m);
            }
        }
        let codes = threads.map(unique.len(), |i| unique[i].code(variant));
        // Metal specializes its libraries with function constants. Only the instruction
        // diagnostics need the SPIR-V of each stage.
        if cfg!(target_vendor = "apple") && !compare {
            for code in codes {
                code.map_err(orr_gpu::Error::from)?;
            }
            return Ok(Self {
                code: vec![None; specs.len()],
                table,
                sizes: Vec::new(),
            });
        }
        let constants: Vec<_> = folds.iter().map(|(_, spec)| spec.constants()).collect();
        let stages = folds
            .iter()
            .zip(&constants)
            .map(|(&(module, spec), (bytes, entries))| {
                let at = unique
                    .iter()
                    .position(|&u| std::ptr::eq(u, module))
                    .expect("every fold's module is listed");
                let code = codes[at]
                    .as_ref()
                    .map_err(|e| orr_gpu::Error::from(e.clone()))?;
                ShaderStage::with_code(module, code, spec.entry, SpecData { entries, bytes })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut code = threads.map(stages.len(), |i| stages[i].fold());
        let handed: Vec<u32> = code
            .iter()
            .zip(&stages)
            .map(|(code, stage)| handed_instructions(code.as_deref().unwrap_or(stage.spirv)))
            .collect();
        let sizes = specs
            .iter()
            .enumerate()
            .map(|(at, spec)| {
                let instructions = handed[at];
                let beyond =
                    |i: Option<usize>| i.map(|i| i64::from(instructions) - i64::from(handed[i]));
                StageSize {
                    entry: spec.entry,
                    role: spec.role,
                    geometry: spec.geometry.map_or("", Geometry::label),
                    hit_surface: spec.hit_surface,
                    surface_type: (spec.linked(kernels.surfaces) && spec.hit_surface != u32::MAX)
                        .then(|| kernels.surface_types[spec.hit_surface as usize - 1]),
                    rich: !matches!(spec.kernel, Kernel::Plain | Kernel::Hair),
                    instructions,
                    linked: beyond(plain[at]),
                    own: beyond(standard[at]),
                }
            })
            .collect();
        code.truncate(specs.len());
        Ok(Self { table, code, sizes })
    }
}

/// What a path pipeline hands the driver, stage by stage and in all.
#[derive(Clone, Debug)]
pub struct PathStageSizes {
    /// Every stage of the pipeline.
    pub stages: Vec<StageSize>,
    /// The sum of the stages' [`StageSize::instructions`].
    pub instructions: u32,
}

impl PathStageSizes {
    fn new(stages: Vec<StageSize>) -> Self {
        let instructions = stages.iter().map(|s| s.instructions).sum();
        Self {
            stages,
            instructions,
        }
    }
}

/// What each stage of the pipeline of paths that may meet `may` hands the driver, from
/// `kernels`' code of `variant`, and what of it is orr's own.
pub fn path_stage_sizes(
    kernels: &KernelSet,
    may: u128,
    variant: Variant,
) -> Result<PathStageSizes, Error> {
    Folded::new(kernels, may, variant, CompileThreads::default(), true)
        .map(|f| PathStageSizes::new(f.sizes))
}

/// The indices of the callable records that SPIR-V `code` calls: each call's constant, or those it
/// picks among.
fn called(code: &[u32]) -> Vec<usize> {
    const OP_CONSTANT: u32 = 43;
    const OP_SELECT: u32 = 169;
    const OP_PHI: u32 = 245;
    const OP_EXECUTE_CALLABLE: u32 = 4446;
    const HEADER_WORDS: usize = 5;
    let mut constants = HashMap::new();
    let mut picks: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut open = Vec::new();
    let mut at = HEADER_WORDS;
    while at < code.len() {
        let inst = &code[at..at + (code[at] >> 16) as usize];
        match inst[0] & 0xffff {
            OP_CONSTANT => {
                constants.insert(inst[2], inst[3] as usize);
            }
            OP_SELECT => {
                picks.insert(inst[2], inst[4..].to_vec());
            }
            OP_PHI => {
                picks.insert(inst[2], inst[3..].iter().copied().step_by(2).collect());
            }
            OP_EXECUTE_CALLABLE => open.push(inst[1]),
            _ => {}
        }
        at += inst.len();
    }
    let mut called = Vec::new();
    while let Some(id) = open.pop() {
        if let Some(&index) = constants.get(&id) {
            called.push(index);
        } else {
            open.extend(picks.remove(&id).unwrap_or_default());
        }
    }
    called
}

/// The callables that the launches of paths' first vertices call in the pipeline of paths that may
/// meet `may`, from `kernels`' SPIR-V of `variant`: which entry calls which under which source, and
/// whether the launch's [`Reach`] names the callable.
#[doc(hidden)]
pub fn first_launch_calls(
    kernels: &KernelSet,
    may: u128,
    variant: Variant,
) -> Result<Vec<(String, bool)>, Error> {
    let Folded { table, code, .. } =
        Folded::new(kernels, may, variant, CompileThreads::default(), true)?;
    let callables = table.callables();
    let entry = |stage: u32| table.specs[stage as usize].entry;
    let mut found = Vec::new();
    for source in [PATH_SOURCE_VIEW, PATH_SOURCE_UPDATE] {
        let Some(raygen) = table.firsts[source as usize] else {
            continue;
        };
        let launched = table.first_launch(source);
        for stage in launched.calls.iter().map(|c| c.runs).chain([raygen]) {
            let module = kernels.module(table.specs[stage as usize].kernel.own())?;
            let whole = module.code(variant).map_err(orr_gpu::Error::from)?;
            let spirv = code[stage as usize].as_deref().unwrap_or(&whole.spirv);
            for callee in called(spirv).into_iter().filter_map(|i| callables[i]) {
                let reached = launched.calls.iter().any(|c| c.stage == callee);
                let call = format!("source {source}: {} calls {}", entry(stage), entry(callee));
                found.push((call, reached));
            }
        }
    }
    Ok(found)
}

/// A ray tracing pipeline of the path tracer, made for what its paths may meet, and the groups a
/// scene's hit records name.
pub(crate) struct PathPipeline {
    pub(super) pipeline: RayPipeline,
    /// The raygen record of each source by its id.
    pub(super) raygens: [Option<u32>; 5],
    /// The raygen record of each source's first vertices, where a launch of their own runs them.
    pub(super) firsts: [Option<u32>; 5],
    /// Those of a view's paths' bounces, where launches of their own run them.
    pub(super) bounce: Option<Bounce<u32>>,
    pub(crate) has_first_vertex: bool,
    groups: HitGroups,
}

impl PathPipeline {
    /// Whether it runs the paths of source `source` (`PATH_SOURCE_*`).
    pub(crate) fn raygen(&self, source: u32) -> bool {
        self.raygens[source as usize].is_some()
    }

    /// Compiles the pipeline from `kernels` on `threads` for paths that may meet `may`: the
    /// stages a scene of that mask can reach, each folded with it where the driver takes SPIR-V.
    pub(crate) fn new(
        device: &Device,
        kernels: &KernelSet,
        threads: CompileThreads<'_>,
        may: u128,
    ) -> Result<Self, Error> {
        let started = Instant::now();
        let Folded { table, code, sizes } = Folded::new(
            kernels,
            may,
            device.caps().kernels,
            threads,
            log::log_enabled!(log::Level::Info),
        )?;
        let sizes = PathStageSizes::new(sizes);
        let folded = started.elapsed().as_secs_f64();
        let name = format!("path pipeline {may:#x}");
        for s in &sizes.stages {
            let stage = format!("{name}: {}{}", s.entry, s.geometry);
            match (s.own, s.linked) {
                (Some(own), _) => log::info!(
                    "{stage} for surface {}: {} instructions, {own:+} its surface's own",
                    s.surface_type.unwrap_or("of any id"),
                    s.instructions
                ),
                (None, Some(linked)) => log::info!(
                    "{stage}: {} instructions, {linked:+} of the linked types",
                    s.instructions
                ),
                (None, None) => log::debug!("{stage}: {} instructions", s.instructions),
            }
        }
        let bytes: Vec<_> = table.specs.iter().map(Spec::constants).collect();
        let labels: Vec<CString> = table.specs.iter().map(Spec::label).collect();
        // Every stage takes its constants: a stage with none is handed the whole module, with
        // every other entry point in it.
        let stages = table
            .specs
            .iter()
            .zip(&bytes)
            .zip(&labels)
            .zip(&code)
            .map(|(((spec, (bytes, entries)), label), code)| {
                let m = kernels.module(spec.kernel.own())?;
                let stage = ShaderStage::new(device, m, spec.entry, SpecData { entries, bytes })?;
                let stage = if cfg!(target_vendor = "apple") {
                    stage
                } else {
                    let spirv = stage.spirv;
                    stage.folded(code.as_deref().unwrap_or(spirv))
                };
                Ok(stage.labeled(label))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        // A raygen's record is its place among those the pipeline holds.
        let mut held = Vec::new();
        let mut record = |stage: u32, launched: Option<Launched>| {
            held.push((stage, launched));
            held.len() as u32 - 1
        };
        let mut raygens = [None; 5];
        let mut firsts = [None; 5];
        for source in 0..raygens.len() {
            raygens[source] = table.raygens[source].map(|stage| {
                let splits = splits_first(may);
                record(
                    stage,
                    splits.then(|| table.loop_launch(source as u32, may, &stages)),
                )
            });
            firsts[source] = table.firsts[source]
                .map(|stage| record(stage, Some(table.first_launch(source as u32))));
        }
        let bounce = table.bounce.map(|b| {
            let launches = table.bounce_launches();
            Bounce {
                rays: record(b.rays, Some(launches.rays)),
                ends: record(b.ends, Some(launches.ends)),
                vertices: record(b.vertices, Some(launches.vertices)),
            }
        });
        let records: Vec<_> = held
            .iter()
            .map(|(stage, launched)| RaygenRecord {
                record: ShaderRecord::new(*stage),
                reach: launched.as_ref().map(|l| Reach {
                    traces: l.traces,
                    calls: &l.calls,
                }),
            })
            .collect();
        let desc = RayPipelineDesc {
            stages: &stages,
            raygens: &records,
            misses: &table
                .misses
                .iter()
                .map(|&m| ShaderRecord::new(m))
                .collect::<Vec<_>>(),
            hit_groups: &table.hit_groups,
            callables: &table.callables().map(|stage| stage.map(ShaderRecord::new)),
            // The walks' stage traces its rays and invokes their hits below the raygen's invoke.
            max_recursion: if table.misses.len() > 2 { 2 } else { 1 },
            flags: RayPipelineFlags::scene(device.caps()),
            threads,
        };
        let pipeline = device.create_ray_pipeline(&desc, &name)?;
        log::info!(
            "{name}: {} stages, {} SPIR-V instructions, made in {:.1} s, {folded:.1} s of \
             it folding{}",
            stages.len(),
            sizes.instructions,
            started.elapsed().as_secs_f64(),
            driver_cost(pipeline.compile_cost())
        );
        Ok(Self {
            pipeline,
            raygens,
            firsts,
            bounce,
            has_first_vertex: table.first.is_some(),
            groups: table.groups,
        })
    }

    /// The pipeline whose hit table its launches trace through, and the groups the table names.
    pub(crate) fn hit_pipeline(&self) -> (&RayPipeline, &HitGroups) {
        (&self.pipeline, &self.groups)
    }
}

/// The path tracer's pipelines as [`crate::mask_sets::MaskSets`] members: one per mask.
pub(crate) struct PathPipelines {
    pub(crate) kernels: KernelSet,
}

impl Members for PathPipelines {
    type Pipeline = PathPipeline;

    fn names(&self) -> &'static [&'static str] {
        &["path pipeline"]
    }

    fn runs(&self, _: u128, _: &[usize]) -> Vec<usize> {
        vec![0]
    }

    fn compile(
        &self,
        device: &Device,
        loading: Option<&Arc<Loading>>,
        _: usize,
        may: u128,
        urgency: Urgency,
    ) -> Result<PathPipeline, Error> {
        // The driver compiles the pipeline's shaders on the loading workers that join it, ahead
        // of the queued jobs where a frame waits on it.
        let Some(pool) = loading else {
            return PathPipeline::new(device, &self.kernels, CompileThreads::default(), may);
        };
        let spawn = |task: Box<dyn FnOnce() + Send>| pool.spawn_joining(urgency, task);
        let threads = CompileThreads::Pool {
            spawn: &spawn,
            max: std::thread::available_parallelism().map_or(1, |n| n.get() as u32),
        };
        PathPipeline::new(device, &self.kernels, threads, may)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A decal's emission shows on a linked type that shades every hit itself and declares no
    /// emission of its own.
    #[test]
    fn a_type_without_emission_takes_a_decals() {
        let kernels = KernelSet {
            surfaces: 1,
            surface_declares: &[surface_declares::SURFACE | surface_declares::ALWAYS_SHADES],
            ..KernelSet::NONE
        };
        let emits = |may: u128| {
            let table = Table::new(may, &kernels);
            let own = |s: &&Spec| (s.entry, s.hit_surface) == ("surface_hit", 1);
            let stage = table.specs.iter().find(own).expect("the type's stage");
            stage.may & MAY_EMITTER != 0
        };
        let may = MAY_VIEW | MAY_EMISSIVE;
        assert!(!emits(may));
        assert!(emits(may | scene_bit(SceneFeatures::EMISSIVE_DECALS)));
    }

    /// The stage of a triangle's hit asks whether the ray left a strand of hair.
    #[test]
    fn triangles_know_of_hair() {
        let hair = scene_bit(SceneFeatures::HAIR);
        let strands = scene_bit(SceneFeatures::STRANDS) & !hair;
        let table = Table::new(MAY_VIEW | hair | strands, &KernelSet::NONE);
        let own = |s: &&Spec| s.entry == "surface_hit" && s.geometry == Some(Geometry::Copies);
        let stage = table.specs.iter().find(own).expect("the copies' stage");
        assert_eq!(stage.may & (hair | strands), hair);
    }
}
