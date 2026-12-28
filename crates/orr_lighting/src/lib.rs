//! Light transport for orr: the path tracer that lights each view's G-buffer, and the
//! per-scene state its paths sample light from.
//!
//! An application that renders through `orr` meets this crate as `orr::lighting`: it sets
//! [`SceneLightingSettings`] for each scene and [`ViewLighting`] for each render of a view, and
//! reads [`LightingStats`] back. A renderer built on the crate directly holds three kinds of
//! state:
//!
//! - [`LightingKernels`], the kernels every scene and view shares. [`LightingKernels::spawn`]
//!   compiles them as jobs ([`CompilingKernels`]) over the [`BsdfTables`] they shade with. The
//!   path pipelines compile per mix of what a view's paths may meet, which [`path_mask`] works
//!   out from a frame's [`PathNeeds`] in the bits of [`path_may`].
//! - [`SceneLighting`], one scene's lighting state, which [`SceneLighting::record`] brings up to
//!   date once a frame in the scene pass ([`ScenePass`]).
//! - [`LightingView`], one view's lighting targets, which are ray reconstruction's inputs, and
//!   its history. Each frame it records its passes through [`LightingKernels`] with a
//!   [`ViewPass`].
//!
//! # The scene pass
//!
//! Each frame, after a scene's update and before its first view, [`SceneLighting::record`]
//! bakes the scene's environment, derives the directional lights' states, builds the light
//! selection and its presampled tiles, weighs where caustic photons start, and resolves the
//! scene's world cache ([`WorldCacheSettings`]).
//!
//! The selection blends emitted power with the light feedback of the scene's views in earlier
//! frames ([`SceneLightingSettings::feedback_share`]): each pixel of a view dispatch names one
//! of the lights that added to its path, chosen in proportion to what each added. An emissive
//! entry is a list of clusters with a fixed-point CDF: a copy's cooked set at the cut its ray
//! tracing holds, the clusters its traversal gathered for a cut built that frame, or a
//! producer's emitted clusters. Light sampling draws a cluster by its step, a triangle uniform
//! by index and a point uniform in it, from the triangle as rays trace it, and a BSDF ray that
//! hits an emitter reads the same density from the same triangle, so the two techniques weigh
//! each other exactly. Sphere and rect lights stand in the ray tracing as proxies that paths'
//! BSDF rays meet.
//!
//! Every path ray sees glass and bends at it; shadow rays end at solid glass and at every thin
//! wall but an ideal window. Light from any light but the environment that reaches a surface's
//! diffuse lobes through smooth glass or mirrors arrives as caustic photons: each frame the
//! scene's first view traces them from its lights toward its casters into a grid that path
//! vertices gather from ([`CausticSettings`]), and paths' BSDF rays through such a chain keep
//! only the rest of a vertex's light.
//!
//! # A view's frame
//!
//! [`LightingView::begin`] settles the frame's history reset. After the view's raster half:
//!
//! 1. [`LightingKernels::record_media`] fills the view's froxel volume and aerial-perspective
//!    LUT with the media and the light reaching them ([`MediaSettings`]).
//! 2. [`LightingKernels::record_paths`] traces one path per pixel into the view's radiance, or
//!    on a random share of the surfaces with no layer in front
//!    ([`ViewLighting::pixel_fraction`]), with the caustic photons and the world cache's update
//!    paths beside them. Where a scene has solid glass and lights that shine through it, manifold
//!    next-event estimation finds the light the glass bends toward the paths' vertices: in real
//!    time one random pixel of each block of 2x2 runs it, in a pipeline of its own, and takes that
//!    light for the whole block, which ray reconstruction spreads over it. Now and then another
//!    pixel's bounce ray meets such a light through the glass by itself. Whether that light is the
//!    ray's or the estimation's only that pipeline can say, so those few paths run again in it.
//! 3. [`LightingKernels::record_media_apply`] composes the media with the radiance and leaves
//!    [`LightingView::particle_lighting`], with which transparency hooks light and fog blended
//!    particles (the `particle_lighting` Slang module, or [`ParticleDraw`] for producer particle
//!    entries).
//! 4. [`LightingKernels::record_guides`] writes the view's ray reconstruction guides.
//! 5. [`LightingKernels::record_frosted_glass`] adds what rough glass blurs into the
//!    depth-of-field guide.
//!
//! After the transparency hook, [`LightingKernels::record_overlay_front`] resolves the front
//! layer that output's transparency-aware circle of confusion and velocity read
//! ([`ViewPass::overlay_front`]).
//!
//! Rays leaving the first vertex and dielectric vertices see particles by their emission, and
//! shadow rays by what their opacity lets through. Paths walk the interior of the subsurface
//! surfaces they meet ([`ViewLighting::sss_depth`]). With [`ViewLighting::reference`] the view's
//! paths are an accumulation reference instead ([`ReferenceSettings`]).
//!
//! For tools: [`OriginProbes`] reads back the first path vertex at a pixel,
//! [`TracedViews`] draws the [`LightingDebugView::Traced`] views, and [`path_stage_sizes`]
//! reports what each stage of a path pipeline hands the driver.
//!
//! # Slang
//!
//! The crate's Slang API is the link points of the environment (`orr_lighting.environment`)
//! and the medium (`orr_lighting.media`), and the particle lighting transparency hooks shade
//! with (`orr_lighting.particle_lighting`). An app's kernels load them with
//! `import orr_lighting;`, and a build script finds them by passing `orr_lighting` to
//! orr_shaders' `Build::dep`. [`openpbr`] holds the tables of the
//! [OpenPBR Surface](https://academysoftwarefoundation.github.io/OpenPBR/) reference BSDF.

mod bsdf;
mod caustics;
mod environment;
mod launch;
mod local_lights;
mod mask_sets;
mod media;
#[doc(hidden)]
pub mod neural_cache;
pub mod nn;
pub mod openpbr;
mod particles;
mod probe;
mod scene;
mod specialize;
mod subsurface;
mod subsurface_albedo_table;
mod subsurface_table;
mod support;
mod view;
mod world_cache;

pub use bsdf::BsdfTables;
#[doc(hidden)]
pub use caustics::TRIAL as CAUSTIC_TRIAL;
pub use caustics::{CausticSettings, CausticStats, MAX_CAUSTIC_CAPACITY_LOG2, MAX_PHOTONS};
pub use environment::ENVIRONMENT_SIZE;
pub use launch::{PathStageSizes, Role, StageSize, path_stage_sizes};
pub use media::{
    AERIAL_SIZE, MAX_FROXEL_SHADOWED_LIGHTS, MAX_PROXY_RAYS, MediaSettings, MediaStats,
};
pub use particles::ParticleDraw;
pub use probe::{OriginProbe, OriginProbes, TracedViews};
pub use scene::{
    LIGHT_TILE_SIZE, LIGHT_TILES, LightingStats, SceneLighting, SceneLightingSettings, ScenePass,
    WorldCacheSettings,
};
pub use shaders::probe::OriginProbeGpu;
pub use shaders::types::*;
pub use subsurface::{SubsurfaceDepth, SubsurfaceTable, subsurface_albedo};
pub use view::{
    CompilingKernels, DofBackgroundPass, ExtraGuides, GuideKind, GuideSettings, LightPlaces,
    LightReuse, LightingDebugView, LightingKernels, LightingView, MAX_BOUNCES, MAX_DI_CANDIDATES,
    MAX_LOCAL_LIGHT_SHARE, MAX_REUSE_NEIGHBORS, MIN_PIXEL_FRACTION, PathNeeds, PathsRan,
    REPEAT_TRIAL, ReferenceSettings, ThinLens, TracedKind, UPDATE_BLOCK_TRIAL, ViewLighting,
    ViewPass, WaitedPaths, path_mask,
};
pub use world_cache::{
    CHANGED_TRIAL, FEED_TRIAL, FRESH_TRIAL, HINT_TRIAL, MAX_CAPACITY_LOG2, SETTLE_TRIAL, SNAP_TRIAL,
    WorldCacheStats, YOUNG_TRIAL,
};

use orr_gpu::{ComputePipeline, Device, KernelSet, ShaderModule, ShaderStage, SpecData};

/// `specialize.slang`'s bits of `path_may` and masks of them: what the paths of a path pipeline
/// may meet, which the low word of [`PathsRan`]'s masks holds.
pub mod path_may {
    pub use crate::shaders::specialize::*;
}

/// orr_lighting's compiled-in kernel modules.
pub use shaders::MODULES;

/// Generated kernel modules and the Rust types of the crate's Slang structs.
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}

/// An orr_lighting failure.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A device call failed: most often device memory ran out, or a pipeline failed to
    /// compile.
    #[error(transparent)]
    Gpu(#[from] orr_gpu::Error),
    /// A call into the scene failed.
    #[error(transparent)]
    Scene(#[from] orr_scene::Error),
    /// A setting is out of its range or contradicts another; the text names it.
    #[error("invalid lighting settings: {0}")]
    Settings(&'static str),
    /// A compile job of [`CompilingKernels`] failed.
    #[error("compiling {kernel}: {source}")]
    Compile {
        /// What the job compiled.
        kernel: &'static str,
        /// How it failed.
        source: Box<Error>,
    },
    /// A compile job of [`CompilingKernels`] panicked.
    #[error("compiling {kernel}: panicked: {message}")]
    CompilePanicked {
        /// What the job compiled.
        kernel: &'static str,
        /// The panic's message.
        message: String,
    },
    /// A path pipeline compiled after the kernels were ready failed.
    #[error("compiling {kernel}: {message}")]
    LateCompile {
        /// The pipeline that failed.
        kernel: &'static str,
        /// How it failed.
        message: String,
    },
    /// A replacement kernel does not match the module it replaces.
    #[error("kernel {kernel}: {reason}")]
    Kernel {
        /// The kernel file of the module.
        kernel: &'static str,
        /// What differs.
        reason: &'static str,
    },
}

/// `own`, or the module of `kernels` compiled from the same kernel file, after checking that
/// its entry points match.
fn module(kernels: &KernelSet, own: &'static ShaderModule) -> Result<&'static ShaderModule, Error> {
    let Some(m) = kernels.modules.iter().find(|m| m.kernel == own.kernel) else {
        return Ok(own);
    };
    let mismatch = |reason| Error::Kernel {
        kernel: own.kernel,
        reason,
    };
    if m.entry_points.len() != own.entry_points.len() {
        return Err(mismatch("entry points differ"));
    }
    for e in own.entry_points {
        let r = m
            .entry_point(e.name.to_str().unwrap_or_default())
            .ok_or_else(|| mismatch("entry point missing"))?;
        if r.stage != e.stage || r.workgroup != e.workgroup {
            return Err(mismatch("entry point stage or workgroup differs"));
        }
        if r.interface != e.interface {
            return Err(mismatch("root or specialization constants differ"));
        }
    }
    Ok(m)
}

/// How one compute pipeline compiles.
type CompilePipeline = fn(&Device, &KernelSet) -> Result<ComputePipeline, Error>;

fn pipeline(
    device: &Device,
    kernels: &KernelSet,
    own: &'static ShaderModule,
    entry: &str,
) -> Result<ComputePipeline, Error> {
    let m = module(kernels, own)?;
    let stage = ShaderStage::new(device, m, entry, SpecData::default())?;
    Ok(device.create_compute_pipeline(&stage, m.name)?)
}
