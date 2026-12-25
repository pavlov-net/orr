//! orr_cook's integration tests, one module per area, built as one test target: each separate
//! target would compile and link the cook and its dependencies' generic code again.

#[path = "cook/common/mod.rs"]
mod common;

#[path = "cook/cluster_sets.rs"]
mod cluster_sets;
#[path = "cook/dag.rs"]
mod dag;
#[path = "cook/foliage.rs"]
mod foliage;
#[path = "cook/gltf_import.rs"]
mod gltf_import;
#[path = "cook/incremental.rs"]
mod incremental;
#[path = "cook/instances.rs"]
mod instances;
#[path = "cook/lod.rs"]
mod lod;
#[path = "cook/mesh.rs"]
mod mesh;
#[cfg(feature = "ntc")]
#[path = "cook/neural.rs"]
mod neural;
#[path = "cook/raster.rs"]
mod raster;
#[path = "cook/skin.rs"]
mod skin;
#[path = "cook/spec_gltf.rs"]
mod spec_gltf;
#[path = "cook/spec_images.rs"]
mod spec_images;
#[path = "cook/spec_materialx.rs"]
mod spec_materialx;
#[path = "cook/spec_usd.rs"]
mod spec_usd;
#[path = "cook/texture.rs"]
mod texture;
#[path = "cook/usd_import.rs"]
mod usd_import;
#[path = "cook/volume.rs"]
mod volume;
