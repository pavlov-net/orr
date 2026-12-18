//! orr_cook's integration tests, one module per area, built as one test target: each separate
//! target would compile and link the cook and its dependencies' generic code again.

mod common;

mod cluster_sets;
mod dag;
mod foliage;
mod gltf_import;
mod incremental;
mod instance_sets;
mod instances;
mod lod;
mod mesh;
mod mesh_sets;
mod raster;
mod raster_sets;
mod skin;
mod spec_gltf;
mod spec_images;
mod spec_materialx;
mod spec_usd;
mod texture;
mod texture_sets;
mod usd_import;
mod volume;
