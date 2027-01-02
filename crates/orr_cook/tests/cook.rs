//! orr_cook's integration tests, one module per area, built as one test target: each separate
//! target would compile and link the cook and its dependencies' generic code again.

mod cook {
    pub(crate) mod common;

    mod cluster_sets;
    mod dag;
    mod foliage;
    mod gltf_import;
    mod incremental;
    mod instances;
    mod lod;
    mod mesh;
    #[cfg(feature = "ntc")]
    mod neural;
    mod raster;
    mod skin;
    mod sound;
    mod spec_gltf;
    mod spec_images;
    mod spec_materialx;
    mod spec_usd;
    mod splats;
    mod texture;
    mod usd_import;
    mod volume;
}

use cook::common;
