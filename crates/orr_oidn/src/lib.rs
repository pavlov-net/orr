//! The temporal denoiser and upscaler of Intel's
//! [Open Image Denoise 3](https://www.openimagedenoise.org/) on [`orr_gpu`], for any Vulkan GPU orr
//! runs on. A neural network looks at each output pixel's noisy color, guides and history and picks
//! the weights of small filters, which are then applied to the noisy color itself, so the output
//! keeps its light. The network's arithmetic is Open Image Denoise's, in orr's own kernels.
//!
//! The weights aren't part of the crate: give [`Model::new`] the bytes of a
//! `rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza`, from
//! [Open Image Denoise](https://github.com/RenderKit/oidn), or of one pruned from it. [`Network`]
//! puts a model on a device, and a [`Denoiser`] runs it for one view.

#![cfg_attr(target_vendor = "apple", allow(rustdoc::broken_intra_doc_links))]
#![cfg(not(target_vendor = "apple"))]

mod denoiser;
mod error;
mod model;
mod network;

pub use denoiser::{Denoiser, Inputs, MAX_SCALE};
pub use error::{Error, Result};
pub use model::Model;
pub use network::Network;

mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}
