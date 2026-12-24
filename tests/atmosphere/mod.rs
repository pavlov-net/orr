//! orr_atmosphere on the GPU against its f64 reference, with validation on: its tables, the sky,
//! moonlight, aerial perspective and its medium rendered through orr's kernels. The comparison
//! with the Prague sky model, which takes a large download, is a target of its own beside this.

mod lunar;
mod luts;
mod mapping;
mod medium;
mod rendered_medium;
mod sky;
