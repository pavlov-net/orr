//! The shaders area's checks without a GPU: the generated Rust of the probe corpus, the ABI
//! kernels' SPIR-V, and link points through `orr_shaders::build` with their CPU build.

mod abi;
mod corpus;
mod link;
