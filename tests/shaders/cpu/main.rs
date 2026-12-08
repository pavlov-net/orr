//! The shaders area's checks without a GPU: the generated Rust of the probe corpus, the ABI
//! kernels' SPIR-V, link points through `orr_shaders::build` with their CPU build, and the
//! visibility of the workspace's Slang.

mod abi;
mod corpus;
mod link;
mod visibility;
