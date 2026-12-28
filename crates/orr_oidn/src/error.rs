/// Why a model could not be read or a denoiser made.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The weights are not a `.tza` file this crate reads.
    #[error("the weights are not an uncompressed .tza file of version 3")]
    Format,
    /// The weights end before what their table names.
    #[error("the weights file is cut short")]
    Truncated,
    /// The weights lack a tensor the network has.
    #[error("the weights have no {0}, so they are for another filter")]
    Missing(String),
    /// A tensor or a block of the network has a shape the kernels don't run.
    #[error("{0} in the weights has a shape the network can't have")]
    Shape(String),
    /// A render size the filter doesn't take for the output size.
    #[error("render {render:?} for output {output:?}: the output is 1 to 3 times the render size")]
    Scale {
        /// The render size asked for.
        render: [u32; 2],
        /// The output size asked for.
        output: [u32; 2],
    },
    /// A GPU call failed.
    #[error(transparent)]
    Gpu(#[from] orr_gpu::Error),
}

/// A result with this crate's [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;
