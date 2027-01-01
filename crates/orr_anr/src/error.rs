/// An orr_anr failure.
#[derive(Debug, thiserror::Error)]
pub enum AnrError {
    /// The crate was built without `ANR_SDK`.
    #[error("orr_anr was built without the ANR SDK")]
    NoSdk,
    /// ANR's library did not load, or offers another version of its interface.
    #[error("ANR's library: {0}")]
    Library(String),
    /// An ANR call failed.
    #[error("{call} failed: {result}: {message}")]
    Call {
        /// The ANR function.
        call: &'static str,
        /// The name of the result it returned.
        result: String,
        /// What ANR says of the failure.
        message: String,
    },
    /// An orr_gpu call failed.
    #[error(transparent)]
    Gpu(#[from] orr_gpu::Error),
}
