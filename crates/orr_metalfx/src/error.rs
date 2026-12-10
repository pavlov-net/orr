/// Why a MetalFX effect could not be made or recorded.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The device runs no Metal 4 variant of the effect.
    #[error("this device runs no Metal 4 MetalFX {0}")]
    Unsupported(&'static str),
    /// A render size outside the effect's input scale range on this device.
    #[error(
        "render {render:?} for output {output:?} is outside MetalFX's scale range {min}..={max}"
    )]
    Scale {
        /// The render size asked for.
        render: [u32; 2],
        /// The output size asked for.
        output: [u32; 2],
        /// The smallest output over render size the effect takes.
        min: f32,
        /// The largest output over render size the effect takes.
        max: f32,
    },
    /// MetalFX returned no effect for the descriptor, as for formats it does not take.
    #[error("MetalFX made no {effect} for formats {formats}")]
    Create {
        /// The effect.
        effect: &'static str,
        /// The formats it was asked for, or the system's reason.
        formats: String,
    },
    /// An input texture lacks usage the effect needs.
    #[error("the {input} texture has usage {have:?}, and MetalFX needs {need:?}")]
    Usage {
        /// The input's name.
        input: &'static str,
        /// The texture's usage.
        have: objc2_metal::MTLTextureUsage,
        /// The usage MetalFX needs.
        need: objc2_metal::MTLTextureUsage,
    },
}
