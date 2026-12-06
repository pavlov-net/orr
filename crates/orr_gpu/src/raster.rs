use crate::{CommandList, CompareOp, Error, Format, Hazards, ShaderStage, Stages, Texture};

/// Which triangles the rasterizer drops.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Cull {
    #[default]
    None,
    Front,
    Back,
}

/// The winding of front-facing triangles in framebuffer space.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum FrontFace {
    #[default]
    CounterClockwise,
    Clockwise,
}

/// How triangles are filled.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Fill {
    #[default]
    Solid,
    /// Edges only.
    Lines,
}

/// A depth offset added to every fragment: `constant` in units of the depth format's
/// resolution plus `slope` times the triangle's depth slope, limited to `clamp` when it is
/// not 0.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct DepthBias {
    pub constant: f32,
    pub slope: f32,
    pub clamp: f32,
}

/// Rasterizer state of a graphics pipeline.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct RasterState {
    pub cull: Cull,
    pub front_face: FrontFace,
    pub fill: Fill,
    pub depth_bias: Option<DepthBias>,
    /// Covers every pixel a triangle touches; needs `Caps::conservative_raster`.
    pub conservative: bool,
}

/// A blend factor.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BlendFactor {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstColor,
    OneMinusDstColor,
    DstAlpha,
    OneMinusDstAlpha,
}

/// How a blend combines the weighted source and destination.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BlendOp {
    Add,
    /// Source minus destination.
    Subtract,
    /// Destination minus source.
    ReverseSubtract,
    Min,
    Max,
}

/// One blend equation: `op(src * src_factor, dst * dst_factor)`. `Min` and `Max` ignore the
/// factors.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BlendEquation {
    pub src: BlendFactor,
    pub dst: BlendFactor,
    pub op: BlendOp,
}

/// Blending of one color target.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Blend {
    pub color: BlendEquation,
    pub alpha: BlendEquation,
}

impl Blend {
    /// Premultiplied-alpha over: `src + dst * (1 - src.a)`.
    pub const PREMULTIPLIED: Blend = Blend {
        color: BlendEquation {
            src: BlendFactor::One,
            dst: BlendFactor::OneMinusSrcAlpha,
            op: BlendOp::Add,
        },
        alpha: BlendEquation {
            src: BlendFactor::One,
            dst: BlendFactor::OneMinusSrcAlpha,
            op: BlendOp::Add,
        },
    };

    /// `src + dst`.
    pub const ADDITIVE: Blend = Blend {
        color: BlendEquation {
            src: BlendFactor::One,
            dst: BlendFactor::One,
            op: BlendOp::Add,
        },
        alpha: BlendEquation {
            src: BlendFactor::One,
            dst: BlendFactor::One,
            op: BlendOp::Add,
        },
    };
}

bitflags::bitflags! {
    /// Color channels a target writes.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    pub struct ColorMask: u32 {
        const R = 1 << 0;
        const G = 1 << 1;
        const B = 1 << 2;
        const A = 1 << 3;
        const ALL = 0b1111;
    }
}

/// A color target of a graphics pipeline.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ColorTarget {
    pub format: Format,
    /// `None` writes the pixel output as it is.
    pub blend: Option<Blend>,
    pub write: ColorMask,
}

impl ColorTarget {
    /// A target of `format` that writes every channel without blending.
    pub fn new(format: Format) -> Self {
        Self {
            format,
            blend: None,
            write: ColorMask::ALL,
        }
    }
}

/// The depth target of a graphics pipeline: a fragment passes when `compare(fragment, stored)`
/// holds, and writes its depth when `write` is set.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DepthTarget {
    pub format: Format,
    pub compare: CompareOp,
    pub write: bool,
}

/// The value a color attachment is cleared to, in the target format's class.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ClearColor {
    /// Float, unorm and snorm formats.
    Float([f32; 4]),
    /// Unsigned integer formats.
    Uint([u32; 4]),
    /// Signed integer formats.
    Sint([i32; 4]),
}

/// What a color attachment holds when rendering begins.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ColorLoad {
    /// Its current contents.
    Keep,
    Clear(ClearColor),
    /// Undefined contents; every pixel is about to be written.
    Discard,
}

/// What a depth attachment holds when rendering begins.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum DepthLoad {
    Keep,
    Clear(f32),
    Discard,
}

/// What happens to an attachment's contents when rendering ends.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StoreOp {
    /// Keep what rendering wrote.
    Store,
    /// Contents are undefined afterwards.
    Discard,
    /// Rendering does not write the attachment; skip the store while keeping its earlier
    /// contents. If rendering writes it, the contents are undefined afterwards.
    None,
}

/// A color attachment of [`Rendering`]: mip 0, layer 0 of a texture with `COLOR` usage.
#[derive(Clone, Copy)]
pub struct ColorAttachment<'a> {
    pub texture: &'a Texture,
    pub load: ColorLoad,
    pub store: StoreOp,
}

/// The depth attachment of [`Rendering`]: mip 0, layer 0 of a texture with `DEPTH` usage.
/// A depth-stencil format clears its stencil to 0 with `DepthLoad::Clear`.
#[derive(Clone, Copy)]
pub struct DepthAttachment<'a> {
    pub texture: &'a Texture,
    pub load: DepthLoad,
    pub store: StoreOp,
}

/// What [`CommandList::begin_rendering`](crate::CommandList::begin_rendering) draws into. With no attachments the extent
/// alone sets the raster grid.
#[derive(Clone, Copy)]
pub struct Rendering<'a> {
    /// Width and height in pixels, from the origin.
    pub extent: [u32; 2],
    pub colors: &'a [ColorAttachment<'a>],
    pub depth: Option<DepthAttachment<'a>>,
}

/// A color attachment cleared on its first render pass and kept on any later one.
///
/// Opening passes through [`Self::begin_rendering`] guarantees the target is cleared before
/// anything blends over it, and tracks whether any pass wrote it.
pub struct ClearTarget<'a> {
    texture: &'a Texture,
    /// `Some` until the first pass clears the target; `None` once written.
    clear: Option<ClearColor>,
}

impl<'a> ClearTarget<'a> {
    /// A target over `texture` whose first render pass clears it to `clear`.
    pub fn new(texture: &'a Texture, clear: ClearColor) -> Self {
        Self {
            texture,
            clear: Some(clear),
        }
    }

    /// A target over `texture` whose contents are already initialized; later passes keep them.
    pub fn existing(texture: &'a Texture) -> Self {
        Self {
            texture,
            clear: None,
        }
    }

    pub fn extent(&self) -> [u32; 2] {
        let [w, h, _] = self.texture.desc().extent;
        [w, h]
    }

    /// Whether a render pass has written this target.
    pub fn is_written(&self) -> bool {
        self.clear.is_none()
    }

    /// Opens a render pass on this target: clears it on the first pass and loads it (after a
    /// `COLOR_OUT -> COLOR_OUT` barrier) on later passes. End the pass with
    /// [`CommandList::end_rendering`].
    pub fn begin_rendering(
        &mut self,
        cmd: &mut CommandList<'_>,
        depth: Option<DepthAttachment<'_>>,
    ) {
        let load = match self.clear.take() {
            Some(c) => ColorLoad::Clear(c),
            None => {
                cmd.barrier(Stages::COLOR_OUT, Stages::COLOR_OUT, Hazards::empty());
                ColorLoad::Keep
            }
        };
        cmd.begin_rendering(&Rendering {
            extent: self.extent(),
            colors: &[ColorAttachment {
                texture: self.texture,
                load,
                store: StoreOp::Store,
            }],
            depth,
        });
    }

    /// Clears the target to its stored clear color if no pass has written it yet.
    pub fn clear(&mut self, cmd: &mut CommandList<'_>) {
        if let Some(color) = self.clear.take() {
            cmd.begin_rendering(&Rendering {
                extent: self.extent(),
                colors: &[ColorAttachment {
                    texture: self.texture,
                    load: ColorLoad::Clear(color),
                    store: StoreOp::Store,
                }],
                depth: None,
            });
            cmd.end_rendering();
        }
    }

    /// Runs a pass that clears the target to `color`, replacing any earlier contents.
    pub fn clear_to(&mut self, cmd: &mut CommandList<'_>, color: ClearColor) {
        if self.clear.take().is_none() {
            cmd.barrier(Stages::COLOR_OUT, Stages::COLOR_OUT, Hazards::empty());
        }
        cmd.begin_rendering(&Rendering {
            extent: self.extent(),
            colors: &[ColorAttachment {
                texture: self.texture,
                load: ColorLoad::Clear(color),
                store: StoreOp::Store,
            }],
            depth: None,
        });
        cmd.end_rendering();
    }
}

/// How to build a mesh pipeline. Every stage reads the root pointer passed to the draw.
#[derive(Clone, Copy, Debug)]
pub struct MeshPipelineDesc<'a> {
    pub task: Option<ShaderStage<'a>>,
    pub mesh: ShaderStage<'a>,
    /// `None`: no pixel stage; only depth is written.
    pub pixel: Option<ShaderStage<'a>>,
    /// Color targets in attachment order.
    pub colors: &'a [ColorTarget],
    pub depth: Option<DepthTarget>,
    pub raster: RasterState,
    /// Rasterization samples per pixel: 1, or more for pipelines with no targets.
    pub samples: u32,
}

impl<'a> MeshPipelineDesc<'a> {
    /// A mesh stage alone: no targets, default raster state, one sample.
    pub fn new(mesh: ShaderStage<'a>) -> Self {
        Self {
            task: None,
            mesh,
            pixel: None,
            colors: &[],
            depth: None,
            raster: RasterState::default(),
            samples: 1,
        }
    }
}

/// How consecutive vertices form primitives.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum PrimitiveTopology {
    #[default]
    TriangleList,
    TriangleStrip,
}

/// A vertex/pixel pipeline. The shaders read their inputs through the draw's root pointer.
#[derive(Clone, Copy, Debug)]
pub struct VertexPipelineDesc<'a> {
    pub vertex: ShaderStage<'a>,
    /// `None` writes only depth.
    pub pixel: Option<ShaderStage<'a>>,
    pub topology: PrimitiveTopology,
    pub colors: &'a [ColorTarget],
    pub depth: Option<DepthTarget>,
    pub raster: RasterState,
    pub samples: u32,
}

impl<'a> VertexPipelineDesc<'a> {
    /// A vertex stage alone with triangle-list topology, default raster state and one sample.
    pub fn new(vertex: ShaderStage<'a>) -> Self {
        Self {
            vertex,
            pixel: None,
            topology: PrimitiveTopology::default(),
            colors: &[],
            depth: None,
            raster: RasterState::default(),
            samples: 1,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RasterTargets<'a> {
    pub(crate) colors: &'a [ColorTarget],
    pub(crate) depth: Option<DepthTarget>,
    pub(crate) raster: RasterState,
    pub(crate) samples: u32,
}

impl RasterTargets<'_> {
    pub(crate) fn validate(self, max_colors: u32, name: &str) -> Result<(), Error> {
        let bad = |m: String| Err(Error::Invalid(format!("graphics pipeline {name}: {m}")));
        if self.colors.len() > max_colors as usize {
            return bad(format!(
                "{} color targets, the device has {max_colors}",
                self.colors.len()
            ));
        }
        if let Some(t) = self.colors.iter().find(|t| t.format.is_depth()) {
            return bad(format!("{:?} is not a color format", t.format));
        }
        if let Some(t) = self.depth.filter(|t| !t.format.is_depth()) {
            return bad(format!("{:?} is not a depth format", t.format));
        }
        if !self.samples.is_power_of_two() || self.samples > 16 {
            return bad(format!("{} samples", self.samples));
        }
        if self.samples > 1 && (!self.colors.is_empty() || self.depth.is_some()) {
            return bad("more than one sample needs a pipeline with no targets".into());
        }
        Ok(())
    }
}

impl<'a> MeshPipelineDesc<'a> {
    pub(crate) fn raster_targets(&self) -> RasterTargets<'a> {
        RasterTargets {
            colors: self.colors,
            depth: self.depth,
            raster: self.raster,
            samples: self.samples,
        }
    }
}

impl<'a> VertexPipelineDesc<'a> {
    pub(crate) fn raster_targets(&self) -> RasterTargets<'a> {
        RasterTargets {
            colors: self.colors,
            depth: self.depth,
            raster: self.raster,
            samples: self.samples,
        }
    }
}
