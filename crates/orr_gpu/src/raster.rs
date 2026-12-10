use crate::{CommandList, CompareOp, Error, Format, Hazards, ShaderStage, Stages, Texture};

/// Which triangles the rasterizer drops.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Cull {
    /// No triangle.
    #[default]
    None,
    /// Front-facing triangles.
    Front,
    /// Back-facing triangles.
    Back,
}

/// The winding of front-facing triangles in framebuffer space.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum FrontFace {
    /// Counter-clockwise triangles face front.
    #[default]
    CounterClockwise,
    /// Clockwise triangles face front.
    Clockwise,
}

/// How triangles are filled.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Fill {
    /// Every covered pixel.
    #[default]
    Solid,
    /// Edges only.
    Lines,
}

/// A depth offset added to every fragment: [`Self::constant`] in units of the depth format's
/// resolution plus [`Self::slope`] times the triangle's depth slope, limited to
/// [`Self::clamp`] when it is not 0.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct DepthBias {
    /// The offset in units of the depth format's resolution.
    pub constant: f32,
    /// The factor on the triangle's depth slope.
    pub slope: f32,
    /// The limit on the offset: a positive one caps it from above, a negative one from below,
    /// and 0 sets none.
    pub clamp: f32,
}

/// Rasterizer state of a graphics pipeline.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct RasterState {
    /// Which triangles are dropped.
    pub cull: Cull,
    /// Which winding faces front, for [`Self::cull`] and the pixel stage's facing.
    pub front_face: FrontFace,
    /// How triangles are filled.
    pub fill: Fill,
    /// The depth offset; `None` for none.
    pub depth_bias: Option<DepthBias>,
    /// Covers every pixel a triangle touches; needs
    /// [`Caps::conservative_raster`](crate::Caps::conservative_raster).
    pub conservative: bool,
}

/// A blend factor.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BlendFactor {
    /// 0.
    Zero,
    /// 1.
    One,
    /// The source color, per channel.
    SrcColor,
    /// 1 minus the source color, per channel.
    OneMinusSrcColor,
    /// The source alpha.
    SrcAlpha,
    /// 1 minus the source alpha.
    OneMinusSrcAlpha,
    /// The destination color, per channel.
    DstColor,
    /// 1 minus the destination color, per channel.
    OneMinusDstColor,
    /// The destination alpha.
    DstAlpha,
    /// 1 minus the destination alpha.
    OneMinusDstAlpha,
}

/// How a blend combines the weighted source and destination.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BlendOp {
    /// Source plus destination.
    Add,
    /// Source minus destination.
    Subtract,
    /// Destination minus source.
    ReverseSubtract,
    /// The lesser of source and destination.
    Min,
    /// The greater of source and destination.
    Max,
}

/// One blend equation: `op(source * src, destination * dst)`. [`BlendOp::Min`] and
/// [`BlendOp::Max`] ignore the factors.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BlendEquation {
    /// The factor on the source, the pixel stage's output.
    pub src: BlendFactor,
    /// The factor on the destination, what the target holds.
    pub dst: BlendFactor,
    /// How the weighted source and destination combine.
    pub op: BlendOp,
}

/// Blending of one color target.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Blend {
    /// The equation of the red, green and blue channels.
    pub color: BlendEquation,
    /// The equation of the alpha channel.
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
        /// Red.
        const R = 1 << 0;
        /// Green.
        const G = 1 << 1;
        /// Blue.
        const B = 1 << 2;
        /// Alpha.
        const A = 1 << 3;
        /// Every channel.
        const ALL = 0b1111;
    }
}

/// A color target of a graphics pipeline.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ColorTarget {
    /// The format of the textures the target renders into.
    pub format: Format,
    /// `None` writes the pixel output as it is.
    pub blend: Option<Blend>,
    /// The channels written; others keep what the texture holds.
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

/// The depth target of a graphics pipeline: a fragment passes when
/// `compare(fragment, stored)` holds, and writes its depth when [`Self::write`] is set.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DepthTarget {
    /// The depth format of the textures the target renders into.
    pub format: Format,
    /// The test a fragment's depth passes against the stored depth.
    pub compare: CompareOp,
    /// Passing fragments write their depth.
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
    /// Every pixel set to the color.
    Clear(ClearColor),
    /// Undefined contents; every pixel is about to be written.
    Discard,
}

/// What a depth attachment holds when rendering begins.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum DepthLoad {
    /// Its current contents.
    Keep,
    /// Every pixel set to the depth.
    Clear(f32),
    /// Undefined contents; every pixel is about to be written.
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

/// A color attachment of [`Rendering`]: mip 0, layer 0 of a texture with
/// [`TextureUsage::COLOR`](crate::TextureUsage::COLOR).
#[derive(Clone, Copy)]
pub struct ColorAttachment<'a> {
    /// The texture rendered into.
    pub texture: &'a Texture,
    /// What it holds when rendering begins.
    pub load: ColorLoad,
    /// What happens to its contents when rendering ends.
    pub store: StoreOp,
}

/// The depth attachment of [`Rendering`]: mip 0, layer 0 of a texture with
/// [`TextureUsage::DEPTH`](crate::TextureUsage::DEPTH). A depth-stencil format clears its
/// stencil to 0 with [`DepthLoad::Clear`].
#[derive(Clone, Copy)]
pub struct DepthAttachment<'a> {
    /// The texture rendered into.
    pub texture: &'a Texture,
    /// What it holds when rendering begins.
    pub load: DepthLoad,
    /// What happens to its contents when rendering ends.
    pub store: StoreOp,
}

/// What [`CommandList::begin_rendering`] draws into. With no attachments the extent alone sets
/// the raster grid.
#[derive(Clone, Copy)]
pub struct Rendering<'a> {
    /// Width and height in pixels, from the origin.
    pub extent: [u32; 2],
    /// The color attachments, in the order of the pipeline's [`ColorTarget`]s.
    pub colors: &'a [ColorAttachment<'a>],
    /// The depth attachment, if any.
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

    /// The texture's width and height in pixels.
    pub fn extent(&self) -> [u32; 2] {
        let [w, h, _] = self.texture.desc().extent;
        [w, h]
    }

    /// Whether a render pass has written this target.
    pub fn is_written(&self) -> bool {
        self.clear.is_none()
    }

    /// Opens a render pass on this target: clears it on the first pass and loads it (after a
    /// [`Stages::COLOR_OUT`] to [`Stages::COLOR_OUT`] barrier) on later passes. End the pass with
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
    /// The task stage, which launches the mesh workgroups; `None` launches them straight from
    /// the draw.
    pub task: Option<ShaderStage<'a>>,
    /// The mesh stage, which writes vertices and primitives.
    pub mesh: ShaderStage<'a>,
    /// `None`: no pixel stage; only depth is written.
    pub pixel: Option<ShaderStage<'a>>,
    /// Color targets in attachment order.
    pub colors: &'a [ColorTarget],
    /// The depth target, if any.
    pub depth: Option<DepthTarget>,
    /// Rasterizer state.
    pub raster: RasterState,
    /// Rasterization samples per pixel: 1, or a power of two up to 16 for pipelines with no
    /// targets.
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
    /// Each three vertices form a triangle.
    #[default]
    TriangleList,
    /// Each vertex after the second forms a triangle with the two before it.
    TriangleStrip,
}

/// A vertex/pixel pipeline. The shaders read their inputs through the draw's root pointer.
#[derive(Clone, Copy, Debug)]
pub struct VertexPipelineDesc<'a> {
    /// The vertex stage.
    pub vertex: ShaderStage<'a>,
    /// `None` writes only depth.
    pub pixel: Option<ShaderStage<'a>>,
    /// How the draw's vertices form triangles.
    pub topology: PrimitiveTopology,
    /// Color targets in attachment order.
    pub colors: &'a [ColorTarget],
    /// The depth target, if any.
    pub depth: Option<DepthTarget>,
    /// Rasterizer state.
    pub raster: RasterState,
    /// Rasterization samples per pixel: 1, or a power of two up to 16 for pipelines with no
    /// targets.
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
