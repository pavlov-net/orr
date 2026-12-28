//! Shading networks, as UsdShade and MaterialX documents author them, mapped onto
//! [`Material`] and its textures.
//!
//! Three surfaces map:
//! - MaterialX `open_pbr_surface`, input for field: `base_metalness` is `metalness`,
//!   `base_diffuse_roughness` `diffuse_roughness`, `specular_roughness_anisotropy`
//!   `specular_anisotropy`, `geometry_thin_walled` `thin_walled`, `thin_film_thickness`
//!   (micrometers) the field in nanometers, `coat_roughness_anisotropy` `coat_anisotropy`, and
//!   every other input the field of its name. `geometry_coat_normal` reads as `geometry_normal`
//!   does, and a `normalmap` `space` of `object` in either states directions in the mesh's space,
//!   which turn with what places it and with a transform an importer bakes into the mesh
//!   ([`Material::object_frame`]), but not with a skin's joints, which warns.
//!   `geometry_tangent` and `geometry_coat_tangent` take, past `normalize` nodes, a `tangent`
//!   node, the mesh's, a texture of a direction in the tangent plane, or a `rotate3d` of either
//!   about the normal the layer shades with by a constant multiple of 90 degrees, which sets the
//!   layer's rotation; any other warns and reads the mesh's. That normal is what `geometry_normal` or
//!   `geometry_coat_normal` reads, by default a `normal` node in `world` space. `rotate3d` turns
//!   the same way about the normal everywhere, where the rotation turns toward the bitangent,
//!   which mirrored uvs flip, so a turn by another angle warns too: a turn and its opposite name
//!   one line only at multiples of 90 degrees. The base and the coat each follow the uv set the
//!   `index` of their `tangent` nodes names. Mesh tangents hold one of the two, and a coat on
//!   another set takes its tangent from the triangle's uvs. A `geometry_opacity` below 1 or
//!   textured blends, as the linear presence weight OpenPBR defines.
//! - `UsdPreviewSurface`, mapped like glTF metallic-roughness: `diffuseColor` is
//!   `base_color`, `metallic`, `roughness`, `ior` and `emissiveColor` (read as nits) their
//!   fields, `clearcoat` and `clearcoatRoughness` the coat at `ior`, and `normal` and
//!   `displacement` their textures, a constant reading a solid image ([`solid_image`]).
//!   `occlusion` isn't read: a path tracer computes it. `opacityThreshold` above 0 alpha-tests
//!   `opacity` at it; otherwise `opacityMode` `presence` blends an opacity below 1 or textured,
//!   and `transparent` makes the rest of it thin-walled transmission, which leaves specular and
//!   emission at full weight. The specular workflow's `specularColor` is F0, with `ior` left to
//!   refraction and the coat. These hold UsdPreviewSurface's model until the cook converts them
//!   to OpenPBR's (`ShadingModel::Preview` and `PreviewSpecular`), once the textures' facts are
//!   known:
//!
//!   | UsdPreviewSurface | OpenPBR | Given up |
//!   | --- | --- | --- |
//!   | Dielectric reflection from F0 to white at grazing, Schlick's curve between | The IOR's Fresnel | |
//!   | The layer below keeps what the largest channel of the specular reflection leaves | OpenPBR's albedo scaling, per channel | |
//!   | A metal reflects its base color at every angle | OpenPBR's metal, whose edge whitens | The flat metal |
//!   | The coat shades on the base's normal, normal map included, and takes nothing from the base's IOR or roughness | The normal map binds the coat's normal too (a second copy of it); OpenPBR's coat moves the base's IOR and widens its roughness | A decal's normal under the coat |
//!   | `specularColor` is F0 | `specular_weight` is the largest F0 the material reads, its texture's texels included, over the IOR's F0, and `specular_color` what each channel and texel holds of that; an `ior` of 1, whose F0 no weight scales, becomes the largest F0's | A white edge where F0 is below the largest; the tint of what a thin wall's back face reflects; a textured `ior`'s F0, which the weight scales as if it were the field's |
//!
//! - MaterialX `surface` with a `chiang_hair_bsdf` on its `bsdf`, which shades curves
//!   ([`Material::hair`]). The tints, `ior` and each `roughness_*` are constants of their names in
//!   [`Hair`], a `chiang_hair_roughness` giving the roughness too, and `cuticle_angle` its `tilt`.
//!   `absorption_coefficient` is a constant, or `chiang_hair_absorption_from_color`, whose `color`
//!   becomes `base_color` and may vary, or a constant `deon_hair_absorption_from_melanin`. Either
//!   constant becomes the `base_color` that absorbs as much, a color, so it converts between
//!   primaries as one. A strand's direction and normal are the curve's: `normal` and
//!   `curve_direction` have no field, nor do the surface's `edf` and an `opacity` other than 1.
//!
//! An input is a constant, or reads a texture through these nodes: MaterialX `image` and
//! `tiledimage` (with `texcoord`, `geompropvalue` and `place2d` on their coordinates,
//! `extract`, `separate2`, `separate3` or `separate4` picking a channel, `extract` a row of a
//! constant matrix, `convert` between scalar, vector and color types, `normalmap` under
//! `geometry_normal`), and `UsdUVTexture` (with
//! `UsdPrimvarReader_float2` and `UsdTransform2d` on `st`, whose default is the constant
//! (0, 0)). `constant` and `dot` nodes
//! pass on what they read to MaterialX nodes. A primvar reader, or a `geompropvalue` or `geomcolor`
//! off a coordinate, gives the value of a primvar constant over the mesh, and its `fallback` or
//! `default` where the mesh has no such primvar. One that varies over the mesh takes channels of
//! the mesh's vertex color stream, four between all that one material reads, and multiplies its
//! input's texture or stands in for it ([`VertexRead`]); `geomcolor` reads `displayColor`, or
//! with no mesh to ask the stream as it stands, and at any `index` but 0 a color no mesh holds,
//! which is 0. An `ifgreater` or `ifgreatereq` that compares a `facingratio` keeping its sign
//! (`faceforward` false) with the value that parts front from back (0, or 1 inverted) reads its
//! front's input on the front of two-sided geometry and the other on the back, so such a
//! material maps once per [`Face`], the back as a material of its own, as a
//! `backsurfaceshader` does; the boolean form is true on the face that would take `in1`. Any
//! other node fails the import, naming it, as does a connection cycle. A primvar reader or
//! `geompropvalue` on a coordinate gives a primvar constant over the mesh, or its `fallback` or
//! `default` where the mesh has none, at every point, as an unconnected `place2d` reads 0, 0. A
//! primvar that varies over the mesh and is neither uv set takes the place of one the material
//! doesn't read ([`settle_uv_sets`]); more than the two sets hold fail the import. Textures go to
//! the material's slots. OpenPBR's interior medium is homogeneous and its parameters vary by uv,
//! so a texture of `transmission_depth`, `transmission_scatter`,
//! `transmission_scatter_anisotropy`, dispersion or `transmission_color` under a depth above 0
//! reads where a path enters the medium.
//! A texture value multiplies the field, which takes the reader's scale
//! (`UsdUVTexture` `scale`; 1 otherwise); a bias folds scale and bias into the texels
//! ([`TexRef::remap`]) and leaves the field 1, or for a color what each channel reaches past 1.
//! The field tints a color's texels channel by channel in their primaries, so a color's scale
//! that differs between its channels stays in the field only where the texels hold the file's
//! channels unmixed; where a matrix or profile mixes them it folds into the texels too, and the
//! field holds the most any channel reaches past 1, the same in each. Normals read
//! `scale * t + bias` per axis; a pair of the form `s (2 t - 1)` is the tangent-space encoding at
//! strength `s`. A `normalmap` decodes the reader's `v` as `2 v - 1`, where such a
//! pair with `s` other than 0 is the encoding stated, not a second decode. Both hold as far as the
//! image's format can hold what they state. A `convert` copies its input's first channels, reads
//! 0 in a channel past them, or 1 in the fourth, and copies a scalar to every channel, which only
//! a constant can: a slot reads each channel of a texture from its own, and the vertex color
//! stream's channels as they stand. On a texture it acts on the reader's channels, as a pick
//! does, and what it fills is a scale of 0 plus the fill. Coordinate nodes set each
//! slot's `Material::uv_transforms`, conjugated by the flip of t between st and the cook's
//! top-left uvs.
//!
//! A value that states a [`Unit`] converts to meters or degrees. Without one, `transmission_depth`
//! and `subsurface_radius` are in centimeters and `thin_film_thickness` in micrometers, as OpenPBR
//! states them, whatever the scene's unit. Depths and radii are world space lengths, so no object
//! scale enters them. Both kinds of `displacement` are not OpenPBR inputs, and neither
//! UsdPreviewSurface ("Displacement in the direction of the normal") nor MaterialX's
//! `displacement` node names a space for them. They are lengths of the mesh's own space, in the
//! scene's length unit ([`Host::meters_per_unit`]), to which a stated unit converts, so they scale
//! with the object, as Cycles, Karma, RenderMan and Blender read them; Hydra Storm reads a world
//! length instead. An importer that bakes a transform into a mesh gives the mesh's section its
//! frame ([`orr_pack::mesh::Frame`]), which the heights pass through.
//!
//! A texture whose file can't be read, or which names none, reads what its node states for that
//! everywhere: `UsdUVTexture` `fallback`, default (0, 0, 0, 1), taking the texture's place in
//! `scale * t + bias`, or `image` and `tiledimage` `default`, default 0. Those values are linear
//! and take no decoding. One that is no constant reads as that default there, and a `default`
//! past the edges under `constant` fails.
//!
//! A file name holding a tile token is a set of images, one to each unit square of st
//! ([`crate::texture::tiles`]). Those values are what a square with no tile reads, as a point there
//! names a file that isn't. A token, not an address mode, picks the tile: the whole parts of st
//! name a point's square, and the point reads that square's tile clamped at the tile's edges,
//! whatever `wrapS`, `wrapT`, `uaddressmode` or `vaddressmode` state. Neither specification says
//! what an address mode does to a set. The reference readers agree that the whole parts of st pick
//! the tile and that a square past the set's tiles or with no tile reads as a missing texture, and
//! differ only at a tile's edges: USD's Storm samples every set with clamp, as "wrap modes such as
//! repeat or mirror do not make sense for udim", and the cook reads sets as Storm does, while
//! OpenImageIO, which MaterialX's OSL shaders read textures through, applies the wrap mode within
//! the tile alone.
//!
//! A `UsdUVTexture` reads as an authored `sourceColorSpace` says, `auto` included; without one,
//! as the color space USD gives its file (`colorSpace` metadata, or `UsdColorSpaceAPI` above it),
//! else as `auto`. A MaterialX image of a color type reads as its `colorspace` names;
//! [`crate::texture::color`] has what each rule does. An unknown `colorspace` warns and reads as
//! "data". A channel picked from a color image takes the space's curve and none of its primaries:
//! a renderer working in the document's space would read the channel as it stands. So do the
//! channels a `convert` takes through a type that isn't a color.
//!
//! A network's colors are linear Rec.709, which MaterialX and UsdShade values convert to from
//! their spaces and which primvars and fallbacks hold; the mapped material holds them in linear
//! Rec.2020. `subsurface_radius_scale` is a color3, whose authored values MaterialX translates
//! like any color's ("implementations are expected to translate those color values"), so it
//! converts with them; its nodedef default names no color space and stands as stated.

use std::collections::{BTreeMap, HashMap};
use std::sync::LazyLock;

use orr_math::{DAffine2, DVec2};
use orr_pack::material::{Hair, Material, filter, slot};

use crate::shading_model::ShadingModel;
use crate::texture::Wrap;
use crate::texture::color::{ImageColor, Space};
use crate::texture::material::{ImageData, ImageFile, ImageRules, MaterialTextures, TexRef};

/// A shading network: nodes and the connections between their inputs and outputs.
#[derive(Default)]
pub(crate) struct Network {
    pub(crate) nodes: Vec<Node>,
    /// Geometric properties a document defines as a uv set, by name.
    pub(crate) uv_sets: HashMap<String, u8>,
}

pub(crate) struct Node {
    /// Prim path or document name, for messages.
    pub(crate) name: String,
    /// MaterialX category (`image`, `open_pbr_surface`) or UsdShade id (`UsdUVTexture`).
    pub(crate) kind: String,
    /// MaterialX output type (`float`, `color3`); empty for UsdShade nodes.
    pub(crate) ty: String,
    /// The MaterialX type of a `convert` node's input `in`, which with [`Self::ty`] picks its
    /// definition; empty for other nodes.
    pub(crate) in_ty: String,
    pub(crate) inputs: BTreeMap<String, Input>,
}

pub(crate) enum Input {
    Value(Vec<f32>, Unit),
    Text(String),
    /// A file input: an image of the scene, its authored color space and the unit of its values.
    Image {
        image: usize,
        color_space: Option<String>,
        unit: Unit,
    },
    Connect {
        node: usize,
        output: String,
    },
}

/// The unit a value states.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum Unit {
    Unstated,
    /// Meters per unit.
    Distance(f64),
    /// Degrees per unit.
    Angle(f64),
}

impl Unit {
    /// `v` in the scene's unit of this type.
    fn scene(self, v: f32) -> f32 {
        match self {
            Self::Unstated => v,
            Self::Distance(s) | Self::Angle(s) => scaled(v, s),
        }
    }
}

fn scaled(v: f32, by: f64) -> f32 {
    (f64::from(v) * by) as f32
}

/// Meters per unit of an `open_pbr_surface` length that states no unit: OpenPBR's centimeter.
const SURFACE_LENGTH: f64 = 0.01;

/// What a `constant` or `dot` without a value reads.
static ZERO: LazyLock<Input> = LazyLock::new(|| Input::Value(vec![0.0], Unit::Unstated));

/// What a matrix `constant` or `dot` without a value reads: its nodedef's identity.
static IDENTITY33: LazyLock<Input> = LazyLock::new(|| identity(3));
static IDENTITY44: LazyLock<Input> = LazyLock::new(|| identity(4));

fn identity(n: usize) -> Input {
    let cell = |i| if i % (n + 1) == 0 { 1.0 } else { 0.0 };
    Input::Value(Vec::from_fn(n * n, cell), Unit::Unstated)
}

fn is_pick(node: &Node) -> bool {
    matches!(
        node.kind.as_str(),
        "extract" | "separate2" | "separate3" | "separate4"
    )
}

/// Whether `node` is an `extract` of a matrix's row, whose output type tells it from one of a
/// float channel.
fn gives_row(node: &Node) -> bool {
    node.kind == "extract" && matches!(node.ty.as_str(), "vector3" | "vector4")
}

/// The channel an output of a pick names: `separate` nodes' `outr` and `outx`, `UsdUVTexture`'s
/// `r`.
fn output_channel(out: &str) -> Option<u8> {
    match out {
        "outr" | "outx" | "r" => Some(0),
        "outg" | "outy" | "g" => Some(1),
        "outb" | "outz" | "b" => Some(2),
        "outa" | "outw" | "a" => Some(3),
        _ => None,
    }
}

/// What a channel of a value reads.
#[derive(Copy, Clone, PartialEq)]
enum Reads {
    /// A channel of the input.
    Channel(usize),
    Constant(f32),
}

/// What channel `c` of a `convert` of an input of `from` channels reads. Nodes `convert`: a
/// scalar is copied "to all channels of the output"; of a vector or color the first channels are
/// copied, and "additional channels are populated with 0, aside from the fourth channel which is
/// populated with 1".
fn converted(from: usize, c: usize) -> Reads {
    match c {
        _ if from == 1 => Reads::Channel(0),
        c if c < from => Reads::Channel(c),
        3 => Reads::Constant(1.0),
        _ => Reads::Constant(0.0),
    }
}

/// What `input` reads past `constant` and `dot` nodes, which pass a value on unchanged. A ring
/// of them leaves a connection.
pub(crate) fn through<'n>(net: &'n Network, mut input: &'n Input) -> &'n Input {
    for _ in 0..net.nodes.len() {
        let Input::Connect { node, .. } = input else {
            break;
        };
        let node = &net.nodes[*node];
        let name = match node.kind.as_str() {
            "constant" => "value",
            "dot" => "in",
            _ => break,
        };
        input = node.inputs.get(name).unwrap_or(match node.ty.as_str() {
            "matrix33" => &IDENTITY33,
            "matrix44" => &IDENTITY44,
            _ => &ZERO,
        });
    }
    input
}

impl Network {
    /// The primvars the network's readers name.
    pub(crate) fn primvar_reads(&self) -> Vec<String> {
        let mut names: Vec<String> = self.nodes.iter().filter_map(|n| self.read_by(n)).collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    /// Those of [`Self::primvar_reads`] whose readers give texture coordinates.
    pub(crate) fn coordinate_reads(&self) -> impl Iterator<Item = String> {
        let two = |n: &&Node| match n.kind.as_str() {
            "geompropvalue" => n.ty == "vector2",
            k => k == "UsdPrimvarReader_float2",
        };
        self.nodes
            .iter()
            .filter(two)
            .filter_map(|n| self.read_by(n))
    }

    /// The primvar reader `n` names.
    fn read_by(&self, n: &Node) -> Option<String> {
        let input = match n.kind.as_str() {
            "geomcolor" => {
                return (color_index(n) == 0.0).then(|| DISPLAY_COLOR.to_string());
            }
            "geompropvalue" => "geomprop",
            k if k.starts_with("UsdPrimvarReader_") => "varname",
            _ => return None,
        };
        match through(self, n.inputs.get(input)?) {
            Input::Text(t) if !t.is_empty() => Some(t.clone()),
            _ => None,
        }
    }
}

/// The primvar `geomcolor` reads at index 0.
const DISPLAY_COLOR: &str = "displayColor";

/// A [`TexRef::uv_set`] of this and more stands for a primvar outside the uv sets, the one of
/// that place in [`Host::reads`], until [`settle_uv_sets`] gives it a set.
const EXTRA_SETS: usize = 2;

/// Gives each primvar that the textures of `sides` read as coordinates outside the uv sets one of
/// the two sets, the second first, that neither `sides` nor `used` reads, and returns those left
/// without one, whose readers read set 0. `sides` are the faces of one surface, which share its
/// mesh's sets, `reads` is their [`Host::reads`], and `sets` holds the primvar of each set, which
/// this updates.
pub(crate) fn settle_uv_sets(
    sides: &mut [&mut MaterialTextures],
    reads: &[(String, Primvar)],
    mut used: [bool; 2],
    sets: &mut Vec<String>,
) -> Vec<String> {
    let mut extra = BTreeMap::new();
    for t in &*sides {
        // A displacement across the surface follows its texture's set, though it reads one point.
        let across = [slot::DISPLACEMENT_U, slot::DISPLACEMENT_V];
        let across = across.map(|s| t.more.get(&s).and_then(Option::as_ref));
        let moves = across.iter().any(Option::is_some);
        let moves = t.displacement.iter().filter(|_| moves);
        let read = t.refs().filter(|r| !is_fixed(&r.uv));
        for r in read.chain(across.into_iter().flatten()).chain(moves) {
            let set = usize::from(r.uv_set);
            if set >= EXTRA_SETS {
                extra.insert(set, None);
            } else {
                used[set] = true;
            }
        }
    }
    let name = |extra: usize| reads[extra - EXTRA_SETS].0.clone();
    let free = [1, 0].into_iter().filter(|&s| !used[s]);
    for ((&e, to), set) in extra.iter_mut().zip(free) {
        *to = Some(set as u8);
        if set == sets.len() {
            sets.push(name(e));
        } else {
            sets[set] = name(e);
        }
    }
    for r in sides.iter_mut().flat_map(|t| t.refs_mut()) {
        let set = usize::from(r.uv_set);
        if set >= EXTRA_SETS {
            r.uv_set = extra.get(&set).copied().flatten().unwrap_or(0);
        }
    }
    let left = extra.iter().filter(|(_, to)| to.is_none());
    left.map(|(&e, _)| name(e)).collect()
}

/// The `index` of `geomcolor` node `n`, a uniform input.
fn color_index(n: &Node) -> f32 {
    match n.inputs.get("index") {
        Some(Input::Value(v, _)) => v[0],
        _ => 0.0,
    }
}

/// What a mesh holds for a primvar a reader names.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Primvar {
    /// One of its uv sets.
    Uv(u8),
    /// One value for the whole mesh.
    Constant(Vec<f32>),
    /// Values that vary over the mesh, of `width` channels, at most the stream's four: a reader
    /// takes a wider primvar's first ones. The stream holds them over `scale` ([`stream_scale`]).
    Varying {
        width: u8,
        scale: f32,
    },
    Missing,
}

impl Primvar {
    /// Whether its values are wide enough for texture coordinates.
    pub(crate) fn holds_uvs(&self) -> bool {
        match self {
            Primvar::Uv(_) => true,
            Primvar::Constant(v) => v.len() >= 2,
            Primvar::Varying { width, .. } => *width >= 2,
            Primvar::Missing => false,
        }
    }
}

/// A primvar a material reads through the vertex color stream.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VertexRead {
    pub(crate) name: String,
    /// The stream's channel of its first value.
    pub(crate) first: u8,
    pub(crate) width: u8,
    /// What the reader gives per channel where the mesh holds no value.
    pub(crate) fallback: [f32; 4],
    /// What the stream holds its values over ([`stream_scale`]).
    pub(crate) scale: f32,
}

impl VertexRead {
    /// What it takes of element `v` of the primvar, `width` numbers: where the mesh holds none, the
    /// fallback.
    pub(crate) fn take(&self, v: Option<&[f64]>) -> [f64; 4] {
        let mut taken = [0.0; 4];
        for (k, x) in taken.iter_mut().take(self.width.into()).enumerate() {
            *x = v.map_or_else(|| f64::from(self.fallback[k]), |v| v[k]);
        }
        taken
    }

    /// Puts into the stream's channels `c` what they hold of element `v` ([`Self::take`]).
    pub(crate) fn put(&self, v: Option<&[f64]>, c: &mut [f32; 4]) {
        let taken = self.take(v);
        for k in 0..usize::from(self.width) {
            c[usize::from(self.first) + k] = (taken[k] / f64::from(self.scale)) as f32;
        }
    }
}

/// The half floats' largest value.
const HALF_MAX: f64 = 65504.0;

/// Whether the vertex color stream's half floats hold `x`.
pub(crate) fn stream_holds(x: f32) -> bool {
    half::f16::from_f32(x).is_finite()
}

/// What the vertex color stream divides values of magnitude up to `peak` by: 1 where its half
/// floats hold them, else the least power of two that brings `peak` within them, which leaves
/// every mantissa as it is and the most room below for small values. A value no `f32` field
/// reaches gets 1, for [`crate::mesh::check`] to refuse.
pub(crate) fn stream_scale(peak: f64) -> f32 {
    if peak <= HALF_MAX || peak > f64::from(f32::MAX) {
        return 1.0;
    }
    (peak / HALF_MAX).log2().ceil().exp2() as f32
}

/// The field slot `s` reads the stream through, whose channels multiply it.
fn stream_field(m: &mut Material, s: usize) -> &mut [f32] {
    match s {
        slot::BASE_COLOR => &mut m.base_color,
        slot::EMISSION => &mut m.emission_color,
        slot::SPECULAR_COLOR => &mut m.specular_color,
        slot::TRANSMISSION_COLOR => &mut m.transmission_color,
        slot::SUBSURFACE_COLOR => &mut m.subsurface_color,
        slot::FUZZ_COLOR => &mut m.fuzz_color,
        slot::COAT_COLOR => &mut m.coat_color,
        slot::OPACITY => std::slice::from_mut(&mut m.geometry_opacity),
        slot::METALNESS => std::slice::from_mut(&mut m.metalness),
        slot::ROUGHNESS => std::slice::from_mut(&mut m.specular_roughness),
        slot::SPECULAR_WEIGHT => std::slice::from_mut(&mut m.specular_weight),
        slot::TRANSMISSION => std::slice::from_mut(&mut m.transmission_weight),
        slot::COAT => std::slice::from_mut(&mut m.coat_weight),
        s => std::slice::from_mut(crate::texture::material::scalar_field(m, s)),
    }
}

/// Gives each slot of `m` that reads the stream back what `reads` hold it over: the field for a
/// slot it multiplies, which is the scale's whole effect on `m`, or a complement's own scale.
/// `m`'s fields are final by then, so a patch of one states what multiplies the primvar.
pub(crate) fn fold_stream_scales(m: &mut Material, reads: &[VertexRead]) {
    for s in 0..slot::COUNT {
        let channel = m.textures[s].vertex.wrapping_sub(1);
        let held = |r: &&VertexRead| (r.first..r.first + r.width).contains(&channel);
        let Some(scale) = reads.iter().find(held).map(|r| r.scale) else {
            continue;
        };
        if m.textures[s].vertex_complement != 0 {
            m.textures[s].vertex_complement = 1 + scale.log2() as u8;
        } else {
            stream_field(m, s).iter_mut().for_each(|f| *f *= scale);
        }
    }
}

/// What mapping asks of the scene a material lands in.
pub(crate) struct Host<'a> {
    /// The scene's length unit, which displacements are lengths of.
    pub(crate) meters_per_unit: f64,
    /// What the mesh holds for each primvar of [`Network::primvar_reads`].
    pub(crate) reads: &'a [(String, Primvar)],
    /// No mesh is at hand to ask: `geomcolor` reads whatever the vertex color stream holds.
    pub(crate) any_mesh: bool,
    /// Adds an image to the scene, unless it holds one of that name; returns its index.
    pub(crate) add: &'a mut dyn FnMut(ImageFile) -> usize,
}

/// An image of one linear color, for inputs the material reads only through a texture.
pub(crate) fn solid_image(rgb: [f32; 3]) -> ImageFile {
    let texel = rgb.map(|c| (c.clamp(0.0, 1.0) * 65535.0).round() as u16);
    let image = image::ImageBuffer::from_pixel(1, 1, image::Rgb(texel));
    let mut bytes = std::io::Cursor::new(Vec::new());
    image
        .write_to(&mut bytes, image::ImageFormat::Png)
        .expect("a PNG writes to memory");
    ImageFile {
        name: format!("solid/{texel:04x?}"),
        data: ImageData::Bytes(bytes.into_inner()),
    }
}

/// Whether a MaterialX type is one that color management covers.
pub(crate) fn is_color(ty: &str) -> bool {
    matches!(ty, "color3" | "color4")
}

/// The MaterialX category of a node definition id: `ND_image_color3` is `image`.
pub(crate) fn category(id: &str) -> &str {
    const KNOWN: &[&str] = &[
        "deon_hair_absorption_from_melanin",
        "chiang_hair_absorption_from_color",
        "chiang_hair_roughness",
        "chiang_hair_bsdf",
        "open_pbr_surface",
        "surfacematerial",
        "geompropvalue",
        "ifgreatereq",
        "facingratio",
        "geomcolor",
        "surface_unlit",
        "displacement",
        "tiledimage",
        "ifgreater",
        "normalmap",
        "bitangent",
        "tangent",
        "separate2",
        "separate3",
        "separate4",
        "normalize",
        "texcoord",
        "constant",
        "rotate3d",
        "convert",
        "extract",
        "place2d",
        "surface",
        "normal",
        "image",
        "dot",
    ];
    let Some(rest) = id.strip_prefix("ND_") else {
        return id;
    };
    KNOWN
        .iter()
        .find(|k| rest == **k || rest.strip_prefix(**k).is_some_and(|r| r.starts_with('_')))
        .copied()
        .unwrap_or(id)
}

pub(crate) struct Mapped {
    pub(crate) material: Material,
    pub(crate) textures: MaterialTextures,
    /// What `material` and `textures` are stated in.
    pub(crate) model: ShadingModel,
    /// The primvars its vertex color stream holds.
    pub(crate) vertex: Vec<VertexRead>,
    /// What the material asks for that it does not get.
    pub(crate) warnings: Vec<String>,
    /// An input picks by facing, so the back of two-sided geometry maps apart.
    pub(crate) faced: bool,
}

/// Which channels of a texture an input reads.
#[derive(Copy, Clone, PartialEq)]
enum Channels {
    Rgb,
    One(u8),
}

#[derive(Copy, Clone)]
struct Tex {
    image: usize,
    rules: ImageRules,
    channels: Channels,
    uv_set: u8,
    wrap: [Wrap; 2],
    color: ImageColor,
    file_wrap: [bool; 2],
    filter: u8,
    outside: [f32; 4],
    missing: [f32; 4],
    uv: DAffine2,
    scale: [f32; 4],
    bias: [f32; 4],
    unit: Unit,
}

fn point2(v: &[f32]) -> DVec2 {
    let at = |i: usize| v.get(i).copied().unwrap_or(0.0);
    DVec2::new(f64::from(at(0)), f64::from(at(1)))
}

impl Tex {
    fn tex_ref(&self) -> TexRef {
        TexRef {
            rg_channel: None,
            input: None,
            uv: slot_transform(self.uv),
            image: self.image,
            rules: self.rules,
            channel: self.channel() as u8,
            uv_set: self.uv_set,
            wrap: self.wrap,
            color: self.color,
            file_wrap: self.file_wrap,
            filter: self.filter,
            outside: self.outside,
            missing: self.missing,
            remap: None,
        }
    }

    /// [`Self::tex_ref`] reading `scale * t + bias` on `axes`.
    fn remapped(&self, axes: [usize; 3]) -> TexRef {
        TexRef {
            remap: Some(axes.map(|c| [self.bias[c], self.scale[c]])),
            ..self.tex_ref()
        }
    }

    /// [`Self::tex_ref`] under a `normalmap`.
    fn normalmap_ref(&self) -> TexRef {
        let axis = |c: usize| match (self.bias[c], self.scale[c]) {
            (b, s) if b == -0.5 * s && s != 0.0 => [b, s],
            (b, s) => [2.0 * b - 1.0, 2.0 * s],
        };
        TexRef {
            remap: Some(std::array::from_fn(axis)),
            ..self.tex_ref()
        }
    }

    /// The reference of a scalar input, with the field's value: the reader's scale, unless a
    /// bias folds it into the texels.
    fn scalar(&self) -> (TexRef, f32) {
        let c = self.channel();
        match self.bias[c] {
            0.0 => (self.tex_ref(), self.scale[c]),
            _ => (self.remapped([c; 3]), 1.0),
        }
    }

    fn channel(&self) -> usize {
        match self.channels {
            Channels::Rgb => 0,
            Channels::One(c) => usize::from(c),
        }
    }
}

enum Value {
    Constant(Vec<f32>, Unit),
    Texture(Tex),
    /// Channels of the vertex color stream, from `first` on.
    Vertex {
        first: u8,
        width: u8,
    },
}

/// The slot an input stands on, which a vertex color stream multiplies.
fn input_slot(input: &str) -> Option<usize> {
    Some(match input {
        "base_color" | "diffuseColor" | "color" => slot::BASE_COLOR,
        "base_weight" => slot::BASE_WEIGHT,
        "base_metalness" | "metallic" => slot::METALNESS,
        "base_diffuse_roughness" => slot::DIFFUSE_ROUGHNESS,
        "specular_weight" => slot::SPECULAR_WEIGHT,
        "specular_color" | "specularColor" => slot::SPECULAR_COLOR,
        "specular_roughness" | "roughness" => slot::ROUGHNESS,
        "specular_ior" | "ior" => slot::SPECULAR_IOR,
        "specular_roughness_anisotropy" => slot::ANISOTROPY,
        "transmission_weight" => slot::TRANSMISSION,
        "transmission_color" => slot::TRANSMISSION_COLOR,
        "subsurface_weight" => slot::SUBSURFACE_WEIGHT,
        "subsurface_color" => slot::SUBSURFACE_COLOR,
        "fuzz_weight" => slot::FUZZ_WEIGHT,
        "fuzz_color" => slot::FUZZ_COLOR,
        "fuzz_roughness" => slot::FUZZ_ROUGHNESS,
        "coat_weight" | "clearcoat" => slot::COAT,
        "coat_color" => slot::COAT_COLOR,
        "coat_roughness" | "clearcoatRoughness" => slot::COAT_ROUGHNESS,
        "coat_ior" => slot::COAT_IOR,
        "coat_darkening" => slot::COAT_DARKENING,
        "coat_roughness_anisotropy" => slot::COAT_ANISOTROPY,
        "thin_film_weight" => slot::THIN_FILM_WEIGHT,
        "thin_film_ior" => slot::THIN_FILM_IOR,
        "emission_color" | "emissiveColor" => slot::EMISSION,
        "emission_luminance" => slot::EMISSION_LUMINANCE,
        "geometry_opacity" | "opacity" => slot::OPACITY,
        _ => return None,
    })
}

/// The coordinate `at`, wherever on the mesh it is read.
fn fixed(at: DVec2) -> DAffine2 {
    DAffine2::from_cols(DVec2::ZERO, DVec2::ZERO, at)
}

/// Whether a slot reads one coordinate everywhere through its [`slot_transform`] `t`.
fn is_fixed(t: &[f32; 6]) -> bool {
    [t[0], t[1], t[3], t[4]] == [-1.0, 0.0, 0.0, -1.0]
}

/// `t`, between MaterialX coordinates, in `Material::uv_transforms` form, between uvs with the
/// cook's top-left origin.
fn slot_transform(t: DAffine2) -> [f32; 6] {
    let flip = DAffine2::from_cols(DVec2::X, -DVec2::Y, DVec2::Y);
    let t = flip * t * flip;
    let [a, d, b, e] = t.matrix2.to_cols_array();
    // Adding 0 turns -0 into 0, so equal transforms store equal bytes.
    [a - 1.0, b, t.translation.x, d, e - 1.0, t.translation.y].map(|x| x as f32 + 0.0)
}

/// Fails on a connection cycle among the nodes `roots` reach. Every later walk of the
/// connections relies on it, and none of them recurses along a chain, so a long one is safe.
fn acyclic(net: &Network, roots: impl IntoIterator<Item = usize>) -> Result<(), String> {
    #[derive(Copy, Clone, PartialEq)]
    enum Visit {
        New,
        Open,
        Done,
    }
    let upstream = |n: usize| {
        net.nodes[n].inputs.values().filter_map(|i| match i {
            Input::Connect { node, .. } => Some(*node),
            _ => None,
        })
    };
    let mut visits = vec![Visit::New; net.nodes.len()];
    for root in roots {
        if visits[root] != Visit::New {
            continue;
        }
        visits[root] = Visit::Open;
        let mut stack = vec![(root, upstream(root))];
        while let Some((n, next)) = stack.last_mut() {
            let n = *n;
            let Some(u) = next.next() else {
                visits[n] = Visit::Done;
                stack.pop();
                continue;
            };
            match visits[u] {
                Visit::Open => {
                    return Err(format!(
                        "node {} is in a connection cycle",
                        net.nodes[u].name
                    ));
                }
                Visit::New => {
                    visits[u] = Visit::Open;
                    stack.push((u, upstream(u)));
                }
                Visit::Done => {}
            }
        }
    }
    Ok(())
}

/// The face of two-sided geometry a mapping shades, where the network picks by facing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Face {
    Front,
    Back,
}

/// Maps the surface node (and an optional MaterialX `displacement` node) of `net` as `face`
/// sees it, its vertex color stream holding `vertex` already: a back reads the front's
/// primvars where the front put them.
pub(crate) fn map(
    net: &Network,
    surface: usize,
    displacement: Option<usize>,
    (face, vertex): (Face, &[VertexRead]),
    host: &mut Host<'_>,
) -> Result<Mapped, String> {
    acyclic(net, std::iter::once(surface).chain(displacement))?;
    let mut m = Mapper {
        net,
        host,
        // PS `frame:stPrimvarName` and MaterialX `Tworld` both default to the first set.
        material: Material {
            frame_uv: Material::FRAME_UV0,
            ..Material::default()
        },
        textures: MaterialTextures::default(),
        model: ShadingModel::OpenPbr,
        vertex: vertex.to_vec(),
        frames: [None; 2],
        warnings: Vec::new(),
        face,
        faced: false,
    };
    let node = &net.nodes[surface];
    match node.kind.as_str() {
        "open_pbr_surface" => m.open_pbr(surface)?,
        "UsdPreviewSurface" => {
            m.model = ShadingModel::Preview;
            m.preview(surface)?;
        }
        "surface" => m.hair(surface)?,
        k => {
            return Err(format!(
                "{}: surface {k} is not open_pbr_surface, UsdPreviewSurface or surface",
                node.name
            ));
        }
    }
    if let Some(d) = displacement {
        m.displacement(d)?;
    }
    crate::shading_model::colors_to_rec2020(&mut m.material);
    if m.source(surface, "subsurface_radius_scale").is_some() {
        let s = &mut m.material.subsurface_radius_scale;
        *s = crate::shading_model::rec2020(*s);
    }
    Ok(Mapped {
        material: m.material,
        textures: m.textures,
        model: m.model,
        vertex: m.vertex,
        warnings: m.warnings,
        faced: m.faced,
    })
}

struct Mapper<'a, 'h> {
    net: &'a Network,
    host: &'a mut Host<'h>,
    material: Material,
    textures: MaterialTextures,
    model: ShadingModel,
    vertex: Vec<VertexRead>,
    /// The uv set the [`BASE`] and [`COAT`] frames follow, where a node names one.
    frames: [Option<f32>; 2],
    warnings: Vec<String>,
    face: Face,
    /// An input picked by facing.
    faced: bool,
}

/// Indices of [`Mapper::frames`].
const BASE: usize = 0;
const COAT: usize = 1;

type Slot = fn(&mut MaterialTextures) -> &mut Option<TexRef>;

/// Slot `S` of [`MaterialTextures::more`].
fn more<const S: usize>(t: &mut MaterialTextures) -> &mut Option<TexRef> {
    t.more.entry(S).or_default()
}

impl Mapper<'_, '_> {
    fn node(&self, n: usize) -> &Node {
        &self.net.nodes[n]
    }

    /// Has `frame` follow uv set `index`, as node `n` says. One frame serves a layer's normal map
    /// and its tangent.
    fn follow(&mut self, n: usize, frame: usize, index: f32) {
        let name = &self.node(n).name;
        if index != 0.0 && index != 1.0 {
            let warning = format!("{name}: uv set {index} is past the two a mesh holds");
            self.warnings.push(warning);
            self.frames[frame].get_or_insert(0.0);
        } else if self.frames[frame].is_some_and(|set| set != index) {
            let warning =
                format!("{name}: reads another uv set than its layer's frame, which stands");
            self.warnings.push(warning);
        } else {
            self.frames[frame] = Some(index);
        }
    }

    /// The uv set of the `tangent` and `bitangent` nodes feeding `normalmap` node `map` for layer
    /// `frame`; by default `Tworld`, index 0. A frame from anything else has no field: meshes
    /// hold one tangent per vertex.
    fn normal_frame(&mut self, map: usize, frame: usize) -> Result<(), String> {
        let mut index = None;
        for (input, kind) in [("tangent", "tangent"), ("bitangent", "bitangent")] {
            let Some(source) = self.source(map, input) else {
                continue;
            };
            match source {
                Input::Connect { node, .. } if self.node(*node).kind == kind => {
                    let node = *node;
                    let i = self.float(node, "index", 0.0)?;
                    if index.is_some_and(|set| set != i) {
                        let name = &self.node(map).name;
                        self.warnings.push(format!(
                            "{name}: its bitangent reads another uv set than its tangent, which \
                             stands"
                        ));
                    }
                    index.get_or_insert(i);
                }
                _ => {
                    let name = &self.node(map).name;
                    self.warnings.push(format!(
                        "{name}: {input} is not a {kind} node; the mesh's own stands in for it"
                    ));
                }
            }
        }
        self.follow(map, frame, index.unwrap_or(0.0));
        Ok(())
    }

    /// Settles the material's frames. The mesh's tangents go to the base's frame, or to the
    /// coat's where nothing reads the base's, and the coat holds its own only where the two part.
    fn settle_frames(&mut self) {
        let m = &self.material;
        let bound = |s: usize| self.textures.more.get(&s).is_some_and(Option::is_some);
        let reads_base =
            self.frames[BASE].is_some() || m.specular_anisotropy > 0.0 || bound(slot::TANGENT);
        let reads_coat =
            self.frames[COAT].is_some() || m.coat_anisotropy > 0.0 || bound(slot::COAT_TANGENT);
        let uv = |set: Option<f32>| {
            if set == Some(1.0) {
                Material::FRAME_UV1
            } else {
                Material::FRAME_UV0
            }
        };
        let (base, coat) = (uv(self.frames[BASE]), uv(self.frames[COAT]));
        let (frame, coat_frame) = match (reads_base, reads_coat) {
            (false, true) => (coat, Material::FRAME_NORMAL_MAP),
            (true, true) if coat != base => (base, coat),
            _ => (base, Material::FRAME_NORMAL_MAP),
        };
        self.material.frame_uv = frame;
        self.material.coat_frame_uv = coat_frame;
    }

    fn input<'n>(&'n self, n: usize, name: &str) -> Option<&'n Input> {
        self.node(n).inputs.get(name)
    }

    /// What input `name` of node `n` reads past `constant` and `dot` nodes.
    fn source<'n>(&'n self, n: usize, name: &str) -> Option<&'n Input> {
        self.input(n, name).map(|i| through(self.net, i))
    }

    /// A constant input's value as authored and its unit, or `None` when unauthored.
    fn measure(&self, n: usize, name: &str) -> Result<Option<(&[f32], Unit)>, String> {
        match self.source(n, name) {
            None => Ok(None),
            Some(Input::Value(v, unit)) => Ok(Some((v, *unit))),
            Some(_) => Err(format!(
                "{}: input {name} must be a constant",
                self.node(n).name
            )),
        }
    }

    /// A constant input's value in the scene's units, or `None` when unauthored.
    fn number(&self, n: usize, name: &str) -> Result<Option<Vec<f32>>, String> {
        let converted = |(v, unit): (&[f32], Unit)| v.iter().map(|&x| unit.scene(x)).collect();
        Ok(self.measure(n, name)?.map(converted))
    }

    /// Meters per `unit` of length input `name` of node `n`.
    fn meters(&self, n: usize, name: &str, unit: Unit) -> Result<f64, String> {
        match unit {
            Unit::Unstated => Ok(self.host.meters_per_unit),
            Unit::Distance(s) => Ok(s),
            Unit::Angle(_) => Err(format!(
                "{} input {name}: a length in a unit of angle",
                self.node(n).name
            )),
        }
    }

    /// A constant angle input in degrees, 0 when unauthored. A connection brings a value here
    /// unchecked against the unit type the input declares.
    fn degrees(&self, n: usize, name: &str) -> Result<f32, String> {
        match self.measure(n, name)? {
            None => Ok(0.0),
            Some((_, Unit::Distance(_))) => Err(format!(
                "{} input {name}: an angle in a unit of length",
                self.node(n).name
            )),
            Some((v, unit)) => Ok(unit.scene(v[0])),
        }
    }

    /// A constant size input, 1 when unauthored, checked as [`Self::degrees`] is.
    fn size(&self, n: usize, name: &str) -> Result<DVec2, String> {
        if let Some((_, unit)) = self.measure(n, name)? {
            self.meters(n, name, unit)?;
        }
        self.vec2(n, name, DVec2::ONE)
    }

    fn text<'n>(&'n self, n: usize, name: &str) -> Option<&'n str> {
        match self.source(n, name) {
            Some(Input::Text(t)) => Some(t),
            _ => None,
        }
    }

    fn float(&self, n: usize, name: &str, default: f32) -> Result<f32, String> {
        Ok(self.number(n, name)?.map_or(default, |v| v[0]))
    }

    fn vec2(&self, n: usize, name: &str, default: DVec2) -> Result<DVec2, String> {
        Ok(self.number(n, name)?.map_or(default, |v| {
            let [x, y] = [v[0], v.get(1).copied().unwrap_or(v[0])];
            DVec2::new(f64::from(x), f64::from(y))
        }))
    }

    fn vec3(&self, n: usize, name: &str, default: [f32; 3]) -> Result<[f32; 3], String> {
        Ok(self.number(n, name)?.map_or(default, |v| {
            std::array::from_fn(|i| v.get(i).copied().unwrap_or(v[0]))
        }))
    }

    /// The row an `extract` node takes of a matrix on its input `in`; `None` for a node that
    /// picks a channel. Nodes `extract`: "the node extracts a row vector by index", and a matrix
    /// value lists its rows in order. An unconnected input is the nodedef's zero matrix.
    fn matrix_row(&mut self, n: usize) -> Result<Option<Value>, String> {
        let node = &self.net.nodes[n];
        if !gives_row(node) {
            return Ok(None);
        }
        let width = if node.ty == "vector3" { 3 } else { 4 };
        let index = self.float(n, "index", 0.0)?;
        if index.fract() != 0.0 || !(0.0..width as f32).contains(&index) {
            return Err(format!(
                "{}: row {index} of a matrix of {width} rows",
                node.name
            ));
        }
        let no_matrix = || format!("{}: a row of {width} reads no matrix", node.name);
        // Refusing a pick here keeps a chain of them from recursing.
        if let Some(Input::Connect { node: up, .. }) = self.source(n, "in")
            && is_pick(self.node(*up))
        {
            return Err(no_matrix());
        }
        match self.value(n, "in")? {
            None => Ok(Some(Value::Constant(vec![0.0; width], Unit::Unstated))),
            Some(Value::Constant(v, unit)) if v.len() == width * width => {
                let row = v[index as usize * width..][..width].to_vec();
                Ok(Some(Value::Constant(row, unit)))
            }
            Some(_) => Err(no_matrix()),
        }
    }

    /// The channels of the stream on input `in` of an `extract` node.
    fn components(&self, n: usize) -> Result<usize, String> {
        match self.input(n, "in") {
            None => Ok(4),
            Some(Input::Value(v, _)) if v.len() <= 4 => Ok(v.len()),
            Some(Input::Connect { node, output }) => Ok(match self.node(*node).ty.as_str() {
                "float" => 1,
                "vector2" => 2,
                "color3" | "vector3" => 3,
                "" if output == "rgb" => 3,
                _ => 4,
            }),
            Some(_) => Err(format!(
                "{}: extract reads a color or vector",
                self.node(n).name
            )),
        }
    }

    /// What input `name` of node `n` resolves to; `None` when unauthored.
    fn value(&mut self, n: usize, name: &str) -> Result<Option<Value>, String> {
        let what = format!("{} input {name}", self.node(n).name);
        let v = match self.source(n, name) {
            None => return Ok(None),
            Some(Input::Value(v, unit)) => Value::Constant(v.clone(), *unit),
            Some(Input::Text(_) | Input::Image { .. }) => {
                return Err(format!("{what}: not a number"));
            }
            Some(Input::Connect { node, output }) => {
                let (node, output) = (*node, output.clone());
                self.connected(node, &output)
                    .map_err(|e| format!("{what}: {e}"))?
            }
        };
        Ok(Some(v))
    }

    /// The value output `output` of node `n` gives.
    fn connected(&mut self, n: usize, output: &str) -> Result<Value, String> {
        let node = &self.net.nodes[n];
        match node.kind.as_str() {
            "image" | "tiledimage" => {
                let mut t = self.image(n)?;
                t.channels = match node.ty.as_str() {
                    "float" => Channels::One(0),
                    _ => Channels::Rgb,
                };
                if let Some(Input::Image {
                    color_space: Some(space),
                    ..
                }) = self.source(n, "file")
                    && is_color(&node.ty)
                    && ImageColor::named(space).is_none()
                {
                    let warning = format!("{}: colorspace {space} reads as data", node.name);
                    self.warnings.push(warning);
                }
                Ok(Value::Texture(t))
            }
            "UsdUVTexture" => {
                let mut t = self.uv_texture(n)?;
                t.channels = match output {
                    "rgb" => Channels::Rgb,
                    o => Channels::One(
                        output_channel(o).ok_or_else(|| format!("{}: no output {o}", node.name))?,
                    ),
                };
                Ok(Value::Texture(t))
            }
            "extract" | "separate2" | "separate3" | "separate4" | "convert" => {
                if node.kind == "extract"
                    && let Some(row) = self.matrix_row(n)?
                {
                    return Ok(row);
                }
                self.channels(n, output)
            }
            k if k.starts_with("UsdPrimvarReader_") => {
                let name = self.text(n, "varname").unwrap_or_default().to_string();
                self.primvar_value(n, &name, "fallback")
            }
            "geompropvalue" => {
                let name = self.text(n, "geomprop").unwrap_or_default().to_string();
                self.primvar_value(n, &name, "default")
            }
            "geomcolor" => {
                let width = match node.ty.as_str() {
                    "float" => 1,
                    "color4" => 4,
                    _ => 3,
                };
                let index = color_index(node);
                if index != 0.0 {
                    let message = format!(
                        "{}: color {index} is past the one a mesh holds; it reads 0",
                        node.name
                    );
                    self.warnings.push(message);
                    return Ok(Value::Constant(vec![0.0; width], Unit::Unstated));
                }
                if self.host.any_mesh {
                    return Ok(Value::Vertex {
                        first: 0,
                        width: width as u8,
                    });
                }
                self.primvar_value(n, DISPLAY_COLOR, "default")
            }
            "ifgreater" | "ifgreatereq" => {
                let branch = self.facing_branch(n)?;
                self.faced = true;
                // The boolean form has no branches: it is the comparison, true where `in1`
                // would be taken.
                if node.ty == "boolean" {
                    let picked = if branch == "in1" { 1.0 } else { 0.0 };
                    return Ok(Value::Constant(vec![picked], Unit::Unstated));
                }
                let width = self.converted_width(n, &self.node(n).ty)?;
                Ok(self
                    .value(n, branch)?
                    .unwrap_or_else(|| Value::Constant(vec![0.0; width], Unit::Unstated)))
            }
            k => Err(format!(
                "node {} ({k}) is not a constant, image or texture channel pick",
                node.name
            )),
        }
    }

    /// The input of `ifgreater` or `ifgreatereq` node `n` that [`Self::face`] takes, where it
    /// compares a `facingratio` with the value that parts the faces. MaterialX's `facingratio`
    /// (`NG_facingratio_float`) is `-dot(Vworld, Nworld)`, the view direction running from the
    /// eye, so with `faceforward` false it is above 0 on the front and below it on the back;
    /// `invert` gives 1 less it, which parts them at 1 the other way round. `ifgreater` takes
    /// `in1` where `value1` exceeds `value2` (`ifgreatereq` where it reaches it, which differs
    /// only edge on). A ratio of other inputs, one that faces forward (its absolute value) or a
    /// comparison with any other value picks by view as well as face, which no material holds.
    fn facing_branch(&self, n: usize) -> Result<&'static str, String> {
        let node = self.node(n);
        let fail = |why: &str| format!("node {} ({}) {why}", node.name, node.kind);
        let facing = |name: &str| match self.source(n, name) {
            Some(Input::Connect { node, .. }) if self.node(*node).kind == "facingratio" => {
                Some(*node)
            }
            _ => None,
        };
        // MaterialX: value1 defaults to 1, value2 to 0.
        let constant = |name: &str, default: f32| {
            let held = self.measure(n, name)?;
            Ok::<_, String>(held.map_or(Some(default), |(v, _)| (v.len() == 1).then(|| v[0])))
        };
        let (ratio, on_value1, other) = match (facing("value1"), facing("value2")) {
            (Some(r), None) => (r, true, constant("value2", 0.0)?),
            (None, Some(r)) => (r, false, constant("value1", 1.0)?),
            _ => return Err(fail("compares other than a facingratio with a constant")),
        };
        for input in ["viewdirection", "normal"] {
            if self.source(ratio, input).is_some() {
                return Err(format!(
                    "node {}: a facingratio of an authored {input} picks by more than the face",
                    self.node(ratio).name
                ));
            }
        }
        let flag = |name: &str, default: bool| {
            let held = self.measure(ratio, name)?;
            Ok::<_, String>(held.map_or(default, |(v, _)| v.first().is_some_and(|&x| x != 0.0)))
        };
        if flag("faceforward", true)? {
            return Err(format!(
                "node {}: a facingratio that faces forward tells no face from the other",
                self.node(ratio).name
            ));
        }
        let invert = flag("invert", false)?;
        let parting = if invert { 1.0 } else { 0.0 };
        if other != Some(parting) {
            return Err(fail(&format!(
                "compares a facingratio with other than {parting}, which picks by view"
            )));
        }
        // The front takes in1 where the ratio is value1 and grows toward the front, or is value2
        // and grows toward the back.
        let front_in1 = on_value1 != invert;
        Ok(match (self.face == Face::Front) == front_in1 {
            true => "in1",
            false => "in2",
        })
    }

    /// The channel of its input that pick node `n` gives on `output`.
    fn picked(&self, n: usize, output: &str) -> Result<usize, String> {
        let node = self.node(n);
        let width = match node.kind.as_str() {
            "extract" => {
                let width = self.components(n)?;
                let index = self.float(n, "index", 0.0)?;
                if index.fract() != 0.0 || !(0.0..width as f32).contains(&index) {
                    return Err(format!(
                        "{}: index {index} of a stream of {width} channels",
                        node.name
                    ));
                }
                return Ok(index as usize);
            }
            "separate2" => 2,
            "separate3" => 3,
            _ => 4,
        };
        output_channel(output)
            .map(usize::from)
            .filter(|c| *c < width)
            .ok_or_else(|| format!("{}: no output {output}", node.name))
    }

    /// Output `output` of `n`, a channel pick or a `convert`, and of the chain of them feeding it,
    /// which compose into one map from the channels of the chain's output to those of what feeds
    /// it, or to constants. Walking the chain rather than recursing along it keeps a long one off
    /// the stack.
    fn channels(&mut self, n: usize, output: &str) -> Result<Value, String> {
        let name = self.node(n).name.clone();
        let mut map: Vec<Reads> = match self.node(n).kind.as_str() {
            "convert" => (0..self.converted_width(n, &self.node(n).ty)?)
                .map(Reads::Channel)
                .collect(),
            _ => vec![Reads::Channel(0)],
        };
        let (mut at, mut output) = (n, output.to_string());
        let mut nonzero = false;
        // Whether the chain takes a color's channels through a type that isn't a color.
        let mut numbers = false;
        loop {
            let node = self.node(at);
            if node.kind == "convert" {
                let from = self.converted_width(at, &node.in_ty)?;
                nonzero |= node.ty == "boolean";
                numbers |= !is_color(&node.ty) || !is_color(&node.in_ty);
                for r in &mut map {
                    if let Reads::Channel(c) = *r {
                        *r = converted(from, c);
                    }
                }
            } else {
                let c = self.picked(at, &output)?;
                for r in &mut map {
                    if let Reads::Channel(_) = r {
                        *r = Reads::Channel(c);
                    }
                }
            }
            let Some(Input::Connect {
                node: up,
                output: up_output,
            }) = self.source(at, "in")
            else {
                break;
            };
            let up_node = self.node(*up);
            if up_node.kind != "convert" && (!is_pick(up_node) || gives_row(up_node)) {
                break;
            }
            // A picked channel holds none to pick, though a matrix's row holds several.
            if is_pick(up_node) && is_pick(self.node(at)) {
                return Err(format!(
                    "{}: picks a channel of a single channel",
                    self.node(at).name
                ));
            }
            (at, output) = (*up, up_output.clone());
        }
        let boolean = |v: Vec<f32>| -> Vec<f32> {
            if nonzero {
                v.into_iter()
                    .map(|x| f32::from(u8::from(x != 0.0)))
                    .collect()
            } else {
                v
            }
        };
        let read = |v: &[f32], r: &Reads| match *r {
            Reads::Channel(c) => v.get(c).copied().unwrap_or(0.0),
            Reads::Constant(k) => k,
        };
        // Constants alone read nothing of the input.
        if map.iter().all(|r| matches!(r, Reads::Constant(_))) {
            let v = map.iter().map(|r| read(&[], r)).collect();
            return Ok(Value::Constant(boolean(v), Unit::Unstated));
        }
        // Whether each channel reads its own channel of the input, or a constant.
        let in_place = map
            .iter()
            .enumerate()
            .all(|(i, r)| matches!(*r, Reads::Constant(_)) || *r == Reads::Channel(i));
        let copies = || {
            format!(
                "{name}: copies a channel of a texture to others, which a slot reads only from \
                 their own"
            )
        };
        match self.value(at, "in")? {
            None => {
                let v = map.iter().map(|r| read(&[], r)).collect();
                Ok(Value::Constant(boolean(v), Unit::Unstated))
            }
            Some(Value::Constant(v, unit)) => {
                let v = map.iter().map(|r| read(&v, r)).collect();
                Ok(Value::Constant(boolean(v), unit))
            }
            Some(_) if nonzero => Err(format!(
                "{name}: a boolean of a value that varies over the surface"
            )),
            Some(Value::Texture(mut t)) if t.channels == Channels::Rgb => match map[..] {
                [Reads::Channel(c)] => {
                    t.channels = Channels::One(c as u8);
                    Ok(Value::Texture(t))
                }
                _ if in_place => {
                    if numbers {
                        t.color = t.color.channels();
                    }
                    for (c, r) in map.iter().enumerate() {
                        if let Reads::Constant(k) = *r {
                            t.scale[c] = 0.0;
                            t.bias[c] = k;
                        }
                    }
                    Ok(Value::Texture(t))
                }
                _ => Err(copies()),
            },
            // A scalar's convert reads it in every channel, so a single one is the scalar.
            Some(Value::Texture(t))
                if map[..] == [Reads::Channel(0)] && self.node(at).kind == "convert" =>
            {
                Ok(Value::Texture(t))
            }
            Some(Value::Texture(_)) if map.len() == 1 => Err(format!(
                "{name}: picks a channel of nothing a texture holds"
            )),
            Some(Value::Texture(_)) => Err(copies()),
            Some(Value::Vertex { first, width }) => match map[..] {
                [Reads::Channel(c)] if c < usize::from(width) => Ok(Value::Vertex {
                    first: first + c as u8,
                    width: 1,
                }),
                _ if map.iter().enumerate().all(|(i, r)| *r == Reads::Channel(i))
                    && map.len() <= usize::from(width) =>
                {
                    Ok(Value::Vertex {
                        first,
                        width: map.len() as u8,
                    })
                }
                _ => Err(format!(
                    "{name}: reads the vertex color stream other than as its channels stand"
                )),
            },
        }
    }

    /// The channels of MaterialX type `ty` on `convert` node `n`.
    fn converted_width(&self, n: usize, ty: &str) -> Result<usize, String> {
        match ty {
            "float" | "integer" | "boolean" => Ok(1),
            "vector2" => Ok(2),
            "color3" | "vector3" => Ok(3),
            "color4" | "vector4" => Ok(4),
            _ => {
                let node = self.node(n);
                Err(format!(
                    "{}: converts {} to {}, which no input reads",
                    node.name, node.in_ty, node.ty
                ))
            }
        }
    }

    /// What the mesh holds for primvar `name`.
    fn held(&self, name: &str) -> Primvar {
        let read = self.host.reads.iter().find(|r| r.0 == name);
        read.map_or(Primvar::Missing, |r| r.1.clone())
    }

    /// The value of primvar `name` to reader `n`, whose input `missing` stands in where the mesh
    /// holds none.
    fn primvar_value(&mut self, n: usize, name: &str, missing: &str) -> Result<Value, String> {
        match self.held(name) {
            Primvar::Constant(v) => Ok(Value::Constant(v, Unit::Unstated)),
            Primvar::Missing => Ok(Value::Constant(
                self.number(n, missing)?.unwrap_or_else(|| vec![0.0; 4]),
                Unit::Unstated,
            )),
            Primvar::Uv(_) => Err(format!(
                "{}: {name} is a uv set, which only texture coordinates read",
                self.node(n).name
            )),
            Primvar::Varying { width, scale } => {
                let fallback = self.fallback(n, missing);
                let first = self.vertex_channels(n, name, width, scale, fallback)?;
                Ok(Value::Vertex { first, width })
            }
        }
    }

    /// What input `missing` of reader `n` gives each channel of an element a mesh doesn't hold:
    /// a single number all of them, as a float `default` does for an image.
    fn fallback(&mut self, n: usize, missing: &str) -> [f32; 4] {
        match self.number(n, missing) {
            Ok(None) => [0.0; 4],
            Ok(Some(v)) if v.len() == 1 => [v[0]; 4],
            Ok(Some(v)) => std::array::from_fn(|i| v.get(i).copied().unwrap_or(0.0)),
            Err(e) => {
                self.warnings.push(format!("{e}; 0 stands in for it"));
                [0.0; 4]
            }
        }
    }

    /// The first channel of the vertex color stream that holds primvar `name`, with `fallback`
    /// where the mesh holds none of it.
    fn vertex_channels(
        &mut self,
        n: usize,
        name: &str,
        width: u8,
        scale: f32,
        fallback: [f32; 4],
    ) -> Result<u8, String> {
        let same = |r: &&VertexRead| r.name == name && r.width == width;
        let exact = |r: &&VertexRead| same(r) && r.fallback == fallback;
        if let Some(r) = self.vertex.iter().find(exact) {
            return Ok(r.first);
        }
        let first = self.vertex.iter().map(|r| r.width).sum::<u8>();
        if first + width > 4 {
            if let Some(first) = self.vertex.iter().find(same).map(|r| r.first) {
                let reader = &self.node(n).name;
                self.warnings.push(format!(
                    "{reader}: no channel is left for its fallback, so {name} reads another \
                     reader's"
                ));
                return Ok(first);
            }
            return Err(format!(
                "{}: {name} takes {width} channels of the vertex color stream's 4, {first} of \
                 which other primvars of the material hold",
                self.node(n).name
            ));
        }
        self.vertex.push(VertexRead {
            name: name.to_string(),
            first,
            width,
            fallback,
            scale: scale.max(stream_scale(
                fallback.iter().fold(0.0, |p, &x| p.max(f64::from(x.abs()))),
            )),
        });
        Ok(first)
    }

    /// Input `input` of `n` multiplied by channels of the vertex color stream from `first` on.
    fn vertex_slot(&mut self, n: usize, input: &str, first: u8) -> Result<(), String> {
        let s = input_slot(input).ok_or_else(|| {
            format!(
                "{} input {input} varies over the mesh, which no slot reads",
                self.node(n).name
            )
        })?;
        self.material.textures[s].vertex = first + 1;
        Ok(())
    }

    /// A MaterialX `image` or `tiledimage` node, its channels left for the caller.
    fn image(&mut self, n: usize) -> Result<Tex, String> {
        let (image, color_space, unit) = match self.source(n, "file") {
            Some(Input::Image {
                image,
                color_space,
                unit,
            }) => (*image, color_space.clone(), *unit),
            None => (self.no_file(n), None, Unit::Unstated),
            Some(_) => return Err(format!("{}: file is not a filename", self.node(n).name)),
        };
        let node = &self.net.nodes[n];
        let wrap = |mode: Option<&str>| match mode {
            None | Some("periodic") => Ok(Wrap::Repeat),
            Some("clamp") => Ok(Wrap::Clamp),
            Some("constant") => Ok(Wrap::Constant),
            Some("mirror") => Ok(Wrap::Mirror),
            Some(m) => Err(format!("{}: address mode {m}", node.name)),
        };
        let wrap = [
            wrap(self.text(n, "uaddressmode"))?,
            wrap(self.text(n, "vaddressmode"))?,
        ];
        // Color management covers color types, and a document without a space has none.
        let color = color_space
            .as_deref()
            .filter(|_| is_color(&node.ty))
            .and_then(ImageColor::named)
            .unwrap_or(ImageColor::Data);
        // Past the edges under `constant` the default must read; where only a missing file would
        // need it, one that isn't a constant gives the zero of no default.
        let default = match self.number(n, "default") {
            Err(e) if wrap.contains(&Wrap::Constant) => return Err(e),
            d => d.unwrap_or_default().unwrap_or_default(),
        };
        // A float default holds whichever channel of the file a slot reads.
        let missing = match default[..] {
            [v] => [v; 4],
            ref v => std::array::from_fn(|i| v.get(i).copied().unwrap_or(0.0)),
        };
        let outside = if wrap.contains(&Wrap::Constant) {
            missing
        } else {
            [0.0; 4]
        };
        let filter = match self.text(n, "filtertype") {
            Some("closest") => filter::MAG_NEAREST | filter::MIN_NEAREST | filter::MIP_NEAREST,
            _ => 0,
        };
        let (uv_set, mut uv) = self.texcoord(n, "texcoord", (0, DAffine2::IDENTITY))?;
        if node.kind == "tiledimage" {
            let tiling = self.vec2(n, "uvtiling", DVec2::ONE)?;
            let offset = self.vec2(n, "uvoffset", DVec2::ZERO)?;
            let image = self.size(n, "realworldimagesize")?;
            let tile = self.size(n, "realworldtilesize")?;
            uv = DAffine2::from_scale(tile / image)
                * DAffine2::from_translation(-offset)
                * DAffine2::from_scale(tiling)
                * uv;
        }
        Ok(Tex {
            image,
            rules: ImageRules::MaterialX,
            channels: Channels::Rgb,
            uv_set,
            wrap,
            color,
            file_wrap: [false; 2],
            filter,
            outside,
            missing,
            uv,
            scale: [1.0; 4],
            bias: [0.0; 4],
            unit,
        })
    }

    /// A `UsdUVTexture` node, its channels left for the caller.
    fn uv_texture(&mut self, n: usize) -> Result<Tex, String> {
        let (image, color_space) = match self.node(n).inputs.get("file") {
            Some(Input::Image {
                image, color_space, ..
            }) => (*image, color_space.clone()),
            None => (self.no_file(n), None),
            Some(_) => return Err(format!("{}: file is not an asset", self.node(n).name)),
        };
        let node = self.node(n);
        let wrap = |mode: Option<&str>| match mode {
            None | Some("black" | "useMetadata") => Ok(Wrap::Border),
            Some("repeat") => Ok(Wrap::Repeat),
            Some("clamp") => Ok(Wrap::Clamp),
            Some("mirror") => Ok(Wrap::Mirror),
            Some(m) => Err(format!("{}: wrap mode {m}", node.name)),
        };
        let modes = [self.text(n, "wrapS"), self.text(n, "wrapT")];
        let wrap = [wrap(modes[0])?, wrap(modes[1])?];
        let file_wrap = modes.map(|m| matches!(m, None | Some("useMetadata")));
        let stated = self.text(n, "sourceColorSpace").or(color_space.as_deref());
        let color = match stated {
            Some("sRGB") => ImageColor::Named(Space::SRGB),
            s => s.and_then(ImageColor::named).unwrap_or(ImageColor::UsdAuto),
        };
        let four = |v: Option<Vec<f32>>, d: [f32; 4]| {
            v.map_or(d, |v| {
                std::array::from_fn(|i| v.get(i).copied().unwrap_or(d[i]))
            })
        };
        let scale = four(self.number(n, "scale")?, [1.0; 4]);
        let bias = four(self.number(n, "bias")?, [0.0; 4]);
        // Only a file that can't be read needs the fallback, so one that isn't a constant gives
        // its default.
        let missing = four(
            self.number(n, "fallback").unwrap_or_default(),
            [0.0, 0.0, 0.0, 1.0],
        );
        let (uv_set, uv) = self.texcoord(n, "st", (0, fixed(DVec2::ZERO)))?;
        Ok(Tex {
            image,
            rules: ImageRules::Usd,
            channels: Channels::Rgb,
            uv_set,
            wrap,
            color,
            file_wrap,
            filter: 0,
            outside: [0.0; 4],
            missing,
            uv,
            scale,
            bias,
            unit: Unit::Unstated,
        })
    }

    /// The image of texture node `n`, which names no file.
    fn no_file(&mut self, n: usize) -> usize {
        let name = self.node(n).name.clone();
        (self.host.add)(ImageFile::unread(name, "it names no file".into()))
    }

    /// A texture of `rgb`, for a constant input read through a slot. It reads one point, and so no
    /// uv set.
    fn solid(&mut self, rgb: [f32; 3]) -> Tex {
        Tex {
            image: (self.host.add)(solid_image(rgb)),
            rules: ImageRules::Usd,
            channels: Channels::Rgb,
            uv_set: 0,
            wrap: [Wrap::Repeat; 2],
            color: ImageColor::Data,
            file_wrap: [false; 2],
            filter: 0,
            outside: [0.0; 4],
            missing: [0.0; 4],
            uv: fixed(DVec2::ZERO),
            scale: [1.0; 4],
            bias: [0.0; 4],
            unit: Unit::Unstated,
        }
    }

    /// The uv set and transform coordinate input `name` of `n` gives; `unset` when unauthored.
    fn texcoord(
        &mut self,
        n: usize,
        name: &str,
        unset: (u8, DAffine2),
    ) -> Result<(u8, DAffine2), String> {
        match self.source(n, name) {
            None => Ok(unset),
            Some(Input::Connect { node, .. }) => self.coordinates(*node),
            Some(_) => Ok((0, fixed(self.vec2(n, name, DVec2::ZERO)?))),
        }
    }

    /// The uv set and transform that give reader `n` primvar `name` as coordinates, or `None`
    /// where the mesh holds no such primvar of two numbers or more.
    fn primvar_coordinates(
        &mut self,
        n: usize,
        name: &str,
    ) -> Result<Option<(u8, DAffine2)>, String> {
        let Some(k) = self.host.reads.iter().position(|r| r.0 == name) else {
            return Ok(None);
        };
        let held = &self.host.reads[k].1;
        if !held.holds_uvs() {
            if *held != Primvar::Missing {
                self.warnings.push(format!(
                    "{}: {name} is one number wide, not a texture coordinate, so its default \
                     stands in for it",
                    self.net.nodes[n].name
                ));
            }
            return Ok(None);
        }
        Ok(Some(match held {
            Primvar::Uv(set) => (*set, DAffine2::IDENTITY),
            Primvar::Constant(v) => (0, fixed(point2(v))),
            Primvar::Missing => return Ok(None),
            Primvar::Varying { .. } => {
                let set = u8::try_from(EXTRA_SETS + k)
                    .map_err(|_| format!("{}: too many primvars", self.node(n).name))?;
                (set, DAffine2::IDENTITY)
            }
        }))
    }

    /// The uv set and transform a texture-coordinate node gives.
    fn coordinates(&mut self, mut n: usize) -> Result<(u8, DAffine2), String> {
        // The transforms walked so far, of the coordinates the next node gives.
        let mut outer = DAffine2::IDENTITY;
        loop {
            let node = &self.net.nodes[n];
            let (transform, input, unset) = match node.kind.as_str() {
                "texcoord" => {
                    return match self.float(n, "index", 0.0)? {
                        0.0 => Ok((0, outer)),
                        1.0 => Ok((1, outer)),
                        i => Err(format!(
                            "{}: texcoord index {i}; uv sets are 0 and 1",
                            node.name
                        )),
                    };
                }
                "geompropvalue" => {
                    let name = self.text(n, "geomprop").unwrap_or_default().to_string();
                    if let Some((set, uv)) = self.primvar_coordinates(n, &name)? {
                        return Ok((set, outer * uv));
                    }
                    let named = (name == "UV0").then_some(0);
                    let named = named.or_else(|| self.net.uv_sets.get(&name).copied());
                    if let Some(set) = named.filter(|s| *s < 2) {
                        return Ok((set, outer));
                    }
                    (DAffine2::IDENTITY, "default", (0, fixed(DVec2::ZERO)))
                }
                "UsdPrimvarReader_float2" => {
                    let name = self.text(n, "varname").unwrap_or_default().to_string();
                    let (set, uv) = match self.primvar_coordinates(n, &name)? {
                        Some(held) => held,
                        None => (0, fixed(self.vec2(n, "fallback", DVec2::ZERO)?)),
                    };
                    return Ok((set, outer * uv));
                }
                "place2d" => {
                    let pivot = self.vec2(n, "pivot", DVec2::ZERO)?;
                    let scale = self.vec2(n, "scale", DVec2::ONE)?;
                    let offset = self.vec2(n, "offset", DVec2::ZERO)?;
                    // MaterialX rotate2d turns clockwise by its angle in degrees.
                    let rotate =
                        DAffine2::from_angle(-f64::from(self.degrees(n, "rotate")?).to_radians());
                    let srt = self.float(n, "operationorder", 0.0)? == 0.0;
                    let to = DAffine2::from_translation(-pivot);
                    let back = DAffine2::from_translation(pivot);
                    let s = DAffine2::from_scale(scale.recip());
                    let t = DAffine2::from_translation(-offset);
                    let place = if srt {
                        back * t * rotate * s * to
                    } else {
                        back * s * rotate * t * to
                    };
                    (place, "texcoord", (0, fixed(DVec2::ZERO)))
                }
                "UsdTransform2d" => {
                    let scale = self.vec2(n, "scale", DVec2::ONE)?;
                    let rotation = f64::from(self.degrees(n, "rotation")?).to_radians();
                    let translation = self.vec2(n, "translation", DVec2::ZERO)?;
                    let t = DAffine2::from_scale_angle_translation(scale, rotation, translation);
                    (t, "in", (0, fixed(DVec2::ZERO)))
                }
                k => {
                    return Err(format!(
                        "node {} ({k}) is not a texture coordinate reader or transform",
                        node.name
                    ));
                }
            };
            outer *= transform;
            match self.source(n, input) {
                Some(Input::Connect { node, .. }) => n = *node,
                _ => {
                    let (set, uv) = self.texcoord(n, input, unset)?;
                    return Ok((set, outer * uv));
                }
            }
        }
    }

    /// A scalar field: a constant sets it, a texture sets it to the reader's scale and
    /// binds the slot.
    fn scalar(
        &mut self,
        n: usize,
        input: &str,
        field: fn(&mut Material) -> &mut f32,
        slot: Option<Slot>,
    ) -> Result<(), String> {
        match self.value(n, input)? {
            None => {}
            Some(Value::Constant(v, unit)) => *field(&mut self.material) = unit.scene(v[0]),
            Some(Value::Texture(t)) => {
                let slot = slot.ok_or_else(|| self.no_slot(n, input))?;
                if t.channels == Channels::Rgb {
                    return Err(format!(
                        "{} input {input}: a scalar reads one channel",
                        self.node(n).name
                    ));
                }
                let (r, value) = t.scalar();
                *field(&mut self.material) = t.unit.scene(value);
                *slot(&mut self.textures) = Some(r);
            }
            Some(Value::Vertex { first, .. }) => {
                *field(&mut self.material) = 1.0;
                self.vertex_slot(n, input, first)?;
            }
        }
        Ok(())
    }

    /// A color field, set or bound like [`Self::scalar`].
    fn color(
        &mut self,
        n: usize,
        input: &str,
        field: fn(&mut Material) -> &mut [f32; 3],
        slot: Option<Slot>,
    ) -> Result<(), String> {
        match self.value(n, input)? {
            None => {}
            Some(Value::Constant(v, _)) => {
                *field(&mut self.material) =
                    std::array::from_fn(|i| v.get(i).copied().unwrap_or(v[0]));
            }
            Some(Value::Texture(t)) => {
                let slot = slot.ok_or_else(|| self.no_slot(n, input))?;
                if t.channels != Channels::Rgb {
                    return Err(format!(
                        "{} input {input}: a color reads RGB",
                        self.node(n).name
                    ));
                }
                let gray = t.scale[1] == t.scale[0] && t.scale[2] == t.scale[0];
                // The texture's cook divides a scale or bias of each channel between the texels
                // and the field, as the texels' primaries allow.
                let (r, value) = if gray && t.bias[..3].iter().all(|&b| b == 0.0) {
                    (t.tex_ref(), [t.scale[0]; 3])
                } else {
                    (t.remapped([0, 1, 2]), [1.0; 3])
                };
                *field(&mut self.material) = value;
                *slot(&mut self.textures) = Some(r);
            }
            Some(Value::Vertex { first, width }) => {
                if width < 3 {
                    return Err(format!(
                        "{} input {input}: a color reads RGB",
                        self.node(n).name
                    ));
                }
                *field(&mut self.material) = [1.0; 3];
                self.vertex_slot(n, input, first)?;
            }
        }
        Ok(())
    }

    fn no_slot(&self, n: usize, input: &str) -> String {
        format!(
            "{} input {input} is textured; the material has no texture slot for it",
            self.node(n).name
        )
    }

    fn open_pbr(&mut self, n: usize) -> Result<(), String> {
        type F = fn(&mut Material) -> &mut f32;
        type C = fn(&mut Material) -> &mut [f32; 3];
        let scalars: &[(&str, F, Option<Slot>)] = &[
            (
                "base_weight",
                |m| &mut m.base_weight,
                Some(more::<{ slot::BASE_WEIGHT }>),
            ),
            (
                "base_diffuse_roughness",
                |m| &mut m.diffuse_roughness,
                Some(more::<{ slot::DIFFUSE_ROUGHNESS }>),
            ),
            (
                "base_metalness",
                |m| &mut m.metalness,
                Some(|t| &mut t.metalness),
            ),
            (
                "specular_weight",
                |m| &mut m.specular_weight,
                Some(|t| &mut t.specular),
            ),
            (
                "specular_roughness",
                |m| &mut m.specular_roughness,
                Some(|t| &mut t.roughness),
            ),
            (
                "specular_ior",
                |m| &mut m.specular_ior,
                Some(more::<{ slot::SPECULAR_IOR }>),
            ),
            (
                "specular_roughness_anisotropy",
                |m| &mut m.specular_anisotropy,
                Some(more::<{ slot::ANISOTROPY }>),
            ),
            (
                "transmission_weight",
                |m| &mut m.transmission_weight,
                Some(|t| &mut t.transmission),
            ),
            (
                "transmission_scatter_anisotropy",
                |m| &mut m.transmission_scatter_anisotropy,
                Some(more::<{ slot::TRANSMISSION_SCATTER_ANISOTROPY }>),
            ),
            (
                "transmission_dispersion_scale",
                |m| &mut m.transmission_dispersion_scale,
                Some(more::<{ slot::DISPERSION_SCALE }>),
            ),
            (
                "transmission_dispersion_abbe_number",
                |m| &mut m.transmission_dispersion_abbe_number,
                Some(more::<{ slot::DISPERSION_ABBE }>),
            ),
            (
                "subsurface_weight",
                |m| &mut m.subsurface_weight,
                Some(more::<{ slot::SUBSURFACE_WEIGHT }>),
            ),
            (
                "subsurface_scatter_anisotropy",
                |m| &mut m.subsurface_scatter_anisotropy,
                Some(more::<{ slot::SUBSURFACE_ANISOTROPY }>),
            ),
            (
                "fuzz_weight",
                |m| &mut m.fuzz_weight,
                Some(more::<{ slot::FUZZ_WEIGHT }>),
            ),
            (
                "fuzz_roughness",
                |m| &mut m.fuzz_roughness,
                Some(more::<{ slot::FUZZ_ROUGHNESS }>),
            ),
            ("coat_weight", |m| &mut m.coat_weight, Some(|t| &mut t.coat)),
            (
                "coat_roughness",
                |m| &mut m.coat_roughness,
                Some(more::<{ slot::COAT_ROUGHNESS }>),
            ),
            (
                "coat_ior",
                |m| &mut m.coat_ior,
                Some(more::<{ slot::COAT_IOR }>),
            ),
            (
                "coat_darkening",
                |m| &mut m.coat_darkening,
                Some(more::<{ slot::COAT_DARKENING }>),
            ),
            (
                "coat_roughness_anisotropy",
                |m| &mut m.coat_anisotropy,
                Some(more::<{ slot::COAT_ANISOTROPY }>),
            ),
            (
                "thin_film_weight",
                |m| &mut m.thin_film_weight,
                Some(more::<{ slot::THIN_FILM_WEIGHT }>),
            ),
            (
                "thin_film_ior",
                |m| &mut m.thin_film_ior,
                Some(more::<{ slot::THIN_FILM_IOR }>),
            ),
            (
                "emission_luminance",
                |m| &mut m.emission_luminance,
                Some(more::<{ slot::EMISSION_LUMINANCE }>),
            ),
            (
                "geometry_opacity",
                |m| &mut m.geometry_opacity,
                Some(|t| &mut t.opacity),
            ),
        ];
        let colors: &[(&str, C, Option<Slot>)] = &[
            (
                "base_color",
                |m| &mut m.base_color,
                Some(|t| &mut t.base_color),
            ),
            (
                "specular_color",
                |m| &mut m.specular_color,
                Some(more::<{ slot::SPECULAR_COLOR }>),
            ),
            (
                "transmission_color",
                |m| &mut m.transmission_color,
                Some(more::<{ slot::TRANSMISSION_COLOR }>),
            ),
            (
                "transmission_scatter",
                |m| &mut m.transmission_scatter,
                Some(more::<{ slot::TRANSMISSION_SCATTER }>),
            ),
            (
                "subsurface_color",
                |m| &mut m.subsurface_color,
                Some(|t| &mut t.subsurface_color),
            ),
            (
                "subsurface_radius_scale",
                |m| &mut m.subsurface_radius_scale,
                Some(more::<{ slot::SUBSURFACE_RADIUS_SCALE }>),
            ),
            (
                "fuzz_color",
                |m| &mut m.fuzz_color,
                Some(more::<{ slot::FUZZ_COLOR }>),
            ),
            (
                "coat_color",
                |m| &mut m.coat_color,
                Some(more::<{ slot::COAT_COLOR }>),
            ),
            (
                "emission_color",
                |m| &mut m.emission_color,
                Some(|t| &mut t.emissive),
            ),
        ];
        let names: Vec<String> = self.node(n).inputs.keys().cloned().collect();
        for name in &names {
            let known = scalars.iter().any(|s| s.0 == name)
                || colors.iter().any(|c| c.0 == name)
                || matches!(
                    name.as_str(),
                    "transmission_depth"
                        | "subsurface_radius"
                        | "thin_film_thickness"
                        | "geometry_thin_walled"
                        | "geometry_normal"
                        | "geometry_coat_normal"
                        | "geometry_tangent"
                        | "geometry_coat_tangent"
                );
            if !known {
                return Err(format!(
                    "{}: open_pbr_surface has no input {name}",
                    self.node(n).name
                ));
            }
        }
        for &(name, field, slot) in scalars {
            self.scalar(n, name, field, slot)?;
        }
        for &(name, field, slot) in colors {
            self.color(n, name, field, slot)?;
        }
        self.surface_length(n, "transmission_depth", slot::TRANSMISSION_DEPTH, |m| {
            &mut m.transmission_depth
        })?;
        self.surface_length(n, "subsurface_radius", slot::SUBSURFACE_RADIUS, |m| {
            &mut m.subsurface_radius
        })?;
        self.film_thickness(n)?;
        match self.value(n, "geometry_thin_walled")? {
            None => {}
            Some(Value::Constant(v, _)) => self.material.thin_walled = u8::from(v[0] != 0.0),
            Some(_) => {
                return Err(format!(
                    "{}: input geometry_thin_walled must be a constant",
                    self.node(n).name
                ));
            }
        }
        if self.textures.opacity.is_some()
            || self.material.geometry_opacity < 1.0
            || self.material.textures[slot::OPACITY].vertex != 0
        {
            self.material.alpha_mode = Material::BLEND;
        }
        self.textures.normal =
            self.normal_input(n, "geometry_normal", Material::OBJECT_NORMAL, BASE)?;
        self.textures.coat_normal = self.normal_input(
            n,
            "geometry_coat_normal",
            Material::OBJECT_COAT_NORMAL,
            COAT,
        )?;
        self.tangent_input(n, "geometry_tangent", slot::TANGENT, BASE)?;
        self.tangent_input(n, "geometry_coat_tangent", slot::COAT_TANGENT, COAT)?;
        self.settle_frames();
        Ok(())
    }

    /// A MaterialX `surface` node, which only shades hair: its `bsdf` is a `chiang_hair_bsdf`.
    fn hair(&mut self, n: usize) -> Result<(), String> {
        let name = &self.node(n).name;
        let bsdf = match self.source(n, "bsdf") {
            Some(Input::Connect { node, .. }) => *node,
            _ => return Err(format!("{name}: a surface with no bsdf")),
        };
        let node = self.node(bsdf);
        if node.kind != "chiang_hair_bsdf" {
            return Err(format!(
                "{name}: its bsdf {} ({}) is not a chiang_hair_bsdf",
                node.name, node.kind
            ));
        }
        for input in self.node(n).inputs.keys() {
            let unset = match input.as_str() {
                "bsdf" => true,
                "opacity" => self.float(n, input, 1.0)? == 1.0,
                "thin_walled" => self.float(n, input, 0.0)? == 0.0,
                _ => false,
            };
            if !unset {
                return Err(format!("{name}: hair has no {input}"));
            }
        }
        for input in node.inputs.keys() {
            let known = matches!(
                input.as_str(),
                "tint_R"
                    | "tint_TT"
                    | "tint_TRT"
                    | "ior"
                    | "roughness_R"
                    | "roughness_TT"
                    | "roughness_TRT"
                    | "cuticle_angle"
                    | "absorption_coefficient"
            );
            if !known {
                return Err(format!(
                    "{}: input {input} is not read; hair takes its curve's",
                    node.name
                ));
            }
        }
        self.material.hair = 1;
        self.color(bsdf, "tint_R", |m| &mut m.strands.tint_r, None)?;
        self.color(bsdf, "tint_TT", |m| &mut m.strands.tint_tt, None)?;
        self.color(bsdf, "tint_TRT", |m| &mut m.strands.tint_trt, None)?;
        self.scalar(bsdf, "ior", |m| &mut m.strands.ior, None)?;
        // The angle runs over 0..1 for half a turn, no tilt in its middle.
        let angle = self.float(bsdf, "cuticle_angle", 0.5)?;
        let strands = self.material.strands;
        self.material.strands = Hair {
            tilt: (angle - 0.5) * std::f32::consts::PI,
            roughness_r: self.strand_roughness(bsdf, "roughness_R", strands.roughness_r)?,
            roughness_tt: self.strand_roughness(bsdf, "roughness_TT", strands.roughness_tt)?,
            roughness_trt: self.strand_roughness(bsdf, "roughness_TRT", strands.roughness_trt)?,
            ..strands
        };
        self.strand_absorption(bsdf)
    }

    /// The roughness input `input` of `chiang_hair_bsdf` node `n`: a constant, or the output of
    /// its name of a `chiang_hair_roughness`, which fits Chiang et al. 2016's roughness to the
    /// lobes' widths.
    fn strand_roughness(
        &self,
        n: usize,
        input: &str,
        default: [f32; 2],
    ) -> Result<[f32; 2], String> {
        let Some(Input::Connect { node, output }) = self.source(n, input) else {
            let default = DVec2::from(default.map(f64::from));
            return Ok(self.vec2(n, input, default)?.as_vec2().to_array());
        };
        let from = self.node(*node);
        let scale = match (from.kind.as_str(), output.as_str()) {
            ("chiang_hair_roughness", "roughness_R") => 1.0,
            ("chiang_hair_roughness", "roughness_TT") => self.float(*node, "scale_TT", 0.5)?,
            ("chiang_hair_roughness", "roughness_TRT") => self.float(*node, "scale_TRT", 2.0)?,
            (kind, output) => {
                return Err(format!(
                    "{} input {input}: {} ({kind}) output {output} is no constant or hair roughness",
                    self.node(n).name,
                    from.name
                ));
            }
        };
        let along = self.float(*node, "longitudinal", 0.1)?.clamp(0.001, 1.0);
        let around = self.float(*node, "azimuthal", 0.2)?.clamp(0.001, 1.0);
        let deviation = 0.726 * along + 0.812 * along * along + 3.7 * along.powi(20);
        Ok([
            (deviation * scale).powi(2),
            0.265 * around + 1.194 * around * around + 5.372 * around.powi(22),
        ])
    }

    /// The `absorption_coefficient` of `chiang_hair_bsdf` node `n`, as [`Hair::absorption`] and
    /// the color its strands absorb toward.
    fn strand_absorption(&mut self, n: usize) -> Result<(), String> {
        const INPUT: &str = "absorption_coefficient";
        let from = match self.source(n, INPUT) {
            Some(Input::Connect { node, .. }) => Some((*node, self.node(*node).kind.as_str())),
            _ => None,
        };
        let absorption: [f32; 3] = match from {
            Some((node, "chiang_hair_absorption_from_color")) => {
                self.material.base_color = [1.0; 3];
                let slot: Slot = |t| &mut t.base_color;
                self.color(node, "color", |m| &mut m.base_color, Some(slot))?;
                let b = self.float(node, "azimuthal_roughness", 0.2)?;
                let fit =
                    5.969 + b * (-0.215 + b * (2.532 + b * (-10.73 + b * (5.574 + b * 0.245))));
                self.material.strands.absorption = fit.powi(-2);
                return Ok(());
            }
            Some((node, "deon_hair_absorption_from_melanin")) => {
                let concentration = self.float(node, "melanin_concentration", 0.25)?;
                let redness = self.float(node, "melanin_redness", 0.5)?;
                let melanin = -(1.0 - concentration).max(1e-4).ln();
                let dark = self.vec3(node, "eumelanin_color", [0.657704, 0.498077, 0.254107])?;
                let red = self.vec3(node, "pheomelanin_color", [0.829444, 0.67032, 0.349938])?;
                std::array::from_fn(|i| {
                    melanin * ((1.0 - redness) * -dark[i].ln() + redness * -red[i].ln())
                })
            }
            _ => self.vec3(n, INPUT, [0.0; 3])?,
        };
        self.material.base_color = absorption.map(|a| (-a.max(0.0).sqrt()).exp());
        self.material.strands.absorption = 1.0;
        Ok(())
    }

    /// The normal map of input `name` of `n`, from a `normalmap` node past `normalize` nodes
    /// ([`Self::direction`]). A 1.38 `space` of `object` sets `object` in
    /// [`Material::object_normals`]: as in the library's upgrade of it, the node reads `2 in - 1`
    /// and no tangent frame or `scale` has a part.
    fn normal_input(
        &mut self,
        n: usize,
        name: &str,
        object: u8,
        frame: usize,
    ) -> Result<Option<(TexRef, [f32; 2])>, String> {
        match self.direction(n, name) {
            None => Ok(None),
            Some(Input::Connect { node, .. }) if self.node(*node).kind == "normalmap" => {
                let map = *node;
                let scale = if self.text(map, "space") == Some("object") {
                    self.material.object_normals |= object;
                    DVec2::ONE
                } else {
                    self.normal_frame(map, frame)?;
                    self.vec2(map, "scale", DVec2::ONE)?
                };
                match self.value(map, "in")? {
                    Some(Value::Texture(t)) if t.channels == Channels::Rgb => {
                        Ok(Some((t.normalmap_ref(), scale.as_vec2().to_array())))
                    }
                    _ => Err(format!("{}: in must read an image", self.node(map).name)),
                }
            }
            Some(_) => Err(format!(
                "{}: {name} must come from a normalmap node",
                self.node(n).name
            )),
        }
    }

    /// What input `name` of `n` reads past `constant`, `dot` and `normalize` nodes, for an input
    /// that reads a direction alone: Nodes `normalize` keeps a vector's direction. An unconnected
    /// `normalize` reads its default, the zero vector.
    fn direction<'n>(&'n self, n: usize, name: &str) -> Option<&'n Input> {
        let mut input = self.source(n, name)?;
        while let Input::Connect { node, .. } = input
            && self.node(*node).kind == "normalize"
        {
            input = self.source(*node, "in").unwrap_or(&ZERO);
        }
        Some(input)
    }

    /// Tangent input `name` of `n` for layer `frame`: a `tangent` node is the mesh's own in its
    /// `index`'s uv set, a texture a direction in the tangent plane that binds slot `s`, and a
    /// `rotate3d` of either about the layer's normal that one turned ([`Self::rotated_tangent`]).
    /// Anything else stands for no frame a mesh holds.
    fn tangent_input(
        &mut self,
        n: usize,
        name: &str,
        s: usize,
        frame: usize,
    ) -> Result<(), String> {
        let source = match self.direction(n, name) {
            None => return Ok(()),
            Some(Input::Connect { node, output }) => Some((*node, output.clone())),
            Some(_) => None,
        };
        if let Some((node, output)) = source {
            match self.node(node).kind.as_str() {
                "tangent" => {
                    let index = self.float(node, "index", 0.0)?;
                    self.follow(node, frame, index);
                    return Ok(());
                }
                "rotate3d" => return self.rotated_tangent(n, node, s, frame),
                _ => {
                    let what = format!("{} input {name}", self.node(n).name);
                    if self.tangent_texture(node, &output, s, &what)? {
                        return Ok(());
                    }
                }
            }
        }
        let warning = format!(
            "{}: {name} is neither a tangent node nor a texture; the mesh's tangent stands in for \
             it",
            self.node(n).name
        );
        self.warnings.push(warning);
        Ok(())
    }

    /// Whether `node` gives a texture through what [`Self::tangent_texture`] reads: an image, or
    /// `convert` nodes of one.
    fn gives_texture(&self, mut node: usize) -> bool {
        while self.node(node).kind == "convert" {
            match self.source(node, "in") {
                Some(Input::Connect { node: up, .. }) => node = *up,
                _ => return false,
            }
        }
        matches!(self.node(node).kind.as_str(), "image" | "tiledimage")
    }

    /// Binds slot `s` to the direction texture output `output` of `node` gives, as `what` reads
    /// it; false where it gives no texture of a direction.
    fn tangent_texture(
        &mut self,
        node: usize,
        output: &str,
        s: usize,
        what: &str,
    ) -> Result<bool, String> {
        if !self.gives_texture(node) {
            return Ok(false);
        }
        match self.connected(node, output) {
            Ok(Value::Texture(t)) if t.channels == Channels::Rgb => {
                self.textures.more.insert(s, Some(t.remapped([0, 1, 2])));
                Ok(true)
            }
            Ok(_) => Ok(false),
            Err(e) => Err(format!("{what}: {e}")),
        }
    }

    /// Sets the material's rotation of layer `frame`'s tangent that `rotate3d` node `r` on surface
    /// `n` states, reading what it turns as [`Self::tangent_input`] reads a tangent, a texture
    /// into slot `s`. Where the material holds no such rotation it warns, and the mesh's tangent
    /// stands in.
    ///
    /// Nodes `rotate3d` turns `in` about `axis` by `amount` degrees, and the library's
    /// implementation, $v \cos a + (v \times \mathit{axis}) \sin a + \dots$, turns it clockwise
    /// seen from the axis's tip. The layer's BSDF reads the tangent's direction across its normal,
    /// so with `axis` the normal the layer shades with, the direction is `in` turned toward
    /// $-(N \times T)$. The material's rotation turns toward the bitangent, which is $N \times T$
    /// or, where the uvs mirror, $-(N \times T)$: the two agree whatever the mirroring only where a
    /// turn and its opposite name one line, at multiples of 90 degrees, and the BSDF's anisotropy
    /// reads a line.
    fn rotated_tangent(
        &mut self,
        n: usize,
        r: usize,
        s: usize,
        frame: usize,
    ) -> Result<(), String> {
        let name = self.node(r).name.clone();
        let turned = match self.direction(r, "in") {
            Some(Input::Connect { node, output }) => Some((*node, output.clone())),
            _ => None,
        };
        let tangent = turned
            .as_ref()
            .map(|(node, _)| *node)
            .filter(|&node| self.node(node).kind == "tangent");
        let texture = turned
            .as_ref()
            .is_some_and(|(node, _)| self.gives_texture(*node));
        if tangent.is_none() && !texture {
            self.warnings.push(format!(
                "{name}: turns neither a tangent node nor a texture; the mesh's tangent stands in \
                 for it"
            ));
            return Ok(());
        }
        // The mesh's tangent that stands in for a turn the material can't hold is the one of the
        // uv set the turned `tangent` node names.
        if let Some(tangent) = tangent {
            let index = self.float(tangent, "index", 0.0)?;
            self.follow(tangent, frame, index);
        }
        let normal = ["geometry_normal", "geometry_coat_normal"][frame];
        let surface_normal = |this: &Self, a: usize| {
            this.node(a).kind == "normal" && this.text(a, "space") == Some("world")
        };
        // The surface's shading normal is the normal its input reads, by default `Nworld`.
        let about_normal = match (self.direction(r, "axis"), self.direction(n, normal)) {
            (
                Some(Input::Connect { node: a, output }),
                Some(Input::Connect { node, output: o }),
            ) => a == node && output == o,
            (Some(Input::Connect { node: a, .. }), None) => surface_normal(self, *a),
            _ => false,
        };
        if !about_normal {
            self.warnings.push(format!(
                "{name}: turns the tangent about an axis other than the normal the layer shades \
                 with; the mesh's tangent stands in for it"
            ));
            return Ok(());
        }
        // A connection brings a value here unchecked against the unit type the input declares.
        let degrees = match self.value(r, "amount")? {
            None => 0.0,
            Some(Value::Constant(_, Unit::Distance(_))) => {
                return Err(format!("{name} input amount: an angle in a unit of length"));
            }
            Some(Value::Constant(v, unit)) => unit.scene(v[0]),
            Some(_) => {
                self.warnings.push(format!(
                    "{name}: turns the tangent by an angle that varies over the surface, which \
                     turns the other way where the uvs mirror; the mesh's tangent stands in for it"
                ));
                return Ok(());
            }
        };
        if degrees % 90.0 != 0.0 {
            self.warnings.push(format!(
                "{name}: turns the tangent by {degrees} degrees, which turns the other way where \
                 the uvs mirror and which the material holds only at multiples of 90; the mesh's \
                 tangent stands in for it"
            ));
            return Ok(());
        }
        if tangent.is_none()
            && let Some((node, output)) = turned
        {
            let what = format!("{name} input in");
            if !self.tangent_texture(node, &output, s, &what)? {
                self.warnings.push(format!(
                    "{name}: turns no texture of a direction; the mesh's tangent stands in for it"
                ));
                return Ok(());
            }
        }
        let rotation = -f64::from(degrees).to_radians() as f32 + 0.0;
        match frame {
            BASE => self.material.specular_rotation = rotation,
            _ => self.material.coat_rotation = rotation,
        }
        Ok(())
    }

    /// A length input of `open_pbr_surface`, in meters: a constant sets the field, and a texture
    /// binds slot `s` and multiplies it. A value without a unit is in centimeters.
    fn surface_length(
        &mut self,
        n: usize,
        input: &str,
        s: usize,
        field: fn(&mut Material) -> &mut f32,
    ) -> Result<(), String> {
        let (value, unit, texture) = match self.value(n, input)? {
            None => return Ok(()),
            Some(Value::Constant(v, unit)) => (v[0], unit, None),
            Some(Value::Texture(t)) => {
                if t.channels == Channels::Rgb {
                    return Err(format!(
                        "{} input {input}: a scalar reads one channel",
                        self.node(n).name
                    ));
                }
                let (r, value) = t.scalar();
                (value, t.unit, Some(r))
            }
            Some(Value::Vertex { .. }) => return Err(self.no_slot(n, input)),
        };
        let meters = match unit {
            Unit::Unstated => SURFACE_LENGTH,
            stated => self.meters(n, input, stated)?,
        };
        *field(&mut self.material) = scaled(value, meters);
        if let Some(r) = texture {
            self.textures.more.insert(s, Some(r));
        }
        Ok(())
    }

    /// `thin_film_thickness`, in nanometers, whose values without a unit are in micrometers.
    fn film_thickness(&mut self, n: usize) -> Result<(), String> {
        let input = "thin_film_thickness";
        let nanometers = |this: &Self, unit| match unit {
            Unit::Unstated => Ok(1e3),
            unit => Ok::<_, String>(this.meters(n, input, unit)? * 1e9),
        };
        match self.value(n, input)? {
            None => self.material.thin_film_thickness = 500.0,
            Some(Value::Constant(v, unit)) => {
                self.material.thin_film_thickness = scaled(v[0], nanometers(self, unit)?);
            }
            Some(Value::Texture(t)) => {
                if t.channels == Channels::Rgb {
                    return Err(format!(
                        "{} input {input}: a scalar reads one channel",
                        self.node(n).name
                    ));
                }
                let (r, value) = t.scalar();
                self.material.thin_film_thickness = scaled(value, nanometers(self, t.unit)?);
                self.textures
                    .more
                    .insert(slot::THIN_FILM_THICKNESS, Some(r));
            }
            Some(Value::Vertex { first, .. }) => {
                self.material.thin_film_thickness = scaled(1.0, nanometers(self, Unit::Unstated)?);
                self.material.textures[slot::THIN_FILM_THICKNESS].vertex = first + 1;
            }
        }
        Ok(())
    }

    fn preview(&mut self, n: usize) -> Result<(), String> {
        let m = &mut self.material;
        m.coat_darkening = 0.0;
        m.base_color = [0.18; 3];
        m.metalness = 0.0;
        m.specular_roughness = 0.5;
        m.emission_color = [0.0; 3];
        self.color(
            n,
            "diffuseColor",
            |m| &mut m.base_color,
            Some(|t| &mut t.base_color),
        )?;
        self.color(
            n,
            "emissiveColor",
            |m| &mut m.emission_color,
            Some(|t| &mut t.emissive),
        )?;
        let emits = self.textures.emissive.is_some()
            || self.material.emission_color.iter().any(|&c| c > 0.0);
        self.material.emission_luminance = if emits { 1.0 } else { 0.0 };
        let specular = self
            .number(n, "useSpecularWorkflow")?
            .is_some_and(|v| v[0] != 0.0);
        self.scalar(
            n,
            "ior",
            |m| &mut m.specular_ior,
            Some(more::<{ slot::SPECULAR_IOR }>),
        )?;
        let ior = self.material.specular_ior;
        if specular {
            self.model = ShadingModel::PreviewSpecular;
            self.material.specular_color = [0.0; 3];
            self.color(
                n,
                "specularColor",
                |m| &mut m.specular_color,
                Some(more::<{ slot::SPECULAR_COLOR }>),
            )?;
        } else {
            self.scalar(
                n,
                "metallic",
                |m| &mut m.metalness,
                Some(|t| &mut t.metalness),
            )?;
        }
        self.scalar(
            n,
            "roughness",
            |m| &mut m.specular_roughness,
            Some(|t| &mut t.roughness),
        )?;
        self.scalar(
            n,
            "clearcoat",
            |m| &mut m.coat_weight,
            Some(|t| &mut t.coat),
        )?;
        if self.material.coat_weight > 0.0 || self.textures.coat.is_some() {
            self.material.coat_roughness = 0.01;
            self.scalar(
                n,
                "clearcoatRoughness",
                |m| &mut m.coat_roughness,
                Some(more::<{ slot::COAT_ROUGHNESS }>),
            )?;
            // "including the clearcoat if clearcoat > 0": what `ior` reads holds for both.
            self.material.coat_ior = ior;
            let shared = self
                .textures
                .more
                .get(&slot::SPECULAR_IOR)
                .copied()
                .flatten();
            self.textures.more.insert(slot::COAT_IOR, shared);
            self.material.textures[slot::COAT_IOR].vertex =
                self.material.textures[slot::SPECULAR_IOR].vertex;
            self.material.coat_color = [1.0; 3];
        }
        self.preview_opacity(n)?;
        match self.value(n, "normal")? {
            None => {}
            Some(Value::Constant(v, _)) => {
                let at = |i: usize, d: f32| v.get(i).copied().unwrap_or(d);
                let normal = [at(0, 0.0), at(1, 0.0), at(2, 1.0)];
                if normal != [0.0, 0.0, 1.0] {
                    let t = self.solid(normal.map(|c| 0.5 * c + 0.5));
                    self.textures.normal = Some((t.tex_ref(), [1.0; 2]));
                }
            }
            Some(Value::Vertex { .. }) => return Err(self.no_slot(n, "normal")),
            Some(Value::Texture(t)) => {
                if t.channels != Channels::Rgb {
                    return Err(format!("{}: a normal texture reads rgb", self.node(n).name));
                }
                // An axis of `s (2 t - 1)` is the tangent-space encoding at strength `s`, which
                // stands for a signed image's values too.
                let strength =
                    |c: usize| (t.bias[c] == -0.5 * t.scale[c]).then(|| 0.5 * t.scale[c]);
                self.textures.normal = Some(match (strength(0), strength(1), strength(2)) {
                    (Some(x), Some(y), Some(1.0)) => (t.tex_ref(), [x, y]),
                    _ => (t.remapped([0, 1, 2]), [1.0; 2]),
                });
            }
        }
        match self.value(n, "displacement")? {
            None => Ok(()),
            Some(height) => self.displaced(n, height, 1.0),
        }
    }

    /// `opacity`, as `opacityThreshold` and `opacityMode` have it.
    fn preview_opacity(&mut self, n: usize) -> Result<(), String> {
        let threshold = self.number(n, "opacityThreshold")?.map_or_default(|v| v[0]);
        if threshold > 0.0 || self.text(n, "opacityMode") == Some("presence") {
            self.scalar(
                n,
                "opacity",
                |m| &mut m.geometry_opacity,
                Some(|t| &mut t.opacity),
            )?;
            if threshold > 0.0 {
                self.material.alpha_mode = Material::MASK;
                self.material.alpha_cutoff = threshold;
            } else if self.textures.opacity.is_some()
                || self.material.geometry_opacity < 1.0
                || self.material.textures[slot::OPACITY].vertex != 0
            {
                self.material.alpha_mode = Material::BLEND;
            }
            return Ok(());
        }
        match self.value(n, "opacity")? {
            None => {}
            Some(Value::Constant(v, _)) if v[0] >= 1.0 => {}
            Some(Value::Constant(v, _)) => {
                self.material.transmission_weight = 1.0 - v[0].max(0.0);
                self.material.thin_walled = 1;
            }
            Some(Value::Texture(t)) if t.channels == Channels::Rgb => {
                return Err(format!(
                    "{} input opacity: a scalar reads one channel",
                    self.node(n).name
                ));
            }
            Some(Value::Texture(t)) => {
                let c = t.channel();
                self.textures.transmission = Some(TexRef {
                    remap: Some([[1.0 - t.bias[c], -t.scale[c]]; 3]),
                    ..t.tex_ref()
                });
                self.material.transmission_weight = 1.0;
                self.material.thin_walled = 1;
            }
            Some(Value::Vertex { first, .. }) => {
                let binding = &mut self.material.textures[slot::TRANSMISSION];
                binding.vertex = first + 1;
                binding.vertex_complement = 1;
                self.material.transmission_weight = 1.0;
                self.material.thin_walled = 1;
            }
        }
        Ok(())
    }

    /// A MaterialX `displacement` node.
    fn displacement(&mut self, n: usize) -> Result<(), String> {
        let node = self.node(n);
        if node.kind != "displacement" {
            return Err(format!(
                "displacement node {} ({}) is not displacement",
                node.name, node.kind
            ));
        }
        let scale = self.float(n, "scale", 1.0)?;
        let height = self.value(n, "displacement")?;
        match height {
            None => Ok(()),
            // Nodes: "in tangent/normal space using (dPdu, dPdv, N) coordinates".
            Some(Value::Constant(v, unit)) if v.len() > 1 && v.iter().any(|&c| c != 0.0) => {
                let along =
                    |c: usize| Value::Constant(vec![v.get(c).copied().unwrap_or(0.0)], unit);
                self.tangent_height(n, 0, along(0), scale)?;
                self.tangent_height(n, 1, along(1), scale)?;
                self.normal_height(n, along(2), scale)
            }
            Some(Value::Texture(t)) if t.channels == Channels::Rgb => {
                let channel = |c: u8| {
                    Value::Texture(Tex {
                        channels: Channels::One(c),
                        ..t
                    })
                };
                self.tangent_height(n, 0, channel(0), scale)?;
                self.tangent_height(n, 1, channel(1), scale)?;
                self.normal_height(n, channel(2), scale)
            }
            Some(h) => self.displaced(n, h, scale),
        }
    }

    /// `height` times `scale` along tangent `axis`, 0 for u and 1 for v.
    fn tangent_height(
        &mut self,
        n: usize,
        axis: usize,
        height: Value,
        scale: f32,
    ) -> Result<(), String> {
        let s = [slot::DISPLACEMENT_U, slot::DISPLACEMENT_V][axis];
        let (t, heights) = self.height(n, height, scale)?;
        self.material.displacement_tangent[axis] = heights;
        self.textures.more.insert(s, Some(t.tex_ref()));
        Ok(())
    }

    /// [`Self::displaced`] where a zero stands too: the tangents read beside it.
    fn normal_height(&mut self, n: usize, height: Value, scale: f32) -> Result<(), String> {
        let (t, [scale, offset, lo, hi]) = self.height(n, height, scale)?;
        let m = &mut self.material;
        m.displacement_scale = scale;
        m.displacement_offset = offset;
        m.displacement_min = lo;
        m.displacement_max = hi;
        self.textures.displacement = Some(t.tex_ref());
        Ok(())
    }

    /// Sets the displacement of node `n` to `height` times `scale`, in the scene's length unit. A
    /// constant height reads a solid image at the offset.
    fn displaced(&mut self, n: usize, height: Value, scale: f32) -> Result<(), String> {
        match height {
            Value::Constant(v, _) if v[0] == 0.0 => Ok(()),
            height => self.normal_height(n, height, scale),
        }
    }

    /// What reads `height` times `scale`, in the scene's length unit: its texture, and the
    /// texture's scale and offset, then the lowest and highest it reaches.
    fn height(&mut self, n: usize, height: Value, scale: f32) -> Result<(Tex, [f32; 4]), String> {
        let (t, unit, heights) = match height {
            Value::Constant(v, unit) => (self.solid([0.0; 3]), unit, (0.0, v[0])),
            Value::Texture(t) => {
                let c = t.channel();
                (t, t.unit, (t.scale[c], t.bias[c]))
            }
            Value::Vertex { .. } => return Err(self.no_slot(n, "displacement")),
        };
        let units = self.meters(n, "displacement", unit)? / self.host.meters_per_unit;
        let length = f64::from(scale) * units;
        let (scale, offset) = (scaled(heights.0, length), scaled(heights.1, length));
        let (lo, hi) = (offset.min(offset + scale), offset.max(offset + scale));
        Ok((t, [scale, offset, lo, hi]))
    }
}
