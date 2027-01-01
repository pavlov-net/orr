// What a pipeline's surface evaluations and hit reconstructions may meet of the machinery the
// scene's materials and geometry can use, as specialization constants: the second and third words
// beside orr_lighting's `path_may`, with the same contract. A pipeline made with a bit clear runs only
// while nothing in the scene uses that feature, so the feature's code is compiled out of it; a
// pipeline made without a value may meet everything.
//
// A test of the form `may2(bit) && condition` keeps the condition's result wherever the bit is
// set, and is exact with the bit clear only while the condition is false for everything the
// pipeline runs on: that is what each bit's line below promises.
//
// Only a kernel that exports `PATH_SPECIALIZES` reads the constants. In every other kernel each
// test is true at link time, so any module may test a bit without putting the constants into the
// interface of kernels that are made without it.
module scene_may;

import orr_shaders.abi;

// Whether the kernel's pipelines are made for a mask: the path pipelines' kernels and the masked
// support kernels export true.
public extern static const bool PATH_SPECIALIZES = false;

#ifdef ORR_UNSPECIALIZED
// A build whose target has no specialization constants (the CPU tests') holds everything.
static const uint path_may2 = 0xffffffffu;
static const uint path_may3 = 0xffffffffu;
#else
[vk::constant_id(111)] const uint path_may2 = 0xffffffffu;
[vk::constant_id(115)] const uint path_may3 = 0xffffffffu;
#endif

/// A material may scale a slot by a vertex color stream (MATERIAL_VERTEX).
[Host] public static const uint MAY2_VERTEX_COLORS = 1 << 0;
/// A material's texture slot may be tiled (TEXTURE_TILED).
[Host] public static const uint MAY2_TILES = 1 << 1;
/// A texture may stream: its record holds a residency map.
[Host] public static const uint MAY2_STREAMS = 1 << 2;
/// The scene may hold a decal.
[Host] public static const uint MAY2_DECALS = 1 << 3;
/// A material may bind a texture slot past TEXTURE_TRANSMISSION (MATERIAL_MORE_TEXTURES).
[Host] public static const uint MAY2_MORE_TEXTURES = 1 << 4;
/// The scene may hold a producer entry: geometry a hit reconstructs from a producer's buffers.
[Host] public static const uint MAY2_PRODUCERS = 1 << 5;
/// A producer entry may be strands.
[Host] public static const uint MAY2_STRANDS = 1 << 6;
/// The scene may hold a skinned copy or a group hung from a palette's joint.
[Host] public static const uint MAY2_SKINNING = 1 << 7;
/// An emissive material may have a coat or fuzz, which its light samples pass through
/// (LIGHT_SAMPLE_VIEW).
[Host] public static const uint MAY2_COATED_EMITTERS = 1 << 8;
/// A triangle of the dielectric class may show a material that bounds no interior: a
/// thin-walled dielectric, or a record rewritten under a mesh built as solid glass.
[Host] public static const uint MAY2_THIN_DIELECTRICS = 1 << 9;
/// A neural texture set may stand in for a texture a kernel that exports `NEURAL_TEXTURES` reads:
/// a texture's record names one (`TextureStreamGpu.neural`).
[Host] public static const uint MAY2_NEURAL_TEXTURES = 1 << 10;
/// A material may be of a linked surface type, which shades its hits.
[Host] public static const uint MAY2_LINKED = 1 << 11;
/// A strand may show a hair material (MATERIAL_HAIR).
[Host] public static const uint MAY2_HAIR = 1 << 12;
/// A producer entry may be a field of Gaussian splats (`SceneWriter::set_splats`).
[Host] public static const uint MAY2_SPLATS = 1 << 13;
/// A material's linked surface may have its hits show other materials (MATERIAL_PICKS).
[Host] public static const uint MAY2_PICKS = 1 << 14;
/// Such a surface may show a material that emits.
[Host] public static const uint MAY2_PICKED_LIGHT = 1 << 15;
/// Such a surface may be solid glass, which keeps how it bends light.
[Host] public static const uint MAY2_PICKING_GLASS = 1 << 16;
/// The scene may hold a sphere, point or rect light that surfaces cast no shadow from
/// (LIGHT_UNSHADOWED).
[Host] public static const uint MAY2_UNSHADOWED_LIGHTS = 1 << 17;
/// The scene may hold a sphere, point or rect light whose emission a cone or focus shapes.
[Host] public static const uint MAY2_SHAPED_LIGHTS = 1 << 18;
/// A directional, sphere, point or rect light may reach a point through the surface of solid
/// glass: a material bounds an interior while the scene holds such a light. Read by orr_lighting's
/// path tracer, whose manifold next-event estimation takes those lights.
[Host] public static const uint MAY2_MANIFOLDS = 1 << 19;
/// The scene may hold a dome (`SceneRoot.domes`), whose light orr_lighting's environment lookups
/// add to the linked environment's.
[Host] public static const uint MAY2_DOMES = 1 << 20;
/// A producer entry may be points (`ProducerDesc::points`): boxes whose rays test spheres.
[Host] public static const uint MAY2_POINTS = 1 << 21;
/// A material's pixels may use the extended G-buffer targets (`SceneFeatures::EXTENDED`).
[Host] public static const uint MAY2_EXTENDED = 1 << 22;
/// A medium reads textures at its entry point, including for dispersion.
[Host] public static const uint MAY2_MEDIUM_TEXTURES = 1 << 23;
/// A normal map may hold directions of mesh space (MATERIAL_OBJECT_NORMAL,
/// MATERIAL_OBJECT_COAT_NORMAL), which a hit turns by its instance's transform.
[Host] public static const uint MAY2_OBJECT_NORMALS = 1 << 24;
/// A material may read a texture when shading a surface.
[Host] public static const uint MAY2_SURFACE_TEXTURES = 1 << 25;
/// A producer entry's strands may trace as tubes.
[Host] public static const uint MAY2_STRAND_TUBES = 1 << 26;
/// A mounted mesh may hold clusters of cards (MESH_CARDS), whose hits shade by their records.
[Host] public static const uint MAY2_CARDS = 1 << 27;
/// A model may have a pixel chain (CHAIN_PIXELS), whose copies' hits count their pixels
/// (`count_traced_pixel`, `count_drawn_pixel`).
[Host] public static const uint MAY2_PIXEL_CHAINS = 1 << 28;
/// A mounted mesh may hold elements (`MeshGpu.element_count`), whose copies trace and draw a
/// shape placed per element (`run_elements`, `ElementGpu`).
[Host] public static const uint MAY2_ELEMENTS = 1 << 29;
/// A copy may sit in the scene's zone tree (`SceneRoot.zone_frames`): one whose place a kernel
/// writes, or one that may hold runs (`may_hold_runs`), which takes a run state (`RunStateGpu`) and
/// runs of pool instances.
[Host] public static const uint MAY2_ZONES = 1 << 30;
/// Decided by orr_lighting's view, not the scene: a real-time view's paths may end at their first
/// bounce's hit in the world cache's premultiplied light without shading it, while one pixel of
/// each block runs its full path (`ViewLighting::sparse_paths`).
[Host] public static const uint MAY2_SPARSE_PATHS = 1u << 31;

public bool may2(uint bit)
{
    return !PATH_SPECIALIZES || (path_may2 & bit) != 0;
}

/// A material's texture slot or tangent frame reads uv set 1, or a linked surface may.
[Host] public static const uint MAY3_SECOND_UVS = 1 << 0;
/// The scene's medium holds a layer that view rays march.
[Host] public static const uint MAY3_MEDIUM_LAYER = 1 << 1;
/// Decided by orr_lighting's view, not the scene: a real-time view's paths may leave light to the
/// network it teaches (`ViewLighting::learned_light`).
[Host] public static const uint MAY3_LEARNED_LIGHT = 1 << 2;
/// Materials with an interior may have different priorities (`MaterialGpu.priority`).
[Host] public static const uint MAY3_PRIORITIES = 1 << 3;

/// As `may2`, of the bits of `path_may3`.
public bool may3(uint bit)
{
    return !PATH_SPECIALIZES || (path_may3 & bit) != 0;
}

// `hit_surface` of a pipeline that shades every surface by the linked surface id of its material.
static const uint ANY_SURFACE = 0xffffffffu;

#ifdef ORR_UNSPECIALIZED
static const uint hit_surface = ANY_SURFACE;
#else
// The linked surface id every hit and candidate a pipeline reconstructs shows, where it is made for
// the hits of one id's materials alone (a ray tracing pipeline's hit shaders, chosen by the
// material's hit records): what a material of an id nothing links shows is id 0's. A pipeline
// made with an id runs only on hits whose material's id is that one, or with id 0 on those of a
// linked type that declares nothing the shader calls, so the linked surface switch keeps that id's
// case alone. Its default is `ANY_SURFACE`, spelled as a literal: the build reads a specialization
// constant's default only from one.
[vk::constant_id(112)] const uint hit_surface = 0xffffffffu;
#endif

// The linked surface id a hit on a material of id `id` shades by.
public uint hit_surface_id(uint id)
{
    return PATH_SPECIALIZES && hit_surface != ANY_SURFACE ? hit_surface : id;
}
