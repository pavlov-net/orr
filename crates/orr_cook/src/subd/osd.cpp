// A C interface over OpenSubdiv Far: feature-adaptive patch tables with stencils that
// express every patch point in terms of the cage, limit stencils, and the limit surface and values
// over it at any place.

#include <opensubdiv/far/error.h>
#include <opensubdiv/far/patchMap.h>
#include <opensubdiv/far/patchTable.h>
#include <opensubdiv/far/patchTableFactory.h>
#include <opensubdiv/far/primvarRefiner.h>
#include <opensubdiv/far/stencilTable.h>
#include <opensubdiv/far/stencilTableFactory.h>
#include <opensubdiv/far/topologyDescriptor.h>
#include <opensubdiv/sdc/crease.h>
#include <opensubdiv/version.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace OpenSubdiv;

extern "C" {

struct orr_osd_cage {
    // Loop's scheme, not Catmull-Clark's.
    int loop;
    int vertex_count;
    int face_count;
    const int* face_counts;
    const int* face_indices;
    int crease_count;
    const int* crease_pairs;
    const float* crease_sharpness;
    int corner_count;
    const int* corners;
    const float* corner_sharpness;
    int hole_count;
    const int* holes;
    int left_handed;
    // Sdc::Options::VtxBoundaryInterpolation, FVarLinearInterpolation and
    // TriangleSubdivision codes.
    int boundary;
    int uv_linear;
    int triangles;
    // Face-varying channels: each one's value count, and one after another their value index
    // per face corner.
    int fvar_count;
    const int* fvar_values;
    const int* fvar_indices;
    int isolation;
    int smooth_isolation;
};

enum {
    ORR_OSD_STENCIL_SIZES = 0,
    ORR_OSD_STENCIL_INDICES,
    ORR_OSD_STENCIL_WEIGHTS,
    ORR_OSD_PATCH_TYPES,
    ORR_OSD_PATCH_CVS,
    ORR_OSD_PATCH_PARAMS,
    // The same six tables of each face-varying channel follow.
    ORR_OSD_TABLES_PER_CHANNEL
};

// Patch types: 16-point B-spline, 20-point Gregory basis, 4-point bilinear.
enum { ORR_OSD_REGULAR = 0, ORR_OSD_GREGORY = 1, ORR_OSD_LINEAR = 2 };

struct orr_osd {
    std::vector<std::vector<int>> ints;
    std::vector<std::vector<float>> floats;
};

}  // extern "C"

namespace {

thread_local std::string g_error;

void on_error(Far::ErrorType, const char* message) {
    if (g_error.empty()) {
        g_error = message;
    }
}

void on_warning(const char*) {}

using Refiner = Far::TopologyRefiner;

std::unique_ptr<Refiner> refine(const orr_osd_cage& c) {
    // Once: they are the process's, and other threads refine at the same time.
    static const bool set = [] {
        Far::SetErrorCallback(on_error);
        Far::SetWarningCallback(on_warning);
        return true;
    }();
    (void)set;
    Far::TopologyDescriptor d;
    d.numVertices = c.vertex_count;
    d.numFaces = c.face_count;
    d.numVertsPerFace = c.face_counts;
    d.vertIndicesPerFace = c.face_indices;
    d.numCreases = c.crease_count;
    d.creaseVertexIndexPairs = c.crease_pairs;
    d.creaseWeights = c.crease_sharpness;
    d.numCorners = c.corner_count;
    d.cornerVertexIndices = c.corners;
    d.cornerWeights = c.corner_sharpness;
    d.numHoles = c.hole_count;
    d.holeIndices = c.holes;
    d.isLeftHanded = c.left_handed != 0;
    const int corners = std::accumulate(c.face_counts, c.face_counts + c.face_count, 0);
    std::vector<Far::TopologyDescriptor::FVarChannel> channels(c.fvar_count);
    for (int k = 0; k < c.fvar_count; ++k) {
        channels[k].numValues = c.fvar_values[k];
        channels[k].valueIndices = c.fvar_indices + std::size_t(k) * corners;
    }
    d.numFVarChannels = c.fvar_count;
    d.fvarChannels = channels.data();
    Sdc::Options sdc;
    sdc.SetVtxBoundaryInterpolation(Sdc::Options::VtxBoundaryInterpolation(c.boundary));
    sdc.SetFVarLinearInterpolation(Sdc::Options::FVarLinearInterpolation(c.uv_linear));
    sdc.SetTriangleSubdivision(Sdc::Options::TriangleSubdivision(c.triangles));
    using Factory = Far::TopologyRefinerFactory<Far::TopologyDescriptor>;
    const Sdc::SchemeType scheme = c.loop ? Sdc::SCHEME_LOOP : Sdc::SCHEME_CATMARK;
    std::unique_ptr<Refiner> r(Factory::Create(d, Factory::Options(scheme, sdc)));
    if (!r) {
        if (g_error.empty()) {
            g_error = "the cage topology is invalid";
        }
        return nullptr;
    }
    Refiner::AdaptiveOptions a(c.isolation);
    a.SetSecondaryLevel(c.smooth_isolation);
    a.useInfSharpPatch = true;
    a.considerFVarChannels = c.fvar_count > 0;
    r->RefineAdaptive(a);
    return r;
}

// Stencils for every point (cage points as single-weight stencils, refined points, then
// local points) of the vertex data or of face-varying channel `channel`, in terms of the cage.
void stencils(const Refiner& r, const Far::StencilTable* local, int channel, orr_osd& out,
              int sizes) {
    const bool fvar = channel >= 0;
    Far::StencilTableFactory::Options o;
    o.generateIntermediateLevels = true;
    o.generateControlVerts = true;
    o.generateOffsets = true;
    o.interpolationMode = fvar ? Far::StencilTableFactory::INTERPOLATE_FACE_VARYING
                               : Far::StencilTableFactory::INTERPOLATE_VERTEX;
    o.fvarChannel = fvar ? channel : 0;
    std::unique_ptr<const Far::StencilTable> refined(Far::StencilTableFactory::Create(r, o));
    std::unique_ptr<const Far::StencilTable> all;
    if (local && local->GetNumStencils() > 0) {
        all.reset(fvar ? Far::StencilTableFactory::AppendLocalPointStencilTableFaceVarying(
                             r, refined.get(), local, channel)
                       : Far::StencilTableFactory::AppendLocalPointStencilTable(r, refined.get(),
                                                                               local));
    }
    const Far::StencilTable& t = all ? *all : *refined;
    out.ints[sizes] = t.GetSizes();
    out.ints[sizes + 1].assign(t.GetControlIndices().begin(), t.GetControlIndices().end());
    out.floats[sizes + 2] = t.GetWeights();
}

int patch_type(Far::PatchDescriptor::Type t) {
    switch (t) {
    case Far::PatchDescriptor::REGULAR:
        return ORR_OSD_REGULAR;
    case Far::PatchDescriptor::GREGORY_BASIS:
        return ORR_OSD_GREGORY;
    case Far::PatchDescriptor::QUADS:
        return ORR_OSD_LINEAR;
    default:
        return -1;
    }
}

void param(const Far::PatchParam& p, std::vector<int>& out) {
    out.push_back(int(p.field0));
    out.push_back(int(p.field1));
}

// The patches of a refinement, for a cooked cage and for `orr_osd_surface` alike.
Far::PatchTableFactory::Options patch_options(const orr_osd_cage& c) {
    Far::PatchTableFactory::Options o(c.isolation);
    o.SetEndCapType(Far::PatchTableFactory::Options::ENDCAP_GREGORY_BASIS);
    o.useInfSharpPatch = true;
    o.includeBaseLevelIndices = true;
    o.generateVaryingTables = false;
    o.generateFVarTables = c.fvar_count > 0;
    o.includeFVarBaseLevelIndices = true;
    o.generateFVarLegacyLinearPatches = false;
    return o;
}

bool build(const orr_osd_cage& c, orr_osd& out) {
    std::unique_ptr<Refiner> r = refine(c);
    if (!r) {
        return false;
    }
    const int tables = ORR_OSD_TABLES_PER_CHANNEL * (c.fvar_count + 1);
    out.ints.resize(tables);
    out.floats.resize(tables);
    std::unique_ptr<Far::PatchTable> t(Far::PatchTableFactory::Create(*r, patch_options(c)));
    if (!t) {
        g_error = "OpenSubdiv built no patch table";
        return false;
    }
    stencils(*r, t->GetLocalPointStencilTable(), -1, out, ORR_OSD_STENCIL_SIZES);
    for (int k = 0; k < c.fvar_count; ++k) {
        stencils(*r, t->GetLocalPointFaceVaryingStencilTable(k), k, out,
                 ORR_OSD_TABLES_PER_CHANNEL * (k + 1));
    }
    for (int a = 0; a < t->GetNumPatchArrays(); ++a) {
        int type = patch_type(t->GetPatchArrayDescriptor(a).GetType());
        if (type < 0) {
            g_error = "OpenSubdiv made a patch type the cook does not store";
            return false;
        }
        for (int p = 0; p < t->GetNumPatches(a); ++p) {
            out.ints[ORR_OSD_PATCH_TYPES].push_back(type);
            Far::ConstIndexArray cvs = t->GetPatchVertices(a, p);
            out.ints[ORR_OSD_PATCH_CVS].insert(out.ints[ORR_OSD_PATCH_CVS].end(), cvs.begin(),
                                               cvs.end());
            param(t->GetPatchParam(a, p), out.ints[ORR_OSD_PATCH_PARAMS]);
            for (int k = 0; k < c.fvar_count; ++k) {
                const int base = ORR_OSD_TABLES_PER_CHANNEL * (k + 1);
                Far::PatchParam fp = t->GetPatchFVarPatchParam(a, p, k);
                Far::PatchDescriptor d = fp.IsRegular() ? t->GetFVarPatchDescriptorRegular(k)
                                                        : t->GetFVarPatchDescriptorIrregular(k);
                int fvar_type = patch_type(d.GetType());
                if (fvar_type < 0) {
                    g_error = "OpenSubdiv made a face-varying patch type the cook does not store";
                    return false;
                }
                out.ints[base + ORR_OSD_PATCH_TYPES].push_back(fvar_type);
                Far::ConstIndexArray v = t->GetPatchFVarValues(a, p, k);
                std::vector<int>& cvs_out = out.ints[base + ORR_OSD_PATCH_CVS];
                cvs_out.insert(cvs_out.end(), v.begin(), v.end());
                param(fp, out.ints[base + ORR_OSD_PATCH_PARAMS]);
            }
        }
    }
    return true;
}

void take_error(char* error, int len) {
    if (error && len > 0) {
        std::strncpy(error, g_error.c_str(), size_t(len) - 1);
        error[len - 1] = 0;
    }
    g_error.clear();
}

// A point of N numbers, as Far reads and writes them.
template <int N>
struct Point {
    double v[N];
    void Clear(void* = nullptr) {
        for (int k = 0; k < N; ++k) v[k] = 0;
    }
    void AddWithWeight(const Point& p, double w) {
        for (int k = 0; k < N; ++k) v[k] += w * p.v[k];
    }
};

// The most points a patch combines.
constexpr int MOST_CVS = 20;

}  // namespace

extern "C" {

// A place on the surface: a ptex face and where on it.
struct orr_osd_place {
    int ptex;
    double u, v;
};

}  // extern "C"

// The limit surface of a cage.
struct orr_osd_surface {
    std::unique_ptr<Refiner> refiner;
    std::unique_ptr<Far::PatchTable> patches;
    std::unique_ptr<Far::PatchMap> map;
    // The cage's topology: per face whether it is a hole, per face corner the edge that starts
    // there, and per edge and per point the `sharp_levels` of its sharpness.
    std::vector<int> holes, edges, sharp_edges, sharp_points;
};

// Values over a surface, `width` numbers for each point its patches combine: three or four.
struct orr_osd_field {
    const orr_osd_surface* surface;
    int channel;
    int width;
    std::vector<double> points;
};

namespace {

using Surface = orr_osd_surface;
using Field = orr_osd_field;

// The whole levels that something of this sharpness stays sharp for: 31 where that is all of them.
int sharp_levels(float sharpness) {
    return Sdc::Crease::IsInfinite(sharpness) ? 31 : int(sharpness);
}

bool surface_of(const orr_osd_cage& c, Surface& s) {
    s.refiner = refine(c);
    if (!s.refiner) {
        return false;
    }
    Far::PatchTableFactory::Options o = patch_options(c);
    o.SetPatchPrecision<double>();
    o.SetFVarPatchPrecision<double>();
    s.patches.reset(Far::PatchTableFactory::Create(*s.refiner, o));
    if (!s.patches) {
        g_error = "OpenSubdiv built no patch table";
        return false;
    }
    s.map.reset(new Far::PatchMap(*s.patches));
    const Far::TopologyLevel& t = s.refiner->GetLevel(0);
    for (int f = 0; f < t.GetNumFaces(); ++f) {
        s.holes.push_back(t.IsFaceHole(f));
        const Far::ConstIndexArray edges = t.GetFaceEdges(f);
        s.edges.insert(s.edges.end(), edges.begin(), edges.end());
    }
    for (int e = 0; e < t.GetNumEdges(); ++e) {
        s.sharp_edges.push_back(sharp_levels(t.GetEdgeSharpness(e)));
    }
    for (int v = 0; v < t.GetNumVertices(); ++v) {
        s.sharp_points.push_back(sharp_levels(t.GetVertexSharpness(v)));
    }
    return true;
}

// Fills `f`, whose `surface`, `channel` and `width` are set, from `values` of the cage: one per
// point, or per value of face-varying channel `channel` where that is not -1.
template <int N>
void field_of(const double* values, Field& f) {
    const Refiner& r = *f.surface->refiner;
    const Far::PatchTable& t = *f.surface->patches;
    const bool fvar = f.channel >= 0;
    auto count = [&](int l) {
        return fvar ? r.GetLevel(l).GetNumFVarValues(f.channel) : r.GetLevel(l).GetNumVertices();
    };
    const size_t refined =
        fvar ? r.GetNumFVarValuesTotal(f.channel) : r.GetNumVerticesTotal();
    const int local = fvar ? t.GetNumLocalPointsFaceVarying(f.channel) : t.GetNumLocalPoints();
    f.points.resize((refined + local) * N);
    std::copy(values, values + size_t(count(0)) * N, f.points.begin());
    auto* const points = reinterpret_cast<Point<N>*>(f.points.data());
    const Far::PrimvarRefinerReal<double> refiner(r);
    Point<N>* from = points;
    for (int l = 1; l <= r.GetMaxLevel(); ++l) {
        Point<N>* to = from + count(l - 1);
        if (fvar) {
            refiner.InterpolateFaceVarying(l, from, to, f.channel);
        } else {
            refiner.Interpolate(l, from, to);
        }
        from = to;
    }
    if (local > 0) {
        // `ComputeLocalPointValues` reads single precision stencils alone.
        const Far::StencilTableReal<double>* stencils =
            fvar ? t.GetLocalPointFaceVaryingStencilTable<double>(f.channel)
                 : t.GetLocalPointStencilTable<double>();
        stencils->UpdateValues(points, points + refined);
    }
}

// Writes `f` at each place to `out`, and with `slopes` its derivatives by u and by v after it.
// False where the surface has no patch.
template <int N>
bool evaluate(const Field& f, int count, const orr_osd_place* at, bool slopes, double* out) {
    const Far::PatchTable& t = *f.surface->patches;
    const auto* const points = reinterpret_cast<const Point<N>*>(f.points.data());
    auto* to = reinterpret_cast<Point<N>*>(out);
    const bool fvar = f.channel >= 0;
    for (int i = 0; i < count; ++i) {
        const double u = at[i].u, v = at[i].v;
        const Far::PatchTable::PatchHandle* h = f.surface->map->FindPatch(at[i].ptex, u, v);
        if (!h) {
            return false;
        }
        double w[3][MOST_CVS];
        double* du = slopes ? w[1] : nullptr;
        double* dv = slopes ? w[2] : nullptr;
        if (fvar) {
            t.EvaluateBasisFaceVarying(*h, u, v, w[0], du, dv, nullptr, nullptr, nullptr,
                                       f.channel);
        } else {
            t.EvaluateBasis(*h, u, v, w[0], du, dv);
        }
        const Far::ConstIndexArray cvs =
            fvar ? t.GetPatchFVarValues(*h, f.channel) : t.GetPatchVertices(*h);
        for (int d = 0; d < (slopes ? 3 : 1); ++d, ++to) {
            to->Clear();
            for (int c = 0; c < cvs.size(); ++c) {
                // A point beyond a boundary has no weight and no index.
                if (w[d][c] != 0) to->AddWithWeight(points[cvs[c]], w[d][c]);
            }
        }
    }
    return true;
}

// The `T` that `make` fills, or null with its error.
template <class T, class Make>
T* made(Make make, char* error, int error_len) {
    g_error.clear();
    try {
        std::unique_ptr<T> out(new T);
        if (make(*out)) {
            g_error.clear();
            return out.release();
        }
    } catch (const std::exception& e) {
        g_error = e.what();
    }
    take_error(error, error_len);
    return nullptr;
}

// The surface's points at `count` places as stencils over the cage's.
bool place_stencils(const Surface& s, int count, const orr_osd_place* places, orr_osd& out) {
    out.ints.resize(ORR_OSD_TABLES_PER_CHANNEL);
    out.floats.resize(ORR_OSD_TABLES_PER_CHANNEL);
    if (count == 0) {
        return true;  // The factory makes no table of no places.
    }
    using Factory = Far::LimitStencilTableFactoryReal<double>;
    Factory::LocationArrayVec at(count);
    for (int i = 0; i < count; ++i) {
        at[i].ptexIdx = places[i].ptex;
        at[i].numLocations = 1;
        at[i].s = &places[i].u;
        at[i].t = &places[i].v;
    }
    Factory::Options o;
    o.generate1stDerivatives = false;
    std::unique_ptr<const Far::LimitStencilTableReal<double>> t(
        Factory::Create(*s.refiner, at, nullptr, s.patches.get(), o));
    if (!t || t->GetNumStencils() != count) {
        g_error = "OpenSubdiv made no limit stencils";
        return false;
    }
    out.ints[ORR_OSD_STENCIL_SIZES] = t->GetSizes();
    out.ints[ORR_OSD_STENCIL_INDICES] = t->GetControlIndices();
    for (double w : t->GetWeights()) {
        out.floats[ORR_OSD_STENCIL_WEIGHTS].push_back(float(w));
    }
    return true;
}

}  // namespace

extern "C" {

orr_osd* orr_osd_build(const orr_osd_cage* cage, char* error, int error_len) {
    return made<orr_osd>([&](orr_osd& out) { return build(*cage, out); }, error, error_len);
}

orr_osd_surface* orr_osd_surface_new(const orr_osd_cage* cage, char* error, int error_len) {
    auto make = [&](orr_osd_surface& out) { return surface_of(*cage, out); };
    return made<orr_osd_surface>(make, error, error_len);
}

void orr_osd_surface_free(orr_osd_surface* surface) { delete surface; }

// The length of a table of the cage's topology, in the order `orr_osd_surface` holds them; its
// values in `data`.
int orr_osd_surface_topology(const orr_osd_surface* s, int table, const int** data) {
    const std::vector<int>* tables[] = {&s->holes, &s->edges, &s->sharp_edges, &s->sharp_points};
    *data = tables[table]->data();
    return int(tables[table]->size());
}

// The first three tables of `orr_osd_table`, for `place_stencils`.
orr_osd* orr_osd_surface_stencils(const orr_osd_surface* s, int count,
                                  const orr_osd_place* places, char* error, int error_len) {
    auto make = [&](orr_osd& out) { return place_stencils(*s, count, places, out); };
    return made<orr_osd>(make, error, error_len);
}

// The field of `values`, for `field_of`; `surface` must outlive it.
orr_osd_field* orr_osd_field_new(const orr_osd_surface* surface, int channel, int width,
                                 const double* values, char* error, int error_len) {
    auto make = [&](orr_osd_field& out) {
        out.surface = surface;
        out.channel = channel;
        out.width = width;
        if (width == 3) {
            field_of<3>(values, out);
        } else {
            field_of<4>(values, out);
        }
        return true;
    };
    return made<orr_osd_field>(make, error, error_len);
}

void orr_osd_field_free(orr_osd_field* field) { delete field; }

// `evaluate` for `field`, from any number of threads at once.
int orr_osd_field_at(const orr_osd_field* field, int count, const orr_osd_place* places,
                     int slopes, double* out) {
    return field->width == 3 ? evaluate<3>(*field, count, places, slopes != 0, out)
                             : evaluate<4>(*field, count, places, slopes != 0, out);
}

void orr_osd_free(orr_osd* osd) { delete osd; }

int orr_osd_version() { return OPENSUBDIV_VERSION_NUMBER; }

// The table's length; its ints or floats in `data`.
int orr_osd_table(const orr_osd* osd, int table, const void** data) {
    if (!osd->floats[table].empty()) {
        *data = osd->floats[table].data();
        return int(osd->floats[table].size());
    }
    *data = osd->ints[table].data();
    return int(osd->ints[table].size());
}

}  // extern "C"
