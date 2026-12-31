// The air over the ground map: a limited-area model of a stratified atmosphere flowing over relief,
// stepped along the clouds' clock. What the clouds take from it is how far the ground has moved the
// air at each point.
//
// The state is the wind's departure from the wind that carries the clouds, on the faces of cells
// whose columns stand on the sphere and whose levels grow with height, and at their middles the
// displacement of air and its buoyancy. A step is
//
// 1. `advect`: semi-Lagrangian transport of the wind along its midpoints (Staniforth and Cote 1991,
//    Mon. Weather Rev. 119), buoyancy, the Coriolis force, drag on the ground, and Rayleigh damping
//    of the waves that would come back from the top and the sides (Klemp and Lilly 1978, J. Atmos.
//    Sci. 35);
// 2. `divergence`, `relax_red`, `relax_black`: the pressure, implicit in time so that sound sets no
//    limit on the step (Tapp and White 1976, Q. J. R. Meteorol. Soc. 102), with the air's density
//    falling with height, solved by over-relaxation of whole columns at a time;
// 3. `project`: the pressure's push. Cells the ground fills in part have smaller faces (Adcroft,
//    Hill and Marshall 1997, Mon. Weather Rev. 125);
// 4. `carry`: transport of the displacement and the buoyancy by the new wind. Air in cloud warms as
//    its water condenses, so it resists lifting less (Durran and Klemp 1982, J. Atmos. Sci. 39).
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_atmosphere.clouds;

struct Root
{
    CloudsGpu* clouds;
    // Per cell, a column's cells one after another: pressure over density, m^2/s^2, the right-hand
    // side of its equation, and the open shares of the faces toward lower x, y and z, 10 bits each.
    float* pressure;
    float* demand;
    uint* open;
    // Per cell, how fast eddies spread momentum along the ground and up, m^2/s, and the share of its
    // air that is in cloud.
    float4* stirred;
    // Per column, the ground's height, m.
    float* ground;
    // Per level, and one past the last: the altitude of its bottom, m, and the air's density there and
    // in its middle over that at the sea.
    float4* levels;
    // The bounds `CloudsGpu.flow_most` holds.
    float2* most;
    TextureIndex wind;
    TextureIndex air;
    WImage3D<float4> wind_store;
    WImage3D<float4> air_store;
    // The displacement a step before `air`'s, and what the clouds see between the two.
    TextureIndex air_before;
    WImage3D<float4> shown;
    TextureIndex shown_read;
    float share;
    // Width of a cell, m, the step, s, twice the planet's turn about the middle's zenith, 1/s, and
    // the relaxation factor.
    float cell;
    float dt;
    float coriolis;
    float omega;
    // The drag coefficient of the lowest cell over land.
    float land_drag;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    // The winds that carry the clouds at their shell's bottom, in xy, and top, along the map's axes, m/s.
    float4 winds;
    // Rows of the rotation that undoes the low wind at the step's time (`CloudsGpu.carried`).
    float4 carried0;
    float4 carried1;
    float4 carried2;
}
ORR_ROOT(Root);

static const uint N = FLOW_CELLS;
static const uint K = FLOW_LEVELS;

// The height over which the air's density falls by e, m, and the speed of sound, m/s.
static const float DENSITY_HEIGHT = 9000.0;
[Host] static const uint SOUND = 330;
// How fast the damping layers stop a departure, 1/s: at the top, over some of the waves' periods,
// and at the sides.
static const float TOP_DAMPING = 0.02;
static const float SIDE_DAMPING = 0.005;
// The part of the map's width along each side that is damped.
static const float SIDE = 0.1;
// The drag coefficient of the lowest cell over water, whose roughness is 0.2 mm (`Root.land_drag`).
static const float WATER_DRAG = 1.0356e-3;
// How long air's shift along the ground lasts, s: eddies replace the features it shears.
static const float MEMORY = 1800.0;
// How long air in cloud stays apart from the air around it, s: the turnover of the kilometer-wide
// eddies that stir it. Nothing else brings back air that condensation keeps as light as its
// surroundings.
static const float STIRRED = 1000.0;

float face_altitude(uint k)
{
    return root.levels[k].x;
}

float density(float altitude)
{
    return exp(-altitude / DENSITY_HEIGHT);
}

// The density in a level's middle.
float density_in(uint k)
{
    return root.levels[k].z;
}

// The density at a level's bottom.
float density_under(uint k)
{
    return root.levels[k].y;
}

uint cell_index(uint3 i)
{
    return i.z + K * (i.x + N * i.y);
}

// The open shares of a cell's faces toward lower x, y and z. Faces around the map are open, and the
// air's top is not.
float3 openness(uint3 i)
{
    if (i.z >= K)
        return float3(0.0);
    if (i.x >= N || i.y >= N)
        return float3(1.0, 1.0, 0.0);
    uint o = root.open[cell_index(i)];
    return float3(float(o & 1023), float((o >> 10) & 1023), float(o >> 20)) / 1023.0;
}

// The wind that carries the clouds at an altitude.
float2 carrying_wind(float altitude)
{
    CloudsGpu* c = root.clouds;
    return lerp(root.winds.xy, root.winds.zw, saturate((altitude - c.bottom) / (c.top - c.bottom)));
}

// Points are in cells: a cell's middle is at its index plus one half.
float altitude_at(float3 g)
{
    return flow_altitude(clamp(g.z / float(K), 0.0, 1.0), root.clouds.flow_top);
}

float4 linear_at(TextureIndex field, float3 g)
{
    return field.get<Texture3D<float4>>().SampleLevel(root.clouds.clamped.get(), g / float3(float(N), float(N), float(K)), 0.0);
}

// Catmull and Rom's weights of the four values around a point at share `t` between the middle two.
void cubic_weights(float3 t, out float3 w0, out float3 w1, out float3 w2, out float3 w3)
{
    w0 = t * (-0.5 + t * (1.0 - 0.5 * t));
    w1 = 1.0 + t * t * (-2.5 + 1.5 * t);
    w2 = t * (0.5 + t * (2.0 - 1.5 * t));
    w3 = t * t * (-0.5 + 0.5 * t);
}

// A field by Catmull and Rom's cubic, without the corners of its cube.
float4 cubic_at(TextureIndex field, float3 g)
{
    g.z = clamp(g.z, 0.5, float(K) - 0.5);
    float3 t = frac(g - 0.5);
    float3 at = g - t;
    float3 w0, w1, w2, w3;
    cubic_weights(t, w0, w1, w2, w3);
    float3 w = w1 + w2;
    float3 m = at + w2 / w;
    float3 arm = float3(w.y * w.z, w.x * w.z, w.x * w.y);
    float4 sum = w.x * w.y * w.z * linear_at(field, m);
    sum += w0.x * arm.x * linear_at(field, float3(at.x - 1.0, m.yz));
    sum += w3.x * arm.x * linear_at(field, float3(at.x + 2.0, m.yz));
    sum += w0.y * arm.y * linear_at(field, float3(m.x, at.y - 1.0, m.z));
    sum += w3.y * arm.y * linear_at(field, float3(m.x, at.y + 2.0, m.z));
    sum += w0.z * arm.z * linear_at(field, float3(m.xy, at.z - 1.0));
    sum += w3.z * arm.z * linear_at(field, float3(m.xy, at.z + 2.0));
    return sum / (w.x * w.y * w.z + dot(w0 + w3, arm));
}

// `cubic_at` kept within the values it lies between (Bermejo and Staniforth 1992, Mon. Weather Rev.
// 120), so that what air carries stays what some air brought.
float4 carried_at(TextureIndex field, float3 g)
{
    float3 at = floor(float3(g.xy, clamp(g.z, 0.5, float(K) - 0.5)) - 0.5) + 0.5;
    float4 low = linear_at(field, at);
    float4 high = low;
    [ForceUnroll]
    for (uint i = 1; i < 8; ++i)
    {
        float4 v = linear_at(field, at + float3(float(i & 1), float((i >> 1) & 1), float(i >> 2)));
        low = min(low, v);
        high = max(high, v);
    }
    return clamp(cubic_at(field, g), low, high);
}

// The altitude at a point as `cubic_at` has it from the altitudes of the cells' middles.
float carried_altitude(float z)
{
    float s = clamp(z - 0.5, 0.0, float(K - 1));
    float k = floor(s);
    float3 w0, w1, w2, w3;
    cubic_weights(float3(s - k), w0, w1, w2, w3);
    float4 at = clamp(k + float4(-1.0, 0.0, 1.0, 2.0), 0.0, float(K - 1)) + 0.5;
    float top = root.clouds.flow_top;
    return w0.x * flow_altitude(at.x / float(K), top) + w1.x * flow_altitude(at.y / float(K), top)
        + w2.x * flow_altitude(at.z / float(K), top) + w3.x * flow_altitude(at.w / float(K), top);
}

// The lowest cell of a column that is not all ground.
uint lowest_open(uint2 at)
{
    float ground = root.ground[at.x + N * at.y];
    uint k = 0;
    while (k + 1 < K && face_altitude(k + 1) <= ground)
        ++k;
    return k;
}

// Each component of the wind lies half a cell toward lower indices.
float3 departure_at(float3 g)
{
    return float3(linear_at(root.wind, g + float3(0.5, 0.0, 0.0)).x, linear_at(root.wind, g + float3(0.0, 0.5, 0.0)).y,
                  linear_at(root.wind, g + float3(0.0, 0.0, 0.5)).z);
}

// The wind at a point, in cells per second.
float3 speed_at(float3 g)
{
    float3 v = departure_at(g);
    v.xy += carrying_wind(altitude_at(g));
    float top = root.clouds.flow_top;
    float s = clamp(g.z / float(K), 0.0, 1.0);
    float level = (flow_altitude(s + 0.5 / float(K), top) - flow_altitude(s - 0.5 / float(K), top));
    return v / float3(root.cell, root.cell, level);
}

// Halfway to where the air at a point was a step ago.
float3 halfway(float3 g)
{
    return g - 0.5 * root.dt * speed_at(g);
}

float3 inside(float3 g)
{
    return float3(g.xy, clamp(g.z, 0.0, float(K)));
}

float3 origin_of(float3 g)
{
    return inside(g - root.dt * speed_at(inside(halfway(g))));
}

// How fast a departure at a point is damped, 1/s.
float damping(float3 g)
{
    CloudsGpu* c = root.clouds;
    float up = saturate((altitude_at(g) - c.top) / (c.flow_top - c.top));
    float2 e = min(g.xy, float(N) - g.xy) / (SIDE * float(N));
    float side = saturate(1.0 - min(e.x, e.y));
    return TOP_DAMPING * up * up + SIDE_DAMPING * side * side;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void openings(uint3 id: SV_DispatchThreadID)
{
    float here = root.ground[id.x + N * id.y];
    float west = id.x > 0 ? max(here, root.ground[id.x - 1 + N * id.y]) : 0.0;
    float back = id.y > 0 ? max(here, root.ground[id.x + N * (id.y - 1)]) : 0.0;
    for (uint k = 0; k < K; ++k)
    {
        float2 z = float2(face_altitude(k), face_altitude(k + 1));
        float2 side = saturate((z.y - float2(west, back)) / (z.y - z.x));
        uint2 o = uint2(1023.0 * side + 0.5);
        uint below = k > 0 && here < z.x ? 1023 : 0;
        root.open[cell_index(uint3(id.xy, k))] = o.x | o.y << 10 | below << 20;
        root.pressure[cell_index(uint3(id.xy, k))] = 0.0;
        root.wind_store.store(uint3(id.xy, k), float4(0.0));
        root.air_store.store(uint3(id.xy, k), float4(0.0));
    }
}

static const float GRAVITY = 9.81;
static const float DRY_LAPSE = 0.00976;

// The square of the frequency air bobs at, 1/s^2, in the standard atmosphere, for the share `cloudy`
// of it that condenses as it rises. Convection keeps air that would rise by itself in cloud from
// being unstable at the size of a cell: the clouds' own shapes stand for it.
float stability(float altitude, float cloudy)
{
    float lapse = altitude < 11000.0 ? 0.0065 : 0.0;
    float t = 288.15 - 0.0065 * min(altitude, 11000.0);
    float p = altitude < 11000.0 ? 101325.0 * pow(t / 288.15, 5.2559) : 22632.0 * exp(-(altitude - 11000.0) / 6341.6);
    // Bolton 1980, Mon. Weather Rev. 108, and the moist adiabat's lapse.
    float vapor = 611.2 * exp(17.67 * (t - 273.15) / (t - 29.65));
    float mixing = 0.622 * vapor / (p - vapor);
    float moist = GRAVITY * (1.0 + 2.501e6 * mixing / (287.0 * t)) / (1004.0 + 2.501e6 * 2.501e6 * mixing * 0.622 / (287.0 * t * t));
    return GRAVITY / t * lerp(DRY_LAPSE - lapse, max(moist - lapse, 0.0), cloudy);
}

// The zenith and altitude of a point over the map.
PlanetPoint planet_at(float3 g)
{
    CloudsGpu* c = root.clouds;
    float2 at = (g.xy / float(N) - 0.5) / c.ground_axes[0].w;
    PlanetPoint p;
    p.up = normalize(c.ground_axes[2].xyz + at.x * c.ground_axes[0].xyz + at.y * c.ground_axes[1].xyz);
    p.altitude = altitude_at(g);
    return p;
}

// Eddies smaller than the cells mix the air where it shears or overturns (Smagorinsky 1963, Mon.
// Weather Rev. 91; Lilly 1962, Tellus 14): their size in cells, and how much faster they carry heat
// than momentum.
static const float EDDY_SIZE = 0.2;
static const float EDDY_HEAT = 3.0;
// The most a step may mix a cell with its neighbors on one axis and stay stable.
static const float MOST_MIXED = 0.15;

float3 whole_wind(float3 g)
{
    float3 v = departure_at(g);
    v.xy += carrying_wind(altitude_at(g));
    return v;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void stir(uint3 id: SV_DispatchThreadID)
{
    float3 g = float3(id) + 0.5;
    float3 below = float3(g.xy, max(g.z - 1.0, float(lowest_open(id.xy)) + 0.5));
    float3 above = float3(g.xy, min(g.z + 1.0, float(K) - 0.5));
    float rise = max(altitude_at(above) - altitude_at(below), 1.0);
    float3 x = (whole_wind(g + float3(1.0, 0.0, 0.0)) - whole_wind(g - float3(1.0, 0.0, 0.0))) / (2.0 * root.cell);
    float3 y = (whole_wind(g + float3(0.0, 1.0, 0.0)) - whole_wind(g - float3(0.0, 1.0, 0.0))) / (2.0 * root.cell);
    float3 z = (whole_wind(above) - whole_wind(below)) / rise;
    float3 bent = float3(x.y + y.x, x.z + z.x, y.z + z.y);
    float shear = 2.0 * (x.x * x.x + y.y * y.y + z.z * z.z) + dot(bent, bent);

    float4 carried[3] = { root.carried0, root.carried1, root.carried2 };
    PlanetPoint p = planet_at(g);
    float4 air = linear_at(root.air, g);
    float cloudy = cloud_share(root.clouds, p, air.xy, air.z, carried);
    float bobs = stability(p.altitude, cloudy) + (linear_at(root.air, above).w - linear_at(root.air, below).w) / rise;
    float rate = sqrt(max(shear - EDDY_HEAT * bobs, 0.0));
    float2 size = EDDY_SIZE * float2(root.cell, pow(root.cell * root.cell * (face_altitude(id.z + 1) - face_altitude(id.z)), 1.0 / 3.0));
    root.stirred[cell_index(id)] = float4(size * size * rate, cloudy, 0.0);
}

// What the eddies of a step add to a field at a cell, whose neighbors are its own around it.
float4 mixed(TextureIndex field, uint3 id, float more)
{
    Texture3D<float4> f = field.get<Texture3D<float4>>();
    float2 k = more * root.dt * root.stirred[cell_index(id)].xy;
    int3 i = int3(id);
    int last = int(N) - 1;
    float4 here = f.Load(int4(i, 0));
    float4 sides = f.Load(int4(max(i.x - 1, 0), i.yz, 0)) + f.Load(int4(min(i.x + 1, last), i.yz, 0))
        + f.Load(int4(i.x, max(i.y - 1, 0), i.z, 0)) + f.Load(int4(i.x, min(i.y + 1, last), i.z, 0));
    float thick = face_altitude(id.z + 1) - face_altitude(id.z);
    return min(k.x / (root.cell * root.cell), MOST_MIXED) * (sides - 4.0 * here)
        + min(k.y / (thick * thick), MOST_MIXED)
            * (f.Load(int4(i.xy, max(i.z - 1, 0), 0)) + f.Load(int4(i.xy, min(i.z + 1, int(K) - 1), 0)) - 2.0 * here);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void advect(uint3 id: SV_DispatchThreadID)
{
    float3 middle = float3(id) + 0.5;
    float3 open = openness(id);
    float3 below = id.z > 0 ? openness(id - uint3(0, 0, 1)) : float3(0.0);
    bool land = root.ground[id.x + N * id.y] > 0.0;
    float thick = face_altitude(id.z + 1) - face_altitude(id.z);
    float3 now = float3(0.0);
    [ForceUnroll]
    for (uint i = 0; i < 3; ++i)
    {
        float3 half = float3(i == 0 ? 0.5 : 0.0, i == 1 ? 0.5 : 0.0, i == 2 ? 0.5 : 0.0);
        float3 g = middle - half;
        float3 from = origin_of(g);
        float v = cubic_at(root.wind, from + half)[i];
        float damp = damping(g);
        if (i == 2)
            v += root.dt * cubic_at(root.air, from).w;
        else
        {
            // The carrying wind is in balance with a pressure of its own, so the planet turns only
            // the departure from it.
            float3 other = departure_at(from);
            float2 there = carrying_wind(altitude_at(from));
            float2 here = carrying_wind(altitude_at(g));
            v += root.dt * root.coriolis * (i == 0 ? -other.y : other.x);
            float whole = v + there[i];
            // The carrying wind is in balance with the drag of water too.
            if (open[i] > 0.0 && below[i] < 1.0)
            {
                float share = root.dt / (thick * open[i]);
                whole = (whole + share * WATER_DRAG * length(here) * here[i])
                    / (1.0 + share * (land ? root.land_drag : WATER_DRAG) * length(there + other.xy));
            }
            v = whole - here[i];
        }
        now[i] = v / (1.0 + root.dt * damp);
    }
    root.wind_store.store(id, float4(now + mixed(root.wind, id, 1.0).xyz, 0.0));
}

// The mass that a second takes out of a cell, over its area on the ground, in units of the density at
// the sea.
float outflow(uint3 i)
{
    Texture3D<float4> wind = root.wind.get<Texture3D<float4>>();
    float2 z = float2(face_altitude(i.z), face_altitude(i.z + 1));
    float2 carrying = carrying_wind(0.5 * (z.x + z.y));
    float3 here = wind.Load(int4(int3(i), 0)).xyz;
    float east = i.x + 1 < N ? wind.Load(int4(int3(i) + int3(1, 0, 0), 0)).x : 0.0;
    float front = i.y + 1 < N ? wind.Load(int4(int3(i) + int3(0, 1, 0), 0)).y : 0.0;
    float above = i.z + 1 < K ? wind.Load(int4(int3(i) + int3(0, 0, 1), 0)).z : 0.0;
    float3 o = openness(i);
    float across = openness(i + uint3(1, 0, 0)).x * (carrying.x + east) - o.x * (carrying.x + here.x)
        + openness(i + uint3(0, 1, 0)).y * (carrying.y + front) - o.y * (carrying.y + here.y);
    return density_in(i.z) * (z.y - z.x) * across / root.cell
        + density_under(i.z + 1) * openness(i + uint3(0, 0, 1)).z * above - density_under(i.z) * o.z * here.z;
}

// What a cell's own pressure weighs in its equation for being squeezed.
float squeeze(uint k)
{
    float2 z = float2(face_altitude(k), face_altitude(k + 1));
    float reach = float(SOUND) * root.dt;
    return density_in(k) * (z.y - z.x) / (reach * reach);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void divergence(uint3 id: SV_DispatchThreadID)
{
    uint i = cell_index(id);
    root.demand[i] = squeeze(id.z) * root.pressure[i] - outflow(id) / root.dt;
}

// Solves every second column's pressure for its neighbors' (Thomas's elimination), and steps past it.
void relax(uint2 half, uint color)
{
    uint2 at = uint2(2 * half.x + ((half.y + color) & 1), half.y);
    float upper[FLOW_LEVELS];
    float value[FLOW_LEVELS];
    float below = 0.0;
    float2 z = float2(0.0, face_altitude(1));
    float before_upper = 0.0;
    float before_value = 0.0;
    for (uint k = 0; k < K; ++k)
    {
        uint3 i = uint3(at, k);
        float next = face_altitude(min(k + 2, K));
        float side = density_in(k) * (z.y - z.x) / (root.cell * root.cell);
        float3 o = openness(i);
        float4 a = side * float4(at.x > 0 ? o.x : 0.0, at.x + 1 < N ? openness(i + uint3(1, 0, 0)).x : 0.0,
                                 at.y > 0 ? o.y : 0.0, at.y + 1 < N ? openness(i + uint3(0, 1, 0)).y : 0.0);
        float above = k + 1 < K ? density_under(k + 1) * openness(i + uint3(0, 0, 1)).z / (0.5 * (next - z.x)) : 0.0;
        float d = squeeze(k) + a.x + a.y + a.z + a.w + above + below;
        float r = root.demand[cell_index(i)];
        if (a.x > 0.0)
            r += a.x * root.pressure[cell_index(i - uint3(1, 0, 0))];
        if (a.y > 0.0)
            r += a.y * root.pressure[cell_index(i + uint3(1, 0, 0))];
        if (a.z > 0.0)
            r += a.z * root.pressure[cell_index(i - uint3(0, 1, 0))];
        if (a.w > 0.0)
            r += a.w * root.pressure[cell_index(i + uint3(0, 1, 0))];
        float pivot = 1.0 / (d - below * before_upper);
        before_upper = above * pivot;
        before_value = (r + below * before_value) * pivot;
        upper[k] = before_upper;
        value[k] = before_value;
        below = above;
        z = float2(z.y, next);
    }
    float solved = 0.0;
    for (uint k = K; k-- > 0;)
    {
        solved = value[k] + upper[k] * solved;
        uint i = cell_index(uint3(at, k));
        root.pressure[i] = lerp(root.pressure[i], solved, root.omega);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void relax_red(uint3 id: SV_DispatchThreadID)
{
    relax(id.xy, 0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void relax_black(uint3 id: SV_DispatchThreadID)
{
    relax(id.xy, 1);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void project(uint3 id: SV_DispatchThreadID)
{
    Texture3D<float4> wind = root.wind.get<Texture3D<float4>>();
    // Faces in the ground take the wind of the open one over them, which transport near the ground
    // reads: the ground's drag is `advect`'s.
    float2 last = float2(0.0);
    for (uint k = K; k-- > 0;)
    {
        uint3 i = uint3(id.xy, k);
        float2 z = float2(face_altitude(k), face_altitude(k + 1));
        float2 carrying = carrying_wind(0.5 * (z.x + z.y));
        float3 v = wind.Load(int4(int3(i), 0)).xyz;
        float3 o = openness(i);
        float p = root.pressure[cell_index(i)];
        float2 push = float2(0.0);
        if (id.x > 0)
            push.x = (p - root.pressure[cell_index(i - uint3(1, 0, 0))]) / root.cell;
        if (id.y > 0)
            push.y = (p - root.pressure[cell_index(i - uint3(0, 1, 0))]) / root.cell;
        last.x = o.x > 0.0 ? carrying.x + v.x - root.dt * push.x : last.x;
        last.y = o.y > 0.0 ? carrying.y + v.y - root.dt * push.y : last.y;
        float up = 0.0;
        if (o.z > 0.0)
            up = v.z - root.dt * (p - root.pressure[cell_index(i - uint3(0, 0, 1))]) / (0.5 * (z.y - face_altitude(k - 1)));
        root.wind_store.store(i, float4(last - carrying, up, 0.0));
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void levels(uint3 id: SV_DispatchThreadID)
{
    float top = root.clouds.flow_top;
    for (uint k = 0; k <= K; ++k)
    {
        float bottom = flow_altitude(float(k) / float(K), top);
        float middle = 0.5 * (bottom + flow_altitude(float(k + 1) / float(K), top));
        root.levels[k] = float4(bottom, density(bottom), density(middle), 0.0);
    }
}

[shader("compute")]
[numthreads(4, 4, 4)]
void carry(uint3 id: SV_DispatchThreadID)
{
    // Cells in the ground hold what the lowest air over them does.
    float3 g = float3(float2(id.xy), float(max(id.z, lowest_open(id.xy)))) + 0.5;
    float3 middle = inside(halfway(g));
    float3 wind = departure_at(middle);
    float3 from = inside(g - root.dt * speed_at(middle));
    from.z = max(from.z, float(lowest_open(uint2(clamp(from.xy, 0.0, float(N) - 1.0)))) + 0.5);
    float4 air = carried_at(root.air, from);

    air += mixed(root.air, uint3(g), EDDY_HEAT);
    float cloudy = root.stirred[cell_index(uint3(g))].z;
    // The path's own climb, not the wind's, or the altitude that air came from would drift.
    float climb = carried_altitude(g.z) - carried_altitude(from.z);
    float damp = 1.0 + root.dt * damping(g);
    air.xy = (air.xy + root.dt * wind.xy) / (damp + root.dt / MEMORY);
    damp += root.dt * cloudy / STIRRED;
    air.z = (air.z + climb) / damp;
    air.w = (air.w - stability(altitude_at(g), cloudy) * climb) / damp;
    root.air_store.store(id, air);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void show(uint3 id: SV_DispatchThreadID)
{
    float4 now = root.air.get<Texture3D<float4>>().Load(int4(int3(id), 0));
    float4 before = root.air_before.get<Texture3D<float4>>().Load(int4(int3(id), 0));
    root.shown.store(id, float4(lerp(before.xyz, now.xyz, root.share), 0.0));
}

// Each block's bounds hold what a filtered look anywhere in it reads.
[shader("compute")]
[numthreads(8, 8, 1)]
void bounds(uint3 id: SV_DispatchThreadID)
{
    Texture3D<float4> shown = root.shown_read.get<Texture3D<float4>>();
    int3 low = int3(max(int2(id.xy * FLOW_BLOCK) - 1, int2(0)), 0);
    int3 high = int3(min(int2((id.xy + 1) * FLOW_BLOCK) + 1, int2(int(N))), int(K));
    float2 most = float2(0.0);
    for (int z = low.z; z < high.z; ++z)
        for (int y = low.y; y < high.y; ++y)
            for (int x = low.x; x < high.x; ++x)
            {
                float3 moved = shown.Load(int4(x, y, z, 0)).xyz;
                most = max(most, float2(length(moved.xy), abs(moved.z)));
            }
    root.most[id.x + N / FLOW_BLOCK * id.y] = most;
}

// Merges the blocks two by two, again and again.
[shader("compute")]
[numthreads(1, 1, 1)]
void merge(uint3 id: SV_DispatchThreadID)
{
    uint side = N / FLOW_BLOCK;
    uint from = 0;
    for (uint i = 0; i < FLOW_MERGES; ++i)
    {
        uint to = from + side * side;
        uint next = side / 2;
        for (uint j = 0; j < next * next; ++j)
        {
            uint first = from + 2 * (j % next) + side * 2 * (j / next);
            root.most[to + j] = max(max(root.most[first], root.most[first + 1]), max(root.most[first + side], root.most[first + side + 1]));
        }
        from = to;
        side = next;
    }
}
