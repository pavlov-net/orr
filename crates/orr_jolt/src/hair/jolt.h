// Jolt's macros for its shaders, changed so that a shader reads its buffers by address: the
// pointers in its root are its bindings, after those to its constants. Each has a p before its name,
// which is a macro that reads it.
#pragma once
// Jolt tests integers as booleans.
#pragma warning(disable : 30081)
#include "ShaderCore.h"
#define JPH_SHADER_OVERRIDE_MACROS

#undef JPH_SHADER_CONSTANTS_BEGIN
#undef JPH_SHADER_CONSTANTS_END
#define JPH_SHADER_CONSTANTS_BEGIN(type, name) struct type {
#define JPH_SHADER_CONSTANTS_END(type) }

#undef JPH_SHADER_BUFFER
#undef JPH_SHADER_RW_BUFFER
#define JPH_SHADER_BUFFER(type) type*
#define JPH_SHADER_RW_BUFFER(type) type*

#undef JPH_SHADER_BIND_BEGIN
#undef JPH_SHADER_BIND_END
#undef JPH_SHADER_BIND_BUFFER
#undef JPH_SHADER_BIND_RW_BUFFER
#define JPH_SHADER_BIND_BUFFER(type, name) type* p##name;
#define JPH_SHADER_BIND_RW_BUFFER(type, name) type* p##name;
// Jolt's own would replace the name first.
#define JPH_SHADER_BIND_SCALP_VERTICES(name) JPH_float3* p##name;
#define JPH_SHADER_BIND_SCALP_TRIANGLES(name) JPH_uint* p##name;
#define JPH_SHADER_BIND_RENDER_POSITIONS(name) JPH_float3* p##name;

// An int4 whose members atomics can add to: Metal can't take the address of a vector's.
struct Words
{
    int x;
    int y;
    int z;
    int w;
}

// Before the macros that read the constants.
#include "HairStructs.h"
