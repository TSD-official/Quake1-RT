// RTQuake - what every shader of the Metal backend shares: the structures of
// rt_shared.h, a few constants and color helpers.  (The scene access, materials
// and lights of dxr/shaders/rt_common.hlsli are in pathtrace.metal here: only
// the tracer reads the scene.)

#ifndef RT_COMMON_H
#define RT_COMMON_H

#include <metal_stdlib>
using namespace metal;

#include "rt_shared.h"

#define PI			3.14159265358979f
#define INV_PI		0.31830988618f
#define RAY_EPS		0.03f

constexpr sampler g_linearWrap (filter::linear, address::repeat, mip_filter::none);
constexpr sampler g_linearClamp (filter::linear, address::clamp_to_edge, mip_filter::none);

static inline float luminance (float3 c) { return dot (c, float3 (0.2126f, 0.7152f, 0.0722f)); }

// linear -> sRGB
static inline float3 to_srgb (float3 c)
{
	return select (1.055f * pow (max (c, 1e-6f), 1.0f / 2.4f) - 0.055f, c * 12.92f, c <= 0.0031308f);
}

// where a camera given as origin, forward (w = tan of half the horizontal fov), right
// (w = tan of half the vertical fov) and up sees a world position: the pixel position
// (y down) in an image of size wh.  False behind the camera.
static inline bool project_camera (float3 wpos, float3 org, float4 fwd, float4 right, float3 up, float2 wh, float2 &pxy, float &z)
{
	float3 v = wpos - org;
	z = dot (v, fwd.xyz);
	pxy = 0;
	if (z <= 1e-3f)
		return false;
	float x = dot (v, right.xyz) / (z * fwd.w);
	float y = dot (v, up) / (z * right.w);
	pxy = float2 ((x * 0.5f + 0.5f) * wh.x, (0.5f - y * 0.5f) * wh.y);
	return true;
}

// where a point that belongs to an object is in the other frame (the motion table of
// frame generation, by object id: 1 the world, above that entity number + 1)
static inline float3 moved_point (const device GpuFgMotion *table, uint entries, float3 w, uint obj, bool toPrev)
{
	if (obj < 2 || obj >= entries)
		return w;			// the world, or an object nothing is known about
	GpuFgMotion m = table[obj];
	float4 p = float4 (w, 1);
	if (toPrev)
		return float3 (dot (m.ba0, p), dot (m.ba1, p), dot (m.ba2, p));
	return float3 (dot (m.ab0, p), dot (m.ab1, p), dot (m.ab2, p));
}

#endif
