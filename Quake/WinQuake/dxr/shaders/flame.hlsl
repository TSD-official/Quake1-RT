// RTQuake - the flames as volumes of light (rt_flame, rt/rt_flame.c), added to the shaded
// view of the tracer (rt_mode 2) and of the rasterizer (rt_mode 3): the port of the Metal
// backend's flame_vertex, flame_fragment and flame_resolve (mtl/shaders/pathtrace.metal).
//
// A flame is a closed surface around a volume that gives off light: e per unit of
// length, by the height in the flame (yellow white at the base, then orange, red at the
// tips: FLAME_C*) and by the distance from its axis (the core is the hottest:
// FLAME_CORE).  A ray gets the integral of e over its stretches inside the surface, up
// to the opaque surface the pixel shows.  The surface is drawn after the view is shaded
// (and denoised), into an image of its own with blending that adds up: where the ray
// crosses a face it adds the integral from a point of reference to the crossing, positive
// where it leaves the volume and negative where it enters, so the sum is the integral over
// the stretches inside in whatever order the faces arrive.  A crossing behind the opaque
// surface counts as if it were on it; the point of reference is there too (or on the edge
// of the flame's bounding sphere when the surface lies beyond it), so a flame behind a
// wall adds exactly nothing and the numbers stay those of the flame's size.  e is a
// polynomial along a ray, so the integral is exact.  The alpha channel adds up the length
// of the ray inside, for the heat haze.
//
// A second image keeps the nearest entry (red, blended to the minimum) and the farthest
// exit (alpha, to the maximum) of the pixel's ray.  flame_resolve takes the turbulence of
// the fire from there: a noise that rises through the world, sampled along that stretch,
// makes the light uneven inside the volume.  It then adds the light to the view and, with
// the haze, shifts what is seen through the fire by an amount that grows with its
// thickness.
//
// The opaque surface of a pixel is the view depth of the G-buffer (normalDepth.w), or in the
// rasterizer's frames its depth buffer (FlameArgs.depth: the near plane over the view depth,
// 0 where nothing was drawn), which a lean frame then need not write into the G-buffer's
// image (misc3.z bit 4 asks for that, pathtrace.hlsl).  The draw's constants are FlameArgs
// (eight root constants in Direct3D 12, push constants in Vulkan), the resolve's FlameResolve
// (compiled with FLAME_RESOLVE).  The backends draw and resolve within the rectangle of the
// view the flames can cover (RT_FlameScreenRect); outside it nothing changes.  (The SPIR-V of
// flame_vs is compiled with -fvk-invert-y, as raster_vs.)

#include "rt_common.hlsli"
#include "flame_common.hlsli"

// the color of the fire by the height h (0 base, 1 tip): c0 + c1 h + c2 h^2 + c3 h^3
// (control points 0: 0.80 0.46 0.15, 0.4: 1.80 0.80 0.16, 0.8: 1.10 0.28 0.03,
// 1.2: 0.20 0.02 0.002: orange yellow at the base, brightest a third of the way up,
// red at the tips)
static const float3 FLAME_C0 = float3(0.80000f, 0.46000f, 0.15000f);
static const float3 FLAME_C1 = float3(5.87500f, 2.85833f, 0.40167f);
static const float3 FLAME_C2 = float3(-10.00000f, -6.18750f, -1.19375f);
static const float3 FLAME_C3 = float3(3.90625f, 2.91667f, 0.63021f);
// e falls to 1 - FLAME_CORE r^2 at the distance r from the axis (radius 1 at the widest)
static const float FLAME_CORE = 0.5f;

#ifndef FLAME_RESOLVE
//============================================================================
// the volumes: flame_vs, flame_ps
//============================================================================
struct FlameArgs
{
	uint	inst;		// the instance's record
	uint	triBase;	// its first triangle in the arena
	float	strength;	// rt_flame_bright, per size of the flame
	uint	depth;		// heap slot of the rasterizer's depth buffer (Texture2D<float>), 0: the G-buffer's view depth
	float4	sphere;		// the bounding sphere: center, radius (world)
};
RT_PASS_CONSTANTS ConstantBuffer<FlameArgs> fa : register(b1);

struct FlameVary
{
	float4	pos : SV_Position;
	float3	wpos : WPOS;
	nointerpolation float3 nrm : NRM;		// the face's outward normal (world, not normalized)
};

FlameVary flame_vs(uint vid : SV_VertexID)
{
	FlameVary o;
	uint ti = fa.triBase + vid / 3u, corner = vid % 3u;
	GpuTri t = Tris()[ti];
	GpuInstance inst = Instances()[fa.inst];
	StructuredBuffer<GpuVertex> verts = Vertices();
	GpuVertex v0 = verts[t.v0], v1 = verts[t.v1], v2 = verts[t.v2];
	float3 p0 = transform_point(inst.xf0, inst.xf1, inst.xf2, float3(v0.px, v0.py, v0.pz));
	float3 p1 = transform_point(inst.xf0, inst.xf1, inst.xf2, float3(v1.px, v1.py, v1.pz));
	float3 p2 = transform_point(inst.xf0, inst.xf1, inst.xf2, float3(v2.px, v2.py, v2.pz));
	float3 w = corner == 0 ? p0 : (corner == 1 ? p1 : p2);
	float3 r = w - g.cam_org.xyz;
	// (the projection of raster_vs: fsr_proj.x is the near plane)
	o.pos = float4(dot(r, g.cam_right.xyz) / g.cam_forward.w, dot(r, g.cam_up.xyz) / g.cam_right.w, g.fsr_proj.x, dot(r, g.cam_forward.xyz));
	o.wpos = w;
	o.nrm = cross(p1 - p0, p2 - p0);
	return o;
}

// the light of a flame along the ray o + s dir from s = 0 to s = u (u < 0: backwards)
float3 flame_integral(GpuInstance inst, float3 o, float3 dir, float u)
{
	// the ray in the flame's own space (x, y across: 1 at the widest; z up: 0 base, 1 tip)
	float3 lo = transform_point(inst.inv0, inst.inv1, inst.inv2, o);
	float3 ld = float3(dot(inst.inv0.xyz, dir), dot(inst.inv1.xyz, dir), dot(inst.inv2.xyz, dir));
	// the color along the ray: h = a + b s
	float a = lo.z, b = ld.z;
	float3 k0 = FLAME_C0 + a * (FLAME_C1 + a * (FLAME_C2 + a * FLAME_C3));
	float3 k1 = b * (FLAME_C1 + a * (2.0f * FLAME_C2 + 3.0f * a * FLAME_C3));
	float3 k2 = b * b * (FLAME_C2 + 3.0f * a * FLAME_C3);
	float3 k3 = b * b * b * FLAME_C3;
	// the core: 1 - FLAME_CORE r^2, r^2 a quadratic in s
	float q0 = 1.0f - FLAME_CORE * (lo.x * lo.x + lo.y * lo.y);
	float q1 = -FLAME_CORE * 2.0f * (lo.x * ld.x + lo.y * ld.y);
	float q2 = -FLAME_CORE * (ld.x * ld.x + ld.y * ld.y);
	// their product, and its integral from 0 to u
	float3 e0 = k0 * q0;
	float3 e1 = k0 * q1 + k1 * q0;
	float3 e2 = k0 * q2 + k1 * q1 + k2 * q0;
	float3 e3 = k1 * q2 + k2 * q1 + k3 * q0;
	float3 e4 = k2 * q2 + k3 * q1;
	float3 e5 = k3 * q2;
	return u * (e0 + u * (e1 * 0.5f + u * (e2 * (1.0f / 3.0f) + u * (e3 * 0.25f + u * (e4 * 0.2f + u * e5 * (1.0f / 6.0f))))));
}

struct FlameOut
{
	float4	sum : SV_Target0;		// rgb: the fire's light, a: the length inside (added up)
	float4	span : SV_Target1;		// r: the nearest entry (minimum), a: the farthest exit (maximum)
};

FlameOut flame_ps(FlameVary i)
{
	uint2 px = uint2(i.pos.xy);
	// the pixel's ray, the same for every face that covers the pixel (from the interpolated
	// position the faces would differ in the last bits, and so would their sums)
	float sx = (i.pos.x / g.res.x) * 2.0f - 1.0f;
	float sy = 1.0f - (i.pos.y / g.res.y) * 2.0f;
	float3 dir = normalize(g.cam_forward.xyz + g.cam_right.xyz * (sx * g.cam_forward.w) + g.cam_up.xyz * (sy * g.cam_right.w));
	float t = dot(i.wpos - g.cam_org.xyz, dir);
	if (t < 1e-3f)
		discard;
	// leaving the volume, or entering it
	float sgn = dot(i.nrm, dir) > 0 ? 1.0f : -1.0f;
	// the opaque surface of the pixel (nothing: infinitely far)
	float viewz;
	if (fa.depth != 0)
	{
		Texture2D<float> zbuf = ResourceDescriptorHeap[fa.depth];
		float zb = zbuf.Load(int3(px, 0));
		viewz = zb > 0 ? g.fsr_proj.x / zb : 1e30f;
	}
	else
	{
		RWTexture2D<float4> normalDepth = ResourceDescriptorHeap[g.heap5.w];
		float z = normalDepth[px].w;
		viewz = z > 0 ? z : 1e30f;
	}
	float tscene = viewz / max(dot(dir, g.cam_forward.xyz), 1e-4f);
	// the stretch of the ray in the flame's bounding sphere; the crossing, and the point the
	// integrals start from, on the opaque surface when that is in it or in front of it: then
	// a crossing behind the surface adds exactly nothing
	float3 oc = fa.sphere.xyz - g.cam_org.xyz;
	float tc = dot(oc, dir);
	float hw = sqrt(max(fa.sphere.w * fa.sphere.w - (dot(oc, oc) - tc * tc), 0.0f));
	float tt = clamp(min(t, tscene), tc - hw, tc + hw);
	float tr = clamp(tscene, tc - hw, tc + hw);
	GpuInstance inst = Instances()[fa.inst];
	float3 e = flame_integral(inst, g.cam_org.xyz + dir * tr, dir, tt - tr);
	FlameOut o;
	o.sum = float4(e * (sgn * fa.strength), sgn * (tt - tr));
	o.span = sgn < 0 ? float4(tt, 0, 0, 0) : float4(65504.0f, 0, 0, tt);
	return o;
}

#else
//============================================================================
// flame_resolve: the light of the flames into the view, and the heat haze
//============================================================================
struct FlameResolve
{
	uint	lean;		// the view is the lit color alone (the rasterizer's lean frame)
	float	haze;		// rt_flame_haze: the largest shift, in pixels of a 1080 line view
	float	time;		// seconds
	float	thick;		// the length of the ray in the fire that shifts by all of it
	uint	acc;		// heap slots of the images flame_ps drew: the sums,
	uint	span;		// ... and the stretch of the ray through fire
	uint	origin;		// the rectangle resolved: its first pixel (x | y << 16),
	uint	end;		// ... and the pixel after its last (x | y << 16); 0: the whole view
};
RT_PASS_CONSTANTS ConstantBuffer<FlameResolve> fr : register(b1);

// The view's emissive image gets what makes the pixel (color * albedo + emissive) the
// shifted pixel's with the fire's light on top; a lean frame's lit color the same.  The
// result goes to an image of its own (tmp0: the backend copies it over), as neighbors are
// read.
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	uint2 px = id.xy + uint2(fr.origin & 0xffffu, fr.origin >> 16);
	uint w = g.res.x, h = g.res.y;
	uint ex = fr.end != 0 ? min(fr.end & 0xffffu, w) : w, ey = fr.end != 0 ? min(fr.end >> 16, h) : h;
	if (px.x >= ex || px.y >= ey)
		return;
	RWTexture2D<float4> color = ResourceDescriptorHeap[g.heap5.x];
	RWTexture2D<float4> outTex = ResourceDescriptorHeap[g.heap7.z];
	uint2 q;
	float3 fire = flame_light(px, w, h, fr.acc, fr.span, fr.haze, fr.time, fr.thick, q);
	float3 o;
	if (fr.lean != 0)
		o = color[q].rgb + fire;
	else
	{
		RWTexture2D<float4> albedo = ResourceDescriptorHeap[g.heap5.y];
		RWTexture2D<float4> emissive = ResourceDescriptorHeap[g.heap5.z];
		o = emissive[q].rgb + fire;
		if (q.x != px.x || q.y != px.y)
			o += color[q].rgb * albedo[q].rgb - color[px].rgb * albedo[px].rgb;
	}
	outTex[px] = float4(o, 1);
}
#endif
