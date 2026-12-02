// RTQuake - the light of the flames at a pixel of the view (rt_flame): what flame_resolve
// (flame.hlsl) adds to the view, and what the rasterizer's lean frame adds where it shades,
// adds the flames and composites in one pass (pathtrace.hlsl with RT_RASTER_FINAL).

#ifndef FLAME_COMMON_HLSLI
#define FLAME_COMMON_HLSLI

#include "rt_common.hlsli"

// value noise in 3D, smooth, 0..1
float flame_hash(int3 c)
{
	uint h = uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u;
	h ^= h >> 13;
	h *= 0x5bd1e995u;
	h ^= h >> 15;
	return float(h & 0xffffu) * (1.0f / 65535.0f);
}

float flame_noise(float3 p)
{
	float3 i = floor(p), f = p - i;
	float3 u = f * f * (3.0f - 2.0f * f);
	int3 c = int3(i);
	float n000 = flame_hash(c), n100 = flame_hash(c + int3(1, 0, 0));
	float n010 = flame_hash(c + int3(0, 1, 0)), n110 = flame_hash(c + int3(1, 1, 0));
	float n001 = flame_hash(c + int3(0, 0, 1)), n101 = flame_hash(c + int3(1, 0, 1));
	float n011 = flame_hash(c + int3(0, 1, 1)), n111 = flame_hash(c + int3(1, 1, 1));
	float nx00 = lerp(n000, n100, u.x), nx10 = lerp(n010, n110, u.x);
	float nx01 = lerp(n001, n101, u.x), nx11 = lerp(n011, n111, u.x);
	return lerp(lerp(nx00, nx10, u.y), lerp(nx01, nx11, u.y), u.z);
}

// the turbulence of the fire at a point of the world (0..1): two octaves that rise
float flame_turbulence(float3 p, float time)
{
	float3 q = p * (1.0f / 7.0f) - float3(0, 0, time * 2.2f);
	return 0.65f * flame_noise(q) + 0.35f * flame_noise(q * 2.3f + float3(0, 0, -time * 1.9f) + 17.0f);
}

// The fire's light at render pixel px of a w x h view, from the images flame_ps drew (heap
// slots acc: the sums, span: the stretch of the ray through fire), made uneven by the
// turbulence along that stretch; and q, the pixel whose view the heat haze shows at px (haze:
// the largest shift, in pixels of a 1080 line view; thick: the length of the ray in the fire
// that shifts by all of it; time in seconds).
float3 flame_light(uint2 px, uint w, uint h, uint acc, uint span, float haze, float time, float thick, out uint2 q)
{
	RWTexture2D<float4> flames = ResourceDescriptorHeap[acc];
	RWTexture2D<float4> spans = ResourceDescriptorHeap[span];
	float4 f = flames[px];
	float3 fire = max(f.rgb, 0.0f);
	if (f.a > 0.01f)
	{	// the turbulence along the ray's stretch through the fire
		float4 sp = spans[px];
		float t0 = sp.r > 60000.0f ? 0.0f : sp.r, t1 = max(sp.a, t0);
		float sx = ((px.x + 0.5f) / w) * 2.0f - 1.0f;
		float sy = 1.0f - ((px.y + 0.5f) / h) * 2.0f;
		float3 d = normalize(g.cam_forward.xyz + g.cam_right.xyz * (sx * g.cam_forward.w) + g.cam_up.xyz * (sy * g.cam_right.w));
		float n = 0;
		[unroll]
		for (int k = 0; k < 3; k++)
			n += flame_turbulence(g.cam_org.xyz + d * lerp(t0, t1, (k + 0.5f) / 3.0f), time);
		n *= 1.0f / 3.0f;
		fire *= 0.35f + 1.3f * n * n * (3.0f - 2.0f * n);
	}
	q = px;
	if (haze > 0 && f.a > 0.01f)
	{
		float2 p = float2(px) * (1080.0f / float(h));		// (view pixels of a 1080 line view)
		float tm = time;
		float2 n = float2(sin(p.y * 0.115f + tm * 9.0f + sin(p.x * 0.047f - tm * 1.7f) * 1.6f),
			sin(p.x * 0.093f - tm * 6.5f + sin(p.y * 0.061f + tm * 2.3f) * 1.4f));
		float amount = haze * saturate(f.a / thick) * (float(h) / 1080.0f);
		int2 s = int2(px) + int2(round(n * amount));
		q = uint2(clamp(s, int2(0, 0), int2(w - 1, h - 1)));
	}
	return fire;
}

#endif
