// RTQuake - the 3D view of a frame as it is displayed: what the composite
// (composite.hlsl) puts under the 2D layer and what view_picture (picture.hlsl)
// makes pictures of.
//
// What the view is made of (view_kind): the tracer's G-buffer (remodulate albedo,
// add emissive, fog; linear radiance), the output of the upscaler, the software
// rasterizer's palette indices, or the lit color of the GPU rasterizer's lean
// frame.  The Direct3D 12 backend says it with the fsr fields alone; the Vulkan
// backend with FrameConstants.view.

#ifndef VIEW_HLSLI
#define VIEW_HLSLI

#include "rt_common.hlsli"

float aces(float x)
{
	float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
	return saturate((x * (a*x + b)) / (x * (c*x + d) + e));
}

float3 to_srgb(float3 c)
{
	return select(c <= 0.0031308f, c * 12.92f, 1.055f * pow(max(c, 1e-6f), 1.0f / 2.4f) - 0.055f);
}

float3 tonemap(float3 c)
{
	c = max(c * g.scales2.z, 0);
	uint mode = g.flags.z;
	if (mode == 1) c = float3(aces(c.x), aces(c.y), aces(c.z));
	else if (mode == 2) c = c / (1 + c);
	else c = saturate(c);
	return to_srgb(c);
}

float fog_factor(float dist)
{
	float dens = g.fog.x;
	if (dens <= 0) return 1;
	float d = dens * (1.0f / 64.0f) * dist;
	return saturate(exp(-d * d));
}

float3 lit_sample(uint2 p)
{
	RWTexture2D<float4> color = ResourceDescriptorHeap[g.heap5.x];
	RWTexture2D<float4> albedo = ResourceDescriptorHeap[g.heap5.y];
	RWTexture2D<float4> emissive = ResourceDescriptorHeap[g.heap5.z];
	RWTexture2D<float4> normalDepth = ResourceDescriptorHeap[g.heap5.w];
	float3 c = color[p].rgb * albedo[p].rgb + emissive[p].rgb;
	if (g.fog.x > 0)
	{
		float depth = normalDepth[p].w;
		float f = fog_factor(depth > 0 ? depth : 1024.0f);
		c = c * f + g.fog.yzw * (1 - f);
	}
	return c;
}

uint view_kind()
{
	if (g.view.x != GVIEW_GBUFFER)
		return g.view.x;
	return g.fsr.x != 0 ? GVIEW_UPSCALED : GVIEW_GBUFFER;
}

// the size of what view_sample reads: the render resolution, or the upscaler's
// output and the rasterizer's view, which are viewport sized
uint2 view_source_size()
{
	if (g.view.x != GVIEW_GBUFFER)
		return g.view.zw;
	return g.fsr.x != 0 ? g.fsr.zw : g.res.xy;
}

// the software rasterizer's image is display referred: no exposure, no tone curve
bool view_display_referred()
{
	if (g.view.x != GVIEW_GBUFFER)
		return g.view.y != 0;
	return g.fsr.x != 0 && g.fsr.y != 0;
}

// what the 3D view is made of, at a pixel of its source (linear)
float3 view_sample(uint2 p)
{
	uint kind = view_kind();
	if (kind == GVIEW_UPSCALED)
	{
		RWTexture2D<float4> upscaled = ResourceDescriptorHeap[g.heap9.w];
		return upscaled[p].rgb;
	}
	if (kind == GVIEW_RASTER)
	{
		Texture2D<uint> raster = ResourceDescriptorHeap[g.heap10.x];
		return Palette()[raster.Load(int3(p, 0)) & 255].rgb;
	}
	if (kind == GVIEW_LIT)
	{
		RWTexture2D<float4> color = ResourceDescriptorHeap[g.heap5.x];
		return color[p].rgb;
	}
	return lit_sample(p);
}

// The view as it is displayed at a place of the viewport: fx, fy in viewport pixels,
// 0 the center of the first one.  Bilinear from the source resolution (a plain fetch
// where the place is a pixel of the source: the view at its own size, not warped).
float3 view_display(float fx_, float fy_)
{
	uint vw = g.res2.x, vh = g.res2.y;
	uint2 src = view_source_size();
	uint srcw = max(src.x, 1u), srch = max(src.y, 1u);
	float rx = (fx_ + 0.5f) * srcw / (float)vw - 0.5f;
	float ry = (fy_ + 0.5f) * srch / (float)vh - 0.5f;
	int x0 = (int)floor(rx), y0 = (int)floor(ry);
	float fx = rx - x0, fy = ry - y0;
	if (x0 < 0) { x0 = 0; fx = 0; }
	if (y0 < 0) { y0 = 0; fy = 0; }
	int x1 = min(x0 + 1, (int)srcw - 1), y1 = min(y0 + 1, (int)srch - 1);
	x0 = min(x0, (int)srcw - 1); y0 = min(y0, (int)srch - 1);
	float3 c = view_sample(uint2(x0, y0));
	if (fx != 0.0f || fy != 0.0f)
	{
		float3 c10 = view_sample(uint2(x1, y0));
		float3 c01 = view_sample(uint2(x0, y1)), c11 = view_sample(uint2(x1, y1));
		c = lerp(lerp(c, c10, fx), lerp(c01, c11, fx), fy);
	}
	if (view_display_referred())
		return to_srgb(saturate(c));
	return tonemap(c);
}

// bilinear lookup of a viewport sized picture (display referred) at a place of the
// viewport, the borders clamped
float3 picture_at(Texture2D<float4> pic, float fx_, float fy_, uint pw, uint ph)
{
	uint vw = g.res2.x, vh = g.res2.y;
	float rx = (fx_ + 0.5f) * pw / (float)vw - 0.5f;
	float ry = (fy_ + 0.5f) * ph / (float)vh - 0.5f;
	int x0 = (int)floor(rx), y0 = (int)floor(ry);
	float fx = rx - x0, fy = ry - y0;
	if (x0 < 0) { x0 = 0; fx = 0; }
	if (y0 < 0) { y0 = 0; fy = 0; }
	int x1 = min(x0 + 1, (int)pw - 1), y1 = min(y0 + 1, (int)ph - 1);
	x0 = min(x0, (int)pw - 1); y0 = min(y0, (int)ph - 1);
	float3 p00 = pic.Load(int3(x0, y0, 0)).rgb, p10 = pic.Load(int3(x1, y0, 0)).rgb;
	float3 p01 = pic.Load(int3(x0, y1, 0)).rgb, p11 = pic.Load(int3(x1, y1, 0)).rgb;
	return lerp(lerp(p00, p10, fx), lerp(p01, p11, fx), fy);
}

#endif
