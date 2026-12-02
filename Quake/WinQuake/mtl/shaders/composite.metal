// RTQuake - the composites of the Metal backend.
//
// composite: the finished image, window sized: the 3D view (or a picture of it)
// with the underwater warp, under the engine's 8-bit 2D layer (palette index
// 255 = see-through), with the palette color shift.  What dxr/shaders/
// composite.hlsl does with nr.x 0 and 2.
//
// view_picture: the 3D view alone as it is displayed (tone mapped, sRGB), at any
// size, without the 2D layer, the warp and the palette shift (composite.hlsl's
// nr.x 1).  It is what the neural rendering network is given (rt_nr), at the
// size rt_nr_scale says, and what frame generation keeps of a frame (rt_fg).
// With the network's answer bound it adds what the network changed about its
// picture to the view at full size.
//
// The 3D view (FrameConstants.view.x): the tracer's G-buffer (remodulate albedo,
// add emissive, fog; linear radiance), the upscaler's output, or the software
// rasterizer's palette indices.  The 2D layer and the rasterizer's view are read
// from the frame's upload memory as they are: bytes, a row after the other.

#include "rt_common.h"

static inline float aces (float x)
{
	float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
	return saturate ((x * (a*x + b)) / (x * (c*x + d) + e));
}

struct View
{
	constant FrameConstants			&g;
	const device float4				*palette;		// the base palette, linear
	const device uchar				*raster;		// GVIEW_RASTER: palette indices of the view, view.z x view.w
	texture2d<float, access::read>	color, albedo, emissive, normalDepth;
	texture2d<float, access::read>	upscaled;

	float3 tonemap (float3 c) const
	{
		c = max (c * g.scales2.z, 0.0f);
		uint mode = g.flags.z;
		if (mode == 1) c = float3 (aces (c.x), aces (c.y), aces (c.z));
		else if (mode == 2) c = c / (1 + c);
		else c = saturate (c);
		return to_srgb (c);
	}

	float fog_factor (float dist) const
	{
		float dens = g.fog.x;
		if (dens <= 0) return 1;
		float d = dens * (1.0f / 64.0f) * dist;
		return saturate (exp (-d * d));
	}

	float3 lit_sample (uint2 p) const
	{
		float3 c = color.read (p).rgb * albedo.read (p).rgb + emissive.read (p).rgb;
		if (g.fog.x > 0)
		{
			float depth = normalDepth.read (p).w;
			float f = fog_factor (depth > 0 ? depth : 1024.0f);
			c = c * f + g.fog.yzw * (1 - f);
		}
		return c;
	}

	// what the 3D view is made of, at a pixel of its source
	float3 view_sample (uint2 p) const
	{
		if (g.view.x == GVIEW_UPSCALED)
			return upscaled.read (p).rgb;
		if (g.view.x == GVIEW_RASTER)
			return palette[raster[p.y * g.view.z + p.x]].rgb;
		if (g.view.x == GVIEW_LIT)
			return color.read (p).rgb;
		return lit_sample (p);
	}

	// The view as it is displayed at a place of the viewport: fx, fy in viewport pixels,
	// 0 the center of the first one.  Bilinear from the source resolution: the render
	// resolution, or the upscaler output and the rasterizer's view, which are viewport
	// sized (a plain fetch unless the view warps).
	float3 display (float fx_, float fy_) const
	{
		uint vw = g.res2.x, vh = g.res2.y;
		uint srcw = g.view.z, srch = g.view.w;
		float rx = (fx_ + 0.5f) * srcw / (float)vw - 0.5f;
		float ry = (fy_ + 0.5f) * srch / (float)vh - 0.5f;
		int x0 = (int)floor (rx), y0 = (int)floor (ry);
		float fx = rx - x0, fy = ry - y0;
		if (x0 < 0) { x0 = 0; fx = 0; }
		if (y0 < 0) { y0 = 0; fy = 0; }
		int x1 = min (x0 + 1, (int)srcw - 1), y1 = min (y0 + 1, (int)srch - 1);
		x0 = min (x0, (int)srcw - 1); y0 = min (y0, (int)srch - 1);
		float3 c = view_sample (uint2 (x0, y0));
		// (a place that is a pixel of the source - the view at its own size, not warped - is
		// that pixel: one read of the view's images instead of four.  It is every place of a
		// view that is not scaled, and at a thousand frames a second those reads were most of
		// what the composite did.)
		if (fx != 0.0f || fy != 0.0f)
		{
			float3 c10 = view_sample (uint2 (x1, y0));
			float3 c01 = view_sample (uint2 (x0, y1)), c11 = view_sample (uint2 (x1, y1));
			c = mix (mix (c, c10, fx), mix (c01, c11, fx), fy);
		}
		if (g.view.y != 0)
			return to_srgb (saturate (c));		// the software rasterizer's image is display referred: linear -> sRGB only
		return tonemap (c);
	}
};

kernel void view_picture (constant FrameConstants &g [[buffer(0)]],
	const device float4 *palette [[buffer(1)]],
	const device uchar *raster [[buffer(4)]],
	texture2d<float, access::read> color [[texture(0)]],
	texture2d<float, access::read> albedo [[texture(1)]],
	texture2d<float, access::read> emissive [[texture(2)]],
	texture2d<float, access::read> normalDepth [[texture(3)]],
	texture2d<float, access::read> upscaled [[texture(4)]],
	texture2d<float, access::sample> nrIn [[texture(5)]],
	texture2d<float, access::sample> nrOut [[texture(6)]],
	texture2d<float, access::write> outPic [[texture(7)]],
	uint2 px [[thread_position_in_grid]])
{
	uint pw = g.pic.x, ph = g.pic.y;
	if (px.x >= pw || px.y >= ph)
		return;
	View V { g, palette, raster, color, albedo, emissive, normalDepth, upscaled };
	uint vw = g.res2.x, vh = g.res2.y;

	// A picture smaller than the view is the mean of what its pixel covers: up to 4 x 4
	// places of the view a pixel.
	float kx = (float)vw / pw, ky = (float)vh / ph;
	int nx = clamp ((int)ceil (kx - 0.01f), 1, 4), ny = clamp ((int)ceil (ky - 0.01f), 1, 4);
	float3 c = 0;
	for (int j = 0; j < ny; j++)
		for (int i = 0; i < nx; i++)
			c += V.display ((px.x + (i + 0.5f) / nx) * kx - 0.5f, (px.y + (j + 0.5f) / ny) * ky - 0.5f);
	c /= (float)(nx * ny);

	if (g.pic.z != 0)
	{
		// neural rendering: what the network changed about the picture it was given
		float2 uv = (float2 (px) + 0.5f) / float2 (pw, ph);
		c += nrOut.sample (g_linearClamp, uv).rgb - nrIn.sample (g_linearClamp, uv).rgb;
	}
	outPic.write (float4 (saturate (c), 1), px);
}

kernel void composite (constant FrameConstants &g [[buffer(0)]],
	const device float4 *palette [[buffer(1)]],
	const device float4 *curpal [[buffer(2)]],
	const device uchar *overlay [[buffer(3)]],
	const device uchar *raster [[buffer(4)]],
	texture2d<float, access::read> color [[texture(0)]],
	texture2d<float, access::read> albedo [[texture(1)]],
	texture2d<float, access::read> emissive [[texture(2)]],
	texture2d<float, access::read> normalDepth [[texture(3)]],
	texture2d<float, access::read> upscaled [[texture(4)]],
	texture2d<float, access::sample> picture [[texture(5)]],
	texture2d<float, access::write> outFinal [[texture(6)]],
	uint2 px [[thread_position_in_grid]])
{
	uint sw = g.res2.z, shh = g.res2.w;
	if (px.x >= sw || px.y >= shh)
		return;
	View V { g, palette, raster, color, albedo, emissive, normalDepth, upscaled };

	uint idx = overlay[px.y * sw + px.x];
	uint vx = g.res.z, vy = g.res.w, vw = g.res2.x, vh = g.res2.y;
	bool inview = px.x >= vx && px.y >= vy && px.x < vx + vw && px.y < vy + vh;
	// The CPU tracer's image is a finished picture: warped and tinted where it was made.
	// The 2D layer then takes the palette the engine has shifted itself (and so does a
	// frame without a 3D view: the rasterizer's own image, the console, the menus).
	bool finished = g.comp.y != 0;
	float3 c;
	if (idx == 255 && inview)
	{
		float fx_ = (float)(px.x - vx), fy_ = (float)(px.y - vy);
		if (g.warp.x > 0 && !finished)
		{
			// classic underwater warp (D_WarpScreen): column offset from the row, row offset
			// from the column, slight compression so that the offsets never leave the viewport
			float A = g.warp.y, wk = 6.2831853f / 128.0f;
			float ox = A * (1 + sin ((fy_ * (200.0f / vh) + g.warp.z) * wk));
			float oy = A * (1 + sin ((fx_ * (320.0f / vw) + g.warp.z) * wk));
			fx_ = (fx_ + ox) * vw / (vw + 2 * A);
			fy_ = (fy_ + oy) * vh / (vh + 2 * A);
		}
		if (g.comp.x == GCOMP_PICTURE)
		{
			// a picture of the view: display referred already (sRGB, 8 bit), viewport sized
			c = saturate (picture.sample (g_linearClamp, float2 ((fx_ + 0.5f) / vw, (fy_ + 0.5f) / vh)).rgb);
		}
		else
			c = V.display (fx_, fy_);
		// palette color shift (water, lava, damage, bonus, powerups): the same sequential
		// blend the software renderer applies to its palette, in sRGB space
		if (!finished)
			c = saturate (c * g.blend_scale.rgb + g.blend_add.rgb);
	}
	else if (finished)
		c = curpal[idx].rgb;
	else
		c = saturate (to_srgb (palette[idx].rgb) * g.blend_scale.rgb + g.blend_add.rgb);

	// rt_fg_debug 4: a generated frame carries a white square in the top left corner of
	// the view, the second and the third generated frame of a frame one further right
	// each.  The eye adds them up: as many squares as there are generated frames
	// between two rendered ones, each the fainter the shorter its frame is shown.
	if (g.comp.z != 0 && inview)
	{
		uint mx = px.x - vx, my = px.y - vy, m0 = 16 + (g.comp.z - 1) * 56;
		if (my >= 16 && my < 56 && mx >= m0 && mx < m0 + 40)
			c = float3 (1, 1, 1);
	}
	outFinal.write (float4 (c, 1), px);
}
