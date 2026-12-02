// RTQuake - final composite: the 3D view (remodulate albedo, add emissive, fog,
// tonemap, upscale into the viewport; see view.hlsli) or a picture of it, under the
// engine's 8-bit 2D layer (palette index 255 = see-through).  Writes the swap
// chain sized LDR image.

#include "view.hlsli"

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	uint2 px = id.xy;
	uint sw = g.res2.z, shh = g.res2.w;
	if (px.x >= sw || px.y >= shh)
		return;
	RWTexture2D<float4> final = ResourceDescriptorHeap[g.heap8.x];
	Texture2D<uint> overlay = ResourceDescriptorHeap[g.heap4.w];
	StructuredBuffer<float4> palette = Palette();

	// Neural rendering (rt_nr) composites twice.  First the 3D view alone, as the
	// network is to see it: no 2D layer over it, not warped, not tinted.  Then the
	// usual composite with the network's picture in place of the view: the warp, the
	// 2D layer and the palette shift come after the network, as they come after
	// the tracer.
	uint nrmode = g.nr.x;
	// The CPU tracer's image is a finished picture: warped and tinted where it was made.
	// The 2D layer then takes the palette the engine has shifted itself (and so does a
	// frame without a 3D view of the Vulkan backend: the software rasterizer's own image,
	// the console, the menus).
	bool finished = g.comp.x != 0;
	uint idx = nrmode == 1 ? 255 : overlay.Load(int3(px, 0));
	uint vx = g.res.z, vy = g.res.w, vw = g.res2.x, vh = g.res2.y;
	float3 c;
	bool inview = px.x >= vx && px.y >= vy && px.x < vx + vw && px.y < vy + vh;
	if (nrmode == 1 && !inview)
	{
		final[px] = float4(0, 0, 0, 1);
		return;
	}
	if (idx == 255 && inview)
	{
		float fx_ = (float)(px.x - vx), fy_ = (float)(px.y - vy);
		if (g.warp.x > 0 && nrmode != 1 && !finished)
		{
			// classic underwater warp (D_WarpScreen): column offset from the row, row offset
			// from the column, slight compression so that the offsets never leave the viewport
			float A = g.warp.y, wk = 6.2831853f / 128.0f;
			float ox = A * (1 + sin((fy_ * (200.0f / vh) + g.warp.z) * wk));
			float oy = A * (1 + sin((fx_ * (320.0f / vw) + g.warp.z) * wk));
			fx_ = (fx_ + ox) * vw / (vw + 2 * A);
			fy_ = (fy_ + oy) * vh / (vh + 2 * A);
		}
		if (nrmode == 2)
		{
			// a picture of the view (what came back from the network, a generated frame, the
			// CPU tracer's image): display referred already (sRGB, 8 bit), viewport sized
			Texture2D<float4> picture = ResourceDescriptorHeap[g.nr.y];
			c = saturate(picture_at(picture, fx_, fy_, vw, vh));
		}
		else
			c = view_display(fx_, fy_);
		// palette color shift (water, lava, damage, bonus, powerups): the same sequential
		// blend the software renderer applies to its palette, in sRGB space
		if (nrmode != 1 && !finished)
			c = saturate(c * g.blend_scale.rgb + g.blend_add.rgb);
	}
	else if (finished)
	{
		StructuredBuffer<float4> curpal = ResourceDescriptorHeap[g.comp.y];
		c = curpal[idx].rgb;
	}
	else
	{
		c = to_srgb(palette[idx].rgb);
		if (nrmode != 1)
			c = saturate(c * g.blend_scale.rgb + g.blend_add.rgb);
	}
	// rt_fg_debug 4: a generated frame carries a white square in the top left corner of
	// the view, the second and the third generated frame of a frame one further right
	// each.  The eye adds them up: as many squares as there are generated frames
	// between two rendered ones, each the fainter the shorter its frame is shown.
	if (g.nr.z != 0 && inview)
	{
		uint mx = px.x - vx, my = px.y - vy, m0 = 16 + (g.nr.z - 1) * 56;
		if (my >= 16 && my < 56 && mx >= m0 && mx < m0 + 40)
			c = float3(1, 1, 1);
	}
	final[px] = float4(c, 1);
}
