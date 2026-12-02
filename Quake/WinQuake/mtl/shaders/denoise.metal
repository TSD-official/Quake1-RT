// RTQuake - SVGF-style denoiser of the Metal backend (temporal reprojection,
// variance estimation, edge-aware a-trous wavelet filter).  The passes of
// dxr/shaders/denoise.hlsl, each a kernel of its own here: a Metal kernel
// names what it reads and what it writes.  Mirrors rt_denoise.c.
//
// The passes of a frame (render_frame in mtl_backend.mm):
//   denoise_temporal  temporal reprojection (with accumulation off it keeps the history
//                     consistent); stp 1: it also writes the a-trous input (tmp0: color,
//                     variance), stp 2: the result (color) when there is no spatial filter
//   denoise_atrous    an a-trous iteration (steps 1, 2, 4, 8); feedback 1: the result goes
//                     back into the history (the first one, with accumulation), feedback 2:
//                     the last one, whose result goes into color
// (Until 2026-11-17 the variance prep and the copy of the result into color were kernels of
// their own, denoise_prep and denoise_out: two more reads and writes of the image.  The
// Direct3D 12 and Vulkan backends dropped them on 2026-11-16.)
//
// The a-trous iterations read their 5x5 taps from the images.  The Direct3D 12 and Vulkan
// backends read them from group shared memory (a tile of 12x12 points of the step's lattice
// for a group of 8x8 pixels of it); in Metal on the M5 Max that was 0.15 ms a frame slower at
// 1280x672 than these reads, which the texture cache serves (2026-11-17).

#include "rt_common.h"

struct DenoisePass
{
	uint	stp;		// a-trous: step of the filter taps; temporal: 1 = also the a-trous input, 2 = also the result
	uint	feedback;	// a-trous: 1 = write the result back into the history, 2 = the last iteration (into color)
	uint	pad0, pad1;
};

constant float kernel5[5] = { 1.0f/16, 1.0f/4, 3.0f/8, 1.0f/4, 1.0f/16 };

// --- temporal reprojection: color and the previous frame's history -> history, moments;
// and the a-trous input or the result ---
kernel void denoise_temporal (constant FrameConstants &g [[buffer(0)]],
	constant DenoisePass &dc [[buffer(1)]],
	texture2d<float, access::read_write> color [[texture(0)]],
	texture2d<float, access::read> normalDepth [[texture(1)]],
	texture2d<float, access::read> wpos [[texture(2)]],
	texture2d<uint, access::read> objid [[texture(3)]],
	texture2d<float, access::read> prevNormalDepth [[texture(4)]],
	texture2d<uint, access::read> prevObjid [[texture(5)]],
	texture2d<float, access::read> prevHistory [[texture(6)]],
	texture2d<float, access::read> prevMoments [[texture(7)]],
	texture2d<float, access::write> history [[texture(8)]],
	texture2d<float, access::write> moments [[texture(9)]],
	texture2d<float, access::write> tmp0 [[texture(10)]],
	uint2 px [[thread_position_in_grid]])
{
	uint w = g.res.x, h = g.res.y;
	if (px.x >= w || px.y >= h)
		return;

	float3 c = color.read (px).rgb;
	float lum = luminance (c);
	float4 nd = normalDepth.read (px);
	float3 hist = c;
	float len = 1, m1 = lum, m2 = lum * lum;
	float2 ppx; float pz;
	if (nd.w > 0 && g.misc.y != 0 && g.frame.x > 0
		&& project_camera (wpos.read (px).xyz, g.prev_org.xyz, g.prev_forward, g.prev_right, g.prev_up.xyz, float2 (w, h), ppx, pz))
	{
		int x0 = (int)floor (ppx.x - 0.5f), y0 = (int)floor (ppx.y - 0.5f);
		float fx = ppx.x - 0.5f - x0, fy = ppx.y - 0.5f - y0;
		float wsum = 0, acclen = 0, accm1 = 0, accm2 = 0;
		float3 acc = 0;
		uint oid = objid.read (px).r;
		for (int ty = 0; ty < 2; ty++)
			for (int tx = 0; tx < 2; tx++)
			{
				int sx = x0 + tx, sy = y0 + ty;
				float wgt = (tx ? fx : 1 - fx) * (ty ? fy : 1 - fy);
				if (sx < 0 || sy < 0 || sx >= (int)w || sy >= (int)h || wgt <= 0) continue;
				uint2 sp = uint2 (sx, sy);
				float4 pnd = prevNormalDepth.read (sp);
				if (pnd.w <= 0) continue;
				if (prevObjid.read (sp).r != oid) continue;
				if (abs (pnd.w - pz) > 0.08f * pz + 2.0f) continue;
				if (dot (pnd.xyz, nd.xyz) < 0.8f) continue;
				float4 ph = prevHistory.read (sp);
				float4 pm = prevMoments.read (sp);
				acc += ph.rgb * wgt; acclen += ph.w * wgt;
				accm1 += pm.x * wgt; accm2 += pm.y * wgt;
				wsum += wgt;
			}
		if (wsum > 0.01f)
		{
			float inv = 1.0f / wsum;
			hist = acc * inv;
			len = min (acclen * inv + 1.0f, (float)g.misc.w);
			float alpha = max (1.0f / len, 0.03f);
			hist = mix (hist, c, alpha);
			m1 = mix (accm1 * inv, lum, alpha);
			m2 = mix (accm2 * inv, lum * lum, alpha);
		}
	}
	history.write (float4 (hist, len), px);
	moments.write (float4 (m1, m2, 0, 0), px);
	if (dc.stp & 1u)
	{
		// the a-trous input: color and variance (the history's length as the half float image
		// keeps it)
		float var = max (m2 - m1 * m1, 0.0f);
		if (float (half (len)) < 4)
			// not enough history: inflate the variance so that the spatial filter works harder
			var = var * 2.0f + 0.25f * (m1 * m1 + 0.05f);
		else
			// Variance of the accumulated estimate, not of one noisy input sample.
			var /= len;
		tmp0.write (float4 (hist, var), px);
	}
	if (dc.stp & 2u)
		color.write (float4 (hist, 1), px);		// (no spatial filter: the result)
}

// --- one a-trous iteration: src -> dst (the last one: -> color); the first one also feeds
// the history ---
kernel void denoise_atrous (constant FrameConstants &g [[buffer(0)]],
	constant DenoisePass &dc [[buffer(1)]],
	texture2d<float, access::read> src [[texture(0)]],
	texture2d<float, access::read> normalDepth [[texture(1)]],
	texture2d<uint, access::read> objid [[texture(2)]],
	texture2d<float, access::write> dst [[texture(3)]],
	texture2d<float, access::read_write> history [[texture(4)]],
	texture2d<float, access::write> color [[texture(5)]],
	uint2 px [[thread_position_in_grid]])
{
	uint w = g.res.x, h = g.res.y;
	if (px.x >= w || px.y >= h)
		return;

	float4 cp = src.read (px);
	float4 ndp = normalDepth.read (px);
	float zp = ndp.w;
	float4 r = cp;
	if (zp > 0)
	{
		float lp = luminance (cp.rgb);
		uint oid = objid.read (px).r;
		// 3x3 smoothed variance
		float vs = 0, vw = 0;
		for (int dy = -1; dy <= 1; dy++)
			for (int dx = -1; dx <= 1; dx++)
			{
				int sx = (int)px.x + dx, sy = (int)px.y + dy;
				if (sx < 0 || sy < 0 || sx >= (int)w || sy >= (int)h) continue;
				vs += src.read (uint2 (sx, sy)).w; vw += 1;
			}
		float var = vw > 0 ? vs / vw : cp.w;
		float sigma_l = 4.0f * sqrt (max (var, 0.0f)) + 1e-3f;
		// the weights of a tap: normal^64 (by squaring), and depth and luminance in one exp
		// (exp(a) exp(b) = exp(a + b)), their divisors inverted once for the pixel
		float invz = 1.0f / (0.04f * zp + 1.0f), invl = 1.0f / sigma_l;
		int stp = (int)dc.stp;
		float3 sum = 0; float sumvar = 0, wsum = 0;
		for (int ky = -2; ky <= 2; ky++)
			for (int kx = -2; kx <= 2; kx++)
			{
				int sx = (int)px.x + kx * stp, sy = (int)px.y + ky * stp;
				if (sx < 0 || sy < 0 || sx >= (int)w || sy >= (int)h) continue;
				uint2 sp = uint2 (sx, sy);
				float4 ndq = normalDepth.read (sp);
				if (ndq.w <= 0 || objid.read (sp).r != oid) continue;
				float4 cq = src.read (sp);
				float wn = dot (ndp.xyz, ndq.xyz);
				if (wn <= 0) continue;
				// wn ^ 64
				wn *= wn; wn *= wn; wn *= wn; wn *= wn; wn *= wn; wn *= wn;
				float wgt = kernel5[kx+2] * kernel5[ky+2] * wn * exp (-(abs (ndq.w - zp) * invz + abs (luminance (cq.rgb) - lp) * invl));
				sum += cq.rgb * wgt;
				sumvar += cq.w * wgt * wgt;
				wsum += wgt;
			}
		if (wsum > 1e-6f)
			r = float4 (sum / wsum, sumvar / (wsum * wsum));
	}
	if (dc.feedback & 2u)
		color.write (float4 (r.rgb, 1), px);		// (the last iteration: the result)
	else
		dst.write (r, px);
	if ((dc.feedback & 1u) && zp > 0)
		history.write (float4 (r.rgb, history.read (px).w), px);
}
