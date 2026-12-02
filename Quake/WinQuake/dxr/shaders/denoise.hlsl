// RTQuake - SVGF-style denoiser (temporal reprojection, variance estimation,
// edge-aware a-trous wavelet filter).  One compute shader, its passes selected by a
// root constant.  Mirrors rt_denoise.c.
//
// The passes of a frame (dxr_backend.cpp, vk_backend.cpp):
//   mode 0  temporal reprojection (with accumulation off it keeps the history consistent);
//           step 1: it also writes the a-trous input (tmp0: color, variance), step 2: the
//           result (color) when there is no spatial filter
//   mode 2  an a-trous iteration (steps 1, 2, 4, 8); feedback 1: the result goes back into
//           the history (the first one, with accumulation), feedback 2: the last one, whose
//           result goes into color
// (Until 2026-11-16 the variance prep, the copy of the last result and the temporal result
// were passes of their own, modes 1, 3 and 4: three more reads and writes of the image.)
//
// An a-trous iteration reads its 5x5 taps from group shared memory.  A group of 8x8
// threads does not filter 8x8 pixels next to each other but 8x8 pixels of the lattice of
// the step (a step apart: the group's ids are split into the block of 8 steps by 8 steps
// and the offset in it), so that all of their taps are points of the same lattice and a
// 12x12 tile of it holds them: each point of the tile is read once, 2.25 reads a pixel of
// normal and depth, object id and color instead of 25.  The 3x3 variance of a pixel (its
// neighbors) comes from the tile for step 1 and from the image for the larger steps.  The
// sums, and their order, are those of the version that read every tap from the images.

#include "rt_common.hlsli"

struct DenoiseConstants
{
	uint	mode;		// 0 temporal, 2 a-trous
	uint	step;		// a-trous: the step; temporal: 1 = also the a-trous input, 2 = also the result
	uint	feedback;	// a-trous: 1 = write the result back into the history, 2 = the last iteration
	uint	pad;		// a-trous: which tmp image is read (ping-pong)
};
RT_PASS_CONSTANTS ConstantBuffer<DenoiseConstants> dc : register(b1);

static const float kernel5[5] = { 1.0f/16, 1.0f/4, 3.0f/8, 1.0f/4, 1.0f/16 };

// the a-trous tile: the group's 8x8 points of the lattice and two more on every side
#define LT	12
groupshared float4	lds_nd[LT * LT];	// normal, view depth (0: no surface there, or outside the image)
groupshared float4	lds_c[LT * LT];		// color, variance
groupshared uint	lds_obj[LT * LT];	// object id

bool project_prev(float3 wpos, out float2 pxy, out float z)
{
	float3 v = wpos - g.prev_org.xyz;
	z = dot(v, g.prev_forward.xyz);
	pxy = 0;
	if (z <= 1e-3f) return false;
	float x = dot(v, g.prev_right.xyz) / (z * g.prev_forward.w);
	float y = dot(v, g.prev_up.xyz) / (z * g.prev_right.w);
	pxy = float2((x * 0.5f + 0.5f) * g.res.x, (0.5f - y * 0.5f) * g.res.y);
	return true;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uint gi : SV_GroupIndex)
{
	uint w = g.res.x, h = g.res.y;

	RWTexture2D<float4> color = ResourceDescriptorHeap[g.heap5.x];
	RWTexture2D<float4> normalDepth = ResourceDescriptorHeap[g.heap5.w];
	RWTexture2D<uint> objid = ResourceDescriptorHeap[g.heap6.y];
	RWTexture2D<float4> history = ResourceDescriptorHeap[g.heap6.z];

	if (dc.mode == 0)
	{
		uint2 px = id.xy;
		if (px.x >= w || px.y >= h)
			return;
		RWTexture2D<float4> wpos = ResourceDescriptorHeap[g.heap6.x];
		RWTexture2D<float4> prevHistory = ResourceDescriptorHeap[g.heap6.w];
		RWTexture2D<float4> moments = ResourceDescriptorHeap[g.heap7.x];
		RWTexture2D<float4> prevMoments = ResourceDescriptorHeap[g.heap7.y];
		RWTexture2D<float4> tmp0 = ResourceDescriptorHeap[g.heap7.z];
		RWTexture2D<float4> prevNormalDepth = ResourceDescriptorHeap[g.heap8.y];
		RWTexture2D<uint> prevObjid = ResourceDescriptorHeap[g.heap8.z];

		// temporal reprojection
		float3 c = color[px].rgb;
		float lum = luminance(c);
		float4 nd = normalDepth[px];
		float3 hist = c;
		float len = 1, m1 = lum, m2 = lum * lum;
		float2 ppx; float pz;
		if (nd.w > 0 && g.misc.y != 0 && g.frame.x > 0 && project_prev(wpos[px].xyz, ppx, pz))
		{
			int x0 = (int)floor(ppx.x - 0.5f), y0 = (int)floor(ppx.y - 0.5f);
			float fx = ppx.x - 0.5f - x0, fy = ppx.y - 0.5f - y0;
			float wsum = 0, acclen = 0, accm1 = 0, accm2 = 0;
			float3 acc = 0;
			uint oid = objid[px];
			[unroll]
			for (int ty = 0; ty < 2; ty++)
				[unroll]
				for (int tx = 0; tx < 2; tx++)
				{
					int sx = x0 + tx, sy = y0 + ty;
					float wgt = (tx ? fx : 1 - fx) * (ty ? fy : 1 - fy);
					if (sx < 0 || sy < 0 || sx >= (int)w || sy >= (int)h || wgt <= 0) continue;
					uint2 sp = uint2(sx, sy);
					float4 pnd = prevNormalDepth[sp];
					if (pnd.w <= 0) continue;
					if (prevObjid[sp] != oid) continue;
					if (abs(pnd.w - pz) > 0.08f * pz + 2.0f) continue;
					if (dot(pnd.xyz, nd.xyz) < 0.8f) continue;
					float4 ph = prevHistory[sp];
					float4 pm = prevMoments[sp];
					acc += ph.rgb * wgt; acclen += ph.w * wgt;
					accm1 += pm.x * wgt; accm2 += pm.y * wgt;
					wsum += wgt;
				}
			if (wsum > 0.01f)
			{
				float inv = 1.0f / wsum;
				hist = acc * inv;
				len = min(acclen * inv + 1.0f, (float)g.misc.w);
				float alpha = max(1.0f / len, 0.03f);
				hist = lerp(hist, c, alpha);
				m1 = lerp(accm1 * inv, lum, alpha);
				m2 = lerp(accm2 * inv, lum * lum, alpha);
			}
		}
		history[px] = float4(hist, len);
		moments[px] = float4(m1, m2, 0, 0);
		if (dc.step & 1u)
		{
			// the a-trous input: color and variance (the history's length as the half float
			// image keeps it)
			float var = max(m2 - m1 * m1, 0);
			if (f16tof32(f32tof16(len)) < 4)
				var = var * 2.0f + 0.25f * (m1 * m1 + 0.05f);
			else
				// Filter the temporal estimate, whose variance falls with history,
				// rather than smearing shadows with single-sample variance forever.
				var /= len;
			tmp0[px] = float4(hist, var);
		}
		if (dc.step & 2u)
			color[px] = float4(hist, 1);		// (no spatial filter: the result)
		return;
	}

	// --- an a-trous iteration: in = tmp1 or tmp0 by the ping-pong index.  (The descriptor's
	// index is chosen, not the resource: the SPIR-V of the Vulkan backend has no conditional
	// on a resource.) ---
	RWTexture2D<float4> src = ResourceDescriptorHeap[(dc.pad & 1) ? g.heap7.w : g.heap7.z];
	RWTexture2D<float4> dst = ResourceDescriptorHeap[(dc.pad & 1) ? g.heap7.z : g.heap7.w];
	int step = (int)dc.step;
	// the group's lattice: (gid / step) the block of 8 steps by 8 steps, (gid % step) the offset in it
	int2 base = int2((gid.xy / dc.step) * (8u * dc.step) + (gid.xy % dc.step));
	for (uint k = gi; k < LT * LT; k += 64)
	{
		int2 q = base + (int2(k % LT, k / LT) - 2) * step;
		float4 nd = 0, cq = 0;
		uint o = 0;
		if (q.x >= 0 && q.y >= 0 && q.x < (int)w && q.y < (int)h)
		{
			nd = normalDepth[uint2(q)];
			cq = src[uint2(q)];
			o = objid[uint2(q)];
		}
		lds_nd[k] = nd;
		lds_c[k] = cq;
		lds_obj[k] = o;
	}
	GroupMemoryBarrierWithGroupSync();

	int2 p = base + int2(tid.xy) * step;
	if (p.x >= (int)w || p.y >= (int)h)
		return;
	uint2 px = uint2(p);
	int ci = (int)(tid.y + 2) * LT + (int)(tid.x + 2);
	float4 cp = lds_c[ci];
	float4 ndp = lds_nd[ci];
	float zp = ndp.w;
	float4 r = cp;
	if (zp > 0)
	{
		float lp = luminance(cp.rgb);
		uint oid = lds_obj[ci];
		// 3x3 smoothed variance (the pixel's neighbors: the tile's for step 1)
		float vs = 0, vw = 0;
		[unroll]
		for (int dy = -1; dy <= 1; dy++)
			[unroll]
			for (int dx = -1; dx <= 1; dx++)
			{
				int sx = p.x + dx, sy = p.y + dy;
				if (sx < 0 || sy < 0 || sx >= (int)w || sy >= (int)h) continue;
				if (step == 1)
					vs += lds_c[ci + dy * LT + dx].w;
				else
					vs += src[uint2(sx, sy)].w;
				vw += 1;
			}
		float var = vw > 0 ? vs / vw : cp.w;
		float sigma_l = 4.0f * sqrt(max(var, 0)) + 1e-3f;
		// the weights of a tap: normal^64 (by squaring), and depth and luminance in one exp
		// (exp(a) exp(b) = exp(a + b)), their divisors inverted once for the pixel
		float invz = 1.0f / (0.04f * zp + 1.0f), invl = 1.0f / sigma_l;
		float3 sum = 0; float sumvar = 0, wsum = 0;
		[unroll]
		for (int ky = -2; ky <= 2; ky++)
			[unroll]
			for (int kx = -2; kx <= 2; kx++)
			{
				int ti = ci + ky * LT + kx;
				float4 ndq = lds_nd[ti];
				if (ndq.w <= 0 || lds_obj[ti] != oid) continue;
				float4 cq = lds_c[ti];
				float wn = dot(ndp.xyz, ndq.xyz);
				if (wn <= 0) continue;
				wn *= wn; wn *= wn; wn *= wn; wn *= wn; wn *= wn; wn *= wn;
				float wgt = kernel5[kx+2] * kernel5[ky+2] * wn * exp(-(abs(ndq.w - zp) * invz + abs(luminance(cq.rgb) - lp) * invl));
				sum += cq.rgb * wgt;
				sumvar += cq.w * wgt * wgt;
				wsum += wgt;
			}
		if (wsum > 1e-6f)
			r = float4(sum / wsum, sumvar / (wsum * wsum));
	}
	if (dc.feedback & 2u)
		color[px] = float4(r.rgb, 1);		// (the last iteration: the result)
	else
		dst[px] = r;
	if ((dc.feedback & 1u) && zp > 0)
		history[px] = float4(r.rgb, history[px].w);
}
