/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_denoise.c -- SVGF-style denoiser: temporal reprojection with history
// rejection, luminance variance estimation and an edge-aware a-trous filter.
// Works on demodulated lighting (irradiance), albedo is re-applied afterwards.

#include "rt_local.h"
#ifdef RT_ARCH_ARM64
#include <arm_neon.h>
#endif

void RT_GBufferAlloc (rt_gbuffer_t *g, int w, int h)
{
	int		n = w * h;
	memset (g, 0, sizeof(*g));
	g->w = w; g->h = h;
	g->color = (float *)calloc (n * 3, sizeof(float));
	g->albedo = (float *)calloc (n * 3, sizeof(float));
	g->emissive = (float *)calloc (n * 3, sizeof(float));
	g->normal = (float *)calloc (n * 3, sizeof(float));
	g->wpos = (float *)calloc (n * 3, sizeof(float));
	g->depth = (float *)calloc (n, sizeof(float));
	g->objid = (int *)calloc (n, sizeof(int));
	g->moments = (float *)calloc (n * 2, sizeof(float));
	g->history = (float *)calloc (n * 4, sizeof(float));
	g->prev_history = (float *)calloc (n * 4, sizeof(float));
	g->prev_moments = (float *)calloc (n * 2, sizeof(float));
	g->prev_normal = (float *)calloc (n * 3, sizeof(float));
	g->prev_depth = (float *)calloc (n, sizeof(float));
	g->prev_wpos = (float *)calloc (n * 3, sizeof(float));
	g->prev_objid = (int *)calloc (n, sizeof(int));
	g->tmp0 = (float *)calloc (n * 4, sizeof(float));
	g->tmp1 = (float *)calloc (n * 4, sizeof(float));
	g->out = (float *)calloc (n * 3, sizeof(float));
	g->valid_history = 0;
}

void RT_GBufferFree (rt_gbuffer_t *g)
{
	if (!g->color) return;
	free (g->color); free (g->albedo); free (g->emissive); free (g->normal); free (g->wpos);
	free (g->depth); free (g->objid); free (g->moments); free (g->history); free (g->prev_history);
	free (g->prev_moments); free (g->prev_normal); free (g->prev_depth); free (g->prev_wpos);
	free (g->prev_objid); free (g->tmp0); free (g->tmp1); free (g->out);
	memset (g, 0, sizeof(*g));
}

//============================================================================
// temporal reprojection
//============================================================================
typedef struct
{
	rt_gbuffer_t	*g;
	const rt_camera_t *cam, *prev;
	int				max_history;
	int				temporal;
} temporal_job_t;

static int project_prev (const rt_camera_t *prev, const float *wpos, float *px, float *py, float *pz)
{
	float	v[3], z, x, y;
	v[0] = wpos[0] - prev->org[0]; v[1] = wpos[1] - prev->org[1]; v[2] = wpos[2] - prev->org[2];
	z = RT_Dot (v, prev->forward);
	if (z <= 1e-3f)
		return 0;
	x = RT_Dot (v, prev->right) / (z * prev->tanx);
	y = RT_Dot (v, prev->up) / (z * prev->tany);
	*px = (x * 0.5f + 0.5f) * prev->w;
	*py = (0.5f - y * 0.5f) * prev->h;
	*pz = z;
	return 1;
}

static void temporal_row (int index, int thread, void *user)
{
	temporal_job_t *job = (temporal_job_t *)user;
	rt_gbuffer_t *g = job->g;
	int		y = index, x, w = g->w, h = g->h;

	for (x=0 ; x<w ; x++)
	{
		int		i = y*w + x, k;
		const float *c = &g->color[i*3];
		float	lum = RT_Luminance (c);
		float	hist[3], len, m1, m2;
		float	px, py, pz;
		int		have = 0;

		if (g->depth[i] > 0 && job->temporal && g->valid_history && project_prev (job->prev, &g->wpos[i*3], &px, &py, &pz))
		{
			// bilinear taps with consistency tests
			int		x0 = (int)floorf (px - 0.5f), y0 = (int)floorf (py - 0.5f), tx, ty;
			float	fx = px - 0.5f - x0, fy = py - 0.5f - y0, wsum = 0;
			float	acc[3] = {0,0,0}, acclen = 0, accm1 = 0, accm2 = 0;
			for (ty=0 ; ty<2 ; ty++)
				for (tx=0 ; tx<2 ; tx++)
				{
					int		sx = x0 + tx, sy = y0 + ty, j;
					float	wgt = (tx ? fx : 1-fx) * (ty ? fy : 1-fy);
					if (sx < 0 || sy < 0 || sx >= w || sy >= h || wgt <= 0)
						continue;
					j = sy*w + sx;
					if (g->prev_depth[j] <= 0)
						continue;
					if (g->prev_objid[j] != g->objid[i])
						continue;
					if (fabsf (g->prev_depth[j] - pz) > 0.08f * pz + 2.0f)
						continue;
					if (RT_Dot (&g->prev_normal[j*3], &g->normal[i*3]) < 0.8f)
						continue;
					acc[0] += g->prev_history[j*4+0] * wgt;
					acc[1] += g->prev_history[j*4+1] * wgt;
					acc[2] += g->prev_history[j*4+2] * wgt;
					acclen += g->prev_history[j*4+3] * wgt;
					accm1 += g->prev_moments[j*2+0] * wgt;
					accm2 += g->prev_moments[j*2+1] * wgt;
					wsum += wgt;
				}
			if (wsum > 0.01f)
			{
				float inv = 1.0f / wsum, alpha;
				hist[0] = acc[0]*inv; hist[1] = acc[1]*inv; hist[2] = acc[2]*inv;
				len = acclen * inv + 1.0f;
				if (len > job->max_history) len = (float)job->max_history;
				alpha = 1.0f / len;
				if (alpha < 0.03f) alpha = 0.03f;
				for (k=0 ; k<3 ; k++)
					hist[k] = hist[k] * (1-alpha) + c[k] * alpha;
				m1 = accm1*inv * (1-alpha) + lum * alpha;
				m2 = accm2*inv * (1-alpha) + lum*lum * alpha;
				have = 1;
			}
		}
		if (!have)
		{
			hist[0] = c[0]; hist[1] = c[1]; hist[2] = c[2];
			len = 1;
			m1 = lum;
			m2 = lum*lum;
		}
		g->history[i*4+0] = hist[0]; g->history[i*4+1] = hist[1]; g->history[i*4+2] = hist[2];
		g->history[i*4+3] = len;
		g->moments[i*2+0] = m1;
		g->moments[i*2+1] = m2;
	}
}

//============================================================================
// spatial a-trous filtering
//============================================================================
typedef struct
{
	rt_gbuffer_t	*g;
	const float		*in;		// rgb + variance
	float			*out;
	int				step;
	int				feedback;	// write filtered color back into history (first iteration)
} atrous_job_t;

static const float kernel5[5] = { 1.0f/16, 1.0f/4, 3.0f/8, 1.0f/4, 1.0f/16 };

static void atrous_pixel (const atrous_job_t *job, int x, int y)
{
	rt_gbuffer_t *g = job->g;
	int		w = g->w, h = g->h, step = job->step;
	int		i = y*w + x, dx, dy, k;
	const float *cp = &job->in[i*4];
	float	lp = RT_Luminance (cp), zp = g->depth[i];
	const float *np = &g->normal[i*3];
	float	var = cp[3];
	float	sum[3] = {0,0,0}, sumvar = 0, wsum = 0;
	float	sigma_l;

	if (zp <= 0)
	{
		job->out[i*4+0] = cp[0]; job->out[i*4+1] = cp[1]; job->out[i*4+2] = cp[2]; job->out[i*4+3] = cp[3];
		return;
	}
	// smoothed variance (3x3) for the luminance edge stopping
	{
		float vs = 0, vw = 0;
		for (dy=-1 ; dy<=1 ; dy++)
			for (dx=-1 ; dx<=1 ; dx++)
			{
				int sx = x+dx, sy = y+dy;
				if (sx < 0 || sy < 0 || sx >= w || sy >= h) continue;
				vs += job->in[(sy*w+sx)*4+3];
				vw += 1;
			}
		var = vw > 0 ? vs / vw : var;
	}
	sigma_l = 4.0f * sqrtf (var > 0 ? var : 0) + 1e-3f;

	for (dy=-2 ; dy<=2 ; dy++)
		for (dx=-2 ; dx<=2 ; dx++)
		{
			int		sx = x + dx*step, sy = y + dy*step, j;
			const float *cq;
			float	wgt, lq, zq, wn, wz, wl;
			if (sx < 0 || sy < 0 || sx >= w || sy >= h)
				continue;
			j = sy*w + sx;
			zq = g->depth[j];
			if (zq <= 0 || g->objid[j] != g->objid[i])
				continue;
			cq = &job->in[j*4];
			lq = RT_Luminance (cq);
			wn = RT_Dot (np, &g->normal[j*3]);
			if (wn <= 0) continue;
			wn = wn*wn; wn = wn*wn; wn = wn*wn; wn = wn*wn; wn = wn*wn; wn = wn*wn;		// ^64
			wz = expf (-fabsf (zq - zp) / (0.04f * zp + 1.0f));
			wl = expf (-fabsf (lq - lp) / sigma_l);
			wgt = kernel5[dx+2] * kernel5[dy+2] * wn * wz * wl;
			sum[0] += cq[0] * wgt; sum[1] += cq[1] * wgt; sum[2] += cq[2] * wgt;
			sumvar += cq[3] * wgt * wgt;
			wsum += wgt;
		}
	if (wsum > 1e-6f)
	{
		float inv = 1.0f / wsum;
		for (k=0 ; k<3 ; k++)
			job->out[i*4+k] = sum[k] * inv;
		job->out[i*4+3] = sumvar * inv * inv;
	}
	else
	{
		for (k=0 ; k<4 ; k++)
			job->out[i*4+k] = cp[k];
	}
	if (job->feedback)
	{
		g->history[i*4+0] = job->out[i*4+0];
		g->history[i*4+1] = job->out[i*4+1];
		g->history[i*4+2] = job->out[i*4+2];
	}
}

#ifdef RT_ARCH_ARM64
//============================================================================
// NEON a-trous: four horizontally adjacent pixels per iteration.  The rgb+var,
// normal, depth and object id of four neighbours are four consecutive entries
// of each buffer, so every tap is a (de-interleaving) vector load, and the
// two exponentials per tap run on four lanes.  Only pixels whose whole filter
// footprint lies inside the image take this path (no bounds tests), the
// border band uses atrous_pixel.
//============================================================================

// exp(x) for x <= 0: 2^(x log2 e), the fraction with a degree 6 Taylor series
// (relative error below 2e-5, far below what filter weights need)
RT_INLINE float32x4_t neon_exp (float32x4_t x)
{
	float32x4_t	t = vmulq_n_f32 (vmaxq_f32 (x, vdupq_n_f32 (-87.0f)), 1.44269504f);
	float32x4_t	fl = vrndmq_f32 (t);
	float32x4_t	f = vsubq_f32 (t, fl);
	float32x4_t	p = vdupq_n_f32 (1.5403530e-4f);
	p = vfmaq_f32 (vdupq_n_f32 (1.3333558e-3f), p, f);
	p = vfmaq_f32 (vdupq_n_f32 (9.6181291e-3f), p, f);
	p = vfmaq_f32 (vdupq_n_f32 (5.5504109e-2f), p, f);
	p = vfmaq_f32 (vdupq_n_f32 (2.4022651e-1f), p, f);
	p = vfmaq_f32 (vdupq_n_f32 (6.9314718e-1f), p, f);
	p = vfmaq_f32 (vdupq_n_f32 (1.0f), p, f);
	// times 2^floor(t): add the integer to the exponent field
	return vreinterpretq_f32_s32 (vaddq_s32 (vreinterpretq_s32_f32 (p), vshlq_n_s32 (vcvtq_s32_f32 (fl), 23)));
}

RT_INLINE float32x4_t neon_luminance (float32x4_t r, float32x4_t g, float32x4_t b)
{
	return vfmaq_n_f32 (vfmaq_n_f32 (vmulq_n_f32 (r, 0.2126f), g, 0.7152f), b, 0.0722f);
}

static void atrous_quad (const atrous_job_t *job, int x, int y)
{
	rt_gbuffer_t *g = job->g;
	int			w = g->w, step = job->step, i = y*w + x, dx, dy;
	float32x4x4_t cp = vld4q_f32 (&job->in[i*4]);		// r, g, b, variance of the four pixels
	float32x4x3_t np = vld3q_f32 (&g->normal[i*3]);
	float32x4_t	zp = vld1q_f32 (&g->depth[i]);
	int32x4_t	op = vld1q_s32 (&g->objid[i]);
	float32x4_t	zero = vdupq_n_f32 (0.0f), one = vdupq_n_f32 (1.0f);
	float32x4_t	lp = neon_luminance (cp.val[0], cp.val[1], cp.val[2]);
	uint32x4_t	valid = vcgtq_f32 (zp, zero);
	float32x4_t	var = zero, sigma_l, inv_sigma, inv_zs;
	float32x4_t	sumr = zero, sumg = zero, sumb = zero, sumvar = zero, wsum = zero, inv;
	uint32x4_t	norm;
	float32x4x4_t out;

	// smoothed variance (3x3) for the luminance edge stopping
	for (dy=-1 ; dy<=1 ; dy++)
		for (dx=-1 ; dx<=1 ; dx++)
			var = vaddq_f32 (var, vld4q_f32 (&job->in[((y+dy)*w + x+dx)*4]).val[3]);
	sigma_l = vfmaq_n_f32 (vdupq_n_f32 (1e-3f), vsqrtq_f32 (vmaxq_f32 (vmulq_n_f32 (var, 1.0f/9), zero)), 4.0f);
	inv_sigma = vdivq_f32 (one, sigma_l);
	inv_zs = vdivq_f32 (one, vfmaq_n_f32 (one, zp, 0.04f));

	for (dy=-2 ; dy<=2 ; dy++)
		for (dx=-2 ; dx<=2 ; dx++)
		{
			int			j = (y + dy*step)*w + x + dx*step;
			float32x4_t	zq = vld1q_f32 (&g->depth[j]);
			int32x4_t	oq = vld1q_s32 (&g->objid[j]);
			float32x4x4_t cq = vld4q_f32 (&job->in[j*4]);
			float32x4x3_t nq = vld3q_f32 (&g->normal[j*3]);
			float32x4_t	wn = vfmaq_f32 (vfmaq_f32 (vmulq_f32 (np.val[0], nq.val[0]), np.val[1], nq.val[1]), np.val[2], nq.val[2]);
			uint32x4_t	ok = vandq_u32 (vandq_u32 (vcgtq_f32 (zq, zero), vceqq_s32 (oq, op)), vcgtq_f32 (wn, zero));
			float32x4_t	wz, wl, lq, wgt;
			wn = vmulq_f32 (wn, wn); wn = vmulq_f32 (wn, wn); wn = vmulq_f32 (wn, wn);
			wn = vmulq_f32 (wn, wn); wn = vmulq_f32 (wn, wn); wn = vmulq_f32 (wn, wn);		// ^64
			wz = neon_exp (vnegq_f32 (vmulq_f32 (vabdq_f32 (zq, zp), inv_zs)));
			lq = neon_luminance (cq.val[0], cq.val[1], cq.val[2]);
			wl = neon_exp (vnegq_f32 (vmulq_f32 (vabdq_f32 (lq, lp), inv_sigma)));
			wgt = vmulq_n_f32 (vmulq_f32 (vmulq_f32 (wn, wz), wl), kernel5[dx+2] * kernel5[dy+2]);
			wgt = vbslq_f32 (ok, wgt, zero);
			sumr = vfmaq_f32 (sumr, cq.val[0], wgt);
			sumg = vfmaq_f32 (sumg, cq.val[1], wgt);
			sumb = vfmaq_f32 (sumb, cq.val[2], wgt);
			sumvar = vfmaq_f32 (sumvar, cq.val[3], vmulq_f32 (wgt, wgt));
			wsum = vaddq_f32 (wsum, wgt);
		}
	// normalize where there is weight and depth, otherwise the input passes through
	norm = vandq_u32 (valid, vcgtq_f32 (wsum, vdupq_n_f32 (1e-6f)));
	inv = vdivq_f32 (one, wsum);
	out.val[0] = vbslq_f32 (norm, vmulq_f32 (sumr, inv), cp.val[0]);
	out.val[1] = vbslq_f32 (norm, vmulq_f32 (sumg, inv), cp.val[1]);
	out.val[2] = vbslq_f32 (norm, vmulq_f32 (sumb, inv), cp.val[2]);
	out.val[3] = vbslq_f32 (norm, vmulq_f32 (sumvar, vmulq_f32 (inv, inv)), cp.val[3]);
	vst4q_f32 (&job->out[i*4], out);
	if (job->feedback)
	{
		float32x4x4_t hs = vld4q_f32 (&g->history[i*4]);
		hs.val[0] = out.val[0]; hs.val[1] = out.val[1]; hs.val[2] = out.val[2];
		vst4q_f32 (&g->history[i*4], hs);
	}
}
#endif

static void atrous_row (int index, int thread, void *user)
{
	atrous_job_t *job = (atrous_job_t *)user;
	rt_gbuffer_t *g = job->g;
	int		y = index, x = 0, w = g->w, step = job->step;

#ifdef RT_ARCH_ARM64
	if (y >= 2*step && y + 2*step < g->h)
	{
		// groups of four whose taps all lie inside the image
		int xa = 2*step, xb = w - 4 - 2*step;
		for (x=0 ; x<xa && x<w ; x++)
			atrous_pixel (job, x, y);
		for (x=xa ; x<=xb ; x+=4)
			atrous_quad (job, x, y);
	}
#endif
	for ( ; x<w ; x++)
		atrous_pixel (job, x, y);
}

//============================================================================
// a-trous filter on planar buffers (x64): the selected kernels (rt_kernels.c,
// SSE4.1 / AVX2 / AVX-512) filter whole vectors of pixels whose footprint lies
// inside the image, atrous_pixel_planar the band along the border.  The
// buffers of the filter are planes there (tmp0/tmp1: red, green, blue,
// variance; the normals get planes of their own), so that the kernels load
// every tap with one vector load.
//============================================================================
static float	*planar_normal;		// x, y, z planes of the frame's normals
static int		planar_alloc;

static void atrous_pixel_planar (const rt_atrous_t *job, int x, int y)
{
	int			w = job->w, h = job->h, n = w * job->h, step = job->step;
	int			i = y*w + x, dx, dy, k;
	const float	*in = job->in, *nrm = job->normal;
	float		*out = job->out;
	float		cp[4], np[3], lp, zp = job->depth[i], var, sigma_l;
	float		sum[3] = {0,0,0}, sumvar = 0, wsum = 0;

	for (k=0 ; k<4 ; k++)
		cp[k] = in[k*n + i];
	if (zp <= 0)
	{
		for (k=0 ; k<4 ; k++)
			out[k*n + i] = cp[k];
		return;
	}
	np[0] = nrm[i]; np[1] = nrm[n + i]; np[2] = nrm[2*n + i];
	lp = RT_Luminance (cp);
	// smoothed variance (3x3) for the luminance edge stopping
	{
		float vs = 0, vw = 0;
		for (dy=-1 ; dy<=1 ; dy++)
			for (dx=-1 ; dx<=1 ; dx++)
			{
				int sx = x+dx, sy = y+dy;
				if (sx < 0 || sy < 0 || sx >= w || sy >= h) continue;
				vs += in[3*n + sy*w + sx];
				vw += 1;
			}
		var = vw > 0 ? vs / vw : cp[3];
	}
	sigma_l = 4.0f * sqrtf (var > 0 ? var : 0) + 1e-3f;

	for (dy=-2 ; dy<=2 ; dy++)
		for (dx=-2 ; dx<=2 ; dx++)
		{
			int		sx = x + dx*step, sy = y + dy*step, j;
			float	cq[3], wgt, lq, zq, wn, wz, wl;
			if (sx < 0 || sy < 0 || sx >= w || sy >= h)
				continue;
			j = sy*w + sx;
			zq = job->depth[j];
			if (zq <= 0 || job->objid[j] != job->objid[i])
				continue;
			wn = np[0]*nrm[j] + np[1]*nrm[n + j] + np[2]*nrm[2*n + j];
			if (wn <= 0) continue;
			cq[0] = in[j]; cq[1] = in[n + j]; cq[2] = in[2*n + j];
			lq = RT_Luminance (cq);
			wn = wn*wn; wn = wn*wn; wn = wn*wn; wn = wn*wn; wn = wn*wn; wn = wn*wn;		// ^64
			wz = expf (-fabsf (zq - zp) / (0.04f * zp + 1.0f));
			wl = expf (-fabsf (lq - lp) / sigma_l);
			wgt = kernel5[dx+2] * kernel5[dy+2] * wn * wz * wl;
			sum[0] += cq[0] * wgt; sum[1] += cq[1] * wgt; sum[2] += cq[2] * wgt;
			sumvar += in[3*n + j] * wgt * wgt;
			wsum += wgt;
		}
	if (wsum > 1e-6f)
	{
		float inv = 1.0f / wsum;
		for (k=0 ; k<3 ; k++)
			out[k*n + i] = sum[k] * inv;
		out[3*n + i] = sumvar * inv * inv;
	}
	else
	{
		for (k=0 ; k<4 ; k++)
			out[k*n + i] = cp[k];
	}
	if (job->history)
	{
		job->history[i*4+0] = out[i];
		job->history[i*4+1] = out[n + i];
		job->history[i*4+2] = out[2*n + i];
	}
}

static void atrous_row_planar (int index, int thread, void *user)
{
	const rt_atrous_t *job = (const rt_atrous_t *)user;
	int		y = index, x = 0, w = job->w, reach = 2 * job->step;

	// (the kernels leave out the taps above or below the image themselves, the
	// columns of the bands along the left and right edge are filtered here)
	if (w > 2 * reach)
	{
		for ( ; x<reach ; x++)
			atrous_pixel_planar (job, x, y);
		x += rt_kern->atrous_span (job, y, x, w - 2 * reach);
	}
	for ( ; x<w ; x++)
		atrous_pixel_planar (job, x, y);
}

static void copy_out_row_planar (int index, int thread, void *user)
{
	rt_gbuffer_t *g = (rt_gbuffer_t *)user;
	const float *src = g->tmp0;
	int		x, w = g->w, n = g->w * g->h, y = index;
	for (x=0 ; x<w ; x++)
	{
		int i = y*w + x;
		g->out[i*3+0] = src[i];
		g->out[i*3+1] = src[n + i];
		g->out[i*3+2] = src[2*n + i];
	}
}

//============================================================================
// driver
//============================================================================
typedef struct { rt_gbuffer_t *g; int temporal; int planar; } prep_job_t;

static void prep_row (int index, int thread, void *user)
{
	prep_job_t *job = (prep_job_t *)user;
	rt_gbuffer_t *g = job->g;
	int		x, w = g->w, n = g->w * g->h, y = index;
	for (x=0 ; x<w ; x++)
	{
		int		i = y*w + x;
		float	m1 = g->moments[i*2], m2 = g->moments[i*2+1], len = g->history[i*4+3], var;
		var = m2 - m1*m1;
		if (var < 0) var = 0;
		if (len < 4)
		{
			// not enough history: inflate the variance so that the spatial filter works harder
			var = var * 2.0f + 0.25f * (m1*m1 + 0.05f);
		}
		else
		{
			// Moments describe noisy samples, but the spatial filter receives
			// their temporal mean. Its uncertainty decreases with history.
			// Keeping sample variance here blurred converged shadow boundaries.
			var /= len;
		}
		if (job->planar)
		{
			g->tmp0[i] = g->history[i*4+0];
			g->tmp0[n + i] = g->history[i*4+1];
			g->tmp0[2*n + i] = g->history[i*4+2];
			g->tmp0[3*n + i] = var;
			planar_normal[i] = g->normal[i*3+0];
			planar_normal[n + i] = g->normal[i*3+1];
			planar_normal[2*n + i] = g->normal[i*3+2];
			continue;
		}
		g->tmp0[i*4+0] = g->history[i*4+0];
		g->tmp0[i*4+1] = g->history[i*4+1];
		g->tmp0[i*4+2] = g->history[i*4+2];
		g->tmp0[i*4+3] = var;
	}
}

static void copy_out_row (int index, int thread, void *user)
{
	rt_gbuffer_t *g = (rt_gbuffer_t *)user;
	const float *src = g->tmp0;
	int		x, w = g->w, y = index;
	for (x=0 ; x<w ; x++)
	{
		int i = y*w + x;
		g->out[i*3+0] = src[i*4+0];
		g->out[i*3+1] = src[i*4+1];
		g->out[i*3+2] = src[i*4+2];
	}
}

static void swap_history (rt_gbuffer_t *g)
{
	float	*t;
	int		*ti;
	t = g->prev_history; g->prev_history = g->history; g->history = t;
	t = g->prev_moments; g->prev_moments = g->moments; g->moments = t;
	t = g->prev_normal; g->prev_normal = g->normal; g->normal = t;
	t = g->prev_depth; g->prev_depth = g->depth; g->depth = t;
	t = g->prev_wpos; g->prev_wpos = g->wpos; g->wpos = t;
	ti = g->prev_objid; g->prev_objid = g->objid; g->objid = ti;
	g->valid_history = 1;
}

void RT_Denoise (rt_gbuffer_t *g, const rt_camera_t *cam, const rt_camera_t *prevcam, int enable_temporal, int enable_spatial, int max_history)
{
	temporal_job_t	tj;
	prep_job_t		pj;
	atrous_job_t	aj;
	int				it, iterations = 4;

	if (!enable_temporal && !enable_spatial)
	{
		memcpy (g->out, g->color, g->w * g->h * 3 * sizeof(float));
		// keep buffers consistent for later frames
		{
			int i, n = g->w*g->h;
			for (i=0 ; i<n ; i++)
			{
				g->history[i*4+0] = g->color[i*3+0]; g->history[i*4+1] = g->color[i*3+1]; g->history[i*4+2] = g->color[i*3+2];
				g->history[i*4+3] = 1;
			}
		}
		swap_history (g);
		return;
	}

	tj.g = g; tj.cam = cam; tj.prev = prevcam; tj.max_history = max_history; tj.temporal = enable_temporal;
	RT_ParallelFor (g->h, temporal_row, &tj);

	if (!enable_spatial)
	{
		int i, n = g->w*g->h;
		for (i=0 ; i<n ; i++)
		{
			g->out[i*3+0] = g->history[i*4+0]; g->out[i*3+1] = g->history[i*4+1]; g->out[i*3+2] = g->history[i*4+2];
		}
		swap_history (g);
		return;
	}

	// x64: the kernels of the selected instruction set filter planar copies (rt_kernels.c)
	pj.planar = rt_kern && rt_kern->atrous_span;
	if (pj.planar && planar_alloc < g->w * g->h)
	{
		free (planar_normal);
		planar_normal = (float *)malloc (g->w * g->h * 3 * sizeof(float));
		planar_alloc = planar_normal ? g->w * g->h : 0;
		pj.planar = planar_normal != NULL;
	}

	pj.g = g; pj.temporal = enable_temporal;
	RT_ParallelFor (g->h, prep_row, &pj);

	if (pj.planar)
	{
		rt_atrous_t	a;

		a.w = g->w; a.h = g->h;
		a.normal = planar_normal;
		a.depth = g->depth;
		a.objid = g->objid;
		for (it=0 ; it<iterations ; it++)
		{
			a.in = (it & 1) ? g->tmp1 : g->tmp0;
			a.out = (it & 1) ? g->tmp0 : g->tmp1;
			a.step = 1 << it;
			a.history = (it == 0 && enable_temporal) ? g->history : NULL;
			RT_ParallelFor (g->h, atrous_row_planar, &a);
		}
		// the result is in tmp0 (an even number of passes)
		RT_ParallelFor (g->h, copy_out_row_planar, g);
		swap_history (g);
		return;
	}

	aj.g = g;
	for (it=0 ; it<iterations ; it++)
	{
		aj.in = (it & 1) ? g->tmp1 : g->tmp0;
		aj.out = (it & 1) ? g->tmp0 : g->tmp1;
		aj.step = 1 << it;
		aj.feedback = (it == 0) && enable_temporal;
		RT_ParallelFor (g->h, atrous_row, &aj);
	}
	// result is in tmp0 when iterations is even
	if (iterations & 1)
	{
		float *t = g->tmp0; g->tmp0 = g->tmp1; g->tmp1 = t;
	}
	RT_ParallelFor (g->h, copy_out_row, g);
	swap_history (g);
}
