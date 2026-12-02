/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_integrator.c -- CPU renderer: top-level traversal, shading, direct
// lighting (next event estimation with resampled importance sampling), the
// deterministic ray tracer and the path tracer, tonemapping and output.

#include "rt_local.h"
#ifdef _WIN32
#include "winquake.h"
#include <windows.h>
#else
#include "mac/macquake.h"
#include <stdatomic.h>
#endif

const rt_kernels_t	*rt_kern;

static rt_gbuffer_t	gbuf;
static int			rw, rh;				// render resolution
static int			screen_w, screen_h;	// vid_rt_image size
#ifdef _WIN32
static volatile LONG	ray_counter;
#define ADD_RAYS(n)		InterlockedExchangeAdd (&ray_counter, (n))
#else
static atomic_int		ray_counter;
#define ADD_RAYS(n)		atomic_fetch_add_explicit (&ray_counter, (n), memory_order_relaxed)
#endif
// rays are counted per thread and added to ray_counter once per tile: one shared
// atomic per ray made all cores fight over the same cache line
static RT_THREAD_LOCAL int	tl_rays;
#define COUNT_RAY()	(tl_rays++)

#define TILE		16
#define RAY_EPS		0.03f

//============================================================================
// top-level traversal
//============================================================================
RT_INLINE int slab_test (const float *bmin, const float *bmax, const float *o, const float *inv, float tmin, float tmax, float *tnear_out)
{
	float	t0, t1, tn = tmin, tf = tmax;
	int		i;
	for (i=0 ; i<3 ; i++)
	{
		t0 = (bmin[i] - o[i]) * inv[i];
		t1 = (bmax[i] - o[i]) * inv[i];
		if (t0 > t1) { float t = t0; t0 = t1; t1 = t; }
		if (t0 > tn) tn = t0;
		if (t1 < tf) tf = t1;
	}
	*tnear_out = tn;
	return tn <= tf;
}

static void make_inv (const float *d, float *inv)
{
	int		i;
	for (i=0 ; i<3 ; i++)
	{
		float v = d[i];
		if (v > -1e-12f && v < 1e-12f)
			v = v < 0 ? -1e-12f : 1e-12f;
		inv[i] = 1.0f / v;
	}
}

static void object_ray (const rt_instance_t *in, const rt_ray_t *ray, rt_ray_t *out)
{
	RT_TransformPoint (in->inv, ray->o, out->o);
	RT_TransformDir (in->inv, ray->d, out->d);
	out->tmin = ray->tmin;
	out->tmax = ray->tmax;
	out->mask = ray->mask;
	out->ignore_flags = ray->ignore_flags;
}

void RT_TraceClosest (const rt_ray_t *ray, rt_hit_t *hit)
{
	int		stack[128], sp = 0;
	float	inv[3], tn;

	hit->inst = -1;
	hit->prim = -1;
	hit->t = ray->tmax;
	if (!rt_scene.numtlas)
		return;
	make_inv (ray->d, inv);
	if (!slab_test (rt_scene.tlas[0].bmin, rt_scene.tlas[0].bmax, ray->o, inv, ray->tmin, hit->t, &tn))
		return;
	stack[sp++] = 0;
	while (sp)
	{
		const rt_tlas_node_t *n = &rt_scene.tlas[stack[--sp]];
		if (n->left < 0)
		{
			int i;
			for (i=0 ; i<n->count ; i++)
			{
				int ii = rt_scene.tlas_order[n->right + i];
				const rt_instance_t *in = &rt_scene.insts[ii];
				rt_ray_t oray;
				if (!(in->mask & ray->mask))
					continue;
				if (!slab_test (in->bmin, in->bmax, ray->o, inv, ray->tmin, hit->t, &tn))
					continue;
				object_ray (in, ray, &oray);
				oray.tmax = hit->t;
				rt_kern->intersect_mesh (rt_scene.meshes[in->mesh], &oray, hit, ii);
			}
		}
		else
		{
			const rt_tlas_node_t *l = &rt_scene.tlas[n->left], *r = &rt_scene.tlas[n->right];
			float tl, tr;
			int hl = slab_test (l->bmin, l->bmax, ray->o, inv, ray->tmin, hit->t, &tl);
			int hr = slab_test (r->bmin, r->bmax, ray->o, inv, ray->tmin, hit->t, &tr);
			if (hl && hr)
			{
				if (tl < tr) { stack[sp++] = n->right; stack[sp++] = n->left; }
				else { stack[sp++] = n->left; stack[sp++] = n->right; }
			}
			else if (hl) stack[sp++] = n->left;
			else if (hr) stack[sp++] = n->right;
			if (sp > 124) sp = 124;
		}
	}
	if (hit->inst >= 0)
		hit->mesh = rt_scene.insts[hit->inst].mesh;
}

// whether something of the ray's mask is in the way; blocker (when not NULL): the instance whose
// geometry was found in the way (the first one found, not the nearest)
static int trace_occluded (const rt_ray_t *ray, int *blocker)
{
	int		stack[128], sp = 0;
	float	inv[3], tn;

	if (!rt_scene.numtlas)
		return 0;
	make_inv (ray->d, inv);
	if (!slab_test (rt_scene.tlas[0].bmin, rt_scene.tlas[0].bmax, ray->o, inv, ray->tmin, ray->tmax, &tn))
		return 0;
	stack[sp++] = 0;
	while (sp)
	{
		const rt_tlas_node_t *n = &rt_scene.tlas[stack[--sp]];
		if (n->left < 0)
		{
			int i;
			for (i=0 ; i<n->count ; i++)
			{
				int ii = rt_scene.tlas_order[n->right + i];
				const rt_instance_t *in = &rt_scene.insts[ii];
				rt_ray_t oray;
				if (!(in->mask & ray->mask))
					continue;
				if (!slab_test (in->bmin, in->bmax, ray->o, inv, ray->tmin, ray->tmax, &tn))
					continue;
				object_ray (in, ray, &oray);
				if (rt_kern->occluded_mesh (rt_scene.meshes[in->mesh], &oray))
				{
					if (blocker)
						*blocker = ii;
					return 1;
				}
			}
		}
		else
		{
			const rt_tlas_node_t *l = &rt_scene.tlas[n->left], *r = &rt_scene.tlas[n->right];
			float tl, tr;
			if (slab_test (l->bmin, l->bmax, ray->o, inv, ray->tmin, ray->tmax, &tl)) stack[sp++] = n->left;
			if (slab_test (r->bmin, r->bmax, ray->o, inv, ray->tmin, ray->tmax, &tr)) stack[sp++] = n->right;
			if (sp > 124) sp = 124;
		}
	}
	return 0;
}

int RT_TraceOccluded (const rt_ray_t *ray)
{
	return trace_occluded (ray, NULL);
}

//============================================================================
// shading data at a hit
//============================================================================
typedef struct
{
	float		pos[3];
	float		n[3];			// shading normal, facing the ray
	float		gn[3];			// geometric normal, facing the ray
	float		albedo[3];
	float		emissive[3];
	const rt_material_t *mat;
	int			flags;
	int			surf;			// world surface or -1
	int			inst;
	int			lightlist;
	float		uv[2];
	int			backface;
} shade_t;

static void shade_point (const rt_ray_t *ray, const rt_hit_t *hit, shade_t *sh)
{
	const rt_instance_t *in = &rt_scene.insts[hit->inst];
	const rt_mesh_t *mesh = rt_scene.meshes[in->mesh];
	const rt_tri_t *t = &mesh->tris[hit->prim];
	const rt_vertex_t *v0 = &mesh->verts[t->v[0]], *v1 = &mesh->verts[t->v[1]], *v2 = &mesh->verts[t->v[2]];
	float	w = 1.0f - hit->u - hit->v, u = hit->u, v = hit->v;
	float	opos[3], on[3], e1[3], e2[3], gn[3];
	int		mat, alpha, k;

	for (k=0 ; k<3 ; k++)
	{
		opos[k] = v0->pos[k]*w + v1->pos[k]*u + v2->pos[k]*v;
		e1[k] = v1->pos[k] - v0->pos[k];
		e2[k] = v2->pos[k] - v0->pos[k];
	}
	RT_TransformPoint (in->xform, opos, sh->pos);
	RT_Cross (e1, e2, gn);
	RT_TransformDir (in->xform, gn, sh->gn);
	RT_Normalize (sh->gn);
	if (t->flags & RT_TF_ALIAS)
	{
		for (k=0 ; k<3 ; k++)
			on[k] = v0->nrm[k]*w + v1->nrm[k]*u + v2->nrm[k]*v;
		RT_TransformDir (in->xform, on, sh->n);
		RT_Normalize (sh->n);
		// keep shading normal on the geometric side
		if (RT_Dot (sh->n, sh->gn) < 0)
		{
			sh->n[0] = -sh->n[0]; sh->n[1] = -sh->n[1]; sh->n[2] = -sh->n[2];
		}
	}
	else
	{
		sh->n[0] = sh->gn[0]; sh->n[1] = sh->gn[1]; sh->n[2] = sh->gn[2];
	}
	sh->backface = 0;
	if (RT_Dot (sh->gn, ray->d) > 0)
	{
		sh->backface = 1;
		for (k=0 ; k<3 ; k++) { sh->gn[k] = -sh->gn[k]; sh->n[k] = -sh->n[k]; }
	}
	sh->uv[0] = v0->uv[0]*w + v1->uv[0]*u + v2->uv[0]*v;
	sh->uv[1] = v0->uv[1]*w + v1->uv[1]*u + v2->uv[1]*v;

	mat = t->mat;
	if (t->flags & RT_TF_ALIAS)
		mat = in->skin >= 0 ? in->skin : mat;
	else if (!(t->flags & RT_TF_SPRITE))
		mat = RT_MaterialAnimated (mat, in->flags & 1, cl.time);
	sh->mat = &rt_scene.mats[mat];
	RT_SampleMaterial (sh->mat, sh->uv[0], sh->uv[1], sh->albedo, sh->emissive, &alpha);
	sh->flags = t->flags;
	sh->surf = (t->surf == 0xffffffffu) ? -1 : (int)t->surf;
	sh->inst = hit->inst;
	// dynamic instances carry their own list; world triangles use the per-surface lists
	sh->lightlist = (in->lightlist >= 0) ? in->lightlist : ((sh->surf >= 0) ? rt_scene.surfs[sh->surf].lightlist : -1);
}

//============================================================================
// lightmap (baked indirect for the ray tracing mode)
//============================================================================
static int sample_lightmap_surf (int surfidx, const float *pos, float *out)
{
	const rt_surf_t *s = &rt_scene.surfs[surfidx];
	float	ls, lt, fs, ft, fx, fy;
	int		smax, tmax, x0, y0, x1, y1, i, size;
	const byte *gray = rt_scene.lightdata, *rgb = rt_scene.lightdata_rgb;

	out[0] = out[1] = out[2] = 0;
	if (s->lightofs < 0 || !gray)
		return 0;
	ls = RT_Dot (pos, s->vecs[0]) + s->vecs[0][3] - s->texturemins[0];
	lt = RT_Dot (pos, s->vecs[1]) + s->vecs[1][3] - s->texturemins[1];
	smax = (s->extents[0] >> 4) + 1;
	tmax = (s->extents[1] >> 4) + 1;
	fs = RT_Clamp (ls / 16.0f, 0, (float)(smax - 1));
	ft = RT_Clamp (lt / 16.0f, 0, (float)(tmax - 1));
	x0 = (int)fs; y0 = (int)ft;
	x1 = x0 + 1 < smax ? x0 + 1 : x0;
	y1 = y0 + 1 < tmax ? y0 + 1 : y0;
	fx = fs - x0; fy = ft - y0;
	size = smax * tmax;
	for (i=0 ; i<4 && s->styles[i] != 255 ; i++)
	{
		float scale = rt_scene.lightstyle[s->styles[i]] / 128.0f;
		int base = s->lightofs + i * size;
		if (rgb)
		{
			const byte *p00 = rgb + (base + y0*smax + x0) * 3, *p10 = rgb + (base + y0*smax + x1) * 3;
			const byte *p01 = rgb + (base + y1*smax + x0) * 3, *p11 = rgb + (base + y1*smax + x1) * 3;
			int k;
			for (k=0 ; k<3 ; k++)
				out[k] += scale * ((p00[k]*(1-fx) + p10[k]*fx)*(1-fy) + (p01[k]*(1-fx) + p11[k]*fx)*fy);
		}
		else
		{
			float v = ((gray[base + y0*smax + x0]*(1-fx) + gray[base + y0*smax + x1]*fx)*(1-fy)
				+ (gray[base + y1*smax + x0]*(1-fx) + gray[base + y1*smax + x1]*fx)*fy) * scale;
			out[0] += v; out[1] += v; out[2] += v;
		}
	}
	return 1;
}

// lightmap below a point (for models), like R_LightPoint
static int sample_lightmap_below (const float *pos, float *out)
{
	rt_ray_t	ray;
	rt_hit_t	hit;
	out[0] = out[1] = out[2] = 0;
	ray.o[0] = pos[0]; ray.o[1] = pos[1]; ray.o[2] = pos[2];
	ray.d[0] = 0; ray.d[1] = 0; ray.d[2] = -1;
	ray.tmin = 0; ray.tmax = 512;
	ray.mask = RT_MASK_WORLD | RT_MASK_BMODEL;
	ray.ignore_flags = RT_TF_SKY | RT_TF_LIQUID;
	RT_TraceClosest (&ray, &hit);
	if (hit.inst < 0)
		return 0;
	{
		const rt_mesh_t *mesh = rt_scene.meshes[hit.mesh];
		const rt_tri_t *t = &mesh->tris[hit.prim];
		float p[3];
		if (t->surf == 0xffffffffu)
			return 0;
		p[0] = pos[0]; p[1] = pos[1]; p[2] = pos[2] - hit.t;
		return sample_lightmap_surf ((int)t->surf, p, out);
	}
}

//============================================================================
// lights
//============================================================================
static void random_in_cone (rt_rng_t *rng, const float *axis, float cos_max, float *out)
{
	float	r1 = RT_RandF (rng), r2 = RT_RandF (rng);
	float	cz = 1.0f - r1 * (1.0f - cos_max);
	float	sz = sqrtf (1.0f - cz*cz), phi = 2 * RT_PI * r2;
	float	t[3], b[3];
	// orthonormal basis
	if (fabsf (axis[0]) > 0.9f) { t[0] = 0; t[1] = 1; t[2] = 0; } else { t[0] = 1; t[1] = 0; t[2] = 0; }
	RT_Cross (axis, t, b); RT_Normalize (b);
	RT_Cross (b, axis, t);
	out[0] = t[0]*sz*cosf (phi) + b[0]*sz*sinf (phi) + axis[0]*cz;
	out[1] = t[1]*sz*cosf (phi) + b[1]*sz*sinf (phi) + axis[1]*cz;
	out[2] = t[2]*sz*cosf (phi) + b[2]*sz*sinf (phi) + axis[2]*cz;
}

static void cosine_sample (rt_rng_t *rng, const float *n, float *out)
{
	float	r1 = RT_RandF (rng), r2 = RT_RandF (rng);
	float	r = sqrtf (r1), phi = 2 * RT_PI * r2;
	float	x = r * cosf (phi), y = r * sinf (phi), z = sqrtf (1.0f - r1 > 0 ? 1.0f - r1 : 0);
	float	t[3], b[3];
	if (fabsf (n[0]) > 0.9f) { t[0] = 0; t[1] = 1; t[2] = 0; } else { t[0] = 1; t[1] = 0; t[2] = 0; }
	RT_Cross (n, t, b); RT_Normalize (b);
	RT_Cross (b, n, t);
	out[0] = t[0]*x + b[0]*y + n[0]*z;
	out[1] = t[1]*x + b[1]*y + n[1]*z;
	out[2] = t[2]*x + b[2]*y + n[2]*z;
}

static void reflect_dir (const float *d, const float *n, float *out)
{
	float k = 2.0f * RT_Dot (d, n);
	out[0] = d[0] - k*n[0]; out[1] = d[1] - k*n[1]; out[2] = d[2] - k*n[2];
}

static float fresnel_schlick (float cosi, float f0)
{
	float x = 1.0f - cosi;
	if (x < 0) x = 0;
	return f0 + (1.0f - f0) * x*x*x*x*x;
}

// 0 = visible, 1 = blocked by static world geometry, 2 = blocked only by a dynamic object
#define SHADOW_VISIBLE	0
#define SHADOW_STATIC	1
#define SHADOW_DYNAMIC	2

// path tracing never separates static from dynamic occluders (Ls is unused
// there), so a blocked ray costs one trace instead of two; in ray tracing a ray the world
// was found to block is static at once (the second trace would find the world too): only
// a ray something else blocked is traced again for the world
static int shadow_ray (const shade_t *sh, const float *dir, float dist, int pathtrace)
{
	rt_ray_t	ray;
	int			blocker = -1;
	ray.o[0] = sh->pos[0] + sh->gn[0]*RAY_EPS;
	ray.o[1] = sh->pos[1] + sh->gn[1]*RAY_EPS;
	ray.o[2] = sh->pos[2] + sh->gn[2]*RAY_EPS;
	ray.d[0] = dir[0]; ray.d[1] = dir[1]; ray.d[2] = dir[2];
	ray.tmin = 0;
	ray.tmax = dist - RAY_EPS;
	ray.mask = RT_MASK_SHADOW;
	ray.ignore_flags = RT_TF_NOSHADOW;
	if (!trace_occluded (&ray, &blocker))
		return SHADOW_VISIBLE;
	if (pathtrace)
		return SHADOW_DYNAMIC;
	if (blocker >= 0 && (rt_scene.insts[blocker].mask & RT_MASK_WORLD))
		return SHADOW_STATIC;
	ray.mask = RT_MASK_WORLD;
	return RT_TraceOccluded (&ray) ? SHADOW_STATIC : SHADOW_DYNAMIC;
}

/*
=================
eval_light

Unshadowed contribution of a light at a shading point ("irradiance" in the
engine's units where 1.0 = lightmap value 128).  Returns 0 if none.
=================
*/
static int eval_light (const rt_light_t *l, const shade_t *sh, rt_rng_t *rng, int stochastic, float *rad, float *dir, float *dist)
{
	float	d[3], len, cosr, f, k;

	if (l->type == RT_LIGHT_TRI || l->type == RT_LIGHT_FLAME)
	{
		const rt_instance_t *inst = l->type == RT_LIGHT_FLAME ? &rt_scene.insts[l->tri] : NULL;
		const rt_mesh_t *mesh = rt_scene.meshes[inst ? inst->mesh : rt_scene.world_mesh];
		int ti = inst ? (int)(RT_RandF (rng) * mesh->numtris) : l->tri;
		const rt_tri_t *t = &mesh->tris[ti < mesh->numtris ? ti : mesh->numtris-1];
		const rt_vertex_t *v0 = &mesh->verts[t->v[0]], *v1 = &mesh->verts[t->v[1]], *v2 = &mesh->verts[t->v[2]];
		float b0, b1, b2, p[3], cosl, em[3], alb[3], s, tt;
		float p0[3], p1[3], p2[3], normal[3], area = l->area;
		int alpha, j;
		if (inst)
		{
			float e1[3], e2[3];
			RT_TransformPoint (inst->xform, v0->pos, p0);
			RT_TransformPoint (inst->xform, v1->pos, p1);
			RT_TransformPoint (inst->xform, v2->pos, p2);
			for (j=0 ; j<3 ; j++) { e1[j] = p1[j]-p0[j]; e2[j] = p2[j]-p0[j]; }
			RT_Cross (e1, e2, normal);
			// Uniform triangle choice followed by uniform area sampling:
			// inverse PDF = triangle count * current world-space triangle area.
			area = 0.5f * RT_Normalize (normal) * mesh->numtris;
			if (area < 1e-6f) return 0;
		}
		else
			for (j=0 ; j<3 ; j++) { p0[j] = v0->pos[j]; p1[j] = v1->pos[j]; p2[j] = v2->pos[j]; normal[j] = l->dir[j]; }
		if (stochastic)
		{
			float r1 = RT_RandF (rng), r2 = RT_RandF (rng), su = sqrtf (r1);
			b0 = 1.0f - su; b1 = r2 * su; b2 = 1.0f - b0 - b1;
		}
		else b0 = b1 = b2 = 1.0f/3;
		for (j=0 ; j<3 ; j++) { p[j] = p0[j]*b0 + p1[j]*b1 + p2[j]*b2; d[j] = p[j] - sh->pos[j]; }
		len = RT_Normalize (d);
		if (len < 1.0f) return 0;
		cosr = RT_Dot (sh->n, d);
		if (cosr <= 0) return 0;
		cosl = -RT_Dot (normal, d);
		// Fire radiates from both sides, unlike an opaque emissive wall.
		if (inst) cosl = fabsf (cosl);
		if (cosl <= 0) return 0;
		s = v0->uv[0]*b0 + v1->uv[0]*b1 + v2->uv[0]*b2;
		tt = v0->uv[1]*b0 + v1->uv[1]*b1 + v2->uv[1]*b2;
		RT_SampleMaterial (&rt_scene.mats[inst ? inst->skin : t->mat], s, tt, alb, em, &alpha);
		k = area * cosr * cosl / (RT_PI * len * len);
		if (inst && l->style) k *= rt_scene.lightstyle[l->style];
		rad[0] = em[0] * k; rad[1] = em[1] * k; rad[2] = em[2] * k;
		dir[0] = d[0]; dir[1] = d[1]; dir[2] = d[2];
		*dist = len;
		return (rad[0] + rad[1] + rad[2]) > 0;
	}

	d[0] = l->origin[0] - sh->pos[0]; d[1] = l->origin[1] - sh->pos[1]; d[2] = l->origin[2] - sh->pos[2];
	if (stochastic && l->size > 0 && rt_softshadows.value > 0)
	{
		// jitter inside the emitter sphere
		float j[3];
		j[0] = RT_RandF (rng)*2-1; j[1] = RT_RandF (rng)*2-1; j[2] = RT_RandF (rng)*2-1;
		d[0] += j[0]*l->size; d[1] += j[1]*l->size; d[2] += j[2]*l->size;
	}
	len = RT_Normalize (d);
	if (len < 0.5f) len = 0.5f;
	if (len >= l->radius && l->falloff != RT_FALLOFF_INFINITE)
		return 0;
	cosr = RT_Dot (sh->n, d);
	if (cosr <= 0) return 0;
	f = RT_LightFalloff (l, len);
	if (f <= 0) return 0;
	if (l->style)
		f *= rt_scene.lightstyle[l->style];
	if (l->type == RT_LIGHT_SPOT)
	{
		float cd = -RT_Dot (l->dir, d), spot;
		if (cd < l->cos_outer) return 0;
		if (l->cos_inner > l->cos_outer)
		{
			spot = (cd - l->cos_outer) / (l->cos_inner - l->cos_outer);
			if (spot > 1) spot = 1;
			spot = spot * spot * (3 - 2*spot);
		}
		else
			spot = 1;
		f *= spot;
	}
	k = f / 128.0f * rt_lightscale.value * cosr;
	rad[0] = l->color[0] * k; rad[1] = l->color[1] * k; rad[2] = l->color[2] * k;
	dir[0] = d[0]; dir[1] = d[1]; dir[2] = d[2];
	*dist = len;
	return 1;
}

static int eval_sun (const shade_t *sh, rt_rng_t *rng, int stochastic, float *rad, float *dir)
{
	const rt_sun_t *sun = &rt_scene.sun;
	float	cosr, k;
	if (!sun->present || rt_sun.value <= 0)
		return 0;
	if (stochastic && rt_softshadows.value > 0)
	{
		float ang = sun->deviance > 0.25f ? sun->deviance : 0.25f;
		random_in_cone (rng, sun->dir, cosf (ang * RT_PI / 180.0f), dir);
	}
	else
	{
		dir[0] = sun->dir[0]; dir[1] = sun->dir[1]; dir[2] = sun->dir[2];
	}
	cosr = RT_Dot (sh->n, dir);
	if (cosr <= 0)
		return 0;
	k = sun->intensity / 128.0f * rt_sun.value * cosr;
	rad[0] = sun->color[0] * k; rad[1] = sun->color[1] * k; rad[2] = sun->color[2] * k;
	return 1;
}

/*
=================
direct_lighting

pathtrace: resampled importance sampling over the light list (one shadow ray)
otherwise: every light, shadow rays for the strongest rt_shadowlights.
Ls receives the direct light with static shadows only (what the map compiler
baked), used to separate the indirect part of the lightmaps.
=================
*/
#define MAX_KEEP	16

static void direct_lighting (const shade_t *sh, rt_rng_t *rng, int pathtrace, float *L, float *Ls)
{
	float	*Lu = Ls;
	const int	*list = (sh->lightlist >= 0) ? &rt_scene.lightlist_data[sh->lightlist] : NULL;
	int			n = list ? list[0] : 0;
	const int	*ids = list ? list + 1 : NULL;
	int			ndl = rt_scene.numlights - rt_scene.dlight_list;
	int			total = n + ndl, i;
	float		rad[3], dir[3], dist;

	L[0] = L[1] = L[2] = 0;
	Lu[0] = Lu[1] = Lu[2] = 0;

	// sun
	if (eval_sun (sh, rng, pathtrace || rt_softshadows.value > 0, rad, dir))
	{
		int vis = shadow_ray (sh, dir, 1e6f, pathtrace);
		if (vis != SHADOW_STATIC)
		{
			Lu[0] += rad[0]; Lu[1] += rad[1]; Lu[2] += rad[2];
		}
		if (vis == SHADOW_VISIBLE)
		{
			L[0] += rad[0]; L[1] += rad[1]; L[2] += rad[2];
		}
	}
	if (total == 0)
		return;

	if (pathtrace)
	{
		int		M = (int)rt_maxlights.value, chosen = -1;
		float	wsum = 0, cw = 0, crad[3] = {0,0,0}, cdir[3] = {0,0,0}, cdist = 0;
		if (M < 1) M = 1;
		if (M > total) M = total;
		for (i=0 ; i<M ; i++)
		{
			int idx = (int)(RT_RandF (rng) * total);
			const rt_light_t *l;
			float w;
			if (idx >= total) idx = total - 1;
			l = &rt_scene.lights[idx < n ? ids[idx] : rt_scene.dlight_list + (idx - n)];
			if (!eval_light (l, sh, rng, 1, rad, dir, &dist))
				continue;
			w = RT_Luminance (rad);
			wsum += w;
			if (RT_RandF (rng) * wsum < w)
			{
				chosen = idx; cw = w;
				crad[0] = rad[0]; crad[1] = rad[1]; crad[2] = rad[2];
				cdir[0] = dir[0]; cdir[1] = dir[1]; cdir[2] = dir[2];
				cdist = dist;
			}
		}
		if (chosen >= 0 && cw > 0)
		{
			float k = (float)total * wsum / ((float)M * cw);
			if (shadow_ray (sh, cdir, cdist, 1) == SHADOW_VISIBLE)
			{
				L[0] += crad[0] * k; L[1] += crad[1] * k; L[2] += crad[2] * k;
			}
		}
		return;
	}

	{
		struct { float rad[3], dir[3], dist, lum; int dynamic; } keep[MAX_KEEP];
		int		nkeep = 0, K = (int)rt_shadowlights.value, j;
		int		stochastic = rt_softshadows.value > 0;
		if (K > MAX_KEEP) K = MAX_KEEP;
		for (i=0 ; i<total ; i++)
		{
			const rt_light_t *l = &rt_scene.lights[i < n ? ids[i] : rt_scene.dlight_list + (i - n)];
			float lum;
			int dynamic = l->type == RT_LIGHT_DLIGHT;
			if (!eval_light (l, sh, rng, stochastic, rad, dir, &dist))
				continue;
			lum = RT_Luminance (rad);
			if (K <= 0)
			{
				// unshadowed (dynamic lights are not part of the lightmaps)
				L[0] += rad[0]; L[1] += rad[1]; L[2] += rad[2];
				if (!dynamic) { Lu[0] += rad[0]; Lu[1] += rad[1]; Lu[2] += rad[2]; }
				continue;
			}
			if (nkeep < K)
			{
				for (j=nkeep ; j>0 && keep[j-1].lum < lum ; j--)
					keep[j] = keep[j-1];
				keep[j].rad[0] = rad[0]; keep[j].rad[1] = rad[1]; keep[j].rad[2] = rad[2];
				keep[j].dir[0] = dir[0]; keep[j].dir[1] = dir[1]; keep[j].dir[2] = dir[2];
				keep[j].dist = dist; keep[j].lum = lum; keep[j].dynamic = dynamic;
				nkeep++;
			}
			else if (lum > keep[nkeep-1].lum)
			{
				// the weakest kept light becomes unshadowed
				L[0] += keep[nkeep-1].rad[0]; L[1] += keep[nkeep-1].rad[1]; L[2] += keep[nkeep-1].rad[2];
				if (!keep[nkeep-1].dynamic) { Lu[0] += keep[nkeep-1].rad[0]; Lu[1] += keep[nkeep-1].rad[1]; Lu[2] += keep[nkeep-1].rad[2]; }
				for (j=nkeep-1 ; j>0 && keep[j-1].lum < lum ; j--)
					keep[j] = keep[j-1];
				keep[j].rad[0] = rad[0]; keep[j].rad[1] = rad[1]; keep[j].rad[2] = rad[2];
				keep[j].dir[0] = dir[0]; keep[j].dir[1] = dir[1]; keep[j].dir[2] = dir[2];
				keep[j].dist = dist; keep[j].lum = lum; keep[j].dynamic = dynamic;
			}
			else
			{
				L[0] += rad[0]; L[1] += rad[1]; L[2] += rad[2];
				if (!dynamic) { Lu[0] += rad[0]; Lu[1] += rad[1]; Lu[2] += rad[2]; }
			}
		}
		for (j=0 ; j<nkeep ; j++)
		{
			int vis = shadow_ray (sh, keep[j].dir, keep[j].dist, 0);
			if (vis != SHADOW_STATIC && !keep[j].dynamic)
			{
				Lu[0] += keep[j].rad[0]; Lu[1] += keep[j].rad[1]; Lu[2] += keep[j].rad[2];
			}
			if (vis == SHADOW_VISIBLE)
			{
				L[0] += keep[j].rad[0]; L[1] += keep[j].rad[1]; L[2] += keep[j].rad[2];
			}
		}
	}
}

//============================================================================
// per-pixel integrators
//============================================================================
typedef struct
{
	float	color[3];		// demodulated lighting
	float	albedo[3];
	float	emissive[3];	// not denoised
	float	normal[3];
	float	wpos[3];
	float	depth;
	int		objid;
} rt_pixel_t;

static void camera_ray (float px, float py, rt_ray_t *ray)
{
	const rt_camera_t *c = &rt_scene.cam;
	float	sx = (px / c->w) * 2.0f - 1.0f;
	float	sy = 1.0f - (py / c->h) * 2.0f;
	int		k;
	for (k=0 ; k<3 ; k++)
	{
		ray->o[k] = c->org[k];
		ray->d[k] = c->forward[k] + c->right[k] * sx * c->tanx + c->up[k] * sy * c->tany;
	}
	RT_Normalize (ray->d);
	ray->tmin = 0;
	ray->tmax = 1e30f;
	ray->mask = RT_MASK_ALL;
	ray->ignore_flags = 0;
}

static void write_primary (rt_pixel_t *px, const shade_t *sh, const rt_hit_t *hit, const rt_ray_t *ray)
{
	float	v[3];
	px->albedo[0] = sh->albedo[0]; px->albedo[1] = sh->albedo[1]; px->albedo[2] = sh->albedo[2];
	px->emissive[0] = sh->emissive[0]; px->emissive[1] = sh->emissive[1]; px->emissive[2] = sh->emissive[2];
	px->normal[0] = sh->n[0]; px->normal[1] = sh->n[1]; px->normal[2] = sh->n[2];
	px->wpos[0] = sh->pos[0]; px->wpos[1] = sh->pos[1]; px->wpos[2] = sh->pos[2];
	v[0] = sh->pos[0] - rt_scene.cam.org[0]; v[1] = sh->pos[1] - rt_scene.cam.org[1]; v[2] = sh->pos[2] - rt_scene.cam.org[2];
	px->depth = RT_Dot (v, rt_scene.cam.forward);
	if (px->depth < 1e-3f) px->depth = 1e-3f;
	px->objid = rt_scene.insts[hit->inst].entity + 1;
}

static void write_sky (rt_pixel_t *px, const float *dir)
{
	float	sky[3];
	RT_SampleSky (dir, sky);
	px->color[0] = px->color[1] = px->color[2] = 0;
	px->albedo[0] = px->albedo[1] = px->albedo[2] = 0;
	px->emissive[0] = sky[0]; px->emissive[1] = sky[1]; px->emissive[2] = sky[2];
	px->normal[0] = px->normal[1] = 0; px->normal[2] = 1;
	px->wpos[0] = px->wpos[1] = px->wpos[2] = 0;
	px->depth = 0;
	px->objid = 0;
}

// fog is applied after denoising (see compose_row); Quake's exp2 fog with the
// density scaled like the GL engines do (density / 64)
static float fog_factor (float dist)
{
	float	dens = rt_scene.fog[0];
	float	d, f;
	if (dens <= 0)
		return 1.0f;
	d = dens * (1.0f / 64.0f) * dist;
	f = expf (-d * d);
	if (f > 1) f = 1;
	if (f < 0) f = 0;
	return f;
}

//============================================================================
// translucent layer: particles and sprites
//
// Primary rays ignore the billboard instance.  Afterwards every billboard in
// front of the opaque hit is collected (closest hit, advancing tmin) and
// composited order independent: emission is added, coverage attenuates what
// lies behind, non emissive particles (smoke, blood, dust) are lit once per
// pixel with a cheap estimate at their mean position.  The result goes into
// the emissive channel, which the denoiser leaves alone.
//============================================================================
#define MAX_TRANSLUCENT	48

// light arriving at a point in space (for particles): lightmap below, dynamic
// lights, sun with one shadow ray, ambient
static void particle_light (const float *pos, float *L)
{
	float	lm[3], c[3], up[3] = {0, 0, 1};
	int		i, k;

	for (k=0 ; k<3 ; k++)
		L[k] = rt_scene.ambient[k];
	if (sample_lightmap_below (pos, lm))
	{
		for (k=0 ; k<3 ; k++) L[k] += lm[k];
	}
	else
	{
		RT_SkyLightRadiance (up, c);
		for (k=0 ; k<3 ; k++) L[k] += c[k] * 0.5f;
	}
	for (i=rt_scene.dlight_list ; i<rt_scene.numlights ; i++)
	{
		const rt_light_t *l = &rt_scene.lights[i];
		float d[3], len, f;
		d[0] = l->origin[0] - pos[0]; d[1] = l->origin[1] - pos[1]; d[2] = l->origin[2] - pos[2];
		len = sqrtf (RT_Dot (d, d));
		if (len < 0.5f) len = 0.5f;
		if (len >= l->radius)
			continue;
		f = RT_LightFalloff (l, len) / 128.0f * rt_lightscale.value;
		for (k=0 ; k<3 ; k++) L[k] += l->color[k] * f;
	}
	if (rt_scene.sun.present && rt_sun.value > 0)
	{
		rt_ray_t ray;
		ray.o[0] = pos[0]; ray.o[1] = pos[1]; ray.o[2] = pos[2];
		ray.d[0] = rt_scene.sun.dir[0]; ray.d[1] = rt_scene.sun.dir[1]; ray.d[2] = rt_scene.sun.dir[2];
		ray.tmin = 0.5f; ray.tmax = 1e6f;
		ray.mask = RT_MASK_SHADOW;
		ray.ignore_flags = RT_TF_NOSHADOW;
		if (!RT_TraceOccluded (&ray))
		{
			float kk = rt_scene.sun.intensity / 128.0f * rt_sun.value * 0.5f;
			for (k=0 ; k<3 ; k++) L[k] += rt_scene.sun.color[k] * kk;
		}
	}
}

// contribution of one billboard hit; returns 0 if the hit is outside the
// particle disc / in a sprite hole.  emis is ready to add, alb is the albedo
// of the non emissive part (weight cov * (1 - emit)).
static int billboard_sample (const rt_hit_t *hit, float *emis, float *alb, float *cov, float *emit)
{
	const rt_instance_t *in = &rt_scene.insts[hit->inst];
	const rt_mesh_t *mesh = rt_scene.meshes[in->mesh];
	const rt_tri_t *t = &mesh->tris[hit->prim];
	const rt_vertex_t *v0 = &mesh->verts[t->v[0]], *v1 = &mesh->verts[t->v[1]], *v2 = &mesh->verts[t->v[2]];
	float	w = 1.0f - hit->u - hit->v, u = hit->u, v = hit->v;
	float	uv[2], shape, glow;
	uint32_t p = t->surf;
	int		k;

	if (!(p & RT_BB_MARK))
		return 0;
	uv[0] = v0->uv[0]*w + v1->uv[0]*u + v2->uv[0]*v;
	uv[1] = v0->uv[1]*w + v1->uv[1]*u + v2->uv[1]*v;
	*cov = RT_BB_ALPHA (p) / 255.0f;
	*emit = RT_BB_EMIT (p) / 255.0f;
	glow = RT_BB_GLOW (p) / 16.0f;
	if (RT_BB_KIND (p) == RT_BB_SPRITE)
	{
		float	albedo[3], emissive[3];
		int		opaque;
		RT_SampleMaterial (&rt_scene.mats[t->mat], uv[0], uv[1], albedo, emissive, &opaque);
		if (!opaque)
			return 0;
		shape = 1.0f;
		for (k=0 ; k<3 ; k++) { emis[k] = emissive[k] * glow; alb[k] = albedo[k]; }
	}
	else
	{
		// soft round particle: the quad carries its color in the vertex normals
		float x = uv[0]*2 - 1, y = uv[1]*2 - 1, r2 = x*x + y*y;
		if (r2 >= 1.0f)
			return 0;
		shape = (1.0f - r2) * (1.0f - r2);
		for (k=0 ; k<3 ; k++) { emis[k] = v0->nrm[k] * glow * rt_emissive.value; alb[k] = v0->nrm[k]; }
	}
	for (k=0 ; k<3 ; k++)
		emis[k] *= shape * (*emit);
	*cov *= shape;
	return 1;
}

static void apply_translucent (const rt_ray_t *cam, float tmax, rt_pixel_t *px)
{
	rt_ray_t	ray = *cam;
	rt_hit_t	hit;
	float		T = 1.0f, sumE[3] = {0,0,0}, sumE0[3] = {0,0,0}, sumA[3] = {0,0,0}, posw[3] = {0,0,0}, asum = 0, lit[3] = {0,0,0};
	int			iter, k, hits = 0;

	ray.mask = RT_MASK_PARTICLES | RT_MASK_SPRITE;
	ray.ignore_flags = 0;
	ray.tmin = 0;
	ray.tmax = tmax;
	for (iter=0 ; iter<MAX_TRANSLUCENT ; iter++)
	{
		float	e[3], a[3], cov, emit;
		RT_TraceClosest (&ray, &hit);
		if (hit.inst < 0)
			break;
		COUNT_RAY ();
		if (billboard_sample (&hit, e, a, &cov, &emit))
		{
			float wl = cov * (1.0f - emit);
			for (k=0 ; k<3 ; k++)
			{
				// covering layers: emission weighted by coverage, normalized below so
				// that a stack never exceeds one fully covering layer (exact for equal
				// layers in any order); pure additive sprites (no coverage) just add
				if (cov > 0) sumE[k] += e[k] * cov; else sumE0[k] += e[k];
				sumA[k] += a[k] * wl;
				posw[k] += (ray.o[k] + ray.d[k] * hit.t) * cov;
			}
			T *= 1.0f - cov;
			asum += cov;
			hits++;
		}
		ray.tmin = hit.t + 0.01f;
		if (ray.tmin >= tmax)
			break;
	}
	if (!hits)
		return;
	if (asum > 1e-4f)
	{
		float	kn = (1.0f - T) / asum;
		for (k=0 ; k<3 ; k++) sumE[k] *= kn;
		if (sumA[0] > 0 || sumA[1] > 0 || sumA[2] > 0)
		{
			float	pos[3], Lp[3];
			for (k=0 ; k<3 ; k++) pos[k] = posw[k] / asum;
			particle_light (pos, Lp);
			for (k=0 ; k<3 ; k++) lit[k] = (sumA[k] * kn) * Lp[k];
		}
	}
	for (k=0 ; k<3 ; k++)
	{
		px->emissive[k] = px->emissive[k] * T + sumE[k] + sumE0[k] + lit[k];
		px->albedo[k] *= T;
	}
}

/*
=================
trace_pt

Unidirectional path tracing with next event estimation.
=================
*/
static void trace_pt_opaque (const rt_ray_t *cam, rt_rng_t *rng, rt_pixel_t *px, float *t_opaque)
{
	rt_ray_t	ray = *cam;
	rt_hit_t	hit;
	shade_t		sh;
	float		beta[3] = {1,1,1}, L[3] = {0,0,0}, Ld[3], Lu[3];
	int			depth = 0, bounces = (int)rt_bounces.value, specular = 1, transmissions = 0, first = 1;
	int			through = 0;		// the primary surface was a liquid/mirror: the pixel albedo is 1, later hits carry their own

	ray.mask = RT_MASK_ALL & ~(RT_MASK_PARTICLES | RT_MASK_SPRITE);
	*t_opaque = 1e30f;
	memset (px, 0, sizeof(*px));
	for (;;)
	{
		RT_TraceClosest (&ray, &hit);
		COUNT_RAY ();
		if (hit.inst < 0)
		{
			float sky[3];
			if (first)
			{
				write_sky (px, ray.d);
				return;
			}
			if (specular) RT_SampleSky (ray.d, sky); else RT_SkyLightRadiance (ray.d, sky);
			L[0] += beta[0]*sky[0]; L[1] += beta[1]*sky[1]; L[2] += beta[2]*sky[2];
			break;
		}
		shade_point (&ray, &hit, &sh);
		if (sh.flags & RT_TF_SKY)
		{
			float sky[3];
			if (first)
			{
				write_sky (px, ray.d);
				return;
			}
			if (specular) RT_SampleSky (ray.d, sky); else RT_SkyLightRadiance (ray.d, sky);
			L[0] += beta[0]*sky[0]; L[1] += beta[1]*sky[1]; L[2] += beta[2]*sky[2];
			break;
		}
		if (first)
		{
			write_primary (px, &sh, &hit, &ray);
			*t_opaque = hit.t;
			first = 0;
		}
		else if (specular)
		{
			L[0] += beta[0]*sh.emissive[0]; L[1] += beta[1]*sh.emissive[1]; L[2] += beta[2]*sh.emissive[2];
		}

		// liquids and mirrors: reflect or transmit
		if (((sh.flags & RT_TF_LIQUID) && !(sh.flags & RT_TF_LAVA)) || (sh.flags & RT_TF_MIRROR))
		{
			float cosi = -RT_Dot (ray.d, sh.n), F;
			float o[3], nd[3];
			if (cosi < 0) cosi = 0;
			F = (sh.flags & RT_TF_MIRROR) ? 1.0f : fresnel_schlick (cosi, 0.02f) + 0.1f;
			if (F > 1) F = 1;
			if (depth == 0)
			{
				// demodulation makes no sense for a specular surface: use white albedo
				px->albedo[0] = px->albedo[1] = px->albedo[2] = 1.0f;
				through = 1;
			}
			if (RT_RandF (rng) < F || transmissions >= 4)
			{
				reflect_dir (ray.d, sh.n, nd);
				if (RT_Dot (nd, sh.gn) < 0) reflect_dir (ray.d, sh.gn, nd);
				o[0] = sh.pos[0] + sh.gn[0]*RAY_EPS; o[1] = sh.pos[1] + sh.gn[1]*RAY_EPS; o[2] = sh.pos[2] + sh.gn[2]*RAY_EPS;
				if (sh.mat->roughness > 0.02f)
				{
					float jit[3];
					random_in_cone (rng, nd, cosf (sh.mat->roughness * 0.5f), jit);
					if (RT_Dot (jit, sh.gn) > 0) { nd[0] = jit[0]; nd[1] = jit[1]; nd[2] = jit[2]; }
				}
			}
			else
			{
				// continue through the surface, tinted by the liquid color
				float a = sh.mat->alpha;
				nd[0] = ray.d[0]; nd[1] = ray.d[1]; nd[2] = ray.d[2];
				o[0] = sh.pos[0] - sh.gn[0]*RAY_EPS; o[1] = sh.pos[1] - sh.gn[1]*RAY_EPS; o[2] = sh.pos[2] - sh.gn[2]*RAY_EPS;
				beta[0] *= (1-a) + a*sh.albedo[0]; beta[1] *= (1-a) + a*sh.albedo[1]; beta[2] *= (1-a) + a*sh.albedo[2];
				transmissions++;
			}
			ray.o[0] = o[0]; ray.o[1] = o[1]; ray.o[2] = o[2];
			ray.d[0] = nd[0]; ray.d[1] = nd[1]; ray.d[2] = nd[2];
			ray.tmin = 0; ray.tmax = 1e30f;
			ray.mask = RT_MASK_SHADOW;
			specular = 1;
			if (transmissions + depth > bounces + 4)
				break;
			continue;
		}

		// direct light at this vertex
		direct_lighting (&sh, rng, 1, Ld, Lu);
		if (depth == 0 && !through)
		{
			L[0] += Ld[0]; L[1] += Ld[1]; L[2] += Ld[2];
		}
		else
		{
			L[0] += beta[0]*sh.albedo[0]*Ld[0]; L[1] += beta[1]*sh.albedo[1]*Ld[1]; L[2] += beta[2]*sh.albedo[2]*Ld[2];
		}
		if (depth >= bounces)
			break;

		// next direction
		{
			float nd[3];
			int metal = sh.mat->metalness > 0.5f;
			if (metal)
			{
				reflect_dir (ray.d, sh.n, nd);
				if (sh.mat->roughness > 0.02f)
				{
					float jit[3];
					random_in_cone (rng, nd, cosf (sh.mat->roughness * sh.mat->roughness * 1.2f), jit);
					nd[0] = jit[0]; nd[1] = jit[1]; nd[2] = jit[2];
				}
				if (RT_Dot (nd, sh.gn) <= 0)
					cosine_sample (rng, sh.n, nd);
				specular = sh.mat->roughness < 0.25f;
			}
			else
			{
				cosine_sample (rng, sh.n, nd);
				specular = 0;
			}
			if (depth > 0 || through)
			{
				beta[0] *= sh.albedo[0]; beta[1] *= sh.albedo[1]; beta[2] *= sh.albedo[2];
			}
			ray.o[0] = sh.pos[0] + sh.gn[0]*RAY_EPS; ray.o[1] = sh.pos[1] + sh.gn[1]*RAY_EPS; ray.o[2] = sh.pos[2] + sh.gn[2]*RAY_EPS;
			ray.d[0] = nd[0]; ray.d[1] = nd[1]; ray.d[2] = nd[2];
			ray.tmin = 0; ray.tmax = 1e30f;
			ray.mask = RT_MASK_SHADOW;
			ray.ignore_flags = 0;
		}
		depth++;
		// russian roulette
		if (depth >= 2)
		{
			float p = beta[0] > beta[1] ? beta[0] : beta[1];
			if (beta[2] > p) p = beta[2];
			if (p > 0.95f) p = 0.95f;
			if (p < 0.1f) p = 0.1f;
			if (RT_RandF (rng) > p)
				break;
			beta[0] /= p; beta[1] /= p; beta[2] /= p;
		}
	}
	{
		// firefly clamp
		float lum = RT_Luminance (L), lmax = 12.0f;
		if (lum > lmax) { float k = lmax / lum; L[0] *= k; L[1] *= k; L[2] *= k; }
	}
	px->color[0] = L[0]; px->color[1] = L[1]; px->color[2] = L[2];
}

static void trace_pt (float px_x, float px_y, rt_rng_t *rng, rt_pixel_t *px)
{
	rt_ray_t	cam;
	float		t_opaque;
	camera_ray (px_x, px_y, &cam);
	trace_pt_opaque (&cam, rng, px, &t_opaque);
	apply_translucent (&cam, t_opaque, px);
}

/*
=================
trace_rt

Ray tracing mode: direct lighting with shadow rays, baked lightmap as indirect
light, Fresnel reflections and transmission on liquids.
=================
*/
static void shade_secondary (const rt_ray_t *ray, rt_rng_t *rng, float *out)
{
	rt_hit_t	hit;
	shade_t		sh;
	float		Ld[3], Lu[3], lm[3], ind[3];

	RT_TraceClosest (ray, &hit);
	COUNT_RAY ();
	if (hit.inst < 0)
	{
		RT_SampleSky (ray->d, out);
		return;
	}
	shade_point (ray, &hit, &sh);
	if (sh.flags & RT_TF_SKY)
	{
		RT_SampleSky (ray->d, out);
		return;
	}
	direct_lighting (&sh, rng, 0, Ld, Lu);
	ind[0] = ind[1] = ind[2] = 0;
	if (sh.surf >= 0 && sample_lightmap_surf (sh.surf, sh.pos, lm))
	{
		int k;
		for (k=0 ; k<3 ; k++)
		{
			ind[k] = (lm[k] - Lu[k]) * rt_lightmap_indirect.value;
			if (ind[k] < 0) ind[k] = 0;
		}
	}
	out[0] = sh.albedo[0] * (Ld[0] + ind[0]) + sh.emissive[0];
	out[1] = sh.albedo[1] * (Ld[1] + ind[1]) + sh.emissive[1];
	out[2] = sh.albedo[2] * (Ld[2] + ind[2]) + sh.emissive[2];
}

static void trace_rt_opaque (const rt_ray_t *cam, rt_rng_t *rng, rt_pixel_t *px, float *t_opaque, int center)
{
	rt_ray_t	ray = *cam;
	rt_hit_t	hit;
	shade_t		sh;
	float		Ld[3], Lu[3], lm[3], ind[3], skyl[3];
	int			k;

	ray.mask = RT_MASK_ALL & ~(RT_MASK_PARTICLES | RT_MASK_SPRITE);
	*t_opaque = 1e30f;
	memset (px, 0, sizeof(*px));
	RT_TraceClosest (&ray, &hit);
	COUNT_RAY ();
	if (hit.inst < 0)
	{
		write_sky (px, ray.d);
		return;
	}
	shade_point (&ray, &hit, &sh);
	if (sh.flags & RT_TF_SKY)
	{
		write_sky (px, ray.d);
		return;
	}
	*t_opaque = hit.t;
	write_primary (px, &sh, &hit, &ray);

	// debug visualizations
	if (rt_debug.value > 0)
	{
		int mode = (int)rt_debug.value;
		if (mode == 9 && center)
		{
			const rt_instance_t *in = &rt_scene.insts[hit.inst];
			const rt_mesh_t *mesh = rt_scene.meshes[in->mesh];
			const rt_tri_t *t = &mesh->tris[hit.prim];
			const rt_vertex_t *v0 = &mesh->verts[t->v[0]], *v1 = &mesh->verts[t->v[1]], *v2 = &mesh->verts[t->v[2]];
			Con_Printf ("PIX inst %i mesh %i prim %i t=%.1f uv=(%.2f %.2f) flags %x mat %i surf %i back %i\n", hit.inst, in->mesh, hit.prim, hit.t, hit.u, hit.v, t->flags, t->mat, t->surf, sh.backface);
			Con_Printf ("PIX v0 (%.1f %.1f %.1f) v1 (%.1f %.1f %.1f) v2 (%.1f %.1f %.1f)\n", v0->pos[0], v0->pos[1], v0->pos[2], v1->pos[0], v1->pos[1], v1->pos[2], v2->pos[0], v2->pos[1], v2->pos[2]);
			Con_Printf ("PIX pos (%.1f %.1f %.1f) n (%.3f %.3f %.3f) gn (%.3f %.3f %.3f) albedo (%.2f %.2f %.2f) lights %i\n", sh.pos[0], sh.pos[1], sh.pos[2], sh.n[0], sh.n[1], sh.n[2], sh.gn[0], sh.gn[1], sh.gn[2], sh.albedo[0], sh.albedo[1], sh.albedo[2], sh.lightlist >= 0 ? rt_scene.lightlist_data[sh.lightlist] : -1);
			if (sh.surf >= 0)
			{
				const rt_surf_t *rs = &rt_scene.surfs[sh.surf];
				Con_Printf ("PIX surf normal (%.3f %.3f %.3f) lightofs %i extents %i %i\n", rs->normal[0], rs->normal[1], rs->normal[2], rs->lightofs, rs->extents[0], rs->extents[1]);
			}
		}
		float c[3] = {0,0,0};
		if (mode == 1) { c[0] = sh.albedo[0]; c[1] = sh.albedo[1]; c[2] = sh.albedo[2]; }
		else if (mode == 2) { c[0] = sh.n[0]*0.5f+0.5f; c[1] = sh.n[1]*0.5f+0.5f; c[2] = sh.n[2]*0.5f+0.5f; }
		else if (mode == 3)
		{
			int n = sh.lightlist >= 0 ? rt_scene.lightlist_data[sh.lightlist] : -1;
			if (n < 0) { c[0] = 1; }					// red: no list
			else if (n == 0) { c[2] = 1; }				// blue: empty list
			else { c[1] = n / 32.0f; c[0] = n / 128.0f; }
		}
		else if (mode == 4) { if (sh.surf >= 0) sample_lightmap_surf (sh.surf, sh.pos, c); }
		else if (mode == 5) { direct_lighting (&sh, rng, 0, c, lm); }
		else if (mode == 6) { c[0] = c[1] = c[2] = px->depth / 2048.0f; }
		else if (mode == 7) { c[0] = (sh.inst & 1) ? 1.0f : 0.2f; c[1] = (sh.inst & 2) ? 1.0f : 0.2f; c[2] = (sh.inst & 4) ? 1.0f : 0.2f; }
		px->emissive[0] = c[0]; px->emissive[1] = c[1]; px->emissive[2] = c[2];
		px->albedo[0] = px->albedo[1] = px->albedo[2] = 0;
		px->color[0] = px->color[1] = px->color[2] = 0;
		return;
	}

	// liquids / mirrors: reflection + transmission
	if ((((sh.flags & RT_TF_LIQUID) && !(sh.flags & RT_TF_LAVA)) || (sh.flags & RT_TF_MIRROR)) && rt_reflections.value > 0)
	{
		float	cosi = -RT_Dot (ray.d, sh.n), F, refl[3], trans[3], nd[3];
		rt_ray_t r2;
		if (cosi < 0) cosi = 0;
		F = (sh.flags & RT_TF_MIRROR) ? 1.0f : fresnel_schlick (cosi, 0.02f) + 0.1f;
		if (F > 1) F = 1;
		reflect_dir (ray.d, sh.n, nd);
		if (RT_Dot (nd, sh.gn) < 0) reflect_dir (ray.d, sh.gn, nd);
		r2 = ray;
		r2.o[0] = sh.pos[0] + sh.gn[0]*RAY_EPS; r2.o[1] = sh.pos[1] + sh.gn[1]*RAY_EPS; r2.o[2] = sh.pos[2] + sh.gn[2]*RAY_EPS;
		r2.d[0] = nd[0]; r2.d[1] = nd[1]; r2.d[2] = nd[2];
		r2.tmin = 0; r2.tmax = 1e30f;
		r2.mask = RT_MASK_SHADOW;
		shade_secondary (&r2, rng, refl);
		trans[0] = trans[1] = trans[2] = 0;
		if (F < 1)
		{
			float a = sh.mat->alpha;
			r2.o[0] = sh.pos[0] - sh.gn[0]*RAY_EPS; r2.o[1] = sh.pos[1] - sh.gn[1]*RAY_EPS; r2.o[2] = sh.pos[2] - sh.gn[2]*RAY_EPS;
			r2.d[0] = ray.d[0]; r2.d[1] = ray.d[1]; r2.d[2] = ray.d[2];
			r2.mask = RT_MASK_SHADOW;
			r2.ignore_flags = RT_TF_LIQUID;
			shade_secondary (&r2, rng, trans);
			for (k=0 ; k<3 ; k++)
				trans[k] *= (1-a) + a*sh.albedo[k];
		}
		for (k=0 ; k<3 ; k++)
			px->emissive[k] = F*refl[k] + (1-F)*trans[k] + sh.emissive[k];
		px->albedo[0] = px->albedo[1] = px->albedo[2] = 0;
		px->color[0] = px->color[1] = px->color[2] = 0;
			return;
	}

	direct_lighting (&sh, rng, 0, Ld, Lu);
	ind[0] = ind[1] = ind[2] = 0;
	if (rt_lightmap_indirect.value > 0)
	{
		int have = 0;
		if (sh.surf >= 0)
			have = sample_lightmap_surf (sh.surf, sh.pos, lm);
		else
			have = sample_lightmap_below (sh.pos, lm);
		if (have)
		{
			for (k=0 ; k<3 ; k++)
			{
				ind[k] = (lm[k] - (sh.surf >= 0 ? Lu[k] : 0)) * rt_lightmap_indirect.value;
				if (ind[k] < 0) ind[k] = 0;
			}
		}
		else
		{
			RT_SkyLightRadiance (sh.n, skyl);
			for (k=0 ; k<3 ; k++)
				ind[k] = skyl[k] * 0.5f * rt_lightmap_indirect.value;
		}
	}
	for (k=0 ; k<3 ; k++)
		px->color[k] = Ld[k] + ind[k] + rt_scene.ambient[k];
}

static void trace_rt (float px_x, float px_y, rt_rng_t *rng, rt_pixel_t *px)
{
	rt_ray_t	cam;
	float		t_opaque;
	camera_ray (px_x, px_y, &cam);
	trace_rt_opaque (&cam, rng, px, &t_opaque, (int)px_x == rw/2 && (int)px_y == rh/2);
	if (rt_debug.value <= 0)
		apply_translucent (&cam, t_opaque, px);
}

//============================================================================
// tile rendering
//============================================================================
typedef struct
{
	int		tiles_x, tiles_y;
	int		pathtrace;
	int		spp;
	int		jitter;
	uint64_t frame_seed;
} render_job_t;

static void render_tile (int index, int thread, void *user)
{
	render_job_t *job = (render_job_t *)user;
	int		tx = index % job->tiles_x, ty = index / job->tiles_x;
	int		x0 = tx * TILE, y0 = ty * TILE, x, y, s, k;
	rt_rng_t rng;
	rt_pixel_t	px, acc;

	for (y=y0 ; y<y0+TILE && y<rh ; y++)
	{
		for (x=x0 ; x<x0+TILE && x<rw ; x++)
		{
			int	i = y*rw + x;
			RT_SeedRng (&rng, job->frame_seed ^ ((uint64_t)i * 0x9E3779B97F4A7C15ull), (uint64_t)i);
			memset (&acc, 0, sizeof(acc));
			for (s=0 ; s<job->spp ; s++)
			{
				float jx = 0.5f, jy = 0.5f;
				if (job->jitter)
				{
					jx = RT_RandF (&rng);
					jy = RT_RandF (&rng);
				}
				if (job->pathtrace)
					trace_pt (x + jx, y + jy, &rng, &px);
				else
					trace_rt (x + jx, y + jy, &rng, &px);
				if (s == 0)
					acc = px;
				else
				{
					for (k=0 ; k<3 ; k++)
					{
						acc.color[k] += px.color[k];
						acc.emissive[k] += px.emissive[k];
					}
				}
			}
			if (job->spp > 1)
			{
				float inv = 1.0f / job->spp;
				for (k=0 ; k<3 ; k++)
				{
					acc.color[k] *= inv;
					acc.emissive[k] *= inv;
				}
			}
			for (k=0 ; k<3 ; k++)
			{
				gbuf.color[i*3+k] = acc.color[k];
				gbuf.albedo[i*3+k] = acc.albedo[k];
				gbuf.emissive[i*3+k] = acc.emissive[k];
				gbuf.normal[i*3+k] = acc.normal[k];
				gbuf.wpos[i*3+k] = acc.wpos[k];
			}
			gbuf.depth[i] = acc.depth;
			gbuf.objid[i] = acc.objid;
		}
	}
	ADD_RAYS (tl_rays);
	tl_rays = 0;
}

//============================================================================
// tonemapping and output
//============================================================================
static float aces (float x)
{
	float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
	float r = (x * (a*x + b)) / (x * (c*x + d) + e);
	return r < 0 ? 0 : (r > 1 ? 1 : r);
}

void RT_Tonemap (const float *rgb, float exposure, int mode, unsigned char *out)
{
	int		k;
	for (k=0 ; k<3 ; k++)
	{
		float v = rgb[k] * exposure;
		if (v < 0) v = 0;
		if (mode == 1)
			v = aces (v);
		else if (mode == 2)
			v = v / (1.0f + v);
		else if (v > 1) v = 1;
		v = RT_LinearToSrgb (v);
		out[k] = (unsigned char)(v * 255.0f + 0.5f);
	}
}

typedef struct
{
	const float	*src;		// final linear rgb at render res
	int			vx, vy, vw, vh;
} output_job_t;

#define WARP_AMP2	3.0f		// D_WarpScreen amplitude at 320x200
#define WARP_CYCLE	128.0f

static void output_row (int index, int thread, void *user)
{
	output_job_t *job = (output_job_t *)user;
	int		y = index, x;
	float	exposure = rt_exposure.value > 0 ? rt_exposure.value : 1.0f;
	int		mode = (int)rt_tonemap.value;
	unsigned *dst = vid_rt_image + (job->vy + y) * screen_w + job->vx;
	int		warp = rt_scene.warp;
	float	amp = WARP_AMP2 * job->vh / 200.0f, phase = rt_scene.warp_phase, wk = 2.0f * RT_PI / WARP_CYCLE, ox = 0;
	int		blend = rt_scene.blend_scale[0] != 1 || rt_scene.blend_scale[1] != 1 || rt_scene.blend_scale[2] != 1
				|| rt_scene.blend_add[0] != 0 || rt_scene.blend_add[1] != 0 || rt_scene.blend_add[2] != 0;
	float	sy = (y + 0.5f) * rh / (float)job->vh - 0.5f;
	int		y0, y1;
	float	fy;

	// classic underwater warp (D_WarpScreen): the column offset depends on the row,
	// the row offset on the column, and the image is compressed slightly so that
	// the offsets never leave the viewport
	if (warp)
		ox = amp * (1.0f + sinf ((y * (200.0f / job->vh) + phase) * wk));
	y0 = (int)floorf (sy); fy = sy - y0;
	if (y0 < 0) { y0 = 0; fy = 0; }
	y1 = y0 + 1 < rh ? y0 + 1 : y0;

	for (x=0 ; x<job->vw ; x++)
	{
		float	sx = (x + 0.5f) * rw / (float)job->vw - 0.5f;
		int		x0, x1;
		float	fx, rgb[3];
		unsigned char c[3];
		int		k;
		if (warp)
		{
			float oy = amp * (1.0f + sinf ((x * (320.0f / job->vw) + phase) * wk));
			float px = (x + ox) * job->vw / (job->vw + 2 * amp);
			float py = (y + oy) * job->vh / (job->vh + 2 * amp);
			sx = (px + 0.5f) * rw / (float)job->vw - 0.5f;
			sy = (py + 0.5f) * rh / (float)job->vh - 0.5f;
			y0 = (int)floorf (sy); fy = sy - y0;
			if (y0 < 0) { y0 = 0; fy = 0; }
			if (y0 > rh - 1) { y0 = rh - 1; fy = 0; }
			y1 = y0 + 1 < rh ? y0 + 1 : y0;
		}
		x0 = (int)floorf (sx); fx = sx - x0;
		if (x0 < 0) { x0 = 0; fx = 0; }
		if (x0 > rw - 1) { x0 = rw - 1; fx = 0; }
		x1 = x0 + 1 < rw ? x0 + 1 : x0;
		if (!warp && rw == job->vw && rh == job->vh)
		{
			const float *p = job->src + (y*rw + x) * 3;
			rgb[0] = p[0]; rgb[1] = p[1]; rgb[2] = p[2];
		}
		else
		{
			const float *p00 = job->src + (y0*rw + x0)*3, *p10 = job->src + (y0*rw + x1)*3;
			const float *p01 = job->src + (y1*rw + x0)*3, *p11 = job->src + (y1*rw + x1)*3;
			for (k=0 ; k<3 ; k++)
				rgb[k] = (p00[k]*(1-fx) + p10[k]*fx)*(1-fy) + (p01[k]*(1-fx) + p11[k]*fx)*fy;
		}
		RT_Tonemap (rgb, exposure, mode, c);
		if (blend)
		{
			// palette color shift (water, lava, damage, bonus, powerups) like the software palette blend
			for (k=0 ; k<3 ; k++)
			{
				float v = c[k] * rt_scene.blend_scale[k] + rt_scene.blend_add[k] * 255.0f + 0.5f;
				c[k] = (unsigned char)(v < 0 ? 0 : (v > 255 ? 255 : v));
			}
		}
		dst[x] = ((unsigned)c[0] << 16) | ((unsigned)c[1] << 8) | (unsigned)c[2];
	}
}

static float	*final_rgb;
static int		final_size;

static void compose_row (int index, int thread, void *user)
{
	int		y = index, x, k;
	const float *lit = gbuf.out ? gbuf.out : gbuf.color;
	int		fog = rt_scene.fog[0] > 0;
	for (x=0 ; x<rw ; x++)
	{
		int i = y*rw + x;
		for (k=0 ; k<3 ; k++)
			final_rgb[i*3+k] = lit[i*3+k] * gbuf.albedo[i*3+k] + gbuf.emissive[i*3+k];
		if (fog)
		{
			float d = gbuf.depth[i] > 0 ? gbuf.depth[i] : 1024.0f;
			float f = fog_factor (d);
			for (k=0 ; k<3 ; k++)
				final_rgb[i*3+k] = final_rgb[i*3+k] * f + rt_scene.fog[1+k] * (1.0f - f);
		}
	}
}

//============================================================================
// frame
//============================================================================
void RT_CPUResize (int w, int h)
{
	if (w == screen_w && h == screen_h && vid_rt_image)
		return;
	if (vid_rt_image) free (vid_rt_image);
	vid_rt_image = (unsigned *)calloc (w * h, sizeof(unsigned));
	screen_w = w;
	screen_h = h;
}

static void ensure_buffers (int w, int h)
{
	if (w == rw && h == rh && gbuf.color)
		return;
	RT_GBufferFree (&gbuf);
	RT_GBufferAlloc (&gbuf, w, h);
	rw = w; rh = h;
	if (final_rgb) free (final_rgb);
	final_rgb = (float *)calloc (w * h * 3, sizeof(float));
	final_size = w * h;
}

void RT_CPURender (void)
{
	render_job_t	job;
	output_job_t	out;
	double			t0, t1, t2, t3;
	int				w, h, denoise, temporal, spatial, maxhist;
	static uint64_t	frame_seed = 1;

	t0 = Sys_FloatTime ();
	RT_CPUResize (vid.width, vid.height);

	w = (int)(rt_scene.cam.vw * rt_scale.value);
	h = (int)(rt_scene.cam.vh * rt_scale.value);
	if (w < 32) w = 32;
	if (h < 32) h = 32;
	if (w > rt_scene.cam.vw) w = rt_scene.cam.vw;
	if (h > rt_scene.cam.vh) h = rt_scene.cam.vh;
	w &= ~1; h &= ~1;
	ensure_buffers (w, h);
	rt_scene.cam.w = w;
	rt_scene.cam.h = h;

	job.tiles_x = (w + TILE - 1) / TILE;
	job.tiles_y = (h + TILE - 1) / TILE;
	job.pathtrace = rt_pathtrace.value > 0;
	job.spp = (int)rt_spp.value;
	if (job.spp < 1) job.spp = 1;
	if (job.spp > 64) job.spp = 64;
	denoise = rt_denoise.value > 0;
	temporal = rt_accumulate.value > 0 && (job.pathtrace || rt_softshadows.value > 0);
	spatial = denoise && (job.pathtrace || rt_softshadows.value > 0);
	job.jitter = temporal || spatial || job.spp > 1;
	job.frame_seed = frame_seed++ * 0x2545F4914F6CDD1Dull;
	ray_counter = 0;

	RT_ParallelFor (job.tiles_x * job.tiles_y, render_tile, &job);
	t1 = Sys_FloatTime ();

	maxhist = job.pathtrace ? 32 : 12;
	RT_Denoise (&gbuf, &rt_scene.cam, &rt_scene.prevcam, temporal, spatial, maxhist);
	RT_ParallelFor (h, compose_row, NULL);
	t2 = Sys_FloatTime ();

	out.src = final_rgb;
	out.vx = rt_scene.cam.vx; out.vy = rt_scene.cam.vy;
	out.vw = rt_scene.cam.vw; out.vh = rt_scene.cam.vh;
	RT_ParallelFor (out.vh, output_row, &out);
	t3 = Sys_FloatTime ();

	rt_scene.stats.trace_ms = (t1 - t0) * 1000.0;
	rt_scene.stats.denoise_ms = (t2 - t1) * 1000.0;
	rt_scene.stats.present_ms = (t3 - t2) * 1000.0;
	rt_scene.stats.rays = (int)ray_counter;
	rt_scene.stats.frame_spp = job.spp;
	rt_scene.stats.threads = RT_ThreadCount ();
	rt_scene.stats.isa = rt_kern ? rt_kern->name : "none";
}

void RT_CPUInit (void)
{
	rw = rh = 0;
	screen_w = screen_h = 0;
}

void RT_CPUShutdown (void)
{
	RT_GBufferFree (&gbuf);
	if (final_rgb) free (final_rgb);
	final_rgb = NULL;
	if (vid_rt_image) free (vid_rt_image);
	vid_rt_image = NULL;
	rw = rh = screen_w = screen_h = 0;
}
