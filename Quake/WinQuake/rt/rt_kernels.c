/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_kernels.c -- SIMD BVH8 traversal and 8-wide triangle intersection.
//
// This file is compiled once per instruction set (see CMakeLists.txt) with
// RT_ISA_SSE4, RT_ISA_AVX2 or RT_ISA_AVX512 defined on x64 and RT_ISA_NEON on
// ARM64.  Each variant exports an rt_kernels_t with a closest-hit and an
// any-hit (occlusion) routine working on a single ray in object space.  Rays
// are intentionally not normalized after instance transforms so that t values
// stay in world units.
//
//  * SSE4.1  : 8-wide nodes/packs processed as two 4-wide halves
//  * AVX2    : native 8-wide with FMA
//  * AVX-512 : 8-wide node tests using AVX-512VL mask registers and 16-wide
//              leaf tests (two triangle packs per iteration)
//  * NEON    : ARM64 Advanced SIMD with fused multiply-add: 8-wide nodes/packs
//              as two 4-wide halves, the ray constants are broadcast once per
//              ray and kept in vector registers, lane masks are extracted with
//              a single horizontal add

#include "rt_local.h"
#if defined(RT_ISA_NEON)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif
#ifdef _MSC_VER
#include <intrin.h>
#endif

#if defined(RT_ISA_NEON)
#define ISA_NAME	"NEON"
#define FN(x)		x##_neon
#elif defined(RT_ISA_AVX512)
#define ISA_NAME	"AVX-512"
#define FN(x)		x##_avx512
#elif defined(RT_ISA_AVX2)
#define ISA_NAME	"AVX2"
#define FN(x)		x##_avx2
#else
#define ISA_NAME	"SSE4.1"
#define FN(x)		x##_sse4
#endif

#define STACK_SIZE	128

typedef struct
{
	float		tnear;
	uint32_t	child;
} stackent_t;

// precomputed ray data
typedef struct
{
	float	ox, oy, oz;
	float	dx, dy, dz;
	float	idx, idy, idz;		// 1/d (clamped)
	float	oodx, oody, oodz;	// o/d
	float	tmin;
	uint32_t ignore;
} prep_t;

static void prep_ray (const rt_ray_t *ray, prep_t *p)
{
	int		i;
	float	inv[3];
	for (i=0 ; i<3 ; i++)
	{
		float d = ray->d[i];
		if (d > -1e-12f && d < 1e-12f)
			d = d < 0 ? -1e-12f : 1e-12f;
		inv[i] = 1.0f / d;
	}
	p->ox = ray->o[0]; p->oy = ray->o[1]; p->oz = ray->o[2];
	p->dx = ray->d[0]; p->dy = ray->d[1]; p->dz = ray->d[2];
	p->idx = inv[0]; p->idy = inv[1]; p->idz = inv[2];
	p->oodx = p->ox * inv[0]; p->oody = p->oy * inv[1]; p->oodz = p->oz * inv[2];
	p->tmin = ray->tmin;
	p->ignore = ray->ignore_flags;
}

RT_INLINE int ctz32 (uint32_t m)
{
#ifdef _MSC_VER
	unsigned long i;
	_BitScanForward (&i, m);
	return (int)i;
#else
	return __builtin_ctz (m);
#endif
}

#if defined(RT_ISA_NEON)

// ray constants broadcast once per ray; the node and triangle tests only load them
typedef struct
{
	float32x4_t	idx, idy, idz;			// 1/d
	float32x4_t	noodx, noody, noodz;	// -o/d, so that the slab distance is one fused multiply-add
	float32x4_t	ox, oy, oz;
	float32x4_t	dx, dy, dz;
	float32x4_t	tmin;
	uint32x4_t	ignore;
} kprep_t;

static void kprep_ray (const rt_ray_t *ray, kprep_t *k)
{
	prep_t	p;
	prep_ray (ray, &p);
	k->idx = vdupq_n_f32 (p.idx); k->idy = vdupq_n_f32 (p.idy); k->idz = vdupq_n_f32 (p.idz);
	k->noodx = vdupq_n_f32 (-p.oodx); k->noody = vdupq_n_f32 (-p.oody); k->noodz = vdupq_n_f32 (-p.oodz);
	k->ox = vdupq_n_f32 (p.ox); k->oy = vdupq_n_f32 (p.oy); k->oz = vdupq_n_f32 (p.oz);
	k->dx = vdupq_n_f32 (p.dx); k->dy = vdupq_n_f32 (p.dy); k->dz = vdupq_n_f32 (p.dz);
	k->tmin = vdupq_n_f32 (p.tmin);
	k->ignore = vdupq_n_u32 (p.ignore);
}

// NEON has no movemask: narrow the two 4-lane masks to one 8 x 16 bit vector,
// AND with one bit per lane and add horizontally
static const RT_ALIGN(16) uint16_t neon_lanebits8[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };

RT_INLINE uint32_t neon_mask8 (uint32x4_t lo, uint32x4_t hi)
{
	uint16x8_t m = vcombine_u16 (vmovn_u32 (lo), vmovn_u32 (hi));
	return vaddvq_u16 (vandq_u16 (m, vld1q_u16 (neon_lanebits8)));
}

#else

typedef prep_t kprep_t;
#define kprep_ray prep_ray

#endif

//============================================================================
// node test: returns bitmask of children hit, writes entry distances
//============================================================================
#if defined(RT_ISA_NEON)

RT_INLINE uint32x4_t FN(node_test4) (const rt_bvh8_node_t *n, int o, const kprep_t *p, float32x4_t tmax, float *tnear_out)
{
	float32x4_t t0x = vfmaq_f32 (p->noodx, vld1q_f32 (n->bmin[0]+o), p->idx);
	float32x4_t t1x = vfmaq_f32 (p->noodx, vld1q_f32 (n->bmax[0]+o), p->idx);
	float32x4_t t0y = vfmaq_f32 (p->noody, vld1q_f32 (n->bmin[1]+o), p->idy);
	float32x4_t t1y = vfmaq_f32 (p->noody, vld1q_f32 (n->bmax[1]+o), p->idy);
	float32x4_t t0z = vfmaq_f32 (p->noodz, vld1q_f32 (n->bmin[2]+o), p->idz);
	float32x4_t t1z = vfmaq_f32 (p->noodz, vld1q_f32 (n->bmax[2]+o), p->idz);
	float32x4_t tnear = vmaxq_f32 (vmaxq_f32 (vminq_f32 (t0x, t1x), vminq_f32 (t0y, t1y)),
								   vmaxq_f32 (vminq_f32 (t0z, t1z), p->tmin));
	float32x4_t tfar = vminq_f32 (vminq_f32 (vmaxq_f32 (t0x, t1x), vmaxq_f32 (t0y, t1y)),
								  vminq_f32 (vmaxq_f32 (t0z, t1z), tmax));
	uint32x4_t child = vld1q_u32 (n->child+o);
	vst1q_f32 (tnear_out+o, tnear);
	return vandq_u32 (vcleq_f32 (tnear, tfar), vtstq_u32 (child, child));	// hit and not an empty slot
}

RT_INLINE uint32_t FN(node_test) (const rt_bvh8_node_t *n, const kprep_t *p, float tmax, float *tnear_out)
{
	float32x4_t vtmax = vdupq_n_f32 (tmax);
	uint32x4_t h0 = FN(node_test4) (n, 0, p, vtmax, tnear_out);
	return neon_mask8 (h0, FN(node_test4) (n, 4, p, vtmax, tnear_out));
}

#elif defined(RT_ISA_AVX2) || defined(RT_ISA_AVX512)

RT_INLINE uint32_t FN(node_test) (const rt_bvh8_node_t *n, const prep_t *p, float tmax, float *tnear_out)
{
	__m256 idx = _mm256_set1_ps (p->idx), idy = _mm256_set1_ps (p->idy), idz = _mm256_set1_ps (p->idz);
	__m256 oodx = _mm256_set1_ps (p->oodx), oody = _mm256_set1_ps (p->oody), oodz = _mm256_set1_ps (p->oodz);
	__m256 t0x = _mm256_fmsub_ps (_mm256_load_ps (n->bmin[0]), idx, oodx);
	__m256 t1x = _mm256_fmsub_ps (_mm256_load_ps (n->bmax[0]), idx, oodx);
	__m256 t0y = _mm256_fmsub_ps (_mm256_load_ps (n->bmin[1]), idy, oody);
	__m256 t1y = _mm256_fmsub_ps (_mm256_load_ps (n->bmax[1]), idy, oody);
	__m256 t0z = _mm256_fmsub_ps (_mm256_load_ps (n->bmin[2]), idz, oodz);
	__m256 t1z = _mm256_fmsub_ps (_mm256_load_ps (n->bmax[2]), idz, oodz);
	__m256 tnear = _mm256_max_ps (_mm256_max_ps (_mm256_min_ps (t0x, t1x), _mm256_min_ps (t0y, t1y)),
								  _mm256_max_ps (_mm256_min_ps (t0z, t1z), _mm256_set1_ps (p->tmin)));
	__m256 tfar = _mm256_min_ps (_mm256_min_ps (_mm256_max_ps (t0x, t1x), _mm256_max_ps (t0y, t1y)),
								 _mm256_min_ps (_mm256_max_ps (t0z, t1z), _mm256_set1_ps (tmax)));
	__m256i child = _mm256_load_si256 ((const __m256i *)n->child);
	uint32_t mask;
#if defined(RT_ISA_AVX512)
	__mmask8 m = _mm256_cmp_ps_mask (tnear, tfar, _CMP_LE_OQ);
	m &= _mm256_cmpneq_epi32_mask (child, _mm256_setzero_si256 ());
	mask = (uint32_t)m;
#else
	__m256 hit = _mm256_cmp_ps (tnear, tfar, _CMP_LE_OQ);
	__m256 nonempty = _mm256_castsi256_ps (_mm256_cmpeq_epi32 (child, _mm256_setzero_si256 ()));
	hit = _mm256_andnot_ps (nonempty, hit);
	mask = (uint32_t)_mm256_movemask_ps (hit);
#endif
	_mm256_storeu_ps (tnear_out, tnear);
	return mask;
}

#else	// SSE4.1

RT_INLINE uint32_t FN(node_test4) (const float *bminx, const float *bmaxx, const float *bminy, const float *bmaxy,
	const float *bminz, const float *bmaxz, const uint32_t *child, const prep_t *p, float tmax, float *tnear_out)
{
	__m128 idx = _mm_set1_ps (p->idx), idy = _mm_set1_ps (p->idy), idz = _mm_set1_ps (p->idz);
	__m128 oodx = _mm_set1_ps (p->oodx), oody = _mm_set1_ps (p->oody), oodz = _mm_set1_ps (p->oodz);
	__m128 t0x = _mm_sub_ps (_mm_mul_ps (_mm_load_ps (bminx), idx), oodx);
	__m128 t1x = _mm_sub_ps (_mm_mul_ps (_mm_load_ps (bmaxx), idx), oodx);
	__m128 t0y = _mm_sub_ps (_mm_mul_ps (_mm_load_ps (bminy), idy), oody);
	__m128 t1y = _mm_sub_ps (_mm_mul_ps (_mm_load_ps (bmaxy), idy), oody);
	__m128 t0z = _mm_sub_ps (_mm_mul_ps (_mm_load_ps (bminz), idz), oodz);
	__m128 t1z = _mm_sub_ps (_mm_mul_ps (_mm_load_ps (bmaxz), idz), oodz);
	__m128 tnear = _mm_max_ps (_mm_max_ps (_mm_min_ps (t0x, t1x), _mm_min_ps (t0y, t1y)),
							   _mm_max_ps (_mm_min_ps (t0z, t1z), _mm_set1_ps (p->tmin)));
	__m128 tfar = _mm_min_ps (_mm_min_ps (_mm_max_ps (t0x, t1x), _mm_max_ps (t0y, t1y)),
							  _mm_min_ps (_mm_max_ps (t0z, t1z), _mm_set1_ps (tmax)));
	__m128 hit = _mm_cmple_ps (tnear, tfar);
	__m128 nonempty = _mm_castsi128_ps (_mm_cmpeq_epi32 (_mm_load_si128 ((const __m128i *)child), _mm_setzero_si128 ()));
	hit = _mm_andnot_ps (nonempty, hit);
	_mm_storeu_ps (tnear_out, tnear);
	return (uint32_t)_mm_movemask_ps (hit);
}

RT_INLINE uint32_t FN(node_test) (const rt_bvh8_node_t *n, const prep_t *p, float tmax, float *tnear_out)
{
	uint32_t m0 = FN(node_test4) (n->bmin[0], n->bmax[0], n->bmin[1], n->bmax[1], n->bmin[2], n->bmax[2], n->child, p, tmax, tnear_out);
	uint32_t m1 = FN(node_test4) (n->bmin[0]+4, n->bmax[0]+4, n->bmin[1]+4, n->bmax[1]+4, n->bmin[2]+4, n->bmax[2]+4, n->child+4, p, tmax, tnear_out+4);
	return m0 | (m1 << 4);
}

#endif

//============================================================================
// triangle pack test: writes t/u/v for each lane, returns valid lane mask
//============================================================================
#if defined(RT_ISA_AVX512)

// 16 lanes: two consecutive packs
RT_INLINE uint32_t FN(pack_test16) (const rt_tripack_t *pk, const prep_t *p, float tmax,
	float *t_out, float *u_out, float *v_out)
{
#define LD16(f) _mm512_insertf32x8 (_mm512_castps256_ps512 (_mm256_load_ps (pk[0].f)), _mm256_load_ps (pk[1].f), 1)
	__m512 dx = _mm512_set1_ps (p->dx), dy = _mm512_set1_ps (p->dy), dz = _mm512_set1_ps (p->dz);
	__m512 e1x = LD16(e1x), e1y = LD16(e1y), e1z = LD16(e1z);
	__m512 e2x = LD16(e2x), e2y = LD16(e2y), e2z = LD16(e2z);
	__m512 pvx = _mm512_fmsub_ps (dy, e2z, _mm512_mul_ps (dz, e2y));
	__m512 pvy = _mm512_fmsub_ps (dz, e2x, _mm512_mul_ps (dx, e2z));
	__m512 pvz = _mm512_fmsub_ps (dx, e2y, _mm512_mul_ps (dy, e2x));
	__m512 det = _mm512_fmadd_ps (e1x, pvx, _mm512_fmadd_ps (e1y, pvy, _mm512_mul_ps (e1z, pvz)));
	__m512 tvx = _mm512_sub_ps (_mm512_set1_ps (p->ox), LD16(v0x));
	__m512 tvy = _mm512_sub_ps (_mm512_set1_ps (p->oy), LD16(v0y));
	__m512 tvz = _mm512_sub_ps (_mm512_set1_ps (p->oz), LD16(v0z));
	__m512 qvx = _mm512_fmsub_ps (tvy, e1z, _mm512_mul_ps (tvz, e1y));
	__m512 qvy = _mm512_fmsub_ps (tvz, e1x, _mm512_mul_ps (tvx, e1z));
	__m512 qvz = _mm512_fmsub_ps (tvx, e1y, _mm512_mul_ps (tvy, e1x));
	__m512 invdet = _mm512_div_ps (_mm512_set1_ps (1.0f), det);
	__m512 u = _mm512_mul_ps (_mm512_fmadd_ps (tvx, pvx, _mm512_fmadd_ps (tvy, pvy, _mm512_mul_ps (tvz, pvz))), invdet);
	__m512 v = _mm512_mul_ps (_mm512_fmadd_ps (dx, qvx, _mm512_fmadd_ps (dy, qvy, _mm512_mul_ps (dz, qvz))), invdet);
	__m512 t = _mm512_mul_ps (_mm512_fmadd_ps (e2x, qvx, _mm512_fmadd_ps (e2y, qvy, _mm512_mul_ps (e2z, qvz))), invdet);
	__mmask16 m = _mm512_cmp_ps_mask (u, _mm512_setzero_ps (), _CMP_GE_OQ);
	m &= _mm512_cmp_ps_mask (v, _mm512_setzero_ps (), _CMP_GE_OQ);
	m &= _mm512_cmp_ps_mask (_mm512_add_ps (u, v), _mm512_set1_ps (1.0f), _CMP_LE_OQ);
	m &= _mm512_cmp_ps_mask (t, _mm512_set1_ps (p->tmin), _CMP_GT_OQ);
	m &= _mm512_cmp_ps_mask (t, _mm512_set1_ps (tmax), _CMP_LT_OQ);
	m &= _mm512_cmp_ps_mask (_mm512_abs_ps (det), _mm512_set1_ps (1e-12f), _CMP_GT_OQ);
	{
		__m512i prim = _mm512_inserti32x8 (_mm512_castsi256_si512 (_mm256_load_si256 ((const __m256i *)pk[0].prim)), _mm256_load_si256 ((const __m256i *)pk[1].prim), 1);
		__m512i flags = _mm512_inserti32x8 (_mm512_castsi256_si512 (_mm256_load_si256 ((const __m256i *)pk[0].flags)), _mm256_load_si256 ((const __m256i *)pk[1].flags), 1);
		m &= _mm512_cmpneq_epi32_mask (prim, _mm512_set1_epi32 (-1));
		m &= _mm512_cmpeq_epi32_mask (_mm512_and_si512 (flags, _mm512_set1_epi32 ((int)p->ignore)), _mm512_setzero_si512 ());
	}
	_mm512_storeu_ps (t_out, t);
	_mm512_storeu_ps (u_out, u);
	_mm512_storeu_ps (v_out, v);
#undef LD16
	return (uint32_t)m;
}

#endif

#if defined(RT_ISA_NEON)

// Moller-Trumbore on 4 triangles
RT_INLINE uint32x4_t FN(pack_test4) (const rt_tripack_t *pk, int o, const kprep_t *p, float32x4_t tmax,
	float *t_out, float *u_out, float *v_out)
{
	float32x4_t e1x = vld1q_f32 (pk->e1x+o), e1y = vld1q_f32 (pk->e1y+o), e1z = vld1q_f32 (pk->e1z+o);
	float32x4_t e2x = vld1q_f32 (pk->e2x+o), e2y = vld1q_f32 (pk->e2y+o), e2z = vld1q_f32 (pk->e2z+o);
	float32x4_t pvx = vfmsq_f32 (vmulq_f32 (p->dy, e2z), p->dz, e2y);
	float32x4_t pvy = vfmsq_f32 (vmulq_f32 (p->dz, e2x), p->dx, e2z);
	float32x4_t pvz = vfmsq_f32 (vmulq_f32 (p->dx, e2y), p->dy, e2x);
	float32x4_t det = vfmaq_f32 (vfmaq_f32 (vmulq_f32 (e1z, pvz), e1y, pvy), e1x, pvx);
	float32x4_t tvx = vsubq_f32 (p->ox, vld1q_f32 (pk->v0x+o));
	float32x4_t tvy = vsubq_f32 (p->oy, vld1q_f32 (pk->v0y+o));
	float32x4_t tvz = vsubq_f32 (p->oz, vld1q_f32 (pk->v0z+o));
	float32x4_t qvx = vfmsq_f32 (vmulq_f32 (tvy, e1z), tvz, e1y);
	float32x4_t qvy = vfmsq_f32 (vmulq_f32 (tvz, e1x), tvx, e1z);
	float32x4_t qvz = vfmsq_f32 (vmulq_f32 (tvx, e1y), tvy, e1x);
	float32x4_t one = vdupq_n_f32 (1.0f);
	float32x4_t invdet = vdivq_f32 (one, det);
	float32x4_t u = vmulq_f32 (vfmaq_f32 (vfmaq_f32 (vmulq_f32 (tvz, pvz), tvy, pvy), tvx, pvx), invdet);
	float32x4_t v = vmulq_f32 (vfmaq_f32 (vfmaq_f32 (vmulq_f32 (p->dz, qvz), p->dy, qvy), p->dx, qvx), invdet);
	float32x4_t t = vmulq_f32 (vfmaq_f32 (vfmaq_f32 (vmulq_f32 (e2z, qvz), e2y, qvy), e2x, qvx), invdet);
	float32x4_t zero = vdupq_n_f32 (0.0f);
	uint32x4_t ok = vandq_u32 (vcgeq_f32 (u, zero), vcgeq_f32 (v, zero));
	uint32x4_t prim = vld1q_u32 (pk->prim+o), flags = vld1q_u32 (pk->flags+o);
	ok = vandq_u32 (ok, vcleq_f32 (vaddq_f32 (u, v), one));
	ok = vandq_u32 (ok, vcgtq_f32 (t, p->tmin));
	ok = vandq_u32 (ok, vcltq_f32 (t, tmax));
	ok = vandq_u32 (ok, vcgtq_f32 (vabsq_f32 (det), vdupq_n_f32 (1e-12f)));
	ok = vbicq_u32 (ok, vceqq_u32 (prim, vdupq_n_u32 (0xffffffffu)));	// empty lanes
	ok = vbicq_u32 (ok, vtstq_u32 (flags, p->ignore));					// triangle flags the ray ignores
	vst1q_f32 (t_out+o, t);
	vst1q_f32 (u_out+o, u);
	vst1q_f32 (v_out+o, v);
	return ok;
}

RT_INLINE uint32_t FN(pack_test) (const rt_tripack_t *pk, const kprep_t *p, float tmax,
	float *t_out, float *u_out, float *v_out)
{
	float32x4_t vtmax = vdupq_n_f32 (tmax);
	uint32x4_t m0 = FN(pack_test4) (pk, 0, p, vtmax, t_out, u_out, v_out);
	return neon_mask8 (m0, FN(pack_test4) (pk, 4, p, vtmax, t_out, u_out, v_out));
}

#elif defined(RT_ISA_AVX2) || defined(RT_ISA_AVX512)

RT_INLINE uint32_t FN(pack_test) (const rt_tripack_t *pk, const prep_t *p, float tmax,
	float *t_out, float *u_out, float *v_out)
{
	__m256 dx = _mm256_set1_ps (p->dx), dy = _mm256_set1_ps (p->dy), dz = _mm256_set1_ps (p->dz);
	__m256 e1x = _mm256_load_ps (pk->e1x), e1y = _mm256_load_ps (pk->e1y), e1z = _mm256_load_ps (pk->e1z);
	__m256 e2x = _mm256_load_ps (pk->e2x), e2y = _mm256_load_ps (pk->e2y), e2z = _mm256_load_ps (pk->e2z);
	__m256 pvx = _mm256_fmsub_ps (dy, e2z, _mm256_mul_ps (dz, e2y));
	__m256 pvy = _mm256_fmsub_ps (dz, e2x, _mm256_mul_ps (dx, e2z));
	__m256 pvz = _mm256_fmsub_ps (dx, e2y, _mm256_mul_ps (dy, e2x));
	__m256 det = _mm256_fmadd_ps (e1x, pvx, _mm256_fmadd_ps (e1y, pvy, _mm256_mul_ps (e1z, pvz)));
	__m256 tvx = _mm256_sub_ps (_mm256_set1_ps (p->ox), _mm256_load_ps (pk->v0x));
	__m256 tvy = _mm256_sub_ps (_mm256_set1_ps (p->oy), _mm256_load_ps (pk->v0y));
	__m256 tvz = _mm256_sub_ps (_mm256_set1_ps (p->oz), _mm256_load_ps (pk->v0z));
	__m256 qvx = _mm256_fmsub_ps (tvy, e1z, _mm256_mul_ps (tvz, e1y));
	__m256 qvy = _mm256_fmsub_ps (tvz, e1x, _mm256_mul_ps (tvx, e1z));
	__m256 qvz = _mm256_fmsub_ps (tvx, e1y, _mm256_mul_ps (tvy, e1x));
	__m256 invdet = _mm256_div_ps (_mm256_set1_ps (1.0f), det);
	__m256 u = _mm256_mul_ps (_mm256_fmadd_ps (tvx, pvx, _mm256_fmadd_ps (tvy, pvy, _mm256_mul_ps (tvz, pvz))), invdet);
	__m256 v = _mm256_mul_ps (_mm256_fmadd_ps (dx, qvx, _mm256_fmadd_ps (dy, qvy, _mm256_mul_ps (dz, qvz))), invdet);
	__m256 t = _mm256_mul_ps (_mm256_fmadd_ps (e2x, qvx, _mm256_fmadd_ps (e2y, qvy, _mm256_mul_ps (e2z, qvz))), invdet);
	__m256 zero = _mm256_setzero_ps ();
	__m256 ok = _mm256_and_ps (_mm256_cmp_ps (u, zero, _CMP_GE_OQ), _mm256_cmp_ps (v, zero, _CMP_GE_OQ));
	ok = _mm256_and_ps (ok, _mm256_cmp_ps (_mm256_add_ps (u, v), _mm256_set1_ps (1.0f), _CMP_LE_OQ));
	ok = _mm256_and_ps (ok, _mm256_cmp_ps (t, _mm256_set1_ps (p->tmin), _CMP_GT_OQ));
	ok = _mm256_and_ps (ok, _mm256_cmp_ps (t, _mm256_set1_ps (tmax), _CMP_LT_OQ));
	{
		__m256 absdet = _mm256_andnot_ps (_mm256_set1_ps (-0.0f), det);
		ok = _mm256_and_ps (ok, _mm256_cmp_ps (absdet, _mm256_set1_ps (1e-12f), _CMP_GT_OQ));
	}
	{
		__m256i prim = _mm256_load_si256 ((const __m256i *)pk->prim);
		__m256i flags = _mm256_load_si256 ((const __m256i *)pk->flags);
		__m256i empty = _mm256_cmpeq_epi32 (prim, _mm256_set1_epi32 (-1));
		__m256i ign = _mm256_cmpeq_epi32 (_mm256_and_si256 (flags, _mm256_set1_epi32 ((int)p->ignore)), _mm256_setzero_si256 ());
		ok = _mm256_andnot_ps (_mm256_castsi256_ps (empty), ok);
		ok = _mm256_and_ps (ok, _mm256_castsi256_ps (ign));
	}
	_mm256_storeu_ps (t_out, t);
	_mm256_storeu_ps (u_out, u);
	_mm256_storeu_ps (v_out, v);
	return (uint32_t)_mm256_movemask_ps (ok);
}

#else	// SSE4.1

RT_INLINE uint32_t FN(pack_test4) (const rt_tripack_t *pk, int half, const prep_t *p, float tmax,
	float *t_out, float *u_out, float *v_out)
{
	int o = half * 4;
	__m128 dx = _mm_set1_ps (p->dx), dy = _mm_set1_ps (p->dy), dz = _mm_set1_ps (p->dz);
	__m128 e1x = _mm_load_ps (pk->e1x+o), e1y = _mm_load_ps (pk->e1y+o), e1z = _mm_load_ps (pk->e1z+o);
	__m128 e2x = _mm_load_ps (pk->e2x+o), e2y = _mm_load_ps (pk->e2y+o), e2z = _mm_load_ps (pk->e2z+o);
	__m128 pvx = _mm_sub_ps (_mm_mul_ps (dy, e2z), _mm_mul_ps (dz, e2y));
	__m128 pvy = _mm_sub_ps (_mm_mul_ps (dz, e2x), _mm_mul_ps (dx, e2z));
	__m128 pvz = _mm_sub_ps (_mm_mul_ps (dx, e2y), _mm_mul_ps (dy, e2x));
	__m128 det = _mm_add_ps (_mm_mul_ps (e1x, pvx), _mm_add_ps (_mm_mul_ps (e1y, pvy), _mm_mul_ps (e1z, pvz)));
	__m128 tvx = _mm_sub_ps (_mm_set1_ps (p->ox), _mm_load_ps (pk->v0x+o));
	__m128 tvy = _mm_sub_ps (_mm_set1_ps (p->oy), _mm_load_ps (pk->v0y+o));
	__m128 tvz = _mm_sub_ps (_mm_set1_ps (p->oz), _mm_load_ps (pk->v0z+o));
	__m128 qvx = _mm_sub_ps (_mm_mul_ps (tvy, e1z), _mm_mul_ps (tvz, e1y));
	__m128 qvy = _mm_sub_ps (_mm_mul_ps (tvz, e1x), _mm_mul_ps (tvx, e1z));
	__m128 qvz = _mm_sub_ps (_mm_mul_ps (tvx, e1y), _mm_mul_ps (tvy, e1x));
	__m128 invdet = _mm_div_ps (_mm_set1_ps (1.0f), det);
	__m128 u = _mm_mul_ps (_mm_add_ps (_mm_mul_ps (tvx, pvx), _mm_add_ps (_mm_mul_ps (tvy, pvy), _mm_mul_ps (tvz, pvz))), invdet);
	__m128 v = _mm_mul_ps (_mm_add_ps (_mm_mul_ps (dx, qvx), _mm_add_ps (_mm_mul_ps (dy, qvy), _mm_mul_ps (dz, qvz))), invdet);
	__m128 t = _mm_mul_ps (_mm_add_ps (_mm_mul_ps (e2x, qvx), _mm_add_ps (_mm_mul_ps (e2y, qvy), _mm_mul_ps (e2z, qvz))), invdet);
	__m128 zero = _mm_setzero_ps ();
	__m128 ok = _mm_and_ps (_mm_cmpge_ps (u, zero), _mm_cmpge_ps (v, zero));
	ok = _mm_and_ps (ok, _mm_cmple_ps (_mm_add_ps (u, v), _mm_set1_ps (1.0f)));
	ok = _mm_and_ps (ok, _mm_cmpgt_ps (t, _mm_set1_ps (p->tmin)));
	ok = _mm_and_ps (ok, _mm_cmplt_ps (t, _mm_set1_ps (tmax)));
	{
		__m128 absdet = _mm_andnot_ps (_mm_set1_ps (-0.0f), det);
		ok = _mm_and_ps (ok, _mm_cmpgt_ps (absdet, _mm_set1_ps (1e-12f)));
	}
	{
		__m128i prim = _mm_load_si128 ((const __m128i *)(pk->prim+o));
		__m128i flags = _mm_load_si128 ((const __m128i *)(pk->flags+o));
		__m128i empty = _mm_cmpeq_epi32 (prim, _mm_set1_epi32 (-1));
		__m128i ign = _mm_cmpeq_epi32 (_mm_and_si128 (flags, _mm_set1_epi32 ((int)p->ignore)), _mm_setzero_si128 ());
		ok = _mm_andnot_ps (_mm_castsi128_ps (empty), ok);
		ok = _mm_and_ps (ok, _mm_castsi128_ps (ign));
	}
	_mm_storeu_ps (t_out+o, t);
	_mm_storeu_ps (u_out+o, u);
	_mm_storeu_ps (v_out+o, v);
	return (uint32_t)_mm_movemask_ps (ok);
}

RT_INLINE uint32_t FN(pack_test) (const rt_tripack_t *pk, const prep_t *p, float tmax,
	float *t_out, float *u_out, float *v_out)
{
	uint32_t m0 = FN(pack_test4) (pk, 0, p, tmax, t_out, u_out, v_out);
	uint32_t m1 = FN(pack_test4) (pk, 1, p, tmax, t_out, u_out, v_out);
	return m0 | (m1 << 4);
}

#endif

//============================================================================
// closest hit
//============================================================================
static void FN(intersect_mesh) (const rt_mesh_t *mesh, const rt_ray_t *ray, rt_hit_t *hit, int inst)
{
	kprep_t		p;
	stackent_t	stack[STACK_SIZE];
	int			sp = 0;
	float		tmax = hit->t;
	RT_ALIGN(32) float tnear[16], tt[16], tu[16], tv[16];

	if (!mesh->nodes)
		return;
	kprep_ray (ray, &p);
	stack[sp].tnear = ray->tmin;
	stack[sp].child = 0;
	sp++;

	while (sp > 0)
	{
		stackent_t	e = stack[--sp];
		uint32_t	c = e.child;

		if (e.tnear >= tmax)
			continue;

		if (!(c & RT_LEAF_BIT))
		{
			const rt_bvh8_node_t *n = &mesh->nodes[c];
			uint32_t mask = FN(node_test) (n, &p, tmax, tnear);
			// push hit children sorted far to near (nearest on top)
			stackent_t	hits[8];
			int			nh = 0, i, j;
			while (mask)
			{
				int lane = ctz32 (mask);
				stackent_t h;
				mask &= mask - 1;
				h.tnear = tnear[lane];
				h.child = n->child[lane];
				// insertion sort: descending tnear
				for (i=nh ; i>0 && hits[i-1].tnear < h.tnear ; i--)
					hits[i] = hits[i-1];
				hits[i] = h;
				nh++;
			}
			if (sp + nh > STACK_SIZE)
				nh = STACK_SIZE - sp;
			for (j=0 ; j<nh ; j++)
				stack[sp++] = hits[j];
		}
		else
		{
			int first = (int)RT_LEAF_FIRST (c);
			int count = (int)RT_LEAF_COUNT (c);
			int k = 0;
			while (k < count)
			{
				const rt_tripack_t *pk = &mesh->packs[first + k];
				uint32_t m;
				int lanes;
#if defined(RT_ISA_AVX512)
				if (k + 1 < count)
				{
					m = FN(pack_test16) (pk, &p, tmax, tt, tu, tv);
					lanes = 16;
					k += 2;
				}
				else
#endif
				{
					m = FN(pack_test) (pk, &p, tmax, tt, tu, tv);
					lanes = 8;
					k += 1;
				}
				while (m)
				{
					int lane = ctz32 (m);
					m &= m - 1;
					if (tt[lane] < tmax)
					{
						const rt_tripack_t *lp = pk + (lane >> 3);
						int l = lane & 7;
						if (lp->flags[l] & RT_TF_ALPHATEST)
						{
							if (!RT_AlphaTest (mesh, (int)lp->prim[l], tu[lane], tv[lane]))
								continue;
						}
						tmax = tt[lane];
						hit->t = tmax;
						hit->u = tu[lane];
						hit->v = tv[lane];
						hit->prim = (int)lp->prim[l];
						hit->inst = inst;
					}
				}
				(void)lanes;
			}
		}
	}
}

//============================================================================
// occlusion (any hit)
//============================================================================
static int FN(occluded_mesh) (const rt_mesh_t *mesh, const rt_ray_t *ray)
{
	kprep_t		p;
	uint32_t	stack[STACK_SIZE];
	int			sp = 0;
	float		tmax = ray->tmax;
	RT_ALIGN(32) float tnear[16], tt[16], tu[16], tv[16];

	if (!mesh->nodes)
		return 0;
	kprep_ray (ray, &p);
	stack[sp++] = 0;

	while (sp > 0)
	{
		uint32_t c = stack[--sp];

		if (!(c & RT_LEAF_BIT))
		{
			const rt_bvh8_node_t *n = &mesh->nodes[c];
			uint32_t mask = FN(node_test) (n, &p, tmax, tnear);
			while (mask)
			{
				int lane = ctz32 (mask);
				mask &= mask - 1;
				if (sp < STACK_SIZE)
					stack[sp++] = n->child[lane];
			}
		}
		else
		{
			int first = (int)RT_LEAF_FIRST (c);
			int count = (int)RT_LEAF_COUNT (c);
			int k = 0;
			while (k < count)
			{
				const rt_tripack_t *pk = &mesh->packs[first + k];
				uint32_t m;
#if defined(RT_ISA_AVX512)
				if (k + 1 < count)
				{
					m = FN(pack_test16) (pk, &p, tmax, tt, tu, tv);
					k += 2;
				}
				else
#endif
				{
					m = FN(pack_test) (pk, &p, tmax, tt, tu, tv);
					k += 1;
				}
				while (m)
				{
					int lane = ctz32 (m);
					const rt_tripack_t *lp = pk + (lane >> 3);
					int l = lane & 7;
					m &= m - 1;
					if (lp->flags[l] & RT_TF_ALPHATEST)
					{
						if (!RT_AlphaTest (mesh, (int)lp->prim[l], tu[lane], tv[lane]))
							continue;
					}
					return 1;
				}
			}
		}
	}
	return 0;
}

//============================================================================
// the denoiser's a-trous filter (rt_denoise.c) on planar buffers: DN_W
// horizontally adjacent pixels per step (4 SSE4.1, 8 AVX2, 16 AVX-512), so
// that every tap of every buffer is one vector load.  The weights are those
// of atrous_pixel, the exponentials a polynomial (relative error below 2e-5,
// the one the NEON filter uses).  The pixels that come here have all their
// taps' columns inside the image (the caller filters the bands along the left
// and right edge); taps above the first or below the last row are left out.
//============================================================================
#if !defined(RT_ISA_NEON)

#if defined(RT_ISA_AVX512)
#define DN_W				16
typedef __m512				dnv;
typedef __m512i				dnvi;
typedef __mmask16			dnvm;
#define dnv_set1(a)			_mm512_set1_ps (a)
#define dnv_zero()			_mm512_setzero_ps ()
#define dnv_load(p)			_mm512_loadu_ps (p)
#define dnvi_load(p)		_mm512_loadu_si512 ((const void *)(p))
#define dnv_store(p,a)		_mm512_storeu_ps (p, a)
#define dnv_add(a,b)		_mm512_add_ps (a, b)
#define dnv_sub(a,b)		_mm512_sub_ps (a, b)
#define dnv_mul(a,b)		_mm512_mul_ps (a, b)
#define dnv_div(a,b)		_mm512_div_ps (a, b)
#define dnv_min(a,b)		_mm512_min_ps (a, b)
#define dnv_max(a,b)		_mm512_max_ps (a, b)
#define dnv_fma(a,b,c)		_mm512_fmadd_ps (a, b, c)
#define dnv_sqrt(a)			_mm512_sqrt_ps (a)
#define dnv_abs(a)			_mm512_abs_ps (a)
#define dnv_floor(a)		_mm512_roundscale_ps (a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)
#define dnv_gt(a,b)			_mm512_cmp_ps_mask (a, b, _CMP_GT_OQ)
#define dnvi_eq(a,b)		_mm512_cmpeq_epi32_mask (a, b)
#define dnvm_and(a,b)		((dnvm)((a) & (b)))
#define dnv_keep(m,a)		_mm512_maskz_mov_ps (m, a)
#define dnv_sel(m,a,b)		_mm512_mask_blend_ps (m, b, a)
#define dnv_scale2(p,fl)	_mm512_castsi512_ps (_mm512_add_epi32 (_mm512_castps_si512 (p), _mm512_slli_epi32 (_mm512_cvtps_epi32 (fl), 23)))
#elif defined(RT_ISA_AVX2)
#define DN_W				8
typedef __m256				dnv;
typedef __m256i				dnvi;
typedef __m256				dnvm;
#define dnv_set1(a)			_mm256_set1_ps (a)
#define dnv_zero()			_mm256_setzero_ps ()
#define dnv_load(p)			_mm256_loadu_ps (p)
#define dnvi_load(p)		_mm256_loadu_si256 ((const __m256i *)(p))
#define dnv_store(p,a)		_mm256_storeu_ps (p, a)
#define dnv_add(a,b)		_mm256_add_ps (a, b)
#define dnv_sub(a,b)		_mm256_sub_ps (a, b)
#define dnv_mul(a,b)		_mm256_mul_ps (a, b)
#define dnv_div(a,b)		_mm256_div_ps (a, b)
#define dnv_min(a,b)		_mm256_min_ps (a, b)
#define dnv_max(a,b)		_mm256_max_ps (a, b)
#define dnv_fma(a,b,c)		_mm256_fmadd_ps (a, b, c)
#define dnv_sqrt(a)			_mm256_sqrt_ps (a)
#define dnv_abs(a)			_mm256_andnot_ps (_mm256_set1_ps (-0.0f), a)
#define dnv_floor(a)		_mm256_floor_ps (a)
#define dnv_gt(a,b)			_mm256_cmp_ps (a, b, _CMP_GT_OQ)
#define dnvi_eq(a,b)		_mm256_castsi256_ps (_mm256_cmpeq_epi32 (a, b))
#define dnvm_and(a,b)		_mm256_and_ps (a, b)
#define dnv_keep(m,a)		_mm256_and_ps (m, a)
#define dnv_sel(m,a,b)		_mm256_blendv_ps (b, a, m)
#define dnv_scale2(p,fl)	_mm256_castsi256_ps (_mm256_add_epi32 (_mm256_castps_si256 (p), _mm256_slli_epi32 (_mm256_cvtps_epi32 (fl), 23)))
#else
#define DN_W				4
typedef __m128				dnv;
typedef __m128i				dnvi;
typedef __m128				dnvm;
#define dnv_set1(a)			_mm_set1_ps (a)
#define dnv_zero()			_mm_setzero_ps ()
#define dnv_load(p)			_mm_loadu_ps (p)
#define dnvi_load(p)		_mm_loadu_si128 ((const __m128i *)(p))
#define dnv_store(p,a)		_mm_storeu_ps (p, a)
#define dnv_add(a,b)		_mm_add_ps (a, b)
#define dnv_sub(a,b)		_mm_sub_ps (a, b)
#define dnv_mul(a,b)		_mm_mul_ps (a, b)
#define dnv_div(a,b)		_mm_div_ps (a, b)
#define dnv_min(a,b)		_mm_min_ps (a, b)
#define dnv_max(a,b)		_mm_max_ps (a, b)
#define dnv_fma(a,b,c)		_mm_add_ps (_mm_mul_ps (a, b), c)
#define dnv_sqrt(a)			_mm_sqrt_ps (a)
#define dnv_abs(a)			_mm_andnot_ps (_mm_set1_ps (-0.0f), a)
#define dnv_floor(a)		_mm_floor_ps (a)
#define dnv_gt(a,b)			_mm_cmpgt_ps (a, b)
#define dnvi_eq(a,b)		_mm_castsi128_ps (_mm_cmpeq_epi32 (a, b))
#define dnvm_and(a,b)		_mm_and_ps (a, b)
#define dnv_keep(m,a)		_mm_and_ps (m, a)
#define dnv_sel(m,a,b)		_mm_blendv_ps (b, a, m)
#define dnv_scale2(p,fl)	_mm_castsi128_ps (_mm_add_epi32 (_mm_castps_si128 (p), _mm_slli_epi32 (_mm_cvtps_epi32 (fl), 23)))
#endif

static const float dn_kernel5[5] = { 1.0f/16, 1.0f/4, 3.0f/8, 1.0f/4, 1.0f/16 };

// e^-y for y >= 0: 2^(-y log2 e), the fraction with a degree 6 polynomial
RT_INLINE dnv dnv_expn (dnv y)
{
	dnv	t = dnv_mul (dnv_min (y, dnv_set1 (87.0f)), dnv_set1 (-1.44269504f));
	dnv	fl = dnv_floor (t);
	dnv	f = dnv_sub (t, fl);
	dnv	p = dnv_set1 (1.5403530e-4f);
	p = dnv_fma (p, f, dnv_set1 (1.3333558e-3f));
	p = dnv_fma (p, f, dnv_set1 (9.6181291e-3f));
	p = dnv_fma (p, f, dnv_set1 (5.5504109e-2f));
	p = dnv_fma (p, f, dnv_set1 (2.4022651e-1f));
	p = dnv_fma (p, f, dnv_set1 (6.9314718e-1f));
	p = dnv_fma (p, f, dnv_set1 (1.0f));
	return dnv_scale2 (p, fl);		// times 2^floor(t): the integer added to the exponent field
}

static int FN(atrous_span) (const rt_atrous_t *job, int y, int x, int count)
{
	const int	w = job->w, n = w * job->h, step = job->step;
	const float	*inr = job->in, *ing = inr + n, *inb = ing + n, *inv = inb + n;
	float		*outr = job->out, *outg = outr + n, *outb = outg + n, *outv = outb + n;
	const float	*nxp = job->normal, *nyp = nxp + n, *nzp = nyp + n;
	const float	*depth = job->depth;
	const int	*objid = job->objid;
	const dnv	zero = dnv_zero (), one = dnv_set1 (1.0f);
	const dnv	lr = dnv_set1 (0.2126f), lg = dnv_set1 (0.7152f), lb = dnv_set1 (0.0722f);
	// the rows of the taps that lie inside the image (rows near the top and the bottom
	// have fewer, atrous_pixel skips the others as well)
	const int	vy0 = y > 0 ? -1 : 0, vy1 = y + 1 < job->h ? 1 : 0;
	const dnv	vscale = dnv_set1 (1.0f / (3 * (vy1 - vy0 + 1)));
	int			ty0 = -2, ty1 = 2, done;

	while (y + ty0*step < 0) ty0++;
	while (y + ty1*step >= job->h) ty1--;

	for (done=0 ; count - done >= DN_W ; done += DN_W)
	{
		const int	i = y*w + x + done;
		const dnv	cr = dnv_load (inr + i), cg = dnv_load (ing + i), cb = dnv_load (inb + i), cv = dnv_load (inv + i);
		const dnv	nx = dnv_load (nxp + i), ny = dnv_load (nyp + i), nz = dnv_load (nzp + i);
		const dnv	zp = dnv_load (depth + i);
		const dnvi	op = dnvi_load (objid + i);
		const dnv	lp = dnv_fma (cb, lb, dnv_fma (cg, lg, dnv_mul (cr, lr)));
		dnv			var = zero, inv_sigma, inv_zs, rcp;
		dnv			sr = zero, sg = zero, sb = zero, sv = zero, ws = zero;
		dnvm		norm;
		int			dx, dy;

		// smoothed variance (3x3) for the luminance edge stopping
		for (dy=vy0 ; dy<=vy1 ; dy++)
			for (dx=-1 ; dx<=1 ; dx++)
				var = dnv_add (var, dnv_load (inv + i + dy*w + dx));
		inv_sigma = dnv_div (one, dnv_fma (dnv_sqrt (dnv_max (dnv_mul (var, vscale), zero)), dnv_set1 (4.0f), dnv_set1 (1e-3f)));
		inv_zs = dnv_div (one, dnv_fma (zp, dnv_set1 (0.04f), one));

		for (dy=ty0 ; dy<=ty1 ; dy++)
			for (dx=-2 ; dx<=2 ; dx++)
			{
				const int	j = i + (dy*w + dx) * step;
				const dnv	zq = dnv_load (depth + j);
				const dnv	qr = dnv_load (inr + j), qg = dnv_load (ing + j), qb = dnv_load (inb + j);
				dnv			wn = dnv_fma (nz, dnv_load (nzp + j), dnv_fma (ny, dnv_load (nyp + j), dnv_mul (nx, dnv_load (nxp + j))));
				const dnvm	ok = dnvm_and (dnvm_and (dnv_gt (zq, zero), dnvi_eq (dnvi_load (objid + j), op)), dnv_gt (wn, zero));
				const dnv	lq = dnv_fma (qb, lb, dnv_fma (qg, lg, dnv_mul (qr, lr)));
				dnv			wgt;

				wn = dnv_mul (wn, wn); wn = dnv_mul (wn, wn); wn = dnv_mul (wn, wn);
				wn = dnv_mul (wn, wn); wn = dnv_mul (wn, wn); wn = dnv_mul (wn, wn);		// ^64
				wgt = dnv_mul (wn, dnv_set1 (dn_kernel5[dx+2] * dn_kernel5[dy+2]));
				wgt = dnv_mul (wgt, dnv_expn (dnv_mul (dnv_abs (dnv_sub (zq, zp)), inv_zs)));
				wgt = dnv_mul (wgt, dnv_expn (dnv_mul (dnv_abs (dnv_sub (lq, lp)), inv_sigma)));
				wgt = dnv_keep (ok, wgt);
				sr = dnv_fma (qr, wgt, sr);
				sg = dnv_fma (qg, wgt, sg);
				sb = dnv_fma (qb, wgt, sb);
				sv = dnv_fma (dnv_load (inv + j), dnv_mul (wgt, wgt), sv);
				ws = dnv_add (ws, wgt);
			}

		// normalized where there is depth and weight, otherwise the input passes through
		norm = dnvm_and (dnv_gt (zp, zero), dnv_gt (ws, dnv_set1 (1e-6f)));
		rcp = dnv_div (one, dnv_max (ws, dnv_set1 (1e-6f)));
		sr = dnv_sel (norm, dnv_mul (sr, rcp), cr);
		sg = dnv_sel (norm, dnv_mul (sg, rcp), cg);
		sb = dnv_sel (norm, dnv_mul (sb, rcp), cb);
		sv = dnv_sel (norm, dnv_mul (sv, dnv_mul (rcp, rcp)), cv);
		dnv_store (outr + i, sr);
		dnv_store (outg + i, sg);
		dnv_store (outb + i, sb);
		dnv_store (outv + i, sv);
		if (job->history)
		{
			float	hr[DN_W], hg[DN_W], hb[DN_W];
			float	*hist = job->history + i*4;
			int		k;
			dnv_store (hr, sr); dnv_store (hg, sg); dnv_store (hb, sb);
			for (k=0 ; k<DN_W ; k++)
			{
				hist[k*4+0] = hr[k];
				hist[k*4+1] = hg[k];
				hist[k*4+2] = hb[k];
			}
		}
	}
	return done;
}
#define DN_SPAN		FN(atrous_span)
#else
#define DN_SPAN		NULL		// ARM64: the NEON filter of rt_denoise.c
#endif

#if defined(RT_ISA_NEON)
const rt_kernels_t rt_kernels_neon = { ISA_NAME, FN(intersect_mesh), FN(occluded_mesh), DN_SPAN };
#elif defined(RT_ISA_AVX512)
const rt_kernels_t rt_kernels_avx512 = { ISA_NAME, FN(intersect_mesh), FN(occluded_mesh), DN_SPAN };
#elif defined(RT_ISA_AVX2)
const rt_kernels_t rt_kernels_avx2 = { ISA_NAME, FN(intersect_mesh), FN(occluded_mesh), DN_SPAN };
#else
const rt_kernels_t rt_kernels_sse4 = { ISA_NAME, FN(intersect_mesh), FN(occluded_mesh), DN_SPAN };
#endif
