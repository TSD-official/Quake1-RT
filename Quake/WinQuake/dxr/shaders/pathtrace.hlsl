// RTQuake - DXR ray generation / hit / miss shaders.
//
// The ray generation shader runs the whole path (ray tracing mode: direct light
// with shadow rays and lightmap indirect; path tracing mode: unidirectional
// path tracing with next event estimation).  Closest hits only return the hit
// record; shading is data driven through the bindless buffers.  Shadow rays use
// inline ray queries (DXR 1.1) and never invoke shaders.
//
// The file is compiled twice: as a raytracing library (lib_6_6: RayGen with
// TraceRay through the hit group below) and with RT_INLINE defined as a compute
// shader (cs_6_6) in which closest hits are inline ray queries as well, so the
// whole path runs in one compute thread without shader table dispatch or
// payload traffic.  GPUs whose raytracing pipelines are slow (Qualcomm Adreno)
// use the compute variant; the backend selects it per adapter (rt_dxr_inline).

#include "rt_common.hlsli"

struct HitInfo
{
	float	t;
	float2	bary;
	uint	inst;		// InstanceID (record index | special bit)
	uint	prim;
	uint	geom;
};

#ifndef RT_INLINE
//============================================================================
// hit / miss (raytracing pipeline variant)
//============================================================================
[shader("closesthit")]
void ClosestHit(inout HitInfo p, BuiltInTriangleIntersectionAttributes a)
{
	p.t = RayTCurrent();
	p.bary = a.barycentrics;
	p.inst = InstanceID();
	p.prim = PrimitiveIndex();
	p.geom = GeometryIndex();
}

[shader("anyhit")]
void AnyHit(inout HitInfo p, BuiltInTriangleIntersectionAttributes a)
{
	uint rec;
	uint ti = gpu_tri_index(InstanceID(), GeometryIndex(), PrimitiveIndex(), rec);
	if (!alpha_test_tri(ti, a.barycentrics))
		IgnoreHit();
}

[shader("miss")]
void Miss(inout HitInfo p)
{
	p.t = -1;
}
#endif

//============================================================================
// tracing and shading
//============================================================================
HitInfo trace_closest(float3 o, float3 d, float tmax, uint mask)
{
	RayDesc ray;
	ray.Origin = o; ray.Direction = d; ray.TMin = 0; ray.TMax = tmax;
	HitInfo h;
	h.t = -1; h.bary = 0; h.inst = 0; h.prim = 0; h.geom = 0;
#ifdef RT_INLINE
	// closest hit as an inline ray query; alpha tested candidates get the any-hit test here
	RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
	q.TraceRayInline(Scene, RAY_FLAG_NONE, mask, ray);
	[loop]
	while (q.Proceed())
	{
		if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
		{
			uint rec;
			uint ti = gpu_tri_index(q.CandidateInstanceID(), q.CandidateGeometryIndex(), q.CandidatePrimitiveIndex(), rec);
			if (alpha_test_tri(ti, q.CandidateTriangleBarycentrics()))
				q.CommitNonOpaqueTriangleHit();
		}
	}
	if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
	{
		h.t = q.CommittedRayT();
		h.bary = q.CommittedTriangleBarycentrics();
		h.inst = q.CommittedInstanceID();
		h.prim = q.CommittedPrimitiveIndex();
		h.geom = q.CommittedGeometryIndex();
	}
#else
	TraceRay(Scene, RAY_FLAG_NONE, mask, 0, 1, 0, ray, h);
#endif
	return h;
}

// The shading point of an arena triangle ti, as the instance record rec shows it, at the
// barycentrics bary; opos: the position in the space of the mesh (where a brush model's
// lightmap is looked up, so that a door that has moved keeps its light)
ShadePoint shade_tri(uint ti, uint rec, float2 bary, float3 rayd, out float3 opos)
{
	ShadePoint sh;
	GpuInstance inst = Instances()[rec];
	GpuTri t = Tris()[ti];
	StructuredBuffer<GpuVertex> verts = Vertices();
	GpuVertex v0 = verts[t.v0], v1 = verts[t.v1], v2 = verts[t.v2];
	float u = bary.x, v = bary.y, w = 1 - u - v;
	float3 p0 = float3(v0.px, v0.py, v0.pz), p1 = float3(v1.px, v1.py, v1.pz), p2 = float3(v2.px, v2.py, v2.pz);
	opos = p0 * w + p1 * u + p2 * v;
	float3 gn = cross(p1 - p0, p2 - p0);
	uint flags = t.matflags >> 16;
	uint mat = t.matflags & 0xffff;

	sh.pos = transform_point(inst.xf0, inst.xf1, inst.xf2, opos);
	sh.gn = normalize(transform_dir(inst.xf0, inst.xf1, inst.xf2, gn));
	if (flags & GTF_ALIAS)
	{
		float3 on = float3(v0.nx, v0.ny, v0.nz) * w + float3(v1.nx, v1.ny, v1.nz) * u + float3(v2.nx, v2.ny, v2.nz) * v;
		sh.n = normalize(transform_dir(inst.xf0, inst.xf1, inst.xf2, on));
		if (dot(sh.n, sh.gn) < 0) sh.n = -sh.n;
	}
	else
		sh.n = sh.gn;
	sh.backface = false;
	if (dot(sh.gn, rayd) > 0)
	{
		sh.backface = true;
		sh.gn = -sh.gn; sh.n = -sh.n;
	}
	sh.uv = float2(v0.u, v0.v) * w + float2(v1.u, v1.v) * u + float2(v2.u, v2.v) * v;
	if (flags & GTF_ALIAS)
		mat = inst.skin;
	else if (!(flags & GTF_SPRITE))
		mat = material_animated(mat, inst.flags & GINST_ALTANIM, g.misc.x);
	bool opaque;
	sample_material(mat, sh.uv, sh.albedo, sh.emissive, opaque);
	GpuMaterial m = Materials()[mat];
	sh.mat = mat;
	sh.roughness = m.roughness;
	sh.metalness = m.metalness;
	sh.alpha = m.alpha;
	sh.flags = flags;
	sh.surf = (t.surf == 0xffffffffu) ? -1 : (int)t.surf;
	sh.inst = rec;
	sh.lightlist = (inst.lightlist >= 0) ? inst.lightlist : ((sh.surf >= 0) ? Surfs()[sh.surf].lightlist : -1);
	return sh;
}

ShadePoint shade_hit(HitInfo h, float3 rayd)
{
	uint rec;
	uint ti = gpu_tri_index(h.inst, h.geom, h.prim, rec);
	float3 opos;
	return shade_tri(ti, rec, h.bary, rayd, opos);
}

struct PixelOut
{
	float3	color;		// demodulated lighting
	float3	albedo;
	float3	emissive;
	float3	normal;
	float3	wpos;
	float	depth;
	uint	objid;
};

void write_sky(inout PixelOut px, float3 dir)
{
	px.color = 0;
	px.albedo = 0;
	px.emissive = sample_sky(dir);
	px.normal = float3(0, 0, 1);
	px.wpos = 0;
	px.depth = 0;
	px.objid = 0;
}

void write_primary(inout PixelOut px, ShadePoint sh)
{
	px.albedo = sh.albedo;
	px.emissive = sh.emissive;
	px.normal = sh.n;
	px.wpos = sh.pos;
	px.depth = max(dot(sh.pos - g.cam_org.xyz, g.cam_forward.xyz), 1e-3f);
	px.objid = (uint)(Instances()[sh.inst].entity + 1);
}

bool lightmap_below(float3 pos, out float3 lm)
{
	lm = 0;
	HitInfo h = trace_closest(pos, float3(0, 0, -1), 512, GMASK_WORLD | GMASK_BMODEL);
	if (h.t < 0) return false;
	uint rec;
	uint ti = gpu_tri_index(h.inst, h.geom, h.prim, rec);
	GpuTri t = Tris()[ti];
	if (t.surf == 0xffffffffu) return false;
	return sample_lightmap((int)t.surf, float3(pos.x, pos.y, pos.z - h.t), lm);
}

// secondary shading for reflections/transmission in ray tracing mode
float3 shade_secondary(float3 o, float3 d, uint mask, inout Rng rng)
{
	HitInfo h = trace_closest(o, d, 1e30f, mask);
	if (h.t < 0) return sample_sky(d);
	ShadePoint sh = shade_hit(h, d);
	if (sh.flags & GTF_SKY) return sample_sky(d);
	float3 L, Ls, lm, ind = 0;
	direct_lighting(sh, rng, false, L, Ls);
	if (sh.surf >= 0 && sample_lightmap(sh.surf, sh.pos, lm))
		ind = max(lm - Ls, 0) * g.scales2.y;
	return sh.albedo * (L + ind) + sh.emissive;
}

//============================================================================
// ray tracing mode
//============================================================================
PixelOut trace_rt(float3 o, float3 d, inout Rng rng)
{
	PixelOut px = (PixelOut)0;
	HitInfo h = trace_closest(o, d, 1e30f, GMASK_PRIMARY);
	if (h.t < 0) { write_sky(px, d); return px; }
	ShadePoint sh = shade_hit(h, d);
	if (sh.flags & GTF_SKY) { write_sky(px, d); return px; }
	write_primary(px, sh);

	// debug views
	uint dbg = g.flags.w;
	if (dbg > 0)
	{
		float3 c = 0;
		if (dbg == 1) c = sh.albedo;
		else if (dbg == 2) c = sh.n * 0.5f + 0.5f;
		else if (dbg == 3)
		{
			int n = sh.lightlist >= 0 ? LightLists()[sh.lightlist] : -1;
			if (n < 0) c = float3(1, 0, 0); else if (n == 0) c = float3(0, 0, 1); else c = float3(n / 128.0f, n / 32.0f, 0);
		}
		else if (dbg == 4) { if (sh.surf >= 0) sample_lightmap(sh.surf, sh.pos, c); }
		else if (dbg == 5) { float3 Ls; direct_lighting(sh, rng, false, c, Ls); }
		else if (dbg == 6) c = px.depth / 2048.0f;
		else if (dbg == 7) c = float3((sh.inst & 1) ? 1 : 0.2f, (sh.inst & 2) ? 1 : 0.2f, (sh.inst & 4) ? 1 : 0.2f);
		px.emissive = c; px.albedo = 0; px.color = 0;
		return px;
	}

	// liquids / mirrors
	if ((((sh.flags & GTF_LIQUID) && !(sh.flags & GTF_LAVA)) || (sh.flags & GTF_MIRROR)) && g.misc2.x != 0)
	{
		float cosi = max(-dot(d, sh.n), 0);
		float F = (sh.flags & GTF_MIRROR) ? 1.0f : min(fresnel_schlick(cosi, 0.02f) + 0.1f, 1.0f);
		float3 nd = reflect(d, sh.n);
		if (dot(nd, sh.gn) < 0) nd = reflect(d, sh.gn);
		// reflection, then transmission: one loop so that the secondary shading
		// (with its own direct lighting) is instantiated once in the shader
		float3 refl = 0, trans = 0;
		[loop]
		for (int pass = 0; pass < 2; pass++)
		{
			if (pass == 1 && F >= 1)
				break;
			float3 c = shade_secondary(pass ? sh.pos - sh.gn * RAY_EPS : sh.pos + sh.gn * RAY_EPS, pass ? d : nd, pass ? GMASK_SHADOW : GMASK_BOUNCE, rng);
			if (pass)
				trans = c * ((1 - sh.alpha) + sh.alpha * sh.albedo);
			else
				refl = c;
		}
		px.emissive = F * refl + (1 - F) * trans + sh.emissive;
		px.albedo = 0;
		px.color = 0;
		return px;
	}

	float3 L, Ls, lm, ind = 0;
	direct_lighting(sh, rng, false, L, Ls);
	if (g.scales2.y > 0)
	{
		bool have;
		if (sh.surf >= 0) have = sample_lightmap(sh.surf, sh.pos, lm);
		else have = lightmap_below(sh.pos, lm);
		if (have)
			ind = max(lm - (sh.surf >= 0 ? Ls : 0), 0) * g.scales2.y;
		else
			ind = sky_light_radiance(sh.n) * 0.5f * g.scales2.y;
	}
	px.color = L + ind + g.ambient.rgb;
	return px;
}

//============================================================================
// path tracing mode
//============================================================================
PixelOut trace_pt(float3 o, float3 d, inout Rng rng)
{
	PixelOut px = (PixelOut)0;
	float3 beta = 1, L = 0;
	uint bounces = g.frame.z;
	bool first = true, specular = true;
	bool through = false;	// primary surface was a liquid/mirror: pixel albedo is 1, later hits carry their own
	int depth = 0, transmissions = 0;

	[loop]
	for (int iter = 0; iter < 16; iter++)
	{
		HitInfo h = trace_closest(o, d, 1e30f, first ? GMASK_PRIMARY : GMASK_BOUNCE);
		if (h.t < 0)
		{
			if (first) { write_sky(px, d); return px; }
			L += beta * (specular ? sample_sky(d) : sky_light_radiance(d));
			break;
		}
		ShadePoint sh = shade_hit(h, d);
		if (sh.flags & GTF_SKY)
		{
			if (first) { write_sky(px, d); return px; }
			L += beta * (specular ? sample_sky(d) : sky_light_radiance(d));
			break;
		}
		if (first)
		{
			write_primary(px, sh);
			first = false;
		}
		else if (specular)
			L += beta * sh.emissive;

		// liquids and mirrors
		if (((sh.flags & GTF_LIQUID) && !(sh.flags & GTF_LAVA)) || (sh.flags & GTF_MIRROR))
		{
			float cosi = max(-dot(d, sh.n), 0);
			float F = (sh.flags & GTF_MIRROR) ? 1.0f : min(fresnel_schlick(cosi, 0.02f) + 0.1f, 1.0f);
			if (depth == 0) { px.albedo = 1; through = true; }
			if (rnd(rng) < F || transmissions >= 4)
			{
				float3 nd = reflect(d, sh.n);
				if (dot(nd, sh.gn) < 0) nd = reflect(d, sh.gn);
				if (sh.roughness > 0.02f)
				{
					float3 jit = cone_sample(rng, nd, cos(sh.roughness * 0.5f));
					if (dot(jit, sh.gn) > 0) nd = jit;
				}
				o = sh.pos + sh.gn * RAY_EPS; d = nd;
			}
			else
			{
				float a = sh.alpha;
				beta *= (1 - a) + a * sh.albedo;
				o = sh.pos - sh.gn * RAY_EPS;
				transmissions++;
			}
			specular = true;
			if (transmissions + depth > (int)bounces + 4) break;
			continue;
		}

		float3 Ld, Ls;
		direct_lighting(sh, rng, true, Ld, Ls);
		if (depth == 0 && !through) L += Ld;
		else L += beta * sh.albedo * Ld;
		if (depth >= (int)bounces)
			break;

		// next direction
		float3 nd;
		bool metal = sh.metalness > 0.5f;
		if (metal)
		{
			nd = reflect(d, sh.n);
			if (sh.roughness > 0.02f)
				nd = cone_sample(rng, nd, cos(sh.roughness * sh.roughness * 1.2f));
			if (dot(nd, sh.gn) <= 0) nd = cosine_sample(rng, sh.n);
			specular = sh.roughness < 0.25f;
		}
		else
		{
			nd = cosine_sample(rng, sh.n);
			specular = false;
		}
		if (depth > 0 || through) beta *= sh.albedo;
		o = sh.pos + sh.gn * RAY_EPS;
		d = nd;
		depth++;
		if (depth >= 2)
		{
			float p = clamp(max(beta.x, max(beta.y, beta.z)), 0.1f, 0.95f);
			if (rnd(rng) > p) break;
			beta /= p;
		}
	}
	{
		float lum = luminance(L), lmax = 12.0f;
		if (lum > lmax) L *= lmax / lum;
	}
	px.color = L;
	return px;
}

//============================================================================
// translucent layer: particles and sprites
//
// Primary rays skip the billboard instance; one inline ray query then visits
// every billboard in front of the opaque hit (candidates are never committed,
// so the traversal continues through all of them) and composites them order
// independent: emission adds up, coverage attenuates what lies behind, the
// non emissive part (smoke, blood, dust) is lit once per pixel at its mean
// position.  The result goes into the emissive channel, which the denoiser
// leaves alone, so a flash is never smeared over time.
//============================================================================

// light arriving at a point in space: lightmap below, dynamic lights, sun
float3 particle_light(float3 pos)
{
	float3 L = g.ambient.rgb, lm;
	if (lightmap_below(pos, lm))
		L += lm;
	else
		L += sky_light_radiance(float3(0, 0, 1)) * 0.5f;
	StructuredBuffer<GpuLight> lights = Lights();
	[loop]
	for (uint i = g.counts.z; i < g.counts.x; i++)
	{
		GpuLight l = lights[i];
		float3 dd = float3(l.ox, l.oy, l.oz) - pos;
		float len = max(length(dd), 0.5f);
		if (len >= l.radius) continue;
		L += float3(l.cr, l.cg, l.cb) * (light_falloff(l, len) / 128.0f * g.scales.x);
	}
	if (g.sun_dir.w > 0 && g.scales.z > 0 && !occluded(pos, g.sun_dir.xyz, 1e6f, GMASK_SHADOW))
		L += g.sun_color.rgb * (g.scales.z * 0.5f);
	return L;
}

// (billboard_sample, one billboard hit, is in rt_common.hlsli: the rasterizer's
// billboard pass reads it too)

void apply_translucent(inout PixelOut px, float3 o, float3 d)
{
	float tmax = (px.depth > 0) ? px.depth / max(dot(d, g.cam_forward.xyz), 1e-4f) : 1e30f;
	RayDesc ray;
	ray.Origin = o; ray.Direction = d; ray.TMin = 0; ray.TMax = tmax;
	RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
	q.TraceRayInline(Scene, RAY_FLAG_NONE, GMASK_BILLBOARD, ray);
	float T = 1, asum = 0;
	float3 sumE = 0, sumE0 = 0, sumA = 0, posw = 0;
	int hits = 0;
	[loop]
	while (q.Proceed())
	{
		if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE)
			continue;
		uint rec;
		uint ti = gpu_tri_index(q.CandidateInstanceID(), q.CandidateGeometryIndex(), q.CandidatePrimitiveIndex(), rec);
		float3 e, a;
		float cov, emit;
		if (billboard_sample(ti, q.CandidateTriangleBarycentrics(), e, a, cov, emit))
		{
			float wl = cov * (1 - emit);
			// covering layers: emission weighted by coverage, normalized below so that
			// a stack never exceeds one fully covering layer; additive sprites just add
			if (cov > 0) sumE += e * cov; else sumE0 += e;
			sumA += a * wl;
			posw += (o + d * q.CandidateTriangleRayT()) * cov;
			T *= 1 - cov;
			asum += cov;
			hits++;
		}
		// never committed: the query keeps going through every billboard
	}
	if (hits == 0)
		return;
	float3 lit = 0;
	if (asum > 1e-4f)
	{
		float kn = (1 - T) / asum;
		sumE *= kn;
		if (any(sumA > 0))
			lit = (sumA * kn) * particle_light(posw / asum);
	}
	px.emissive = px.emissive * T + sumE + sumE0 + lit;
	px.albedo *= T;
}

#ifdef RT_RASTER
//============================================================================
// rasterization mode (rt_mode 3, the Vulkan backend; compiled with RT_RASTER as
// the kernel that shades what the GPU drew, see raster.hlsl)
//
// What a pixel shows is known: the triangle the GPU drew there.  Its light is
// the map's own: the lightmaps (with their styles), for an entity without them
// what the software renderer gives it (R_LightPoint, see GpuInstance), and the
// dynamic lights on top, unshadowed, as the software renderer adds them to its
// lightmaps.  No ray is cast.
//============================================================================
float3 raster_light(ShadePoint sh, float3 opos)
{
	float3 L = 0, lm;
	if (g.misc2.z == 0)
		L = 1;						// a map without light data is fully lit
	else if (sh.surf >= 0)
	{
		if (sample_lightmap(sh.surf, opos, lm))
			L = lm;
	}
	else
	{
		GpuInstance inst = Instances()[sh.inst];
		L = inst.light + inst.shade * max(dot(sh.n, float3(1, 0, 0)), 0.0f);
	}
	L *= g.scales.x;
	Rng rng;
	rng.state = 1;
	StructuredBuffer<GpuLight> lights = Lights();
	[loop]
	for (uint i = g.counts.z; i < g.counts.x; i++)
	{
		float3 rad, dir;
		float dist;
		if (eval_light(lights[i], sh, rng, false, rad, dir, dist))
			L += rad;
	}
	return L + g.ambient.rgb;
}

// Where the ray o + t * d meets the plane of an arena triangle as an instance record
// shows it: the weights of the triangle's second and third vertex.  The rasterizer says
// which triangle a pixel shows; where on it, is worked out here as the tracer's
// intersection works it out (the GPU's own interpolation is coarser than a texel on a
// wall that fills the screen).
float2 tri_bary(uint ti, uint rec, float3 o, float3 d)
{
	GpuInstance inst = Instances()[rec];
	GpuTri t = Tris()[ti];
	StructuredBuffer<GpuVertex> verts = Vertices();
	GpuVertex v0 = verts[t.v0], v1 = verts[t.v1], v2 = verts[t.v2];
	float3 p0 = float3(v0.px, v0.py, v0.pz);
	float3 e1 = float3(v1.px, v1.py, v1.pz) - p0, e2 = float3(v2.px, v2.py, v2.pz) - p0;
	// (in the space of the mesh, where the vertices are)
	float3 oo = transform_point(inst.inv0, inst.inv1, inst.inv2, o);
	float3 od = transform_dir(inst.inv0, inst.inv1, inst.inv2, d);
	float3 pvec = cross(od, e2);
	float det = dot(e1, pvec);
	if (abs(det) < 1e-12f)
		return float2(1.0f / 3.0f, 1.0f / 3.0f);		// seen edge on
	float3 tvec = oo - p0;
	float u = dot(tvec, pvec) / det;
	float v = dot(od, cross(tvec, e1)) / det;
	// (the middle of the pixel can lie a hair outside the triangle that covers it)
	u = clamp(u, 0.0f, 1.0f);
	v = clamp(v, 0.0f, 1.0f - u);
	return float2(u, v);
}

PixelOut shade_raster(uint ti, uint rec, float3 o, float3 d)
{
	PixelOut px = (PixelOut)0;
	float3 opos;
	ShadePoint sh = shade_tri(ti, rec, tri_bary(ti, rec, o, d), d, opos);
	if (sh.flags & GTF_SKY) { write_sky(px, d); return px; }
	write_primary(px, sh);

	// debug views (those of the tracer that need no ray)
	uint dbg = g.flags.w;
	if (dbg > 0)
	{
		float3 c = sh.albedo;
		if (dbg == 2) c = sh.n * 0.5f + 0.5f;
		else if (dbg == 4) { c = 0; if (sh.surf >= 0) sample_lightmap(sh.surf, opos, c); }
		else if (dbg == 5) c = raster_light(sh, opos);
		else if (dbg == 6) c = px.depth / 2048.0f;
		else if (dbg == 7) c = float3((sh.inst & 1) ? 1 : 0.2f, (sh.inst & 2) ? 1 : 0.2f, (sh.inst & 4) ? 1 : 0.2f);
		px.emissive = c; px.albedo = 0; px.color = 0;
		return px;
	}

	// liquids: the software renderer's, opaque and unlit, the texture turbulent
	// (D_DrawTurbulent8Span: each coordinate swings by 8 texels with the other one)
	if (sh.flags & GTF_LIQUID)
	{
		float time = g.misc.x * 0.001f;
		float2 uv = sh.uv + 8.0f * sin(sh.uv.yx * 0.125f + time);
		float3 alb, em;
		bool opaque;
		sample_material(sh.mat, uv, alb, em, opaque);
		// (lava and teleporters are materials that emit; water and slime show their texture)
		px.emissive = ((sh.flags & GTF_LAVA) || any(em > 0.0f)) ? em + alb : alb;
		px.albedo = 0;
		px.color = 0;
		return px;
	}

	px.color = raster_light(sh, opos);
	return px;
}

// The translucent layer of a pixel, as the rasterizer has added it up (see
// billboard_ps in raster.hlsl): the sums apply_translucent makes along its ray.  What
// is not emissive is lit by the light of the surface behind it (no ray is cast to find
// the floor below).
void resolve_translucent(inout PixelOut px, float4 a, float4 b, float4 c)
{
	float asum = a.a, T = b.a;
	if (asum <= 1e-4f && !any(c.rgb > 0.0f))
		return;
	float3 sumE = 0, lit = 0;
	if (asum > 1e-4f)
	{
		float kn = (1 - T) / asum;
		sumE = a.rgb * kn;
		lit = (b.rgb * kn) * (px.depth > 0 ? px.color : float3(1, 1, 1));
	}
	else
		T = 1;
	px.emissive = px.emissive * T + sumE + c.rgb + lit;
	px.albedo *= T;
}

// What the GPU drew at render pixel px of the w x h view, shaded: the G-buffer of the pixel,
// with the translucent layer on it
PixelOut raster_pixel(uint2 px, uint w, uint h)
{
	RWTexture2D<uint2> visibility = ResourceDescriptorHeap[g.raster.x];

	// the direction of the tracer's ray through the middle of the pixel
	float sx = ((px.x + 0.5f) / w) * 2.0f - 1.0f;
	float sy = 1.0f - ((px.y + 0.5f) / h) * 2.0f;
	float3 d = normalize(g.cam_forward.xyz + g.cam_right.xyz * (sx * g.cam_forward.w) + g.cam_up.xyz * (sy * g.cam_right.w));
	uint2 v = visibility[px];
	PixelOut p = (PixelOut)0;
	if (v.y == 0)
		write_sky(p, d);
	else
		p = shade_raster(v.x, v.y - 1u, g.cam_org.xyz, d);
	if (g.flags.w == 0 && (g.misc3.z & 2u) == 0)
	{
		// the layer images where a billboard was drawn: 24 bytes a pixel that every pixel read
		// before (at 3840x2160 more than the rest of the kernel), where the tiles say so alone
		// (misc3.w: the tiles billboard_ps marked with this frame's mark, misc3.x)
		bool layers = true;
		if (g.misc3.w != 0)
		{
			RWTexture2D<uint> tiles = ResourceDescriptorHeap[g.misc3.w];
			layers = tiles[px >> 3] == g.misc3.x;
		}
		if (layers)
		{
			RWTexture2D<float4> layerA = ResourceDescriptorHeap[g.raster.y];
			RWTexture2D<float4> layerB = ResourceDescriptorHeap[g.raster.z];
			RWTexture2D<float4> layerC = ResourceDescriptorHeap[g.raster.w];
			resolve_translucent(p, layerA[px], layerB[px], layerC[px]);
		}
	}
	return p;
}

// A lean frame's lit color of a pixel: the picture put together as the composite would do
// it from the G-buffer (lit_sample), fog and all
float3 raster_lit(PixelOut p)
{
	float3 c = p.color * p.albedo + p.emissive;
	if (g.fog.x > 0)
	{
		float fd = g.fog.x * (1.0f / 64.0f) * (p.depth > 0 ? p.depth : 1024.0f);
		float f = saturate(exp(-fd * fd));
		c = c * f + g.fog.yzw * (1 - f);
	}
	return c;
}

#ifndef RT_RASTER_FINAL
// one thread per pixel: the G-buffer of what the GPU drew there
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	uint2 px = id.xy;
	uint w = g.res.x, h = g.res.y;
	if (px.x >= w || px.y >= h)
		return;

	RWTexture2D<float4> outColor = ResourceDescriptorHeap[g.heap5.x];
	PixelOut p = raster_pixel(px, w, h);
	if ((g.misc3.z & 1u) != 0)
	{
		// A lean frame: nothing but the composite reads it (no network, no generated frames, no
		// upscaler), so only the lit color is written: 8 bytes a pixel instead of 60.
		outColor[px] = float4(raster_lit(p), 1);
		if ((g.misc3.z & 4u) != 0)
		{	// (the flames, flame.hlsl, compare where their rays cross them with the view depth)
			RWTexture2D<float4> outNormalDepth = ResourceDescriptorHeap[g.heap5.w];
			outNormalDepth[px] = float4(p.normal, p.depth);
		}
		return;
	}
	RWTexture2D<float4> outAlbedo = ResourceDescriptorHeap[g.heap5.y];
	RWTexture2D<float4> outEmissive = ResourceDescriptorHeap[g.heap5.z];
	RWTexture2D<float4> outNormalDepth = ResourceDescriptorHeap[g.heap5.w];
	RWTexture2D<float4> outWpos = ResourceDescriptorHeap[g.heap6.x];
	RWTexture2D<uint> outObj = ResourceDescriptorHeap[g.heap6.y];
	outColor[px] = float4(p.color, 1);
	outAlbedo[px] = float4(p.albedo, 1);
	outEmissive[px] = float4(p.emissive, 1);
	outNormalDepth[px] = float4(p.normal, p.depth);
	outWpos[px] = float4(p.wpos, 1);
	outObj[px] = p.objid;
}

#else
//============================================================================
// The rasterizer's lean frame in one pass (RT_RASTER_FINAL): what the shading kernel above,
// flame_resolve (flame.hlsl) and the composite (composite.hlsl) do one after the other, a
// thread for every pixel of the window: the 2D layer, or under it the view's pixel shaded,
// the flames' light added and the heat haze applied, tone mapped and tinted.  The lit color
// never goes to memory (at 3840x2160 its image, 66 MB, was written and read again every
// frame), nor does what the flames make of it.  The backends take it where the composite would only
// put the lit color of a view of the render size under the 2D layer: no upscaler, network or
// generated frames, no underwater warp, no debug view.  The lit color is rounded to half
// floats where the image it went into had them, so the picture is the three passes' own.
//============================================================================
#include "view.hlsli"
#include "flame_common.hlsli"

struct FinalArgs
{
	uint	pad;
	float	haze;		// rt_flame_haze: the largest shift, in pixels of a 1080 line view
	float	time;		// seconds
	float	thick;		// the length of the ray in the fire that shifts by all of it
	uint	acc;		// heap slots of the images flame_ps drew (0: no flame in front of the camera),
	uint	span;
	uint	origin;		// ... within this rectangle of the view: its first pixel (x | y << 16),
	uint	end;		// ... and the pixel after its last (x | y << 16)
};
RT_PASS_CONSTANTS ConstantBuffer<FinalArgs> fin : register(b1);

float3 half_round(float3 c)
{
	return f16tof32(f32tof16(c));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	uint2 px = id.xy;
	uint sw = g.res2.z, shh = g.res2.w;
	if (px.x >= sw || px.y >= shh)
		return;
	RWTexture2D<float4> final = ResourceDescriptorHeap[g.heap8.x];
	Texture2D<uint> overlay = ResourceDescriptorHeap[g.heap4.w];
	uint idx = overlay.Load(int3(px, 0));
	uint vx = g.res.z, vy = g.res.w, vw = g.res2.x, vh = g.res2.y;
	bool inview = px.x >= vx && px.y >= vy && px.x < vx + vw && px.y < vy + vh;
	float3 c;
	if (idx == 255 && inview)
	{
		// (the view is of the render size: its pixel is the render pixel)
		uint w = g.res.x, h = g.res.y;
		uint2 rp = px - uint2(vx, vy);
		uint2 q = rp;
		bool flamed = false;
		float3 fire = 0;
		if (fin.acc != 0 && rp.x >= (fin.origin & 0xffffu) && rp.y >= (fin.origin >> 16) && rp.x < (fin.end & 0xffffu) && rp.y < (fin.end >> 16))
		{
			fire = flame_light(rp, w, h, fin.acc, fin.span, fin.haze, fin.time, fin.thick, q);
			flamed = true;
		}
		c = half_round(raster_lit(raster_pixel(q, w, h)));
		if (flamed)
			c = half_round(c + fire);
		c = tonemap(c);
		// palette color shift (water, lava, damage, bonus, powerups), as the composite does it
		c = saturate(c * g.blend_scale.rgb + g.blend_add.rgb);
	}
	else
	{
		c = to_srgb(Palette()[idx].rgb);
		c = saturate(c * g.blend_scale.rgb + g.blend_add.rgb);
	}
	final[px] = float4(c, 1);
}
#endif	// RT_RASTER_FINAL

#else
//============================================================================
// ray generation (one thread per pixel in both variants)
//============================================================================
#ifdef RT_INLINE
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	uint2 px = id.xy;
#else
[shader("raygeneration")]
void RayGen()
{
	uint2 px = DispatchRaysIndex().xy;
#endif
	uint w = g.res.x, h = g.res.y;
	if (px.x >= w || px.y >= h)
		return;

	RWTexture2D<float4> outColor = ResourceDescriptorHeap[g.heap5.x];
	RWTexture2D<float4> outAlbedo = ResourceDescriptorHeap[g.heap5.y];
	RWTexture2D<float4> outEmissive = ResourceDescriptorHeap[g.heap5.z];
	RWTexture2D<float4> outNormalDepth = ResourceDescriptorHeap[g.heap5.w];
	RWTexture2D<float4> outWpos = ResourceDescriptorHeap[g.heap6.x];
	RWTexture2D<uint> outObj = ResourceDescriptorHeap[g.heap6.y];

	uint spp = max(g.frame.y, 1u);
	bool jitter = (g.misc.y != 0) || (g.misc.z != 0) || spp > 1;
	PixelOut acc = (PixelOut)0;
	[loop]
	for (uint s = 0; s < spp; s++)
	{
		Rng rng = rng_init(px, g.frame.x, s);
		float jx = 0.5f, jy = 0.5f;
		if (jitter) { jx = rnd(rng); jy = rnd(rng); }
		float sx = ((px.x + jx) / w) * 2.0f - 1.0f;
		float sy = 1.0f - ((px.y + jy) / h) * 2.0f;
		float3 d = normalize(g.cam_forward.xyz + g.cam_right.xyz * (sx * g.cam_forward.w) + g.cam_up.xyz * (sy * g.cam_right.w));
		PixelOut p;
		if (g.frame.w != 0) p = trace_pt(g.cam_org.xyz, d, rng);
		else p = trace_rt(g.cam_org.xyz, d, rng);
		if (g.flags.w == 0)
			apply_translucent(p, g.cam_org.xyz, d);
		if (s == 0) acc = p;
		else { acc.color += p.color; acc.emissive += p.emissive; }
	}
	if (spp > 1)
	{
		acc.color /= spp;
		acc.emissive /= spp;
	}
	outColor[px] = float4(acc.color, 1);
	outAlbedo[px] = float4(acc.albedo, 1);
	outEmissive[px] = float4(acc.emissive, 1);
	outNormalDepth[px] = float4(acc.normal, acc.depth);
	outWpos[px] = float4(acc.wpos, 1);
	outObj[px] = acc.objid;
}
#endif	// RT_RASTER
