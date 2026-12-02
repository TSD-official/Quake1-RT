// RTQuake - the tracer of the Metal backend: one compute thread per pixel runs
// the whole path (ray tracing mode: direct light with shadow rays and lightmap
// indirect; path tracing mode: unidirectional path tracing with next event
// estimation).  Every ray is an intersection query against the instance
// acceleration structure; shading is data driven through the scene's buffers.
//
// And the rasterizer of rt_mode 3 (at the end of the file), which reads the same
// scene with the same functions but casts no ray: the GPU draws the triangles,
// and a pixel's light is the map's lightmaps.
//
// This is dxr/shaders/rt_common.hlsli and pathtrace.hlsl (its compute variant,
// RT_INLINE) in the Metal Shading Language.  What differs is how the scene
// arrives: an argument buffer (SceneArgs) holds the addresses of the scene's
// buffers, the acceleration structure and the sky's textures, and points at the
// table of material textures; the tracer's functions are members of a structure
// (RT) that holds the frame constants and that scene.

#include "rt_common.h"
#include <metal_raytracing>
using namespace raytracing;

struct TexRef
{
	texture2d<float>	tex;
};

// (mtl_backend.mm writes this layout: 8 bytes a member)
struct SceneArgs
{
	const device GpuVertex		*vertices;
	const device GpuTri			*tris;
	const device GpuMesh		*meshes;
	const device GpuInstance	*instances;
	const device GpuMaterial	*materials;
	const device GpuLight		*lights;
	const device int			*lightlists;
	const device GpuSurf		*surfs;
	const device uint			*lightdata;			// the lightmap samples, in words
	const device uint			*lightdata_rgb;		// colored lightmaps (.lit), or the gray ones again
	const device float4			*palette;			// linear
	const device TexRef			*textures;			// by material texture index
	instance_acceleration_structure accel;
	texture2d<float>			sky[6];
	texture2d<uint>				sky_solid;
	texture2d<uint>				sky_alpha;
};

struct Rng { uint state; };

struct ShadePoint
{
	float3	pos;
	float3	opos;		// ... in the space of its mesh (where a brush model's lightmaps are laid out)
	float3	n;
	float3	gn;
	float3	albedo;
	float3	emissive;
	uint	mat;
	uint	flags;
	int		surf;
	uint	inst;
	int		lightlist;
	float2	uv;
	float	roughness;
	float	metalness;
	float	alpha;
	bool	backface;
};

struct HitInfo
{
	float	t;
	float2	bary;
	uint	inst;		// the instance's user id (record index | special bit)
	uint	prim;
	uint	geom;
};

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

constant int vec_to_st[6][3] = { {-2,3,1}, {2,3,-1}, {1,3,2}, {-1,3,-2}, {-2,-1,3}, {-2,1,-3} };

#define SHADOW_VISIBLE	0
#define SHADOW_STATIC	1
#define SHADOW_DYNAMIC	2

#define MAX_KEEP	8

typedef intersection_query<instancing, triangle_data> Query;

struct RT
{
	constant FrameConstants	&g;
	constant SceneArgs		&S;

	//============================================================================
	// random numbers (PCG)
	//============================================================================
	uint pcg_next (Rng &r) const
	{
		uint state = r.state;
		r.state = r.state * 747796405u + 2891336453u;
		uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
		return (word >> 22u) ^ word;
	}

	float rnd (Rng &r) const { return (pcg_next (r) >> 8) * (1.0f / 16777216.0f); }

	Rng rng_init (uint2 px, uint frameidx, uint smp) const
	{
		Rng r;
		r.state = (px.y * 65536u + px.x) * 0x9E3779B9u + frameidx * 0x85EBCA6Bu + smp * 0xC2B2AE35u + 1u;
		pcg_next (r);
		return r;
	}

	//============================================================================
	// math helpers
	//============================================================================
	float3 transform_point (float4 r0, float4 r1, float4 r2, float3 p) const
	{
		return float3 (dot (r0.xyz, p) + r0.w, dot (r1.xyz, p) + r1.w, dot (r2.xyz, p) + r2.w);
	}

	float3 transform_dir (float4 r0, float4 r1, float4 r2, float3 d) const
	{
		return float3 (dot (r0.xyz, d), dot (r1.xyz, d), dot (r2.xyz, d));
	}

	void basis (float3 n, float3 &t, float3 &b) const
	{
		float3 a = abs (n.x) > 0.9f ? float3 (0, 1, 0) : float3 (1, 0, 0);
		b = normalize (cross (n, a));
		t = cross (b, n);
	}

	float3 cosine_sample (Rng &r, float3 n) const
	{
		float r1 = rnd (r), r2 = rnd (r);
		float rad = sqrt (r1), phi = 2 * PI * r2;
		float3 t, b;
		basis (n, t, b);
		return t * (rad * cos (phi)) + b * (rad * sin (phi)) + n * sqrt (max (0.0f, 1 - r1));
	}

	float3 cone_sample (Rng &r, float3 axis, float cos_max) const
	{
		float r1 = rnd (r), r2 = rnd (r);
		float cz = 1.0f - r1 * (1.0f - cos_max);
		float sz = sqrt (max (0.0f, 1 - cz*cz)), phi = 2 * PI * r2;
		float3 t, b;
		basis (axis, t, b);
		return t * (sz * cos (phi)) + b * (sz * sin (phi)) + axis * cz;
	}

	float fresnel_schlick (float cosi, float f0) const
	{
		float x = saturate (1.0f - cosi);
		float x2 = x * x;
		return f0 + (1.0f - f0) * x2 * x2 * x;
	}

	//============================================================================
	// materials
	//============================================================================
	// the texture index is clamped to the material count (g.misc2.w): a stale or
	// out of range index would select an entry of the table that was never written
	texture2d<float> mat_texture (uint tex) const
	{
		return S.textures[tex < g.misc2.w ? tex : 0].tex;
	}

	uint material_animated (uint mat, uint alternate, uint timems) const
	{
		GpuMaterial m = S.materials[mat];
		if (alternate != 0 && m.alt_anims >= 0)
		{
			mat = (uint)m.alt_anims;
			m = S.materials[mat];
		}
		if (m.anim_total <= 0)
			return mat;
		int reletive = (int)((timems / 100u) % (uint)m.anim_total);
		for (int i = 0; i < 16; i++)
		{
			if (m.anim_min <= reletive && m.anim_max > reletive)
				break;
			if (m.anim_next < 0)
				break;
			mat = (uint)m.anim_next;
			m = S.materials[mat];
		}
		return mat;
	}

	// albedo (linear), emissive radiance, opaque flag
	void sample_material (uint mat, float2 uv, float3 &albedo, float3 &emissive, bool &opaque) const
	{
		GpuMaterial m = S.materials[mat];
		texture2d<float> tex = mat_texture (m.tex);
		int mw = max ((int)m.width, 1), mh = max ((int)m.height, 1);	// never a modulo by zero on stale data
		float2 size = float2 (mw, mh);
		// alpha channel: 1.0 opaque, 254/255 emissive, 0 hole (point lookup for the flag)
		int2 ip = int2 (floor (uv));
		ip.x = ip.x % mw; if (ip.x < 0) ip.x += mw;
		ip.y = ip.y % mh; if (ip.y < 0) ip.y += mh;
		float4 texel = tex.read (uint2 (ip));
		float4 c = texel;
		if (g.ambient.w > 0 && m.width > 1)
			c = tex.sample (g_linearWrap, uv / size, level (0));
		uint a8 = (uint)round (texel.a * 255.0f);
		opaque = a8 != 0;
		if (a8 == 254 || (m.flags & GMF_FULLBRIGHT))
		{
			float k = m.emissive * g.scales.y;
			emissive = c.rgb * k * m.ecolor.rgb;
			albedo = c.rgb * m.tint.rgb * 0.5f;
		}
		else
		{
			emissive = 0;
			albedo = c.rgb * m.tint.rgb;
		}
	}

	bool alpha_test (uint mat, float2 uv) const
	{
		GpuMaterial m = S.materials[mat];
		texture2d<float> tex = mat_texture (m.tex);
		int mw = max ((int)m.width, 1), mh = max ((int)m.height, 1);
		int2 ip = int2 (floor (uv));
		ip.x = ip.x % mw; if (ip.x < 0) ip.x += mw;
		ip.y = ip.y % mh; if (ip.y < 0) ip.y += mh;
		return tex.read (uint2 (ip)).a > 0.001f;
	}

	// alpha test of an arena triangle at the hit barycentrics (alpha tested geometry)
	bool alpha_test_tri (uint ti, float2 b) const
	{
		GpuTri t = S.tris[ti];
		GpuVertex v0 = S.vertices[t.v0], v1 = S.vertices[t.v1], v2 = S.vertices[t.v2];
		float w = 1 - b.x - b.y;
		float2 uv = float2 (v0.u, v0.v) * w + float2 (v1.u, v1.v) * b.x + float2 (v2.u, v2.v) * b.y;
		return alpha_test (t.matflags & 0xffff, uv);
	}

	//============================================================================
	// triangle access
	//============================================================================
	// resolves the arena triangle index from what an intersection says: the instance's
	// user id, the geometry of its acceleration structure and the triangle in it.  A
	// mesh part has an opaque geometry (0) and an alpha tested one (1); a part without
	// opaque triangles has the alpha tested one alone, and nOpaque is 0 then.
	uint gpu_tri_index (uint instanceId, uint geomIndex, uint primIndex, uint &instRecord) const
	{
		instRecord = instanceId & 0x7fffffu;
		GpuInstance inst = S.instances[instRecord];
		GpuMesh mesh = S.meshes[inst.mesh];
		uint base = mesh.triOffset;
		if (instanceId & GINST_SPECIAL_BIT)
			return base + mesh.nOpaque + mesh.nAlpha + primIndex;
		if (geomIndex == 1)
			return base + mesh.nOpaque + primIndex;
		return base + primIndex;
	}

	//============================================================================
	// sky
	//============================================================================
	float3 sample_skybox (float3 dir) const
	{
		float3 av = abs (dir);
		int axis;
		if (av.x > av.y && av.x > av.z) axis = (dir.x < 0) ? 1 : 0;
		else if (av.y > av.z && av.y > av.x) axis = (dir.y < 0) ? 3 : 2;
		else axis = (dir.z < 0) ? 5 : 4;
		int j = vec_to_st[axis][2];
		float dv = (j > 0) ? dir[j-1] : -dir[-j-1];
		dv = max (dv, 1e-6f);
		j = vec_to_st[axis][0];
		float s = (j < 0) ? -dir[-j-1] / dv : dir[j-1] / dv;
		j = vec_to_st[axis][1];
		float t = (j < 0) ? -dir[-j-1] / dv : dir[j-1] / dv;
		s = (s + 1) * 0.5f;
		t = 1.0f - (t + 1) * 0.5f;
		return S.sky[axis].sample (g_linearWrap, float2 (s, t), level (0)).rgb;
	}

	float3 sample_classic_sky (float3 dir) const
	{
		float3 d = float3 (dir.x, dir.y, dir.z * 3);
		float len = max (length (d), 1e-6f);
		len = 6 * 63 / len;
		d.xy *= len;
		float time = g.misc.x * 0.001f;
		float speed = time * 8, speed2 = time * 16;
		float s = (speed2 + d.x) * (1.0f / 128), t = (speed2 + d.y) * (1.0f / 128);
		int x = ((int)floor (s * 128)) & 127, y = ((int)floor (t * 128)) & 127;
		uint idx = S.sky_alpha.read (uint2 (x, y)).r;
		if (idx == 0)
		{
			s = (speed + d.x) * (1.0f / 128); t = (speed + d.y) * (1.0f / 128);
			x = ((int)floor (s * 128)) & 127; y = ((int)floor (t * 128)) & 127;
			idx = S.sky_solid.read (uint2 (x, y)).r;
		}
		return S.palette[idx & 255].rgb;
	}

	// what a primary ray sees
	float3 sample_sky (float3 dir) const
	{
		float3 c;
		if (g.sky_color.w > 0) c = sample_skybox (dir);
		else if (g.ground_color.w > 0) c = sample_classic_sky (dir);
		else c = float3 (0.3f, 0.4f, 0.6f);
		return c * g.scales2.x;
	}

	// what illuminates surfaces
	float3 sky_light_radiance (float3 dir) const
	{
		float scale = g.scales.w;
		float3 sky = g.sky_color.rgb, ground = g.ground_color.rgb;
		if (any (sky > 0.0f) || any (ground > 0.0f))
		{
			if (dir.z >= 0 || !any (ground > 0.0f)) return sky * scale;
			return ground * scale;
		}
		if (g.sky_color.w > 0)
			return g.sky_avg.rgb * scale;
		return float3 (0.25f, 0.3f, 0.4f) * scale;
	}

	//============================================================================
	// lightmaps
	//============================================================================
	float lm_sample_gray (int idx) const
	{
		uint word = S.lightdata[idx >> 2];
		return (float)((word >> ((idx & 3) * 8)) & 0xff);
	}

	float3 lm_sample_rgb (int idx) const
	{
		int byteofs = idx * 3;
		uint w0 = S.lightdata_rgb[byteofs >> 2];
		uint w1 = S.lightdata_rgb[(byteofs >> 2) + 1];
		uint shift = (byteofs & 3) * 8;
		uint lo = (shift == 0) ? w0 : ((w0 >> shift) | (w1 << (32 - shift)));
		return float3 (lo & 0xff, (lo >> 8) & 0xff, (lo >> 16) & 0xff);
	}

	bool sample_lightmap (int surfidx, float3 pos, float3 &outc) const
	{
		outc = 0;
		if (g.misc2.z == 0)
			return false;
		GpuSurf s = S.surfs[surfidx];
		if (s.lightofs < 0)
			return false;
		float ls = dot (pos, s.vec0.xyz) + s.vec0.w - s.tmin0;
		float lt = dot (pos, s.vec1.xyz) + s.vec1.w - s.tmin1;
		int smax = (s.ext0 >> 4) + 1, tmax = (s.ext1 >> 4) + 1;
		float fs = clamp (ls / 16.0f, 0.0f, (float)(smax - 1)), ft = clamp (lt / 16.0f, 0.0f, (float)(tmax - 1));
		int x0 = (int)fs, y0 = (int)ft;
		int x1 = min (x0 + 1, smax - 1), y1 = min (y0 + 1, tmax - 1);
		float fx = fs - x0, fy = ft - y0;
		int size = smax * tmax;
		bool rgb = g.misc3.x != 0;
		for (int i = 0; i < 4; i++)
		{
			uint style = (s.styles >> (i * 8)) & 0xff;
			if (style == 255) break;
			float scale = g.lightstyles[(style / 4) & 15][style & 3] / 128.0f;
			int base = s.lightofs + i * size;
			if (rgb)
			{
				float3 p00 = lm_sample_rgb (base + y0*smax + x0), p10 = lm_sample_rgb (base + y0*smax + x1);
				float3 p01 = lm_sample_rgb (base + y1*smax + x0), p11 = lm_sample_rgb (base + y1*smax + x1);
				outc += scale * mix (mix (p00, p10, fx), mix (p01, p11, fx), fy);
			}
			else
			{
				float v00 = lm_sample_gray (base + y0*smax + x0), v10 = lm_sample_gray (base + y0*smax + x1);
				float v01 = lm_sample_gray (base + y1*smax + x0), v11 = lm_sample_gray (base + y1*smax + x1);
				outc += scale * mix (mix (v00, v10, fx), mix (v01, v11, fx), fy);
			}
		}
		return true;
	}

	//============================================================================
	// lights
	//============================================================================
	float light_falloff (GpuLight l, float dist) const
	{
		float light = l.intensity, atten = l.atten > 0 ? l.atten : 1.0f, r;
		if (g.scales2.w > 0)
		{
			float refd = max (light / atten * 0.5f, 32.0f);
			return light * 0.5f * (refd * refd) / (dist * dist + 1.0f);
		}
		switch (l.falloff)
		{
		default:
		case 0: r = light - dist * atten; break;
		case 1: r = light / (dist / 128.0f * atten); break;
		case 2: r = light / ((dist / 128.0f) * (dist / 128.0f) * atten); break;
		case 3:
		case 4: r = light; break;
		case 5: { float d = dist / 128.0f + 1.0f; r = light / (d * d * atten); } break;
		}
		return clamp (r, 0.0f, light);
	}

	// unshadowed contribution of a light; returns false if none
	bool eval_light (GpuLight l, const ShadePoint &sh, Rng &rng, bool stochastic, float3 &rad, float3 &dir, float &dist) const
	{
		rad = 0; dir = 0; dist = 0;
		if (l.type == GLIGHT_TRI || l.type == GLIGHT_FLAME)
		{
			bool flame = l.type == GLIGHT_FLAME;
			uint tri = l.tri, count = 1;
			if (flame)
			{
				GpuInstance inst = S.instances[l.tri];
				GpuMesh mesh = S.meshes[inst.mesh];
				count = mesh.nOpaque + mesh.nAlpha + mesh.nSpecial;
				if (count == 0) return false;
				tri = mesh.triOffset + min((uint)(rnd(rng) * count), count - 1);
			}
			GpuTri t = S.tris[tri];
			GpuVertex v0 = S.vertices[t.v0], v1 = S.vertices[t.v1], v2 = S.vertices[t.v2];
			float3 p0 = float3(v0.px, v0.py, v0.pz), p1 = float3(v1.px, v1.py, v1.pz), p2 = float3(v2.px, v2.py, v2.pz);
			float3 normal = float3(l.dx, l.dy, l.dz);
			float area = l.area;
			uint mat = t.matflags & 0xffff;
			if (flame)
			{
				GpuInstance inst = S.instances[l.tri];
				p0 = transform_point(inst.xf0, inst.xf1, inst.xf2, p0);
				p1 = transform_point(inst.xf0, inst.xf1, inst.xf2, p1);
				p2 = transform_point(inst.xf0, inst.xf1, inst.xf2, p2);
				normal = cross(p1 - p0, p2 - p0);
				float twiceArea = length(normal);
				if (twiceArea < 1e-6f) return false;
				normal /= twiceArea;
				// Inverse PDF of uniform triangle + uniform surface sampling.
				area = 0.5f * twiceArea * count;
				mat = inst.skin;
			}
			float b0, b1, b2;
			if (stochastic)
			{
				float r1 = rnd(rng), r2 = rnd(rng), su = sqrt(r1);
				b0 = 1 - su; b1 = r2 * su; b2 = 1 - b0 - b1;
			}
			else b0 = b1 = b2 = 1.0f / 3;
			float3 p = p0 * b0 + p1 * b1 + p2 * b2;
			float3 d = p - sh.pos;
			float len = length(d);
			if (len < 1.0f) return false;
			d /= len;
			float cosr = dot(sh.n, d);
			if (cosr <= 0) return false;
			float cosl = -dot(normal, d);
			if (flame) cosl = abs(cosl);
			if (cosl <= 0) return false;
			float2 uv = float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * b1 + float2(v2.u, v2.v) * b2;
			float3 alb, em; bool op;
			sample_material(mat, uv, alb, em, op);
			float k = area * cosr * cosl / (PI * len * len);
			if (flame && l.style != 0) k *= g.lightstyles[(l.style / 4) & 15][l.style & 3];
			rad = em * k;
			dir = d;
			dist = len;
			return any(rad > 0.0f);
		}
		float3 d = float3 (l.ox, l.oy, l.oz) - sh.pos;
		if (stochastic && l.size > 0 && g.flags.x != 0)
		{
			float j0 = rnd (rng), j1 = rnd (rng), j2 = rnd (rng);
			d += (float3 (j0, j1, j2) * 2 - 1) * l.size;
		}
		float len = max (length (d), 0.5f);
		d /= len;
		if (len >= l.radius && l.falloff != 3) return false;
		float cosr = dot (sh.n, d);
		if (cosr <= 0) return false;
		float f = light_falloff (l, len);
		if (f <= 0) return false;
		if (l.style != 0)
			f *= g.lightstyles[(l.style / 4) & 15][l.style & 3];
		if (l.type == GLIGHT_SPOT)
		{
			float cd = -dot (float3 (l.dx, l.dy, l.dz), d);
			if (cd < l.cos_outer) return false;
			float spot = 1;
			if (l.cos_inner > l.cos_outer)
			{
				spot = saturate ((cd - l.cos_outer) / (l.cos_inner - l.cos_outer));
				spot = spot * spot * (3 - 2 * spot);
			}
			f *= spot;
		}
		float k = f / 128.0f * g.scales.x * cosr;
		rad = float3 (l.cr, l.cg, l.cb) * k;
		dir = d;
		dist = len;
		return true;
	}

	bool eval_sun (const ShadePoint &sh, Rng &rng, bool stochastic, float3 &rad, float3 &dir) const
	{
		rad = 0; dir = g.sun_dir.xyz;
		if (g.sun_dir.w <= 0 || g.scales.z <= 0) return false;
		if (stochastic && g.flags.x != 0)
		{
			float ang = max (g.sun_color.w, 0.25f);
			dir = cone_sample (rng, g.sun_dir.xyz, cos (ang * PI / 180.0f));
		}
		float cosr = dot (sh.n, dir);
		if (cosr <= 0) return false;
		rad = g.sun_color.rgb * (g.scales.z * cosr);
		return true;
	}

	//============================================================================
	// rays: intersection queries.  A query stops at every triangle of a geometry
	// that is not opaque (alpha tested textures) and asks; opaque geometry is
	// accepted by the hardware alone.
	//============================================================================
	intersection_params query_params (bool any_hit) const
	{
		intersection_params params;
		params.assume_geometry_type (geometry_type::triangle);
		params.force_opacity (forced_opacity::none);
		params.accept_any_intersection (any_hit);
		params.set_triangle_cull_mode (triangle_cull_mode::none);
		return params;
	}

	// shadow rays: 0 = visible, 1 = blocked by static world geometry, 2 = blocked by a dynamic object
	bool occluded (float3 o, float3 d, float tmax, uint mask) const
	{
		Query q;
		q.reset (ray (o, d, 0.0f, tmax), S.accel, mask, query_params (true));
		while (q.next ())
		{
			if (q.get_candidate_intersection_type () == intersection_type::triangle)
			{
				// alpha tested geometry: sample the texture
				uint rec;
				uint ti = gpu_tri_index (q.get_candidate_user_instance_id (), q.get_candidate_geometry_id (), q.get_candidate_primitive_id (), rec);
				if (alpha_test_tri (ti, q.get_candidate_triangle_barycentric_coord ()))
					q.commit_triangle_intersection ();
			}
		}
		return q.get_committed_intersection_type () == intersection_type::triangle;
	}

	// path tracing never separates static from dynamic occluders (Ls is unused
	// there), so a blocked ray costs one query instead of two
	int shadow_ray (const ShadePoint &sh, float3 dir, float dist, bool pathtrace) const
	{
		float3 o = sh.pos + sh.gn * RAY_EPS;
		if (!occluded (o, dir, dist - RAY_EPS, GMASK_SHADOW))
			return SHADOW_VISIBLE;
		if (pathtrace)
			return SHADOW_DYNAMIC;
		return occluded (o, dir, dist - RAY_EPS, GMASK_WORLD) ? SHADOW_STATIC : SHADOW_DYNAMIC;
	}

	HitInfo trace_closest (float3 o, float3 d, float tmax, uint mask) const
	{
		HitInfo h;
		h.t = -1; h.bary = 0; h.inst = 0; h.prim = 0; h.geom = 0;
		Query q;
		q.reset (ray (o, d, 0.0f, tmax), S.accel, mask, query_params (false));
		while (q.next ())
		{
			if (q.get_candidate_intersection_type () == intersection_type::triangle)
			{
				uint rec;
				uint ti = gpu_tri_index (q.get_candidate_user_instance_id (), q.get_candidate_geometry_id (), q.get_candidate_primitive_id (), rec);
				if (alpha_test_tri (ti, q.get_candidate_triangle_barycentric_coord ()))
					q.commit_triangle_intersection ();
			}
		}
		if (q.get_committed_intersection_type () == intersection_type::triangle)
		{
			h.t = q.get_committed_distance ();
			h.bary = q.get_committed_triangle_barycentric_coord ();
			h.inst = q.get_committed_user_instance_id ();
			h.prim = q.get_committed_primitive_id ();
			h.geom = q.get_committed_geometry_id ();
		}
		return h;
	}

	//============================================================================
	// direct lighting (same two strategies as the CPU integrator)
	//============================================================================
	void direct_lighting (const ShadePoint &sh, Rng &rng, bool pathtrace, float3 &L, float3 &Ls) const
	{
		L = 0; Ls = 0;
		// list lengths are capped by the scene builder (GMAX_LIST_LIGHTS); the clamp
		// keeps a stale list offset from turning into a loop over thousands of lights
		int n = (sh.lightlist >= 0) ? clamp (S.lightlists[sh.lightlist], 0, GMAX_LIST_LIGHTS) : 0;
		int ndl = (int)g.counts.x - (int)g.counts.z;
		int total = n + ndl;
		float3 rad, dir;
		float dist;

		// sun
		if (eval_sun (sh, rng, pathtrace || g.flags.x != 0, rad, dir))
		{
			int vis = shadow_ray (sh, dir, 1e6f, pathtrace);
			if (vis != SHADOW_STATIC) Ls += rad;
			if (vis == SHADOW_VISIBLE) L += rad;
		}
		if (total == 0)
			return;

		if (pathtrace)
		{
			int M = min (max ((int)g.counts.w, 1), total);
			float wsum = 0, cw = 0;
			float3 crad = 0, cdir = 0;
			float cdist = 0;
			int chosen = -1;
			for (int i = 0; i < M; i++)
			{
				int idx = min ((int)(rnd (rng) * total), total - 1);
				int li = idx < n ? S.lightlists[sh.lightlist + 1 + idx] : (int)g.counts.z + (idx - n);
				if (!eval_light (S.lights[li], sh, rng, true, rad, dir, dist))
					continue;
				float w = luminance (rad);
				wsum += w;
				if (rnd (rng) * wsum < w)
				{
					chosen = idx; cw = w; crad = rad; cdir = dir; cdist = dist;
				}
			}
			if (chosen >= 0 && cw > 0)
			{
				float k = (float)total * wsum / ((float)M * cw);
				if (shadow_ray (sh, cdir, cdist, true) == SHADOW_VISIBLE)
					L += crad * k;
			}
			return;
		}

		// deterministic: all lights, shadow rays for the strongest K (kept sorted, the
		// strongest first; a light that is pushed out is lit unshadowed)
		int K = min ((int)g.flags.y, MAX_KEEP);
		bool stochastic = g.flags.x != 0;
		float3 krad[MAX_KEEP], kdir[MAX_KEEP];
		float kdist[MAX_KEEP], klum[MAX_KEEP];		// klum < 0: empty slot
		bool kdyn[MAX_KEEP];
		for (int k = 0; k < MAX_KEEP; k++)
		{
			krad[k] = 0; kdir[k] = 0; kdist[k] = 0; klum[k] = -1; kdyn[k] = false;
		}
		for (int i = 0; i < total; i++)
		{
			int li = i < n ? S.lightlists[sh.lightlist + 1 + i] : (int)g.counts.z + (i - n);
			GpuLight l = S.lights[li];
			if (!eval_light (l, sh, rng, stochastic, rad, dir, dist))
				continue;
			float lum = luminance (rad);
			bool dyn = l.type == GLIGHT_DLIGHT;		// dynamic lights are not part of the lightmaps
			if (K <= 0)
			{
				L += rad;
				if (!dyn) Ls += rad;
				continue;
			}
			// the weakest kept light (slot K-1)
			float wlum = klum[K - 1]; float3 wrad = krad[K - 1]; bool wdyn = kdyn[K - 1];
			if (lum > wlum)
			{
				// the new light enters the kept set; the light it pushes out is lit unshadowed
				if (wlum >= 0)
				{
					L += wrad;
					if (!wdyn) Ls += wrad;
				}
				for (int k = K - 1; k >= 0; k--)
				{
					if (klum[k] < lum)
					{
						if (k > 0 && klum[k-1] < lum)
						{
							krad[k] = krad[k-1]; kdir[k] = kdir[k-1]; kdist[k] = kdist[k-1]; klum[k] = klum[k-1]; kdyn[k] = kdyn[k-1];
						}
						else
						{
							krad[k] = rad; kdir[k] = dir; kdist[k] = dist; klum[k] = lum; kdyn[k] = dyn;
						}
					}
				}
			}
			else
			{
				L += rad;
				if (!dyn) Ls += rad;
			}
		}
		for (int j = 0; j < K; j++)
		{
			if (klum[j] < 0)
				break;
			int vis = shadow_ray (sh, kdir[j], kdist[j], false);
			if (vis != SHADOW_STATIC && !kdyn[j]) Ls += krad[j];
			if (vis == SHADOW_VISIBLE) L += krad[j];
		}
	}

	//============================================================================
	// shading
	//============================================================================
	// the point of an arena triangle at barycentric weights (of its second and third
	// vertex), as an instance record shows it, seen along rayd
	ShadePoint shade_tri (uint ti, uint rec, float2 bary, float3 rayd) const
	{
		ShadePoint sh;
		GpuInstance inst = S.instances[rec];
		GpuTri t = S.tris[ti];
		GpuVertex v0 = S.vertices[t.v0], v1 = S.vertices[t.v1], v2 = S.vertices[t.v2];
		float u = bary.x, v = bary.y, w = 1 - u - v;
		float3 p0 = float3 (v0.px, v0.py, v0.pz), p1 = float3 (v1.px, v1.py, v1.pz), p2 = float3 (v2.px, v2.py, v2.pz);
		float3 opos = p0 * w + p1 * u + p2 * v;
		float3 gn = cross (p1 - p0, p2 - p0);
		uint flags = t.matflags >> 16;
		uint mat = t.matflags & 0xffff;

		sh.opos = opos;
		sh.pos = transform_point (inst.xf0, inst.xf1, inst.xf2, opos);
		sh.gn = normalize (transform_dir (inst.xf0, inst.xf1, inst.xf2, gn));
		if (flags & GTF_ALIAS)
		{
			float3 on = float3 (v0.nx, v0.ny, v0.nz) * w + float3 (v1.nx, v1.ny, v1.nz) * u + float3 (v2.nx, v2.ny, v2.nz) * v;
			sh.n = normalize (transform_dir (inst.xf0, inst.xf1, inst.xf2, on));
			if (dot (sh.n, sh.gn) < 0) sh.n = -sh.n;
		}
		else
			sh.n = sh.gn;
		sh.backface = false;
		if (dot (sh.gn, rayd) > 0)
		{
			sh.backface = true;
			sh.gn = -sh.gn; sh.n = -sh.n;
		}
		sh.uv = float2 (v0.u, v0.v) * w + float2 (v1.u, v1.v) * u + float2 (v2.u, v2.v) * v;
		if (flags & GTF_ALIAS)
			mat = inst.skin;
		else if (!(flags & GTF_SPRITE))
			mat = material_animated (mat, inst.flags & GINST_ALTANIM, g.misc.x);
		bool opaque;
		sample_material (mat, sh.uv, sh.albedo, sh.emissive, opaque);
		GpuMaterial m = S.materials[mat];
		sh.mat = mat;
		sh.roughness = m.roughness;
		sh.metalness = m.metalness;
		sh.alpha = m.alpha;
		sh.flags = flags;
		sh.surf = (t.surf == 0xffffffffu) ? -1 : (int)t.surf;
		sh.inst = rec;
		sh.lightlist = (inst.lightlist >= 0) ? inst.lightlist : ((sh.surf >= 0) ? S.surfs[sh.surf].lightlist : -1);
		return sh;
	}

	ShadePoint shade_hit (HitInfo h, float3 rayd) const
	{
		uint rec;
		uint ti = gpu_tri_index (h.inst, h.geom, h.prim, rec);
		return shade_tri (ti, rec, h.bary, rayd);
	}

	void write_sky (PixelOut &px, float3 dir) const
	{
		px.color = 0;
		px.albedo = 0;
		px.emissive = sample_sky (dir);
		px.normal = float3 (0, 0, 1);
		px.wpos = 0;
		px.depth = 0;
		px.objid = 0;
	}

	void write_primary (PixelOut &px, const ShadePoint &sh) const
	{
		px.albedo = sh.albedo;
		px.emissive = sh.emissive;
		px.normal = sh.n;
		px.wpos = sh.pos;
		px.depth = max (dot (sh.pos - g.cam_org.xyz, g.cam_forward.xyz), 1e-3f);
		px.objid = (uint)(S.instances[sh.inst].entity + 1);
	}

	bool lightmap_below (float3 pos, float3 &lm) const
	{
		lm = 0;
		HitInfo h = trace_closest (pos, float3 (0, 0, -1), 512, GMASK_WORLD | GMASK_BMODEL);
		if (h.t < 0) return false;
		uint rec;
		uint ti = gpu_tri_index (h.inst, h.geom, h.prim, rec);
		GpuTri t = S.tris[ti];
		if (t.surf == 0xffffffffu) return false;
		return sample_lightmap ((int)t.surf, float3 (pos.x, pos.y, pos.z - h.t), lm);
	}

	// secondary shading for reflections/transmission in ray tracing mode
	float3 shade_secondary (float3 o, float3 d, uint mask, Rng &rng) const
	{
		HitInfo h = trace_closest (o, d, 1e30f, mask);
		if (h.t < 0) return sample_sky (d);
		ShadePoint sh = shade_hit (h, d);
		if (sh.flags & GTF_SKY) return sample_sky (d);
		float3 L, Ls, lm, ind = 0;
		direct_lighting (sh, rng, false, L, Ls);
		if (sh.surf >= 0 && sample_lightmap (sh.surf, sh.pos, lm))
			ind = max (lm - Ls, 0.0f) * g.scales2.y;
		return sh.albedo * (L + ind) + sh.emissive;
	}

	//============================================================================
	// ray tracing mode
	//============================================================================
	PixelOut trace_rt (float3 o, float3 d, Rng &rng) const
	{
		PixelOut px = {};
		HitInfo h = trace_closest (o, d, 1e30f, GMASK_PRIMARY);
		if (h.t < 0) { write_sky (px, d); return px; }
		ShadePoint sh = shade_hit (h, d);
		if (sh.flags & GTF_SKY) { write_sky (px, d); return px; }
		write_primary (px, sh);

		// debug views
		uint dbg = g.flags.w;
		if (dbg > 0)
		{
			float3 c = 0;
			if (dbg == 1) c = sh.albedo;
			else if (dbg == 2) c = sh.n * 0.5f + 0.5f;
			else if (dbg == 3)
			{
				int n = sh.lightlist >= 0 ? S.lightlists[sh.lightlist] : -1;
				if (n < 0) c = float3 (1, 0, 0); else if (n == 0) c = float3 (0, 0, 1); else c = float3 (n / 128.0f, n / 32.0f, 0);
			}
			else if (dbg == 4) { if (sh.surf >= 0) sample_lightmap (sh.surf, sh.pos, c); }
			else if (dbg == 5) { float3 Ls; direct_lighting (sh, rng, false, c, Ls); }
			else if (dbg == 6) c = px.depth / 2048.0f;
			else if (dbg == 7) c = float3 ((sh.inst & 1) ? 1 : 0.2f, (sh.inst & 2) ? 1 : 0.2f, (sh.inst & 4) ? 1 : 0.2f);
			px.emissive = c; px.albedo = 0; px.color = 0;
			return px;
		}

		// liquids / mirrors
		if ((((sh.flags & GTF_LIQUID) && !(sh.flags & GTF_LAVA)) || (sh.flags & GTF_MIRROR)) && g.misc2.x != 0)
		{
			float cosi = max (-dot (d, sh.n), 0.0f);
			float F = (sh.flags & GTF_MIRROR) ? 1.0f : min (fresnel_schlick (cosi, 0.02f) + 0.1f, 1.0f);
			float3 nd = reflect (d, sh.n);
			if (dot (nd, sh.gn) < 0) nd = reflect (d, sh.gn);
			// reflection, then transmission: one loop so that the secondary shading
			// (with its own direct lighting) is instantiated once in the shader
			float3 refl = 0, trans = 0;
			for (int pass = 0; pass < 2; pass++)
			{
				if (pass == 1 && F >= 1)
					break;
				float3 c = shade_secondary (pass ? sh.pos - sh.gn * RAY_EPS : sh.pos + sh.gn * RAY_EPS, pass ? d : nd, pass ? GMASK_SHADOW : GMASK_BOUNCE, rng);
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
		direct_lighting (sh, rng, false, L, Ls);
		if (g.scales2.y > 0)
		{
			bool have;
			if (sh.surf >= 0) have = sample_lightmap (sh.surf, sh.pos, lm);
			else have = lightmap_below (sh.pos, lm);
			if (have)
				ind = max (lm - (sh.surf >= 0 ? Ls : float3 (0)), 0.0f) * g.scales2.y;
			else
				ind = sky_light_radiance (sh.n) * 0.5f * g.scales2.y;
		}
		px.color = L + ind + g.ambient.rgb;
		return px;
	}

	//============================================================================
	// path tracing mode
	//============================================================================
	PixelOut trace_pt (float3 o, float3 d, Rng &rng) const
	{
		PixelOut px = {};
		float3 beta = 1, L = 0;
		uint bounces = g.frame.z;
		bool first = true, specular = true;
		bool through = false;	// primary surface was a liquid/mirror: pixel albedo is 1, later hits carry their own
		int depth = 0, transmissions = 0;

		for (int iter = 0; iter < 16; iter++)
		{
			HitInfo h = trace_closest (o, d, 1e30f, first ? GMASK_PRIMARY : GMASK_BOUNCE);
			if (h.t < 0)
			{
				if (first) { write_sky (px, d); return px; }
				L += beta * (specular ? sample_sky (d) : sky_light_radiance (d));
				break;
			}
			ShadePoint sh = shade_hit (h, d);
			if (sh.flags & GTF_SKY)
			{
				if (first) { write_sky (px, d); return px; }
				L += beta * (specular ? sample_sky (d) : sky_light_radiance (d));
				break;
			}
			if (first)
			{
				write_primary (px, sh);
				first = false;
			}
			else if (specular)
				L += beta * sh.emissive;

			// liquids and mirrors
			if (((sh.flags & GTF_LIQUID) && !(sh.flags & GTF_LAVA)) || (sh.flags & GTF_MIRROR))
			{
				float cosi = max (-dot (d, sh.n), 0.0f);
				float F = (sh.flags & GTF_MIRROR) ? 1.0f : min (fresnel_schlick (cosi, 0.02f) + 0.1f, 1.0f);
				if (depth == 0) { px.albedo = 1; through = true; }
				if (rnd (rng) < F || transmissions >= 4)
				{
					float3 nd = reflect (d, sh.n);
					if (dot (nd, sh.gn) < 0) nd = reflect (d, sh.gn);
					if (sh.roughness > 0.02f)
					{
						float3 jit = cone_sample (rng, nd, cos (sh.roughness * 0.5f));
						if (dot (jit, sh.gn) > 0) nd = jit;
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
			direct_lighting (sh, rng, true, Ld, Ls);
			if (depth == 0 && !through) L += Ld;
			else L += beta * sh.albedo * Ld;
			if (depth >= (int)bounces)
				break;

			// next direction
			float3 nd;
			bool metal = sh.metalness > 0.5f;
			if (metal)
			{
				nd = reflect (d, sh.n);
				if (sh.roughness > 0.02f)
					nd = cone_sample (rng, nd, cos (sh.roughness * sh.roughness * 1.2f));
				if (dot (nd, sh.gn) <= 0) nd = cosine_sample (rng, sh.n);
				specular = sh.roughness < 0.25f;
			}
			else
			{
				nd = cosine_sample (rng, sh.n);
				specular = false;
			}
			if (depth > 0 || through) beta *= sh.albedo;
			o = sh.pos + sh.gn * RAY_EPS;
			d = nd;
			depth++;
			if (depth >= 2)
			{
				float p = clamp (max (beta.x, max (beta.y, beta.z)), 0.1f, 0.95f);
				if (rnd (rng) > p) break;
				beta /= p;
			}
		}
		{
			float lum = luminance (L), lmax = 12.0f;
			if (lum > lmax) L *= lmax / lum;
		}
		px.color = L;
		return px;
	}

	//============================================================================
	// translucent layer: particles and sprites
	//
	// Primary rays skip the billboard instance; one intersection query then visits
	// every billboard in front of the opaque hit (candidates are never committed,
	// so the traversal continues through all of them) and composites them order
	// independent: emission adds up, coverage attenuates what lies behind, the
	// non emissive part (smoke, blood, dust) is lit once per pixel at its mean
	// position.  The result goes into the emissive channel, which the denoiser
	// leaves alone, so a flash is never smeared over time.
	//============================================================================

	// light arriving at a point in space: lightmap below, dynamic lights, sun
	float3 particle_light (float3 pos) const
	{
		float3 L = g.ambient.rgb, lm;
		if (lightmap_below (pos, lm))
			L += lm;
		else
			L += sky_light_radiance (float3 (0, 0, 1)) * 0.5f;
		for (uint i = g.counts.z; i < g.counts.x; i++)
		{
			GpuLight l = S.lights[i];
			float3 dd = float3 (l.ox, l.oy, l.oz) - pos;
			float len = max (length (dd), 0.5f);
			if (len >= l.radius) continue;
			L += float3 (l.cr, l.cg, l.cb) * (light_falloff (l, len) / 128.0f * g.scales.x);
		}
		if (g.sun_dir.w > 0 && g.scales.z > 0 && !occluded (pos, g.sun_dir.xyz, 1e6f, GMASK_SHADOW))
			L += g.sun_color.rgb * (g.scales.z * 0.5f);
		return L;
	}

	// one billboard hit: emission ready to add, albedo of the non emissive part,
	// coverage and emissive fraction; false outside the particle disc / in a hole
	bool billboard_sample (uint ti, float2 bary, float3 &emis, float3 &alb, float &cov, float &emit) const
	{
		GpuTri t = S.tris[ti];
		GpuVertex v0 = S.vertices[t.v0], v1 = S.vertices[t.v1], v2 = S.vertices[t.v2];
		float w = 1 - bary.x - bary.y;
		float2 uv = float2 (v0.u, v0.v) * w + float2 (v1.u, v1.v) * bary.x + float2 (v2.u, v2.v) * bary.y;
		uint p = t.surf;
		emis = 0; alb = 0; cov = 0; emit = 0;
		if (!(p & GBB_MARK))
			return false;
		cov = (p & 0xff) / 255.0f;
		emit = ((p >> 8) & 0xff) / 255.0f;
		uint kind = (p >> 16) & 0xf;
		float glow = ((p >> 20) & 0xff) / 16.0f;
		float shape;
		if (kind == GBB_SPRITE)
		{
			float3 a, e;
			bool opaque;
			sample_material (t.matflags & 0xffff, uv, a, e, opaque);
			if (!opaque)
				return false;
			shape = 1;
			emis = e * glow;
			alb = a;
		}
		else
		{
			// soft round particle, color in the vertex normal
			float2 c = uv * 2 - 1;
			float r2 = dot (c, c);
			if (r2 >= 1)
				return false;
			shape = (1 - r2) * (1 - r2);
			float3 col = float3 (v0.nx, v0.ny, v0.nz);
			emis = col * (glow * g.scales.y);
			alb = col;
		}
		emis *= shape * emit;
		cov *= shape;
		return true;
	}

	void apply_translucent (PixelOut &px, float3 o, float3 d) const
	{
		float tmax = (px.depth > 0) ? px.depth / max (dot (d, g.cam_forward.xyz), 1e-4f) : 1e30f;
		Query q;
		q.reset (ray (o, d, 0.0f, tmax), S.accel, GMASK_BILLBOARD, query_params (false));
		float T = 1, asum = 0;
		float3 sumE = 0, sumE0 = 0, sumA = 0, posw = 0;
		int hits = 0;
		while (q.next ())
		{
			if (q.get_candidate_intersection_type () != intersection_type::triangle)
				continue;
			uint rec;
			uint ti = gpu_tri_index (q.get_candidate_user_instance_id (), q.get_candidate_geometry_id (), q.get_candidate_primitive_id (), rec);
			float3 e, a;
			float cov, emit;
			if (billboard_sample (ti, q.get_candidate_triangle_barycentric_coord (), e, a, cov, emit))
			{
				float wl = cov * (1 - emit);
				// covering layers: emission weighted by coverage, normalized below so that
				// a stack never exceeds one fully covering layer; additive sprites just add
				if (cov > 0) sumE += e * cov; else sumE0 += e;
				sumA += a * wl;
				posw += (o + d * q.get_candidate_triangle_distance ()) * cov;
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
			if (any (sumA > 0.0f))
				lit = (sumA * kn) * particle_light (posw / asum);
		}
		px.emissive = px.emissive * T + sumE + sumE0 + lit;
		px.albedo *= T;
	}

	//============================================================================
	// rasterization mode (rt_mode 3)
	//
	// What a pixel shows is known: the triangle the GPU drew there.  Its light is
	// the map's own: the lightmaps (with their styles), for an entity without them
	// what the software renderer gives it (R_LightPoint, see GpuInstance), and the
	// dynamic lights on top, unshadowed, as the software renderer adds them to its
	// lightmaps.  No ray is cast.
	//============================================================================
	float3 raster_light (const ShadePoint &sh) const
	{
		float3 L = 0, lm;
		if (g.misc2.z == 0)
			L = 1;						// a map without light data is fully lit
		else if (sh.surf >= 0)
		{
			if (sample_lightmap (sh.surf, sh.opos, lm))
				L = lm;
		}
		else
		{
			GpuInstance inst = S.instances[sh.inst];
			L = inst.light + inst.shade * max (dot (sh.n, float3 (1, 0, 0)), 0.0f);
		}
		L *= g.scales.x;
		Rng rng;
		rng.state = 1;
		for (uint i = g.counts.z; i < g.counts.x; i++)
		{
			float3 rad, dir;
			float dist;
			if (eval_light (S.lights[i], sh, rng, false, rad, dir, dist))
				L += rad;
		}
		return L + g.ambient.rgb;
	}

	// Where the ray o + t * d meets the plane of an arena triangle as an instance record
	// shows it: the weights of the triangle's second and third vertex.  The rasterizer says
	// which triangle a pixel shows; where on it, is worked out here as the tracer's
	// intersection works it out (the GPU's own interpolation is coarser than a texel on a
	// wall that fills the screen).
	float2 tri_bary (uint ti, uint rec, float3 o, float3 d) const
	{
		GpuInstance inst = S.instances[rec];
		GpuTri t = S.tris[ti];
		GpuVertex v0 = S.vertices[t.v0], v1 = S.vertices[t.v1], v2 = S.vertices[t.v2];
		float3 p0 = float3 (v0.px, v0.py, v0.pz);
		float3 e1 = float3 (v1.px, v1.py, v1.pz) - p0, e2 = float3 (v2.px, v2.py, v2.pz) - p0;
		// (in the space of the mesh, where the vertices are)
		float3 oo = transform_point (inst.inv0, inst.inv1, inst.inv2, o);
		float3 od = transform_dir (inst.inv0, inst.inv1, inst.inv2, d);
		float3 pvec = cross (od, e2);
		float det = dot (e1, pvec);
		if (abs (det) < 1e-12f)
			return float2 (1.0f / 3.0f);		// seen edge on
		float3 tvec = oo - p0;
		float u = dot (tvec, pvec) / det;
		float v = dot (od, cross (tvec, e1)) / det;
		// (the middle of the pixel can lie a hair outside the triangle that covers it)
		u = clamp (u, 0.0f, 1.0f);
		v = clamp (v, 0.0f, 1.0f - u);
		return float2 (u, v);
	}

	PixelOut shade_raster (uint ti, uint rec, float3 o, float3 d) const
	{
		PixelOut px = {};
		ShadePoint sh = shade_tri (ti, rec, tri_bary (ti, rec, o, d), d);
		if (sh.flags & GTF_SKY) { write_sky (px, d); return px; }
		write_primary (px, sh);

		// debug views (those of the tracer that need no ray)
		uint dbg = g.flags.w;
		if (dbg > 0)
		{
			float3 c = sh.albedo;
			if (dbg == 2) c = sh.n * 0.5f + 0.5f;
			else if (dbg == 4) { c = 0; if (sh.surf >= 0) sample_lightmap (sh.surf, sh.opos, c); }
			else if (dbg == 5) c = raster_light (sh);
			else if (dbg == 6) c = px.depth / 2048.0f;
			else if (dbg == 7) c = float3 ((sh.inst & 1) ? 1 : 0.2f, (sh.inst & 2) ? 1 : 0.2f, (sh.inst & 4) ? 1 : 0.2f);
			px.emissive = c; px.albedo = 0; px.color = 0;
			return px;
		}

		// liquids: the software renderer's, opaque and unlit, the texture turbulent
		// (D_DrawTurbulent8Span: each coordinate swings by 8 texels with the other one)
		if (sh.flags & GTF_LIQUID)
		{
			float time = g.misc.x * 0.001f;
			float2 uv = sh.uv + 8.0f * sin (sh.uv.yx * 0.125f + time);
			float3 alb, em;
			bool opaque;
			sample_material (sh.mat, uv, alb, em, opaque);
			// (lava and teleporters are materials that emit; water and slime show their texture)
			px.emissive = (sh.flags & GTF_LAVA) || any (em > 0.0f) ? em + alb : alb;
			px.albedo = 0;
			px.color = 0;
			return px;
		}

		px.color = raster_light (sh);
		return px;
	}

	// The translucent layer of a pixel, as the rasterizer has added it up (see
	// billboard_fragment): the sums apply_translucent makes along its ray.  What is
	// not emissive is lit by the light of the surface behind it (no ray is cast to find
	// the floor below).
	void resolve_translucent (PixelOut &px, float4 a, float4 b, float4 c) const
	{
		float asum = a.a, T = b.a;
		if (asum <= 1e-4f && !any (c.rgb > 0.0f))
			return;
		float3 sumE = 0, lit = 0;
		if (asum > 1e-4f)
		{
			float kn = (1 - T) / asum;
			sumE = a.rgb * kn;
			lit = (b.rgb * kn) * (px.depth > 0 ? px.color : float3 (1));
		}
		else
			T = 1;
		px.emissive = px.emissive * T + sumE + c.rgb + lit;
		px.albedo *= T;
	}
};

//============================================================================
// one thread per pixel
//============================================================================
kernel void pathtrace (constant FrameConstants &g [[buffer(0)]],
	constant SceneArgs &S [[buffer(1)]],
	texture2d<float, access::write> outColor [[texture(0)]],
	texture2d<float, access::write> outAlbedo [[texture(1)]],
	texture2d<float, access::write> outEmissive [[texture(2)]],
	texture2d<float, access::write> outNormalDepth [[texture(3)]],
	texture2d<float, access::write> outWpos [[texture(4)]],
	texture2d<uint, access::write> outObj [[texture(5)]],
	uint2 px [[thread_position_in_grid]])
{
	uint w = g.res.x, h = g.res.y;
	if (px.x >= w || px.y >= h)
		return;

	RT rt { g, S };
	uint spp = max (g.frame.y, 1u);
	bool jitter = (g.misc.y != 0) || (g.misc.z != 0) || spp > 1;
	PixelOut acc = {};
	for (uint s = 0; s < spp; s++)
	{
		Rng rng = rt.rng_init (px, g.frame.x, s);
		float jx = 0.5f, jy = 0.5f;
		if (jitter) { jx = rt.rnd (rng); jy = rt.rnd (rng); }
		float sx = ((px.x + jx) / w) * 2.0f - 1.0f;
		float sy = 1.0f - ((px.y + jy) / h) * 2.0f;
		float3 d = normalize (g.cam_forward.xyz + g.cam_right.xyz * (sx * g.cam_forward.w) + g.cam_up.xyz * (sy * g.cam_right.w));
		PixelOut p;
		if (g.frame.w != 0) p = rt.trace_pt (g.cam_org.xyz, d, rng);
		else p = rt.trace_rt (g.cam_org.xyz, d, rng);
		if (g.flags.w == 0)
			rt.apply_translucent (p, g.cam_org.xyz, d);
		if (s == 0) acc = p;
		else { acc.color += p.color; acc.emissive += p.emissive; }
	}
	if (spp > 1)
	{
		acc.color /= spp;
		acc.emissive /= spp;
	}
	outColor.write (float4 (acc.color, 1), px);
	outAlbedo.write (float4 (acc.albedo, 1), px);
	outEmissive.write (float4 (acc.emissive, 1), px);
	outNormalDepth.write (float4 (acc.normal, acc.depth), px);
	outWpos.write (float4 (acc.wpos, 1), px);
	outObj.write (uint4 (acc.objid, 0, 0, 0), px);
}

//============================================================================
// the rasterizer (rt_mode 3): the scene drawn by the GPU instead of traced
//
// The triangles are those of the tracer, in the same buffers.  A draw call names
// an instance record and a range of arena triangles (DrawArgs); the vertex
// function fetches its vertex from the arena by the number of the vertex (three
// for every triangle), so there is no vertex or index buffer to bind.  What is
// drawn is not a color but what the tracer's primary ray would have brought
// back: the triangle and the instance the pixel shows (its "visibility").
// raster_shade, a kernel as the tracer is one, then makes the same G-buffer of
// it, with the map's lightmaps for light, and everything after it (the
// composite, neural rendering, frame generation, the upscaler) does not know
// the difference.
//
// Sprites and particles are drawn afterwards, against the depth of the rest and
// into three images of their own, with blending that adds up what
// apply_translucent adds up along a ray: emission and coverage, the lit part,
// and the product of what the layers let through.
//
// Depth is reversed and the far plane is infinitely far: z / w is the near plane
// over the distance, 1 at the near plane and 0 at infinity.
//============================================================================
struct DrawArgs
{
	uint	inst;		// the instance's record
	uint	triBase;	// first triangle of the range, in the arena
	uint	flags;		// 1 = the range is alpha tested
	uint	pad;
};

struct DrawVary
{
	float4	pos [[position]];
	float3	bary;				// weights of the triangle's three vertices (the billboards')
	float2	uv;					// (the alpha test's)
	uint	tri [[flat]];
};

struct BillboardOut
{
	float4	a [[color(1)]];		// rgb: emission of the covering layers * coverage, a: coverage; both add up
	float4	b [[color(2)]];		// rgb: albedo of what is lit * its weight (adds up), a: coverage (what is there is multiplied by 1 - a)
	float4	c [[color(3)]];		// rgb: emission of layers that cover nothing (adds up)
};

vertex DrawVary raster_vertex (uint vid [[vertex_id]],
	constant FrameConstants &g [[buffer(0)]],
	constant SceneArgs &S [[buffer(1)]],
	constant DrawArgs &d [[buffer(2)]])
{
	DrawVary o;
	uint ti = d.triBase + vid / 3u, corner = vid % 3u;
	GpuTri t = S.tris[ti];
	GpuVertex v = S.vertices[corner == 0 ? t.v0 : (corner == 1 ? t.v1 : t.v2)];
	GpuInstance inst = S.instances[d.inst];
	float3 op = float3 (v.px, v.py, v.pz);
	float3 w = float3 (dot (inst.xf0.xyz, op) + inst.xf0.w, dot (inst.xf1.xyz, op) + inst.xf1.w, dot (inst.xf2.xyz, op) + inst.xf2.w);
	float3 r = w - g.cam_org.xyz;
	// (the camera of the tracer's rays: forward.w and right.w are the tangents of half the field of view)
	o.pos = float4 (dot (r, g.cam_right.xyz) / g.cam_forward.w, dot (r, g.cam_up.xyz) / g.cam_right.w, g.proj.x, dot (r, g.cam_forward.xyz));
	o.bary = float3 (corner == 0 ? 1.0f : 0.0f, corner == 1 ? 1.0f : 0.0f, corner == 2 ? 1.0f : 0.0f);
	o.uv = float2 (v.u, v.v);
	o.tri = ti;
	return o;
}

// what is seen at the pixel: the triangle, and the instance record + 1 (0: nothing was
// drawn there).  The opaque ranges have a function without a discard: a discard in it, even
// one that is never taken, keeps the GPU's hidden surface removal from the pipeline's every
// triangle; the alpha tested ranges have raster_alpha_fragment and pipelines of their own
// (as raster_ps and raster_alpha_ps of the Direct3D 12 and Vulkan backends since 2026-11-17)
fragment uint4 raster_fragment (DrawVary in [[stage_in]],
	constant DrawArgs &d [[buffer(2)]])
{
	return uint4 (in.tri, d.inst + 1u, 0, 0);
}

fragment uint4 raster_alpha_fragment (DrawVary in [[stage_in]],
	constant FrameConstants &g [[buffer(0)]],
	constant SceneArgs &S [[buffer(1)]],
	constant DrawArgs &d [[buffer(2)]])
{
	RT rt { g, S };
	if (!rt.alpha_test (S.tris[in.tri].matflags & 0xffff, in.uv))
		discard_fragment ();
	return uint4 (in.tri, d.inst + 1u, 0, 0);
}

fragment BillboardOut billboard_fragment (DrawVary in [[stage_in]],
	constant FrameConstants &g [[buffer(0)]],
	constant SceneArgs &S [[buffer(1)]])
{
	RT rt { g, S };
	float3 e, alb;
	float cov, emit;
	if (!rt.billboard_sample (in.tri, in.bary.yz, e, alb, cov, emit))
		discard_fragment ();
	BillboardOut o;
	o.a = cov > 0 ? float4 (e * cov, cov) : float4 (0);
	o.b = float4 (alb * (cov * (1 - emit)), cov);
	o.c = cov > 0 ? float4 (0) : float4 (e, 0);
	return o;
}

// one thread per pixel: the G-buffer of what the GPU drew there
kernel void raster_shade (constant FrameConstants &g [[buffer(0)]],
	constant SceneArgs &S [[buffer(1)]],
	texture2d<float, access::write> outColor [[texture(0)]],
	texture2d<float, access::write> outAlbedo [[texture(1)]],
	texture2d<float, access::write> outEmissive [[texture(2)]],
	texture2d<float, access::write> outNormalDepth [[texture(3)]],
	texture2d<float, access::write> outWpos [[texture(4)]],
	texture2d<uint, access::write> outObj [[texture(5)]],
	texture2d<uint, access::read> visibility [[texture(6)]],
	texture2d<float, access::read> layerA [[texture(7)]],
	texture2d<float, access::read> layerB [[texture(8)]],
	texture2d<float, access::read> layerC [[texture(9)]],
	uint2 px [[thread_position_in_grid]])
{
	uint w = g.res.x, h = g.res.y;
	if (px.x >= w || px.y >= h)
		return;

	RT rt { g, S };
	// the direction of the tracer's ray through the middle of the pixel
	float sx = ((px.x + 0.5f) / w) * 2.0f - 1.0f;
	float sy = 1.0f - ((px.y + 0.5f) / h) * 2.0f;
	float3 d = normalize (g.cam_forward.xyz + g.cam_right.xyz * (sx * g.cam_forward.w) + g.cam_up.xyz * (sy * g.cam_right.w));
	uint4 v = visibility.read (px);
	PixelOut p = {};
	if (v.y == 0)
		rt.write_sky (p, d);
	else
		p = rt.shade_raster (v.x, v.y - 1u, g.cam_org.xyz, d);
	if (g.flags.w == 0 && (g.misc3.z & 2u) == 0)
		rt.resolve_translucent (p, layerA.read (px), layerB.read (px), layerC.read (px));
	if ((g.misc3.z & 1u) != 0)
	{
		// A lean frame: nothing but the composite reads it (no network, no generated frames, no
		// upscaler), so the picture is put together here as the composite would do it from the
		// G-buffer (View::lit_sample) and only that is written: 8 bytes a pixel instead of 60,
		// and the composite reads 8 instead of 24 or 40.  At the rasterizer's pace the memory
		// that the images take was what a frame cost.
		float3 c = p.color * p.albedo + p.emissive;
		if (g.fog.x > 0)
		{
			float d = g.fog.x * (1.0f / 64.0f) * (p.depth > 0 ? p.depth : 1024.0f);
			float f = saturate (exp (-d * d));
			c = c * f + g.fog.yzw * (1 - f);
		}
		outColor.write (float4 (c, 1), px);
		return;
	}
	outColor.write (float4 (p.color, 1), px);
	outAlbedo.write (float4 (p.albedo, 1), px);
	outEmissive.write (float4 (p.emissive, 1), px);
	outNormalDepth.write (float4 (p.normal, p.depth), px);
	outWpos.write (float4 (p.wpos, 1), px);
	outObj.write (uint4 (p.objid, 0, 0, 0), px);
}

//============================================================================
// the flames (rt_flame, rt/rt_flame.c): volumes of fire added to the shaded view
//
// A flame is a closed surface around a volume that gives off light: e per unit of
// length, by the height in the flame (yellow white at the base, then orange, red at
// the tips: FLAME_C*) and by the distance from its axis (the core is the hottest:
// FLAME_CORE).  A ray gets the integral of e over its stretches inside the surface,
// up to the opaque surface the pixel shows.  The surface is drawn after the view is
// shaded, into an image of its own with blending that adds up: where the ray crosses
// a face it adds the integral from a point of reference to the crossing, positive where
// it leaves the volume and negative where it enters, so the sum is the integral over the
// stretches inside in whatever order the faces arrive.  A crossing behind the opaque
// surface counts as if it were on it; the point of reference is there too (or on the
// edge of the flame's bounding sphere when the surface lies beyond it), so a flame behind
// a wall adds exactly nothing and the numbers stay those of the flame's size.  e is a
// polynomial along a ray, so the integral is exact.  The
// alpha channel adds up the length of the ray inside, for the heat haze.
//
// A second image keeps the nearest entry (red, blended to the minimum) and the farthest
// exit (alpha, to the maximum) of the pixel's ray.  flame_resolve takes the turbulence of
// the fire from there: a noise that rises through the world, sampled along that stretch,
// makes the light uneven inside the volume.  It then adds the light to the view and, with
// the haze, shifts what is seen through the fire by an amount that grows with its
// thickness.
//============================================================================
// the color of the fire by the height h (0 base, 1 tip): c0 + c1 h + c2 h^2 + c3 h^3
// (control points 0: 0.80 0.46 0.15, 0.4: 1.80 0.80 0.16, 0.8: 1.10 0.28 0.03,
// 1.2: 0.20 0.02 0.002: orange yellow at the base, brightest a third of the way up,
// red at the tips)
constant float3 FLAME_C0 = float3 (0.80000f, 0.46000f, 0.15000f);
constant float3 FLAME_C1 = float3 (5.87500f, 2.85833f, 0.40167f);
constant float3 FLAME_C2 = float3 (-10.00000f, -6.18750f, -1.19375f);
constant float3 FLAME_C3 = float3 (3.90625f, 2.91667f, 0.63021f);
// e falls to 1 - FLAME_CORE r^2 at the distance r from the axis (radius 1 at the widest)
constant float FLAME_CORE = 0.5f;

struct FlameArgs
{
	uint	inst;		// the instance's record
	uint	triBase;	// its first triangle in the arena
	uint	depthMode;	// 0: the traced view's depth (normalDepth.w), 1: the rasterizer's (drawZ)
	float	strength;	// rt_flame_bright, per size of the flame
	float4	sphere;		// the bounding sphere: center, radius (world)
};

struct FlameVary
{
	float4	pos [[position]];
	float3	wpos;
	float3	nrm [[flat]];		// the face's outward normal (world, not normalized)
};

vertex FlameVary flame_vertex (uint vid [[vertex_id]],
	constant FrameConstants &g [[buffer(0)]],
	constant SceneArgs &S [[buffer(1)]],
	constant FlameArgs &d [[buffer(2)]])
{
	FlameVary o;
	uint ti = d.triBase + vid / 3u, corner = vid % 3u;
	GpuTri t = S.tris[ti];
	GpuInstance inst = S.instances[d.inst];
	GpuVertex v0 = S.vertices[t.v0], v1 = S.vertices[t.v1], v2 = S.vertices[t.v2];
	float3 q0 = float3 (v0.px, v0.py, v0.pz), q1 = float3 (v1.px, v1.py, v1.pz), q2 = float3 (v2.px, v2.py, v2.pz);
	float3 p0 = float3 (dot (inst.xf0.xyz, q0) + inst.xf0.w, dot (inst.xf1.xyz, q0) + inst.xf1.w, dot (inst.xf2.xyz, q0) + inst.xf2.w);
	float3 p1 = float3 (dot (inst.xf0.xyz, q1) + inst.xf0.w, dot (inst.xf1.xyz, q1) + inst.xf1.w, dot (inst.xf2.xyz, q1) + inst.xf2.w);
	float3 p2 = float3 (dot (inst.xf0.xyz, q2) + inst.xf0.w, dot (inst.xf1.xyz, q2) + inst.xf1.w, dot (inst.xf2.xyz, q2) + inst.xf2.w);
	float3 w = corner == 0 ? p0 : (corner == 1 ? p1 : p2);
	float3 r = w - g.cam_org.xyz;
	// (the projection of raster_vertex)
	o.pos = float4 (dot (r, g.cam_right.xyz) / g.cam_forward.w, dot (r, g.cam_up.xyz) / g.cam_right.w, g.proj.x, dot (r, g.cam_forward.xyz));
	o.wpos = w;
	o.nrm = cross (p1 - p0, p2 - p0);
	return o;
}

// the light of a flame along the ray o + s dir from s = 0 to s = u (u < 0: backwards)
static float3 flame_integral (GpuInstance inst, float3 o, float3 dir, float u)
{
	// the ray in the flame's own space (x, y across: 1 at the widest; z up: 0 base, 1 tip)
	float3 lo = float3 (dot (inst.inv0.xyz, o) + inst.inv0.w, dot (inst.inv1.xyz, o) + inst.inv1.w, dot (inst.inv2.xyz, o) + inst.inv2.w);
	float3 ld = float3 (dot (inst.inv0.xyz, dir), dot (inst.inv1.xyz, dir), dot (inst.inv2.xyz, dir));
	// the color along the ray: h = a + b s
	float a = lo.z, b = ld.z;
	float3 k0 = FLAME_C0 + a * (FLAME_C1 + a * (FLAME_C2 + a * FLAME_C3));
	float3 k1 = b * (FLAME_C1 + a * (2.0f * FLAME_C2 + 3.0f * a * FLAME_C3));
	float3 k2 = b * b * (FLAME_C2 + 3.0f * a * FLAME_C3);
	float3 k3 = b * b * b * FLAME_C3;
	// the core: 1 - FLAME_CORE r^2, r^2 a quadratic in s
	float q0 = 1.0f - FLAME_CORE * (lo.x * lo.x + lo.y * lo.y);
	float q1 = -FLAME_CORE * 2.0f * (lo.x * ld.x + lo.y * ld.y);
	float q2 = -FLAME_CORE * (ld.x * ld.x + ld.y * ld.y);
	// their product, and its integral from 0 to u
	float3 e0 = k0 * q0;
	float3 e1 = k0 * q1 + k1 * q0;
	float3 e2 = k0 * q2 + k1 * q1 + k2 * q0;
	float3 e3 = k1 * q2 + k2 * q1 + k3 * q0;
	float3 e4 = k2 * q2 + k3 * q1;
	float3 e5 = k3 * q2;
	return u * (e0 + u * (e1 * 0.5f + u * (e2 * (1.0f / 3.0f) + u * (e3 * 0.25f + u * (e4 * 0.2f + u * e5 * (1.0f / 6.0f))))));
}

struct FlameOut
{
	float4	sum [[color(0)]];		// rgb: the fire's light, a: the length inside (added up)
	float4	span [[color(1)]];		// r: the nearest entry (minimum), a: the farthest exit (maximum)
};

fragment FlameOut flame_fragment (FlameVary in [[stage_in]],
	constant FrameConstants &g [[buffer(0)]],
	constant SceneArgs &S [[buffer(1)]],
	constant FlameArgs &d [[buffer(2)]],
	texture2d<float, access::read> normalDepth [[texture(0)]],
	depth2d<float, access::read> drawZ [[texture(1)]])
{
	uint2 px = uint2 (in.pos.xy);
	// the pixel's ray, the same for every face that covers the pixel (from the interpolated
	// position the faces would differ in the last bits, and so would their sums)
	float sx = (in.pos.x / g.res.x) * 2.0f - 1.0f;
	float sy = 1.0f - (in.pos.y / g.res.y) * 2.0f;
	float3 dir = normalize (g.cam_forward.xyz + g.cam_right.xyz * (sx * g.cam_forward.w) + g.cam_up.xyz * (sy * g.cam_right.w));
	float t = dot (in.wpos - g.cam_org.xyz, dir);
	if (t < 1e-3f)
		discard_fragment ();
	// leaving the volume, or entering it
	float sgn = dot (in.nrm, dir) > 0 ? 1.0f : -1.0f;
	// the opaque surface of the pixel (nothing: infinitely far)
	float viewz;
	if (d.depthMode == 0)
	{
		float z = normalDepth.read (px).w;
		viewz = z > 0 ? z : 1e30f;
	}
	else
	{
		float z = drawZ.read (px);
		viewz = z > 0 ? g.proj.x / z : 1e30f;		// (reversed depth: near / distance)
	}
	float tscene = viewz / max (dot (dir, g.cam_forward.xyz), 1e-4f);
	// the stretch of the ray in the flame's bounding sphere; the crossing, and the point the
	// integrals start from, on the opaque surface when that is in it or in front of it: then
	// a crossing behind the surface adds exactly nothing
	float3 oc = d.sphere.xyz - g.cam_org.xyz;
	float tc = dot (oc, dir);
	float hw = sqrt (max (d.sphere.w * d.sphere.w - (dot (oc, oc) - tc * tc), 0.0f));
	float tt = clamp (min (t, tscene), tc - hw, tc + hw);
	float tr = clamp (tscene, tc - hw, tc + hw);
	GpuInstance inst = S.instances[d.inst];
	float3 e = flame_integral (inst, g.cam_org.xyz + dir * tr, dir, tt - tr);
	FlameOut o;
	o.sum = float4 (e * (sgn * d.strength), sgn * (tt - tr));
	o.span = sgn < 0 ? float4 (tt, 0, 0, 0) : float4 (65504.0f, 0, 0, tt);
	return o;
}

// value noise in 3D, smooth, 0..1
static float flame_hash (int3 c)
{
	uint h = uint (c.x) * 73856093u ^ uint (c.y) * 19349663u ^ uint (c.z) * 83492791u;
	h ^= h >> 13;
	h *= 0x5bd1e995u;
	h ^= h >> 15;
	return float (h & 0xffffu) * (1.0f / 65535.0f);
}

static float flame_noise (float3 p)
{
	float3 i = floor (p), f = p - i;
	float3 u = f * f * (3.0f - 2.0f * f);
	int3 c = int3 (i);
	float n000 = flame_hash (c), n100 = flame_hash (c + int3 (1, 0, 0));
	float n010 = flame_hash (c + int3 (0, 1, 0)), n110 = flame_hash (c + int3 (1, 1, 0));
	float n001 = flame_hash (c + int3 (0, 0, 1)), n101 = flame_hash (c + int3 (1, 0, 1));
	float n011 = flame_hash (c + int3 (0, 1, 1)), n111 = flame_hash (c + int3 (1, 1, 1));
	float nx00 = mix (n000, n100, u.x), nx10 = mix (n010, n110, u.x);
	float nx01 = mix (n001, n101, u.x), nx11 = mix (n011, n111, u.x);
	return mix (mix (nx00, nx10, u.y), mix (nx01, nx11, u.y), u.z);
}

// the turbulence of the fire at a point of the world (0..1): two octaves that rise
static float flame_turbulence (float3 p, float time)
{
	float3 q = p * (1.0f / 7.0f) - float3 (0, 0, time * 2.2f);
	float n = 0.65f * flame_noise (q) + 0.35f * flame_noise (q * 2.3f + float3 (0, 0, -time * 1.9f) + 17.0f);
	return n;
}

struct FlameResolve
{
	uint	lean;		// the view is the lit color alone (the rasterizer's lean frame)
	float	haze;		// rt_flame_haze: the largest shift, in pixels of a 1080 line view
	float	time;		// seconds
	float	thick;		// the length of the ray in the fire that shifts by all of it
	uint2	origin;		// the part of the view the flames can cover (RT_FlameScreenRect): its first pixel
	uint2	end;		// ... and the pixel after its last; the threads are its pixels
};

// The light of the flames into the view, and the heat haze: what is seen through fire is
// shifted by a smooth wave that runs up, by more where the fire is thicker.  The view's
// emissive image gets what makes the pixel (color * albedo + emissive) the shifted pixel's
// with the fire's light on top; a lean frame's lit color the same.  The result goes to
// an image of its own (the backend copies it over), as neighbors are read.
kernel void flame_resolve (constant FrameConstants &g [[buffer(0)]],
	constant FlameResolve &r [[buffer(1)]],
	texture2d<float, access::read> color [[texture(0)]],
	texture2d<float, access::read> albedo [[texture(1)]],
	texture2d<float, access::read> emissive [[texture(2)]],
	texture2d<float, access::read> flames [[texture(3)]],
	texture2d<float, access::write> out [[texture(4)]],
	texture2d<float, access::read> span [[texture(5)]],
	uint2 tid [[thread_position_in_grid]])
{
	uint w = g.res.x, h = g.res.y;
	uint2 px = tid + r.origin;
	if (px.x >= min (w, r.end.x) || px.y >= min (h, r.end.y))
		return;
	float4 f = flames.read (px);
	float3 fire = max (f.rgb, 0.0f);
	if (f.a > 0.01f)
	{	// the turbulence along the ray's stretch through the fire
		float4 sp = span.read (px);
		float t0 = sp.r > 60000.0f ? 0.0f : sp.r, t1 = max (sp.a, t0);
		float sx = ((px.x + 0.5f) / w) * 2.0f - 1.0f;
		float sy = 1.0f - ((px.y + 0.5f) / h) * 2.0f;
		float3 d = normalize (g.cam_forward.xyz + g.cam_right.xyz * (sx * g.cam_forward.w) + g.cam_up.xyz * (sy * g.cam_right.w));
		float n = 0;
		for (int k = 0; k < 3; k++)
			n += flame_turbulence (g.cam_org.xyz + d * mix (t0, t1, (k + 0.5f) / 3.0f), r.time);
		n *= 1.0f / 3.0f;
		fire *= 0.35f + 1.3f * n * n * (3.0f - 2.0f * n);
	}
	uint2 q = px;
	if (r.haze > 0 && f.a > 0.01f)
	{
		float2 p = float2 (px) * (1080.0f / float (h));		// (view pixels of a 1080 line view)
		float tm = r.time;
		float2 n = float2 (sin (p.y * 0.115f + tm * 9.0f + sin (p.x * 0.047f - tm * 1.7f) * 1.6f),
			sin (p.x * 0.093f - tm * 6.5f + sin (p.y * 0.061f + tm * 2.3f) * 1.4f));
		float amount = r.haze * saturate (f.a / r.thick) * (float (h) / 1080.0f);
		int2 s = int2 (px) + int2 (round (n * amount));
		q = uint2 (clamp (s, int2 (0), int2 (w - 1, h - 1)));
	}
	float3 o;
	if (r.lean != 0)
		o = color.read (q).rgb + fire;
	else
	{
		o = emissive.read (q).rgb + fire;
		if (q.x != px.x || q.y != px.y)
			o += color.read (q).rgb * albedo.read (q).rgb - color.read (px).rgb * albedo.read (px).rgb;
	}
	out.write (float4 (o, 1), px);
}
