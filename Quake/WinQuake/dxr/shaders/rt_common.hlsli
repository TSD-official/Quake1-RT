// RTQuake - shared shader code for the DXR backend: resources, random numbers,
// materials, sky, lightmaps and light evaluation (mirrors the CPU integrator).

#ifndef RT_COMMON_HLSLI
#define RT_COMMON_HLSLI

#include "rt_shared.hlsli"

#define PI			3.14159265358979f
#define INV_PI		0.31830988618f
#define RAY_EPS		0.03f

ConstantBuffer<FrameConstants>	g : register(b0);
RaytracingAccelerationStructure	Scene : register(t0);
SamplerState					g_linearWrap : register(s0);
SamplerState					g_pointWrap : register(s1);

// The constants of a single pass (register b1: root constants in Direct3D 12).  The
// Vulkan backend compiles these shaders to SPIR-V (dxc -spirv, __spirv__ defined):
// there they are push constants.  ResourceDescriptorHeap becomes one array of
// mutable descriptors (VK_EXT_mutable_descriptor_type), the frame constants, the
// acceleration structure and the samplers bindings of set 0 (see vk_backend.cpp).
#ifdef __spirv__
#define RT_PASS_CONSTANTS	[[vk::push_constant]]
#else
#define RT_PASS_CONSTANTS
#endif

//============================================================================
// resource access (SM 6.6 dynamic resources)
//============================================================================
StructuredBuffer<GpuVertex>		Vertices()	{ return ResourceDescriptorHeap[g.heap.x]; }
StructuredBuffer<GpuTri>		Tris()		{ return ResourceDescriptorHeap[g.heap.y]; }
StructuredBuffer<GpuMesh>		Meshes()	{ return ResourceDescriptorHeap[g.heap.z]; }
StructuredBuffer<GpuInstance>	Instances()	{ return ResourceDescriptorHeap[g.heap.w]; }
StructuredBuffer<GpuMaterial>	Materials()	{ return ResourceDescriptorHeap[g.heap2.x]; }
StructuredBuffer<GpuLight>		Lights()	{ return ResourceDescriptorHeap[g.heap2.z]; }
StructuredBuffer<int>			LightLists(){ return ResourceDescriptorHeap[g.heap2.w]; }
StructuredBuffer<GpuSurf>		Surfs()		{ return ResourceDescriptorHeap[g.heap3.x]; }
ByteAddressBuffer				LightData()	{ return ResourceDescriptorHeap[g.heap3.y]; }
ByteAddressBuffer				LightDataRGB() { return ResourceDescriptorHeap[g.heap3.z]; }
// the texture index is clamped to the material count (g.misc2.w): a stale or
// out of range index would select an unwritten descriptor, which is undefined.
// (The index differs from pixel to pixel: NonUniformResourceIndex, which the Vulkan
// backend's SPIR-V needs to be correct within a wave.)
Texture2D<float4>				MatTexture(uint tex) { return ResourceDescriptorHeap[NonUniformResourceIndex(g.heap2.y + (tex < g.misc2.w ? tex : 0))]; }
Texture2D<float4>				SkyFace(uint i) { return ResourceDescriptorHeap[NonUniformResourceIndex(g.heap3.w + i)]; }
Texture2D<uint>					SkySolid()	{ return ResourceDescriptorHeap[g.heap4.x]; }
Texture2D<uint>					SkyAlpha()	{ return ResourceDescriptorHeap[g.heap4.y]; }
StructuredBuffer<float4>		Palette()	{ return ResourceDescriptorHeap[g.heap4.z]; }

//============================================================================
// random numbers (PCG)
//============================================================================
struct Rng { uint state; };

uint pcg_next(inout Rng r)
{
	uint state = r.state;
	r.state = r.state * 747796405u + 2891336453u;
	uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
	return (word >> 22u) ^ word;
}

float rnd(inout Rng r) { return (pcg_next(r) >> 8) * (1.0f / 16777216.0f); }

Rng rng_init(uint2 px, uint frameidx, uint sample)
{
	Rng r;
	r.state = (px.y * 65536u + px.x) * 0x9E3779B9u + frameidx * 0x85EBCA6Bu + sample * 0xC2B2AE35u + 1u;
	pcg_next(r);
	return r;
}

//============================================================================
// math helpers
//============================================================================
float luminance(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

float3 transform_point(float4 r0, float4 r1, float4 r2, float3 p)
{
	return float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}

float3 transform_dir(float4 r0, float4 r1, float4 r2, float3 d)
{
	return float3(dot(r0.xyz, d), dot(r1.xyz, d), dot(r2.xyz, d));
}

void basis(float3 n, out float3 t, out float3 b)
{
	float3 a = abs(n.x) > 0.9f ? float3(0, 1, 0) : float3(1, 0, 0);
	b = normalize(cross(n, a));
	t = cross(b, n);
}

float3 cosine_sample(inout Rng r, float3 n)
{
	float r1 = rnd(r), r2 = rnd(r);
	float rad = sqrt(r1), phi = 2 * PI * r2;
	float3 t, b;
	basis(n, t, b);
	return t * (rad * cos(phi)) + b * (rad * sin(phi)) + n * sqrt(max(0, 1 - r1));
}

float3 cone_sample(inout Rng r, float3 axis, float cos_max)
{
	float r1 = rnd(r), r2 = rnd(r);
	float cz = 1.0f - r1 * (1.0f - cos_max);
	float sz = sqrt(max(0, 1 - cz*cz)), phi = 2 * PI * r2;
	float3 t, b;
	basis(axis, t, b);
	return t * (sz * cos(phi)) + b * (sz * sin(phi)) + axis * cz;
}

float fresnel_schlick(float cosi, float f0)
{
	float x = saturate(1.0f - cosi);
	float x2 = x * x;
	return f0 + (1.0f - f0) * x2 * x2 * x;
}

//============================================================================
// materials
//============================================================================
uint material_animated(uint mat, uint alternate, uint timems)
{
	StructuredBuffer<GpuMaterial> mats = Materials();
	GpuMaterial m = mats[mat];
	if (alternate != 0 && m.alt_anims >= 0)
	{
		mat = (uint)m.alt_anims;
		m = mats[mat];
	}
	if (m.anim_total <= 0)
		return mat;
	int reletive = (int)((timems / 100u) % (uint)m.anim_total);
	[loop]
	for (int i = 0; i < 16; i++)
	{
		if (m.anim_min <= reletive && m.anim_max > reletive)
			break;
		if (m.anim_next < 0)
			break;
		mat = (uint)m.anim_next;
		m = mats[mat];
	}
	return mat;
}

// albedo (linear), emissive radiance, opaque flag
void sample_material(uint mat, float2 uv, out float3 albedo, out float3 emissive, out bool opaque)
{
	GpuMaterial m = Materials()[mat];
	Texture2D<float4> tex = MatTexture(m.tex);
	int mw = max((int)m.width, 1), mh = max((int)m.height, 1);	// never a modulo by zero on stale data
	float2 size = float2(mw, mh);
	float4 c;
	if (g.ambient.w > 0 && m.width > 1)
		c = tex.SampleLevel(g_linearWrap, uv / size, 0);
	else
	{
		int2 ip = int2(floor(uv));
		ip.x = ip.x % mw; if (ip.x < 0) ip.x += mw;
		ip.y = ip.y % mh; if (ip.y < 0) ip.y += mh;
		c = tex.Load(int3(ip, 0));
	}
	// alpha channel: 1.0 opaque, 254/255 emissive, 0 hole (point lookup for the flag)
	int2 ipf = int2(floor(uv));
	ipf.x = ipf.x % mw; if (ipf.x < 0) ipf.x += mw;
	ipf.y = ipf.y % mh; if (ipf.y < 0) ipf.y += mh;
	uint a8 = (uint)round(tex.Load(int3(ipf, 0)).a * 255.0f);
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

bool alpha_test(uint mat, float2 uv)
{
	GpuMaterial m = Materials()[mat];
	Texture2D<float4> tex = MatTexture(m.tex);
	int mw = max((int)m.width, 1), mh = max((int)m.height, 1);
	int2 ip = int2(floor(uv));
	ip.x = ip.x % mw; if (ip.x < 0) ip.x += mw;
	ip.y = ip.y % mh; if (ip.y < 0) ip.y += mh;
	return tex.Load(int3(ip, 0)).a > 0.001f;
}

// alpha test of an arena triangle at the hit barycentrics (any-hit of alpha tested geometry)
bool alpha_test_tri(uint ti, float2 b)
{
	GpuTri t = Tris()[ti];
	StructuredBuffer<GpuVertex> verts = Vertices();
	float w = 1 - b.x - b.y;
	float2 uv = float2(verts[t.v0].u, verts[t.v0].v) * w + float2(verts[t.v1].u, verts[t.v1].v) * b.x + float2(verts[t.v2].u, verts[t.v2].v) * b.y;
	return alpha_test(t.matflags & 0xffff, uv);
}

// one billboard (sprite / particle) hit: emission ready to add, albedo of the non
// emissive part, coverage and emissive fraction; false outside the particle disc /
// in a hole.  (The tracers' translucent layer and the rasterizer's billboard pass.)
bool billboard_sample(uint ti, float2 bary, out float3 emis, out float3 alb, out float cov, out float emit)
{
	GpuTri t = Tris()[ti];
	StructuredBuffer<GpuVertex> verts = Vertices();
	GpuVertex v0 = verts[t.v0], v1 = verts[t.v1], v2 = verts[t.v2];
	float w = 1 - bary.x - bary.y;
	float2 uv = float2(v0.u, v0.v) * w + float2(v1.u, v1.v) * bary.x + float2(v2.u, v2.v) * bary.y;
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
		sample_material(t.matflags & 0xffff, uv, a, e, opaque);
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
		float r2 = dot(c, c);
		if (r2 >= 1)
			return false;
		shape = (1 - r2) * (1 - r2);
		float3 col = float3(v0.nx, v0.ny, v0.nz);
		emis = col * (glow * g.scales.y);
		alb = col;
	}
	emis *= shape * emit;
	cov *= shape;
	return true;
}

//============================================================================
// triangle access
//============================================================================
// resolves the arena triangle index from the TLAS hit information
uint gpu_tri_index(uint instanceId, uint geomIndex, uint primIndex, out uint instRecord)
{
	instRecord = instanceId & 0x7fffffu;
	GpuInstance inst = Instances()[instRecord];
	GpuMesh mesh = Meshes()[inst.mesh];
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
static const int vec_to_st[6][3] = { {-2,3,1}, {2,3,-1}, {1,3,2}, {-1,3,-2}, {-2,-1,3}, {-2,1,-3} };

float3 sample_skybox(float3 dir)
{
	float3 av = abs(dir);
	int axis;
	if (av.x > av.y && av.x > av.z) axis = (dir.x < 0) ? 1 : 0;
	else if (av.y > av.z && av.y > av.x) axis = (dir.y < 0) ? 3 : 2;
	else axis = (dir.z < 0) ? 5 : 4;
	int j = vec_to_st[axis][2];
	float dv = (j > 0) ? dir[j-1] : -dir[-j-1];
	dv = max(dv, 1e-6f);
	j = vec_to_st[axis][0];
	float s = (j < 0) ? -dir[-j-1] / dv : dir[j-1] / dv;
	j = vec_to_st[axis][1];
	float t = (j < 0) ? -dir[-j-1] / dv : dir[j-1] / dv;
	s = (s + 1) * 0.5f;
	t = 1.0f - (t + 1) * 0.5f;
	return SkyFace(axis).SampleLevel(g_linearWrap, float2(s, t), 0).rgb;
}

float3 sample_classic_sky(float3 dir)
{
	float3 d = float3(dir.x, dir.y, dir.z * 3);
	float len = max(length(d), 1e-6f);
	len = 6 * 63 / len;
	d.xy *= len;
	float time = g.misc.x * 0.001f;
	float speed = time * 8, speed2 = time * 16;
	float s = (speed2 + d.x) * (1.0f / 128), t = (speed2 + d.y) * (1.0f / 128);
	int x = ((int)floor(s * 128)) & 127, y = ((int)floor(t * 128)) & 127;
	uint idx = SkyAlpha().Load(int3(x, y, 0));
	if (idx == 0)
	{
		s = (speed + d.x) * (1.0f / 128); t = (speed + d.y) * (1.0f / 128);
		x = ((int)floor(s * 128)) & 127; y = ((int)floor(t * 128)) & 127;
		idx = SkySolid().Load(int3(x, y, 0));
	}
	return Palette()[idx].rgb;
}

// what a primary ray sees
float3 sample_sky(float3 dir)
{
	float3 c;
	if (g.sky_color.w > 0) c = sample_skybox(dir);
	else if (g.ground_color.w > 0) c = sample_classic_sky(dir);
	else c = float3(0.3f, 0.4f, 0.6f);
	return c * g.scales2.x;
}

// what illuminates surfaces
float3 sky_light_radiance(float3 dir)
{
	float scale = g.scales.w;
	float3 sky = g.sky_color.rgb, ground = g.ground_color.rgb;
	if (any(sky > 0) || any(ground > 0))
	{
		if (dir.z >= 0 || !any(ground > 0)) return sky * scale;
		return ground * scale;
	}
	if (g.sky_color.w > 0)
		return g.sky_avg.rgb * scale;
	return float3(0.25f, 0.3f, 0.4f) * scale;
}

//============================================================================
// lightmaps
//============================================================================
float lm_sample_gray(int idx)
{
	ByteAddressBuffer b = LightData();
	uint word = b.Load((idx & ~3));
	return (float)((word >> ((idx & 3) * 8)) & 0xff);
}

float3 lm_sample_rgb(int idx)
{
	ByteAddressBuffer b = LightDataRGB();
	int byteofs = idx * 3;
	uint w0 = b.Load(byteofs & ~3);
	uint w1 = b.Load((byteofs & ~3) + 4);
	uint shift = (byteofs & 3) * 8;
	uint lo = (shift == 0) ? w0 : ((w0 >> shift) | (w1 << (32 - shift)));
	return float3(lo & 0xff, (lo >> 8) & 0xff, (lo >> 16) & 0xff);
}

bool sample_lightmap(int surfidx, float3 pos, out float3 outc)
{
	outc = 0;
	if (g.misc2.z == 0)
		return false;
	GpuSurf s = Surfs()[surfidx];
	if (s.lightofs < 0)
		return false;
	float ls = dot(pos, s.vec0.xyz) + s.vec0.w - s.tmin0;
	float lt = dot(pos, s.vec1.xyz) + s.vec1.w - s.tmin1;
	int smax = (s.ext0 >> 4) + 1, tmax = (s.ext1 >> 4) + 1;
	float fs = clamp(ls / 16.0f, 0, smax - 1), ft = clamp(lt / 16.0f, 0, tmax - 1);
	int x0 = (int)fs, y0 = (int)ft;
	int x1 = min(x0 + 1, smax - 1), y1 = min(y0 + 1, tmax - 1);
	float fx = fs - x0, fy = ft - y0;
	int size = smax * tmax;
	bool rgb = g.heap3.z != 0;
	[loop]
	for (int i = 0; i < 4; i++)
	{
		uint style = (s.styles >> (i * 8)) & 0xff;
		if (style == 255) break;
		float scale = g.lightstyles[style / 4][style & 3] / 128.0f;
		int base = s.lightofs + i * size;
		if (rgb)
		{
			float3 p00 = lm_sample_rgb(base + y0*smax + x0), p10 = lm_sample_rgb(base + y0*smax + x1);
			float3 p01 = lm_sample_rgb(base + y1*smax + x0), p11 = lm_sample_rgb(base + y1*smax + x1);
			outc += scale * lerp(lerp(p00, p10, fx), lerp(p01, p11, fx), fy);
		}
		else
		{
			float v00 = lm_sample_gray(base + y0*smax + x0), v10 = lm_sample_gray(base + y0*smax + x1);
			float v01 = lm_sample_gray(base + y1*smax + x0), v11 = lm_sample_gray(base + y1*smax + x1);
			outc += scale * lerp(lerp(v00, v10, fx), lerp(v01, v11, fx), fy);
		}
	}
	return true;
}

//============================================================================
// lights
//============================================================================
float light_falloff(GpuLight l, float dist)
{
	float light = l.intensity, atten = l.atten > 0 ? l.atten : 1.0f, r;
	if (g.scales2.w > 0)
	{
		float refd = max(light / atten * 0.5f, 32.0f);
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
	return clamp(r, 0, light);
}

struct ShadePoint
{
	float3	pos;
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

// unshadowed contribution of a light; returns false if none
bool eval_light(GpuLight l, ShadePoint sh, inout Rng rng, bool stochastic, out float3 rad, out float3 dir, out float dist)
{
	rad = 0; dir = 0; dist = 0;
	if (l.type == GLIGHT_TRI)
	{
		GpuTri t = Tris()[l.tri];
		StructuredBuffer<GpuVertex> verts = Vertices();
		GpuVertex v0 = verts[t.v0], v1 = verts[t.v1], v2 = verts[t.v2];
		float b0, b1, b2;
		if (stochastic)
		{
			float r1 = rnd(rng), r2 = rnd(rng), su = sqrt(r1);
			b0 = 1 - su; b1 = r2 * su; b2 = 1 - b0 - b1;
		}
		else b0 = b1 = b2 = 1.0f / 3;
		float3 p = float3(v0.px, v0.py, v0.pz) * b0 + float3(v1.px, v1.py, v1.pz) * b1 + float3(v2.px, v2.py, v2.pz) * b2;
		float3 d = p - sh.pos;
		float len = length(d);
		if (len < 1.0f) return false;
		d /= len;
		float cosr = dot(sh.n, d);
		if (cosr <= 0) return false;
		float cosl = -dot(float3(l.dx, l.dy, l.dz), d);
		if (cosl <= 0) return false;
		float2 uv = float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * b1 + float2(v2.u, v2.v) * b2;
		float3 alb, em; bool op;
		sample_material(t.matflags & 0xffff, uv, alb, em, op);
		float k = l.area * cosr * cosl / (PI * len * len);
		rad = em * k;
		dir = d;
		dist = len;
		return any(rad > 0);
	}
	float3 d = float3(l.ox, l.oy, l.oz) - sh.pos;
	if (stochastic && l.size > 0 && g.flags.x != 0)
		d += (float3(rnd(rng), rnd(rng), rnd(rng)) * 2 - 1) * l.size;
	float len = max(length(d), 0.5f);
	d /= len;
	if (len >= l.radius && l.falloff != 3) return false;
	float cosr = dot(sh.n, d);
	if (cosr <= 0) return false;
	float f = light_falloff(l, len);
	if (f <= 0) return false;
	if (l.style != 0)
		f *= g.lightstyles[l.style / 4][l.style & 3];
	if (l.type == GLIGHT_SPOT)
	{
		float cd = -dot(float3(l.dx, l.dy, l.dz), d);
		if (cd < l.cos_outer) return false;
		float spot = 1;
		if (l.cos_inner > l.cos_outer)
		{
			spot = saturate((cd - l.cos_outer) / (l.cos_inner - l.cos_outer));
			spot = spot * spot * (3 - 2 * spot);
		}
		f *= spot;
	}
	float k = f / 128.0f * g.scales.x * cosr;
	rad = float3(l.cr, l.cg, l.cb) * k;
	dir = d;
	dist = len;
	return true;
}

// A fire of path tracing (GLIGHT_FLAME, RT_FlameLightsFrame with rt_flame 0): a point on a
// triangle of the flame's animated mesh (instance l.tri), the triangle picked uniformly and the
// point uniformly over its area, so the inverse of its density is the count of the triangles
// times the area of the one picked.  Fire gives off light on both sides.  The light of the
// point is that of its texel of the instance's skin, by the map's style.
//
// It is a function of its own, called only where path tracing picks its lights: as a branch of
// eval_light it went into the loop of the deterministic lighting too (direct_lighting keeps
// MAX_KEEP lights in registers there), and the Direct3D 12 driver's tracer got two to three
// times slower for it, with or without a fire in the scene.  The point is found in the mesh's
// space and moved into the world with the two edges that give the triangle's normal and area:
// fewer values live at once than with three vertices moved.
bool eval_flame_light(GpuLight l, ShadePoint sh, inout Rng rng, out float3 rad, out float3 dir, out float dist)
{
	rad = 0; dir = 0; dist = 0;
	GpuInstance inst = Instances()[l.tri];
	GpuMesh mesh = Meshes()[inst.mesh];
	uint count = mesh.nOpaque + mesh.nAlpha + mesh.nSpecial;
	if (count == 0)
		return false;
	GpuTri t = Tris()[mesh.triOffset + min((uint)(rnd(rng) * count), count - 1)];
	StructuredBuffer<GpuVertex> verts = Vertices();
	GpuVertex v0 = verts[t.v0], v1 = verts[t.v1], v2 = verts[t.v2];
	float r1 = rnd(rng), r2 = rnd(rng), su = sqrt(r1);
	float b1 = r2 * su, b2 = su - b1;		// (b0 = 1 - su)
	float3 q0 = float3(v0.px, v0.py, v0.pz);
	float3 e1 = float3(v1.px, v1.py, v1.pz) - q0, e2 = float3(v2.px, v2.py, v2.pz) - q0;
	float3 p = transform_point(inst.xf0, inst.xf1, inst.xf2, q0 + e1 * b1 + e2 * b2);
	float3 n = cross(transform_dir(inst.xf0, inst.xf1, inst.xf2, e1), transform_dir(inst.xf0, inst.xf1, inst.xf2, e2));
	float twiceArea = length(n);
	if (twiceArea < 1e-6f)
		return false;
	float3 d = p - sh.pos;
	float len = length(d);
	if (len < 1.0f)
		return false;
	d /= len;
	float cosr = dot(sh.n, d);
	if (cosr <= 0)
		return false;
	float cosl = abs(dot(n, d)) / twiceArea;
	if (cosl <= 0)
		return false;
	float2 uv0 = float2(v0.u, v0.v);
	float2 uv = uv0 + (float2(v1.u, v1.v) - uv0) * b1 + (float2(v2.u, v2.v) - uv0) * b2;
	float3 alb, em;
	bool op;
	sample_material(inst.skin, uv, alb, em, op);
	float k = 0.5f * twiceArea * (float)count * cosr * cosl / (PI * len * len);
	if (l.style != 0)
		k *= g.lightstyles[(l.style / 4) & 15][l.style & 3];
	rad = em * k;
	dir = d;
	dist = len;
	return any(rad > 0.0f);
}


bool eval_sun(ShadePoint sh, inout Rng rng, bool stochastic, out float3 rad, out float3 dir)
{
	rad = 0; dir = g.sun_dir.xyz;
	if (g.sun_dir.w <= 0 || g.scales.z <= 0) return false;
	if (stochastic && g.flags.x != 0)
	{
		float ang = max(g.sun_color.w, 0.25f);
		dir = cone_sample(rng, g.sun_dir.xyz, cos(ang * PI / 180.0f));
	}
	float cosr = dot(sh.n, dir);
	if (cosr <= 0) return false;
	rad = g.sun_color.rgb * (g.scales.z * cosr);
	return true;
}

//============================================================================
// shadow rays: inline ray queries (DXR 1.1), no shaders invoked
// 0 = visible, 1 = blocked by static world geometry, 2 = blocked by a dynamic object
//============================================================================
#define SHADOW_VISIBLE	0
#define SHADOW_STATIC	1
#define SHADOW_DYNAMIC	2

// Whether something of the mask's instances lies between o and o + d tmax; blocker: the record
// of the instance whose triangle ended the search (the first one found, not the nearest)
bool occluded_by(float3 o, float3 d, float tmax, uint mask, out uint blocker)
{
	RayDesc ray;
	ray.Origin = o; ray.Direction = d; ray.TMin = 0; ray.TMax = tmax;
	RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
	q.TraceRayInline(Scene, RAY_FLAG_NONE, mask, ray);
	while (q.Proceed())
	{
		if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
		{
			// alpha tested geometry: sample the texture
			uint rec;
			uint ti = gpu_tri_index(q.CandidateInstanceID(), q.CandidateGeometryIndex(), q.CandidatePrimitiveIndex(), rec);
			if (alpha_test_tri(ti, q.CandidateTriangleBarycentrics()))
				q.CommitNonOpaqueTriangleHit();
		}
	}
	blocker = 0;
	if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
		return false;
	blocker = q.CommittedInstanceID() & 0x7fffffu;
	return true;
}

bool occluded(float3 o, float3 d, float tmax, uint mask)
{
	uint blocker;
	return occluded_by(o, d, tmax, mask, blocker);
}

// path tracing never separates static from dynamic occluders (Ls is unused
// there), so a blocked ray costs one query instead of two
// (ray tracing: a blocked ray is static when the world blocks it, which the first query tells
// when the world is what ended it; only a ray something else ended needs the second query)
int shadow_ray(ShadePoint sh, float3 dir, float dist, bool pathtrace)
{
	float3 o = sh.pos + sh.gn * RAY_EPS;
	uint blocker;
	if (!occluded_by(o, dir, dist - RAY_EPS, GMASK_SHADOW, blocker))
		return SHADOW_VISIBLE;
	if (pathtrace)
		return SHADOW_DYNAMIC;
	if (Instances()[blocker].mask & GMASK_WORLD)
		return SHADOW_STATIC;
	return occluded(o, dir, dist - RAY_EPS, GMASK_WORLD) ? SHADOW_STATIC : SHADOW_DYNAMIC;
}

//============================================================================
// direct lighting (same two strategies as the CPU integrator)
//============================================================================
#define MAX_KEEP	8

void direct_lighting(ShadePoint sh, inout Rng rng, bool pathtrace, out float3 L, out float3 Ls)
{
	L = 0; Ls = 0;
	StructuredBuffer<int> lists = LightLists();
	StructuredBuffer<GpuLight> lights = Lights();
	// list lengths are capped by the scene builder (GMAX_LIST_LIGHTS); the clamp
	// keeps a stale list offset from turning into a loop over thousands of lights
	int n = (sh.lightlist >= 0) ? clamp(lists[sh.lightlist], 0, GMAX_LIST_LIGHTS) : 0;
	int ndl = (int)g.counts.x - (int)g.counts.z;
	int total = n + ndl;
	float3 rad, dir;
	float dist;

	// sun
	if (eval_sun(sh, rng, pathtrace || g.flags.x != 0, rad, dir))
	{
		int vis = shadow_ray(sh, dir, 1e6f, pathtrace);
		if (vis != SHADOW_STATIC) Ls += rad;
		if (vis == SHADOW_VISIBLE) L += rad;
	}
	if (total == 0)
		return;

	if (pathtrace)
	{
		int M = min(max((int)g.counts.w, 1), total);
		float wsum = 0, cw = 0;
		float3 crad = 0, cdir = 0;
		float cdist = 0;
		int chosen = -1;
		[loop]
		for (int i = 0; i < M; i++)
		{
			int idx = min((int)(rnd(rng) * total), total - 1);
			int li = idx < n ? lists[sh.lightlist + 1 + idx] : (int)g.counts.z + (idx - n);
			GpuLight l = lights[li];
			bool lit;
			if (l.type == GLIGHT_FLAME)
				lit = eval_flame_light(l, sh, rng, rad, dir, dist);
			else
				lit = eval_light(l, sh, rng, true, rad, dir, dist);
			if (!lit)
				continue;
			float w = luminance(rad);
			wsum += w;
			if (rnd(rng) * wsum < w)
			{
				chosen = idx; cw = w; crad = rad; cdir = dir; cdist = dist;
			}
		}
		if (chosen >= 0 && cw > 0)
		{
			float k = (float)total * wsum / ((float)M * cw);
			if (shadow_ray(sh, cdir, cdist, true) == SHADOW_VISIBLE)
				L += crad * k;
		}
		return;
	}

	// deterministic: all lights, shadow rays for the strongest K.  The K strongest
	// lights live in registers: every array access below has a static index (the
	// loops are unrolled), because dynamically indexed local arrays made the
	// Qualcomm shader compiler fail once this function was instantiated twice
	// (primary surface and the surfaces seen through liquids) in a compute shader.
	int K = min((int)g.flags.y, MAX_KEEP);
	bool stochastic = g.flags.x != 0;
	float3 krad[MAX_KEEP], kdir[MAX_KEEP];
	float kdist[MAX_KEEP], klum[MAX_KEEP];		// klum < 0: empty slot
	bool kdyn[MAX_KEEP];
	[unroll]
	for (int k = 0; k < MAX_KEEP; k++)
	{
		krad[k] = 0; kdir[k] = 0; kdist[k] = 0; klum[k] = -1; kdyn[k] = false;
	}
	[loop]
	for (int i = 0; i < total; i++)
	{
		int li = i < n ? lists[sh.lightlist + 1 + i] : (int)g.counts.z + (i - n);
		GpuLight l = lights[li];
		if (!eval_light(l, sh, rng, stochastic, rad, dir, dist))
			continue;
		float lum = luminance(rad);
		bool dyn = l.type == GLIGHT_DLIGHT;		// dynamic lights are not part of the lightmaps
		if (K <= 0)
		{
			L += rad;
			if (!dyn) Ls += rad;
			continue;
		}
		// the weakest kept light (slot K-1)
		float wlum = -1; float3 wrad = 0; bool wdyn = false;
		[unroll]
		for (int k = 0; k < MAX_KEEP; k++)
			if (k == K - 1) { wlum = klum[k]; wrad = krad[k]; wdyn = kdyn[k]; }
		if (lum > wlum)
		{
			// the new light enters the kept set; the light it pushes out is lit unshadowed
			if (wlum >= 0)
			{
				L += wrad;
				if (!wdyn) Ls += wrad;
			}
			[unroll]
			for (int k = MAX_KEEP - 1; k >= 0; k--)
			{
				if (k < K && klum[k] < lum)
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
	// reads with a dynamic index are fine, only the shifting writes above had to be static
	[loop]
	for (int j = 0; j < K; j++)
	{
		if (klum[j] < 0)
			break;
		int vis = shadow_ray(sh, kdir[j], kdist[j], false);
		if (vis != SHADOW_STATIC && !kdyn[j]) Ls += krad[j];
		if (vis == SHADOW_VISIBLE) L += krad[j];
	}
}
#endif
