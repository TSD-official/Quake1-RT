/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_local.h -- data structures shared by the ray tracing subsystem
//
// The scene representation is designed to be consumed by both the SIMD CPU
// tracer and the DirectX Raytracing backend: triangle meshes with per-triangle
// material/surface ids, instances with 3x4 transforms, a material table with
// RGBA8 textures (alpha channel encodes opaque / emissive / transparent texels),
// analytic lights with the map compiler's falloff formulas, emissive triangle
// lights, and per-surface light lists for next event estimation.

#ifndef RT_LOCAL_H
#define RT_LOCAL_H

#include "quakedef.h"
#include "rt.h"
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

#define RT_PI			3.14159265358979323846f
#define RT_INV_PI		0.31830988618379067154f

#ifdef _MSC_VER
#define RT_ALIGN(n)		__declspec(align(n))
#define RT_INLINE		static __forceinline
#define RT_RESTRICT		__restrict
#define RT_THREAD_LOCAL	__declspec(thread)
#else
#define RT_ALIGN(n)		__attribute__((aligned(n)))
#define RT_INLINE		static inline __attribute__((always_inline))
#define RT_RESTRICT		__restrict__
#define RT_THREAD_LOCAL	__thread
#endif

// target architecture: selects the SIMD kernels (rt_kernels.c) and the CPU detection (rt_main.c).
// ARM64EC (the ARM64 build that loads x64 DLLs, see CMakeLists.txt) is ARM64 code for which the
// compiler also defines _M_X64, so it has to be asked about first.
#if defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__aarch64__)
#define RT_ARCH_ARM64	1
#else
#define RT_ARCH_X64		1
#endif

//============================================================================
// limits
//============================================================================
#define RT_MAX_MESHES		16384
#define RT_MAX_INSTANCES	8192
#define RT_MAX_MATERIALS	4096
#define RT_MAX_LIGHTS		131072
#define RT_MAX_LIGHTSTYLES	64
#define RT_FRAME_LIGHTLIST	(1<<18)	// ints reserved for per-frame instance light lists
#define RT_MAX_LIST_LIGHTS	64		// strongest lights kept per surface / instance list

//============================================================================
// triangle flags (stored per triangle and in the packed BVH leaves)
//============================================================================
#define RT_TF_SKY			0x0001		// sky surface: hit = environment, never occludes
#define RT_TF_LIQUID		0x0002		// water/slime/lava/teleporter: warped, translucent
#define RT_TF_ALPHATEST		0x0004		// '{' textures: alpha 0 texels are holes
#define RT_TF_EMISSIVE		0x0008		// material has emissive texels
#define RT_TF_NOSHADOW		0x0010		// does not occlude shadow rays
#define RT_TF_TWOSIDED		0x0020		// no backface culling
#define RT_TF_LAVA			0x0040		// fully emissive liquid
#define RT_TF_MIRROR		0x0080		// perfect mirror (unused by default)
#define RT_TF_ALIAS			0x0100		// alias model triangle (smooth normals)
#define RT_TF_SPRITE		0x0200		// camera facing sprite/particle quad
#define RT_TF_VIEWMODEL		0x0400

// instance / ray masks
#define RT_MASK_WORLD		0x01
#define RT_MASK_BMODEL		0x02
#define RT_MASK_ALIAS		0x04
#define RT_MASK_VIEWMODEL	0x08
#define RT_MASK_PARTICLES	0x10
#define RT_MASK_SPRITE		0x20
#define RT_MASK_FLAME		0x40		// a flame's volume (rt_flame.c): no ray meets it
#define RT_MASK_ALL			0xff
#define RT_MASK_SHADOW		(RT_MASK_WORLD|RT_MASK_BMODEL|RT_MASK_ALIAS)	// what casts shadows

// material flags
#define RT_MF_SKY			0x0001
#define RT_MF_LIQUID		0x0002
#define RT_MF_ALPHATEST		0x0004
#define RT_MF_EMISSIVE		0x0008		// has emissive (fullbright) texels
#define RT_MF_FULLBRIGHT	0x0010		// entire texture emits
#define RT_MF_LAVA			0x0020
#define RT_MF_WATER			0x0040
#define RT_MF_SLIME			0x0080
#define RT_MF_TELEPORT		0x0100
#define RT_MF_ALIAS			0x0200
#define RT_MF_METAL			0x0400
#define RT_MF_NOSHADOW		0x0800
#define RT_MF_MIRROR		0x1000
#define RT_MF_SPRITE		0x2000
#define RT_MF_FLAME		0x4000		// animated fire mesh

// alpha channel encoding of material texels
#define RT_ALPHA_OPAQUE		255
#define RT_ALPHA_EMISSIVE	254
#define RT_ALPHA_HOLE		0

// sprite / particle quads pack their shading data into rt_tri_t.surf; bit 31 is
// always set, so the value is negative as an int and never a surface index
#define RT_BB_MARK			0x80000000u
#define RT_BB_PARTICLE		0		// soft round particle, color in the vertex normals, uv 0..1
#define RT_BB_SPRITE		1		// textured sprite, alpha tested, uv in texels
#define RT_BB_PACK(alpha,emit,kind,glow)	(RT_BB_MARK | ((uint32_t)(alpha) & 0xffu) | (((uint32_t)(emit) & 0xffu) << 8) | (((uint32_t)(kind) & 0xfu) << 16) | (((uint32_t)(glow) & 0xffu) << 20))
#define RT_BB_ALPHA(p)		((p) & 0xffu)			// coverage * 255
#define RT_BB_EMIT(p)		(((p) >> 8) & 0xffu)	// emissive fraction * 255 (the rest is lit albedo)
#define RT_BB_KIND(p)		(((p) >> 16) & 0xfu)
#define RT_BB_GLOW(p)		(((p) >> 20) & 0xffu)	// emission multiplier * 16

//============================================================================
// geometry
//============================================================================
typedef struct rt_vertex_s
{
	float		pos[3];
	float		uv[2];			// texels
	float		nrm[3];			// smooth normal (alias) or face normal
} rt_vertex_t;

typedef struct rt_tri_s
{
	uint32_t	v[3];
	uint16_t	mat;
	uint16_t	flags;
	uint32_t	surf;			// world surface index (lightmap / light list), 0xffffffff = none
} rt_tri_t;

// 8-wide BVH node: SoA child bounds + child references.  256 bytes = 4 cache lines.
// child encoding: 0 = empty, bit31 clear = inner node index,
// bit31 set = leaf: bits 0..23 first triangle pack, bits 24..30 pack count.
typedef struct RT_ALIGN(32) rt_bvh8_node_s
{
	float		bmin[3][8];
	float		bmax[3][8];
	uint32_t	child[8];
	uint32_t	pad[8];
} rt_bvh8_node_t;

#define RT_LEAF_BIT			0x80000000u
#define RT_LEAF_FIRST(c)	((c) & 0x00ffffffu)
#define RT_LEAF_COUNT(c)	(((c) >> 24) & 0x7fu)
#define RT_MAKE_LEAF(first,count)	(RT_LEAF_BIT | ((uint32_t)(count) << 24) | (uint32_t)(first))

// 8 triangles, SoA (vertex 0 + two edges), ready for SIMD intersection
typedef struct RT_ALIGN(32) rt_tripack_s
{
	float		v0x[8], v0y[8], v0z[8];
	float		e1x[8], e1y[8], e1z[8];
	float		e2x[8], e2y[8], e2z[8];
	uint32_t	prim[8];		// triangle index, 0xffffffff = empty lane
	uint32_t	flags[8];
} rt_tripack_t;

typedef struct rt_mesh_s
{
	int				numverts, numtris;
	rt_vertex_t		*verts;
	rt_tri_t		*tris;
	rt_bvh8_node_t	*nodes;
	int				numnodes;
	rt_tripack_t	*packs;
	int				numpacks;
	float			bmin[3], bmax[3];
	int				flags;			// RT_MESH_*
	int				dynamic;		// rebuilt every frame (particles)
	int				gpu_id;			// backend handle (-1 = not uploaded)
	int				gpu_version;	// bumped when geometry changes
	struct model_s	*model;			// source model (NULL for generated meshes)
	int				frame;			// alias frame pose
	int				pose;
} rt_mesh_t;

#define RT_MESH_WORLD		1
#define RT_MESH_BMODEL		2
#define RT_MESH_ALIAS		4
#define RT_MESH_SPRITE		8
#define RT_MESH_PARTICLES	16
#define RT_MESH_FLAME		32		// a flame's volume (rt_flame.c): drawn by the backend's flame pass alone

typedef struct rt_instance_s
{
	int			mesh;
	float		xform[3][4];	// object -> world (rotation*scale | translation)
	float		inv[3][4];		// world -> object
	float		bmin[3], bmax[3];
	uint32_t	mask;
	int			lightlist;		// light list for dynamic objects (-1: use triangle surface lists)
	int			entity;			// entity number for temporal identification
	float		alpha;
	int			skin;			// alias skin material offset
	int			flags;
} rt_instance_t;

// top-level BVH over instances (binary, built every frame)
typedef struct rt_tlas_node_s
{
	float		bmin[3], bmax[3];
	int			left;			// child index, or -1 for leaf
	int			right;			// leaf: instance index
	int			count;			// leaf: instance count (leaf instances are consecutive in tlas_order)
	int			pad;
} rt_tlas_node_t;

//============================================================================
// materials
//============================================================================
typedef struct rt_material_s
{
	char		name[32];
	int			flags;
	int			width, height;
	unsigned	*rgba;			// width*height sRGB albedo, alpha = opaque / emissive / hole
	float		roughness;
	float		metalness;
	float		emissive_scale;	// radiance multiplier for emissive texels
	float		emissive_color[3];	// emissive tint (surface light templates)
	float		emissive_avg[3];	// mean emissive radiance (linear) over the texture, for light power
	float		emissive_frac;	// fraction of emissive texels
	float		alpha;			// 1 = opaque; liquids < 1
	float		ior;
	float		tint[3];		// albedo multiplier
	int			anim_next;		// next animation frame material (-1 none)
	int			anim_total, anim_min, anim_max;
	int			alt_anims;
	int			gpu_id;
	struct texture_s *texture;	// world texture (NULL for alias skins)
} rt_material_t;

//============================================================================
// lights
//============================================================================
#define RT_LIGHT_POINT		0
#define RT_LIGHT_SPOT		1
#define RT_LIGHT_TRI		2		// emissive world triangle
#define RT_LIGHT_DLIGHT		3		// dynamic light (per frame)
#define RT_LIGHT_SUN		4		// stored separately
#define RT_LIGHT_FLAME		5		// animated mesh emitter; tri is an instance index

// map compiler falloff formulas ("delay" key)
#define RT_FALLOFF_LINEAR	0
#define RT_FALLOFF_INVERSE	1
#define RT_FALLOFF_INVERSE2	2
#define RT_FALLOFF_INFINITE	3
#define RT_FALLOFF_LOCALMIN	4
#define RT_FALLOFF_INVERSE2A	5

typedef struct rt_light_s
{
	int			type;
	int			flame;			// map fire light eligible for mesh emission
	float		origin[3];
	float		color[3];		// linear color (0..1)
	float		intensity;		// map light value (255 = full)
	float		atten;			// "wait"
	int			falloff;		// "delay"
	float		radius;			// cutoff distance (contribution below threshold)
	float		size;			// emitter radius for soft shadows ("_deviance")
	float		dir[3];			// spot direction / triangle normal
	float		cos_outer, cos_inner;	// spot cone
	int			style;			// light style (0 = static)
	int			tri;			// RT_LIGHT_TRI: triangle index in the world mesh
	float		area;			// RT_LIGHT_TRI: triangle area
	float		power;			// importance (relative)
	int			leaf;			// leaf containing the light origin
} rt_light_t;

typedef struct rt_sun_s
{
	int			present;
	float		dir[3];			// direction towards the sun (normalized)
	float		color[3];		// linear
	float		intensity;		// map value
	float		deviance;		// angular radius in degrees
	float		sky_color[3];	// sunlight2 (sky dome)
	float		sky_intensity;
	float		ground_color[3];	// sunlight3
	float		ground_intensity;
} rt_sun_t;

//============================================================================
// world surface info (for lightmaps and light lists)
//============================================================================
typedef struct rt_surf_s
{
	float		vecs[2][4];
	int			texturemins[2];
	int			extents[2];
	int			lightofs;		// -1 = no lightmap
	byte		styles[4];
	int			lightlist;		// offset into scene lightlist_data (count first)
	int			leaf;			// a leaf this surface belongs to
	float		normal[3];
	float		dist;
	int			flags;
} rt_surf_t;

//============================================================================
// sky
//============================================================================
typedef struct rt_sky_s
{
	int			has_box;
	int			size;			// cubemap face size
	unsigned	*faces[6];		// rt, bk, lf, ft, up, dn  (Quake order)
	float		avg[3];			// average linear radiance of the box
	int			has_classic;
	byte		sky_solid[128*128];	// classic quake sky layers (palette indices)
	byte		sky_alpha[128*128];
	char		name[64];
} rt_sky_t;

//============================================================================
// camera / frame
//============================================================================
typedef struct rt_camera_s
{
	float		org[3];
	float		forward[3], right[3], up[3];
	float		tanx, tany;		// half fov tangents
	int			w, h;			// render resolution
	int			vx, vy, vw, vh;	// viewport in the 8-bit buffer
	float		znear;
} rt_camera_t;

typedef struct rt_stats_s
{
	double		scene_ms, trace_ms, denoise_ms, present_ms;
	double		nr_ms;				// round trip of the last frame through the DLSS-NR daemon (rt_nr), 0 = none
	double		wait_ms;			// GPU backends: the CPU waited this long for the GPU (the frame before last) - not part of scene_ms
	int			rays;
	int			instances, meshes_built;
	int			lights_visible;
	const char	*isa;
	int			threads;
	int			frame_spp;
} rt_stats_t;

//============================================================================
// scene
//============================================================================
typedef struct rt_scene_s
{
	qboolean		loaded;
	int				map_version;		// bumped on RT_NewMap

	rt_mesh_t		*meshes[RT_MAX_MESHES];
	int				nummeshes;
	int				world_mesh;			// mesh of submodel 0
	int				*bmodel_mesh;		// per submodel (index 0 = world)
	int				numbmodels;

	rt_instance_t	insts[RT_MAX_INSTANCES];
	int				numinsts;
	int				tlas_order[RT_MAX_INSTANCES];
	rt_tlas_node_t	*tlas;
	int				numtlas;

	rt_material_t	mats[RT_MAX_MATERIALS];
	int				nummats;
	int				mat_notexture;

	rt_light_t		*lights;
	int				numlights, maxlights;
	int				numstaticlights;	// entity + emissive lights (dlights appended per frame)
	rt_sun_t		sun;
	float			ambient[3];			// constant ambient (worldspawn "_ambient" / rt_ambient)

	rt_surf_t		*surfs;
	int				numsurfs;
	int				*lightlist_data;	// per surface: [count, id0, id1, ...]
	int				lightlist_size;
	int				*leaf_lightlist;	// per leaf offset into lightlist_data (for dynamic objects)
	int				lightlist_capacity;	// static lists + per-frame instance lists
	int				frame_lightlist_pos;	// append position for per-frame lists (reset every frame)
	int				numleafs;
	int				dlight_list;		// offset of the per-frame dynamic light list

	byte			*lightdata;			// grayscale lightmap samples
	byte			*lightdata_rgb;		// .lit samples or NULL
	float			lightstyle[RT_MAX_LIGHTSTYLES];	// current style scale (1.0 = normal)

	rt_sky_t		sky;
	float			fog[4];				// density, r, g, b
	float			map_fog_density;	// density before the saved menu override
	int				warp;				// underwater screen warp for the presentation
	float			warp_phase;			// cl.time * SPEED (phase of the classic sine warp)
	float			blend_scale[3];		// palette color shift of the presentation (cshifts):
	float			blend_add[3];		// out = in * scale + add, sRGB 0..1

	rt_camera_t		cam, prevcam;
	int				framecount;
	rt_stats_t		stats;
	int				cpu_bvh;			// build CPU BVHs for new meshes (CPU tracer active)
	int				statics;			// the frame's instances include the static entities (the rasterizer of the Metal backend, see RT_SceneBuildFrame)
	int				flames;				// Quake's flames are volumes this frame (rt_flame.c)

	float			palette_linear[256][3];	// palette as linear RGB
	byte			palette[768];
} rt_scene_t;

extern rt_scene_t	rt_scene;

//============================================================================
// rays and hits (CPU)
//============================================================================
typedef struct rt_ray_s
{
	float		o[3];
	float		d[3];
	float		tmin, tmax;
	uint32_t	mask;			// instance mask
	uint32_t	ignore_flags;	// triangle flags that do not hit (e.g. RT_TF_NOSHADOW for shadow rays)
} rt_ray_t;

typedef struct rt_hit_s
{
	float		t;
	float		u, v;			// barycentric weights of vertex 1 and 2
	int			inst;			// instance index (-1 = miss)
	int			prim;			// triangle index in the mesh
	int			mesh;
} rt_hit_t;

//============================================================================
// SIMD kernels (rt_kernels.c, compiled per ISA)
//============================================================================
// one pass of the denoiser's a-trous filter on planar buffers (rt_denoise.c)
typedef struct rt_atrous_s
{
	int			w, h, step;
	const float	*in;		// planes of w*h floats: red, green, blue, variance
	float		*out;		// the same for the result
	const float	*normal;	// planes: x, y, z
	const float	*depth;
	const int	*objid;
	float		*history;	// the result's rgb also goes here (4 floats a pixel), or NULL
} rt_atrous_t;

typedef struct rt_kernels_s
{
	const char	*name;
	// closest hit against one mesh BVH, ray in object space; updates hit if closer
	void		(*intersect_mesh)(const rt_mesh_t *mesh, const rt_ray_t *ray, rt_hit_t *hit, int inst);
	// any hit (occlusion) against one mesh; returns true if occluded
	int			(*occluded_mesh)(const rt_mesh_t *mesh, const rt_ray_t *ray);
	// a-trous filter for count pixels of row y from x on, all of whose taps' columns lie
	// inside the image; returns how many it did (whole vectors, the rest is left to the caller).
	// The x64 kernels have one; ARM64 filters in rt_denoise.c with NEON (NULL here).
	int			(*atrous_span)(const rt_atrous_t *job, int y, int x, int count);
} rt_kernels_t;

#ifdef RT_ARCH_ARM64
extern const rt_kernels_t rt_kernels_neon;
#else
extern const rt_kernels_t rt_kernels_sse4;
extern const rt_kernels_t rt_kernels_avx2;
extern const rt_kernels_t rt_kernels_avx512;
#endif
extern const rt_kernels_t *rt_kern;		// active

// alpha test callback used by kernels for RT_TF_ALPHATEST triangles
int RT_AlphaTest (const rt_mesh_t *mesh, int prim, float u, float v);

//============================================================================
// rt_bvh.c
//============================================================================
void RT_BuildMeshBVH (rt_mesh_t *mesh);
void RT_FreeMeshBVH (rt_mesh_t *mesh);
void RT_BuildTLAS (void);
void RT_FreeTLAS (void);

//============================================================================
// rt_scene.c
//============================================================================
void RT_SceneInit (void);
void RT_SceneShutdown (void);
void RT_SceneNewMap (void);
void RT_SceneBuildFrame (void);			// gathers instances for the current frame
rt_mesh_t *RT_AllocMesh (void);
void RT_FreeMesh (rt_mesh_t *mesh);
void RT_MeshFinish (rt_mesh_t *mesh);	// compute bounds, build BVH
void RT_BuildMissingBVHs (void);		// when switching to the CPU tracer
int RT_AliasMesh (struct entity_s *ent, int *skinmat);	// mesh index for the entity's model/frame
void RT_ComputeInverse (const float m[3][4], float inv[3][4]);
void RT_TransformPoint (const float m[3][4], const float *p, float *out);
void RT_TransformDir (const float m[3][4], const float *d, float *out);
int RT_PointLeaf (const float *p);
void RT_LeafBounds (int leaf, float *bmin, float *bmax);

//============================================================================
// rt_material.c
//============================================================================
void RT_MaterialsInit (void);
void RT_MaterialsNewMap (void);
int RT_MaterialForTexture (struct texture_s *tx);
int RT_IsFlameModel (const struct model_s *mod);
int RT_MaterialForAliasSkin (struct model_s *mod, int skinnum, const byte *pixels, int w, int h);
int RT_MaterialForSprite (struct model_s *mod, int framenum, const byte *pixels, int w, int h);
int RT_MaterialParticle (void);
int RT_MaterialParticleColor (int color);
void RT_LoadMaterialOverrides (void);
void RT_ApplyMaterialOverride (rt_material_t *m);
RT_INLINE unsigned RT_SampleTexel (const rt_material_t *m, int x, int y)
{
	x = x % m->width; if (x < 0) x += m->width;
	y = y % m->height; if (y < 0) y += m->height;
	return m->rgba[y * m->width + x];
}
void RT_SampleMaterial (const rt_material_t *m, float s, float t, float *albedo, float *emissive, int *alpha);
int RT_MaterialAnimated (int mat, int alternate, double time);

//============================================================================
// rt_lights.c
//============================================================================
void RT_LightsNewMap (void);
void RT_LightsFrame (void);				// dynamic lights, styles
void RT_FlameLightsFrame (void);			// bind animated emitters after instances

//============================================================================
// rt_flame.c: the flames as volumes
//============================================================================
extern cvar_t	rt_flame, rt_flame_haze, rt_flame_bright;
extern cvar_t	rt_fog_override;
extern int		rt_gpu_flames;			// the backend draws them (Metal, Direct3D 12, Vulkan)
void RT_FlameInit (void);
void RT_FlameBeginFrame (void);			// the animated shapes of the frame
typedef struct
{
	int		mesh;
	float	m[3][4];		// unit flame -> world
	float	strength;
} rt_flame_part_t;
#define RT_FLAME_PARTS	4
int RT_FlameEntity (entity_t *ent, rt_flame_part_t *parts, int maxparts);	// 0: Quake's model stays
void RT_FlameEndFrame (void);			// the lights of the flames placed
void RT_FlameSceneReset (void);
qboolean RT_FlameFireTri (struct model_s *mod, int tri);	// the triangle is fire (not the torch's handle)
int RT_FlameRestMesh (entity_t *ent, int *skinmat);		// rt_scene.c: the model without its fire, or -1
qboolean RT_FlameScreenRect (int rw, int rh, int *rect);	// the render pixels the flames can cover: x0, y0, x1, y1 (false: none)
void RT_LightsFree (void);
float RT_LightFalloff (const rt_light_t *l, float dist);
void RT_ParseWorldspawn (const char *entities);
void RT_ParseSurfaceLights (const char *entities);	// ericw-tools _surface light templates
int RT_SurfaceLightForTexture (const char *name, float *light, float *color, int *spotlight);
void RT_BuildLightLists (void);
int RT_InstanceLightList (const float *bmin, const float *bmax);	// per-frame list for a dynamic object
void RT_AddEmissiveLights (void);

//============================================================================
// rt_image.c
//============================================================================
unsigned *RT_LoadTGA (const char *name, int *width, int *height);	// RGBA8, malloc'd
void RT_LoadSkybox (const char *name);
void RT_FreeSky (void);
void RT_SampleSky (const float *dir, float *rgb);		// linear radiance (visible sky)
void RT_SkyLightRadiance (const float *dir, float *rgb);	// linear radiance used for lighting

//============================================================================
// rt_threads.c
//============================================================================
typedef void (*rt_job_fn)(int index, int thread, void *user);
void RT_ThreadsInit (int count);
void RT_ThreadsShutdown (void);
int RT_ThreadCount (void);
void RT_ParallelFor (int count, rt_job_fn fn, void *user);	// blocks until all jobs ran

//============================================================================
// rt_integrator.c (CPU renderer)
//============================================================================
void RT_CPUInit (void);
void RT_CPUShutdown (void);
void RT_CPURender (void);				// renders the current frame into vid_rt_image
void RT_CPUResize (int w, int h);
void RT_TraceClosest (const rt_ray_t *ray, rt_hit_t *hit);
int RT_TraceOccluded (const rt_ray_t *ray);
void RT_Tonemap (const float *rgb, float exposure, int mode, unsigned char *out);

//============================================================================
// rt_denoise.c
//============================================================================
typedef struct rt_gbuffer_s
{
	int			w, h;
	float		*color;			// rgb radiance (demodulated: divided by albedo)
	float		*albedo;		// rgb
	float		*emissive;		// rgb (not denoised)
	float		*normal;		// xyz
	float		*wpos;			// xyz world position
	float		*depth;			// view depth (0 = sky/miss)
	int			*objid;			// instance id (temporal consistency)
	float		*moments;		// 2 per pixel (luminance mean, mean of squares)
	float		*history;		// accumulated color (rgb) + history length (4 per pixel)
	float		*prev_history;
	float		*prev_moments;
	float		*prev_normal;
	float		*prev_depth;
	float		*prev_wpos;
	int			*prev_objid;
	float		*tmp0, *tmp1;	// filter ping-pong (rgb + variance = 4)
	float		*out;			// final rgb
	int			valid_history;
} rt_gbuffer_t;

void RT_GBufferAlloc (rt_gbuffer_t *g, int w, int h);
void RT_GBufferFree (rt_gbuffer_t *g);
void RT_Denoise (rt_gbuffer_t *g, const rt_camera_t *cam, const rt_camera_t *prevcam, int enable_temporal, int enable_spatial, int max_history);

//============================================================================
// DXR backend (dxr/dxr_backend.cpp) - C interface
//============================================================================
#ifdef __cplusplus
extern "C" {
#endif
qboolean DXR_Available (void);
qboolean DXR_Init (void *hwnd, int width, int height);
void DXR_Shutdown (void);
void DXR_NewMap (void);
void DXR_RenderFrame (void);			// uses rt_scene (instances/lights/camera) and vid.buffer overlay
// software rasterizer view (palette indices, z codes of RT_RasterView) through the upscaler; false = upscaler unavailable
qboolean DXR_RenderRasterFrame (const byte *color, const unsigned short *zcodes, int w, int h);
void DXR_Present (void);
qboolean DXR_ReadbackPresent (unsigned *dst);
const char *DXR_AdapterName (void);
void DXR_FrameGenInfo (char *buf, int size);	// one line about frame generation (rt_fg) for rt_info and the statistics
qboolean DXR_NeedsRestart (void);		// rt_fg asks for the other kind of swap chain: shut the backend down and start it again
int DXR_ImagesPresented (void);			// images handed to the display so far (frames and generated frames)
// The backends that present every frame (Metal on macOS, Vulkan on Windows: see
// RT_GpuPresentsAll) have more to say; the Direct3D 12 backend answers false and
// ignores the rest:
qboolean DXR_CanTrace (void);			// the GPU has ray tracing (rt_mode 2)
qboolean DXR_CanDraw (void);			// the backend has its rasterizer (rt_mode 3)
void DXR_RenderDrawnFrame (void);		// rt_mode 3: as DXR_RenderFrame, but the scene is drawn by the GPU and lit by the lightmaps
void DXR_RenderCpuFrame (void);			// this update's 3D view is the CPU tracer's image (vid_rt_image)
void DXR_RenderSoftFrame (void);		// this update's image is the software rasterizer's own, in the 8-bit buffer
void DXR_CrashDump (FILE *f);			// what the backend knows about a crash (rtquake_crash.txt)

// rt_gpu.c: which GPU backend runs (rt_api).  The Windows builds have Direct3D 12 and
// Vulkan in one executable; macOS has Metal.
#define RT_API_D3D12	0
#define RT_API_VULKAN	1
#define RT_API_METAL	2
int RT_GpuApi (void);					// the backend that runs, or that would run if one were started
const char *RT_GpuApiName (void);		// "Direct3D 12", "Vulkan", "Metal"
qboolean RT_GpuPresentsAll (void);		// the running backend presents every frame, whatever renders it (Metal, Vulkan)
qboolean RT_GpuEnsure (void);			// starts or stops the backend that presents every frame as rt_api says; true while one runs
void RT_GpuInit (void);					// registers rt_api (RT_Init)
void RT_GpuSwitched (void);				// rt_main.c: the backend that runs has changed; every renderer starts anew

#ifdef _WIN32
// rt_nr.c: the neural rendering daemon of the Windows builds (rt_nr), its pipe and its settings
const char *NR_PipeName (void);
const char *NR_ProfileName (int index);	// rt_nr_profile: standard, natural, cinematic, neutral, hogwarts
const char *NR_SettingsPath (void);
void NR_Frame (void);					// once a frame while rt_nr is on: the settings file; the daemon started when none listens (rt_nr_autostart)
void NR_WaitForDaemon (void);			// a timed demo waits for the daemon this game started (once, 20 s at most)
qboolean NR_ChildRunning (void);
double NR_ChildAge (void);				// seconds since this game started its daemon (huge: it did not)
// a w x h R8G8B8A8 picture (and its motion: w x h pairs of float32, or NULL) to the daemon and back
qboolean NR_Exchange (const byte *pixels, int pitch, int w, int h, const float *motion, int motionPitch, byte *answer, const char **why, qboolean (*wait)(void *event, unsigned long ms));
void NR_Summary (int frames);
void NR_Shutdown (void);				// the daemon this game started ends with it
// Who runs the network for rt_nr: a daemon, NeuralHub ("DLSS-NR on AMD"), which runs it
// inside the Direct3D 12 backend's own frames at the upscaler's dispatch, or on an RTX card
// NVIDIA's own runtime (nvngx_dlssnr.dll through rtquake_nvngx.dll), in those frames too
#define NR_PROVIDER_NONE		0		// rt_nr is off
#define NR_PROVIDER_DAEMON		1
#define NR_PROVIDER_NEURALHUB	2
#define NR_PROVIDER_NVIDIA		3
#define NR_PROVIDER_AMD			4		// rtquake_amdnr.dll: the network on a Radeon's matrix cores, in the Vulkan backend's frames
int NR_Provider (void);
qboolean NR_NeuralHub (void);			// NeuralHub's runtime is loaded into the game
qboolean NR_NvidiaAvailable (void);		// dxr_backend.cpp: NVIDIA's runtime is next to the game, for the GPU the Direct3D 12 backend uses
qboolean NR_AmdAvailable (void);		// vk_backend.cpp: rtquake_amdnr.dll and its weights are there, and the GPU has the matrix cores it needs
const char *NR_ProviderTag (void);		// " (NeuralHub)", " (NVIDIA)", " (AMD)" or "": for the statistics
#endif
#ifdef __cplusplus
}
#endif

//============================================================================
// small math helpers
//============================================================================
RT_INLINE float RT_Dot (const float *a, const float *b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
RT_INLINE void RT_Cross (const float *a, const float *b, float *o)
{
	o[0] = a[1]*b[2] - a[2]*b[1];
	o[1] = a[2]*b[0] - a[0]*b[2];
	o[2] = a[0]*b[1] - a[1]*b[0];
}
RT_INLINE float RT_Normalize (float *v)
{
	float l = sqrtf (v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
	if (l > 1e-20f) { float il = 1.0f / l; v[0] *= il; v[1] *= il; v[2] *= il; }
	return l;
}
RT_INLINE float RT_Clamp (float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
RT_INLINE float RT_Luminance (const float *c) { return 0.2126f*c[0] + 0.7152f*c[1] + 0.0722f*c[2]; }
RT_INLINE float RT_SrgbToLinear (float c) { return c <= 0.04045f ? c / 12.92f : powf ((c + 0.055f) / 1.055f, 2.4f); }
RT_INLINE float RT_LinearToSrgb (float c) { return c <= 0.0031308f ? c * 12.92f : 1.055f * powf (c, 1.0f/2.4f) - 0.055f; }

// per-thread random numbers (PCG32)
typedef struct { uint64_t state, inc; } rt_rng_t;
RT_INLINE uint32_t RT_RandU32 (rt_rng_t *r)
{
	uint64_t old = r->state;
	r->state = old * 6364136223846793005ULL + r->inc;
	uint32_t xorshifted = (uint32_t)(((old >> 18u) ^ old) >> 27u);
	uint32_t rot = (uint32_t)(old >> 59u);
	return (xorshifted >> rot) | (xorshifted << ((-(int)rot) & 31));
}
RT_INLINE float RT_RandF (rt_rng_t *r) { return (RT_RandU32 (r) >> 8) * (1.0f / 16777216.0f); }
RT_INLINE void RT_SeedRng (rt_rng_t *r, uint64_t seed, uint64_t seq)
{
	r->state = 0; r->inc = (seq << 1u) | 1u;
	RT_RandU32 (r); r->state += seed; RT_RandU32 (r);
}

extern float	rt_srgb_lut[256];		// sRGB byte -> linear

#endif
