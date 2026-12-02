// RTQuake - structures shared between the Metal backend (Objective-C++) and its
// shaders.  The Metal counterpart of dxr/shaders/rt_shared.hlsli: the same scene
// structures, and frame constants without the descriptor heap slots (a Metal
// kernel gets its textures as arguments and the scene through an argument buffer).
// Only 4-byte scalars and float4/uint4 are used so that the layouts agree.

#ifndef RT_SHARED_H
#define RT_SHARED_H

#ifdef __METAL_VERSION__
#define RT_PTR(type)	const device type *
#else
struct float4 { float x, y, z, w; };
struct uint4 { unsigned x, y, z, w; };
typedef unsigned uint;
#endif

// triangle flags (same values as rt_local.h)
#define GTF_SKY			0x0001
#define GTF_LIQUID		0x0002
#define GTF_ALPHATEST	0x0004
#define GTF_EMISSIVE	0x0008
#define GTF_NOSHADOW	0x0010
#define GTF_TWOSIDED	0x0020
#define GTF_LAVA		0x0040
#define GTF_MIRROR		0x0080
#define GTF_ALIAS		0x0100
#define GTF_SPRITE		0x0200

// material flags (same values as rt_local.h)
#define GMF_SKY			0x0001
#define GMF_LIQUID		0x0002
#define GMF_ALPHATEST	0x0004
#define GMF_EMISSIVE	0x0008
#define GMF_FULLBRIGHT	0x0010
#define GMF_LAVA		0x0020
#define GMF_WATER		0x0040
#define GMF_SLIME		0x0080
#define GMF_TELEPORT	0x0100
#define GMF_ALIAS		0x0200
#define GMF_METAL		0x0400
#define GMF_NOSHADOW	0x0800
#define GMF_MIRROR		0x1000
#define GMF_SPRITE		0x2000

// instance masks
#define GMASK_WORLD		0x01
#define GMASK_BMODEL	0x02
#define GMASK_ALIAS		0x04
#define GMASK_VIEWMODEL	0x08
#define GMASK_PARTICLES	0x10
#define GMASK_SPRITE	0x20
#define GMASK_SPECIAL	0x80	// sky / liquid / non shadow casting geometry
#define GMASK_SHADOW	(GMASK_WORLD|GMASK_BMODEL|GMASK_ALIAS)
#define GMASK_BOUNCE	(GMASK_SHADOW|GMASK_SPECIAL)
#define GMASK_BILLBOARD	(GMASK_PARTICLES|GMASK_SPRITE)	// translucent layer, collected after the opaque hit
#define GMASK_PRIMARY	(0xff & ~GMASK_BILLBOARD)

// billboard (sprite / particle) data packed into GpuTri.surf (same layout as rt_local.h)
#define GBB_MARK		0x80000000u
#define GBB_PARTICLE	0
#define GBB_SPRITE		1

// light types / falloff
#define GLIGHT_POINT	0
#define GLIGHT_SPOT		1
#define GLIGHT_TRI		2
#define GLIGHT_DLIGHT	3
#define GLIGHT_FLAME		5

#define GMAX_LIST_LIGHTS	64			// strongest lights kept per surface / instance light list (RT_MAX_LIST_LIGHTS)

#define GINST_SPECIAL_BIT	0x800000u	// user id bit of an instance: special (sky/liquid) part of a mesh
#define GINST_ALTANIM		1
#define GINST_VIEWMODEL		2

struct GpuVertex
{
	float	px, py, pz;
	float	u, v;
	float	nx, ny, nz;
};

struct GpuTri
{
	uint	v0, v1, v2;
	uint	matflags;		// material (low 16) | flags (high 16)
	uint	surf;			// 0xffffffff = none
};

struct GpuMesh
{
	uint	vertOffset;
	uint	triOffset;		// first triangle in the arena (opaque, then alpha, then special)
	uint	nOpaque;
	uint	nAlpha;
	uint	nSpecial;
	uint	flags;
	uint	pad0, pad1;
};

struct GpuInstance
{
	float4	xf0, xf1, xf2;		// object -> world rows
	float4	inv0, inv1, inv2;	// world -> object rows
	uint	mesh;
	uint	mask;
	int		lightlist;
	int		entity;
	uint	skin;
	uint	flags;
	// the rasterizer (rt_mode 3): the light of an entity without lightmaps, as the software
	// renderer has it (R_LightPoint under the entity; 1 = a lightmap sample of 128): what
	// every side gets, and what the side that faces the light gets on top
	float	light, shade;
};

struct GpuMaterial
{
	uint	flags;
	uint	width, height;
	uint	tex;			// index into the texture table
	float	roughness, metalness, emissive, alpha;
	float4	tint;
	float4	ecolor;
	int		anim_next, anim_total, anim_min, anim_max;
	int		alt_anims, pad0, pad1, pad2;
};

struct GpuLight
{
	float	ox, oy, oz;
	uint	type;
	float	cr, cg, cb;
	float	intensity;
	float	atten;
	uint	falloff;
	float	radius;
	float	size;
	float	dx, dy, dz;
	float	cos_outer;
	float	cos_inner;
	uint	style;
	uint	tri;			// GLIGHT_TRI: arena triangle; GLIGHT_FLAME: instance index
	float	area;
};

// frame generation (rt_fg): how an entity moved between the previous frame and
// this one, indexed by object id (entity number + 1); rows of world -> world
// transforms of a point that moves with the entity
struct GpuFgMotion
{
	float4	ba0, ba1, ba2;		// from where it is in this frame to where it was in the previous one
	float4	ab0, ab1, ab2;		// from where it was in the previous frame to where it is in this one
};

#define GFG_MAX_OBJECTS		8192		// object ids below this have an entry in the motion table

struct GpuSurf
{
	float4	vec0, vec1;
	int		tmin0, tmin1, ext0, ext1;
	int		lightofs;
	uint	styles;			// 4 packed bytes
	int		lightlist;
	uint	flags;
	float	nx, ny, nz, dist;
};

// what the 3D view of a frame is made of (FrameConstants.view.x)
#define GVIEW_GBUFFER	0		// the tracer's G-buffer: color * albedo + emissive, fog; linear radiance
#define GVIEW_UPSCALED	1		// the output of the upscaler (rt_fsr: MetalFX), viewport sized
#define GVIEW_RASTER	2		// the software rasterizer's view: palette indices, viewport sized
#define GVIEW_NONE		3		// no 3D view: the 8-bit buffer is the whole image
#define GVIEW_LIT		4		// the rasterizer's lean frame: the color image alone, lit and fogged already; linear radiance

// the composite (composite.metal), FrameConstants.comp.x
#define GCOMP_FRAME		0		// the 3D view (FrameConstants.view) under the 2D layer
#define GCOMP_PICTURE	1		// a picture (the 3D view as displayed: viewport sized, sRGB) under the 2D layer

struct FrameConstants
{
	float4	cam_org;
	float4	cam_forward;		// w = tanx
	float4	cam_right;			// w = tany
	float4	cam_up;
	float4	prev_org;
	float4	prev_forward;		// w = tanx
	float4	prev_right;			// w = tany
	float4	prev_up;
	uint4	res;				// render w, h, viewport x, y
	uint4	res2;				// viewport w, h, screen w, h
	uint4	frame;				// frame index, spp, bounces, pathtrace
	uint4	counts;				// numlights, numstaticlights, dlight_list, RIS candidates
	float4	scales;				// lightscale, emissive, sun, skylight
	float4	scales2;			// sky, lightmap_indirect, exposure, falloff mode
	float4	sun_dir;			// xyz, w = present
	float4	sun_color;			// rgb (already * intensity / 128), w = deviance (degrees)
	float4	sky_color;			// sunlight2 radiance rgb, w = has skybox
	float4	ground_color;		// sunlight3 radiance rgb, w = has classic sky
	float4	fog;				// density, r, g, b
	float4	ambient;			// rgb, w = texture filter
	uint4	flags;				// softshadows, shadowlights, tonemap, debug
	uint4	misc;				// time ms, temporal, spatial, max history
	uint4	misc2;				// reflections, viewmodel, lightmap present, material count (texture index clamp)
	uint4	misc3;				// x = the lightmaps are colored (.lit), y = entries in the motion table (frame generation, motion vectors),
								// z = the rasterizer's frame: 1 = lean (the lit color alone is written), 2 = nothing was drawn into the layer images
	float4	sky_avg;			// average skybox radiance
	float4	lightstyles[16];	// 64 style scales
	float4	warp;				// x = underwater screen warp on, y = amplitude (viewport pixels), z = phase
	float4	blend_scale;		// palette color shift of the presentation: out = in * scale + add (sRGB)
	float4	blend_add;
	uint4	view;				// x = what the 3D view is made of (GVIEW_*), y = it is display referred (the rasterizer: no exposure, no tone curve), z, w = size of that source
	float4	proj;				// near and far plane of the depth handed to the upscaler
	// the composite
	uint4	comp;				// x = GCOMP_*, y = the 2D layer takes the current (shifted, gamma corrected) palette and the picture is final already (the CPU tracer's image: warped and tinted), z = rt_fg_debug 4: 0, or which generated frame of its frame this image is (1..3: it gets a mark), w = size of the mark's step
	// the picture of the 3D view (view.metal): the view alone, display referred, at any size;
	// with neural rendering what the network changed about its picture is added
	uint4	pic;				// x, y = size of the picture, z = add the network's change (its input and its answer are bound), w = unused
	// frame generation (rt_fg, fg.metal)
	uint4	fg;					// x = debug view (0 none, 1 where each pixel came from), y = the geometry comes from the rasterizer's z codes
	float4	fg2;				// x = where the generated frame lies between the previous frame (0) and this one (1): 1/2 for one generated frame, 1/4, 2/4 and 3/4 for three
};

#endif
