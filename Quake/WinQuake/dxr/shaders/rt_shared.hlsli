// RTQuake - structures shared between the DXR backend (C++) and the shaders.
// Only 4-byte scalars and float4/uint4 are used so that the layouts agree.

#ifndef RT_SHARED_HLSLI
#define RT_SHARED_HLSLI

#ifdef __cplusplus
struct float4 { float x, y, z, w; };
struct uint4 { unsigned x, y, z, w; };
typedef unsigned uint;
#define RT_CBUFFER struct
#else
#define RT_CBUFFER struct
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

#define GINST_SPECIAL_BIT	0x800000u	// InstanceID bit: special (sky/liquid) part of a mesh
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
	uint	tex;			// texture heap offset (relative to textures base)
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

RT_CBUFFER FrameConstants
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
	uint4	heap;				// vertices, tris, meshes, instances
	uint4	heap2;				// materials, textures base, lights, lightlists
	uint4	heap3;				// surfaces, lightdata, lightdata_rgb (0 = none), sky faces base
	uint4	heap4;				// classic sky solid, classic sky alpha, palette, overlay
	uint4	heap5;				// out color, albedo, emissive, normal_depth
	uint4	heap6;				// wpos, objid, history cur, history prev
	uint4	heap7;				// moments cur, moments prev, tmp0, tmp1
	uint4	heap8;				// final ldr, prev normal_depth, prev objid, - (the previous traced frame's geometry: the images by turns)
	uint4	misc;				// time ms, temporal, spatial, max history
	uint4	misc2;				// reflections, viewmodel, lightmap present, material count (texture index clamp)
	float4	sky_avg;			// average skybox radiance
	float4	lightstyles[16];	// 64 style scales
	float4	warp;				// x = underwater screen warp on, y = amplitude (viewport pixels), z = phase
	float4	blend_scale;		// palette color shift of the presentation: out = in * scale + add (sRGB)
	float4	blend_add;
	uint4	heap9;				// upscaler: color in, depth in, motion vectors in, upscaled output
	uint4	heap10;				// software rasterizer view: palette indices, z codes, -, -
	uint4	fsr;				// x = the 3D view is the upscaler output, y = it is display referred (rasterizer: no exposure, no tone curve), z, w = size of the output
	float4	fsr_proj;			// near and far plane of the depth handed to the upscaler
	uint4	nr;					// neural rendering (rt_nr), composite only: x = 0 the usual composite, 1 the 3D view alone (no 2D layer, no warp, no palette shift: what goes to the network), 2 the 3D view is the network's picture; y = heap slot of that picture (viewport sized, display referred); z = rt_fg_debug 4: 0, or which generated frame of its frame this image is (1..3: it gets a mark)
	// frame generation (rt_fg, fg.hlsl).  A frame's "picture" is its 3D view as it is shown
	// (viewport sized, display referred), its "geometry" the view depth and object id of
	// every render pixel.  cam_* is this frame's camera, prev_* the previous frame's.
	uint4	fg;					// heap slots: x = geometry of this frame, y = geometry of the previous frame, z = picture of this frame, w = picture of the previous frame
	uint4	fg2;				// x = heap slot of the generated picture (out), y = heap slot of the motion table (GpuFgMotion), z = entries in it, w = debug view (0 none, 1 where each pixel came from)
	float4	fg3;				// x = where the generated frame lies between the previous frame (0) and this one (1): 1/2 for one generated frame, 1/4, 2/4 and 3/4 for three
	// --- the backend that presents every frame (Vulkan, rt_api 1).  The Direct3D 12
	// backend leaves these zero, which is what it always did. ---
	uint4	view;				// what the 3D view is made of: x = GVIEW_* (GVIEW_GBUFFER: as res and fsr say), y = it is display referred (the software rasterizer: no exposure, no tone curve), z, w = size of that source
	uint4	comp;				// the composite: x = the picture (nr.y) is finished already (the CPU tracer's image: warped and tinted where it was made) and the 2D layer takes the current palette, y = heap slot of that palette (StructuredBuffer<float4>, sRGB: as the engine shifted it), z, w = unused
	uint4	pic;				// view_picture (picture.hlsl): x, y = size of the picture, z = add the network's change (pic2.x its input, pic2.y its answer), w = heap slot of the picture (out)
	uint4	pic2;				// x = heap slot of the network's input picture, y = of its answer, z = heap slot of motion vectors (out, picture sized; 0 = none), w = 1: no NaN in them (NVIDIA's DLSS 5 runtime)
	uint4	misc3;				// x = the rasterizer's frame: its mark of the tiles with billboards (never 0), y = entries in the motion table (fg2.y), z = the rasterizer's frame: 1 = lean (the lit color alone is written), 2 = nothing was drawn into the layer images, 4 = it has flames (rt_flame, flame.hlsl) that read the view depth of the G-buffer: a lean frame writes it too; w = the rasterizer's frame: heap slot of its tiles of 8x8 pixels (RWTexture2D<uint>, billboard_ps marks the tiles it draws into with misc3.x; 0 = none, the layers are read everywhere)
	uint4	raster;				// the rasterizer (rt_mode 3): heap slots of x = the visibility image, y, z, w = the three layer images of the sprites and particles
};

// what the 3D view of a frame is made of (FrameConstants.view.x)
#define GVIEW_GBUFFER	0		// the tracer's G-buffer (color * albedo + emissive, fog; linear radiance), or the upscaler's output where fsr.x says so
#define GVIEW_UPSCALED	1		// the output of the upscaler, viewport sized (heap9.w)
#define GVIEW_RASTER	2		// the software rasterizer's view: palette indices (heap10.x), viewport sized
#define GVIEW_NONE		3		// no 3D view: the 8-bit buffer is the whole image
#define GVIEW_LIT		4		// the rasterizer's lean frame: the color image alone (heap5.x), lit and fogged already; linear radiance

#endif
