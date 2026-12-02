/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// mtl_backend.mm -- the Metal backend of the macOS build (Apple silicon)
//
// What dxr/dxr_backend.cpp is to the Windows builds, behind the same functions
// (the DXR_ interface of rt/rt_local.h): it consumes the scene representation
// of the CPU tracer (rt_scene) and
//
//  * traces it with Metal ray tracing: every mesh is a primitive acceleration
//    structure (opaque / alpha tested geometries, the "special" sky and liquid
//    triangles in a structure of their own behind a mask bit), static meshes
//    are compacted, the particle mesh is rebuilt every frame, an instance
//    acceleration structure is rebuilt every frame.  The tracer is one compute
//    kernel whose rays are intersection queries (mtl/shaders/pathtrace.metal),
//    the counterpart of the Direct3D backend's compute variant.  The scene is
//    bindless: an argument buffer holds the addresses of its buffers and a
//    table the handles of the material textures;
//  * or draws it (rt_mode 3): the same triangles through a render pipeline, the
//    map's lightmaps for light and no ray at all.  What is drawn is what the
//    tracer's primary rays would have found, and a kernel makes the tracer's
//    G-buffer of it, so everything below works on a drawn view as on a traced
//    one (see "the rasterizer");
//  * denoises (SVGF style) and composites the view under the engine's 8-bit 2D
//    layer with compute kernels;
//  * sends the 3D view through NVIDIA's DLSS 5 neural rendering network
//    (rt_nr): the network runs in rtquake-nr, a daemon built on MLX-DLSS that
//    is kept outside this repository, which the game reaches over a Unix domain
//    socket and a shared memory object (mac/nr_protocol.h);
//  * generates frames (rt_fg): the game's own generator (mtl/shaders/fg.metal),
//    or with rt_fg_dlss the DLSS frame generation network in the same daemon;
//  * presents.  Unlike the Direct3D backend, which exists only while a traced
//    or upscaled view is shown, this one presents every frame of the build:
//    the software rasterizer's image and the CPU tracer's as well.
//
// Commands.  A frame is recorded into command buffers of the one command
// queue, which executes them in the order they were committed: uploads and
// acceleration structure builds and the trace; the denoiser; and, when the
// engine has drawn the 2D layer (DXR_Present), the composite.  Data that
// changes from frame to frame goes through an upload ring per frame slot
// (shared memory) and is either copied on the GPU's timeline into the scene's
// buffers (blit commands, so that a frame in flight never sees a later
// frame's data) or read from the ring directly by the frame's own kernels.

#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/CAMetalLayer.h>
#import <Foundation/Foundation.h>

#include <vector>
#include <utility>
#include <deque>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdarg>
#include <pthread.h>
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <mach-o/dyld.h>

extern "C" {
#include "../rt/rt_local.h"
#include "../mac/macquake.h"
extern cvar_t vid_vsync;
extern cvar_t rt_fg;
extern cvar_t rt_fg_debug;
extern cvar_t rt_fg_dlss;
extern cvar_t rt_nr_scale;
extern cvar_t rt_nr_intensity;
extern cvar_t rt_nr_profile;
extern cvar_t rt_nr_detail;
extern cvar_t rt_nr_autostart;
extern cvar_t rt_log;
extern cvar_t rt_fg_probe;
extern unsigned char vid_curpal[256*3];
extern char **environ;
int R_LightPoint (vec3_t p);		// r_light.c: the lightmap sample under a point, with the light styles
}
#include "shaders/rt_shared.h"
#include "../mac/nr_protocol.h"
#include "rtquake_metallib.h"

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------
static void mtl_log (const char *fmt, ...)
{
	char	buf[1024];
	va_list	ap;
	va_start (ap, fmt);
	vsnprintf (buf, sizeof(buf), fmt, ap);
	va_end (ap);
	Con_Printf ((char *)"Metal: %s\n", buf);
}

static uint64_t align_up (uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

static bool mtl_device_lost = false;
static bool wait_gpu_idle (void);

// ---------------------------------------------------------------------------
// state
// ---------------------------------------------------------------------------
static const unsigned	FRAMES_IN_FLIGHT = 2;
static const unsigned	DYN_REFITS = 15;
static const int		FG_MAX_GENERATED = 3;		// generated frames between two rendered ones at most (rt_fg)
static const float		PROJ_ZFAR = 65536.0f;		// far plane of the depth handed to the upscaler
static const uint64_t	UPLOAD_RING = 64ull << 20;	// upload memory of a frame slot to begin with

struct GpuBuffer
{
	id<MTLBuffer>		buf = nil;
	uint64_t			size = 0;
};

struct GpuTexture
{
	id<MTLTexture>		tex = nil;
	unsigned			w = 0, h = 0;
	MTLPixelFormat		fmt = MTLPixelFormatInvalid;
};

struct GpuMeshRec
{
	int					cpu_mesh = -1;
	int					version = -1;
	unsigned			vertOffset = 0, numVerts = 0, vertCapacity = 0;
	unsigned			triOffset = 0, nOpaque = 0, nAlpha = 0, nSpecial = 0, triCapacity = 0;
	unsigned			idxOffset = 0;			// index arena offset (uint32 units)
	id<MTLAccelerationStructure> blas = nil, blasSpecial = nil;
	// dynamic meshes (particles/sprites) are rebuilt every frame into one of
	// FRAMES_IN_FLIGHT structures per part, so none is allocated or freed per
	// frame; [0] = opaque/alpha part, [1] = special part
	id<MTLAccelerationStructure> dynBlas[2][FRAMES_IN_FLIGHT] = {};
	uint64_t			dynSize[2][FRAMES_IN_FLIGHT] = {};
	bool				dynHas[2] = { false, false };	// parts built in the current ring slot
	unsigned			dynCur = 0;				// ring slot the current structures live in
	// a dynamic mesh whose triangles are the ones of its last build and only its vertices
	// moved (a model between two animation frames, rt_scene.c) refits that structure into
	// the slot of this frame instead of building one: a refit is a fraction of a build.
	// A build follows every DYN_REFITS refits (a refit keeps the tree of the build).
	bool				dynSameTris = false;
	unsigned			dynRefits = 0;
	bool				compacted = false;
	bool				dynamic = false;
	bool				valid = false;
};

// what a kernel reads straight from a frame's upload memory
struct Upload
{
	id<MTLBuffer>		buf = nil;
	uint64_t			offset = 0;
	void				*cpu = nullptr;
};

struct FrameRes
{
	id<MTLBuffer>		upload = nil;			// ring for per-frame data (shared storage)
	uint64_t			uploadPos = 0;
	id<MTLBuffer>		args = nil;				// the frame's scene arguments (SceneArgs of pathtrace.metal)
	id<MTLCommandBuffer> last = nil;			// the last command buffer of the frame that used the slot
	std::vector<id>		garbage;				// released when the slot is used again
};

// pending compactions of static structures: the compacted size is known when
// the build has run, then the structure is copied into one of that size
struct PendingCompaction
{
	int					mesh = -1;
	bool				special = false;
	id<MTLBuffer>		sizeBuf = nil;			// shared: the GPU writes the size here
	id<MTLAccelerationStructure> source = nil;	// the structure the size belongs to
	int					frame = 0;
};
static std::vector<PendingCompaction> pendingCompactions;

// the layout of SceneArgs (pathtrace.metal): eight bytes a member
struct SceneArgsData
{
	uint64_t			vertices, tris, meshes, instances, materials, lights, lightlists, surfs;
	uint64_t			lightdata, lightdata_rgb, palette, textures;
	MTLResourceID		accel;
	MTLResourceID		sky[6];
	MTLResourceID		sky_solid, sky_alpha;
};

enum { STAGE_TRACE = 0, STAGE_DENOISE, STAGE_COMPOSITE, STAGE_COUNT };

static struct MtlState
{
	bool				inited = false;
	CAMetalLayer		*layer = nil;
	int					width = 0, height = 0;
	int					rw = 0, rh = 0;			// render resolution
	id<MTLDevice>		device = nil;
	id<MTLCommandQueue>	queue = nil;
	id<MTLCommandQueue>	presentQueue = nil;		// the presenter's own (see presenter_main)
	id<MTLLibrary>		library = nil;
	bool				canTrace = false;		// the GPU has ray tracing and the tracer's pipeline was made
	char				adapterName[128] = "none";

	id<MTLComputePipelineState> tracePso = nil, temporalPso = nil, atrousPso = nil;
	id<MTLComputePipelineState> compositePso = nil, picturePso = nil, motionPso = nil, upscalePrepPso = nil;
	id<MTLComputePipelineState> fgGeoPso = nil, fgGenPso = nil;

	// the rasterizer (rt_mode 3): the scene drawn instead of traced
	bool				canDraw = false;		// its pipelines were made
	id<MTLRenderPipelineState> drawPso = nil, billboardPso = nil;
	id<MTLRenderPipelineState> drawOpaquePso = nil;	// drawPso for a pass without the layer images (a frame without sprites and particles)
	id<MTLRenderPipelineState> drawAlphaPso = nil, drawAlphaOpaquePso = nil;	// the same two for the alpha tested ranges
	bool				drawLayers = true;		// the open frame has sprites or particles: its pass has the layer images
	id<MTLDepthStencilState> drawDepth = nil, billboardDepth = nil;
	id<MTLComputePipelineState> shadePso = nil;
	GpuTexture			visibility, drawZ, drawLayer[3];	// what it draws into, render sized (raster_shade reads them)
	bool				drawing = false;		// the frame being recorded is the rasterizer's
	bool				drawnFrame = false;		// the open frame's view was drawn: the denoiser keeps no history of it

	// the flames (rt_flame, rt/rt_flame.c): their volumes drawn into an image of their own
	// after the view is shaded (flame_fragment), then added to it (flame_resolve)
	id<MTLRenderPipelineState> flamePso = nil;
	id<MTLComputePipelineState> flameResolvePso = nil;
	GpuTexture			flameAcc, flameSpan, dummyZ;
	bool				flamesFrame = false;	// the frame being recorded has flames in front of the camera
	int					flameRect[4] = {};		// ... in this part of the render image: x0, y0, x1, y1 (RT_FlameScreenRect)

	// the open command buffer and its encoder
	id<MTLCommandBuffer> cmd = nil;
	id<MTLBlitCommandEncoder> blitEnc = nil;
	id<MTLComputeCommandEncoder> compEnc = nil;
	id<MTLAccelerationStructureCommandEncoder> asEnc = nil;
	id<MTLCommandBuffer> lastCmd = nil;			// the last one committed
	int					stage = STAGE_TRACE;	// what the open command buffer's time is counted as

	FrameRes			frames[FRAMES_IN_FLIGHT];
	unsigned			frameIndex = 0;
	int					frameCounter = 0;
	bool				frameOpen = false;		// a 3D view was recorded for this update

	// geometry arenas
	GpuBuffer			vertices, tris, indices;
	std::vector<GpuVertex> cpuVerts;
	std::vector<GpuTri>	cpuTris;
	std::vector<unsigned> cpuIdx;
	bool				arenaDirty = false;		// full re-upload needed (arena grew)
	std::vector<int>	dirtyMeshes;			// partial uploads
	std::vector<GpuMeshRec> meshes;
	GpuBuffer			meshBuf;
	std::vector<GpuMesh> cpuMeshes;

	// scene data
	GpuBuffer			materials, lights, lightlists, surfs, lightdata, lightdataRgb;
	bool				haveLightdataRgb = false;
	id<MTLBuffer>		texTable = nil;			// handles of the material textures (shared: written as textures come)
	std::vector<GpuTexture> textures;
	std::vector<__unsafe_unretained id<MTLResource>> texUse;	// every material texture, for the tracer's residency
	bool				texUseDirty = true;
	GpuTexture			skyFaces[6], skySolid, skyAlpha;
	GpuBuffer			blasScratch, tlasScratch;
	// the builds of the dynamic meshes (the particles, the models between two animation
	// frames) of a frame, side by side in a buffer of the frame's own that Metal does not
	// track: in one tracked buffer they were built one after the other
	GpuBuffer			dynScratch[FRAMES_IN_FLIGHT];
	uint64_t			dynScratchUsed = 0;
	id<MTLAccelerationStructure> tlas = nil;
	uint64_t			tlasSize = 0;
	std::vector<__unsafe_unretained id<MTLResource>> blasUse;	// the structures the frame's instances refer to
	int					sceneVersion = -1;
	int					uploadedMapVersion = -1;	// rt_scene.map_version the static scene buffers hold
	int					lightsMapVersion = -1;
	int					remapVersion = -1;
	std::vector<unsigned> remap;				// cpu triangle index -> arena index, for the emissive lights

	// render targets
	GpuTexture			color, albedo, emissive, normalDepth, wpos, objid, history[2], moments[2], tmp[2];
	GpuTexture			normalDepthPrev, objidPrev;	// the last kept traced frame's (traced_frame_kept)
	GpuTexture			finalTex[3];			// the finished image, window sized: two that alternate from frame to frame,
	int					finalCur = 0;			// three when no frame waits for the display (see DisplayFeed)
	GpuTexture			dummyF, dummyU;			// bound where a kernel's texture argument is not used
	GpuTexture			viewPic;				// a picture of the view outside frame generation: the CPU tracer's image, the view the network changed
	GpuTexture			motion;					// motion vectors, render sized (rt_nr, rt_fsr)
	id<MTLTexture>		shot = nil;				// the image the last update presented (screenshots)
	id<MTLBuffer>		readback = nil;
	int					histIndex = 0;
	bool				historyValid = false;

	// the frame being made
	FrameConstants		fc;						// the constants of the open frame
	bool				haveConstants = false;
	Upload				palette;				// the base palette, linear (the tracer's classic sky, the 2D layer)
	Upload				instances;				// GpuInstance of every instance
	Upload				rasterColor, rasterZ;	// the software rasterizer's view: palette indices, z codes
	Upload				motionTable;			// GpuFgMotion by object id
	unsigned			motionEntries = 0;
	bool				motionTableFrame = false;	// the table was made for this frame
	bool				rasterFrame = false;	// the open frame shows the software rasterizer's view
	bool				cpuFrame = false;		// this update's view is the CPU tracer's image
	bool				softFrame = false;		// this update's image is the software rasterizer's own
	int					failedFrames = 0;		// consecutive frames dropped because an upload or build failed
	double				slotWaitMs = 0;			// begin_frame waited this long for the GPU (rt_scene.stats.wait_ms)

	// timing: what the GPU spent on the stages of the last frames, in milliseconds
	std::atomic<double>	gpuMs[STAGE_COUNT];
	std::atomic<int>	gpuErrors;
	double				refresh = 1.0 / 60.0;	// one refresh period of the display
	double				lastPresent = 0;		// Sys_FloatTime of the last present of an update without a view
	bool				vsync = false;			// the layer waits for the display's refresh
	int					numPresented = 0, numOverlayOnly = 0, numOverlaySkipped = 0;	// statistics for the log
} mx;

static std::atomic<int> mtl_images_presented;	// presents of the backend so far: frames, generated frames, the 2D layer alone

// ---------------------------------------------------------------------------
// resource creation
// ---------------------------------------------------------------------------
static bool create_buffer (GpuBuffer &b, uint64_t size, MTLResourceOptions options = MTLResourceStorageModePrivate)
{
	size = align_up (size < 256 ? 256 : size, 16);
	b.buf = [mx.device newBufferWithLength:size options:options];
	b.size = b.buf ? size : 0;
	if (!b.buf)
		mtl_log ("a buffer of %llu bytes could not be made", (unsigned long long)size);
	return b.buf != nil;
}

static bool create_texture (GpuTexture &t, unsigned w, unsigned h, MTLPixelFormat fmt, MTLTextureUsage usage, MTLStorageMode storage = MTLStorageModePrivate)
{
	MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
	d.usage = usage;
	d.storageMode = storage;
	t.tex = [mx.device newTextureWithDescriptor:d];
	t.w = w; t.h = h; t.fmt = fmt;
	if (!t.tex)
		mtl_log ("a %ux%u texture could not be made", w, h);
	return t.tex != nil;
}

// a render target: read and written by kernels
static bool create_target (GpuTexture &t, unsigned w, unsigned h, MTLPixelFormat fmt)
{
	return create_texture (t, w, h, fmt, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
}

// A buffer or texture that an argument buffer or a table points at is replaced
// (it grew or a map loaded): frames still in flight read the old one, so they
// must finish first.  Rare, and cheap when the GPU is idle anyway.  The object
// is kept until the frame slot comes round again.
static void retire (id object)
{
	if (!object)
		return;
	wait_gpu_idle ();
	mx.frames[mx.frameIndex].garbage.push_back (object);
}

// ---------------------------------------------------------------------------
// command recording: one open command buffer, one encoder at a time
// ---------------------------------------------------------------------------
static void end_encoder (void)
{
	if (mx.blitEnc) { [mx.blitEnc endEncoding]; mx.blitEnc = nil; }
	if (mx.compEnc) { [mx.compEnc endEncoding]; mx.compEnc = nil; }
	if (mx.asEnc) { [mx.asEnc endEncoding]; mx.asEnc = nil; }
}

static void cmd_begin (int stage)
{
	if (mx.cmd)
		return;
	mx.cmd = [mx.queue commandBuffer];
	mx.stage = stage;
}

static id<MTLBlitCommandEncoder> blit (void)
{
	if (!mx.blitEnc)
	{
		end_encoder ();
		mx.blitEnc = [mx.cmd blitCommandEncoder];
	}
	return mx.blitEnc;
}

static id<MTLComputeCommandEncoder> compute (void)
{
	if (!mx.compEnc)
	{
		end_encoder ();
		mx.compEnc = [mx.cmd computeCommandEncoder];
	}
	return mx.compEnc;
}

static id<MTLAccelerationStructureCommandEncoder> accel (void)
{
	if (!mx.asEnc)
	{
		end_encoder ();
		mx.asEnc = [mx.cmd accelerationStructureCommandEncoder];
	}
	return mx.asEnc;
}

// Commits the open command buffer.  The GPU's time for it is counted as its stage's.
static id<MTLCommandBuffer> cmd_commit (void)
{
	if (!mx.cmd)
		return mx.lastCmd;
	end_encoder ();
	int stage = mx.stage;
	[mx.cmd addCompletedHandler:^(id<MTLCommandBuffer> cb)
	{
		if (cb.error)
			mx.gpuErrors.fetch_add (1);
		else if (stage >= 0 && stage < STAGE_COUNT)
			mx.gpuMs[stage].store ((cb.GPUEndTime - cb.GPUStartTime) * 1000.0);
	}];
	[mx.cmd commit];
	mx.lastCmd = mx.cmd;
	mx.cmd = nil;
	return mx.lastCmd;
}

// drops the open command buffer: nothing of it reaches the GPU
static void cmd_discard (void)
{
	end_encoder ();
	mx.cmd = nil;
}

static bool wait_gpu_idle (void)
{
	if (mx.lastCmd)
		[mx.lastCmd waitUntilCompleted];
	return !mtl_device_lost;
}

// ---------------------------------------------------------------------------
// per-frame upload ring
// ---------------------------------------------------------------------------
static bool upload_alloc (uint64_t size, uint64_t align, Upload &u)
{
	FrameRes &f = mx.frames[mx.frameIndex];
	uint64_t pos = align_up (f.uploadPos, align);
	if (!f.upload || pos + size > f.upload.length)
	{
		// grow: a new ring; what was allocated from the old one this frame stays valid
		// (the old buffer is kept until the slot comes round again)
		uint64_t newsize = f.upload ? f.upload.length * 2 : UPLOAD_RING;
		while (newsize < size + (1 << 20)) newsize *= 2;
		if (f.upload)
			f.garbage.push_back (f.upload);
		f.upload = [mx.device newBufferWithLength:newsize options:MTLResourceStorageModeShared];
		if (!f.upload)
			return false;
		pos = 0;
	}
	u.buf = f.upload;
	u.offset = pos;
	u.cpu = (byte *)f.upload.contents + pos;
	f.uploadPos = pos + size;
	return true;
}

// a copy of data in the frame's upload memory, for a kernel to read from there
static bool upload_data (const void *data, uint64_t size, Upload &u)
{
	if (!upload_alloc (align_up (size ? size : 16, 16), 256, u))
		return false;
	if (data && size)
		memcpy (u.cpu, data, (size_t)size);
	return true;
}

// uploads a byte range of a private buffer on the GPU's timeline (the buffer
// must exist and be large enough)
static bool upload_buffer_range (GpuBuffer &dst, uint64_t offset, const void *data, uint64_t size)
{
	Upload u;
	if (size == 0)
		return true;
	uint64_t padded = align_up (size, 4);		// (blit copies are in multiples of four bytes)
	if (!upload_alloc (padded, 16, u))
		return false;
	memcpy (u.cpu, data, (size_t)size);
	if (padded > size)
		memset ((byte *)u.cpu + size, 0, (size_t)(padded - size));
	[blit () copyFromBuffer:u.buf sourceOffset:u.offset toBuffer:dst.buf destinationOffset:offset size:padded];
	return true;
}

// upload to a private buffer (creates/grows it)
static bool upload_buffer (GpuBuffer &dst, const void *data, uint64_t size)
{
	if (size == 0)
		size = 16;
	if (!dst.buf || dst.size < align_up (size, 4))
	{
		id old = dst.buf;
		uint64_t cap = dst.size ? dst.size : 4096;
		while (cap < size) cap *= 2;
		retire (old);
		if (!create_buffer (dst, cap))
			return false;
	}
	if (!data)
		return true;
	return upload_buffer_range (dst, 0, data, size);
}

// a texture of the scene (materials, sky): made when it is first needed or when
// its size changes, which only happens while nothing in flight reads it
static bool upload_texture (GpuTexture &t, const void *data, unsigned w, unsigned h, unsigned bpp, MTLPixelFormat fmt)
{
	if (!t.tex || t.w != w || t.h != h || t.fmt != fmt)
	{
		retire (t.tex);
		if (!create_texture (t, w, h, fmt, MTLTextureUsageShaderRead, MTLStorageModeShared))
			return false;
	}
	else
		wait_gpu_idle ();		// the pixels of a texture that may be in use change
	[t.tex replaceRegion:MTLRegionMake2D (0, 0, w, h) mipmapLevel:0 withBytes:data bytesPerRow:w * bpp];
	return true;
}

// ---------------------------------------------------------------------------
// device / pipelines / render targets
// ---------------------------------------------------------------------------
static id<MTLComputePipelineState> make_pipeline (const char *name, bool required)
{
	NSError *err = nil;
	id<MTLFunction> fn = [mx.library newFunctionWithName:[NSString stringWithUTF8String:name]];
	if (!fn)
	{
		mtl_log ("the shader library has no kernel %s", name);
		return nil;
	}
	id<MTLComputePipelineState> pso = [mx.device newComputePipelineStateWithFunction:fn error:&err];
	if (!pso)
		mtl_log ("the kernel %s did not compile%s: %s", name, required ? "" : " (the feature that needs it is off)",
			err ? err.localizedDescription.UTF8String : "?");
	return pso;
}

// The rasterizer's pipelines: one that draws what is seen (raster_fragment, into the
// visibility image, with depth), one that adds the sprites and particles up into the three
// layer images (billboard_fragment, against that depth), and the kernel that shades.
static bool create_draw_pipelines (void)
{
	NSError *err = nil;
	id<MTLFunction> vs = [mx.library newFunctionWithName:@"raster_vertex"];
	id<MTLFunction> fs = [mx.library newFunctionWithName:@"raster_fragment"];
	id<MTLFunction> afs = [mx.library newFunctionWithName:@"raster_alpha_fragment"];
	id<MTLFunction> bfs = [mx.library newFunctionWithName:@"billboard_fragment"];
	if (!vs || !fs || !afs || !bfs)
	{
		mtl_log ("the shader library has no rasterizer (rt_mode 3 is not available)");
		return false;
	}
	// (pass 2: what is solid, in a render pass that has no layer images; passes 3 and 4: those of
	// 0 and 2 for the alpha tested ranges, whose shader has the discard: the opaque ones' has
	// none, so that the GPU's hidden surface removal works for them)
	for (int pass=0 ; pass<5 ; pass++)
	{
		const bool layered = pass == 0 || pass == 1 || pass == 3;
		MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
		d.vertexFunction = vs;
		d.fragmentFunction = pass == 1 ? bfs : (pass >= 3 ? afs : fs);
		d.colorAttachments[0].pixelFormat = MTLPixelFormatRG32Uint;
		d.colorAttachments[0].writeMask = pass == 1 ? MTLColorWriteMaskNone : MTLColorWriteMaskAll;
		for (int i=1 ; i<=3 && layered ; i++)
		{
			MTLRenderPipelineColorAttachmentDescriptor *a = d.colorAttachments[i];
			a.pixelFormat = MTLPixelFormatRGBA16Float;
			a.writeMask = pass == 1 ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
			if (pass == 1)
			{
				// everything adds up, but the alpha of the second layer image: that is what the
				// layers let through, the product of 1 - coverage
				a.blendingEnabled = YES;
				a.rgbBlendOperation = a.alphaBlendOperation = MTLBlendOperationAdd;
				a.sourceRGBBlendFactor = a.destinationRGBBlendFactor = MTLBlendFactorOne;
				a.sourceAlphaBlendFactor = i == 2 ? MTLBlendFactorZero : MTLBlendFactorOne;
				a.destinationAlphaBlendFactor = i == 2 ? MTLBlendFactorOneMinusSourceAlpha : MTLBlendFactorOne;
			}
		}
		d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
		d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
		id<MTLRenderPipelineState> pso = [mx.device newRenderPipelineStateWithDescriptor:d error:&err];
		if (!pso)
		{
			mtl_log ("the rasterizer's pipeline did not compile (rt_mode 3 is not available): %s", err ? err.localizedDescription.UTF8String : "?");
			return false;
		}
		switch (pass)
		{
			case 0: mx.drawPso = pso; break;
			case 1: mx.billboardPso = pso; break;
			case 2: mx.drawOpaquePso = pso; break;
			case 3: mx.drawAlphaPso = pso; break;
			default: mx.drawAlphaOpaquePso = pso; break;
		}
	}
	// (depth is reversed: nearer is greater)
	MTLDepthStencilDescriptor *z = [[MTLDepthStencilDescriptor alloc] init];
	z.depthCompareFunction = MTLCompareFunctionGreater;
	z.depthWriteEnabled = YES;
	mx.drawDepth = [mx.device newDepthStencilStateWithDescriptor:z];
	z.depthCompareFunction = MTLCompareFunctionGreaterEqual;
	z.depthWriteEnabled = NO;
	mx.billboardDepth = [mx.device newDepthStencilStateWithDescriptor:z];
	mx.shadePso = make_pipeline ("raster_shade", false);
	return mx.drawDepth && mx.billboardDepth && mx.shadePso && mx.drawOpaquePso && mx.drawAlphaPso && mx.drawAlphaOpaquePso;
}

// the flames' volumes: every face adds (rgb: the fire's light, a: the length inside, both
// with the sign of the side the ray crosses it from), no depth (the fragment compares
// with the view's depth itself), both sides
static id<MTLRenderPipelineState> create_flame_pipeline (void)
{
	NSError *err = nil;
	id<MTLFunction> vs = [mx.library newFunctionWithName:@"flame_vertex"];
	id<MTLFunction> fs = [mx.library newFunctionWithName:@"flame_fragment"];
	if (!vs || !fs)
	{
		mtl_log ("the shader library has no flames (rt_flame is not available)");
		return nil;
	}
	MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
	d.vertexFunction = vs;
	d.fragmentFunction = fs;
	MTLRenderPipelineColorAttachmentDescriptor *a = d.colorAttachments[0];
	a.pixelFormat = MTLPixelFormatRGBA16Float;
	a.blendingEnabled = YES;
	a.rgbBlendOperation = a.alphaBlendOperation = MTLBlendOperationAdd;
	a.sourceRGBBlendFactor = a.destinationRGBBlendFactor = MTLBlendFactorOne;
	a.sourceAlphaBlendFactor = a.destinationAlphaBlendFactor = MTLBlendFactorOne;
	// the stretch of the ray through fire: the nearest entry (red, minimum), the farthest exit
	// (alpha, maximum)
	a = d.colorAttachments[1];
	a.pixelFormat = MTLPixelFormatRGBA16Float;
	a.blendingEnabled = YES;
	a.rgbBlendOperation = MTLBlendOperationMin;
	a.alphaBlendOperation = MTLBlendOperationMax;
	a.sourceRGBBlendFactor = a.destinationRGBBlendFactor = MTLBlendFactorOne;
	a.sourceAlphaBlendFactor = a.destinationAlphaBlendFactor = MTLBlendFactorOne;
	a.writeMask = MTLColorWriteMaskRed | MTLColorWriteMaskAlpha;
	d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
	id<MTLRenderPipelineState> pso = [mx.device newRenderPipelineStateWithDescriptor:d error:&err];
	if (!pso)
		mtl_log ("the flames' pipeline did not compile (rt_flame is not available): %s", err ? err.localizedDescription.UTF8String : "?");
	return pso;
}

static bool create_pipelines (void)
{
	NSError *err = nil;
	dispatch_data_t data = dispatch_data_create (g_rtquake_metallib, g_rtquake_metallib_len, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
	mx.library = [mx.device newLibraryWithData:data error:&err];
	if (!mx.library)
	{
		mtl_log ("the shader library could not be loaded: %s", err ? err.localizedDescription.UTF8String : "?");
		return false;
	}
	// what every frame needs
	mx.compositePso = make_pipeline ("composite", true);
	mx.picturePso = make_pipeline ("view_picture", true);
	if (!mx.compositePso || !mx.picturePso)
		return false;
	// the tracer and its denoiser: without them rt_mode 2 falls back to the CPU tracer
	mx.canTrace = false;
	if (mx.device.supportsRaytracing)
	{
		mx.tracePso = make_pipeline ("pathtrace", false);
		mx.temporalPso = make_pipeline ("denoise_temporal", false);
		mx.atrousPso = make_pipeline ("denoise_atrous", false);
		mx.canTrace = mx.tracePso && mx.temporalPso && mx.atrousPso;
	}
	else
		mtl_log ("this GPU has no Metal ray tracing");
	// the rasterizer: without it rt_mode 3 falls back to the software rasterizer
	mx.canDraw = create_draw_pipelines ();
	// the flames' volumes (rt_flame): without them the flames are Quake's models
	mx.flamePso = create_flame_pipeline ();
	mx.flameResolvePso = mx.flamePso ? make_pipeline ("flame_resolve", false) : nil;
	rt_gpu_flames = (mx.flamePso && mx.flameResolvePso) ? 1 : 0;
	// extras: without them their cvars have no effect
	mx.motionPso = make_pipeline ("motion_vectors", false);
	mx.upscalePrepPso = make_pipeline ("upscale_prep", false);
	mx.fgGeoPso = make_pipeline ("fg_geometry", false);
	mx.fgGenPso = make_pipeline ("fg_generate", false);
	return true;
}

static bool create_render_targets (int rw, int rh)
{
	bool ok = create_target (mx.color, rw, rh, MTLPixelFormatRGBA16Float)
		&& create_target (mx.albedo, rw, rh, MTLPixelFormatRGBA16Float)
		&& create_target (mx.emissive, rw, rh, MTLPixelFormatRGBA16Float)
		&& create_target (mx.normalDepth, rw, rh, MTLPixelFormatRGBA32Float)
		&& create_target (mx.wpos, rw, rh, MTLPixelFormatRGBA32Float)
		&& create_target (mx.objid, rw, rh, MTLPixelFormatR32Uint)
		// accumulated color + history length and the a-trous ping-pong (color + variance)
		// are half floats: the 25 tap filter reads them four times per frame.  Moments
		// stay 32 bit (the variance is a difference of nearly equal squares), two of them
		// (until 2026-11-17 in four channels, two of which were never used)
		&& create_target (mx.history[0], rw, rh, MTLPixelFormatRGBA16Float)
		&& create_target (mx.history[1], rw, rh, MTLPixelFormatRGBA16Float)
		&& create_target (mx.moments[0], rw, rh, MTLPixelFormatRG32Float)
		&& create_target (mx.moments[1], rw, rh, MTLPixelFormatRG32Float)
		&& create_target (mx.tmp[0], rw, rh, MTLPixelFormatRGBA16Float)
		&& create_target (mx.tmp[1], rw, rh, MTLPixelFormatRGBA16Float)
		&& create_target (mx.normalDepthPrev, rw, rh, MTLPixelFormatRGBA32Float)
		&& create_target (mx.objidPrev, rw, rh, MTLPixelFormatR32Uint);
	mx.rw = ok ? rw : 0;
	mx.rh = ok ? rh : 0;
	mx.historyValid = false;
	return ok;
}

// what the rasterizer draws into, at the render resolution: made when it is first used
static bool ensure_draw_targets (int rw, int rh)
{
	if (mx.visibility.tex && (int)mx.visibility.w == rw && (int)mx.visibility.h == rh)
		return true;
	const MTLTextureUsage usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	bool ok = create_texture (mx.visibility, rw, rh, MTLPixelFormatRG32Uint, usage)
		&& create_texture (mx.drawZ, rw, rh, MTLPixelFormatDepth32Float, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);	// (the flames read it)
	for (int i=0 ; i<3 && ok ; i++)
		ok = create_texture (mx.drawLayer[i], rw, rh, MTLPixelFormatRGBA16Float, usage);
	if (!ok)
		mx.visibility = GpuTexture ();
	return ok;
}

extern "C" qboolean DXR_Available (void)
{
	return !mtl_device_lost;
}

extern "C" qboolean DXR_CanDraw (void)
{
	return mx.inited && mx.canDraw && !mtl_device_lost;
}

extern "C" qboolean DXR_CanTrace (void)
{
	return mx.inited && mx.canTrace && !mtl_device_lost;
}

extern "C" const char *DXR_AdapterName (void)
{
	return mx.adapterName;
}

static void presenter_start (void);
static void presenter_stop (void);
static void feed_start (void);
static void feed_stop (void);
static int feed_unshown (void);
static void probe_start (void);
static void probe_summary (void);
static void nr_shutdown (void);
static void fg_reset (void);
static void upscaler_release (void);

extern "C" qboolean DXR_Init (void *hwnd, int width, int height)
{
	if (mx.inited)
		return true;
	@autoreleasepool
	{
		mx.layer = (__bridge CAMetalLayer *)hwnd;
		mx.width = width;
		mx.height = height;
		mx.device = MTLCreateSystemDefaultDevice ();
		if (!mx.device || !mx.layer)
		{
			mtl_log ("no Metal device");
			return false;
		}
		strncpy (mx.adapterName, mx.device.name.UTF8String ?: "Metal device", sizeof(mx.adapterName) - 1);
		mx.queue = [mx.device newCommandQueue];
		if (!mx.queue)
			return false;
		mx.presentQueue = [mx.device newCommandQueue];
		if (!mx.presentQueue)
			mx.presentQueue = mx.queue;
		mx.layer.device = mx.device;
		mx.layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
		mx.layer.framebufferOnly = NO;
		mx.layer.drawableSize = CGSizeMake (width, height);
		{
			CGColorSpaceRef srgb = CGColorSpaceCreateWithName (kCGColorSpaceSRGB);
			mx.layer.colorspace = srgb;			// the image is sRGB, whatever the display's own primaries are
			CGColorSpaceRelease (srgb);
		}
		mx.refresh = 1.0 / MacVID_RefreshRate ();

		for (int i=0 ; i<STAGE_COUNT ; i++)
			mx.gpuMs[i].store (0);
		mx.gpuErrors.store (0);
		if (!create_pipelines ())
			return false;
		for (unsigned i=0 ; i<FRAMES_IN_FLIGHT ; i++)
		{
			mx.frames[i].args = [mx.device newBufferWithLength:align_up (sizeof(SceneArgsData), 256) options:MTLResourceStorageModeShared];
			if (!mx.frames[i].args)
				return false;
		}
		mx.texTable = [mx.device newBufferWithLength:RT_MAX_MATERIALS * sizeof(MTLResourceID) options:MTLResourceStorageModeShared];
		if (!mx.texTable)
			return false;
		for (int i=0 ; i<3 ; i++)
			if (!create_target (mx.finalTex[i], width, height, MTLPixelFormatBGRA8Unorm))
				return false;
		if (!create_target (mx.dummyF, 4, 4, MTLPixelFormatRGBA16Float) || !create_target (mx.dummyU, 4, 4, MTLPixelFormatR32Uint))
			return false;
		if (!create_texture (mx.dummyZ, 4, 4, MTLPixelFormatDepth32Float, MTLTextureUsageShaderRead))
			return false;
		mx.readback = [mx.device newBufferWithLength:(NSUInteger)width * height * 4 options:MTLResourceStorageModeShared];
		if (mx.canTrace && !create_render_targets (256, 256))
			return false;

		probe_start ();
		presenter_start ();
		feed_start ();
		mx.sceneVersion = -1;
		mx.frameCounter = 0;
		mx.inited = true;
		mtl_log ("adapter: %s (%s, display %.0f Hz)", mx.adapterName, mx.canTrace ? "ray tracing" : "no ray tracing", 1.0 / mx.refresh);
	}
	return true;
}

// forgets every mesh, acceleration structure and texture of the scene; the GPU
// must be idle (the structures are destroyed, not retired).  The next frame
// uploads and builds everything again.
static void release_scene (void)
{
	mx.meshes.clear ();
	mx.cpuVerts.clear ();
	mx.cpuTris.clear ();
	mx.cpuIdx.clear ();
	mx.cpuMeshes.clear ();
	mx.dirtyMeshes.clear ();
	mx.arenaDirty = true;
	mx.textures.clear ();
	mx.texUse.clear ();
	mx.texUseDirty = true;
	mx.blasUse.clear ();
	pendingCompactions.clear ();		// they refer to the meshes that are gone
	mx.sceneVersion++;
	mx.uploadedMapVersion = -1;
	mx.lightsMapVersion = -1;
	mx.remapVersion = -1;
	mx.historyValid = false;
}

static void fg_summary (void);
static void nr_summary (void);

extern "C" void DXR_Shutdown (void)
{
	if (!mx.inited)
		return;
	@autoreleasepool
	{
		cmd_discard ();
		mx.frameOpen = false;
		presenter_stop ();
		int unshown = feed_unshown ();
		feed_stop ();
		wait_gpu_idle ();
		probe_summary ();
		fg_summary ();
		fg_reset ();
		nr_summary ();
		nr_shutdown ();
		upscaler_release ();
		release_scene ();
		int presented = mx.numPresented, overlayOnly = mx.numOverlayOnly, skipped = mx.numOverlaySkipped, errors = mx.gpuErrors.load ();
		// the state struct owns everything through strong references; reset by destroying in place
		mx.~MtlState ();
		new (&mx) MtlState ();
		mtl_log ("shut down (%i frames presented, %i more 2D only, %i 2D updates skipped, %i command buffers failed)", presented, overlayOnly, skipped, errors);
		if (unshown > 0)
			mtl_log ("%i of those frames came faster than the display took images and were not shown", unshown);
	}
}

// ---------------------------------------------------------------------------
// scene upload
// ---------------------------------------------------------------------------
static bool upload_materials (void)
{
	std::vector<GpuMaterial> mats (rt_scene.nummats);
	MTLResourceID *table = (MTLResourceID *)mx.texTable.contents;
	// textures: one entry of the table per material
	if ((int)mx.textures.size () < rt_scene.nummats)
		mx.textures.resize (rt_scene.nummats);
	for (int i=0 ; i<rt_scene.nummats ; i++)
	{
		const rt_material_t *m = &rt_scene.mats[i];
		GpuMaterial &g = mats[i];
		g.flags = m->flags;
		g.width = m->width;
		g.height = m->height;
		g.tex = i;
		g.roughness = m->roughness;
		g.metalness = m->metalness;
		g.emissive = m->emissive_scale;
		g.alpha = m->alpha;
		g.tint.x = m->tint[0]; g.tint.y = m->tint[1]; g.tint.z = m->tint[2]; g.tint.w = 0;
		g.ecolor.x = m->emissive_color[0]; g.ecolor.y = m->emissive_color[1]; g.ecolor.z = m->emissive_color[2]; g.ecolor.w = 0;
		g.anim_next = m->anim_next;
		g.anim_total = m->anim_total;
		g.anim_min = m->anim_min;
		g.anim_max = m->anim_max;
		g.alt_anims = m->alt_anims;
		g.pad0 = g.pad1 = g.pad2 = 0;
		if (m->gpu_id != mx.sceneVersion || !mx.textures[i].tex)
		{
			if (m->rgba && m->width > 0)
			{
				if (!upload_texture (mx.textures[i], m->rgba, m->width, m->height, 4, MTLPixelFormatRGBA8Unorm_sRGB))
					return false;
				table[i] = mx.textures[i].tex.gpuResourceID;
				mx.texUseDirty = true;
			}
			((rt_material_t *)m)->gpu_id = mx.sceneVersion;
		}
	}
	// every entry a material can select must hold a texture: materials without
	// pixels alias the first real one
	{
		id<MTLTexture> fallback = nil;
		for (int i=0 ; i<rt_scene.nummats && !fallback ; i++)
			fallback = mx.textures[i].tex;
		for (int i=0 ; i<rt_scene.nummats && fallback ; i++)
			if (!mx.textures[i].tex)
				table[i] = fallback.gpuResourceID;
	}
	if (mx.texUseDirty)
	{
		mx.texUse.clear ();
		for (auto &t : mx.textures)
			if (t.tex)
				mx.texUse.push_back (t.tex);
		mx.texUseDirty = false;
	}
	return upload_buffer (mx.materials, mats.data (), mats.size () * sizeof(GpuMaterial));
}

static bool upload_static_scene (void)
{
	// surfaces
	{
		std::vector<GpuSurf> s (rt_scene.numsurfs ? rt_scene.numsurfs : 1);
		for (int i=0 ; i<rt_scene.numsurfs ; i++)
		{
			const rt_surf_t *rs = &rt_scene.surfs[i];
			GpuSurf &g = s[i];
			g.vec0.x = rs->vecs[0][0]; g.vec0.y = rs->vecs[0][1]; g.vec0.z = rs->vecs[0][2]; g.vec0.w = rs->vecs[0][3];
			g.vec1.x = rs->vecs[1][0]; g.vec1.y = rs->vecs[1][1]; g.vec1.z = rs->vecs[1][2]; g.vec1.w = rs->vecs[1][3];
			g.tmin0 = rs->texturemins[0]; g.tmin1 = rs->texturemins[1];
			g.ext0 = rs->extents[0]; g.ext1 = rs->extents[1];
			g.lightofs = rs->lightofs;
			g.styles = rs->styles[0] | (rs->styles[1] << 8) | (rs->styles[2] << 16) | ((unsigned)rs->styles[3] << 24);
			g.lightlist = rs->lightlist;
			g.flags = rs->flags;
			g.nx = rs->normal[0]; g.ny = rs->normal[1]; g.nz = rs->normal[2]; g.dist = rs->dist;
		}
		if (!upload_buffer (mx.surfs, s.data (), s.size () * sizeof(GpuSurf))) return false;
	}
	// lightmaps
	{
		model_t *world = cl.worldmodel;
		int lmsize = 0;
		mx.haveLightdataRgb = false;
		if (world && world->lightdata)
		{
			// size: scan surfaces for the maximum offset (the model does not store the lump size)
			for (int i=0 ; i<rt_scene.numsurfs ; i++)
			{
				const rt_surf_t *rs = &rt_scene.surfs[i];
				if (rs->lightofs < 0) continue;
				int smax = (rs->extents[0] >> 4) + 1, tmax = (rs->extents[1] >> 4) + 1, ns = 0;
				while (ns < 4 && rs->styles[ns] != 255) ns++;
				int end = rs->lightofs + smax * tmax * ns;
				if (end > lmsize) lmsize = end;
			}
		}
		if (lmsize > 0)
		{
			// (the shader reads whole words: a few bytes of slack behind the last sample)
			std::vector<byte> lm (align_up (lmsize + 8, 4), 0);
			memcpy (lm.data (), world->lightdata, lmsize);
			if (!upload_buffer (mx.lightdata, lm.data (), lm.size ())) return false;
			if (world->lightdata_rgb)
			{
				std::vector<byte> rgb (align_up ((uint64_t)lmsize * 3 + 8, 4), 0);
				memcpy (rgb.data (), world->lightdata_rgb, (size_t)lmsize * 3);
				if (!upload_buffer (mx.lightdataRgb, rgb.data (), rgb.size ())) return false;
				mx.haveLightdataRgb = true;
			}
		}
		else
		{
			static const unsigned zero[4] = {0,0,0,0};
			if (!upload_buffer (mx.lightdata, zero, 16)) return false;
		}
	}
	// sky
	{
		static unsigned black[4] = {0,0,0,0};
		for (int i=0 ; i<6 ; i++)
		{
			if (rt_scene.sky.has_box && rt_scene.sky.faces[i])
			{
				if (!upload_texture (mx.skyFaces[i], rt_scene.sky.faces[i], rt_scene.sky.size, rt_scene.sky.size, 4, MTLPixelFormatRGBA8Unorm_sRGB)) return false;
			}
			else
			{
				if (!upload_texture (mx.skyFaces[i], black, 2, 2, 4, MTLPixelFormatRGBA8Unorm_sRGB)) return false;
			}
		}
		if (rt_scene.sky.has_classic)
		{
			if (!upload_texture (mx.skySolid, rt_scene.sky.sky_solid, 128, 128, 1, MTLPixelFormatR8Uint)) return false;
			if (!upload_texture (mx.skyAlpha, rt_scene.sky.sky_alpha, 128, 128, 1, MTLPixelFormatR8Uint)) return false;
		}
		else
		{
			static byte z[16] = {0};
			if (!upload_texture (mx.skySolid, z, 4, 4, 1, MTLPixelFormatR8Uint)) return false;
			if (!upload_texture (mx.skyAlpha, z, 4, 4, 1, MTLPixelFormatR8Uint)) return false;
		}
	}
	return true;
}

static int tri_class (int f)
{
	return (f & (RT_TF_SKY | RT_TF_LIQUID | RT_TF_NOSHADOW)) ? 2 : ((f & RT_TF_ALPHATEST) ? 1 : 0);
}

// convert a cpu mesh into arena data; the acceleration structures follow (build_mesh_blas)
static bool build_mesh (int cpuIndex, bool &needsBuild)
{
	rt_mesh_t *m = rt_scene.meshes[cpuIndex];
	if ((int)mx.meshes.size () <= cpuIndex)
		mx.meshes.resize (cpuIndex + 1);
	GpuMeshRec &rec = mx.meshes[cpuIndex];
	needsBuild = false;
	if (rec.valid && rec.version == m->gpu_version)
		return true;

	// partition triangles: opaque, alpha tested, special
	std::vector<int> order;
	order.reserve (m->numtris);
	unsigned nOpaque = 0, nAlpha = 0, nSpecial = 0;
	for (int pass=0 ; pass<3 ; pass++)
		for (int i=0 ; i<m->numtris ; i++)
		{
			if (tri_class (m->tris[i].flags) != pass) continue;
			order.push_back (i);
			if (pass == 0) nOpaque++; else if (pass == 1) nAlpha++; else nSpecial++;
		}

	bool reuse = rec.valid && (unsigned)m->numverts <= rec.vertCapacity && (unsigned)m->numtris <= rec.triCapacity;
	// (the same triangles in the same place: compared below while they are written)
	bool sameTris = reuse && m->dynamic && rec.dynamic && (unsigned)m->numverts == rec.numVerts
		&& nOpaque == rec.nOpaque && nAlpha == rec.nAlpha && nSpecial == rec.nSpecial;
	// previous acceleration structures may still be in use by in-flight frames
	auto drop = [&](id<MTLAccelerationStructure> __strong &r) { if (r) { mx.frames[mx.frameIndex].garbage.push_back (r); r = nil; } };
	drop (rec.blas);
	drop (rec.blasSpecial);
	rec.compacted = false;
	if (!reuse)
	{
		// dynamic meshes (particles/sprites) get headroom so that they rarely move in the arena
		unsigned vcap = m->numverts, tcap = m->numtris;
		if (m->dynamic)
		{
			vcap = (vcap * 3 / 2 + 1023) & ~1023u;
			tcap = (tcap * 3 / 2 + 1023) & ~1023u;
		}
		rec.vertOffset = (unsigned)mx.cpuVerts.size ();
		rec.vertCapacity = vcap;
		rec.triOffset = (unsigned)mx.cpuTris.size ();
		rec.triCapacity = tcap;
		rec.idxOffset = (unsigned)mx.cpuIdx.size ();
		mx.cpuVerts.resize (rec.vertOffset + vcap);
		mx.cpuTris.resize (rec.triOffset + tcap);
		mx.cpuIdx.resize (rec.idxOffset + tcap * 3);
		// the new range is uploaded incrementally; a full upload only happens when the GPU arena must grow
	}
	rec.numVerts = m->numverts;
	rec.nOpaque = nOpaque; rec.nAlpha = nAlpha; rec.nSpecial = nSpecial;
	mx.dirtyMeshes.push_back (cpuIndex);
	for (int i=0 ; i<m->numverts ; i++)
	{
		const rt_vertex_t *v = &m->verts[i];
		GpuVertex &g = mx.cpuVerts[rec.vertOffset + i];
		g.px = v->pos[0]; g.py = v->pos[1]; g.pz = v->pos[2];
		g.u = v->uv[0]; g.v = v->uv[1];
		g.nx = v->nrm[0]; g.ny = v->nrm[1]; g.nz = v->nrm[2];
	}
	for (int k=0 ; k<m->numtris ; k++)
	{
		const rt_tri_t *t = &m->tris[order[k]];
		GpuTri &g = mx.cpuTris[rec.triOffset + k];
		unsigned matflags = (unsigned)t->mat | ((unsigned)t->flags << 16);
		if (sameTris && (g.v0 != rec.vertOffset + t->v[0] || g.v1 != rec.vertOffset + t->v[1] || g.v2 != rec.vertOffset + t->v[2] || g.matflags != matflags))
			sameTris = false;
		g.v0 = rec.vertOffset + t->v[0];
		g.v1 = rec.vertOffset + t->v[1];
		g.v2 = rec.vertOffset + t->v[2];
		g.matflags = matflags;
		g.surf = t->surf;
		mx.cpuIdx[rec.idxOffset + k*3 + 0] = t->v[0];
		mx.cpuIdx[rec.idxOffset + k*3 + 1] = t->v[1];
		mx.cpuIdx[rec.idxOffset + k*3 + 2] = t->v[2];
	}
	rec.cpu_mesh = cpuIndex;
	rec.version = m->gpu_version;
	rec.dynSameTris = sameTris;
	rec.dynamic = m->dynamic != 0;
	rec.valid = true;
	needsBuild = true;
	return true;
}

static bool upload_arenas (void)
{
	if (!mx.arenaDirty && mx.dirtyMeshes.empty ())
		return true;
	uint64_t vbytes = mx.cpuVerts.size () * sizeof(GpuVertex), tbytes = mx.cpuTris.size () * sizeof(GpuTri), ibytes = mx.cpuIdx.size () * sizeof(unsigned);
	bool full = mx.arenaDirty || !mx.vertices.buf || mx.vertices.size < vbytes || mx.tris.size < tbytes || mx.indices.size < ibytes;
	if (full)
	{
		// grow with headroom so that dynamic meshes do not force a full upload every time
		auto grown = [](uint64_t need) { uint64_t cap = 1 << 20; while (cap < need) cap *= 2; return cap + cap / 2; };
		if (!mx.vertices.buf || mx.vertices.size < vbytes) { retire (mx.vertices.buf); if (!create_buffer (mx.vertices, grown (vbytes))) return false; }
		if (!mx.tris.buf || mx.tris.size < tbytes) { retire (mx.tris.buf); if (!create_buffer (mx.tris, grown (tbytes))) return false; }
		if (!mx.indices.buf || mx.indices.size < ibytes) { retire (mx.indices.buf); if (!create_buffer (mx.indices, grown (ibytes))) return false; }
		if (!upload_buffer_range (mx.vertices, 0, mx.cpuVerts.data (), vbytes)) return false;
		if (!upload_buffer_range (mx.tris, 0, mx.cpuTris.data (), tbytes)) return false;
		if (!upload_buffer_range (mx.indices, 0, mx.cpuIdx.data (), ibytes)) return false;
	}
	else
	{
		for (int mi : mx.dirtyMeshes)
		{
			const GpuMeshRec &r = mx.meshes[mi];
			unsigned ntri = r.nOpaque + r.nAlpha + r.nSpecial;
			if (!upload_buffer_range (mx.vertices, (uint64_t)r.vertOffset * sizeof(GpuVertex), &mx.cpuVerts[r.vertOffset], (uint64_t)r.numVerts * sizeof(GpuVertex))) return false;
			if (!upload_buffer_range (mx.tris, (uint64_t)r.triOffset * sizeof(GpuTri), &mx.cpuTris[r.triOffset], (uint64_t)ntri * sizeof(GpuTri))) return false;
			if (!upload_buffer_range (mx.indices, (uint64_t)r.idxOffset * sizeof(unsigned), &mx.cpuIdx[r.idxOffset], (uint64_t)ntri * 3 * sizeof(unsigned))) return false;
		}
	}
	mx.dirtyMeshes.clear ();
	// mesh table.  An animated mesh changes its vertices every frame and its place in the
	// arenas almost never: the table goes up only when an entry changed (as in the Direct3D
	// 12 and Vulkan backends since 2026-11-16)
	bool tableChanged = full || !mx.meshBuf.buf || mx.cpuMeshes.size () != mx.meshes.size ();
	mx.cpuMeshes.resize (mx.meshes.size ());
	for (size_t i=0 ; i<mx.meshes.size () ; i++)
	{
		const GpuMeshRec &r = mx.meshes[i];
		GpuMesh &g = mx.cpuMeshes[i];
		tableChanged |= g.vertOffset != r.vertOffset || g.triOffset != r.triOffset
			|| g.nOpaque != r.nOpaque || g.nAlpha != r.nAlpha || g.nSpecial != r.nSpecial;
		g.vertOffset = r.vertOffset; g.triOffset = r.triOffset;
		g.nOpaque = r.nOpaque; g.nAlpha = r.nAlpha; g.nSpecial = r.nSpecial;
		g.flags = 0; g.pad0 = g.pad1 = 0;
	}
	if (tableChanged && !upload_buffer (mx.meshBuf, mx.cpuMeshes.data (), (mx.cpuMeshes.size () ? mx.cpuMeshes.size () : 1) * sizeof(GpuMesh)))
	{
		mx.cpuMeshes.clear ();		// (the next frame uploads the table again)
		return false;
	}
	mx.arenaDirty = false;
	return true;
}

static bool ensure_scratch (GpuBuffer &scratch, uint64_t size)
{
	if (scratch.buf && scratch.size >= size)
		return true;
	if (scratch.buf)
		mx.frames[mx.frameIndex].garbage.push_back (scratch.buf);
	uint64_t cap = scratch.size ? scratch.size : (4 << 20);
	while (cap < size) cap *= 2;
	return create_buffer (scratch, cap);
}

// builds one structure over the triangle range [firstTri, firstTri + nOpaque + nAlpha).
// Opaque triangles are a geometry the hardware accepts by itself; alpha tested ones,
// and the billboards of the particle mesh, are one whose hits the tracer is asked about.
// refitSource: refit that structure (built with refitable, over the same triangles) into
// out instead of building one
static bool build_blas (GpuMeshRec &rec, int meshIndex, bool special, unsigned firstTri, unsigned nOpaque, unsigned nAlpha,
	id<MTLAccelerationStructure> __strong &out, uint64_t *outSize, bool allowCompaction, bool fastBuild,
	bool refitable = false, id<MTLAccelerationStructure> refitSource = nil)
{
	unsigned ranges[2][2] = { {firstTri, nOpaque}, {firstTri + nOpaque, nAlpha} };
	// the particle/sprite mesh is visited by intersection queries as non opaque candidates
	bool billboard = meshIndex >= 0 && meshIndex < rt_scene.nummeshes && rt_scene.meshes[meshIndex] && (rt_scene.meshes[meshIndex]->flags & RT_MESH_PARTICLES);
	NSMutableArray<MTLAccelerationStructureGeometryDescriptor *> *geoms = [NSMutableArray arrayWithCapacity:2];
	for (unsigned g=0 ; g<2 ; g++)
	{
		if (ranges[g][1] == 0)
			continue;		// (a part without opaque triangles has the alpha tested geometry alone, see gpu_tri_index)
		MTLAccelerationStructureTriangleGeometryDescriptor *d = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
		d.opaque = (g == 0 && !billboard);
		d.vertexBuffer = mx.vertices.buf;
		d.vertexBufferOffset = (uint64_t)rec.vertOffset * sizeof(GpuVertex);
		d.vertexStride = sizeof(GpuVertex);
		d.vertexFormat = MTLAttributeFormatFloat3;
		d.indexBuffer = mx.indices.buf;
		d.indexBufferOffset = ((uint64_t)rec.idxOffset + (uint64_t)(ranges[g][0] - rec.triOffset) * 3) * sizeof(unsigned);
		d.indexType = MTLIndexTypeUInt32;
		d.triangleCount = ranges[g][1];
		[geoms addObject:d];
	}
	if (geoms.count == 0)
	{
		if (rec.dynamic)
			rec.dynHas[special ? 1 : 0] = false;
		return true;
	}

	MTLPrimitiveAccelerationStructureDescriptor *desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
	desc.geometryDescriptors = geoms;
	desc.usage = (fastBuild ? MTLAccelerationStructureUsagePreferFastBuild : MTLAccelerationStructureUsageNone)
		| (refitable ? MTLAccelerationStructureUsageRefit : MTLAccelerationStructureUsageNone);
	MTLAccelerationStructureSizes sizes = [mx.device accelerationStructureSizesWithDescriptor:desc];
	if (sizes.accelerationStructureSize == 0)
	{
		if (rec.dynamic)
			rec.dynHas[special ? 1 : 0] = false;
		return true;
	}
	id<MTLBuffer> scratch = nil;
	uint64_t scratchOffset = 0;
	if (rec.dynamic)
	{
		GpuBuffer &ds = mx.dynScratch[mx.frameIndex];
		uint64_t need = align_up ((refitSource ? sizes.refitScratchBufferSize : sizes.buildScratchBufferSize) + 1, 256);
		if (!ds.buf || mx.dynScratchUsed + need > ds.size)
		{
			uint64_t cap = ds.size ? ds.size * 2 : (8 << 20);
			while (cap < need) cap *= 2;
			if (ds.buf)
				mx.frames[mx.frameIndex].garbage.push_back (ds.buf);	// (this frame's builds so far use it)
			if (!create_buffer (ds, cap, MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked))
				return false;
			mx.dynScratchUsed = 0;
		}
		scratch = ds.buf;
		scratchOffset = mx.dynScratchUsed;
		mx.dynScratchUsed += need;
	}
	else
	{
		if (!ensure_scratch (mx.blasScratch, sizes.buildScratchBufferSize))
			return false;
		scratch = mx.blasScratch.buf;
	}
	// static meshes arrive here with an empty slot (build_mesh retired the old
	// structure); dynamic meshes reuse their ring structure while it is large enough
	// (a refit in place has it already)
	if ((!out || !outSize || *outSize < sizes.accelerationStructureSize) && !(refitSource && out == refitSource))
	{
		uint64_t size = rec.dynamic ? align_up (sizes.accelerationStructureSize + sizes.accelerationStructureSize / 2, 65536) : sizes.accelerationStructureSize;
		if (out)
			mx.frames[mx.frameIndex].garbage.push_back (out);
		out = [mx.device newAccelerationStructureWithSize:size];
		if (!out)
		{
			mtl_log ("an acceleration structure of %llu bytes could not be made", (unsigned long long)size);
			return false;
		}
		if (outSize)
			*outSize = size;
	}
	if (refitSource)
		[accel () refitAccelerationStructure:refitSource descriptor:desc destination:(out == refitSource ? nil : out) scratchBuffer:scratch scratchBufferOffset:scratchOffset];
	else
		[accel () buildAccelerationStructure:out descriptor:desc scratchBuffer:scratch scratchBufferOffset:scratchOffset];
	if (allowCompaction)
	{
		PendingCompaction pc;
		pc.mesh = meshIndex;
		pc.special = special;
		pc.frame = mx.frameCounter;
		pc.source = out;
		pc.sizeBuf = [mx.device newBufferWithLength:16 options:MTLResourceStorageModeShared];
		if (pc.sizeBuf)
		{
			[accel () writeCompactedAccelerationStructureSize:out toBuffer:pc.sizeBuf offset:0 sizeDataType:MTLDataTypeULong];
			pendingCompactions.push_back (pc);
		}
	}
	return true;
}

// the acceleration structure of a mesh part for this frame's instances (nil = none)
static id<MTLAccelerationStructure> mesh_blas (const GpuMeshRec &rec, int part)
{
	if (rec.dynamic)
		return rec.dynHas[part] ? rec.dynBlas[part][rec.dynCur] : nil;
	return part ? rec.blasSpecial : rec.blas;
}

static bool build_mesh_blas (int cpuIndex, bool fastBuild)
{
	GpuMeshRec &rec = mx.meshes[cpuIndex];
	rt_mesh_t *m = rt_scene.meshes[cpuIndex];
	bool isStatic = (m->flags & (RT_MESH_WORLD | RT_MESH_BMODEL)) != 0;
	bool compact = isStatic && !rec.dynamic && (rec.nOpaque + rec.nAlpha) > 4096;
	if (rec.dynamic)
	{
		// dynamic meshes rotate through FRAMES_IN_FLIGHT structures per part: the slot of
		// this frame was last used by a frame the GPU has finished (begin_frame waited for
		// it), so it can be built over without a new allocation
		// (the particles' triangles change every frame: they are always built)
		bool refitable = !(m->flags & RT_MESH_PARTICLES);
		bool refit = refitable && rec.dynSameTris && rec.dynRefits < DYN_REFITS;
		unsigned prev = rec.dynCur;
		bool had[2] = { rec.dynHas[0], rec.dynHas[1] };
		rec.dynCur = mx.frameIndex;
		rec.dynHas[0] = rec.nOpaque + rec.nAlpha > 0;
		rec.dynHas[1] = rec.nSpecial > 0;
		for (int part=0 ; part<2 && refit ; part++)
			if (rec.dynHas[part] && (!had[part] || !rec.dynBlas[part][prev]))
				refit = false;
		if (rec.dynHas[0] && !build_blas (rec, cpuIndex, false, rec.triOffset, rec.nOpaque, rec.nAlpha, rec.dynBlas[0][mx.frameIndex], &rec.dynSize[0][mx.frameIndex], false, fastBuild,
			refitable, refit ? rec.dynBlas[0][prev] : nil))
			return false;
		if (rec.dynHas[1] && !build_blas (rec, cpuIndex, true, rec.triOffset + rec.nOpaque + rec.nAlpha, rec.nSpecial, 0, rec.dynBlas[1][mx.frameIndex], &rec.dynSize[1][mx.frameIndex], false, fastBuild,
			refitable, refit ? rec.dynBlas[1][prev] : nil))
			return false;
		rec.dynRefits = refit ? rec.dynRefits + 1 : 0;
		return true;
	}
	if (rec.nOpaque + rec.nAlpha > 0)
		if (!build_blas (rec, cpuIndex, false, rec.triOffset, rec.nOpaque, rec.nAlpha, rec.blas, nullptr, compact, fastBuild))
			return false;
	if (rec.nSpecial > 0)
		if (!build_blas (rec, cpuIndex, true, rec.triOffset + rec.nOpaque + rec.nAlpha, rec.nSpecial, 0, rec.blasSpecial, nullptr, false, fastBuild))
			return false;
	return true;
}

// finish compactions whose build has completed: copy into right-sized structures
static void process_compactions (void)
{
	int done = 0;
	for (size_t i=0 ; i<pendingCompactions.size () && done < 4 ; )
	{
		PendingCompaction pc = pendingCompactions[i];
		if (mx.frameCounter - pc.frame < (int)FRAMES_IN_FLIGHT + 1)
		{
			i++;
			continue;
		}
		uint64_t size = *(const uint64_t *)pc.sizeBuf.contents;
		if (pc.mesh >= 0 && pc.mesh < (int)mx.meshes.size () && size > 0)
		{
			GpuMeshRec &rec = mx.meshes[pc.mesh];
			id<MTLAccelerationStructure> __strong &slot = pc.special ? rec.blasSpecial : rec.blas;
			// (a mesh that was built again since has another structure in the slot)
			if (slot && slot == pc.source && rec.valid && size < slot.size)
			{
				id<MTLAccelerationStructure> dst = [mx.device newAccelerationStructureWithSize:size];
				if (dst)
				{
					[accel () copyAndCompactAccelerationStructure:slot toAccelerationStructure:dst];
					mx.frames[mx.frameIndex].garbage.push_back (slot);
					slot = dst;
					rec.compacted = true;
				}
			}
		}
		pendingCompactions.erase (pendingCompactions.begin () + i);
		done++;
	}
}

// the record of an instance as the kernels read it
static void fill_instance (const rt_instance_t *in, GpuInstance &g)
{
	g.xf0.x = in->xform[0][0]; g.xf0.y = in->xform[0][1]; g.xf0.z = in->xform[0][2]; g.xf0.w = in->xform[0][3];
	g.xf1.x = in->xform[1][0]; g.xf1.y = in->xform[1][1]; g.xf1.z = in->xform[1][2]; g.xf1.w = in->xform[1][3];
	g.xf2.x = in->xform[2][0]; g.xf2.y = in->xform[2][1]; g.xf2.z = in->xform[2][2]; g.xf2.w = in->xform[2][3];
	g.inv0.x = in->inv[0][0]; g.inv0.y = in->inv[0][1]; g.inv0.z = in->inv[0][2]; g.inv0.w = in->inv[0][3];
	g.inv1.x = in->inv[1][0]; g.inv1.y = in->inv[1][1]; g.inv1.z = in->inv[1][2]; g.inv1.w = in->inv[1][3];
	g.inv2.x = in->inv[2][0]; g.inv2.y = in->inv[2][1]; g.inv2.z = in->inv[2][2]; g.inv2.w = in->inv[2][3];
	g.mesh = in->mesh;
	g.mask = in->mask;
	g.lightlist = in->lightlist;
	g.entity = in->entity;
	g.skin = in->skin;
	g.flags = in->flags;
	g.light = g.shade = 0;
}

// The instance records of a frame of the rasterizer.  It needs no acceleration structure,
// but what the tracer finds with a ray it has to be told: the light of an entity that has
// no lightmaps.  That is the software renderer's (R_DrawEntitiesOnList, R_DrawViewModel):
// the lightmap sample under the entity's origin, a little at least for the weapon, limited
// so that a model in bright light does not wash out; all of it on every side, and as much
// again (up to the limit) on the side that faces the light (raster_light).
static bool upload_instances (void)
{
	std::vector<GpuInstance> infos (rt_scene.numinsts ? rt_scene.numinsts : 1);
	memset (infos.data (), 0, infos.size () * sizeof(GpuInstance));
	for (int i=0 ; i<rt_scene.numinsts ; i++)
	{
		const rt_instance_t *in = &rt_scene.insts[i];
		GpuInstance &g = infos[i];
		fill_instance (in, g);
		if (in->mask & (RT_MASK_ALIAS | RT_MASK_VIEWMODEL | RT_MASK_BMODEL))
		{
			vec3_t org = { in->xform[0][3], in->xform[1][3], in->xform[2][3] };
			float light = (float)R_LightPoint (org);
			if ((in->mask & RT_MASK_VIEWMODEL) && light < 24)
				light = 24;
			float ambient = light > 128 ? 128 : light;
			float shade = ambient + light > 192 ? 192 - ambient : light;
			g.light = ambient / 128.0f;
			g.shade = shade / 128.0f;
		}
	}
	return upload_data (infos.data (), infos.size () * sizeof(GpuInstance), mx.instances);
}

static bool build_tlas (void)
{
	// instance descriptors
	std::vector<MTLAccelerationStructureUserIDInstanceDescriptor> descs;
	std::vector<GpuInstance> infos (rt_scene.numinsts ? rt_scene.numinsts : 1);
	NSMutableArray<id<MTLAccelerationStructure>> *structures = [NSMutableArray array];
	descs.reserve (rt_scene.numinsts * 2);
	mx.blasUse.clear ();
	memset (infos.data (), 0, infos.size () * sizeof(GpuInstance));
	for (int i=0 ; i<rt_scene.numinsts ; i++)
	{
		const rt_instance_t *in = &rt_scene.insts[i];
		GpuInstance &g = infos[i];
		fill_instance (in, g);
		if (in->mesh < 0 || in->mesh >= (int)mx.meshes.size ())
			continue;
		const GpuMeshRec &rec = mx.meshes[in->mesh];
		if (!rec.valid)
			continue;
		for (int part=0 ; part<2 ; part++)
		{
			id<MTLAccelerationStructure> blas = mesh_blas (rec, part);
			if (!blas)
				continue;
			MTLAccelerationStructureUserIDInstanceDescriptor d;
			memset (&d, 0, sizeof(d));
			for (int c=0 ; c<4 ; c++)
				d.transformationMatrix.columns[c] = MTLPackedFloat3Make (in->xform[0][c], in->xform[1][c], in->xform[2][c]);
			d.options = MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
			// billboards keep their own mask (particles | sprite) so that only the translucent pass sees them
			d.mask = (part && !(rt_scene.meshes[in->mesh]->flags & RT_MESH_PARTICLES)) ? GMASK_SPECIAL : (in->mask & 0x7f);
			d.intersectionFunctionTableOffset = 0;
			d.accelerationStructureIndex = (uint32_t)structures.count;
			d.userID = (uint32_t)i | (part ? GINST_SPECIAL_BIT : 0);
			[structures addObject:blas];
			mx.blasUse.push_back (blas);
			descs.push_back (d);
		}
	}
	if (!upload_data (infos.data (), infos.size () * sizeof(GpuInstance), mx.instances))
		return false;
	if (descs.empty ())
	{
		mtl_log ("the frame has no geometry to trace");
		return false;
	}

	// the instance descriptors are read by the GPU during the build
	Upload du;
	if (!upload_data (descs.data (), descs.size () * sizeof(descs[0]), du))
		return false;

	MTLInstanceAccelerationStructureDescriptor *desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
	desc.instancedAccelerationStructures = structures;
	desc.instanceCount = descs.size ();
	desc.instanceDescriptorBuffer = du.buf;
	desc.instanceDescriptorBufferOffset = du.offset;
	desc.instanceDescriptorStride = sizeof(descs[0]);
	desc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
	MTLAccelerationStructureSizes sizes = [mx.device accelerationStructureSizesWithDescriptor:desc];
	if (!ensure_scratch (mx.tlasScratch, sizes.buildScratchBufferSize))
		return false;
	if (!mx.tlas || mx.tlasSize < sizes.accelerationStructureSize)
	{
		if (mx.tlas)
			mx.frames[mx.frameIndex].garbage.push_back (mx.tlas);
		uint64_t cap = sizes.accelerationStructureSize * 2;
		mx.tlas = [mx.device newAccelerationStructureWithSize:cap];
		if (!mx.tlas)
			return false;
		mx.tlasSize = cap;
	}
	[accel () buildAccelerationStructure:mx.tlas descriptor:desc scratchBuffer:mx.tlasScratch.buf scratchBufferOffset:0];
	return true;
}

static void convert_light (const rt_light_t *l, GpuLight &g, const std::vector<unsigned> &remap)
{
	g.ox = l->origin[0]; g.oy = l->origin[1]; g.oz = l->origin[2];
	g.type = l->type;
	g.cr = l->color[0]; g.cg = l->color[1]; g.cb = l->color[2];
	g.intensity = l->intensity;
	g.atten = l->atten;
	g.falloff = l->falloff;
	g.radius = l->radius;
	g.size = l->size;
	g.dx = l->dir[0]; g.dy = l->dir[1]; g.dz = l->dir[2];
	g.cos_outer = l->cos_outer;
	g.cos_inner = l->cos_inner;
	g.style = l->style;
	g.tri = (l->type == RT_LIGHT_TRI && l->tri >= 0 && l->tri < (int)remap.size ()) ? remap[l->tri] : 0;
	if (l->type == RT_LIGHT_FLAME) g.tri = l->tri;
	g.area = l->area;
}

// static lights and light lists are uploaded once per map; dynamic lights and
// the per-frame instance light lists are small range updates
static bool upload_lights (void)
{
	const GpuMeshRec *world = (rt_scene.world_mesh >= 0 && rt_scene.world_mesh < (int)mx.meshes.size ()) ? &mx.meshes[rt_scene.world_mesh] : nullptr;

	// cpu triangle index -> gpu arena index for emissive lights (world mesh partition order)
	if (world && (mx.remapVersion != world->version || mx.remap.size () != (size_t)rt_scene.meshes[rt_scene.world_mesh]->numtris))
	{
		rt_mesh_t *m = rt_scene.meshes[rt_scene.world_mesh];
		mx.remap.assign (m->numtris, 0);
		unsigned pos = 0;
		for (int pass=0 ; pass<3 ; pass++)
			for (int i=0 ; i<m->numtris ; i++)
			{
				if (tri_class (m->tris[i].flags) != pass) continue;
				mx.remap[i] = world->triOffset + pos++;
			}
		mx.remapVersion = world->version;
		mx.lightsMapVersion = -1;		// emissive light references changed
	}

	uint64_t lightCap = ((uint64_t)rt_scene.numstaticlights + MAX_DLIGHTS + 1) * sizeof(GpuLight);
	uint64_t listCap = ((uint64_t)(rt_scene.lightlist_capacity > 0 ? rt_scene.lightlist_capacity : 1)) * sizeof(int);
	if (mx.lightsMapVersion != rt_scene.map_version || !mx.lights.buf || mx.lights.size < lightCap || !mx.lightlists.buf || mx.lightlists.size < listCap)
	{
		std::vector<GpuLight> ls (rt_scene.numstaticlights + MAX_DLIGHTS + 1);
		memset (ls.data (), 0, ls.size () * sizeof(GpuLight));
		for (int i=0 ; i<rt_scene.numstaticlights ; i++)
			convert_light (&rt_scene.lights[i], ls[i], mx.remap);
		retire (mx.lights.buf);
		if (!create_buffer (mx.lights, lightCap)) return false;
		if (!upload_buffer_range (mx.lights, 0, ls.data (), ls.size () * sizeof(GpuLight))) return false;

		retire (mx.lightlists.buf);
		if (!create_buffer (mx.lightlists, listCap)) return false;
		if (rt_scene.lightlist_data && rt_scene.lightlist_size > 0)
			if (!upload_buffer_range (mx.lightlists, 0, rt_scene.lightlist_data, (uint64_t)rt_scene.lightlist_size * sizeof(int))) return false;
		mx.lightsMapVersion = rt_scene.map_version;
	}

	// dynamic lights (appended after the static ones)
	{
		int ndl = rt_scene.numlights - rt_scene.numstaticlights;
		if (ndl > 0)
		{
			std::vector<GpuLight> dl (ndl);
			for (int i=0 ; i<ndl ; i++)
				convert_light (&rt_scene.lights[rt_scene.numstaticlights + i], dl[i], mx.remap);
			if (!upload_buffer_range (mx.lights, (uint64_t)rt_scene.numstaticlights * sizeof(GpuLight), dl.data (), (uint64_t)ndl * sizeof(GpuLight))) return false;
		}
	}
	// per-frame instance light lists
	if (rt_scene.lightlist_data && rt_scene.frame_lightlist_pos > rt_scene.lightlist_size)
	{
		uint64_t ofs = (uint64_t)rt_scene.lightlist_size * sizeof(int);
		uint64_t size = (uint64_t)(rt_scene.frame_lightlist_pos - rt_scene.lightlist_size) * sizeof(int);
		if (!upload_buffer_range (mx.lightlists, ofs, rt_scene.lightlist_data + rt_scene.lightlist_size, size)) return false;
	}
	// Bindings change with scene instance order, animation and PT/RT switching.
	// Include point-light fallbacks so switching away from PT restores them.
	int flameEnd = 0;
	for (int i=0 ; i<rt_scene.numstaticlights ; i++)
		if (rt_scene.lights[i].flame) flameEnd = i + 1;
	if (flameEnd > 0)
	{
		std::vector<GpuLight> fl (flameEnd);
		for (int i=0 ; i<flameEnd ; i++)
			convert_light (&rt_scene.lights[i], fl[i], mx.remap);
		if (!upload_buffer_range (mx.lights, 0, fl.data (), (uint64_t)flameEnd * sizeof(GpuLight))) return false;
	}

	return true;
}

extern "C" void DXR_NewMap (void)
{
	if (!mx.inited)
		return;
	@autoreleasepool
	{
		cmd_discard ();
		mx.frameOpen = false;
		wait_gpu_idle ();
		fg_reset ();			// frame generation starts over with the new map
		release_scene ();
		mtl_log ("new map: %i meshes, %i materials", rt_scene.nummeshes, rt_scene.nummats);
	}
}

// ---------------------------------------------------------------------------
// frame
// ---------------------------------------------------------------------------
static void fill_constants (FrameConstants &c, int rw, int rh)
{
	const rt_camera_t *cam = &rt_scene.cam, *prev = &rt_scene.prevcam;
	memset (&c, 0, sizeof(c));
	c.cam_org = { cam->org[0], cam->org[1], cam->org[2], 0 };
	c.cam_forward = { cam->forward[0], cam->forward[1], cam->forward[2], cam->tanx };
	c.cam_right = { cam->right[0], cam->right[1], cam->right[2], cam->tany };
	c.cam_up = { cam->up[0], cam->up[1], cam->up[2], 0 };
	c.prev_org = { prev->org[0], prev->org[1], prev->org[2], 0 };
	c.prev_forward = { prev->forward[0], prev->forward[1], prev->forward[2], prev->tanx };
	c.prev_right = { prev->right[0], prev->right[1], prev->right[2], prev->tany };
	c.prev_up = { prev->up[0], prev->up[1], prev->up[2], 0 };
	c.res = { (uint)rw, (uint)rh, (uint)cam->vx, (uint)cam->vy };
	c.res2 = { (uint)cam->vw, (uint)cam->vh, (uint)vid.width, (uint)vid.height };
	int spp = (int)rt_spp.value; if (spp < 1) spp = 1; if (spp > 16) spp = 16;
	c.frame = { (uint)mx.frameCounter, (uint)spp, (uint)rt_bounces.value, rt_pathtrace.value > 0 ? 1u : 0u };
	c.counts = { (uint)rt_scene.numlights, (uint)rt_scene.numstaticlights, (uint)rt_scene.dlight_list, (uint)rt_maxlights.value };
	c.scales = { rt_lightscale.value, rt_emissive.value, rt_sun.value, rt_skylight.value };
	c.scales2 = { rt_sky.value, rt_lightmap_indirect.value, rt_exposure.value > 0 ? rt_exposure.value : 1.0f, rt_falloff.value };
	const rt_sun_t *sun = &rt_scene.sun;
	c.sun_dir = { sun->dir[0], sun->dir[1], sun->dir[2], sun->present ? 1.0f : 0.0f };
	float sk = sun->intensity / 128.0f;
	c.sun_color = { sun->color[0] * sk, sun->color[1] * sk, sun->color[2] * sk, sun->deviance };
	float k2 = sun->sky_intensity / 128.0f, k3 = sun->ground_intensity / 128.0f;
	c.sky_color = { sun->sky_color[0] * k2, sun->sky_color[1] * k2, sun->sky_color[2] * k2, rt_scene.sky.has_box ? 1.0f : 0.0f };
	c.ground_color = { sun->ground_color[0] * k3, sun->ground_color[1] * k3, sun->ground_color[2] * k3, rt_scene.sky.has_classic ? 1.0f : 0.0f };
	c.fog = { rt_scene.fog[0], rt_scene.fog[1], rt_scene.fog[2], rt_scene.fog[3] };
	c.ambient = { rt_scene.ambient[0], rt_scene.ambient[1], rt_scene.ambient[2], rt_texfilter.value };
	c.flags = { rt_softshadows.value > 0 ? 1u : 0u, (uint)rt_shadowlights.value, (uint)rt_tonemap.value, (uint)rt_debug.value };
	int pathtrace = rt_pathtrace.value > 0;
	int temporal = rt_accumulate.value > 0 && (pathtrace || rt_softshadows.value > 0);
	int spatial = rt_denoise.value > 0 && (pathtrace || rt_softshadows.value > 0);
	c.misc = { (uint)(cl.time * 1000.0), (uint)(temporal && mx.historyValid), (uint)spatial, (uint)(pathtrace ? 32 : 12) };
	c.misc2 = { rt_reflections.value > 0 ? 1u : 0u, rt_viewmodel.value > 0 ? 1u : 0u, (cl.worldmodel && cl.worldmodel->lightdata) ? 1u : 0u, (uint)rt_scene.nummats };
	c.misc3 = { mx.haveLightdataRgb ? 1u : 0u, 0, 0, 0 };
	c.sky_avg = { rt_scene.sky.avg[0], rt_scene.sky.avg[1], rt_scene.sky.avg[2], 0 };
	c.warp = { rt_scene.warp ? 1.0f : 0.0f, 3.0f * cam->vh / 200.0f, rt_scene.warp_phase, 0 };
	c.blend_scale = { rt_scene.blend_scale[0], rt_scene.blend_scale[1], rt_scene.blend_scale[2], 0 };
	c.blend_add = { rt_scene.blend_add[0], rt_scene.blend_add[1], rt_scene.blend_add[2], 0 };
	c.view = { GVIEW_GBUFFER, 0, (uint)rw, (uint)rh };
	c.proj = { cam->znear > 0 ? cam->znear : 4.0f, PROJ_ZFAR, 0, 0 };
	for (int i=0 ; i<64 ; i++)
	{
		float v = rt_scene.lightstyle[i];
		((float *)&c.lightstyles[i/4])[i&3] = v;
	}
}

// binds a copy of the constants for the kernels recorded next (buffer 0)
static bool bind_constants (const FrameConstants &fc)
{
	Upload u;
	if (!upload_data (&fc, sizeof(fc), u))
		return false;
	[compute () setBuffer:u.buf offset:u.offset atIndex:0];
	return true;
}

// one thread per pixel of a w x h image
static void dispatch (id<MTLComputePipelineState> pso, int w, int h)
{
	NSUInteger tw = pso.threadExecutionWidth, th = pso.maxTotalThreadsPerThreadgroup / tw;
	if (th < 1) th = 1;
	// the tracer's threads take paths of very different lengths: small groups of 8 x 8
	// pixels (what the Direct3D backend's compute variant uses) were 4 % faster here than
	// the largest a group can be
	if (pso == mx.tracePso)
		tw = th = 8;
	[compute () setComputePipelineState:pso];
	[compute () dispatchThreads:MTLSizeMake (w, h, 1) threadsPerThreadgroup:MTLSizeMake (tw, th, 1)];
}

static void set_buffer (const Upload &u, int index)
{
	if (u.buf)
		[compute () setBuffer:u.buf offset:u.offset atIndex:index];
}

// Starts the frame of the current slot: waits until the GPU finished the frame
// that used the slot before, then recycles what that frame retired.  Returns
// false when the device is gone.
static bool begin_frame (void)
{
	FrameRes &f = mx.frames[mx.frameIndex];
	mx.slotWaitMs = 0;
	if (f.last)
	{
		// (the CPU waits for the GPU's frame before last: "GPU wait" of the statistics, not
		// the scene's time, as in the Direct3D 12 and Vulkan backends)
		if (f.last.status < MTLCommandBufferStatusCompleted)
		{
			double tw = Sys_FloatTime ();
			[f.last waitUntilCompleted];
			mx.slotWaitMs = (Sys_FloatTime () - tw) * 1000.0;
		}
		f.last = nil;
	}
	if (mtl_device_lost)
		return false;
	f.garbage.clear ();
	f.uploadPos = 0;
	mx.dynScratchUsed = 0;		// (the frame that used dynScratch[frameIndex] last has finished)
	mx.palette = Upload ();
	mx.instances = Upload ();
	mx.rasterColor = Upload ();
	mx.rasterZ = Upload ();
	mx.motionTable = Upload ();
	mx.motionEntries = 0;
	mx.motionTableFrame = false;
	cmd_begin (STAGE_TRACE);

	// the base palette as linear RGB: the 2D layer of the composite and the classic sky
	float4 pal[256];
	for (int i=0 ; i<256 ; i++)
	{
		pal[i].x = rt_scene.palette_linear[i][0];
		pal[i].y = rt_scene.palette_linear[i][1];
		pal[i].z = rt_scene.palette_linear[i][2];
		pal[i].w = 1;
	}
	return upload_data (pal, sizeof(pal), mx.palette);
}

// the frame is over: what was committed last stands for it, and the next slot is up
static void end_frame (void)
{
	cmd_commit ();
	mx.frames[mx.frameIndex].last = mx.lastCmd;
	mx.frameCounter++;
	mx.frameIndex = (mx.frameIndex + 1) % FRAMES_IN_FLIGHT;
	mx.frameOpen = false;
	mx.rasterFrame = false;
	mx.drawnFrame = false;
	if (mx.gpuErrors.load () > 8 && !mtl_device_lost)
	{
		mtl_log ("the GPU keeps failing command buffers: giving up on the tracer (use rt_mode 1)");
		mx.canTrace = false;
		mx.gpuErrors.store (0);
	}
}

// Console output can re-enter the screen update while the backend is in the
// middle of a frame (Con_Printf redraws the console as long as no map is up);
// the nested update is skipped.
static bool mtl_busy = false;
struct BusyScope
{
	BusyScope () { mtl_busy = true; }
	~BusyScope () { mtl_busy = false; }
};

// A frame whose uploads or acceleration structure builds failed must not reach
// the GPU: it would trace against structures that were never built.  It is
// dropped together with the scene state, which the next frame builds again;
// when that keeps failing the backend gives up and the CPU tracer takes over.
static void abort_frame (const char *why)
{
	cmd_discard ();
	mx.frameOpen = false;
	mx.rasterFrame = false;
	mx.drawnFrame = false;
	wait_gpu_idle ();
	release_scene ();
	mx.failedFrames++;
	mtl_log ("frame dropped: %s failed (%i in a row)", why, mx.failedFrames);
	if (mx.failedFrames >= 3 && mx.drawing && mx.canDraw)
	{
		mtl_log ("giving up on the rasterizer (use rt_mode 0)");
		mx.canDraw = false;
	}
	else if (mx.failedFrames >= 3 && !mx.drawing && mx.canTrace)
	{
		mtl_log ("giving up on the tracer (use rt_mode 1)");
		mx.canTrace = false;
	}
}

// ---------------------------------------------------------------------------
// the motion table: how every entity moved between the previous frame and this
// one (GpuFgMotion by object id), for the motion vectors and the generated
// pictures.  Remembers this frame's transforms for the next.
// ---------------------------------------------------------------------------
static struct MotionState
{
	struct Xf { float m[3][4]; float inv[3][4]; int frame; };
	std::vector<Xf>		xf;				// the entities' transforms in the previous frame, by entity number
} motion;

static void mat_mul (const float a[3][4], const float b[3][4], float4 *rows)
{
	// rows of a * b (b is applied first)
	for (int r=0 ; r<3 ; r++)
	{
		float v[4];
		for (int c=0 ; c<4 ; c++)
			v[c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + (c == 3 ? a[r][3] : 0.0f);
		rows[r] = { v[0], v[1], v[2], v[3] };
	}
}

// Called once for a traced frame.  wanted: someone reads the table this frame.
static void make_motion_table (bool wanted)
{
	int		frame = rt_scene.framecount, maxEnt = 0;

	if (mx.motionTableFrame)
		return;
	mx.motionTableFrame = true;
	mx.motionEntries = 0;
	for (int i=0 ; i<rt_scene.numinsts ; i++)
	{
		int e = rt_scene.insts[i].entity;
		if (e >= 1 && e + 1 < GFG_MAX_OBJECTS && e > maxEnt)
			maxEnt = e;
	}
	if (maxEnt == 0)
		return;
	if (motion.xf.size () < (size_t)maxEnt + 1)
	{
		MotionState::Xf none = {};
		none.frame = -1;
		motion.xf.resize ((size_t)maxEnt + 1, none);
	}
	std::vector<GpuFgMotion> table;
	if (wanted)
	{
		GpuFgMotion same = {};
		same.ba0 = same.ab0 = { 1, 0, 0, 0 };
		same.ba1 = same.ab1 = { 0, 1, 0, 0 };
		same.ba2 = same.ab2 = { 0, 0, 1, 0 };
		table.assign ((size_t)maxEnt + 2, same);
	}
	std::vector<char> done ((size_t)maxEnt + 1, 0);
	bool any = false;
	for (int i=0 ; i<rt_scene.numinsts ; i++)
	{
		const rt_instance_t *in = &rt_scene.insts[i];
		int e = in->entity;
		if (e < 1 || e > maxEnt || done[e])
			continue;
		done[e] = 1;
		MotionState::Xf &p = motion.xf[e];
		if (wanted && p.frame == frame - 1 && memcmp (p.m, in->xform, sizeof(p.m)) != 0)
		{
			// an entity that jumped (a teleport, an entity number used anew) did not move there
			float d0 = in->xform[0][3] - p.m[0][3], d1 = in->xform[1][3] - p.m[1][3], d2 = in->xform[2][3] - p.m[2][3];
			if (d0 * d0 + d1 * d1 + d2 * d2 < 256.0f * 256.0f)
			{
				GpuFgMotion &m = table[(size_t)e + 1];
				mat_mul (p.m, in->inv, &m.ba0);
				mat_mul (in->xform, p.inv, &m.ab0);
				any = true;
			}
		}
		memcpy (p.m, in->xform, sizeof(p.m));
		memcpy (p.inv, in->inv, sizeof(p.inv));
		p.frame = frame;
	}
	if (!any)
		return;
	if (upload_data (table.data (), table.size () * sizeof(GpuFgMotion), mx.motionTable))
		mx.motionEntries = (unsigned)table.size ();
}

// records the motion vectors of the open frame into mx.motion (render sized)
static bool record_motion_vectors (const FrameConstants &base)
{
	int rw = (int)base.res.x, rh = (int)base.res.y;
	if (!mx.motionPso)
		return false;
	if (!mx.motion.tex || (int)mx.motion.w != rw || (int)mx.motion.h != rh)
	{
		retire (mx.motion.tex);
		if (!create_target (mx.motion, rw, rh, MTLPixelFormatRG16Float))
			return false;
	}
	FrameConstants c = base;
	c.fg.y = mx.rasterFrame ? 1u : 0u;
	c.misc3.y = mx.motionEntries;
	if (!bind_constants (c))
		return false;
	id<MTLComputeCommandEncoder> enc = compute ();
	// (a kernel argument that is not read still has to be bound)
	Upload table = mx.motionTable.buf ? mx.motionTable : mx.palette;
	Upload z = mx.rasterZ.buf ? mx.rasterZ : mx.palette;
	set_buffer (z, 1);
	set_buffer (table, 2);
	bool traced = !mx.rasterFrame;
	[enc setTexture:traced ? mx.normalDepth.tex : mx.dummyF.tex atIndex:0];
	[enc setTexture:traced ? mx.wpos.tex : mx.dummyF.tex atIndex:1];
	[enc setTexture:traced ? mx.objid.tex : mx.dummyU.tex atIndex:2];
	[enc setTexture:mx.motion.tex atIndex:3];
	dispatch (mx.motionPso, rw, rh);
	return true;
}

// ---------------------------------------------------------------------------
// upscaler: MetalFX (rt_fsr)
//
// What AMD's FSR is to the Direct3D backend.  The temporal scaler of MetalFX
// takes the lit color of the view at render resolution with a depth buffer and
// motion vectors and returns it at viewport resolution, in place of the
// composite's bilinear filter; with rt_dxr_scale 1 it is an anti-aliasing pass.
// ---------------------------------------------------------------------------
static struct UpscalerState
{
	id<MTLFXTemporalScaler> scaler = nil;
	GpuTexture			color, depth, out;
	int					rw = 0, rh = 0, ow = 0, oh = 0;
	bool				hdr = false;
	bool				reset = true;			// the next frame starts a new history
	bool				failed = false;			// creation failed: off until rt_fsr is switched off and on again
} up;

static void upscaler_release (void)
{
	up.scaler = nil;
	up.color = up.depth = up.out = GpuTexture ();
	up.rw = up.rh = up.ow = up.oh = 0;
	up.reset = true;
}

// Makes sure the scaler and its textures exist for a render size and an output
// size.  A change of either recreates them, which waits for the GPU.
static bool upscaler_ensure (int rw, int rh, int ow, int oh, bool hdr)
{
	if (up.failed || !mx.upscalePrepPso || !mx.motionPso)
		return false;
	if (up.scaler && up.rw == rw && up.rh == rh && up.ow == ow && up.oh == oh && up.hdr == hdr)
		return true;

	wait_gpu_idle ();
	upscaler_release ();
	if (![MTLFXTemporalScalerDescriptor supportsDevice:mx.device])
	{
		mtl_log ("MetalFX: this GPU has no temporal upscaler, rt_fsr has no effect");
		up.failed = true;
		return false;
	}
	MTLFXTemporalScalerDescriptor *d = [[MTLFXTemporalScalerDescriptor alloc] init];
	d.inputWidth = rw;
	d.inputHeight = rh;
	d.outputWidth = ow;
	d.outputHeight = oh;
	d.colorTextureFormat = MTLPixelFormatRGBA16Float;
	d.depthTextureFormat = MTLPixelFormatR32Float;
	d.motionTextureFormat = MTLPixelFormatRG16Float;
	d.outputTextureFormat = MTLPixelFormatRGBA16Float;
	d.autoExposureEnabled = hdr;
	d.inputContentPropertiesEnabled = NO;
	up.scaler = [d newTemporalScalerWithDevice:mx.device];
	if (!up.scaler
		|| !create_target (up.color, rw, rh, MTLPixelFormatRGBA16Float)
		|| !create_target (up.depth, rw, rh, MTLPixelFormatR32Float)
		|| !create_texture (up.out, ow, oh, MTLPixelFormatRGBA16Float, up.scaler ? (up.scaler.outputTextureUsage | MTLTextureUsageShaderRead) : MTLTextureUsageShaderRead))
	{
		mtl_log ("MetalFX: the temporal upscaler could not be made for %ix%i -> %ix%i, rt_fsr is off", rw, rh, ow, oh);
		upscaler_release ();
		up.failed = true;
		return false;
	}
	up.scaler.motionVectorScaleX = 1.0f;		// motion vectors are in render pixels
	up.scaler.motionVectorScaleY = 1.0f;
	up.scaler.depthReversed = NO;
	up.scaler.jitterOffsetX = 0;				// the view is not jittered
	up.scaler.jitterOffsetY = 0;
	up.rw = rw; up.rh = rh; up.ow = ow; up.oh = oh;
	up.hdr = hdr;
	up.reset = true;
	mtl_log ("MetalFX: temporal upscaler, %ix%i -> %ix%i%s", rw, rh, ow, oh, hdr ? ", HDR input" : "");
	return true;
}

// Records the upscaler into the open frame: its color and depth (upscale_prep), the
// motion vectors, then the scaler from the render size to the output size.
static bool upscaler_record (const FrameConstants &base)
{
	int rw = (int)base.res.x, rh = (int)base.res.y;
	FrameConstants c = base;
	c.fg.y = mx.rasterFrame ? 1u : 0u;
	if (!record_motion_vectors (base) || !bind_constants (c))
		return false;
	id<MTLComputeCommandEncoder> enc = compute ();
	bool traced = !mx.rasterFrame;
	set_buffer (mx.palette, 1);
	set_buffer (mx.rasterColor.buf ? mx.rasterColor : mx.palette, 2);
	set_buffer (mx.rasterZ.buf ? mx.rasterZ : mx.palette, 3);
	[enc setTexture:traced ? mx.color.tex : mx.dummyF.tex atIndex:0];
	[enc setTexture:traced ? mx.albedo.tex : mx.dummyF.tex atIndex:1];
	[enc setTexture:traced ? mx.emissive.tex : mx.dummyF.tex atIndex:2];
	[enc setTexture:traced ? mx.normalDepth.tex : mx.dummyF.tex atIndex:3];
	[enc setTexture:up.color.tex atIndex:4];
	[enc setTexture:up.depth.tex atIndex:5];
	dispatch (mx.upscalePrepPso, rw, rh);
	end_encoder ();

	up.scaler.colorTexture = up.color.tex;
	up.scaler.depthTexture = up.depth.tex;
	up.scaler.motionTexture = mx.motion.tex;
	up.scaler.outputTexture = up.out.tex;
	up.scaler.reset = up.reset;
	[up.scaler encodeToCommandBuffer:mx.cmd];
	up.reset = false;
	return true;
}

// ---------------------------------------------------------------------------
// neural rendering: the 3D view through the daemon (rt_nr)
//
// NVIDIA's DLSS 5 neural rendering network needs a GPU runtime of its own: the
// vendor's runs on RTX cards.  On a Mac the open port MLX-DLSS runs it on the
// Apple GPU through MLX and Metal kernels, and rtquake-nr (a program kept outside
// this repository) is a daemon that holds it.  With rt_nr 1 this backend is its
// client (mac/nr_protocol.h):
//
//   * the 3D view alone, tone mapped, without the 2D layer, the underwater warp
//     and the palette shift, is made at the size rt_nr_scale says (view_picture)
//     and copied into a shared memory object, with motion vectors;
//   * a request on the Unix domain socket says where they lie; the game waits
//     for the reply (the frame rate is the network's);
//   * what the network changed about its picture is added to the view at full
//     size, and that picture goes under the 2D layer (the composite's picture
//     mode), with the warp and the palette shift after it.
//
// So the network never sees the status bar, the console or the statistics.
// Without a daemon the view is shown as rendered and the socket is tried again
// every two seconds; with rt_nr_autostart the game starts the daemon it finds
// next to its executable.
// ---------------------------------------------------------------------------
static struct NrState
{
	int					sock = -1;
	bool				hello = false;			// the daemon knows the shared memory
	uint32_t			caps = 0;				// what the daemon has loaded (NRQ_CAP_*)
	uint32_t			blocks = 0;
	double				retryAt = 0;			// no answer: the daemon is tried again after this time
	double				demoWait = 0;			// a timed demo waits for a daemon that is starting until this time (0: it has not waited)
	bool				answering = false;		// the last frame came back
	bool				said = false;			// why there is no answer was printed for this outage
	int					frames = 0;				// frames that came back
	int					generated = 0;			// pictures the frame generation network made
	double				ms = 0;					// round trip of the last one
	float				netMs = 0;				// the network alone, by the daemon's clock
	bool				reset = true;			// the next picture starts a new history
	bool				fgReset = true;			// the next picture has no previous one to generate between
	int					lastFrame = -1;			// rt_scene.framecount of the last frame that went through
	// the shared memory
	char				shmName[40] = "";
	bool				shmNamed = false;		// the object still has its name (it loses it once the daemon has mapped it)
	void				*shmBase = nullptr;
	size_t				shmSize = 0;
	id<MTLBuffer>		shmBuf = nil;			// the same memory as a Metal buffer
	int					shmSerial = 0;
	// the daemon this game started
	pid_t				child = 0;
	double				childStarted = 0;
	int					earlyExits = 0;			// it ended by itself soon after it was started, so many times in a row
	double				spawnAfter = 0;			// ... and is not started again before this time
	bool				pathSaid = false;		// the socket path is too long for a Unix domain socket, and the console said so
	// the pictures on the GPU
	GpuTexture			in, out;				// what the network is given and what it answered (B8G8R8A8)
} nr;

static const char *nr_socket_path (void)
{
	const char *name = getenv ("NR_LAYER_SOCKET");
	return (name && *name) ? name : NRQ_SOCKET;
}

static void nr_disconnect (void)
{
	if (nr.sock >= 0)
		close (nr.sock);
	nr.sock = -1;
	nr.hello = false;
	nr.caps = 0;
	nr.reset = true;
	nr.fgReset = true;
}

static bool nr_send (const void *data, size_t count)
{
	const byte *p = (const byte *)data;
	while (count > 0)
	{
		ssize_t n = send (nr.sock, p, count, 0);
		if (n <= 0)
		{
			if (n < 0 && errno == EINTR)
				continue;
			return false;
		}
		p += n;
		count -= n;
	}
	return true;
}

// a read that gives up after a time: a daemon that hangs must not hang the game with it
static bool nr_recv (void *data, size_t count, int timeout_ms)
{
	byte *p = (byte *)data;
	double deadline = Sys_FloatTime () + timeout_ms / 1000.0;
	while (count > 0)
	{
		struct pollfd pfd = { nr.sock, POLLIN, 0 };
		int left = (int)((deadline - Sys_FloatTime ()) * 1000.0);
		if (left <= 0)
			return false;
		int r = poll (&pfd, 1, left);
		if (r < 0 && errno == EINTR)
			continue;
		if (r <= 0)
			return false;
		ssize_t n = recv (nr.sock, p, count, 0);
		if (n <= 0)
		{
			if (n < 0 && errno == EINTR)
				continue;
			return false;
		}
		p += n;
		count -= n;
	}
	return true;
}

// one request and its reply
static bool nr_exchange (const nrq_request_t &req, const void *extra, size_t extraBytes, nrq_reply_t &reply, int timeout_ms)
{
	if (!nr_send (&req, sizeof(req)) || (extraBytes && !nr_send (extra, extraBytes)) || !nr_recv (&reply, sizeof(reply), timeout_ms))
		return false;
	return reply.magic == NRQ_MAGIC;
}

// The daemon this game started has ended (waitpid said so).  One that ends by itself
// soon after it was started (no network to load, a socket it cannot listen on, a crash
// while it loads) is started again later and later, not every time the game looks for
// it: on 2026-11-16 a socket path too long for the daemon made the game start 520 of
// them in four minutes, each of which loaded 300 MB of weights and ended.  One that
// served for a while (or was killed) is started again at once, as before.
static void nr_child_gone (void)
{
	double	now = Sys_FloatTime (), lived = now - nr.childStarted;

	nr.child = 0;
	if (lived < 15.0)
	{
		double	delay;
		nr.earlyExits++;
		delay = 2.0 * (double)(1 << (nr.earlyExits < 5 ? nr.earlyExits : 5));		// 4, 8, 16, 32, 64 s
		nr.spawnAfter = now + delay;
		mtl_log ("NR: the daemon ended within %.1f s of its start (nr_daemon.log says why); it is started again in %.0f s", lived, delay);
	}
	else
		nr.earlyExits = 0;
}

// Starts the daemon that lies next to the game's executable; its output goes to
// nr_daemon.log in the base directory.
static void nr_spawn (void)
{
	char	exe[1024], path[1100], log[1100], pid[32];
	uint32_t size = sizeof(exe);

	if (nr.child > 0)
	{
		int status;
		if (waitpid (nr.child, &status, WNOHANG) == 0)
			return;				// still running (it loads its networks)
		nr_child_gone ();
	}
	if (Sys_FloatTime () < nr.spawnAfter)
		return;
	if (_NSGetExecutablePath (exe, &size) != 0)
		return;
	char *slash = strrchr (exe, '/');
	if (!slash)
		return;
	*slash = 0;
	snprintf (path, sizeof(path), "%s/rtquake-nr", exe);
	if (access (path, X_OK) != 0)
	{
		if (!nr.said)
			mtl_log ("NR: no daemon is listening on %s and there is no %s to start", nr_socket_path (), path);
		return;
	}
	snprintf (log, sizeof(log), "%s/nr_daemon.log", host_parms.basedir);
	snprintf (pid, sizeof(pid), "%i", (int)getpid ());

	posix_spawn_file_actions_t fa;
	posix_spawn_file_actions_init (&fa);
	posix_spawn_file_actions_addopen (&fa, 0, "/dev/null", O_RDONLY, 0);
	posix_spawn_file_actions_addopen (&fa, 1, log, O_WRONLY | O_CREAT | O_TRUNC, 0644);
	posix_spawn_file_actions_adddup2 (&fa, 1, 2);
	char *argv[] = { path, (char *)"--socket", (char *)nr_socket_path (), (char *)"--parent", pid, nullptr };
	pid_t child = 0;
	if (posix_spawn (&child, path, &fa, nullptr, argv, environ) == 0)
	{
		nr.child = child;
		nr.childStarted = Sys_FloatTime ();
		mtl_log ("NR: started the daemon %s (its log: %s)", path, log);
	}
	else
		mtl_log ("NR: %s could not be started", path);
	posix_spawn_file_actions_destroy (&fa);
}

// the daemon this game started is still running (it loads its networks, or serves)
static bool nr_child_running (void)
{
	if (nr.child <= 0)
		return false;
	int status;
	if (waitpid (nr.child, &status, WNOHANG) == 0)
		return true;
	nr_child_gone ();
	return false;
}

static bool nr_connect (void)
{
	if (nr.sock >= 0)
		return true;
	struct sockaddr_un addr;
	const char *path = nr_socket_path ();
	if (strlen (path) >= sizeof(addr.sun_path))
	{
		// (a Unix domain socket's path has 103 characters at most; the daemon cannot listen
		// on a longer one, and one cut short would be another socket)
		if (!nr.pathSaid)
			mtl_log ("NR: the socket path %s (NR_LAYER_SOCKET) is longer than the %i characters a Unix domain socket can have: no daemon can be reached there",
				path, (int)sizeof(addr.sun_path) - 1);
		nr.pathSaid = true;
		return false;
	}
	int fd = socket (AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0)
		return false;
	memset (&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	strncpy (addr.sun_path, path, sizeof(addr.sun_path) - 1);
	if (connect (fd, (struct sockaddr *)&addr, sizeof(addr)) != 0)
	{
		close (fd);
		if (rt_nr_autostart.value > 0)
			nr_spawn ();
		return false;
	}
	int on = 1;
	setsockopt (fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
	nr.sock = fd;
	nr.hello = false;
	return true;
}

// The shared memory object: at least `size` bytes, mapped here and wrapped as a
// Metal buffer, so that the GPU copies pictures into and out of it.  The object
// has a name only until the daemon has mapped it (nr_hello): after that the
// memory lives as long as someone maps it and nothing is left behind, whatever
// becomes of the two processes.  A daemon that comes anew gets a new object.
static bool nr_shm_ensure (size_t size)
{
	size = (size_t)align_up (size, 1 << 20);
	if (nr.shmBase && nr.shmSize >= size && (nr.hello || nr.shmNamed))
		return true;
	if (nr.shmBase && nr.shmSize > size)
		size = nr.shmSize;
	wait_gpu_idle ();				// nothing in flight copies into the old memory
	nr.shmBuf = nil;
	nr.hello = false;
	if (nr.shmBase)
	{
		munmap (nr.shmBase, nr.shmSize);
		if (nr.shmNamed)
			shm_unlink (nr.shmName);
		nr.shmNamed = false;
		nr.shmBase = nullptr;
		nr.shmSize = 0;
	}
	snprintf (nr.shmName, sizeof(nr.shmName), "/rtqnr.%i.%i", (int)getpid (), nr.shmSerial++);
	shm_unlink (nr.shmName);
	int fd = shm_open (nr.shmName, O_CREAT | O_EXCL | O_RDWR, 0600);
	if (fd < 0)
		return false;
	void *base = MAP_FAILED;
	if (ftruncate (fd, (off_t)size) == 0)
		base = mmap (nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close (fd);
	if (base == MAP_FAILED)
	{
		shm_unlink (nr.shmName);
		return false;
	}
	nr.shmBase = base;
	nr.shmSize = size;
	nr.shmNamed = true;
	nr.shmBuf = [mx.device newBufferWithBytesNoCopy:base length:size options:MTLResourceStorageModeShared deallocator:nil];
	nr.hello = false;
	if (!nr.shmBuf)
	{
		munmap (base, size);
		shm_unlink (nr.shmName);
		nr.shmNamed = false;
		nr.shmBase = nullptr;
		nr.shmSize = 0;
		return false;
	}
	return true;
}

// the daemon is told about the shared memory (once per connection and per object)
static bool nr_hello (const char **why)
{
	if (nr.hello)
		return true;
	nrq_request_t req;
	nrq_reply_t reply;
	memset (&req, 0, sizeof(req));
	req.magic = NRQ_MAGIC;
	req.kind = NRQ_HELLO;
	req.a[0] = NRQ_VERSION;
	req.a[1] = (uint32_t)nr.shmSize;
	req.a[2] = (uint32_t)strlen (nr.shmName);
	if (!nr_exchange (req, nr.shmName, strlen (nr.shmName), reply, 10000))
	{
		*why = "the daemon did not answer";
		nr_disconnect ();
		return false;
	}
	if (reply.status != NRQ_OK)
	{
		*why = reply.status == NRQ_ERR_PROTOCOL ? "the daemon speaks another version of the protocol" : "the daemon could not map the shared memory";
		nr_disconnect ();
		return false;
	}
	nr.caps = reply.b[0];
	nr.blocks = reply.b[1];
	nr.hello = true;
	nr.reset = true;
	nr.fgReset = true;
	// the daemon has the memory: it needs its name no longer
	shm_unlink (nr.shmName);
	nr.shmNamed = false;
	return true;
}

// a daemon is there and holds the network for `cap`
static bool nr_ready (uint32_t cap, size_t shmBytes, const char **why)
{
	if (!nr_connect ())
	{
		*why = (nr.child > 0) ? "the daemon is starting" : "no daemon is listening on the socket";
		return false;
	}
	if (!nr_shm_ensure (shmBytes))
	{
		*why = "the shared memory could not be made";
		return false;
	}
	if (!nr_hello (why))
		return false;
	if (!(nr.caps & cap))
	{
		*why = cap == NRQ_CAP_NR ? "the daemon has no neural rendering network"
			: "the daemon has no frame generation network";
		return false;
	}
	return true;
}

static void nr_summary (void)
{
	if (nr.frames > 0 || nr.generated > 0)
		mtl_log ("NR: %i frames went through the neural rendering network, %i pictures came from the frame generation network", nr.frames, nr.generated);
	nr.frames = 0;
	nr.generated = 0;
}

static void nr_shutdown (void)
{
	nr_disconnect ();
	nr.shmBuf = nil;
	if (nr.shmBase)
	{
		munmap (nr.shmBase, nr.shmSize);
		if (nr.shmNamed)
			shm_unlink (nr.shmName);
		nr.shmNamed = false;
		nr.shmBase = nullptr;
		nr.shmSize = 0;
	}
	if (nr.child > 0)
	{
		// The daemon is asked to end and given two seconds for it.  One that has not gone by
		// then (it is in the middle of something that does not let it get to the request) is
		// ended: the game does not wait at its exit, its window still up, for a process that
		// may never go.
		int status;
		kill (nr.child, SIGTERM);
		double until = Sys_FloatTime () + 2.0;
		pid_t gone = 0;
		while ((gone = waitpid (nr.child, &status, WNOHANG)) == 0 && Sys_FloatTime () < until)
			usleep (5000);
		if (gone == 0)
		{
			kill (nr.child, SIGKILL);
			waitpid (nr.child, &status, 0);
		}
		nr.child = 0;
	}
	nr.in = nr.out = GpuTexture ();
}

// the regions of the shared memory for a frame: the network's picture and its
// answer (nw x nh), the motion vectors (mw x mh), and for the frame generation
// network a picture of the view and up to three generated ones (vw x vh)
struct NrLayout
{
	size_t	in, motion, out, fgIn, fgOut, total;
};

static NrLayout nr_layout (int nw, int nh, int mw, int mh, int vw, int vh)
{
	NrLayout l;
	size_t pos = 0;
	auto take = [&](size_t bytes) { size_t at = pos; pos = (size_t)align_up (pos + bytes, 4096); return at; };
	l.in = take ((size_t)nw * nh * 4);
	l.motion = take ((size_t)mw * mh * 4);
	l.out = take ((size_t)nw * nh * 4);
	l.fgIn = take ((size_t)vw * vh * 4);
	l.fgOut = take ((size_t)vw * vh * 4 * FG_MAX_GENERATED);
	l.total = pos;
	return l;
}

// ---------------------------------------------------------------------------
// frame generation (rt_fg)
//
// With rt_fg on, the display gets more images than the renderer makes frames:
// before every frame it shows generated ones, the 3D view as it was on the way
// from the previous frame to this one, and then the frame itself.  What the
// pictures are made of is the Direct3D backend's (RTQUAKE.md, "Frame
// generation"; mtl/shaders/fg.metal): a frame keeps its picture, the 3D view as
// it is displayed, and its geometry; a generated picture is put together from
// the two frames' and composited under the 2D layer like any other picture.
// With rt_fg_dlss the pictures between come from NVIDIA's frame generation
// network instead (the daemon of rt_nr), which looks at the two pictures alone.
//
// The presentation is this backend's own.  All images of a frame are finished
// at the end of the frame's work on the GPU.  They are handed to a presenter
// thread, which copies each into a drawable of the layer and presents it "after
// the one before it was on the screen for at least" its share of the frame
// time: Core Animation does the timing, to the display's refresh.  The layer
// has three drawables; the thread waits for one where the game's thread would
// otherwise have to, so the renderer goes on with the next frame meanwhile.  A
// frame waits for the images of the frame before it to be handed over, so one
// frame's images wait at most, and what is shown is not older than it has to be.
// ---------------------------------------------------------------------------
static struct FgState
{
	GpuTexture			pic[2];			// the 3D view of the last two frames as it is displayed, viewport sized
	GpuTexture			geo[2];			// their geometry (view depth, object id), render sized
	GpuTexture			mid;			// the generated picture
	GpuTexture			final[2][FG_MAX_GENERATED];	// the generated frames: such a picture under the 2D layer, window sized (two sets, as finalTex)
	int					vw = 0, vh = 0, gw = 0, gh = 0;	// sizes the textures were made for
	int					cur = 0;		// which of pic / geo belongs to the frame being made
	bool				havePrev = false;	// the other one holds the frame before it
	int					prevFrame = 0;	// rt_scene.framecount of that frame
	float4				prevWarp = {}, prevBlendScale = {}, prevBlendAdd = {};	// how that frame was presented
	bool				failed = false;	// a resource could not be made: off until rt_fg is switched off and on again

	double				interval = 0;		// time between two rendered frames, smoothed (0 = not known)
	double				recent[5] = {};		// the last of those times as they were (0 = none)
	int					recentNext = 0;
	double				lastFrame = 0;		// Sys_FloatTime of the previous rendered frame
	bool				active = false;		// frames are slow enough to put one between them
	double				idleSince = 0;		// rt_fg is on and frames have been too fast for it since then (0: they are not)
	bool				idleSaid = false;	// ... which was said in the console
	double				syncUntil = 0;		// until then the layer keeps waiting for the display's refresh
	double				lastStay = 0;		// how long the last image handed over is to stay at least, in seconds

	// The display does not always take images as fast as its refresh rate says (a ProMotion
	// panel runs slower for a while when the system decides so).  The images of a frame then
	// pile up behind the display and the next frame has to wait for them, which would make
	// frame generation cost rendered frames.  So the wait is watched: when frame after frame
	// waits long, a frame gets one generated frame less (none in the end), and after two
	// seconds one more again, with a longer pause when that attempt fails at once.
	//
	// What is watched is the time the presenter stood waiting for a drawable while the frame
	// waited for it, not the frame's whole wait: with a renderer that the GPU keeps busy the
	// frame also waits for the GPU to finish the frame before it, which is the pace of the
	// renderer and nothing the display does.  The same time is taken off the frame time that
	// the next frame's images are planned for (lastWait): a renderer that has become faster
	// than the display shows its images would otherwise stay at the display's pace for good.
	double				lastWait = 0;		// what the frame before this one waited for the display
	int					cap = FG_MAX_GENERATED;	// generated frames a frame at most, for now
	int					waitRun = 0;		// frames in a row that waited long for the images of the one before
	double				capChanged = 0;		// Sys_FloatTime of the last change of the cap
	double				capRaised = 0;		// ... of the last attempt at one more
	double				capRetry = 2.0;		// seconds to the next attempt at one more
	int					capDrops = 0;		// how often the cap had to be lowered (statistics)

	// statistics: frames presented with generated ones before them, those generated
	// frames, and frames presented without one
	int					generated = 0, images = 0, plain = 0;
	int					lastImages = 1;		// images the last frame was presented as (itself and what was generated before it)
} fg;

static void fg_reset (void)
{
	fg.~FgState ();
	new (&fg) FgState ();
}

static void fg_summary (void)
{
	if (fg.generated > 0)
		mtl_log ("frame generation: %i frames with %i generated frames before them, %i frames without one%s", fg.generated, fg.images, fg.plain,
			fg.capDrops ? va ((char *)"; %i times the display did not keep up and a frame got fewer", fg.capDrops) : "");
}

static bool fg_probing (void);

// A frame waited `waited` seconds for the display to take the images of the frame before
// it (the presenter stood waiting for a drawable that long while the frame waited for the
// presenter); `frameTime` is the time between frames and `images` what a frame is shown
// as.  Lowers or raises the cap (see FgState).
static void fg_watch_display (double waited, double frameTime, int images, double now)
{
	// One long wait is a hitch, of the display or of anything else; six frames in a row are
	// a pace.  And only a frame time that has room for its images counts: where it has not
	// (the first frames of a map, a renderer that has just become faster) the frames wait
	// for a display that does what it should, and the frame time puts that right by itself.
	if (images >= 2 && waited > frameTime * 0.15 && waited > 0.002 && frameTime >= (images - 0.2) * mx.refresh)
		fg.waitRun++;
	else
		fg.waitRun = 0;
	// an attempt at more that has held for two seconds: the display keeps up again
	if (fg.capRaised > 0 && fg.capChanged == fg.capRaised && now - fg.capRaised > 2.0)
		fg.capRetry = 2.0;
	if (fg.waitRun >= 6)
	{
		if (fg.cap > 0)
		{
			fg.cap--;
			fg.capDrops++;
			if (fg.capDrops == 1)
				mtl_log ("frame generation: the display takes the images slower than its %.0f Hz; fewer are generated while it does", 1.0 / mx.refresh);
		}
		// an attempt at more that failed at once: the next one comes later
		if (fg.capRaised > 0 && now - fg.capRaised < 2.0)
			fg.capRetry = fg.capRetry < 8.0 ? fg.capRetry * 2.0 : 16.0;
		fg.capChanged = now;
		fg.waitRun = 0;
		if (fg_probing ())
			mtl_log ("present probe: frame %i waited %.1f ms of %.1f for the display, the sixth in a row: %i generated frames at most now", mx.numPresented, waited * 1000.0, frameTime * 1000.0, fg.cap);
	}
	else if (fg.cap < FG_MAX_GENERATED && fg.waitRun == 0 && now - fg.capChanged > fg.capRetry)
	{
		fg.cap++;
		fg.capChanged = fg.capRaised = now;
		if (fg_probing ())
			mtl_log ("present probe: frame %i: %i generated frames at most again", mx.numPresented, fg.cap);
	}
}

// Makes sure the pictures and the geometry exist for a viewport and a render
// size; a change of either makes them again and starts without a previous frame.
static bool fg_ensure (int vw, int vh, int gw, int gh)
{
	if (fg.failed || !mx.fgGeoPso || !mx.fgGenPso)
		return false;
	if (fg.pic[0].tex && fg.vw == vw && fg.vh == vh && fg.gw == gw && fg.gh == gh)
		return true;

	wait_gpu_idle ();		// nothing in flight reads the old images
	bool ok = true;
	for (int i=0 ; i<2 && ok ; i++)
		ok = create_target (fg.pic[i], vw, vh, MTLPixelFormatBGRA8Unorm)
			&& create_target (fg.geo[i], gw, gh, MTLPixelFormatRG32Float);
	ok = ok && create_target (fg.mid, vw, vh, MTLPixelFormatBGRA8Unorm);
	for (int s=0 ; s<2 && ok ; s++)
		for (int i=0 ; i<FG_MAX_GENERATED && ok ; i++)
			if (!fg.final[s][i].tex)
				ok = create_target (fg.final[s][i], mx.width, mx.height, MTLPixelFormatBGRA8Unorm);
	if (!ok)
	{
		mtl_log ("frame generation: its images could not be created, rt_fg is off");
		fg.failed = true;
		return false;
	}
	fg.vw = vw; fg.vh = vh; fg.gw = gw; fg.gh = gh;
	fg.havePrev = false;
	return true;
}

// one line about frame generation for rt_info and the on-screen statistics
extern "C" void DXR_FrameGenInfo (char *buf, int size)
{
	if (!mx.inited || rt_fg.value <= 0)
		snprintf (buf, size, "off");
	else if (!mx.fgGeoPso || !mx.fgGenPso || fg.failed)
		snprintf (buf, size, "not available");
	else if (!fg.active)
	{
		// frames that come faster than every second refresh of the display need none between
		// them; slower ones are held back while the display does not take the images in time
		// (fg_watch_display)
		if (fg.interval > 0 && fg.interval < 2.1 * mx.refresh)
			snprintf (buf, size, "on, idle: %.0f frames a second rendered, it starts below %.0f (2 refresh periods a frame)",
				1.0 / fg.interval, 1.0 / (2.1 * mx.refresh));
		else if (fg.interval > 0)
			snprintf (buf, size, "on, idle: %.0f frames a second rendered, the display did not take the images in time", 1.0 / fg.interval);
		else
			snprintf (buf, size, "on, idle");
	}
	else
		snprintf (buf, size, "on%s: %.0f frames a second rendered, %.0f shown", rt_fg_dlss.value > 0 && (nr.caps & NRQ_CAP_FG) ? " (DLSS)" : "",
			1.0 / fg.interval, fg.lastImages / fg.interval);
}

// (the layer takes any number of images a frame: nothing to start again for)
extern "C" qboolean DXR_NeedsRestart (void)
{
	return false;
}

// how many images the backend has handed to the display so far
extern "C" int DXR_ImagesPresented (void)
{
	return mtl_images_presented.load ();
}

// ---------------------------------------------------------------------------
// the presenter: images of frame generation on their way to the display
// ---------------------------------------------------------------------------
struct PresentItem
{
	id<MTLTexture>		image;			// window sized
	id<MTLCommandBuffer> ready;			// ... and finished when this command buffer of the frame has run
	double				after;			// the image before it stays on the screen for at least this long (seconds)
	char				kind;			// G a generated frame, R the frame itself
};

static struct Presenter
{
	pthread_t			thread;
	bool				running = false;
	pthread_mutex_t		lock = PTHREAD_MUTEX_INITIALIZER;
	pthread_cond_t		work = PTHREAD_COND_INITIALIZER;	// items came, or the thread is to stop
	pthread_cond_t		idle = PTHREAD_COND_INITIALIZER;	// the queue is empty and nothing is being presented
	std::deque<PresentItem> queue;
	bool				busy = false;
	bool				quit = false;
	// how long the thread has stood waiting for a drawable, all in all, and since when it
	// stands there now (0: it does not): what the display, and nothing else, keeps it from
	double				blocked = 0, blockedSince = 0;
} presenter;

// seconds the presenter has waited for drawables so far
static double presenter_blocked (void)
{
	pthread_mutex_lock (&presenter.lock);
	double t = presenter.blocked + (presenter.blockedSince > 0 ? Sys_FloatTime () - presenter.blockedSince : 0);
	pthread_mutex_unlock (&presenter.lock);
	return t;
}

// rt_fg_probe, the -fgprobe switch (a diagnostic): when does an image come on the
// screen?  Core Animation says for every drawable when it was presented; when the
// probe is switched off, or the backend shuts down, the times between them are
// printed in refresh periods of the display (rt_log: each one).  The counts of the
// backend say what was handed over, this says what was shown.
static struct PresentProbe
{
	enum { MAX = 16384 };
	bool				on = false;
	std::atomic<int>	count { 0 };
	double				shown[MAX];		// when image i came on (0: it never did)
	char				kind[MAX];		// G a generated frame, R a frame, P a frame outside frame generation
	// how long the presenter waited for a drawable, and a frame for the presenter
	std::atomic<int>	drawables { 0 }, noDrawable { 0 };
	double				drawableWait = 0, drawableWaitMax = 0;
	int					drains = 0;
	double				drainWait = 0, drainWaitMax = 0, displayWait = 0, displayWaitMax = 0;
	// ... the presenter for the frame's command buffers, and for its copy
	int					copies = 0;
	double				readyWait = 0, readyWaitMax = 0, copyWait = 0, copyWaitMax = 0, copyGpu = 0;
} probe;

static void probe_start (void)
{
	probe.on = rt_fg_probe.value > 0;
	probe.count.store (0);
	probe.drawables.store (0);
	probe.noDrawable.store (0);
	probe.drawableWait = probe.drawableWaitMax = 0;
	probe.drains = 0;
	probe.drainWait = probe.drainWaitMax = probe.displayWait = probe.displayWaitMax = 0;
	probe.copies = 0;
	probe.readyWait = probe.readyWaitMax = probe.copyWait = probe.copyWaitMax = probe.copyGpu = 0;
}

static void probe_summary (void)
{
	int n = probe.count.load ();
	if (!probe.on || n < 2)
		return;
	if (n > PresentProbe::MAX) n = PresentProbe::MAX;
	// (the handlers of the last images may still be on their way)
	int never = 0, hist[8] = {0}, shownCount = 0;
	double last = 0, first = 0, sumG = 0, sumR = 0;
	int numG = 0, numR = 0;
	for (int i=0 ; i<n ; i++)
	{
		double t = probe.shown[i];
		if (t <= 0) { never++; continue; }
		if (!first) first = t;
		if (last > 0)
		{
			double periods = (t - last) / mx.refresh;
			int b = (int)(periods + 0.5);
			hist[b < 0 ? 0 : (b > 7 ? 7 : b)]++;
			// how long the image before this one stayed
			if (i > 0 && probe.kind[i-1] == 'G') { sumG += periods; numG++; }
			else if (i > 0 && probe.kind[i-1] == 'R') { sumR += periods; numR++; }
		}
		last = t;
		shownCount++;
	}
	mtl_log ("present probe: %i images handed over, %i came on the screen in %.1f s (%.1f a second), %i never did", n, shownCount, last - first,
		last > first ? (shownCount - 1) / (last - first) : 0.0, never);
	mtl_log ("present probe: an image stayed 1 refresh period %i times, 2: %i, 3: %i, 4: %i, 5: %i, 6: %i, longer: %i, less than half: %i",
		hist[1], hist[2], hist[3], hist[4], hist[5], hist[6], hist[7], hist[0]);
	if (probe.copies > 0)
		mtl_log ("present probe: the presenter waited %.2f ms on average for the frame's commands (%.1f at most), then %.2f ms for its copy (%.1f at most; %.2f ms of them on the GPU)",
			probe.readyWait * 1000.0 / probe.copies, probe.readyWaitMax * 1000.0, probe.copyWait * 1000.0 / probe.copies, probe.copyWaitMax * 1000.0,
			probe.copyGpu * 1000.0 / probe.copies);
	if (probe.drawables.load () > 0)
		mtl_log ("present probe: a drawable was waited for %.2f ms on average, %.1f ms at most (%i times none came); a frame waited %.2f ms on average for the images before it, %.1f ms at most, of that %.2f ms for the display, %.1f ms at most",
			probe.drawableWait * 1000.0 / probe.drawables.load (), probe.drawableWaitMax * 1000.0, probe.noDrawable.load (),
			probe.drains ? probe.drainWait * 1000.0 / probe.drains : 0.0, probe.drainWaitMax * 1000.0,
			probe.drains ? probe.displayWait * 1000.0 / probe.drains : 0.0, probe.displayWaitMax * 1000.0);
	if (numG || numR)
		mtl_log ("present probe: a generated frame stayed %.2f periods on average (%i), a frame after generated ones %.2f (%i)",
			numG ? sumG / numG : 0.0, numG, numR ? sumR / numR : 0.0, numR);
	if (never > 0)
	{
		// which ones never came on: runs of them, by index
		char line[400];
		int pos = 0, runs = 0;
		for (int i=0 ; i<n && pos < 340 ; i++)
		{
			if (probe.shown[i] > 0)
				continue;
			int k = i;
			while (k + 1 < n && probe.shown[k + 1] <= 0) k++;
			pos += snprintf (line + pos, sizeof(line) - pos, k > i ? "%i-%i " : "%i ", i, k);
			runs++;
			i = k;
		}
		mtl_log ("present probe: never shown (%i runs): %s", runs, line);
	}
	if (rt_log.value > 0)
	{
		for (int i=0 ; i<n && i<1200 ; i+=16)
		{
			char line[512];
			int pos = 0;
			for (int k=i ; k<i+16 && k<n ; k++)
				pos += snprintf (line + pos, sizeof(line) - pos, "%c%.1f ", probe.kind[k], probe.shown[k] > 0 ? (probe.shown[k] - first) * 1000.0 : -1.0);
			mtl_log ("probe %4i: %s", i, line);
		}
	}
}

static bool fg_probing (void)
{
	return probe.on;
}

// copies an image into a drawable and presents it; records into `cb`
static bool present_into (id<MTLCommandBuffer> cb, id<MTLTexture> image, id<CAMetalDrawable> drawable, double after, char kind)
{
	if (!drawable)
		return false;
	id<MTLTexture> target = drawable.texture;
	if (target.width != image.width || target.height != image.height || target.pixelFormat != image.pixelFormat)
		return false;
	if (probe.on)
	{
		int i = probe.count.fetch_add (1);
		if (i < PresentProbe::MAX)
		{
			probe.kind[i] = kind;
			probe.shown[i] = 0;
			[drawable addPresentedHandler:^(id<MTLDrawable> d) { probe.shown[i] = d.presentedTime; }];
		}
	}
	id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
	[enc copyFromTexture:image toTexture:target];
	[enc endEncoding];
	if (after > 0)
		[cb presentDrawable:drawable afterMinimumDuration:after];
	else
		[cb presentDrawable:drawable];
	mtl_images_presented.fetch_add (1);
	return true;
}

// ... into the layer's next drawable, which it waits for
static bool encode_present (id<MTLCommandBuffer> cb, id<MTLTexture> image, double after, char kind = 'P', bool queued = false)
{
	// (queued: the presenter's)
	double t0 = Sys_FloatTime ();
	if (queued)
	{
		pthread_mutex_lock (&presenter.lock);
		presenter.blockedSince = t0;
		pthread_mutex_unlock (&presenter.lock);
	}
	id<CAMetalDrawable> drawable = [mx.layer nextDrawable];
	if (queued)
	{
		double w = Sys_FloatTime () - t0;
		pthread_mutex_lock (&presenter.lock);
		presenter.blocked += w;
		presenter.blockedSince = 0;
		pthread_mutex_unlock (&presenter.lock);
		if (probe.on)
		{
			probe.drawables.fetch_add (1);
			probe.drawableWait += w;
			if (w > probe.drawableWaitMax) probe.drawableWaitMax = w;
			if (!drawable) probe.noDrawable.fetch_add (1);
		}
	}
	return present_into (cb, image, drawable, after, kind);
}

static void *presenter_main (void *)
{
	pthread_setname_np ("rtquake presenter");
	pthread_set_qos_class_self_np (QOS_CLASS_USER_INTERACTIVE, 0);
	for (;;)
	{
		PresentItem item;
		pthread_mutex_lock (&presenter.lock);
		while (presenter.queue.empty () && !presenter.quit)
		{
			presenter.busy = false;
			pthread_cond_broadcast (&presenter.idle);
			pthread_cond_wait (&presenter.work, &presenter.lock);
		}
		if (presenter.quit)
		{
			presenter.queue.clear ();
			presenter.busy = false;
			pthread_cond_broadcast (&presenter.idle);
			pthread_mutex_unlock (&presenter.lock);
			break;
		}
		item = presenter.queue.front ();
		presenter.queue.pop_front ();
		presenter.busy = true;
		pthread_mutex_unlock (&presenter.lock);

		// The copies into the drawables have a command queue of their own.  In the frame's
		// queue the copy of an image that had to wait for its drawable would stand behind the
		// next frame's trace, and come on the screen when that is done: with a tracer that
		// takes two refresh periods the images of a frame came out in a bunch.  Between two
		// queues nothing is in order by itself, so the thread waits: for the frame's last
		// command buffer before it copies an image, and for the copy before it says that the
		// image is handed over (the frame after the next writes the same textures again).
		@autoreleasepool
		{
			double t0 = probe.on ? Sys_FloatTime () : 0;
			if (item.ready)
				[item.ready waitUntilCompleted];
			double t1 = probe.on ? Sys_FloatTime () : 0;
			// (waits here for a drawable while three images are on their way to the screen)
			id<MTLCommandBuffer> cb = [mx.presentQueue commandBuffer];
			if (encode_present (cb, item.image, item.after, item.kind, true))
			{
				double t2 = probe.on ? Sys_FloatTime () : 0;
				[cb commit];
				[cb waitUntilCompleted];
				if (probe.on)
				{
					double t3 = Sys_FloatTime ();
					probe.copies++;
					probe.readyWait += t1 - t0;
					if (t1 - t0 > probe.readyWaitMax) probe.readyWaitMax = t1 - t0;
					probe.copyWait += t3 - t2;
					if (t3 - t2 > probe.copyWaitMax) probe.copyWaitMax = t3 - t2;
					probe.copyGpu += cb.GPUEndTime - cb.GPUStartTime;
				}
			}
		}
	}
	return nullptr;
}

static void presenter_start (void)
{
	presenter.quit = false;
	presenter.busy = false;
	presenter.running = pthread_create (&presenter.thread, nullptr, presenter_main, nullptr) == 0;
}

// the images handed over so far are on their way to the display
static void presenter_drain (void)
{
	if (!presenter.running)
		return;
	pthread_mutex_lock (&presenter.lock);
	while (!presenter.queue.empty () || presenter.busy)
		pthread_cond_wait (&presenter.idle, &presenter.lock);
	pthread_mutex_unlock (&presenter.lock);
}

static void presenter_push (id<MTLTexture> image, id<MTLCommandBuffer> ready, double after, char kind)
{
	pthread_mutex_lock (&presenter.lock);
	presenter.queue.push_back ({ image, ready, after, kind });
	presenter.busy = true;
	pthread_cond_signal (&presenter.work);
	pthread_mutex_unlock (&presenter.lock);
}

static void presenter_stop (void)
{
	if (!presenter.running)
		return;
	pthread_mutex_lock (&presenter.lock);
	presenter.quit = true;
	pthread_cond_signal (&presenter.work);
	pthread_mutex_unlock (&presenter.lock);
	pthread_join (presenter.thread, nullptr);
	presenter.running = false;
}

// ---------------------------------------------------------------------------
// the display's own pace: presentation that no frame waits for
//
// Core Animation hands a layer's drawables out no faster than the window server
// gives them back: about 300 a second here, in a window, over the whole display
// and on a display of the game's own alike, whatever the size of the image, and
// one a refresh period for a window that is not in front.  -[CAMetalLayer
// nextDrawable] waits for the next one.  A frame that asked for its drawable
// itself therefore took 3 ms however little there was to draw: the rasterizer of
// rt_mode 3, which draws a frame in well under one, stood at 300 frames a second
// with three quarters of its time spent in that wait.  The copy into a drawable
// can be held up as well (a window behind another one: until the next refresh),
// and in the frames' queue everything behind it then waits with it.
//
// So a thread of its own keeps the display's pace.  A frame is rendered whole
// into one of three window sized images and handed over as the newest one; it
// waits for nothing.  The thread asks the layer for a drawable, then takes the
// newest image there is (or the next to come), waits until the GPU has finished
// that frame, copies the image in its own queue and presents it.  A newer frame
// takes the place of one that has not been shown: the display shows the newest
// image it was given, so the frames passed over would not have been seen, and
// the last frame before the game stops rendering (a level that loads, a question
// on the screen) always is.  Three images are enough: the one the next frame
// draws is neither the one that waits to be shown nor the one being copied.
// ---------------------------------------------------------------------------
static struct DisplayFeed
{
	pthread_t			thread;
	bool				running = false;
	pthread_mutex_t		lock = PTHREAD_MUTEX_INITIALIZER;
	pthread_cond_t		wake = PTHREAD_COND_INITIALIZER;	// frames are presented this way again, an image has come, the thread is to stop
	pthread_cond_t		idle = PTHREAD_COND_INITIALIZER;	// the thread has nothing in its hands
	bool				want = false;		// frames are presented this way now
	bool				busy = false;		// the thread asks for a drawable, holds one, or copies
	bool				quit = false;
	int					pending = -1;		// which of mx.finalTex is the newest frame's image, not shown yet (-1: none)
	id<MTLCommandBuffer> pendingCmd;		// ... finished when this command buffer of the frame has run
	int					copying = -1;		// the image the thread is copying into a drawable (-1: none)
	int					noted = 0, shown = 0;	// frames handed over, and of them the ones presented
} feed;

static void *feed_main (void *)
{
	pthread_setname_np ("rtquake display");
	pthread_set_qos_class_self_np (QOS_CLASS_USER_INTERACTIVE, 0);
	pthread_mutex_lock (&feed.lock);
	while (!feed.quit)
	{
		if (!feed.want)
		{
			feed.busy = false;
			pthread_cond_broadcast (&feed.idle);
			pthread_cond_wait (&feed.wake, &feed.lock);
			continue;
		}
		feed.busy = true;
		pthread_mutex_unlock (&feed.lock);
		@autoreleasepool
		{
			// (waits for the display to give one back; nil after a second without one: a
			// window that is not on the screen)
			id<CAMetalDrawable> drawable = [mx.layer nextDrawable];
			pthread_mutex_lock (&feed.lock);
			// the newest frame goes into it: the one that is there, or the next to come
			while (drawable && feed.want && !feed.quit && feed.pending < 0)
				pthread_cond_wait (&feed.wake, &feed.lock);
			if (drawable && feed.want && !feed.quit)
			{
				const int index = feed.pending;
				id<MTLCommandBuffer> frame = feed.pendingCmd;
				feed.pending = -1;
				feed.pendingCmd = nil;
				feed.copying = index;
				pthread_mutex_unlock (&feed.lock);

				// (two queues: nothing is in order by itself, as with the presenter of frame
				// generation.  The image is the thread's until its copy has run.)
				[frame waitUntilCompleted];
				id<MTLCommandBuffer> cb = [mx.presentQueue commandBuffer];
				bool ok = present_into (cb, mx.finalTex[index].tex, drawable, 0, 'P');
				if (ok)
				{
					[cb commit];
					[cb waitUntilCompleted];
				}

				pthread_mutex_lock (&feed.lock);
				feed.copying = -1;
				if (ok)
					feed.shown++;
			}
		}
	}
	feed.busy = false;
	pthread_cond_broadcast (&feed.idle);
	pthread_mutex_unlock (&feed.lock);
	return nullptr;
}

static void feed_start (void)
{
	feed.quit = feed.want = feed.busy = false;
	feed.pending = feed.copying = -1;
	feed.pendingCmd = nil;
	feed.noted = feed.shown = 0;
	feed.running = pthread_create (&feed.thread, nullptr, feed_main, nullptr) == 0;
}

// Frames are presented another way from here on (with the display's refresh, by the
// presenter of frame generation): the thread lets go of what it holds, and the images are
// the frames' again.
static void feed_halt (void)
{
	if (!feed.running)
		return;
	pthread_mutex_lock (&feed.lock);
	if (feed.want || feed.busy)
	{
		feed.want = false;
		pthread_cond_broadcast (&feed.wake);
		while (feed.busy)
			pthread_cond_wait (&feed.idle, &feed.lock);
	}
	feed.pending = -1;
	feed.pendingCmd = nil;
	pthread_mutex_unlock (&feed.lock);
}

static void feed_stop (void)
{
	if (!feed.running)
		return;
	pthread_mutex_lock (&feed.lock);
	feed.quit = true;
	feed.want = false;
	pthread_cond_broadcast (&feed.wake);
	pthread_mutex_unlock (&feed.lock);
	pthread_join (feed.thread, nullptr);
	feed.running = false;
	feed.pending = feed.copying = -1;
	feed.pendingCmd = nil;
}

// which of mx.finalTex the next frame may draw: not the image that waits to be shown, nor
// the one that is being copied
static int feed_target (void)
{
	int index = 0;
	pthread_mutex_lock (&feed.lock);
	while (index == feed.pending || index == feed.copying)
		index++;
	pthread_mutex_unlock (&feed.lock);
	return index;
}

// Commits the frame's command buffer and hands its image (mx.finalTex[index]) over as the
// newest one.  Nothing here waits.
static void feed_present (int index)
{
	if (!feed.running)
	{
		encode_present (mx.cmd, mx.finalTex[index].tex, 0);
		cmd_commit ();
		return;
	}
	id<MTLCommandBuffer> frame = cmd_commit ();
	pthread_mutex_lock (&feed.lock);
	feed.pending = index;
	feed.pendingCmd = frame;
	feed.noted++;
	feed.want = true;
	pthread_cond_broadcast (&feed.wake);
	pthread_mutex_unlock (&feed.lock);
}

// frames that a newer one took the place of before the display took an image
static int feed_unshown (void)
{
	pthread_mutex_lock (&feed.lock);
	int count = feed.noted - feed.shown - (feed.pending >= 0 ? 1 : 0) - (feed.copying >= 0 ? 1 : 0);
	pthread_mutex_unlock (&feed.lock);
	return count > 0 ? count : 0;
}

// the layer waits for the display's refresh: vid_vsync, and while generated frames are shown
static void set_vsync (bool on)
{
	if (mx.vsync == on)
		return;
	presenter_drain ();
	mx.vsync = on;
	MacVID_SetVsync (on);
}

// ---------------------------------------------------------------------------
// the rasterizer (rt_mode 3)
//
// Records the render pass of a drawn frame: every instance of the frame, by its
// record in mx.instances, as ranges of arena triangles (see raster_vertex).  A
// mesh's triangles lie in the arena as the tracer's structures want them: the
// opaque ones, the alpha tested ones, then sky, liquids and what casts no shadow.
// The first and the last range are drawn as they are, the middle one with the
// texture's holes cut out.  Then the sprites and particles (the one mesh of
// them), which are tested against that depth but do not write it.
// ---------------------------------------------------------------------------
static bool draw_scene (const FrameConstants &fc)
{
	struct DrawArgs { uint32_t inst, triBase, flags, pad; };
	Upload cu;
	if (!upload_data (&fc, sizeof(fc), cu))
		return false;
	end_encoder ();

	MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture = mx.visibility.tex;
	pass.colorAttachments[0].loadAction = MTLLoadActionClear;
	pass.colorAttachments[0].clearColor = MTLClearColorMake (0, 0, 0, 0);		// instance 0: nothing drawn
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	// (a frame without sprites and particles has nothing for the layer images: they are not
	// part of its pass, and are neither cleared and stored nor read by the shading kernel)
	const bool layers = mx.drawLayers;
	for (int i=0 ; i<3 && layers ; i++)
	{
		pass.colorAttachments[1 + i].texture = mx.drawLayer[i].tex;
		pass.colorAttachments[1 + i].loadAction = MTLLoadActionClear;
		pass.colorAttachments[1 + i].clearColor = MTLClearColorMake (0, 0, 0, i == 1 ? 1 : 0);	// (the second one's alpha: everything gets through)
		pass.colorAttachments[1 + i].storeAction = MTLStoreActionStore;
	}
	pass.depthAttachment.texture = mx.drawZ.tex;
	pass.depthAttachment.loadAction = MTLLoadActionClear;
	pass.depthAttachment.clearDepth = 0.0;			// infinitely far
	pass.depthAttachment.storeAction = mx.flamesFrame ? MTLStoreActionStore : MTLStoreActionDontCare;	// (the flames compare with it)

	id<MTLRenderCommandEncoder> enc = [mx.cmd renderCommandEncoderWithDescriptor:pass];
	if (!enc)
		return false;
	id<MTLBuffer> args = mx.frames[mx.frameIndex].args;
	[enc setVertexBuffer:cu.buf offset:cu.offset atIndex:0];
	[enc setFragmentBuffer:cu.buf offset:cu.offset atIndex:0];
	[enc setVertexBuffer:args offset:0 atIndex:1];
	[enc setFragmentBuffer:args offset:0 atIndex:1];
	// what the functions reach through the argument buffer has to be named to Metal
	{
		id<MTLResource> scene[] = { mx.vertices.buf, mx.tris.buf, mx.meshBuf.buf, mx.instances.buf, mx.materials.buf, mx.palette.buf, mx.texTable };
		[enc useResources:scene count:sizeof(scene) / sizeof(scene[0]) usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
		if (!mx.texUse.empty ())
			[enc useResources:mx.texUse.data () count:mx.texUse.size () usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
	}

	for (int pass2=0 ; pass2<(layers ? 2 : 1) ; pass2++)
	{
		// (what is solid: a pipeline for the opaque ranges and one for the alpha tested, which
		// has the discard; the draws keep their order)
		id<MTLRenderPipelineState> solid = layers ? mx.drawPso : mx.drawOpaquePso, alpha = layers ? mx.drawAlphaPso : mx.drawAlphaOpaquePso;
		id<MTLRenderPipelineState> bound = pass2 ? mx.billboardPso : solid;
		[enc setRenderPipelineState:bound];
		[enc setDepthStencilState:pass2 ? mx.billboardDepth : mx.drawDepth];
		for (int i=0 ; i<rt_scene.numinsts ; i++)
		{
			const rt_instance_t *in = &rt_scene.insts[i];
			if (in->mesh < 0 || in->mesh >= (int)mx.meshes.size () || !rt_scene.meshes[in->mesh])
				continue;
			const GpuMeshRec &rec = mx.meshes[in->mesh];
			bool billboards = (rt_scene.meshes[in->mesh]->flags & RT_MESH_PARTICLES) != 0;
			if (!rec.valid || billboards != (pass2 == 1) || (rt_scene.meshes[in->mesh]->flags & RT_MESH_FLAME))
				continue;
			const unsigned ranges[3][3] = {
				{ rec.triOffset, rec.nOpaque, 0 },
				{ rec.triOffset + rec.nOpaque, rec.nAlpha, 1 },
				{ rec.triOffset + rec.nOpaque + rec.nAlpha, rec.nSpecial, 0 } };
			for (int r=0 ; r<3 ; r++)
			{
				if (!ranges[r][1])
					continue;
				DrawArgs a = { (uint32_t)i, ranges[r][0], ranges[r][2], 0 };
				id<MTLRenderPipelineState> want = pass2 ? mx.billboardPso : (ranges[r][2] ? alpha : solid);
				if (want != bound)
				{
					[enc setRenderPipelineState:want];
					bound = want;
				}
				[enc setVertexBytes:&a length:sizeof(a) atIndex:2];
				[enc setFragmentBytes:&a length:sizeof(a) atIndex:2];
				[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:(NSUInteger)ranges[r][1] * 3];
			}
		}
	}
	[enc endEncoding];
	return true;
}

// ---------------------------------------------------------------------------
// the flames (rt_flame): their volumes into mx.flameAcc (flame_fragment adds up the light
// along the view's rays, against the view's depth), then into the view (flame_resolve,
// with the heat haze): the emissive image, or a lean frame's lit color
// ---------------------------------------------------------------------------
static bool record_flames (const FrameConstants &fc, bool drawn, bool lean, int rw, int rh)
{
	struct FlameArgs { uint32_t inst, triBase, depthMode; float strength; float sphere[4]; };
	struct FlameResolve { uint32_t lean; float haze, time, thick; uint32_t x0, y0, x1, y1; };
	// (the part of the view the flames can cover, render_frame: drawn, resolved and copied there alone)
	const int *rect = mx.flameRect;
	if (rect[2] <= rect[0] || rect[3] <= rect[1])
		return true;

	if (!mx.flameAcc.tex || (int)mx.flameAcc.w != rw || (int)mx.flameAcc.h != rh)
	{
		retire (mx.flameAcc.tex);
		retire (mx.flameSpan.tex);
		if (!create_texture (mx.flameAcc, rw, rh, MTLPixelFormatRGBA16Float, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead)
			|| !create_texture (mx.flameSpan, rw, rh, MTLPixelFormatRGBA16Float, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead))
			return false;
	}
	Upload cu;
	if (!upload_data (&fc, sizeof(fc), cu))
		return false;
	end_encoder ();

	MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture = mx.flameAcc.tex;
	pass.colorAttachments[0].loadAction = MTLLoadActionClear;
	pass.colorAttachments[0].clearColor = MTLClearColorMake (0, 0, 0, 0);
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	pass.colorAttachments[1].texture = mx.flameSpan.tex;
	pass.colorAttachments[1].loadAction = MTLLoadActionClear;
	pass.colorAttachments[1].clearColor = MTLClearColorMake (65504.0, 0, 0, 0);
	pass.colorAttachments[1].storeAction = MTLStoreActionStore;
	id<MTLRenderCommandEncoder> enc = [mx.cmd renderCommandEncoderWithDescriptor:pass];
	if (!enc)
		return false;
	[enc setRenderPipelineState:mx.flamePso];
	[enc setCullMode:MTLCullModeNone];
	[enc setScissorRect:(MTLScissorRect){ (NSUInteger)rect[0], (NSUInteger)rect[1], (NSUInteger)(rect[2] - rect[0]), (NSUInteger)(rect[3] - rect[1]) }];
	id<MTLBuffer> args = mx.frames[mx.frameIndex].args;
	[enc setVertexBuffer:cu.buf offset:cu.offset atIndex:0];
	[enc setFragmentBuffer:cu.buf offset:cu.offset atIndex:0];
	[enc setVertexBuffer:args offset:0 atIndex:1];
	[enc setFragmentBuffer:args offset:0 atIndex:1];
	// the view's depth: the tracer's in normalDepth.w, the rasterizer's in drawZ
	[enc setFragmentTexture:drawn ? mx.dummyF.tex : mx.normalDepth.tex atIndex:0];
	[enc setFragmentTexture:drawn ? mx.drawZ.tex : mx.dummyZ.tex atIndex:1];
	{
		id<MTLResource> scene[] = { mx.vertices.buf, mx.tris.buf, mx.instances.buf };
		[enc useResources:scene count:sizeof(scene) / sizeof(scene[0]) usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
	}
	for (int i=0 ; i<rt_scene.numinsts ; i++)
	{
		const rt_instance_t *in = &rt_scene.insts[i];
		if (!(in->mask & RT_MASK_FLAME) || in->mesh < 0 || in->mesh >= (int)mx.meshes.size () || !rt_scene.meshes[in->mesh])
			continue;
		const GpuMeshRec &rec = mx.meshes[in->mesh];
		unsigned ntri = rec.nOpaque + rec.nAlpha + rec.nSpecial;
		if (!rec.valid || !ntri)
			continue;
		FlameArgs a;
		a.inst = (uint32_t)i;
		a.triBase = rec.triOffset;
		a.depthMode = drawn ? 1 : 0;
		a.strength = in->alpha;
		float dx = in->bmax[0] - in->bmin[0], dy = in->bmax[1] - in->bmin[1], dz = in->bmax[2] - in->bmin[2];
		a.sphere[0] = 0.5f * (in->bmin[0] + in->bmax[0]);
		a.sphere[1] = 0.5f * (in->bmin[1] + in->bmax[1]);
		a.sphere[2] = 0.5f * (in->bmin[2] + in->bmax[2]);
		a.sphere[3] = 0.5f * sqrtf (dx * dx + dy * dy + dz * dz) + 1.0f;
		[enc setVertexBytes:&a length:sizeof(a) atIndex:2];
		[enc setFragmentBytes:&a length:sizeof(a) atIndex:2];
		[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:(NSUInteger)ntri * 3];
	}
	[enc endEncoding];

	// into the view, through the haze (into tmp[0], copied over: neighbors are read)
	if (!bind_constants (fc))
		return false;
	FlameResolve r;
	r.lean = lean ? 1 : 0;
	r.haze = rt_flame_haze.value > 0 ? 2.5f * rt_flame_haze.value : 0.0f;
	r.time = (float)fmod (cl.time, 3600.0);
	r.thick = 14.0f;
	r.x0 = (uint32_t)rect[0];
	r.y0 = (uint32_t)rect[1];
	r.x1 = (uint32_t)rect[2];
	r.y1 = (uint32_t)rect[3];
	id<MTLComputeCommandEncoder> c = compute ();
	[c setBytes:&r length:sizeof(r) atIndex:1];
	[c setTexture:mx.color.tex atIndex:0];
	[c setTexture:lean ? mx.dummyF.tex : mx.albedo.tex atIndex:1];
	[c setTexture:lean ? mx.dummyF.tex : mx.emissive.tex atIndex:2];
	[c setTexture:mx.flameAcc.tex atIndex:3];
	[c setTexture:mx.tmp[0].tex atIndex:4];
	[c setTexture:mx.flameSpan.tex atIndex:5];
	dispatch (mx.flameResolvePso, rect[2] - rect[0], rect[3] - rect[1]);
	id<MTLBlitCommandEncoder> b = blit ();
	const MTLOrigin o = MTLOriginMake ((NSUInteger)rect[0], (NSUInteger)rect[1], 0);
	[b copyFromTexture:mx.tmp[0].tex sourceSlice:0 sourceLevel:0 sourceOrigin:o
		sourceSize:MTLSizeMake ((NSUInteger)(rect[2] - rect[0]), (NSUInteger)(rect[3] - rect[1]), 1)
		toTexture:lean ? mx.color.tex : mx.emissive.tex destinationSlice:0 destinationLevel:0 destinationOrigin:o];
	return true;
}

// ---------------------------------------------------------------------------
// A traced frame that was presented (or recorded and executed without a present) is kept:
// its history and moments become the previous frame's (histIndex), and so do its normal and
// depth and its object ids, which the next traced frame's reprojection compares with.  The
// images change roles, as the histories do; until 2026-11-17 every traced frame copied them
// (and its world positions, which nothing read) into images of the previous frame's, 72
// bytes a pixel (the Direct3D 12 and Vulkan backends stopped that on 2026-11-16).  The
// commands recorded so far keep the textures they were given.
// ---------------------------------------------------------------------------
static void traced_frame_kept (void)
{
	mx.histIndex ^= 1;
	mx.historyValid = true;
	std::swap (mx.normalDepth, mx.normalDepthPrev);
	std::swap (mx.objid, mx.objidPrev);
}

// ---------------------------------------------------------------------------
// a frame of the backend's own: traced, or drawn (the rasterizer)
// ---------------------------------------------------------------------------
static void render_frame (bool drawn)
{
	if (!mx.inited || mtl_device_lost || mtl_busy || !(drawn ? mx.canDraw : mx.canTrace))
		return;
	BusyScope busy;
	@autoreleasepool
	{
	double t0 = Sys_FloatTime ();

	// A frame that was recorded but never presented (a second view in the same
	// update) is executed without a present: its commands carry uploads and
	// acceleration structure builds that the scene bookkeeping counts as done.
	if (mx.frameOpen)
	{
		if (!mx.rasterFrame && !mx.drawnFrame)
			traced_frame_kept ();
		end_frame ();
	}
	mx.cpuFrame = mx.softFrame = false;
	mx.drawing = drawn;

	if (!begin_frame ())
		return;

	// resolution
	float dscale = rt_dxr_scale.value > 0 ? rt_dxr_scale.value : 1.0f;
	int rw = (int)(rt_scene.cam.vw * dscale), rh = (int)(rt_scene.cam.vh * dscale);
	if (rw < 32) rw = 32; if (rh < 32) rh = 32;
	if (rw > rt_scene.cam.vw) rw = rt_scene.cam.vw;
	if (rh > rt_scene.cam.vh) rh = rt_scene.cam.vh;
	rw &= ~1; rh &= ~1;
	if (rw != mx.rw || rh != mx.rh)
	{
		wait_gpu_idle ();
		if (!create_render_targets (rw, rh))
		{
			abort_frame ("render targets");
			return;
		}
	}
	if (drawn && !ensure_draw_targets (rw, rh))
	{
		abort_frame ("the rasterizer's render targets");
		return;
	}
	rt_scene.cam.w = rw;
	rt_scene.cam.h = rh;

	// upscaler (rt_fsr): the lit image goes through MetalFX from the render resolution
	// to the viewport; the tracer's image is linear radiance before exposure
	int ow = rt_scene.cam.vw, oh = rt_scene.cam.vh;
	bool useUpscaler = false;
	if (rt_fsr.value > 0)
		useUpscaler = upscaler_ensure (rw, rh, ow, oh, true);
	else
		up.failed = false;		// switching rt_fsr off and on tries again

	// scene data (materials/static buffers when the map changed), the meshes
	// referenced this frame, acceleration structures and lights.  Nothing is traced
	// unless all of it reached the command buffer.  (The rasterizer draws the same
	// arenas and needs no structure over them.)
	{
		const char *failed = nullptr;
		std::vector<int> toBuild;
		mx.flamesFrame = false;

		if (mx.uploadedMapVersion != rt_scene.map_version || mx.cpuMeshes.empty ())
		{
			if (!upload_materials ()) failed = "material upload";
			else if (!upload_static_scene ()) failed = "static scene upload";
			else mx.uploadedMapVersion = rt_scene.map_version;
		}
		else if (rt_scene.nummats != (int)mx.textures.size ())
		{
			if (!upload_materials ()) failed = "material upload";
		}
		for (int i=0 ; i<rt_scene.numinsts && !failed ; i++)
		{
			int mi = rt_scene.insts[i].mesh;
			bool nb = false;
			if (mi < 0 || !rt_scene.meshes[mi])
				continue;
			if (!build_mesh (mi, nb))
				continue;
			if (rt_scene.meshes[mi]->flags & RT_MESH_FLAME)
			{	// (no ray meets a flame's volume: no structure for it)
				mx.flamesFrame = true;
				continue;
			}
			if (nb)
				toBuild.push_back (mi);
		}
		if (!failed && !upload_arenas ()) failed = "geometry upload";
		for (size_t k=0 ; k<toBuild.size () && !failed && !drawn ; k++)
			if (!build_mesh_blas (toBuild[k], rt_scene.meshes[toBuild[k]]->dynamic != 0))
				failed = "bottom level structure build";
		if (!failed && drawn)
		{
			if (!upload_instances ()) failed = "instance upload";
			else if (!upload_lights ()) failed = "light upload";
		}
		else if (!failed)
		{
			process_compactions ();
			if (!build_tlas ()) failed = "top level structure build";
			else if (!upload_lights ()) failed = "light upload";
		}
		if (failed)
		{
			abort_frame (failed);
			return;
		}
	}
	// The flames: the part of the view they can cover (RT_FlameScreenRect), where they are
	// drawn, resolved and copied alone.  The scene has all of the map's static flames, so a
	// frame of a map with torches had the pass, at the size of the view, whether or not a torch
	// was in front of the camera (none: no pass, and the rasterizer's depth is not kept)
	if (mx.flamesFrame && !(mx.flamePso && rt_scene.flames && RT_FlameScreenRect (rw, rh, mx.flameRect)))
		mx.flamesFrame = false;

	// constants
	FrameConstants fc;
	fill_constants (fc, rw, rh);
	if (drawn)
	{
		// one sample in the middle of every pixel, and nothing for the denoiser to do
		fc.frame.y = 1;
		fc.frame.w = 0;
		fc.misc.y = fc.misc.z = 0;
		// sprites and particles are drawn into the layer images: a frame without any leaves them out
		mx.drawLayers = false;
		for (int i=0 ; i<rt_scene.numinsts && !mx.drawLayers ; i++)
		{
			int mi = rt_scene.insts[i].mesh;
			if (mi >= 0 && mi < (int)mx.meshes.size () && rt_scene.meshes[mi] && (rt_scene.meshes[mi]->flags & RT_MESH_PARTICLES) && mx.meshes[mi].valid)
				mx.drawLayers = true;
		}
		if (!mx.drawLayers)
			fc.misc3.z |= 2;
		// A lean frame: the G-buffer is what the network, the generated frames and the upscaler
		// work on.  With none of them the composite is all that reads the frame, and it gets
		// the lit color alone (see raster_shade).
		if (rt_nr.value <= 0 && rt_fg.value <= 0 && !useUpscaler)
		{
			fc.misc3.z |= 1;
			fc.view.x = GVIEW_LIT;
		}
	}
	mx.fc = fc;
	mx.haveConstants = true;

	// the scene's arguments for this frame
	{
		FrameRes &f = mx.frames[mx.frameIndex];
		SceneArgsData *a = (SceneArgsData *)f.args.contents;
		a->vertices = mx.vertices.buf.gpuAddress;
		a->tris = mx.tris.buf.gpuAddress;
		a->meshes = mx.meshBuf.buf.gpuAddress;
		a->instances = mx.instances.buf.gpuAddress + mx.instances.offset;
		a->materials = mx.materials.buf.gpuAddress;
		a->lights = mx.lights.buf.gpuAddress;
		a->lightlists = mx.lightlists.buf.gpuAddress;
		a->surfs = mx.surfs.buf.gpuAddress;
		a->lightdata = mx.lightdata.buf.gpuAddress;
		a->lightdata_rgb = mx.haveLightdataRgb ? mx.lightdataRgb.buf.gpuAddress : mx.lightdata.buf.gpuAddress;
		a->palette = mx.palette.buf.gpuAddress + mx.palette.offset;
		a->textures = mx.texTable.gpuAddress;
		a->accel = drawn ? MTLResourceID { 0 } : mx.tlas.gpuResourceID;
		for (int i=0 ; i<6 ; i++)
			a->sky[i] = mx.skyFaces[i].tex.gpuResourceID;
		a->sky_solid = mx.skySolid.tex.gpuResourceID;
		a->sky_alpha = mx.skyAlpha.tex.gpuResourceID;
	}

	// --- draw: the GPU rasterizes what is seen, one compute thread per pixel shades it ---
	if (drawn)
	{
		if (!draw_scene (fc) || !bind_constants (fc))
		{
			abort_frame ("the draw");
			return;
		}
		id<MTLComputeCommandEncoder> enc = compute ();
		[enc setBuffer:mx.frames[mx.frameIndex].args offset:0 atIndex:1];
		[enc setTexture:mx.color.tex atIndex:0];
		[enc setTexture:mx.albedo.tex atIndex:1];
		[enc setTexture:mx.emissive.tex atIndex:2];
		[enc setTexture:mx.normalDepth.tex atIndex:3];
		[enc setTexture:mx.wpos.tex atIndex:4];
		[enc setTexture:mx.objid.tex atIndex:5];
		[enc setTexture:mx.visibility.tex atIndex:6];
		for (int i=0 ; i<3 ; i++)
			[enc setTexture:mx.drawLayer[i].tex atIndex:7 + i];
		id<MTLResource> scene[] = { mx.vertices.buf, mx.tris.buf, mx.meshBuf.buf, mx.instances.buf, mx.materials.buf, mx.lights.buf,
			mx.lightlists.buf, mx.surfs.buf, mx.lightdata.buf, mx.haveLightdataRgb ? mx.lightdataRgb.buf : mx.lightdata.buf, mx.palette.buf,
			mx.texTable, mx.skyFaces[0].tex, mx.skyFaces[1].tex, mx.skyFaces[2].tex, mx.skyFaces[3].tex, mx.skyFaces[4].tex,
			mx.skyFaces[5].tex, mx.skySolid.tex, mx.skyAlpha.tex };
		[enc useResources:scene count:sizeof(scene) / sizeof(scene[0]) usage:MTLResourceUsageRead];
		if (!mx.texUse.empty ())
			[enc useResources:mx.texUse.data () count:mx.texUse.size () usage:MTLResourceUsageRead];
		dispatch (mx.shadePso, rw, rh);
	}
	// --- trace: one compute thread per pixel, all rays are intersection queries ---
	else
	{
		if (!bind_constants (fc))
		{
			abort_frame ("constants");
			return;
		}
		id<MTLComputeCommandEncoder> enc = compute ();
		[enc setBuffer:mx.frames[mx.frameIndex].args offset:0 atIndex:1];
		[enc setTexture:mx.color.tex atIndex:0];
		[enc setTexture:mx.albedo.tex atIndex:1];
		[enc setTexture:mx.emissive.tex atIndex:2];
		[enc setTexture:mx.normalDepth.tex atIndex:3];
		[enc setTexture:mx.wpos.tex atIndex:4];
		[enc setTexture:mx.objid.tex atIndex:5];
		// what the kernel reaches through the argument buffer has to be named to Metal
		id<MTLResource> scene[] = { mx.vertices.buf, mx.tris.buf, mx.meshBuf.buf, mx.instances.buf, mx.materials.buf, mx.lights.buf,
			mx.lightlists.buf, mx.surfs.buf, mx.lightdata.buf, mx.haveLightdataRgb ? mx.lightdataRgb.buf : mx.lightdata.buf, mx.palette.buf,
			mx.texTable, mx.tlas, mx.skyFaces[0].tex, mx.skyFaces[1].tex, mx.skyFaces[2].tex, mx.skyFaces[3].tex, mx.skyFaces[4].tex,
			mx.skyFaces[5].tex, mx.skySolid.tex, mx.skyAlpha.tex };
		[enc useResources:scene count:sizeof(scene) / sizeof(scene[0]) usage:MTLResourceUsageRead];
		if (!mx.blasUse.empty ())
			[enc useResources:mx.blasUse.data () count:mx.blasUse.size () usage:MTLResourceUsageRead];
		if (!mx.texUse.empty ())
			[enc useResources:mx.texUse.data () count:mx.texUse.size () usage:MTLResourceUsageRead];
		dispatch (mx.tracePso, rw, rh);
	}
	cmd_commit ();

	// --- denoise (a drawn view has no noise, and nothing is kept of it) ---
	cmd_begin (STAGE_DENOISE);
	if (!drawn)
	{
		int temporal = fc.misc.y != 0;
		int spatial = fc.misc.z != 0;
		int h = mx.histIndex;
		if (!bind_constants (fc))
		{
			abort_frame ("constants");
			return;
		}
		id<MTLComputeCommandEncoder> enc = compute ();
		// the temporal pass (with accumulation off it keeps the history consistent), which also
		// writes the a-trous input, or the result when there is no spatial filter (with neither
		// the color stays the tracer's); then the a-trous iterations, the last of which writes
		// the result (denoise.metal)
		uint32_t tpass[4] = { spatial ? 1u : (temporal ? 2u : 0u), 0, 0, 0 };
		[enc setBytes:tpass length:sizeof(tpass) atIndex:1];
		[enc setTexture:mx.color.tex atIndex:0];
		[enc setTexture:mx.normalDepth.tex atIndex:1];
		[enc setTexture:mx.wpos.tex atIndex:2];
		[enc setTexture:mx.objid.tex atIndex:3];
		[enc setTexture:mx.normalDepthPrev.tex atIndex:4];
		[enc setTexture:mx.objidPrev.tex atIndex:5];
		[enc setTexture:mx.history[h ^ 1].tex atIndex:6];
		[enc setTexture:mx.moments[h ^ 1].tex atIndex:7];
		[enc setTexture:mx.history[h].tex atIndex:8];
		[enc setTexture:mx.moments[h].tex atIndex:9];
		[enc setTexture:mx.tmp[0].tex atIndex:10];
		dispatch (mx.temporalPso, rw, rh);
		if (spatial)
		{
			int ping = 0;
			[enc setTexture:mx.normalDepth.tex atIndex:1];
			[enc setTexture:mx.objid.tex atIndex:2];
			[enc setTexture:mx.history[h].tex atIndex:4];
			[enc setTexture:mx.color.tex atIndex:5];
			for (int it=0 ; it<4 ; it++)
			{
				uint32_t pass[4] = { 1u << it, ((it == 0 && temporal) ? 1u : 0u) | (it == 3 ? 2u : 0u), 0, 0 };
				[enc setBytes:pass length:sizeof(pass) atIndex:1];
				[enc setTexture:mx.tmp[ping].tex atIndex:0];
				[enc setTexture:mx.tmp[ping ^ 1].tex atIndex:3];
				dispatch (mx.atrousPso, rw, rh);
				ping ^= 1;
			}
		}
	}

	// --- the flames (rt_flame): into the view before anything reads it ---
	if (mx.flamesFrame && mx.flamePso && rt_scene.flames)
		if (!record_flames (fc, drawn, drawn && (fc.misc3.z & 1u), rw, rh))
		{
			abort_frame ("the flames");
			return;
		}

	// --- upscaler ---
	if (useUpscaler)
	{
		make_motion_table (true);
		if (upscaler_record (fc))
		{
			mx.fc.view = { GVIEW_UPSCALED, 0, (uint)ow, (uint)oh };
		}
		else
			up.failed = true;
	}

	// (what the next traced frame reprojects with, this frame's normal, depth and object ids,
	// becomes the previous frame's when the frame is kept: traced_frame_kept)
	cmd_commit ();

	// the frame stays open: DXR_Present adds the composite after the 2D layer is drawn
	mx.frameOpen = true;
	mx.rasterFrame = false;
	mx.drawnFrame = drawn;
	// (the wait for the GPU in begin_frame is not the scene's: it is the stats' wait_ms)
	rt_scene.stats.scene_ms += (Sys_FloatTime () - t0) * 1000.0 - mx.slotWaitMs;
	rt_scene.stats.wait_ms = mx.slotWaitMs;
	rt_scene.stats.trace_ms = mx.gpuMs[STAGE_TRACE].load ();
	rt_scene.stats.denoise_ms = drawn ? 0 : mx.gpuMs[STAGE_DENOISE].load ();
	rt_scene.stats.present_ms = mx.gpuMs[STAGE_COMPOSITE].load ();
	rt_scene.stats.rays = drawn ? 0 : rw * rh * (int)(fc.frame.y);
	rt_scene.stats.isa = drawn ? "Metal rasterizer" : "Metal RT";
	rt_scene.stats.threads = 0;
	rt_scene.stats.frame_spp = (int)fc.frame.y;
	}
}

extern "C" void DXR_RenderFrame (void)
{
	render_frame (false);
}

// the view of rt_mode 3: drawn by the GPU, lit by the lightmaps
extern "C" void DXR_RenderDrawnFrame (void)
{
	render_frame (true);
}

// The view of the software rasterizer through the backend (rt_mode 0 with
// rt_fsr, rt_nr or rt_fg).  The engine hands over the palette indices and the z
// codes of the 3D viewport (RT_RasterView); they are kept in the frame's upload
// memory, where the kernels read them, and the frame is left open: DXR_Present
// composites the view under the 2D layer like a traced frame.  With rt_fsr the
// view goes through the upscaler first (as an anti-aliasing pass: it is viewport
// sized already).
extern "C" qboolean DXR_RenderRasterFrame (const byte *color, const unsigned short *zcodes, int w, int h)
{
	if (!mx.inited || mtl_device_lost || mtl_busy)
		return false;
	BusyScope busy;
	@autoreleasepool
	{
	if (mx.frameOpen)
	{
		// recorded but never presented (a second view in the same update)
		if (!mx.rasterFrame && !mx.drawnFrame)
			traced_frame_kept ();
		end_frame ();
	}
	mx.cpuFrame = mx.softFrame = false;
	if (!begin_frame ())
		return false;

	rt_scene.cam.w = w;
	rt_scene.cam.h = h;
	FrameConstants fc;
	fill_constants (fc, w, h);
	fc.view = { GVIEW_RASTER, 1, (uint)w, (uint)h };
	if (!upload_data (color, (uint64_t)w * h, mx.rasterColor) || !upload_data (zcodes, (uint64_t)w * h * 2, mx.rasterZ))
	{
		cmd_discard ();
		return false;
	}
	mx.fc = fc;
	mx.haveConstants = true;
	mx.rasterFrame = true;
	mx.frameOpen = true;
	mx.motionTableFrame = true;		// (the rasterizer's view has no object ids: the camera's motion alone)

	// the rasterizer's image is display referred, linear after the palette lookup
	if (rt_fsr.value > 0)
	{
		if (upscaler_ensure (w, h, w, h, false) && upscaler_record (fc))
			mx.fc.view = { GVIEW_UPSCALED, 1, (uint)w, (uint)h };
		else
			up.failed = true;
	}
	else
		up.failed = false;

	// times of a raster frame: upload, upscaler, composite
	rt_scene.stats.wait_ms = mx.slotWaitMs;
	rt_scene.stats.trace_ms = 0;
	rt_scene.stats.denoise_ms = mx.gpuMs[STAGE_TRACE].load ();
	rt_scene.stats.present_ms = mx.gpuMs[STAGE_COMPOSITE].load ();
	rt_scene.stats.rays = 0;
	rt_scene.stats.isa = rt_fsr.value > 0 && !up.failed ? "rasterizer + MetalFX" : "rasterizer";
	rt_scene.stats.threads = 0;
	rt_scene.stats.frame_spp = 0;
	}
	return true;
}

// this update's 3D view is the CPU tracer's image (vid_rt_image): DXR_Present shows it
// where the 8-bit buffer is see-through
extern "C" void DXR_RenderCpuFrame (void)
{
	mx.cpuFrame = true;
}

// this update's image is the software rasterizer's own, in the 8-bit buffer
extern "C" void DXR_RenderSoftFrame (void)
{
	mx.softFrame = true;
}

// ---------------------------------------------------------------------------
// presentation
// ---------------------------------------------------------------------------
// binds what the composite and the view's picture read of the 3D view
static void bind_view (id<MTLComputeCommandEncoder> enc)
{
	bool traced = mx.frameOpen && !mx.rasterFrame && mx.color.tex;
	set_buffer (mx.palette, 1);
	set_buffer (mx.rasterColor.buf ? mx.rasterColor : mx.palette, 4);
	[enc setTexture:traced ? mx.color.tex : mx.dummyF.tex atIndex:0];
	[enc setTexture:traced ? mx.albedo.tex : mx.dummyF.tex atIndex:1];
	[enc setTexture:traced ? mx.emissive.tex : mx.dummyF.tex atIndex:2];
	[enc setTexture:traced ? mx.normalDepth.tex : mx.dummyF.tex atIndex:3];
	[enc setTexture:(mx.frameOpen && mx.fc.view.x == GVIEW_UPSCALED && up.out.tex) ? up.out.tex : mx.dummyF.tex atIndex:4];
}

// records a picture of the 3D view (view_picture) of pw x ph pixels into `target`;
// withChange: the network's answer is added (nr.in and nr.out hold its picture and the answer)
static bool record_picture (const FrameConstants &base, GpuTexture &target, int pw, int ph, bool withChange)
{
	FrameConstants c = base;
	c.pic = { (uint)pw, (uint)ph, withChange ? 1u : 0u, 0 };
	if (!bind_constants (c))
		return false;
	id<MTLComputeCommandEncoder> enc = compute ();
	bind_view (enc);
	[enc setTexture:withChange ? nr.in.tex : mx.dummyF.tex atIndex:5];
	[enc setTexture:withChange ? nr.out.tex : mx.dummyF.tex atIndex:6];
	[enc setTexture:target.tex atIndex:7];
	dispatch (mx.picturePso, pw, ph);
	return true;
}

// records a composite into a window sized image; picture: the 3D view is that picture
// (viewport sized) instead of the frame's own source
static bool record_composite (const FrameConstants &c, const Upload &overlay, const Upload &curpal, id<MTLTexture> picture, GpuTexture &target)
{
	if (!bind_constants (c))
		return false;
	id<MTLComputeCommandEncoder> enc = compute ();
	bind_view (enc);
	set_buffer (curpal, 2);
	set_buffer (overlay, 3);
	[enc setTexture:picture ? picture : mx.dummyF.tex atIndex:5];
	[enc setTexture:target.tex atIndex:6];
	dispatch (mx.compositePso, mx.width, mx.height);
	return true;
}

static bool ensure_bgra (GpuTexture &t, int w, int h)
{
	if (t.tex && (int)t.w == w && (int)t.h == h)
		return true;
	retire (t.tex);
	return create_target (t, w, h, MTLPixelFormatBGRA8Unorm);
}

extern "C" void DXR_Present (void)
{
	if (!mx.inited || mtl_device_lost || mtl_busy)
		return;
	BusyScope busy;
	@autoreleasepool
	{
	// the present probe is switched while the game runs (rt_fg_probe, the Video menu): what
	// it saw is said when it goes off; the presenter has nothing in its hands meanwhile
	if ((rt_fg_probe.value > 0) != probe.on)
	{
		presenter_drain ();
		if (probe.on)
			probe_summary ();
		probe_start ();
	}
	bool view3d = mx.frameOpen;
	bool cpuView = !view3d && mx.cpuFrame && vid_rt_active && vid_rt_image && rt_scene.cam.vw > 0;
	bool softView = !view3d && mx.softFrame;
	mx.cpuFrame = mx.softFrame = false;
	if (rt_fsr.value <= 0)
		up.failed = false;		// switching rt_fsr off and on tries again
	double now = Sys_FloatTime ();
	mx.refresh = 1.0 / MacVID_RefreshRate ();
	const double refresh = mx.refresh;

	// --- frame generation (rt_fg): does a generated picture go before this frame? ---
	// The viewport and the render size are those of the frame's constants.
	int fvw = 0, fvh = 0, frw = 0, frh = 0;
	bool fgOn = false;
	double fgGap = 0;			// half the frame time to expect for the next frame
	int fgImages = 2;			// images this frame is presented as: the generated ones and itself
	if (rt_fg.value <= 0)
	{
		fg.failed = false;		// switching rt_fg off and on tries again
		fg.idleSaid = false;
		fg.idleSince = 0;
	}
	if (view3d && rt_fg.value > 0 && mx.haveConstants && mx.fc.view.x != GVIEW_LIT)
	{
		double dt = now - fg.lastFrame;
		fg.lastFrame = now;
		if (dt > 0.002 && dt < 0.5)
		{
			// (the renderer's own time: without what the frame waited for the display, see FgState)
			if (fg.lastWait > 0)
				dt = dt - fg.lastWait > 0.0005 ? dt - fg.lastWait : 0.0005;
			fg.interval = fg.interval > 0 ? fg.interval + (dt - fg.interval) * 0.25 : dt;
			fg.recent[fg.recentNext++ % 5] = dt;
		}
		else
		{
			fg.interval = 0;		// the first frame, a pause, a level load
			memset (fg.recent, 0, sizeof(fg.recent));
		}
		// The frame time to expect is the median of the last five: one frame that came
		// early or late (a hitch) does not move it, a change of pace does within three frames.
		{
			double v[5];
			int n = 0;
			for (double r : fg.recent)
				if (r > 0)
					v[n++] = r;
			for (int i=1 ; i<n ; i++)
				for (int k=i ; k>0 && v[k] < v[k-1] ; k--)
				{
					double t = v[k]; v[k] = v[k-1]; v[k-1] = t;
				}
			fgGap = (n ? v[n / 2] : fg.interval) * 0.5;
		}
		fg.lastWait = 0;
		// rt_fg_debug 8: a picture between any two frames, however fast they come (to look
		// at generated frames of a renderer that is too fast to need them)
		const bool always = ((int)rt_fg_debug.value & 8) != 0;
		if (always && fgGap < refresh)
			fgGap = refresh;
		// two refresh periods between frames leave room for a picture; some slack once it runs
		fg.active = always || fg.interval >= refresh * (fg.active ? 1.9 : 2.1);
		// As many generated frames as rt_fg allows and the frame time has refresh periods
		// for: every image stays one at least.
		int most = (int)rt_fg.value;
		most = most < 1 ? 1 : (most > FG_MAX_GENERATED ? FG_MAX_GENERATED : most);
		// (fewer while the display does not keep up, see fg_watch_display; a cap of none
		// leaves the frames as they are until the next attempt)
		if (!always && most > fg.cap)
			most = fg.cap;
		if (most < 1)
		{
			fg.active = false;
			most = 1;
			if (now - fg.capChanged > fg.capRetry)
			{
				fg.cap = 1;
				fg.capChanged = fg.capRaised = now;
			}
		}
		// (said once in the console when frames come too fast for a generated one between
		// them for two seconds: that rt_fg is on and nothing is generated is not a fault.
		// The Direct3D 12 and Vulkan backends say it since 2026-11-13.)
		if (!fg.active && fg.interval > 0 && fg.interval < refresh * 2.1)
		{
			if (!fg.idleSince)
				fg.idleSince = now;
			else if (!fg.idleSaid && now - fg.idleSince > 2.0)
			{
				mtl_log ("frame generation: idle while frames come faster than %.0f a second (%.0f now): a generated frame needs two refresh periods of this %.0f Hz display between two frames",
					1.0 / (2.1 * refresh), 1.0 / fg.interval, 1.0 / refresh);
				fg.idleSaid = true;
			}
		}
		else
			fg.idleSince = 0;
		{
			// (a frame time is a measurement: a frame keeps the images the one before it had
			// while it is within a seventh of a refresh period of having room for them, so that
			// their number does not go up and down with the noise)
			const double room = fgGap * 2.0 / refresh;
			int fit = always ? most + 1 : (int)(room + 0.05);
			if (!always && fg.lastImages > fit && (int)(room + 0.15) >= fg.lastImages)
				fit = fg.lastImages;
			fgImages = fit < 2 ? 2 : (fit > most + 1 ? most + 1 : fit);
			if (always && fgGap * 2.0 < fgImages * refresh)
				fgGap = fgImages * refresh * 0.5;
		}
		frw = (int)mx.fc.res.x; frh = (int)mx.fc.res.y;
		fvw = (int)mx.fc.res2.x; fvh = (int)mx.fc.res2.y;
		fgOn = fg.active && fvw >= 32 && fvh >= 32 && frw >= 32 && frh >= 32
			&& (int)mx.fc.res.z + fvw <= mx.width && (int)mx.fc.res.w + fvh <= mx.height
			&& fg_ensure (fvw, fvh, frw, frh);
	}
	else
	{
		fg.active = false;
		fg.interval = 0;
		fg.lastFrame = 0;
	}
	if (!fgOn)
	{
		// this update's image is presented without frame generation: the next generated
		// picture starts from a new frame
		fg.havePrev = false;
		nr.fgReset = true;
	}

	if (!view3d)
	{
		// No 3D view of the backend's in this update.  The software rasterizer's own image
		// and the CPU tracer's are frames like any other.  The rest (full screen console,
		// loading, a dropped frame) comes in bursts, every console print while a demo or a
		// map loads: at most one of those per refresh period; what a skipped update drew is
		// shown by the next one.
		if (!cpuView && !softView && now - mx.lastPresent < refresh)
		{
			mx.numOverlaySkipped++;
			return;
		}
		if (!begin_frame ())
			return;
		fill_constants (mx.fc, 32, 32);
		mx.fc.res = { 32, 32, 0, 0 };
		mx.fc.res2 = { 0, 0, (uint)vid.width, (uint)vid.height };	// empty viewport: every pixel comes from the 2D layer
		mx.fc.view = { GVIEW_NONE, 1, 32, 32 };
		mx.fc.warp = { 0, 0, 0, 0 };
		mx.fc.blend_scale = { 1, 1, 1, 0 };
		mx.fc.blend_add = { 0, 0, 0, 0 };
		mx.haveConstants = false;
	}
	cmd_begin (STAGE_COMPOSITE);

	// --- the 8-bit 2D layer (drawn by the engine after the 3D view) and the palette it
	// is shown with when the engine has shifted it itself ---
	Upload overlay, curpal;
	{
		float4 pal[256];
		for (int i=0 ; i<256 ; i++)
			pal[i] = { vid_curpal[i*3] / 255.0f, vid_curpal[i*3+1] / 255.0f, vid_curpal[i*3+2] / 255.0f, 1 };
		if (!upload_data (vid.buffer, (uint64_t)vid.width * vid.height, overlay) || !upload_data (pal, sizeof(pal), curpal))
		{
			if (view3d)
				abort_frame ("2D layer upload");
			else
				cmd_discard ();
			return;
		}
	}
	// With the display's refresh (vid_vsync, frame generation and half a second after it) the
	// frame waits for its drawable, and two images alternate.  Without, no frame waits: it
	// takes the image that neither waits to be shown nor is being copied (see DisplayFeed).
	const bool wantSync = vid_vsync.value > 0 || fgOn || now < fg.syncUntil;
	if (wantSync)
	{
		feed_halt ();
		if (mx.finalCur > 1)
			mx.finalCur = 0;
	}
	else
		mx.finalCur = feed_target ();
	GpuTexture &finalTex = mx.finalTex[mx.finalCur];
	const int set = mx.finalCur;
	FrameConstants base = mx.fc;		// this frame's
	bool ok = true;
	bool gen = false;					// generated frames go before this one
	id<MTLTexture> shot = finalTex.tex;

	if (cpuView)
	{
		// --- the CPU tracer's image: a finished picture of the viewport ---
		const rt_camera_t *cam = &rt_scene.cam;
		int vx = cam->vx, vy = cam->vy, vw = cam->vw, vh = cam->vh;
		Upload img;
		ok = vx >= 0 && vy >= 0 && vx + vw <= (int)vid.width && vy + vh <= (int)vid.height && ensure_bgra (mx.viewPic, vw, vh)
			&& upload_data (vid_rt_image, (uint64_t)vid.width * vid.height * 4, img);
		if (ok)
		{
			[blit () copyFromBuffer:img.buf sourceOffset:img.offset + ((uint64_t)vy * vid.width + vx) * 4 sourceBytesPerRow:vid.width * 4
				sourceBytesPerImage:(NSUInteger)vid.width * 4 * vh sourceSize:MTLSizeMake (vw, vh, 1)
				toTexture:mx.viewPic.tex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake (0, 0, 0)];
			FrameConstants c = base;
			c.res = { (uint)vw, (uint)vh, (uint)vx, (uint)vy };
			c.res2 = { (uint)vw, (uint)vh, (uint)vid.width, (uint)vid.height };
			c.comp = { GCOMP_PICTURE, 1, 0, 0 };
			ok = record_composite (c, overlay, curpal, mx.viewPic.tex, finalTex);
		}
	}
	else if (!view3d)
	{
		// --- the 2D layer alone, with the palette as the engine shifted it ---
		FrameConstants c = base;
		c.comp = { GCOMP_FRAME, 1, 0, 0 };
		ok = record_composite (c, overlay, curpal, nil, finalTex);
	}
	else
	{
		const int vw = (int)base.res2.x, vh = (int)base.res2.y;
		const bool wantDlssFg = fgOn && rt_fg_dlss.value > 0;

		// --- neural rendering (rt_nr): the 3D view through the daemon ---
		if (rt_nr.value <= 0)
		{
			nr.retryAt = 0;			// switching rt_nr off and on tries the daemon at once
			nr.said = false;
			nr.answering = false;
			rt_scene.stats.nr_ms = 0;
			if (!wantDlssFg && nr.sock >= 0)
				nr_disconnect ();
		}
		bool viaDaemon = rt_nr.value > 0 && now >= nr.retryAt && vw >= 32 && vh >= 32 && base.view.x != GVIEW_LIT;
		bool nrPicture = false;		// the network's change is to be added to the view
		NrLayout lay = {};
		if (viaDaemon || wantDlssFg)
		{
			// the picture the network is given: the view at rt_nr_scale, multiples of 8 pixels
			float s = rt_nr_scale.value;
			s = s < 0.25f ? 0.25f : (s > 1.0f ? 1.0f : s);
			int nw = s >= 0.999f ? vw : ((int)(vw * s + 4) & ~7), nh = s >= 0.999f ? vh : ((int)(vh * s + 4) & ~7);
			if (nw < 32) nw = 32; if (nh < 32) nh = 32;
			if (nw > vw) nw = vw; if (nh > vh) nh = vh;
			int mw = (int)base.res.x, mh = (int)base.res.y;
			lay = nr_layout (nw, nh, mw, mh, vw, vh);
			if (viaDaemon)
			{
				const char *why = "the frame could not be handed over";
				bool got = false;
				double exchange_ms = 0;
				nrq_reply_t reply;
				memset (&reply, 0, sizeof(reply));
				// A timed demo measures what was asked for: with rt_nr on, its frames go through
				// the network.  A daemon this game has just started takes a second or two to load
				// it, and a timed demo of the rasterizer is over in a fraction of that, all of it
				// shown as rendered.  The frame waits for the daemon then.  (A game that is being
				// played goes on meanwhile, as below.)
				// It waits once a demo and for twenty seconds at most: a daemon that does not come
				// up is tried again as always, and the demo goes on without it.
				if (!cls.timedemo)
					nr.demoWait = 0;
				else if (!nr_connect ())
				{
					if (nr.demoWait <= 0)
						nr.demoWait = Sys_FloatTime () + 20.0;
					// (only for a daemon that is still running: one that gave up is not started
					// again and again here)
					while (Sys_FloatTime () < nr.demoWait && nr_child_running () && !nr_connect ())
						usleep (20000);
				}
				if (nr_ready (NRQ_CAP_NR, lay.total, &why) && ensure_bgra (nr.in, nw, nh) && ensure_bgra (nr.out, nw, nh))
				{
					// the camera jumped (a teleporter, a turn too wide to have anything in common),
					// or frames were shown in between that did not go through the network
					float ox = base.cam_org.x - base.prev_org.x, oy = base.cam_org.y - base.prev_org.y, oz = base.cam_org.z - base.prev_org.z;
					float turn = base.cam_forward.x * base.prev_forward.x + base.cam_forward.y * base.prev_forward.y + base.cam_forward.z * base.prev_forward.z;
					if (ox * ox + oy * oy + oz * oz > 300.0f * 300.0f || turn < 0.3f || nr.lastFrame != rt_scene.framecount - 1)
						nr.reset = true;
					make_motion_table (true);
					bool motion = record_picture (base, nr.in, nw, nh, false) && record_motion_vectors (base);
					id<MTLBlitCommandEncoder> b = blit ();
					[b copyFromTexture:nr.in.tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake (0, 0, 0) sourceSize:MTLSizeMake (nw, nh, 1)
						toBuffer:nr.shmBuf destinationOffset:lay.in destinationBytesPerRow:nw * 4 destinationBytesPerImage:(NSUInteger)nw * nh * 4];
					if (motion)
						[b copyFromTexture:mx.motion.tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake (0, 0, 0) sourceSize:MTLSizeMake (mw, mh, 1)
							toBuffer:nr.shmBuf destinationOffset:lay.motion destinationBytesPerRow:mw * 4 destinationBytesPerImage:(NSUInteger)mw * mh * 4];
					// the GPU finishes the frame and the copies; then the daemon has its turn.  The
					// time reported is the daemon's alone (the socket both ways and the network),
					// not the wait before it for this frame's own work on the GPU
					[cmd_commit () waitUntilCompleted];
					cmd_begin (STAGE_COMPOSITE);

					nrq_request_t req;
					memset (&req, 0, sizeof(req));
					req.magic = NRQ_MAGIC;
					req.kind = NRQ_FRAME;
					req.a[0] = (nr.reset ? NRQ_F_RESET : 0) | (motion ? NRQ_F_MOTION : 0);
					req.a[1] = nw; req.a[2] = nh; req.a[3] = (uint32_t)lay.in;
					req.a[4] = mw; req.a[5] = mh; req.a[6] = (uint32_t)lay.motion;
					req.a[7] = (uint32_t)lay.out;
					float f;
					f = rt_nr_intensity.value; memcpy (&req.a[8], &f, 4);
					req.a[9] = (uint32_t)(rt_nr_profile.value < 0 ? 0 : rt_nr_profile.value);
					f = rt_nr_detail.value; memcpy (&req.a[10], &f, 4);
					f = 1.0f; memcpy (&req.a[11], &f, 4);
					double t1 = Sys_FloatTime ();
					// the first frame of a size compiles the daemon's kernels
					if (!nr_exchange (req, nullptr, 0, reply, nr.frames < 3 || nr.reset ? 60000 : 10000))
					{
						why = "the daemon did not answer the frame (nr_daemon.log says why)";
						nr_disconnect ();
					}
					else if (reply.status != NRQ_OK)
						why = reply.status == NRQ_ERR_MODEL ? "the daemon has no neural rendering model" : "the daemon could not render the frame (nr_daemon.log says why)";
					else
						got = true;
					exchange_ms = (Sys_FloatTime () - t1) * 1000.0;
				}
				if (got)
				{
					[blit () copyFromBuffer:nr.shmBuf sourceOffset:lay.out sourceBytesPerRow:nw * 4 sourceBytesPerImage:(NSUInteger)nw * nh * 4
						sourceSize:MTLSizeMake (nw, nh, 1) toTexture:nr.out.tex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake (0, 0, 0)];
					nrPicture = true;
					nr.ms = exchange_ms;
					nr.netMs = reply.ms[2];
					nr.frames++;
					nr.reset = false;
					nr.lastFrame = rt_scene.framecount;
					if (!nr.answering)
						mtl_log ("NR: the 3D view goes through the daemon on %s (%u block network), %ix%i of a %ix%i view", nr_socket_path (), nr.blocks, nw, nh, vw, vh);
					nr.answering = true;
					nr.said = false;
					rt_scene.stats.nr_ms = nr.ms;
				}
				else
				{
					if (!nr.said)
						mtl_log ("NR: %s (%s): the view is shown as rendered, the daemon is tried again", why, nr_socket_path ());
					nr.said = true;
					nr.answering = false;
					// a daemon this game just started loads its networks: look again soon
					nr.retryAt = Sys_FloatTime () + ((nr.child > 0 && Sys_FloatTime () - nr.childStarted < 20.0) ? 0.25 : 2.0);
					nr.reset = true;
					rt_scene.stats.nr_ms = 0;
				}
			}
		}

		// --- the frame's picture: the 3D view as it is displayed, viewport sized.  Needed
		// when the network changed it and when frames are generated from it. ---
		id<MTLTexture> picture = nil;
		if (ok && (nrPicture || fgOn))
		{
			GpuTexture &target = fgOn ? fg.pic[fg.cur] : (ensure_bgra (mx.viewPic, vw, vh), mx.viewPic);
			ok = target.tex && record_picture (base, target, vw, vh, nrPicture);
			picture = target.tex;
		}

		// --- frame generation: this frame's geometry, the generated pictures, and the
		// generated frames: such a picture under the 2D layer ---
		// rt_fg_debug 16: no generated frame; the frame's own image is presented twice instead
		const bool twice = ((int)rt_fg_debug.value & 16) != 0;
		if (fgOn && ok)
		{
			const int cur = fg.cur, prev = cur ^ 1;
			// a picture between two frames needs both: the frame before this one, and no cut
			// between them (a teleporter, a turn too wide to have anything in common)
			{
				float ox = base.cam_org.x - base.prev_org.x, oy = base.cam_org.y - base.prev_org.y, oz = base.cam_org.z - base.prev_org.z;
				float turn = base.cam_forward.x * base.prev_forward.x + base.cam_forward.y * base.prev_forward.y + base.cam_forward.z * base.prev_forward.z;
				bool cut = ox * ox + oy * oy + oz * oz > 300.0f * 300.0f || turn < 0.3f;
				// (and each of the two images has to get a refresh period of the display)
				gen = fg.havePrev && fg.prevFrame == rt_scene.framecount - 1 && !cut && fgGap >= refresh * 0.95 && !twice;
			}

			// --- the DLSS frame generation network: the pictures between, from the daemon ---
			int fromDaemon = 0;
			if (wantDlssFg)
			{
				const char *why = "";
				nrq_reply_t reply;
				memset (&reply, 0, sizeof(reply));
				if (nr_ready (NRQ_CAP_FG, lay.total, &why))
				{
					[blit () copyFromTexture:fg.pic[cur].tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake (0, 0, 0) sourceSize:MTLSizeMake (vw, vh, 1)
						toBuffer:nr.shmBuf destinationOffset:lay.fgIn destinationBytesPerRow:vw * 4 destinationBytesPerImage:(NSUInteger)vw * vh * 4];
					[cmd_commit () waitUntilCompleted];
					cmd_begin (STAGE_COMPOSITE);
					nrq_request_t req;
					memset (&req, 0, sizeof(req));
					req.magic = NRQ_MAGIC;
					req.kind = NRQ_GENERATE;
					req.a[0] = (nr.fgReset || !gen) ? NRQ_G_RESET : 0;
					req.a[1] = vw; req.a[2] = vh; req.a[3] = (uint32_t)lay.fgIn;
					req.a[4] = gen ? (uint32_t)(fgImages - 1) : 0;
					req.a[5] = (uint32_t)lay.fgOut;
					if (nr_exchange (req, nullptr, 0, reply, 30000) && reply.status == NRQ_OK)
					{
						fromDaemon = (int)reply.b[0];
						nr.fgReset = false;
						nr.generated += fromDaemon;
					}
					else
					{
						nr_disconnect ();
						why = "the daemon did not answer";
					}
				}
				if (gen && fromDaemon != fgImages - 1)
				{
					// no picture from the network this frame: the game's own generator makes them
					fromDaemon = 0;
					if (*why && !nr.said)
					{
						mtl_log ("frame generation: %s; the game's own generator is used", why);
						nr.said = true;
					}
				}
			}

			// the frame's geometry, and how the entities moved since the previous frame
			if (!mx.rasterFrame)
				make_motion_table (gen);
			{
				FrameConstants c = base;
				c.fg.y = mx.rasterFrame ? 1u : 0u;
				ok = bind_constants (c);
				if (ok)
				{
					id<MTLComputeCommandEncoder> enc = compute ();
					set_buffer (mx.rasterZ.buf ? mx.rasterZ : mx.palette, 1);
					[enc setTexture:mx.rasterFrame ? mx.dummyF.tex : mx.normalDepth.tex atIndex:0];
					[enc setTexture:mx.rasterFrame ? mx.dummyU.tex : mx.objid.tex atIndex:1];
					[enc setTexture:fg.geo[cur].tex atIndex:2];
					dispatch (mx.fgGeoPso, frw, frh);
				}
			}

			for (int i=1 ; i<fgImages && gen && ok ; i++)
			{
				// a generated picture: the view at t between the previous frame (0) and this one (1)
				const float t = (float)i / (float)fgImages;
				if (fromDaemon)
				{
					[blit () copyFromBuffer:nr.shmBuf sourceOffset:lay.fgOut + (size_t)(i - 1) * vw * vh * 4 sourceBytesPerRow:vw * 4
						sourceBytesPerImage:(NSUInteger)vw * vh * 4 sourceSize:MTLSizeMake (vw, vh, 1)
						toTexture:fg.mid.tex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake (0, 0, 0)];
				}
				else
				{
					FrameConstants c = base;
					c.fg = { ((int)rt_fg_debug.value & 2) ? 1u : 0u, 0, 0, 0 };
					c.fg2 = { t, 0, 0, 0 };
					c.misc3.y = mx.motionEntries;
					ok = bind_constants (c);
					if (ok)
					{
						id<MTLComputeCommandEncoder> enc = compute ();
						set_buffer (mx.motionTable.buf ? mx.motionTable : mx.palette, 1);
						[enc setTexture:fg.geo[cur].tex atIndex:0];
						[enc setTexture:fg.geo[prev].tex atIndex:1];
						[enc setTexture:fg.pic[cur].tex atIndex:2];
						[enc setTexture:fg.pic[prev].tex atIndex:3];
						[enc setTexture:fg.mid.tex atIndex:4];
						dispatch (mx.fgGenPso, fvw, fvh);
					}
				}

				// the generated frame: that picture under the 2D layer, the underwater warp and
				// the palette shift as far between the two frames' as the picture is
				// (rt_fg_debug 4: with a mark that says which generated frame of the frame it is)
				FrameConstants cg = base;
				cg.comp = { GCOMP_PICTURE, 0, ((int)rt_fg_debug.value & 4) ? (uint)i : 0u, 0 };
				if (base.warp.x > 0 && fg.prevWarp.x > 0)
					cg.warp.z = fg.prevWarp.z + t * (base.warp.z - fg.prevWarp.z);
				cg.blend_scale = { fg.prevBlendScale.x + t * (base.blend_scale.x - fg.prevBlendScale.x), fg.prevBlendScale.y + t * (base.blend_scale.y - fg.prevBlendScale.y), fg.prevBlendScale.z + t * (base.blend_scale.z - fg.prevBlendScale.z), 0 };
				cg.blend_add = { fg.prevBlendAdd.x + t * (base.blend_add.x - fg.prevBlendAdd.x), fg.prevBlendAdd.y + t * (base.blend_add.y - fg.prevBlendAdd.y), fg.prevBlendAdd.z + t * (base.blend_add.z - fg.prevBlendAdd.z), 0 };
				ok = ok && record_composite (cg, overlay, curpal, fg.mid.tex, fg.final[set][i - 1]);
			}
			gen = gen && ok;

			fg.prevWarp = base.warp;
			fg.prevBlendScale = base.blend_scale;
			fg.prevBlendAdd = base.blend_add;
			fg.prevFrame = rt_scene.framecount;
			fg.havePrev = ok;
			fg.cur = prev;
		}

		// --- the frame's own image: its picture, or the view as it was rendered, under the 2D layer ---
		if (ok)
		{
			FrameConstants c = base;
			c.comp = { picture ? (uint)GCOMP_PICTURE : (uint)GCOMP_FRAME, 0, 0, 0 };
			ok = record_composite (c, overlay, curpal, picture, finalTex);
		}
		// the screenshot takes the frame's own image, with rt_fg_debug 1 a generated one
		// (the first; + 32: the second, + 64: the third)
		if (gen && ((int)rt_fg_debug.value & 1))
		{
			int shotIndex = ((int)rt_fg_debug.value >> 5) & 3;
			if (shotIndex > fgImages - 2)
				shotIndex = fgImages - 2;
			shot = fg.final[set][shotIndex].tex;
		}
	}

	if (!ok)
	{
		if (view3d)
			abort_frame ("the composite");
		else
			cmd_discard ();
		return;
	}

	// --- presentation ---
	if (fgOn)
	{
		// the images go to the presenter one after the other; Core Animation is told how long
		// each one stays at least before the next takes its place
		const bool twice = ((int)rt_fg_debug.value & 16) != 0;
		id<MTLCommandBuffer> ready = cmd_commit ();
		{
			double w0 = Sys_FloatTime (), b0 = presenter_blocked ();
			presenter_drain ();			// the frame before this one has handed its images over
			// ... and of that wait this much was for the display to take them
			double forDisplay = presenter_blocked () - b0;
			if (probe.on)
			{
				double w = Sys_FloatTime () - w0;
				probe.drains++;
				probe.drainWait += w;
				if (w > probe.drainWaitMax) probe.drainWaitMax = w;
				probe.displayWait += forDisplay;
				if (forDisplay > probe.displayWaitMax) probe.displayWaitMax = forDisplay;
			}
			// (rt_fg_debug 8 generates for a renderer that is faster than the display: it waits by design)
			if (!((int)rt_fg_debug.value & 8))
			{
				fg.lastWait = forDisplay;
				fg_watch_display (forDisplay, fgGap * 2.0, fg.lastImages, now);
			}
		}
		set_vsync (true);
		const double periods = fgGap * 2.0 / refresh;		// the frame time
		const double slack = refresh * 0.25;					// (a quarter of a period short: the refresh after it is the one meant)
		if (gen)
		{
			// every generated frame stays its share of the frame time, in refresh periods of
			// the display, then the frame's own image comes on
			int before = 0;
			double after = fg.lastStay;
			for (int i=1 ; i<fgImages ; i++)
			{
				int stay = (int)(i * periods / fgImages + 0.5) - before;
				stay = stay < 1 ? 1 : (stay > 4 ? 4 : stay);
				before += stay;
				presenter_push (fg.final[set][i - 1].tex, ready, after, 'G');
				after = stay * refresh - slack;
			}
			presenter_push (finalTex.tex, ready, after, 'R');
			fg.lastStay = refresh - slack;
			fg.generated++;
			fg.images += fgImages - 1;
			fg.lastImages = fgImages;
		}
		else
		{
			// no picture to put before this frame (the first one, a cut): the frame alone
			presenter_push (finalTex.tex, ready, fg.lastStay, 'P');
			fg.lastStay = refresh - slack;
			if (twice && fgGap >= refresh)
			{
				// (rt_fg_debug 16) ... in two halves
				int stay = (int)(fgGap / refresh + 0.5);
				stay = stay < 1 ? 1 : (stay > 4 ? 4 : stay);
				presenter_push (finalTex.tex, ready, stay * refresh - slack, 'P');
			}
			fg.plain++;
			fg.lastImages = 1;
		}
		// what is presented outside this path in the next half second keeps the display's pace
		fg.syncUntil = Sys_FloatTime () + 0.5;
		mx.numPresented++;
	}
	else
	{
		presenter_drain ();				// images of frame generation still on their way go first
		set_vsync (wantSync);
		fg.lastStay = 0;
		end_encoder ();
		if (wantSync)
		{
			// with the display's refresh: the frame waits for its drawable
			encode_present (mx.cmd, finalTex.tex, 0);
			cmd_commit ();
		}
		else
			feed_present (mx.finalCur);		// as fast as frames come: no frame waits
		if (view3d || cpuView || softView) mx.numPresented++;
		else mx.numOverlayOnly++;
		mx.lastPresent = Sys_FloatTime ();
	}
	mx.shot = shot;
	mx.finalCur = mx.finalCur == 0 ? 1 : 0;

	if (view3d)
	{
		if (mx.rasterFrame || mx.drawnFrame)
			mx.historyValid = false;	// nothing was traced: the denoiser's history is stale once the tracer comes back
		else
			traced_frame_kept ();
		mx.failedFrames = 0;
	}
	end_frame ();
	}
}

// the image the last update presented, as 0x00RRGGBB
extern "C" qboolean DXR_ReadbackPresent (unsigned *dst)
{
	if (!mx.inited || !mx.readback)
		return false;
	if (mx.frameOpen)
		DXR_Present ();
	@autoreleasepool
	{
		if (!mx.shot)
			return false;
		presenter_drain ();
		id<MTLCommandBuffer> cb = [mx.queue commandBuffer];
		id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
		[enc copyFromTexture:mx.shot sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake (0, 0, 0) sourceSize:MTLSizeMake (mx.width, mx.height, 1)
			toBuffer:mx.readback destinationOffset:0 destinationBytesPerRow:mx.width * 4 destinationBytesPerImage:(NSUInteger)mx.width * mx.height * 4];
		[enc endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		if (cb.error)
			return false;
		// B8G8R8A8 in memory is 0xAARRGGBB as a word
		const unsigned *src = (const unsigned *)mx.readback.contents;
		for (int i=0 ; i<mx.width * mx.height ; i++)
			dst[i] = 0xff000000u | (src[i] & 0x00ffffffu);
	}
	return true;
}
