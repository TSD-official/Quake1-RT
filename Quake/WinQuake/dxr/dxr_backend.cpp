/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// dxr_backend.cpp -- DirectX Raytracing (DXR 1.1) renderer
//
// Consumes the same scene representation as the CPU tracer (rt_scene):
//  * every mesh becomes a bottom level acceleration structure; triangles are
//    partitioned into opaque / alpha tested / "special" (sky, liquids and other
//    non shadow casting surfaces) ranges.  Opaque ranges are flagged opaque so
//    the hardware never invokes any-hit shaders for them, the special range
//    lives in its own BLAS instance with a mask bit so that shadow and bounce
//    rays can skip or include it without shader work.
//  * static meshes (world, brush models) are compacted; alias animation frames
//    are built once and cached; the particle/sprite mesh is rebuilt per frame
//    with PREFER_FAST_BUILD.
//  * a top level acceleration structure is rebuilt every frame.
//  * all resources are bindless (SM 6.6 ResourceDescriptorHeap); the root
//    signature only carries the frame constants and the TLAS.
//  * shadow rays are inline ray queries, closest hits go through a minimal
//    hit group; the whole path runs in the ray generation shader.
//  * SVGF style denoising and the final composite with the engine's 8-bit 2D
//    layer run as compute passes; the result is copied to a flip model swap chain.

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <vector>
#include <string>
#include <memory>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdarg>
#include <setjmp.h>

// The Windows executable has two GPU backends, this one and Vulkan's (rt/rt_gpu.c
// hands the engine's DXR_ calls to the one that runs): the DXR_ functions of this
// file are D3D_Init, D3D_Present, ...
#define RT_GPU_NAME(x)	D3D_##x
extern "C" {
#include "../rt/rt_gpu.h"
#include "../rt/rt_local.h"
extern cvar_t vid_vsync;
extern cvar_t vid_tearing;
extern cvar_t rt_dxr_inline;
extern cvar_t rt_fg;
extern cvar_t rt_fg_debug;
extern cvar_t rt_log;		// (rt_main.c) -rtlog sets it; the Video menu switches it
extern cvar_t rt_fg_probe;	// (rt_main.c) -fgprobe sets it; the Video menu switches it
extern cvar_t rt_fg_dlss;	// (rt_main.c) frame generation by NVIDIA's network (the Mac's daemon)
extern cvar_t rt_nr_scale;	// (rt_main.c) the size of the picture the network is given, as a fraction of the view
extern cvar_t rt_nr_intensity;	// (rt_main.c) rt_nr_profile, rt_nr_detail: the network's settings (NVIDIA's runtime takes them as parameters)
extern cvar_t rt_nr_profile;
extern cvar_t rt_nr_detail;
int R_LightPoint (vec3_t p);	// (r_light.c) the light under an entity, for the rasterizer
}
#include "shaders/rt_shared.hlsli"

#include "pathtrace_lib.h"
#include "pathtrace_cs.h"
#include "denoise_cs.h"
#include "composite_cs.h"
#include "fsr_prep_cs.h"
#include "fg_cs.h"
#include "picture_cs.h"
#include "raster_vs.h"
#include "raster_ps.h"
#include "raster_alpha_ps.h"
#include "billboard_ps.h"
#include "raster_shade_cs.h"
#include "raster_final_cs.h"
#include "flame_vs.h"
#include "flame_ps.h"
#include "flame_resolve_cs.h"

// AMD FidelityFX upscaler (FSR) through the FFX API.  Only the headers are
// compiled in; the SDK's DLLs are loaded at run time (see fsr_load).
#include "rtquake_nvngx.h"		// the interface of rtquake_nvngx.dll, an optional library (rt_nr on an RTX card)
#include "ffx/api/include/ffx_api.h"
#include "ffx/api/include/dx12/ffx_api_dx12.h"
#include "ffx/upscalers/include/ffx_upscale.h"

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------
template <typename T> struct Com
{
	T *p = nullptr;
	Com() {}
	Com(const Com &) = delete;
	Com &operator= (const Com &) = delete;
	Com(Com &&o) noexcept : p(o.p) { o.p = nullptr; }
	// (operator& is overloaded below: the address of o has to be taken another way)
	Com &operator= (Com &&o) noexcept { if (this != std::addressof (o)) { reset(); p = o.p; o.p = nullptr; } return *this; }
	~Com() { reset(); }
	void reset() { if (p) { p->Release(); p = nullptr; } }
	T **operator& () { reset(); return &p; }
	T *operator-> () const { return p; }
	operator T* () const { return p; }
	T *get() const { return p; }
	T *detach() { T *t = p; p = nullptr; return t; }
};

static void dxr_log (const char *fmt, ...)
{
	char	buf[1024];
	va_list	ap;
	va_start (ap, fmt);
	vsnprintf (buf, sizeof(buf), fmt, ap);
	va_end (ap);
	Con_Printf ("DXR: %s\n", buf);
}

#define DXR_CHECK(expr) do { HRESULT hr__ = (expr); if (FAILED(hr__)) { dxr_log("%s failed (0x%08x) at line %d", #expr, (unsigned)hr__, __LINE__); return false; } } while (0)

static UINT64 align_up (UINT64 v, UINT64 a) { return (v + a - 1) & ~(a - 1); }

static bool dxr_device_lost = false;
static void dxr_check_device (const char *where);
static void dxr_dump_messages (void);
static bool wait_gpu_idle (void);
static bool dxr_wait (HANDLE h, DWORD ms);
static void fg_note (void);
static void ngx_read_time (UINT slot);

// ---------------------------------------------------------------------------
// state
// ---------------------------------------------------------------------------
static const UINT	FRAMES_IN_FLIGHT = 2;
// Back buffers.  Frame generation hands the display two images a frame: one is on the
// screen, one waits for its refresh, one waits for the GPU and one is the buffer the next
// image goes into.  With three buffers Present had to wait for the display to give one
// back, one or two refresh periods every few frames; the fifth is slack.  With more than
// one generated frame (rt_fg 2 and 3) up to four images of a frame and two of the frame
// before it wait at a time: eight buffers (see create_swapchain).
static const UINT	SWAP_BUFFERS = 5;
static const UINT	SWAP_BUFFERS_MANY = 8;
static const UINT	HEAP_SIZE = 16384;
static const UINT	AUX_LISTS = 8;			// small command lists outside the frame slots (copies into back buffers)
static const int	FG_MAX_GENERATED = 3;	// generated frames between two rendered ones at most (rt_fg)

// descriptor heap layout
enum
{
	SLOT_VERTICES = 0, SLOT_TRIS, SLOT_MESHES, SLOT_INSTANCES, SLOT_MATERIALS, SLOT_LIGHTS, SLOT_LIGHTLISTS,
	SLOT_SURFS, SLOT_LIGHTDATA, SLOT_LIGHTDATA_RGB, SLOT_SKY0, SLOT_SKY5 = SLOT_SKY0 + 5,
	SLOT_SKY_SOLID, SLOT_SKY_ALPHA, SLOT_PALETTE, SLOT_OVERLAY,
	SLOT_COLOR, SLOT_ALBEDO, SLOT_EMISSIVE, SLOT_NORMALDEPTH0, SLOT_WPOS, SLOT_OBJID0,
	SLOT_HISTORY0, SLOT_HISTORY1, SLOT_MOMENTS0, SLOT_MOMENTS1, SLOT_TMP0, SLOT_TMP1,
	SLOT_NORMALDEPTH1, SLOT_OBJID1, SLOT_FINAL,		// (the geometry's second images, see create_render_targets)
	SLOT_FSR_COLOR, SLOT_FSR_DEPTH, SLOT_FSR_MOTION, SLOT_FSR_OUT,	// upscaler inputs and output (rt_fsr)
	SLOT_RASTER_COLOR, SLOT_RASTER_DEPTH,	// view of the software rasterizer (DXR_RenderRasterFrame)
	SLOT_NR,				// the 3D view as it came back from the DLSS-NR daemon (rt_nr)
	// frame generation (rt_fg): the pictures of the last two frames, their geometry and
	// the generated picture, each as a shader resource and as an unordered access view;
	// the generated frame; the motion table
	SLOT_FG_PIC0, SLOT_FG_PIC1, SLOT_FG_PIC0_UAV, SLOT_FG_PIC1_UAV,
	SLOT_FG_GEO0, SLOT_FG_GEO1, SLOT_FG_GEO0_UAV, SLOT_FG_GEO1_UAV,
	SLOT_FG_MID, SLOT_FG_MID_UAV, SLOT_FG_FINAL, SLOT_FG_FINAL_LAST = SLOT_FG_FINAL + FG_MAX_GENERATED - 1, SLOT_FG_MOTION,
	// neural rendering at rt_nr_scale (picture.hlsl): the picture the network is given and its
	// motion, and the view with what the network changed (SLOT_NR holds the answer)
	SLOT_NR_IN, SLOT_NR_IN_UAV, SLOT_NR_MOTION_UAV, SLOT_NRPIC, SLOT_NRPIC_UAV,
	// the rasterizer (rt_mode 3): what is seen at every pixel, and the three images the
	// sprites and particles are added up in (raster.hlsl), for the shading kernel
	SLOT_VISIBILITY, SLOT_LAYER0, SLOT_LAYER1, SLOT_LAYER2,
	// the flames (rt_flame): the sums of their volumes and the stretch of the ray through fire
	// (flame.hlsl), for flame_resolve
	SLOT_FLAME_ACC, SLOT_FLAME_SPAN,
	// the rasterizer's depth buffer for flame_ps, and its tiles of 8x8 pixels with billboards
	SLOT_DRAWZ, SLOT_TILES,
	SLOT_TEXTURES			// material textures start here
};

struct GpuBuffer
{
	Com<ID3D12Resource>	res;
	UINT64				size = 0;
	D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
	ID3D12Resource		*srvOf = nullptr;		// resource the shader visible descriptor of this buffer was written for
};

struct GpuTexture
{
	Com<ID3D12Resource>	res;
	UINT				w = 0, h = 0;
	DXGI_FORMAT			fmt = DXGI_FORMAT_UNKNOWN;
	D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
	ID3D12Resource		*srvOf = nullptr;
};

struct GpuMeshRec
{
	int					cpu_mesh = -1;
	int					version = -1;
	UINT				vertOffset = 0, numVerts = 0, vertCapacity = 0;
	UINT				triOffset = 0, nOpaque = 0, nAlpha = 0, nSpecial = 0, triCapacity = 0;
	UINT				idxOffset = 0;			// index arena offset (uint32 units)
	Com<ID3D12Resource>	blas, blasSpecial;
	Com<ID3D12Resource>	blasPending;			// uncompacted build result waiting for compaction
	// dynamic meshes (particles/sprites) are rebuilt every frame into one of
	// FRAMES_IN_FLIGHT buffers per part, so no acceleration structure is
	// allocated or freed per frame; [0] = opaque/alpha part, [1] = special part
	Com<ID3D12Resource>	dynBlas[2][FRAMES_IN_FLIGHT];
	bool				dynHas[2] = { false, false };	// parts built in the current ring slot
	UINT				dynCur = 0;				// ring slot the current structures live in
	UINT64				compactedSize = 0;
	bool				compactRequested = false;
	bool				compacted = false;
	int					compactFrame = -1;
	bool				dynamic = false;
	bool				valid = false;
};

struct FrameRes
{
	Com<ID3D12CommandAllocator>	alloc;
	UINT64						fence = 0;
	GpuBuffer					upload;			// ring for per-frame data
	UINT64						uploadPos = 0;
	void *                      uploadMapped = nullptr;	// persistent until this upload resource is retired
	std::vector<ID3D12Resource *> garbage;		// released when the frame fence passes
};

// pending BLAS compactions: the compacted size is read back after the build
// completed, then the structure is copied into a right-sized buffer
struct PendingCompaction
{
	int					mesh = -1;
	bool				special = false;
	Com<ID3D12Resource>	postbuf;
	Com<ID3D12Resource>	readback;
	int					frame = 0;
};
static std::vector<PendingCompaction *> pendingCompactions;

static struct DxrState
{
	bool				inited = false;
	HWND				hwnd = nullptr;
	int					width = 0, height = 0;
	int					rw = 0, rh = 0;			// render resolution
	Com<IDXGIFactory4>	factory;
	Com<IDXGIAdapter1>	adapter;
	Com<ID3D12Device5>	device;
	Com<ID3D12CommandQueue> queue;
	Com<IDXGISwapChain3> swapchain;
	Com<ID3D12Resource>	backbuffers[SWAP_BUFFERS_MANY];
	UINT				numBuffers = SWAP_BUFFERS;
	bool				waitable = false;			// the swap chain has a frame latency waitable object (rt_fg 2 and 3: its Present never waits)
	bool				manyImages = false;			// what rt_fg asked for when the swap chain was made
	HANDLE				latency = nullptr;			// that object
	Com<ID3D12GraphicsCommandList4> cmd;
	Com<ID3D12Fence>	fence;
	HANDLE				fenceEvent = nullptr;
	UINT64				fenceValue = 0;
	FrameRes			frames[FRAMES_IN_FLIGHT];
	UINT				frameIndex = 0;
	double				slotWaitMs = 0;		// begin_frame waited this long for the GPU (rt_scene.stats.wait_ms)
	Com<ID3D12DescriptorHeap> heap;
	UINT				heapInc = 0;
	Com<ID3D12RootSignature> rootsig;
	Com<ID3D12StateObject> rtpso;
	Com<ID3D12StateObjectProperties> rtpsoProps;
	Com<ID3D12RootSignature> csRootsig;
	Com<ID3D12PipelineState> denoisePso, compositePso;
	Com<ID3D12PipelineState> fsrPrepPso;		// color / depth / motion vectors for the upscaler
	Com<ID3D12PipelineState> fgPso;				// frame generation (rt_fg); null: not available
	Com<ID3D12PipelineState> picturePso;		// a picture of the view at any size (rt_nr_scale), with the network's change
	Com<ID3D12PipelineState> inlinePso;			// path tracer as a compute shader (inline ray queries)
	// the rasterizer (rt_mode 3): the graphics pipelines that draw what is seen and the
	// sprites, the kernel that shades it; their render targets at the render resolution,
	// with the render target and depth views of those (heaps of their own, not shader visible)
	Com<ID3D12PipelineState> drawPso, drawAlphaPso, billboardPso, shadePso;
	Com<ID3D12PipelineState> finalPso;				// the lean frame in one pass: shaded, the flames added, composited (RT_RASTER_FINAL)
	bool				canDraw = false;
	GpuTexture			visibility, drawZ, drawLayer[3];
	GpuTexture			tiles;						// a mark for every tile of 8x8 pixels a billboard was drawn into (raster.hlsl)
	UINT				tileMark = 0;				// the mark of the open frame (FrameConstants.misc3.x)
	Com<ID3D12DescriptorHeap> rtvHeap, dsvHeap;
	UINT				rtvInc = 0;
	bool				drawnFrame = false;			// the open frame was drawn by the rasterizer
	bool				drawLayers = false;			// ... and has sprites or particles
	bool				fusedFrame = false;			// ... and is shaded in DXR_Present, with the flames and the composite (finalPso)
	UINT				fusedArgs[8] = {};			// its pass's constants (FinalArgs: the flames)
	bool				nrHub = false;				// the open frame's view goes through NeuralHub (rt_nr without a daemon, see nr_through_upscaler)
	// the flames (rt_flame, rt/rt_flame.c): their volumes drawn into two images of their own
	// after the view is shaded (flame.hlsl, render targets 4 and 5 of rtvHeap), then added to
	// it (flame_resolve); made when first used, at the render resolution
	Com<ID3D12PipelineState> flamePso, flameResolvePso;
	GpuTexture			flameAcc, flameSpan;
	bool				flamesFrame = false;		// the open frame's scene has flames
	// command lists outside the frame slots: the copy of a finished image into a back
	// buffer, recorded when the buffer is the current one (see "frame generation")
	struct { Com<ID3D12CommandAllocator> alloc; UINT64 fence = 0; } aux[AUX_LISTS];
	UINT				auxNext = 0;
	bool				rtpsoOk = false;			// the raytracing pipeline variant is available
	bool				inlineMode = false;			// variant used by the current frame
	GpuBuffer			shaderTable;
	UINT				sbtRecord = 0;
	char				adapterName[128] = "none";
	UINT				vendorId = 0;
	D3D12_RAYTRACING_TIER tier = D3D12_RAYTRACING_TIER_NOT_SUPPORTED;

	// geometry arenas
	GpuBuffer			vertices, tris, indices;
	std::vector<GpuVertex> cpuVerts;
	std::vector<GpuTri>	cpuTris;
	std::vector<UINT>	cpuIdx;
	bool				arenaDirty = false;		// full re-upload needed (arena grew)
	std::vector<int>	dirtyMeshes;			// partial uploads
	std::vector<GpuMeshRec> meshes;
	GpuBuffer			meshBuf;
	std::vector<GpuMesh> cpuMeshes;

	// scene data
	GpuBuffer			materials, lights, lightlists, surfs, lightdata, lightdataRgb, palette;
	std::vector<GpuTexture> textures;
	GpuTexture			skyFaces[6], skySolid, skyAlpha, overlay;
	int					numStaticLights = 0;
	int					staticListSize = 0;
	int					lightlistCapacity = 0;
	GpuBuffer			instances, instanceDescs, tlas, tlasScratch, blasScratch;
	UINT64				tlasSize = 0;
	int					sceneVersion = -1;

	// render targets
	GpuTexture			color, albedo, emissive, normalDepth[2], wpos, objid[2], history[2], moments[2], tmp[2];
	GpuTexture			finalTex;
	// upscaler (rt_fsr): inputs at render resolution, output at viewport resolution
	GpuTexture			fsrColor, fsrDepth, fsrMotion, fsrOut;
	GpuTexture			rasterColor, rasterDepth;	// uploaded view of the software rasterizer
	bool				rasterFrame = false;		// the open frame shows the software rasterizer's view
	GpuTexture			nrTex;						// the picture as the DLSS-NR daemon returned it (rt_nr), rt_nr_scale sized
	GpuTexture			nrIn, nrMotion, nrPic;		// the picture the network is given and its motion; the view with its change (viewport sized)
	GpuBuffer			nrReadback;					// nrIn and nrMotion for the daemon
	GpuTexture			ngxOut;						// the picture as NVIDIA's runtime drew it (rt_nr on an RTX card), rt_nr_scale sized
	Com<ID3D12QueryHeap> ngxQueries;				// two timestamps a frame slot around the network
	GpuBuffer			ngxQueryReadback;
	bool				ngxTimed[FRAMES_IN_FLIGHT] = {};
	FrameConstants		lastConstants;				// what write_constants wrote last: the open frame's, for its second composite (rt_nr)
	bool				haveConstants = false;
	bool				slotTimed[FRAMES_IN_FLIGHT] = {};	// the frame that used the slot resolved its timestamps
	GpuBuffer			readback;
	GpuTexture			*shotTex = nullptr;			// the window sized image presented last, which a screenshot reads back (DXR_ReadbackPresent)
	bool				overlayStale = false;		// a command list with an upload of the 2D layer was thrown away: the next upload is a whole one
	int					histIndex = 0;
	bool				historyValid = false;
	int					frameCounter = 0;
	GpuBuffer			constants[FRAMES_IN_FLIGHT];
	Com<ID3D12QueryHeap> queryHeap;
	GpuBuffer			queryReadback;
	UINT64				timestampFreq = 0;
	double				gpuTraceMs = 0, gpuDenoiseMs = 0, gpuCompositeMs = 0;
	bool				frameOpen = false;			// command list recording for this frame
	bool				tearing = false;			// swap chain created for immediate (tearing) flips
	bool				paceFlips = false;			// at most one present per refresh period also for 3D frames
	double				presentInterval = 1.0 / 60.0;	// one refresh period of the display plus a margin
	double				lastPresent = 0;			// Sys_FloatTime of the last Present
	int					uploadedMapVersion = -1;	// rt_scene.map_version the static scene buffers hold
	int					failedFrames = 0;			// consecutive frames dropped because an upload or build failed
	int					numPresented = 0, numOverlayOnly = 0, numUnpresented = 0, numOverlaySkipped = 0;	// statistics for the log
} dx;

// upscaler (AMD FSR through the FFX API, see the "upscaler" section below).  The
// library stays loaded for the life of the process, the context lives as long
// as the device does.
static const float	FSR_ZFAR = 65536.0f;		// far plane of the depth buffer handed to the upscaler

static struct FsrState
{
	bool				tried = false;			// the library load was attempted
	HMODULE				module = nullptr;
	PfnFfxCreateContext	CreateContext = nullptr;
	PfnFfxDestroyContext DestroyContext = nullptr;
	PfnFfxQuery			Query = nullptr;
	PfnFfxDispatch		Dispatch = nullptr;
	ffxContext			context = nullptr;
	// the creation descriptors have to stay alive as long as the context does
	ffxCreateBackendDX12Desc backendDesc = {};
	ffxCreateContextDescUpscale upscaleDesc = {};
	int					rw = 0, rh = 0, ow = 0, oh = 0;	// sizes the context and its textures were created for
	uint32_t			flags = 0;
	bool				reset = true;			// the next dispatch starts a new history
	bool				failed = false;			// creation or a dispatch failed: off until rt_fsr is switched off and on again
	double				lastTime = 0;			// Sys_FloatTime of the previous dispatch
} fsr;
static void fsr_release (void);

// frame generation (rt_fg, see the "frame generation" section below)
static struct FgState
{
	GpuTexture			pic[2];			// the 3D view of the last two frames as it is displayed, viewport sized
	GpuTexture			geo[2];			// their geometry (view depth, object id), render sized
	GpuTexture			mid;			// the generated picture
	GpuTexture			final[FG_MAX_GENERATED];	// the generated frames: such a picture under the 2D layer, window sized
	int					numFinal = 0;	// how many of them exist
	GpuBuffer			motion;			// a GpuFgMotion for every object id
	int					vw = 0, vh = 0, gw = 0, gh = 0;	// sizes the textures were made for
	int					cur = 0;		// which of pic / geo belongs to the frame being made
	bool				havePrev = false;	// the other one holds the frame before it
	int					prevFrame = 0;	// rt_scene.framecount of that frame
	float4				prevWarp = {}, prevBlendScale = {}, prevBlendAdd = {};	// how that frame was presented
	struct Xf { float m[3][4]; float inv[3][4]; int frame; };
	std::vector<Xf>		xf;				// the entities' transforms in that frame, by entity number
	bool				failed = false;	// a resource could not be made: off until rt_fg is switched off and on again

	// presentation: the generated frame, and some refresh periods of the display after
	// it the frame's own image
	UINT64				prevFence = 0;		// the GPU has finished the previous frame and its images when the fence is here (0 = no such frame)
	double				prevDone = 0;		// when it was seen to have (0 = not yet)
	double				prevGap = 0;		// half the frame time expected when that frame was made
	HANDLE				timer = nullptr;	// high resolution timer for a frame's wait for the one before it
	double				interval = 0;		// time between two rendered frames, smoothed (0 = not known)
	double				recent[5] = {};		// the last of those times as they were (0 = none)
	double				lastThrottle = 0;	// what fg_throttle waited before the previous frame's images (s)
	int					recentNext = 0;
	double				lastFrame = 0;		// Sys_FloatTime of the previous rendered frame
	bool				active = false;		// frames are slow enough to put one between them
	double				idleSince = 0;		// rt_fg is on and frames have been too fast for it since then (0: they are not)
	bool				idleSaid = false;	// ... which was said in the console
	double				syncUntil = 0;		// until then a present of the backend takes its turn behind the ones queued here

	// statistics: frames presented with generated ones before them, those generated
	// frames, and frames presented without one
	int					generated = 0, images = 0, plain = 0;
	int					lastImages = 1;		// images the last frame was presented as (itself and what was generated before it)
	// -rtlog: how each frame was presented (printed at shutdown)
	struct Trace
	{
		float	dt, interval;		// time since the previous frame and its smoothed value, ms
		float	wait;				// how long the frame waited for the one before it, ms
		float	ahead;				// how long before the GPU finished the previous frame this one was submitted, ms (negative: the GPU had nothing to do meanwhile)
		char	how;				// g a generated frame and the frame, p the frame alone, t the frame twice (rt_fg_debug 16), - nothing
		char	periods;			// g: images the frame was presented as (itself and the generated ones)
	};
	Trace				trace[400] = {};
	int					numTrace = 0;
	double				traceLast = 0;
} fg;
static HRESULT present_now (char kind, UINT stay, bool queued);
static int dxr_images_presented;		// presents of the backend so far: frames, generated frames, the 2D layer alone
static void fg_reset (void);
static void nr_summary (void);
static void ngx_stop (void);

// -fgprobe (a diagnostic): when does a present take effect?  A fence is signaled behind
// every Present call; it says when the command queue had finished everything submitted
// before the call, which is when the present leaves the queue.  -fgprobewait also
// creates the swap chain with a frame latency waitable object, which the system signals
// every time it is done with a present.  A thread notes both times, DXR_Shutdown prints
// them with the times of the calls (-rtlog).  (IDXGISwapChain::GetFrameStatistics
// reports nothing for a window on Qualcomm's driver, and the screen cannot be captured
// from every session.)
//
// rt_fg_probe switches it while the game runs (the Diagnostics page of the Video menu);
// when it goes off, or the backend shuts down, what it saw is summed up: the images
// handed over, the refresh periods each was to stay (its sync interval), and when the
// queue got to them.  When they came on the screen a window cannot know here: the swap
// chain's frame statistics are the compositor's, which samples them (a window at 60
// frames a second with vertical sync, every image on the screen, has statistics for
// one in two or three).  The times of every call are printed with rt_log.
static struct PresentProbe
{
	enum { MAX = 8192 };
	struct Call { char kind, sync; double begin, end; UINT64 queued; };
	HANDLE		latency = nullptr;		// the swap chain's waitable object (-fgprobewait)
	HANDLE		thread = nullptr;
	HANDLE		wake = nullptr, fenceEvent = nullptr;
	volatile LONG stop = 0;
	Call		calls[MAX];
	volatile LONG numCalls = 0;
	double		drained[MAX];			// when the queue got to the fence behind call i
	volatile LONG numDrained = 0;
	double		signals[MAX];			// when the waitable object was signaled
	volatile LONG numSignals = 0;
} probe;

static double probe_now (void)
{
	static LARGE_INTEGER freq;
	LARGE_INTEGER t;
	if (!freq.QuadPart)
		QueryPerformanceFrequency (&freq);
	QueryPerformanceCounter (&t);
	return (double)t.QuadPart / (double)freq.QuadPart;
}
static void probe_start (bool waitable);
static void probe_stop (void);

// ---------------------------------------------------------------------------
// resource creation
// ---------------------------------------------------------------------------
// The state the scene's buffers and textures are kept in: read by compute shaders (the
// tracers, the composite) and by the rasterizer's vertex and pixel shaders.
static const D3D12_RESOURCE_STATES SCENE_READ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

static bool create_buffer (GpuBuffer &b, UINT64 size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE)
{
	D3D12_HEAP_PROPERTIES hp = {};
	hp.Type = heap;
	D3D12_RESOURCE_DESC rd = {};
	rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	rd.Width = size < 256 ? 256 : size;
	rd.Height = 1;
	rd.DepthOrArraySize = 1;
	rd.MipLevels = 1;
	rd.SampleDesc.Count = 1;
	rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	rd.Flags = flags;
	b.res.reset();
	DXR_CHECK (dx.device->CreateCommittedResource (&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS (&b.res)));
	b.size = rd.Width;
	b.state = state;
	return true;
}

// (clear: the value a render target or depth buffer is cleared to, which the driver can
// clear fastest when it is told at creation)
static bool create_texture (GpuTexture &t, UINT w, UINT h, DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE *clear = nullptr)
{
	D3D12_HEAP_PROPERTIES hp = {};
	hp.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC rd = {};
	rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	rd.Width = w;
	rd.Height = h;
	rd.DepthOrArraySize = 1;
	rd.MipLevels = 1;
	rd.Format = fmt;
	rd.SampleDesc.Count = 1;
	rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
	rd.Flags = flags;
	t.res.reset();
	DXR_CHECK (dx.device->CreateCommittedResource (&hp, D3D12_HEAP_FLAG_NONE, &rd, state, clear, IID_PPV_ARGS (&t.res)));
	t.w = w; t.h = h; t.fmt = fmt; t.state = state;
	return true;
}

static D3D12_CPU_DESCRIPTOR_HANDLE heap_cpu (UINT slot)
{
	D3D12_CPU_DESCRIPTOR_HANDLE h = dx.heap->GetCPUDescriptorHandleForHeapStart ();
	h.ptr += (SIZE_T)slot * dx.heapInc;
	return h;
}

static void make_srv_buffer (UINT slot, ID3D12Resource *res, UINT numElements, UINT stride, bool raw = false)
{
	D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
	d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
	d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	if (raw)
	{
		d.Format = DXGI_FORMAT_R32_TYPELESS;
		d.Buffer.NumElements = numElements;
		d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
	}
	else
	{
		d.Format = DXGI_FORMAT_UNKNOWN;
		d.Buffer.NumElements = numElements;
		d.Buffer.StructureByteStride = stride;
	}
	dx.device->CreateShaderResourceView (res, &d, heap_cpu (slot));
}

static void make_srv_texture (UINT slot, ID3D12Resource *res, DXGI_FORMAT fmt)
{
	D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
	d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	d.Format = fmt;
	d.Texture2D.MipLevels = 1;
	dx.device->CreateShaderResourceView (res, &d, heap_cpu (slot));
}

static void make_uav_texture (UINT slot, ID3D12Resource *res, DXGI_FORMAT fmt)
{
	D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
	d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
	d.Format = fmt;
	dx.device->CreateUnorderedAccessView (res, nullptr, &d, heap_cpu (slot));
}

// Descriptors of buffers that change during play are written only when the
// resource behind the slot changes: a frame in flight may be reading the slot,
// and rewriting it under the GPU is undefined behavior.  The view covers the
// whole buffer so that growth within the capacity needs no rewrite either.
static void ensure_srv_buffer (GpuBuffer &b, UINT slot, UINT stride, bool raw = false)
{
	if (b.srvOf == b.res.get ())
		return;
	make_srv_buffer (slot, b.res, (UINT)(b.size / (raw ? 4 : stride)), stride, raw);
	b.srvOf = b.res.get ();
}

static void ensure_srv_texture (GpuTexture &t, UINT slot, DXGI_FORMAT fmt)
{
	if (t.srvOf == t.res.get ())
		return;
	make_srv_texture (slot, t.res, fmt);
	t.srvOf = t.res.get ();
}

static void transition (ID3D12Resource *res, D3D12_RESOURCE_STATES &cur, D3D12_RESOURCE_STATES to)
{
	if (cur == to)
		return;
	D3D12_RESOURCE_BARRIER b = {};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = res;
	b.Transition.StateBefore = cur;
	b.Transition.StateAfter = to;
	b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	dx.cmd->ResourceBarrier (1, &b);
	cur = to;
}

static void uav_barrier (ID3D12Resource *res)
{
	D3D12_RESOURCE_BARRIER b = {};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
	b.UAV.pResource = res;
	dx.cmd->ResourceBarrier (1, &b);
}

// orders every UAV access against what follows.  Acceleration structure builds
// are UAV work on the result *and* on the scratch buffer; the builds of one
// frame share one scratch buffer, so a barrier on the result alone would let
// the next build start while the previous one still uses the scratch memory.
static void uav_barrier_all (void)
{
	uav_barrier (nullptr);
}

// A buffer or texture that shader visible descriptors point at is replaced
// (it grew or a map loaded): frames still in flight read the old descriptor,
// so they must finish before the slot is rewritten.  Rare, and cheap when the
// GPU is idle anyway.
static void retire_visible (Com<ID3D12Resource> &r)
{
	if (!r)
		return;
	wait_gpu_idle ();
	dx.frames[dx.frameIndex].garbage.push_back (r.detach ());
}

// per-frame upload ring
static bool upload_alloc (UINT64 size, UINT64 align, void **cpu, D3D12_GPU_VIRTUAL_ADDRESS *gpu, ID3D12Resource **res, UINT64 *offset)
{
	FrameRes &f = dx.frames[dx.frameIndex];
	UINT64 pos = align_up (f.uploadPos, align);
	if (!f.upload.res || pos + size > f.upload.size)
	{
		// grow: allocate a new upload buffer, the old one goes to the garbage list
		UINT64 newsize = f.upload.size ? f.upload.size * 2 : (16 << 20);
		while (newsize < pos + size + (1 << 20)) newsize *= 2;
		if (f.upload.res)
			f.garbage.push_back (f.upload.res.detach ());
		f.uploadMapped = nullptr;
		if (!create_buffer (f.upload, newsize, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ))
			return false;
		f.uploadPos = 0;
		pos = 0;
	}
	if (!f.uploadMapped)
	{
		D3D12_RANGE rr = {0, 0};
		if (FAILED (f.upload.res->Map (0, &rr, &f.uploadMapped)))
			return false;
	}
	*cpu = (byte *)f.uploadMapped + pos;
	*gpu = f.upload.res->GetGPUVirtualAddress () + pos;
	if (res) *res = f.upload.res;
	if (offset) *offset = pos;
	f.uploadPos = pos + size;
	return true;
}

// upload to a default heap buffer (creates/grows it)
static bool upload_buffer (GpuBuffer &dst, const void *data, UINT64 size, D3D12_RESOURCE_STATES finalState, bool allowGrowOnly = true)
{
	if (size == 0)
		size = 16;
	if (!dst.res || dst.size < size)
	{
		retire_visible (dst.res);
		UINT64 cap = dst.size ? dst.size : 4096;
		while (cap < size) cap *= 2;
		if (!create_buffer (dst, cap, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON))
			return false;
		dst.state = D3D12_RESOURCE_STATE_COMMON;
	}
	void *cpu; D3D12_GPU_VIRTUAL_ADDRESS gpu; ID3D12Resource *src; UINT64 ofs;
	if (!upload_alloc (size, 256, &cpu, &gpu, &src, &ofs))
		return false;
	if (data)
		memcpy (cpu, data, (size_t)size);
	transition (dst.res, dst.state, D3D12_RESOURCE_STATE_COPY_DEST);
	dx.cmd->CopyBufferRegion (dst.res, 0, src, ofs, size);
	transition (dst.res, dst.state, finalState);
	return true;
}

static bool upload_texture (GpuTexture &t, const void *data, UINT w, UINT h, UINT bpp, DXGI_FORMAT fmt)
{
	if (!t.res || t.w != w || t.h != h || t.fmt != fmt)
	{
		retire_visible (t.res);
		if (!create_texture (t, w, h, fmt, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST))
			return false;
	}
	UINT pitch = (UINT)align_up (w * bpp, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
	void *cpu; D3D12_GPU_VIRTUAL_ADDRESS gpu; ID3D12Resource *src; UINT64 ofs;
	if (!upload_alloc ((UINT64)pitch * h, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, &cpu, &gpu, &src, &ofs))
		return false;
	if (pitch == w * bpp)
		memcpy (cpu, data, (size_t)pitch * h);
	else
		for (UINT y=0 ; y<h ; y++)
			memcpy ((byte *)cpu + (size_t)y * pitch, (const byte *)data + (size_t)y * w * bpp, (size_t)w * bpp);
	transition (t.res, t.state, D3D12_RESOURCE_STATE_COPY_DEST);
	D3D12_TEXTURE_COPY_LOCATION dstl = {}, srcl = {};
	dstl.pResource = t.res;
	dstl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	dstl.SubresourceIndex = 0;
	srcl.pResource = src;
	srcl.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	srcl.PlacedFootprint.Offset = ofs;
	srcl.PlacedFootprint.Footprint.Format = fmt;
	srcl.PlacedFootprint.Footprint.Width = w;
	srcl.PlacedFootprint.Footprint.Height = h;
	srcl.PlacedFootprint.Footprint.Depth = 1;
	srcl.PlacedFootprint.Footprint.RowPitch = pitch;
	dx.cmd->CopyTextureRegion (&dstl, 0, 0, 0, &srcl, nullptr);
	transition (t.res, t.state, SCENE_READ);
	return true;
}

// ---------------------------------------------------------------------------
// device / swapchain / pipelines
// ---------------------------------------------------------------------------
// Blocks until the fence reached value.  This never gives up on a slow GPU:
// the callers recycle the resources of the frame they waited for, and doing
// that while the GPU still works on them hands it freed memory.  Returns false
// when the device was removed meanwhile (the caller then stops rendering).
static bool wait_fence (UINT64 value, const char *what)
{
	double	t0 = Sys_FloatTime ();
	bool	warned = false;

	while (dx.fence->GetCompletedValue () < value)
	{
		if (dx.device->GetDeviceRemovedReason () != S_OK)
		{
			dxr_check_device (what);
			return false;
		}
		if (FAILED (dx.fence->SetEventOnCompletion (value, dx.fenceEvent)))
			return false;
		dxr_wait (dx.fenceEvent, 2000);
		if (!warned && Sys_FloatTime () - t0 > 8.0)
		{
			dxr_log ("warning: waiting more than 8 seconds for the GPU (%s)", what);
			warned = true;
		}
	}
	return true;
}

static bool wait_gpu_idle (void)
{
	dx.fenceValue++;
	if (FAILED (dx.queue->Signal (dx.fence, dx.fenceValue)))
		return false;
	return wait_fence (dx.fenceValue, "idle");
}

static bool create_root_signatures (void)
{
	// raytracing: b0 frame constants (CBV), t0 TLAS (SRV), static samplers, bindless heap
	D3D12_ROOT_PARAMETER1 params[3] = {};
	params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
	params[0].Descriptor.ShaderRegister = 0;
	params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
	params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
	params[1].Descriptor.ShaderRegister = 0;
	params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
	params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	params[2].Constants.ShaderRegister = 1;
	params[2].Constants.Num32BitValues = 8;		// (four for most passes, eight for the flames)
	params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

	D3D12_STATIC_SAMPLER_DESC samplers[2] = {};
	samplers[0].Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
	samplers[0].AddressU = samplers[0].AddressV = samplers[0].AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
	samplers[0].ShaderRegister = 0;
	samplers[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
	samplers[0].MaxLOD = D3D12_FLOAT32_MAX;
	samplers[1] = samplers[0];
	samplers[1].Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
	samplers[1].ShaderRegister = 1;

	D3D12_VERSIONED_ROOT_SIGNATURE_DESC rs = {};
	rs.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
	rs.Desc_1_1.NumParameters = 3;
	rs.Desc_1_1.pParameters = params;
	rs.Desc_1_1.NumStaticSamplers = 2;
	rs.Desc_1_1.pStaticSamplers = samplers;
	rs.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;

	Com<ID3DBlob> blob, err;
	HRESULT hr = D3D12SerializeVersionedRootSignature (&rs, &blob, &err);
	if (FAILED (hr))
	{
		dxr_log ("root signature: %s", err ? (const char *)err->GetBufferPointer () : "?");
		return false;
	}
	DXR_CHECK (dx.device->CreateRootSignature (0, blob->GetBufferPointer (), blob->GetBufferSize (), IID_PPV_ARGS (&dx.rootsig)));
	// the compute passes share the same layout
	DXR_CHECK (dx.device->CreateRootSignature (0, blob->GetBufferPointer (), blob->GetBufferSize (), IID_PPV_ARGS (&dx.csRootsig)));
	return true;
}

// A graphics pipeline of the rasterizer (raster.hlsl).  The triangles are fetched from the
// tracer's buffers by the number of the vertex, so there is no input layout, and the root
// signature is the compute passes' (b0 the frame constants, b1 root constants: the four of
// the DrawArgs of a draw).  What is seen goes into a two channel integer image (the triangle
// and the instance record + 1); the sprites and particles go into three half float images
// against the depth of the rest, without writing it, with the blending that adds up what
// apply_translucent adds up along a ray: everything adds, but the alpha of the second image,
// which is the product of what the layers let through.  Depth is reversed (1 at the near
// plane, 0 infinitely far): nearer is greater.
// (kind: 0 the opaque ranges, 1 the sprites and particles, 2 the alpha tested ranges)
static bool make_draw_pso (int kind, Com<ID3D12PipelineState> &out)
{
	const bool billboards = kind == 1;
	D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {};
	d.pRootSignature = dx.rootsig;
	d.VS.pShaderBytecode = g_raster_vs_dxil;
	d.VS.BytecodeLength = sizeof(g_raster_vs_dxil);
	d.PS.pShaderBytecode = billboards ? (const void *)g_billboard_ps_dxil : kind == 2 ? (const void *)g_raster_alpha_ps_dxil : (const void *)g_raster_ps_dxil;
	d.PS.BytecodeLength = billboards ? sizeof(g_billboard_ps_dxil) : kind == 2 ? sizeof(g_raster_alpha_ps_dxil) : sizeof(g_raster_ps_dxil);
	d.BlendState.IndependentBlendEnable = billboards ? TRUE : FALSE;
	for (int i=0 ; i<8 ; i++)
	{
		D3D12_RENDER_TARGET_BLEND_DESC &b = d.BlendState.RenderTarget[i];
		b.SrcBlend = b.SrcBlendAlpha = D3D12_BLEND_ONE;
		b.DestBlend = b.DestBlendAlpha = D3D12_BLEND_ZERO;
		b.BlendOp = b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
		b.LogicOp = D3D12_LOGIC_OP_NOOP;
		b.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
		if (billboards && i < 3)
		{
			b.BlendEnable = TRUE;
			b.DestBlend = D3D12_BLEND_ONE;
			b.SrcBlendAlpha = i == 1 ? D3D12_BLEND_ZERO : D3D12_BLEND_ONE;
			b.DestBlendAlpha = i == 1 ? D3D12_BLEND_INV_SRC_ALPHA : D3D12_BLEND_ONE;
		}
	}
	d.SampleMask = UINT_MAX;
	d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	d.RasterizerState.DepthClipEnable = TRUE;		// (the near plane; there is no far one)
	d.DepthStencilState.DepthEnable = TRUE;
	d.DepthStencilState.DepthWriteMask = billboards ? D3D12_DEPTH_WRITE_MASK_ZERO : D3D12_DEPTH_WRITE_MASK_ALL;
	d.DepthStencilState.DepthFunc = billboards ? D3D12_COMPARISON_FUNC_GREATER_EQUAL : D3D12_COMPARISON_FUNC_GREATER;
	d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	d.NumRenderTargets = billboards ? 3 : 1;
	for (UINT i=0 ; i<d.NumRenderTargets ; i++)
		d.RTVFormats[i] = billboards ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R32G32_UINT;
	d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
	d.SampleDesc.Count = 1;
	if (FAILED (dx.device->CreateGraphicsPipelineState (&d, IID_PPV_ARGS (&out))))
	{
		out.reset ();
		return false;
	}
	return true;
}

// The flames' volumes (flame.hlsl): every face adds (rgb: the fire's light, a: the length
// inside, both with the sign of the side the ray crosses it from) into the first image; the
// second keeps the nearest entry (red, blended to the minimum) and the farthest exit (alpha,
// to the maximum).  No depth (the pixel shader compares with the view's depth itself), both
// sides, the root signature of the rest.
static bool make_flame_pso (Com<ID3D12PipelineState> &out)
{
	D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {};
	d.pRootSignature = dx.rootsig;
	d.VS.pShaderBytecode = g_flame_vs_dxil;
	d.VS.BytecodeLength = sizeof(g_flame_vs_dxil);
	d.PS.pShaderBytecode = g_flame_ps_dxil;
	d.PS.BytecodeLength = sizeof(g_flame_ps_dxil);
	d.BlendState.IndependentBlendEnable = TRUE;
	for (int i=0 ; i<8 ; i++)
	{
		D3D12_RENDER_TARGET_BLEND_DESC &b = d.BlendState.RenderTarget[i];
		b.BlendEnable = i < 2 ? TRUE : FALSE;
		b.SrcBlend = b.DestBlend = b.SrcBlendAlpha = b.DestBlendAlpha = D3D12_BLEND_ONE;
		b.BlendOp = i == 1 ? D3D12_BLEND_OP_MIN : D3D12_BLEND_OP_ADD;
		b.BlendOpAlpha = i == 1 ? D3D12_BLEND_OP_MAX : D3D12_BLEND_OP_ADD;
		b.LogicOp = D3D12_LOGIC_OP_NOOP;
		b.RenderTargetWriteMask = i == 1 ? (UINT8)(D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_ALPHA) : (UINT8)D3D12_COLOR_WRITE_ENABLE_ALL;
	}
	d.SampleMask = UINT_MAX;
	d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	d.RasterizerState.DepthClipEnable = TRUE;		// (the near plane)
	d.DepthStencilState.DepthEnable = FALSE;
	d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	d.NumRenderTargets = 2;
	d.RTVFormats[0] = d.RTVFormats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
	d.DSVFormat = DXGI_FORMAT_UNKNOWN;
	d.SampleDesc.Count = 1;
	if (FAILED (dx.device->CreateGraphicsPipelineState (&d, IID_PPV_ARGS (&out))))
	{
		out.reset ();
		return false;
	}
	return true;
}

static bool create_pipelines (void)
{
	// --- raytracing state object ---
	std::vector<D3D12_STATE_SUBOBJECT> subs;
	subs.reserve (16);

	D3D12_DXIL_LIBRARY_DESC lib = {};
	lib.DXILLibrary.pShaderBytecode = g_pathtrace_dxil;
	lib.DXILLibrary.BytecodeLength = sizeof(g_pathtrace_dxil);
	D3D12_EXPORT_DESC exports[4] = {};
	exports[0].Name = L"RayGen";
	exports[1].Name = L"ClosestHit";
	exports[2].Name = L"AnyHit";
	exports[3].Name = L"Miss";
	lib.NumExports = 4;
	lib.pExports = exports;
	D3D12_STATE_SUBOBJECT so = {};
	so.Type = D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY;
	so.pDesc = &lib;
	subs.push_back (so);

	D3D12_HIT_GROUP_DESC hg = {};
	hg.HitGroupExport = L"HitGroup";
	hg.Type = D3D12_HIT_GROUP_TYPE_TRIANGLES;
	hg.ClosestHitShaderImport = L"ClosestHit";
	hg.AnyHitShaderImport = L"AnyHit";
	so.Type = D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP;
	so.pDesc = &hg;
	subs.push_back (so);

	D3D12_RAYTRACING_SHADER_CONFIG shcfg = {};
	shcfg.MaxPayloadSizeInBytes = 6 * 4;
	shcfg.MaxAttributeSizeInBytes = 2 * 4;
	so.Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG;
	so.pDesc = &shcfg;
	subs.push_back (so);

	D3D12_GLOBAL_ROOT_SIGNATURE grs = {};
	grs.pGlobalRootSignature = dx.rootsig;
	so.Type = D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE;
	so.pDesc = &grs;
	subs.push_back (so);

	D3D12_RAYTRACING_PIPELINE_CONFIG pcfg = {};
	pcfg.MaxTraceRecursionDepth = 1;
	so.Type = D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG;
	so.pDesc = &pcfg;
	subs.push_back (so);

	D3D12_STATE_OBJECT_DESC sod = {};
	sod.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
	sod.NumSubobjects = (UINT)subs.size ();
	sod.pSubobjects = subs.data ();
	// a driver that cannot build the pipeline can still run the compute variant
	dx.rtpsoOk = SUCCEEDED (dx.device->CreateStateObject (&sod, IID_PPV_ARGS (&dx.rtpso)))
		&& SUCCEEDED (dx.rtpso->QueryInterface (IID_PPV_ARGS (&dx.rtpsoProps)));
	if (!dx.rtpsoOk)
		dxr_log ("raytracing pipeline state object failed, using the compute variant");

	// shader table: raygen | miss | hitgroup (one record each, 64 byte aligned)
	dx.sbtRecord = (UINT)align_up (D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES, D3D12_RAYTRACING_SHADER_RECORD_BYTE_ALIGNMENT);
	if (dx.rtpsoOk)
	{
		UINT64 size = 3 * 64;
		if (!create_buffer (dx.shaderTable, size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ))
			return false;
		byte *p = nullptr;
		D3D12_RANGE rr = {0, 0};
		DXR_CHECK (dx.shaderTable.res->Map (0, &rr, (void **)&p));
		memset (p, 0, (size_t)size);
		memcpy (p + 0, dx.rtpsoProps->GetShaderIdentifier (L"RayGen"), D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
		memcpy (p + 64, dx.rtpsoProps->GetShaderIdentifier (L"Miss"), D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
		memcpy (p + 128, dx.rtpsoProps->GetShaderIdentifier (L"HitGroup"), D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
		dx.shaderTable.res->Unmap (0, nullptr);
	}

	// --- compute pipelines ---
	D3D12_COMPUTE_PIPELINE_STATE_DESC cs = {};
	cs.pRootSignature = dx.csRootsig;
	cs.CS.pShaderBytecode = g_pathtrace_cs_dxil;
	cs.CS.BytecodeLength = sizeof(g_pathtrace_cs_dxil);
	if (FAILED (dx.device->CreateComputePipelineState (&cs, IID_PPV_ARGS (&dx.inlinePso))))
	{
		dx.inlinePso.reset ();
		dxr_log ("inline ray query path tracer failed to compile");
		if (!dx.rtpsoOk)
			return false;
	}
	cs.CS.pShaderBytecode = g_denoise_dxil;
	cs.CS.BytecodeLength = sizeof(g_denoise_dxil);
	DXR_CHECK (dx.device->CreateComputePipelineState (&cs, IID_PPV_ARGS (&dx.denoisePso)));
	cs.CS.pShaderBytecode = g_composite_dxil;
	cs.CS.BytecodeLength = sizeof(g_composite_dxil);
	DXR_CHECK (dx.device->CreateComputePipelineState (&cs, IID_PPV_ARGS (&dx.compositePso)));
	cs.CS.pShaderBytecode = g_fsr_prep_dxil;
	cs.CS.BytecodeLength = sizeof(g_fsr_prep_dxil);
	DXR_CHECK (dx.device->CreateComputePipelineState (&cs, IID_PPV_ARGS (&dx.fsrPrepPso)));
	// frame generation is an extra: without its pipeline rt_fg has no effect
	cs.CS.pShaderBytecode = g_fg_dxil;
	cs.CS.BytecodeLength = sizeof(g_fg_dxil);
	if (FAILED (dx.device->CreateComputePipelineState (&cs, IID_PPV_ARGS (&dx.fgPso))))
	{
		dx.fgPso.reset ();
		dxr_log ("the frame generation shader failed to compile, rt_fg has no effect");
	}
	// neural rendering at rt_nr_scale: without it rt_nr has no effect
	cs.CS.pShaderBytecode = g_picture_dxil;
	cs.CS.BytecodeLength = sizeof(g_picture_dxil);
	if (FAILED (dx.device->CreateComputePipelineState (&cs, IID_PPV_ARGS (&dx.picturePso))))
	{
		dx.picturePso.reset ();
		dxr_log ("the picture shader failed to compile, rt_nr has no effect");
	}
	// the rasterizer (rt_mode 3): without it the software rasterizer draws rt_mode 3
	cs.CS.pShaderBytecode = g_raster_shade_dxil;
	cs.CS.BytecodeLength = sizeof(g_raster_shade_dxil);
	if (FAILED (dx.device->CreateComputePipelineState (&cs, IID_PPV_ARGS (&dx.shadePso))))
		dx.shadePso.reset ();
	// (without the one pass a lean frame goes through the three)
	cs.CS.pShaderBytecode = g_raster_final_dxil;
	cs.CS.BytecodeLength = sizeof(g_raster_final_dxil);
	if (FAILED (dx.device->CreateComputePipelineState (&cs, IID_PPV_ARGS (&dx.finalPso))))
		dx.finalPso.reset ();
	dx.canDraw = dx.shadePso && make_draw_pso (0, dx.drawPso) && make_draw_pso (2, dx.drawAlphaPso) && make_draw_pso (1, dx.billboardPso);
	if (!dx.canDraw)
		dxr_log ("the rasterizer's pipelines could not be made: rt_mode 3 is not available");
	// the flames' volumes (rt_flame): without them the flames are Quake's models
	cs.CS.pShaderBytecode = g_flame_resolve_dxil;
	cs.CS.BytecodeLength = sizeof(g_flame_resolve_dxil);
	if (!make_flame_pso (dx.flamePso) || FAILED (dx.device->CreateComputePipelineState (&cs, IID_PPV_ARGS (&dx.flameResolvePso))))
	{
		dx.flamePso.reset ();
		dx.flameResolvePso.reset ();
		dxr_log ("the flames' pipelines could not be made: rt_flame draws Quake's models");
	}
	rt_gpu_flames = (dx.flamePso && dx.flameResolvePso) ? 1 : 0;
	return true;
}

// Which variant of the path tracer runs: rt_dxr_inline 1 = compute shader with
// inline ray queries, 0 = raytracing pipeline (DispatchRays), -1 = per adapter.
// Qualcomm Adreno executes raytracing pipelines an order of magnitude slower
// than inline queries, AMD and NVIDIA prefer the pipeline.
static bool is_qualcomm (void)
{
	return dx.vendorId == 0x4D4F4351 || dx.vendorId == 0x5143 || dx.vendorId == 0x17CB;
}

static bool use_inline_tracer (void)
{
	int want = (int)rt_dxr_inline.value;
	if (!dx.inlinePso)
		return false;
	if (!dx.rtpsoOk)
		return true;
	if (want < 0)
		return is_qualcomm ();
	return want != 0;
}

// Immediate flips (sync interval 0 with DXGI_PRESENT_ALLOW_TEARING) are off on
// Qualcomm adapters unless vid_tearing 1 asks for them.  A borderless window
// that covers the screen is promoted to independent flip, and there every
// tearing present is an "HSync flip" of the Adreno display driver (qcdxkm,
// QDI).  That path does not survive flips in quick succession: its interrupt
// handler stalls for the previous flip and is re-entered ("Address mismatch on
// main pipe", "Stale HSync interrupt", "no more room to add a new surface")
// until the processor has spent the DPC watchdog period at raised IRQL, and
// the machine dies with bugcheck 0x133 or a hardware watchdog reset.  Without
// the flag a present with sync interval 0 still returns at once, but the flip
// happens on a vertical blank and a newer frame replaces a queued one.
static bool want_tearing (void)
{
	int want = (int)vid_tearing.value;
	if (want < 0)
		return !is_qualcomm ();
	return want != 0;
}

static bool create_render_targets (int rw, int rh)
{
	auto rt = [&](GpuTexture &t, UINT slot, DXGI_FORMAT fmt, int w, int h) -> bool
	{
		if (!create_texture (t, w, h, fmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
			return false;
		make_uav_texture (slot, t.res, fmt);
		return true;
	};
	if (!rt (dx.color, SLOT_COLOR, DXGI_FORMAT_R16G16B16A16_FLOAT, rw, rh)) return false;
	if (!rt (dx.albedo, SLOT_ALBEDO, DXGI_FORMAT_R16G16B16A16_FLOAT, rw, rh)) return false;
	if (!rt (dx.emissive, SLOT_EMISSIVE, DXGI_FORMAT_R16G16B16A16_FLOAT, rw, rh)) return false;
	// The geometry of a traced frame the denoiser reprojects the next one with (normal and depth,
	// object id) is two images of each, used by turns like the history: [histIndex] this frame's,
	// [histIndex ^ 1] the previous traced frame's.  (Until 2026-11-16 the frame's were copied
	// into images of the previous frame's at the end of every frame, with its world positions,
	// which nothing read: 72 bytes a pixel.)
	if (!rt (dx.normalDepth[0], SLOT_NORMALDEPTH0, DXGI_FORMAT_R32G32B32A32_FLOAT, rw, rh)) return false;
	if (!rt (dx.normalDepth[1], SLOT_NORMALDEPTH1, DXGI_FORMAT_R32G32B32A32_FLOAT, rw, rh)) return false;
	if (!rt (dx.wpos, SLOT_WPOS, DXGI_FORMAT_R32G32B32A32_FLOAT, rw, rh)) return false;
	if (!rt (dx.objid[0], SLOT_OBJID0, DXGI_FORMAT_R32_UINT, rw, rh)) return false;
	if (!rt (dx.objid[1], SLOT_OBJID1, DXGI_FORMAT_R32_UINT, rw, rh)) return false;
	// accumulated color + history length and the a-trous ping-pong (color + variance)
	// are half floats: the denoiser is bandwidth bound on integrated GPUs and the
	// 25 tap filter reads them four times per frame.  Moments stay 32 bit (the
	// variance is a difference of nearly equal squares).
	if (!rt (dx.history[0], SLOT_HISTORY0, DXGI_FORMAT_R16G16B16A16_FLOAT, rw, rh)) return false;
	if (!rt (dx.history[1], SLOT_HISTORY1, DXGI_FORMAT_R16G16B16A16_FLOAT, rw, rh)) return false;
	// (the moments are two numbers: RG32F where typed loads of it are there, as they are
	// almost everywhere; the denoiser reads them four times a pixel)
	DXGI_FORMAT momentsFmt = DXGI_FORMAT_R32G32B32A32_FLOAT;
	{
		D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
		if (SUCCEEDED (dx.device->CheckFeatureSupport (D3D12_FEATURE_D3D12_OPTIONS, &o, sizeof(o))) && o.TypedUAVLoadAdditionalFormats)
		{
			D3D12_FEATURE_DATA_FORMAT_SUPPORT fs = { DXGI_FORMAT_R32G32_FLOAT };
			if (SUCCEEDED (dx.device->CheckFeatureSupport (D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof(fs))) && (fs.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD))
				momentsFmt = DXGI_FORMAT_R32G32_FLOAT;
		}
	}
	if (!rt (dx.moments[0], SLOT_MOMENTS0, momentsFmt, rw, rh)) return false;
	if (!rt (dx.moments[1], SLOT_MOMENTS1, momentsFmt, rw, rh)) return false;
	if (!rt (dx.tmp[0], SLOT_TMP0, DXGI_FORMAT_R16G16B16A16_FLOAT, rw, rh)) return false;
	if (!rt (dx.tmp[1], SLOT_TMP1, DXGI_FORMAT_R16G16B16A16_FLOAT, rw, rh)) return false;
	// (the flames' images are made at the new size when they are used: ensure_flame_targets)
	dx.flameAcc = GpuTexture ();
	dx.flameSpan = GpuTexture ();
	dx.rw = rw;
	dx.rh = rh;
	dx.historyValid = false;
	return true;
}

// What the rasterizer draws into, at the render resolution: made when it is first used and
// when the size changes (the GPU is idle then, see DXR_RenderDrawnFrame).  Render targets
// for the draws, unordered access views for the shading kernel; each with the value it is
// cleared to (the second layer image's alpha: what the layers let through, everything).
static bool ensure_draw_targets (int rw, int rh)
{
	if (dx.visibility.res && (int)dx.visibility.w == rw && (int)dx.visibility.h == rh)
		return true;
	const D3D12_RESOURCE_FLAGS rtUav = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	D3D12_CLEAR_VALUE cv = {};
	cv.Format = DXGI_FORMAT_R32G32_UINT;
	bool ok = create_texture (dx.visibility, rw, rh, cv.Format, rtUav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &cv);
	D3D12_CLEAR_VALUE zv = {};
	zv.Format = DXGI_FORMAT_D32_FLOAT;
	zv.DepthStencil.Depth = 0.0f;		// infinitely far (depth is reversed)
	// (typeless: a depth view for the draws, a shader resource of 32 bit floats for flame_ps)
	ok = ok && create_texture (dx.drawZ, rw, rh, DXGI_FORMAT_R32_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
		D3D12_RESOURCE_STATE_DEPTH_WRITE, &zv);
	ok = ok && create_texture (dx.tiles, (rw + 7) / 8, (rh + 7) / 8, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
		D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	for (int i=0 ; i<3 && ok ; i++)
	{
		D3D12_CLEAR_VALUE lv = {};
		lv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
		lv.Color[3] = i == 1 ? 1.0f : 0.0f;
		ok = create_texture (dx.drawLayer[i], rw, rh, lv.Format, rtUav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &lv);
	}
	if (!ok)
	{
		dx.visibility = GpuTexture ();
		return false;
	}
	D3D12_CPU_DESCRIPTOR_HANDLE rtv = dx.rtvHeap->GetCPUDescriptorHandleForHeapStart ();
	dx.device->CreateRenderTargetView (dx.visibility.res, nullptr, rtv);
	for (int i=0 ; i<3 ; i++)
	{
		rtv.ptr += dx.rtvInc;
		dx.device->CreateRenderTargetView (dx.drawLayer[i].res, nullptr, rtv);
	}
	{
		D3D12_DEPTH_STENCIL_VIEW_DESC dv = {};
		dv.Format = DXGI_FORMAT_D32_FLOAT;
		dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
		dx.device->CreateDepthStencilView (dx.drawZ.res, &dv, dx.dsvHeap->GetCPUDescriptorHandleForHeapStart ());
	}
	make_srv_texture (SLOT_DRAWZ, dx.drawZ.res, DXGI_FORMAT_R32_FLOAT);
	make_uav_texture (SLOT_TILES, dx.tiles.res, DXGI_FORMAT_R32_UINT);
	make_uav_texture (SLOT_VISIBILITY, dx.visibility.res, DXGI_FORMAT_R32G32_UINT);
	for (int i=0 ; i<3 ; i++)
		make_uav_texture (SLOT_LAYER0 + i, dx.drawLayer[i].res, DXGI_FORMAT_R16G16B16A16_FLOAT);
	return true;
}

// The flames' images (rt_flame), at the render resolution: render targets 4 and 5 of rtvHeap
// for flame_ps, unordered access views for flame_resolve.  Made when a frame first has flames
// (create_render_targets drops them when the size changes, with the GPU idle).
static bool ensure_flame_targets (int rw, int rh)
{
	if (dx.flameAcc.res && (int)dx.flameAcc.w == rw && (int)dx.flameAcc.h == rh)
		return true;
	if (dx.flameAcc.res)
		wait_gpu_idle ();		// (frames in flight read the slots written below)
	const D3D12_RESOURCE_FLAGS rtUav = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	D3D12_CLEAR_VALUE cv = {};
	cv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
	D3D12_CLEAR_VALUE sv = cv;
	sv.Color[0] = 65504.0f;		// (the nearest entry: none)
	if (!create_texture (dx.flameAcc, rw, rh, cv.Format, rtUav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &cv)
		|| !create_texture (dx.flameSpan, rw, rh, cv.Format, rtUav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, &sv))
	{
		dx.flameAcc = GpuTexture ();
		dx.flameSpan = GpuTexture ();
		return false;
	}
	D3D12_CPU_DESCRIPTOR_HANDLE rtv = dx.rtvHeap->GetCPUDescriptorHandleForHeapStart ();
	rtv.ptr += 4 * (SIZE_T)dx.rtvInc;
	dx.device->CreateRenderTargetView (dx.flameAcc.res, nullptr, rtv);
	rtv.ptr += dx.rtvInc;
	dx.device->CreateRenderTargetView (dx.flameSpan.res, nullptr, rtv);
	make_uav_texture (SLOT_FLAME_ACC, dx.flameAcc.res, cv.Format);
	make_uav_texture (SLOT_FLAME_SPAN, dx.flameSpan.res, cv.Format);
	return true;
}

static bool create_swapchain (void)
{
	DXGI_SWAP_CHAIN_DESC1 sd = {};
	sd.Width = dx.width;
	sd.Height = dx.height;
	sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
	sd.SampleDesc.Count = 1;
	sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
	sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
	// the swap chain only gets the tearing flag when tearing presents will be used,
	// so that nothing below DXGI can turn a present into an immediate flip otherwise
	dx.tearing = false;
	if (want_tearing ())
	{
		Com<IDXGIFactory5> f5;
		BOOL allow = FALSE;
		if (SUCCEEDED (dx.factory->QueryInterface (IID_PPV_ARGS (&f5)))
			&& SUCCEEDED (f5->CheckFeatureSupport (DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allow, sizeof(allow))) && allow)
			dx.tearing = true;
	}
	sd.Flags = dx.tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
	// More than one generated frame a frame (rt_fg 2 and 3): up to four images are
	// presented at once, each to come on a refresh period or more after the one before
	// it.  The Present of a plain swap chain waits when three are queued, and the next
	// frame waits with it.  A swap chain with a frame latency waitable object leaves the
	// waiting to the program: its Present returns at once and the images wait in the
	// buffers, of which there have to be more.  rt_fg going from 0 or 1 to more, or back,
	// makes the swap chain again (DXR_NeedsRestart).
	const bool probeWaitable = COM_CheckParm ("-fgprobewait") != 0;
	dx.manyImages = rt_fg.value >= 2;
	dx.waitable = dx.manyImages || probeWaitable;
	dx.numBuffers = dx.manyImages ? SWAP_BUFFERS_MANY : SWAP_BUFFERS;
	sd.BufferCount = dx.numBuffers;
	if (dx.waitable)
		sd.Flags |= DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
	// 2D-only updates are spaced one refresh period apart, on Qualcomm every present
	// is: its display driver should not get a second flip while one is pending
	// (see DXR_Present)
	dx.paceFlips = is_qualcomm () && !dx.tearing;
	{
		DEVMODEA dm = {};
		dm.dmSize = sizeof(dm);
		int hz = 60;
		if (EnumDisplaySettingsA (nullptr, ENUM_CURRENT_SETTINGS, &dm) && dm.dmDisplayFrequency > 1)
			hz = (int)dm.dmDisplayFrequency;
		dx.presentInterval = 1.05 / hz;
		dxr_log ("presentation: flip model, %s (display %i Hz, %u buffers%s)", dx.tearing ? "immediate flips (tearing) when vid_vsync is 0" : "flips on the vertical blank only", hz,
			dx.numBuffers, dx.waitable ? ", Present does not wait" : "");
	}
	Com<IDXGISwapChain1> sc1;
	DXR_CHECK (dx.factory->CreateSwapChainForHwnd (dx.queue, dx.hwnd, &sd, nullptr, nullptr, &sc1));
	DXR_CHECK (sc1->QueryInterface (IID_PPV_ARGS (&dx.swapchain)));
	dx.factory->MakeWindowAssociation (dx.hwnd, DXGI_MWA_NO_ALT_ENTER);
	if (dx.waitable)
	{
		// three frames may wait, as in a plain swap chain (the probe pairs the object's
		// signals with the presents and wants one)
		dx.swapchain->SetMaximumFrameLatency (probeWaitable ? 1 : 3);
		dx.latency = dx.swapchain->GetFrameLatencyWaitableObject ();
	}
	// (the present probe starts with the first present: rt_fg_probe, which -fgprobe sets)
	for (UINT i=0 ; i<dx.numBuffers ; i++)
		DXR_CHECK (dx.swapchain->GetBuffer (i, IID_PPV_ARGS (&dx.backbuffers[i])));
	// final composite target (same size as the window)
	if (!create_texture (dx.finalTex, dx.width, dx.height, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
		return false;
	make_uav_texture (SLOT_FINAL, dx.finalTex.res, DXGI_FORMAT_R8G8B8A8_UNORM);
	// readback buffer for screenshots
	{
		UINT pitch = (UINT)align_up (dx.width * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
		if (!create_buffer (dx.readback, (UINT64)pitch * dx.height, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST))
			return false;
	}
	return true;
}

extern "C" qboolean DXR_Available (void)
{
	return !dxr_device_lost;
}

static void dxr_check_device (const char *where)
{
	HRESULT hr;
	if (!dx.device || dxr_device_lost)
		return;
	hr = dx.device->GetDeviceRemovedReason ();
	if (hr != S_OK)
	{
		dxr_log ("device removed (0x%08x) at %s - the GPU reset; disabling DXR (use rt_mode 1)", (unsigned)hr, where);
		dxr_device_lost = true;
		Cvar_SetValue ("rt_mode", 1);
	}
}

extern "C" void DXR_CrashDump (FILE *f)
{
	Com<ID3D12InfoQueue> iq;
	if (!dx.device || FAILED (dx.device->QueryInterface (IID_PPV_ARGS (&iq))))
		return;
	UINT64 n = iq->GetNumStoredMessages ();
	fprintf (f, "D3D12 debug messages: %llu\n", (unsigned long long)n);
	for (UINT64 i=0 ; i<n && i<64 ; i++)
	{
		SIZE_T len = 0;
		iq->GetMessage (i, nullptr, &len);
		if (!len) continue;
		D3D12_MESSAGE *m = (D3D12_MESSAGE *)malloc (len);
		if (SUCCEEDED (iq->GetMessage (i, m, &len)))
			fprintf (f, "  [%s] %s\n", m->Severity <= D3D12_MESSAGE_SEVERITY_ERROR ? "ERROR" : "warn", m->pDescription);
		free (m);
	}
	if (dx.device)
		fprintf (f, "device removed reason: 0x%08x\n", (unsigned)dx.device->GetDeviceRemovedReason ());
}

static void dxr_dump_messages (void)
{
	Com<ID3D12InfoQueue> iq;
	if (!dx.device || FAILED (dx.device->QueryInterface (IID_PPV_ARGS (&iq))))
		return;
	UINT64 n = iq->GetNumStoredMessages ();
	for (UINT64 i=0 ; i<n && i<64 ; i++)
	{
		SIZE_T len = 0;
		iq->GetMessage (i, nullptr, &len);
		if (!len) continue;
		D3D12_MESSAGE *m = (D3D12_MESSAGE *)malloc (len);
		if (SUCCEEDED (iq->GetMessage (i, m, &len)))
			dxr_log ("[d3d12 %s] %s", m->Severity <= D3D12_MESSAGE_SEVERITY_ERROR ? "ERROR" : "warn", m->pDescription);
		free (m);
	}
	iq->ClearStoredMessages ();
}

extern "C" const char *DXR_AdapterName (void)
{
	return dx.adapterName;
}

// What the backends that present every frame have (rt_local.h).  This one runs only
// while a renderer needs it: the CPU tracer's image and the software rasterizer's own
// are presented with GDI, and the scene is traced, never drawn.
extern "C" qboolean DXR_CanTrace (void)
{
	return !dxr_device_lost;
}

extern "C" qboolean DXR_CanDraw (void)
{
	return dx.inited && dx.canDraw && !dxr_device_lost;
}

extern "C" void DXR_RenderCpuFrame (void)
{
}

extern "C" void DXR_RenderSoftFrame (void)
{
}

extern "C" qboolean DXR_Init (void *hwnd, int width, int height)
{
	if (dx.inited)
		return true;
	dx.hwnd = (HWND)hwnd;
	dx.width = width;
	dx.height = height;

	UINT factoryFlags = 0;
#if defined(_DEBUG) || defined(RTQUAKE_DXR_DEBUG)
	{
		Com<ID3D12Debug> dbg;
		if (SUCCEEDED (D3D12GetDebugInterface (IID_PPV_ARGS (&dbg))))
		{
			dbg->EnableDebugLayer ();
			factoryFlags |= DXGI_CREATE_FACTORY_DEBUG;
		}
	}
#endif
	if (COM_CheckParm ("-dxrdebug"))
	{
		Com<ID3D12Debug> dbg;
		if (SUCCEEDED (D3D12GetDebugInterface (IID_PPV_ARGS (&dbg))))
		{
			dbg->EnableDebugLayer ();
			factoryFlags |= DXGI_CREATE_FACTORY_DEBUG;
			dxr_log ("debug layer enabled");
		}
	}
	// keep going after validation errors (they are logged instead)
	auto configure_infoqueue = [&]()
	{
		Com<ID3D12InfoQueue> iq;
		if (dx.device && SUCCEEDED (dx.device->QueryInterface (IID_PPV_ARGS (&iq))))
		{
			iq->SetBreakOnSeverity (D3D12_MESSAGE_SEVERITY_CORRUPTION, FALSE);
			iq->SetBreakOnSeverity (D3D12_MESSAGE_SEVERITY_ERROR, FALSE);
			iq->SetBreakOnSeverity (D3D12_MESSAGE_SEVERITY_WARNING, FALSE);
		}
	};
	if (FAILED (CreateDXGIFactory2 (factoryFlags, IID_PPV_ARGS (&dx.factory))))
	{
		dxr_log ("CreateDXGIFactory2 failed");
		return false;
	}

	// pick the first adapter with raytracing tier 1.1 (prefer the one with the most memory)
	Com<IDXGIAdapter1> best;
	SIZE_T bestMem = 0;
	for (UINT i=0 ; ; i++)
	{
		Com<IDXGIAdapter1> a;
		if (dx.factory->EnumAdapters1 (i, &a) == DXGI_ERROR_NOT_FOUND)
			break;
		DXGI_ADAPTER_DESC1 desc;
		a->GetDesc1 (&desc);
		if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)
			continue;
		Com<ID3D12Device5> dev;
		if (FAILED (D3D12CreateDevice (a, D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS (&dev))))
			continue;
		D3D12_FEATURE_DATA_D3D12_OPTIONS5 o5 = {};
		if (FAILED (dev->CheckFeatureSupport (D3D12_FEATURE_D3D12_OPTIONS5, &o5, sizeof(o5))))
			continue;
		if (o5.RaytracingTier < D3D12_RAYTRACING_TIER_1_1)
			continue;
		D3D12_FEATURE_DATA_SHADER_MODEL sm = { D3D_SHADER_MODEL_6_6 };
		if (FAILED (dev->CheckFeatureSupport (D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) || sm.HighestShaderModel < D3D_SHADER_MODEL_6_6)
			continue;
		D3D12_FEATURE_DATA_D3D12_OPTIONS o = {};
		dev->CheckFeatureSupport (D3D12_FEATURE_D3D12_OPTIONS, &o, sizeof(o));
		if (o.ResourceBindingTier < D3D12_RESOURCE_BINDING_TIER_3)
			continue;
		SIZE_T mem = desc.DedicatedVideoMemory + desc.SharedSystemMemory / 4;
		if (!best || mem > bestMem)
		{
			best.reset ();
			best.p = a.detach ();
			bestMem = mem;
			dx.tier = o5.RaytracingTier;
			dx.vendorId = desc.VendorId;
			WideCharToMultiByte (CP_ACP, 0, desc.Description, -1, dx.adapterName, sizeof(dx.adapterName), nullptr, nullptr);
		}
	}
	if (!best)
	{
		dxr_log ("no adapter with DXR 1.1 / SM 6.6 found");
		return false;
	}
	dx.adapter.p = best.detach ();
	if (FAILED (D3D12CreateDevice (dx.adapter, D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS (&dx.device))))
	{
		dxr_log ("D3D12CreateDevice failed");
		return false;
	}
	configure_infoqueue ();
	dxr_log ("adapter: %s (vendor %04x, raytracing tier %s)", dx.adapterName, dx.vendorId, dx.tier >= D3D12_RAYTRACING_TIER_1_1 ? "1.1" : "1.0");

	D3D12_COMMAND_QUEUE_DESC qd = {};
	qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
	if (FAILED (dx.device->CreateCommandQueue (&qd, IID_PPV_ARGS (&dx.queue)))) return false;
	if (FAILED (dx.device->CreateFence (0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS (&dx.fence)))) return false;
	dx.fenceEvent = CreateEvent (nullptr, FALSE, FALSE, nullptr);
	for (UINT i=0 ; i<FRAMES_IN_FLIGHT ; i++)
	{
		if (FAILED (dx.device->CreateCommandAllocator (D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS (&dx.frames[i].alloc)))) return false;
		if (!create_buffer (dx.frames[i].upload, 16 << 20, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)) return false;
		if (!create_buffer (dx.constants[i], align_up (sizeof(FrameConstants), 256), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)) return false;
	}
	if (FAILED (dx.device->CreateCommandList (0, D3D12_COMMAND_LIST_TYPE_DIRECT, dx.frames[0].alloc, nullptr, IID_PPV_ARGS (&dx.cmd)))) return false;
	dx.cmd->Close ();
	for (UINT i=0 ; i<AUX_LISTS ; i++)
		if (FAILED (dx.device->CreateCommandAllocator (D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS (&dx.aux[i].alloc)))) return false;
	// frame generation: a timer for a frame's wait for the one before it (to the
	// millisecond, which the timeout of a wait is not)
	if (!fg.timer)
	{
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
		fg.timer = CreateWaitableTimerExW (nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
		if (!fg.timer)
			fg.timer = CreateWaitableTimerExW (nullptr, nullptr, 0, TIMER_ALL_ACCESS);
	}

	D3D12_DESCRIPTOR_HEAP_DESC hd = {};
	hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
	hd.NumDescriptors = HEAP_SIZE;
	hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
	if (FAILED (dx.device->CreateDescriptorHeap (&hd, IID_PPV_ARGS (&dx.heap)))) return false;
	dx.heapInc = dx.device->GetDescriptorHandleIncrementSize (D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	// the rasterizer's render target views (what is seen, the three layer images), the flames'
	// two (rt_flame), and the rasterizer's depth view
	hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
	hd.NumDescriptors = 6;
	hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
	if (FAILED (dx.device->CreateDescriptorHeap (&hd, IID_PPV_ARGS (&dx.rtvHeap)))) return false;
	dx.rtvInc = dx.device->GetDescriptorHandleIncrementSize (D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
	hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
	hd.NumDescriptors = 1;
	if (FAILED (dx.device->CreateDescriptorHeap (&hd, IID_PPV_ARGS (&dx.dsvHeap)))) return false;

	if (!create_root_signatures ()) return false;
	if (!create_pipelines ()) return false;
	if (!create_swapchain ()) return false;
	if (!create_render_targets (256, 256)) return false;
	{
		D3D12_QUERY_HEAP_DESC qh = {};
		qh.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
		qh.Count = FRAMES_IN_FLIGHT * 4;
		if (FAILED (dx.device->CreateQueryHeap (&qh, IID_PPV_ARGS (&dx.queryHeap)))) return false;
		if (!create_buffer (dx.queryReadback, FRAMES_IN_FLIGHT * 4 * sizeof(UINT64), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)) return false;
		dx.queue->GetTimestampFrequency (&dx.timestampFreq);
	}

	dx.sceneVersion = -1;
	dx.inited = true;
	dx.frameCounter = 0;
	return true;
}

// forgets every mesh, acceleration structure and texture of the scene; the GPU
// must be idle (the structures are destroyed, not retired).  The next frame
// uploads and builds everything again.
static void release_scene (void)
{
	dx.meshes.clear ();
	dx.cpuVerts.clear ();
	dx.cpuTris.clear ();
	dx.cpuIdx.clear ();
	dx.cpuMeshes.clear ();
	dx.dirtyMeshes.clear ();
	dx.arenaDirty = true;
	for (auto &t : dx.textures)
		t.res.reset ();
	dx.textures.clear ();
	// pending compactions refer to the meshes that are gone
	for (auto pc : pendingCompactions) delete pc;		// the Com<> members release the buffers
	pendingCompactions.clear ();
	dx.sceneVersion++;
	dx.uploadedMapVersion = -1;
	dx.historyValid = false;
	fsr.reset = true;
}

extern "C" void DXR_Shutdown (void)
{
	if (!dx.inited)
		return;
	if (dx.frameOpen)
	{
		dx.cmd->Close ();
		dx.frameOpen = false;
	}
	wait_gpu_idle ();
	if (fg.generated > 0 || fg.numTrace > 0)
	{
		// how frame generation went
		dxr_log ("frame generation: %i frames with %i generated frames before them, %i frames without one", fg.generated, fg.images, fg.plain);
		if (rt_log.value > 0)
		{
			// per frame: time since the previous frame / smoothed, how it was presented (g and
			// the number of images: the generated ones and the frame; p the frame alone, t
			// the frame twice), how long it waited for the frame before it, and how long
			// before the GPU finished that frame its list was submitted (all ms)
			for (int i=0 ; i<fg.numTrace ; i+=6)
			{
				char line[512];
				int pos = 0;
				for (int k=i ; k<i+6 && k<fg.numTrace ; k++)
				{
					const FgState::Trace &t = fg.trace[k];
					pos += snprintf (line + pos, sizeof(line) - pos, "%3.0f/%3.0f %c%i w%2.0f a%+3.0f | ", t.dt > 999 ? 999.0f : t.dt, t.interval, t.how ? t.how : '-', (int)t.periods, t.wait, t.ahead);
				}
				dxr_log ("fg %3i: %s", i, line);
			}
		}
	}
	fg_reset ();			// its images belong to this device
	nr_summary ();
	ngx_stop ();			// NVIDIA's runtime holds resources of this device
	probe_stop ();
	if (dx.latency)
		CloseHandle (dx.latency);
	for (UINT i=0 ; i<FRAMES_IN_FLIGHT ; i++)
	{
		for (auto r : dx.frames[i].garbage) r->Release ();
		dx.frames[i].garbage.clear ();
	}
	// also drops the pending compactions: a later DXR_Init must not find them
	release_scene ();
	fsr_release ();		// the upscaler context holds resources of this device
	int presented = dx.numPresented, overlayOnly = dx.numOverlayOnly, unpresented = dx.numUnpresented, skipped = dx.numOverlaySkipped;
	rt_gpu_flames = 0;		// (no backend draws the flames' volumes now)
	// the state struct owns everything through Com<> members; reset by destroying in place
	dx.~DxrState ();
	new (&dx) DxrState ();
	dxr_log ("shut down (%i frames presented, %i more 2D only, %i rendered without a present, %i 2D updates skipped)", presented, overlayOnly, unpresented, skipped);
}

// ---------------------------------------------------------------------------
// scene upload
// ---------------------------------------------------------------------------
static bool upload_materials (void)
{
	std::vector<GpuMaterial> mats (rt_scene.nummats);
	// textures: one SRV per material (slot SLOT_TEXTURES + i)
	if ((int)dx.textures.size () < rt_scene.nummats)
		dx.textures.resize (rt_scene.nummats);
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
		if (m->gpu_id != dx.sceneVersion || !dx.textures[i].res)
		{
			if (m->rgba && m->width > 0)
			{
				if (!upload_texture (dx.textures[i], m->rgba, m->width, m->height, 4, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB))
					return false;
				ensure_srv_texture (dx.textures[i], SLOT_TEXTURES + i, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
			}
			((rt_material_t *)m)->gpu_id = dx.sceneVersion;
		}
	}
	// every material slot must hold a valid descriptor (reading an unwritten
	// slot of the heap is undefined behavior): materials without pixels alias
	// the first real texture
	{
		ID3D12Resource *fallback = nullptr;
		for (int i=0 ; i<rt_scene.nummats && !fallback ; i++)
			fallback = dx.textures[i].res.get ();
		for (int i=0 ; i<rt_scene.nummats && fallback ; i++)
			if (!dx.textures[i].res && dx.textures[i].srvOf != fallback)
			{
				make_srv_texture (SLOT_TEXTURES + i, fallback, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
				dx.textures[i].srvOf = fallback;
			}
	}
	if (!upload_buffer (dx.materials, mats.data (), mats.size () * sizeof(GpuMaterial), SCENE_READ))
		return false;
	ensure_srv_buffer (dx.materials, SLOT_MATERIALS, sizeof(GpuMaterial));
	return true;
}

// palette as linear RGB: the 2D layer of the composite and the classic sky
static bool upload_palette (void)
{
	float4 pal[256];
	for (int i=0 ; i<256 ; i++)
	{
		pal[i].x = rt_scene.palette_linear[i][0];
		pal[i].y = rt_scene.palette_linear[i][1];
		pal[i].z = rt_scene.palette_linear[i][2];
		pal[i].w = 1;
	}
	if (!upload_buffer (dx.palette, pal, sizeof(pal), SCENE_READ))
		return false;
	ensure_srv_buffer (dx.palette, SLOT_PALETTE, sizeof(float4));
	return true;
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
			g.styles = rs->styles[0] | (rs->styles[1] << 8) | (rs->styles[2] << 16) | (rs->styles[3] << 24);
			g.lightlist = rs->lightlist;
			g.flags = rs->flags;
			g.nx = rs->normal[0]; g.ny = rs->normal[1]; g.nz = rs->normal[2]; g.dist = rs->dist;
		}
		if (!upload_buffer (dx.surfs, s.data (), s.size () * sizeof(GpuSurf), SCENE_READ)) return false;
		make_srv_buffer (SLOT_SURFS, dx.surfs.res, (UINT)s.size (), sizeof(GpuSurf));
	}
	// lightmaps
	{
		model_t *world = cl.worldmodel;
		int lmsize = 0;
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
			if (!upload_buffer (dx.lightdata, world->lightdata, align_up (lmsize, 4), SCENE_READ)) return false;
			make_srv_buffer (SLOT_LIGHTDATA, dx.lightdata.res, (UINT)(align_up (lmsize, 4) / 4), 4, true);
			if (world->lightdata_rgb)
			{
				if (!upload_buffer (dx.lightdataRgb, world->lightdata_rgb, align_up (lmsize * 3 + 4, 4), SCENE_READ)) return false;
				make_srv_buffer (SLOT_LIGHTDATA_RGB, dx.lightdataRgb.res, (UINT)(align_up (lmsize * 3 + 4, 4) / 4), 4, true);
			}
			else
				make_srv_buffer (SLOT_LIGHTDATA_RGB, dx.lightdata.res, (UINT)(align_up (lmsize, 4) / 4), 4, true);
		}
		else
		{
			static const unsigned zero[4] = {0,0,0,0};
			if (!upload_buffer (dx.lightdata, zero, 16, SCENE_READ)) return false;
			make_srv_buffer (SLOT_LIGHTDATA, dx.lightdata.res, 4, 4, true);
			make_srv_buffer (SLOT_LIGHTDATA_RGB, dx.lightdata.res, 4, 4, true);
		}
	}
	if (!upload_palette ())
		return false;
	// sky
	{
		static unsigned black[4] = {0,0,0,0};
		for (int i=0 ; i<6 ; i++)
		{
			if (rt_scene.sky.has_box && rt_scene.sky.faces[i])
			{
				if (!upload_texture (dx.skyFaces[i], rt_scene.sky.faces[i], rt_scene.sky.size, rt_scene.sky.size, 4, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)) return false;
			}
			else
			{
				if (!upload_texture (dx.skyFaces[i], black, 2, 2, 4, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)) return false;
			}
			make_srv_texture (SLOT_SKY0 + i, dx.skyFaces[i].res, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
		}
		if (rt_scene.sky.has_classic)
		{
			if (!upload_texture (dx.skySolid, rt_scene.sky.sky_solid, 128, 128, 1, DXGI_FORMAT_R8_UINT)) return false;
			if (!upload_texture (dx.skyAlpha, rt_scene.sky.sky_alpha, 128, 128, 1, DXGI_FORMAT_R8_UINT)) return false;
		}
		else
		{
			static byte z[16] = {0};
			if (!upload_texture (dx.skySolid, z, 4, 4, 1, DXGI_FORMAT_R8_UINT)) return false;
			if (!upload_texture (dx.skyAlpha, z, 4, 4, 1, DXGI_FORMAT_R8_UINT)) return false;
		}
		make_srv_texture (SLOT_SKY_SOLID, dx.skySolid.res, DXGI_FORMAT_R8_UINT);
		make_srv_texture (SLOT_SKY_ALPHA, dx.skyAlpha.res, DXGI_FORMAT_R8_UINT);
	}
	return true;
}

// convert a cpu mesh into arena data and acceleration structures
static bool build_mesh (int cpuIndex, bool &needsBuild)
{
	rt_mesh_t *m = rt_scene.meshes[cpuIndex];
	if ((int)dx.meshes.size () <= cpuIndex)
		dx.meshes.resize (cpuIndex + 1);
	GpuMeshRec &rec = dx.meshes[cpuIndex];
	needsBuild = false;
	if (rec.valid && rec.version == m->gpu_version)
		return true;

	// partition triangles: opaque, alpha tested, special
	std::vector<int> order;
	order.reserve (m->numtris);
	UINT nOpaque = 0, nAlpha = 0, nSpecial = 0;
	for (int pass=0 ; pass<3 ; pass++)
		for (int i=0 ; i<m->numtris ; i++)
		{
			int f = m->tris[i].flags;
			int cls = (f & (RT_TF_SKY | RT_TF_LIQUID | RT_TF_NOSHADOW)) ? 2 : ((f & RT_TF_ALPHATEST) ? 1 : 0);
			if (cls != pass) continue;
			order.push_back (i);
			if (pass == 0) nOpaque++; else if (pass == 1) nAlpha++; else nSpecial++;
		}

	bool reuse = rec.valid && (UINT)m->numverts <= rec.vertCapacity && (UINT)m->numtris <= rec.triCapacity;
	// previous acceleration structures may still be in use by in-flight frames
	auto retire = [&](Com<ID3D12Resource> &r) { if (r) dx.frames[dx.frameIndex].garbage.push_back (r.detach ()); };
	retire (rec.blas);
	retire (rec.blasSpecial);
	retire (rec.blasPending);
	rec.compacted = false;
	rec.compactRequested = false;
	if (!reuse)
	{
		// dynamic meshes (particles/sprites) get headroom so that they rarely move in the arena
		UINT vcap = m->numverts, tcap = m->numtris;
		if (m->dynamic)
		{
			vcap = (vcap * 3 / 2 + 1023) & ~1023u;
			tcap = (tcap * 3 / 2 + 1023) & ~1023u;
		}
		rec.vertOffset = (UINT)dx.cpuVerts.size ();
		rec.vertCapacity = vcap;
		rec.triOffset = (UINT)dx.cpuTris.size ();
		rec.triCapacity = tcap;
		rec.idxOffset = (UINT)dx.cpuIdx.size ();
		dx.cpuVerts.resize (rec.vertOffset + vcap);
		dx.cpuTris.resize (rec.triOffset + tcap);
		dx.cpuIdx.resize (rec.idxOffset + tcap * 3);
		// the new range is uploaded incrementally; a full upload only happens when the GPU arena must grow
	}
	rec.numVerts = m->numverts;
	rec.nOpaque = nOpaque; rec.nAlpha = nAlpha; rec.nSpecial = nSpecial;
	dx.dirtyMeshes.push_back (cpuIndex);
	for (int i=0 ; i<m->numverts ; i++)
	{
		const rt_vertex_t *v = &m->verts[i];
		GpuVertex &g = dx.cpuVerts[rec.vertOffset + i];
		g.px = v->pos[0]; g.py = v->pos[1]; g.pz = v->pos[2];
		g.u = v->uv[0]; g.v = v->uv[1];
		g.nx = v->nrm[0]; g.ny = v->nrm[1]; g.nz = v->nrm[2];
	}
	for (int k=0 ; k<m->numtris ; k++)
	{
		const rt_tri_t *t = &m->tris[order[k]];
		GpuTri &g = dx.cpuTris[rec.triOffset + k];
		g.v0 = rec.vertOffset + t->v[0];
		g.v1 = rec.vertOffset + t->v[1];
		g.v2 = rec.vertOffset + t->v[2];
		g.matflags = (UINT)t->mat | ((UINT)t->flags << 16);
		g.surf = t->surf;
		dx.cpuIdx[rec.idxOffset + k*3 + 0] = t->v[0];
		dx.cpuIdx[rec.idxOffset + k*3 + 1] = t->v[1];
		dx.cpuIdx[rec.idxOffset + k*3 + 2] = t->v[2];
	}
	rec.cpu_mesh = cpuIndex;
	rec.version = m->gpu_version;
	rec.dynamic = m->dynamic != 0;
	rec.valid = true;
	needsBuild = true;
	return true;
}

// uploads a byte range of a default heap buffer (buffer must exist and be large enough)
static bool upload_buffer_range (GpuBuffer &dst, UINT64 offset, const void *data, UINT64 size, D3D12_RESOURCE_STATES finalState)
{
	void *cpu; D3D12_GPU_VIRTUAL_ADDRESS gpu; ID3D12Resource *src; UINT64 ofs;
	if (size == 0)
		return true;
	if (!upload_alloc (size, 256, &cpu, &gpu, &src, &ofs))
		return false;
	memcpy (cpu, data, (size_t)size);
	transition (dst.res, dst.state, D3D12_RESOURCE_STATE_COPY_DEST);
	dx.cmd->CopyBufferRegion (dst.res, offset, src, ofs, size);
	transition (dst.res, dst.state, finalState);
	return true;
}

static bool upload_arenas (void)
{
	if (!dx.arenaDirty && dx.dirtyMeshes.empty ())
		return true;
	UINT64 vbytes = dx.cpuVerts.size () * sizeof(GpuVertex), tbytes = dx.cpuTris.size () * sizeof(GpuTri), ibytes = dx.cpuIdx.size () * sizeof(UINT);
	bool full = dx.arenaDirty || !dx.vertices.res || dx.vertices.size < vbytes || dx.tris.size < tbytes || dx.indices.size < ibytes;
	if (full)
	{
		// grow with headroom so that dynamic meshes do not force a full upload every time
		auto grown = [](UINT64 need) { UINT64 cap = 1 << 20; while (cap < need) cap *= 2; return cap + cap / 2; };
		if (!dx.vertices.res || dx.vertices.size < vbytes) { retire_visible (dx.vertices.res); if (!create_buffer (dx.vertices, grown (vbytes), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON)) return false; }
		if (!dx.tris.res || dx.tris.size < tbytes) { retire_visible (dx.tris.res); if (!create_buffer (dx.tris, grown (tbytes), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON)) return false; }
		if (!dx.indices.res || dx.indices.size < ibytes) { retire_visible (dx.indices.res); if (!create_buffer (dx.indices, grown (ibytes), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON)) return false; }
		if (!upload_buffer_range (dx.vertices, 0, dx.cpuVerts.data (), vbytes, SCENE_READ)) return false;
		if (!upload_buffer_range (dx.tris, 0, dx.cpuTris.data (), tbytes, SCENE_READ)) return false;
		if (!upload_buffer_range (dx.indices, 0, dx.cpuIdx.data (), ibytes, SCENE_READ)) return false;
	}
	else
	{
		for (int mi : dx.dirtyMeshes)
		{
			const GpuMeshRec &r = dx.meshes[mi];
			UINT ntri = r.nOpaque + r.nAlpha + r.nSpecial;
			if (!upload_buffer_range (dx.vertices, (UINT64)r.vertOffset * sizeof(GpuVertex), &dx.cpuVerts[r.vertOffset], (UINT64)r.numVerts * sizeof(GpuVertex), SCENE_READ)) return false;
			if (!upload_buffer_range (dx.tris, (UINT64)r.triOffset * sizeof(GpuTri), &dx.cpuTris[r.triOffset], (UINT64)ntri * sizeof(GpuTri), SCENE_READ)) return false;
			if (!upload_buffer_range (dx.indices, (UINT64)r.idxOffset * sizeof(UINT), &dx.cpuIdx[r.idxOffset], (UINT64)ntri * 3 * sizeof(UINT), SCENE_READ)) return false;
		}
	}
	dx.dirtyMeshes.clear ();
	ensure_srv_buffer (dx.vertices, SLOT_VERTICES, sizeof(GpuVertex));
	ensure_srv_buffer (dx.tris, SLOT_TRIS, sizeof(GpuTri));
	// mesh table
	bool meshTableChanged = !dx.meshBuf.res || dx.cpuMeshes.size () != dx.meshes.size ();
	dx.cpuMeshes.resize (dx.meshes.size ());
	for (size_t i=0 ; i<dx.meshes.size () ; i++)
	{
		const GpuMeshRec &r = dx.meshes[i];
		GpuMesh &g = dx.cpuMeshes[i];
		// Animation changes vertices, but usually leaves this table unchanged.
		meshTableChanged |= g.vertOffset != r.vertOffset || g.triOffset != r.triOffset
			|| g.nOpaque != r.nOpaque || g.nAlpha != r.nAlpha || g.nSpecial != r.nSpecial;
		g.vertOffset = r.vertOffset; g.triOffset = r.triOffset;
		g.nOpaque = r.nOpaque; g.nAlpha = r.nAlpha; g.nSpecial = r.nSpecial;
		g.flags = 0; g.pad0 = g.pad1 = 0;
	}
	if (meshTableChanged && !upload_buffer (dx.meshBuf, dx.cpuMeshes.data (), (dx.cpuMeshes.size () ? dx.cpuMeshes.size () : 1) * sizeof(GpuMesh), SCENE_READ))
	{
		dx.cpuMeshes.clear ();	// retry the table upload after a failed allocation
		return false;
	}
	ensure_srv_buffer (dx.meshBuf, SLOT_MESHES, sizeof(GpuMesh));
	dx.arenaDirty = false;
	return true;
}

static bool ensure_scratch (GpuBuffer &scratch, UINT64 size)
{
	if (scratch.res && scratch.size >= size)
		return true;
	if (scratch.res)
		dx.frames[dx.frameIndex].garbage.push_back (scratch.res.detach ());
	UINT64 cap = scratch.size ? scratch.size : (4 << 20);
	while (cap < size) cap *= 2;
	return create_buffer (scratch, cap, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
}

// builds one BLAS over the triangle range [firstTri, firstTri + nOpaque + nAlpha)
static bool build_blas (GpuMeshRec &rec, int meshIndex, bool special, UINT firstTri, UINT nOpaque, UINT nAlpha, Com<ID3D12Resource> &out, bool allowCompaction, bool fastBuild)
{
	D3D12_RAYTRACING_GEOMETRY_DESC geoms[2] = {};
	UINT ranges[2][2] = { {firstTri, nOpaque}, {firstTri + nOpaque, nAlpha} };
	UINT ngeom = (nAlpha > 0) ? 2 : (nOpaque > 0 ? 1 : 0);
	// the particle/sprite mesh is visited by inline ray queries as non opaque candidates
	bool billboard = meshIndex >= 0 && meshIndex < rt_scene.nummeshes && rt_scene.meshes[meshIndex] && (rt_scene.meshes[meshIndex]->flags & RT_MESH_PARTICLES);
	if (ngeom == 0)
		return true;
	for (UINT g=0 ; g<ngeom ; g++)
	{
		D3D12_RAYTRACING_GEOMETRY_DESC &d = geoms[g];
		d.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
		d.Flags = (g == 0 && !billboard) ? D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE : D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
		d.Triangles.VertexBuffer.StartAddress = dx.vertices.res->GetGPUVirtualAddress () + (UINT64)rec.vertOffset * sizeof(GpuVertex);
		d.Triangles.VertexBuffer.StrideInBytes = sizeof(GpuVertex);
		d.Triangles.VertexCount = rec.numVerts;
		d.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
		d.Triangles.IndexBuffer = dx.indices.res->GetGPUVirtualAddress () + ((UINT64)rec.idxOffset + (UINT64)(ranges[g][0] - rec.triOffset) * 3) * sizeof(UINT);
		d.Triangles.IndexCount = ranges[g][1] * 3;		// geometry 0 may be empty (keeps the alpha range at index 1)
		d.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
	}

	D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in = {};
	in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
	in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
	in.NumDescs = ngeom;
	in.pGeometryDescs = geoms;
	in.Flags = fastBuild ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD : D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
	if (allowCompaction)
		in.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION;
	D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pre = {};
	dx.device->GetRaytracingAccelerationStructurePrebuildInfo (&in, &pre);
	if (pre.ResultDataMaxSizeInBytes == 0)
	{
		// nothing to build for this input: the part gets no structure (a ring slot of
		// a dynamic mesh may still hold an older one, which must not be used)
		if (rec.dynamic)
			rec.dynHas[special ? 1 : 0] = false;
		return true;
	}
	if (!ensure_scratch (dx.blasScratch, pre.ScratchDataSizeInBytes))
		return false;
	{
		// static meshes arrive here with an empty slot (build_mesh retired the old
		// structure); dynamic meshes reuse their ring buffer while it is large enough
		UINT64 have = out ? out->GetDesc ().Width : 0;
		if (!out || have < pre.ResultDataMaxSizeInBytes)
		{
			D3D12_HEAP_PROPERTIES hp = {};
			hp.Type = D3D12_HEAP_TYPE_DEFAULT;
			D3D12_RESOURCE_DESC rd = {};
			rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			rd.Width = rec.dynamic ? align_up (pre.ResultDataMaxSizeInBytes + pre.ResultDataMaxSizeInBytes / 2, 65536) : pre.ResultDataMaxSizeInBytes;
			rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.SampleDesc.Count = 1;
			rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
			if (out)
				dx.frames[dx.frameIndex].garbage.push_back (out.detach ());
			DXR_CHECK (dx.device->CreateCommittedResource (&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, nullptr, IID_PPV_ARGS (&out)));
		}
	}
	D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd = {};
	bd.Inputs = in;
	bd.DestAccelerationStructureData = out->GetGPUVirtualAddress ();
	bd.ScratchAccelerationStructureData = dx.blasScratch.res->GetGPUVirtualAddress ();
	if (allowCompaction)
	{
		PendingCompaction *pc = new PendingCompaction ();
		pc->mesh = meshIndex;
		pc->special = special;
		pc->frame = dx.frameCounter;
		GpuBuffer post, rb;
		if (!create_buffer (post, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
			!create_buffer (rb, 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST))
		{
			delete pc;
			return false;
		}
		D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC postd = {};
		postd.InfoType = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE;
		postd.DestBuffer = post.res->GetGPUVirtualAddress ();
		dx.cmd->BuildRaytracingAccelerationStructure (&bd, 1, &postd);
		uav_barrier_all ();
		transition (post.res, post.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
		dx.cmd->CopyBufferRegion (rb.res, 0, post.res, 0, 8);
		pc->postbuf.p = post.res.detach ();
		pc->readback.p = rb.res.detach ();
		pendingCompactions.push_back (pc);
		return true;
	}
	dx.cmd->BuildRaytracingAccelerationStructure (&bd, 0, nullptr);
	uav_barrier_all ();
	return true;
}

// the acceleration structure of a mesh part for this frame's TLAS (NULL = none)
static ID3D12Resource *mesh_blas (const GpuMeshRec &rec, int part)
{
	if (rec.dynamic)
		return rec.dynHas[part] ? rec.dynBlas[part][rec.dynCur].get () : nullptr;
	return part ? rec.blasSpecial.get () : rec.blas.get ();
}

static bool build_mesh_blas (int cpuIndex, bool fastBuild)
{
	GpuMeshRec &rec = dx.meshes[cpuIndex];
	rt_mesh_t *m = rt_scene.meshes[cpuIndex];
	bool isStatic = (m->flags & (RT_MESH_WORLD | RT_MESH_BMODEL)) != 0;
	bool compact = isStatic && !rec.dynamic && (rec.nOpaque + rec.nAlpha) > 4096;
	// dynamic meshes rotate through FRAMES_IN_FLIGHT buffers per part: the slot of
	// this frame was last used by a frame the GPU has finished (DXR_RenderFrame
	// waited for it), so it can be overwritten without a new allocation
	Com<ID3D12Resource> &outMain = rec.dynamic ? rec.dynBlas[0][dx.frameIndex] : rec.blas;
	Com<ID3D12Resource> &outSpecial = rec.dynamic ? rec.dynBlas[1][dx.frameIndex] : rec.blasSpecial;
	if (rec.dynamic)
	{
		rec.dynCur = dx.frameIndex;
		rec.dynHas[0] = rec.nOpaque + rec.nAlpha > 0;
		rec.dynHas[1] = rec.nSpecial > 0;
	}
	if (rec.nOpaque + rec.nAlpha > 0)
		if (!build_blas (rec, cpuIndex, false, rec.triOffset, rec.nOpaque, rec.nAlpha, outMain, compact, fastBuild))
			return false;
	if (rec.nSpecial > 0)
		if (!build_blas (rec, cpuIndex, true, rec.triOffset + rec.nOpaque + rec.nAlpha, rec.nSpecial, 0, outSpecial, false, fastBuild))
			return false;
	return true;
}

// finish compactions whose build has completed: copy into right-sized buffers
static void process_compactions (void)
{
	int done = 0;
	for (size_t i=0 ; i<pendingCompactions.size () && done < 4 ; )
	{
		PendingCompaction *pc = pendingCompactions[i];
		if (dx.frameCounter - pc->frame < (int)FRAMES_IN_FLIGHT + 1)
		{
			i++;
			continue;
		}
		UINT64 size = 0;
		{
			void *p = nullptr;
			D3D12_RANGE rr = {0, 8};
			if (SUCCEEDED (pc->readback->Map (0, &rr, &p)))
			{
				size = *(UINT64 *)p;
				D3D12_RANGE wr = {0, 0};
				pc->readback->Unmap (0, &wr);
			}
		}
		if (pc->mesh >= 0 && pc->mesh < (int)dx.meshes.size () && size > 0)
		{
			GpuMeshRec &rec = dx.meshes[pc->mesh];
			Com<ID3D12Resource> &slot = pc->special ? rec.blasSpecial : rec.blas;
			if (slot && rec.valid)
			{
				D3D12_HEAP_PROPERTIES hp = {};
				hp.Type = D3D12_HEAP_TYPE_DEFAULT;
				D3D12_RESOURCE_DESC rd = {};
				rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
				rd.Width = size;
				rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.SampleDesc.Count = 1;
				rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
				rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
				Com<ID3D12Resource> dst;
				if (SUCCEEDED (dx.device->CreateCommittedResource (&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, nullptr, IID_PPV_ARGS (&dst))))
				{
					dx.cmd->CopyRaytracingAccelerationStructure (dst->GetGPUVirtualAddress (), slot->GetGPUVirtualAddress (), D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT);
					uav_barrier_all ();
					dx.frames[dx.frameIndex].garbage.push_back (slot.detach ());
					slot.p = dst.detach ();
					rec.compacted = true;
					rec.compactedSize = size;
				}
			}
		}
		dx.frames[dx.frameIndex].garbage.push_back (pc->postbuf.detach ());
		dx.frames[dx.frameIndex].garbage.push_back (pc->readback.detach ());
		delete pc;
		pendingCompactions.erase (pendingCompactions.begin () + i);
		done++;
	}
}

// The instance records the shaders read (GpuInstance).  For the rasterizer an entity
// without lightmaps gets the light the software renderer gives it: what R_LightPoint finds
// under it, split into ambient and shade as R_AliasSetupLighting splits it.
static bool upload_instances (bool drawn)
{
	std::vector<GpuInstance> infos (rt_scene.numinsts ? rt_scene.numinsts : 1);
	memset (infos.data (), 0, infos.size () * sizeof(GpuInstance));
	for (int i=0 ; i<rt_scene.numinsts ; i++)
	{
		const rt_instance_t *in = &rt_scene.insts[i];
		GpuInstance &g = infos[i];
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
		if (drawn && (in->mask & (RT_MASK_ALIAS | RT_MASK_VIEWMODEL | RT_MASK_BMODEL)))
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
	if (!upload_buffer (dx.instances, infos.data (), infos.size () * sizeof(GpuInstance), SCENE_READ))
		return false;
	ensure_srv_buffer (dx.instances, SLOT_INSTANCES, sizeof(GpuInstance));
	return true;
}

static bool build_tlas (void)
{
	// instance descriptors
	std::vector<D3D12_RAYTRACING_INSTANCE_DESC> descs;
	descs.reserve (rt_scene.numinsts * 2);
	for (int i=0 ; i<rt_scene.numinsts ; i++)
	{
		const rt_instance_t *in = &rt_scene.insts[i];
		if (in->mesh < 0 || in->mesh >= (int)dx.meshes.size ())
			continue;
		const GpuMeshRec &rec = dx.meshes[in->mesh];
		if (!rec.valid)
			continue;
		for (int part=0 ; part<2 ; part++)
		{
			ID3D12Resource *blas = mesh_blas (rec, part);
			if (!blas)
				continue;
			D3D12_RAYTRACING_INSTANCE_DESC d = {};
			for (int r=0 ; r<3 ; r++)
				for (int c=0 ; c<4 ; c++)
					d.Transform[r][c] = in->xform[r][c];
			d.InstanceID = (UINT)i | (part ? GINST_SPECIAL_BIT : 0);
			// billboards keep their own mask (particles | sprite) so that only the translucent pass sees them
			d.InstanceMask = (part && !(rt_scene.meshes[in->mesh]->flags & RT_MESH_PARTICLES)) ? GMASK_SPECIAL : (in->mask & 0x7f);
			d.InstanceContributionToHitGroupIndex = 0;
			d.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
			d.AccelerationStructure = blas->GetGPUVirtualAddress ();
			descs.push_back (d);
		}
	}

	// instance descs must live in an upload buffer readable by the GPU during the build
	void *cpu; D3D12_GPU_VIRTUAL_ADDRESS gpu; ID3D12Resource *res; UINT64 ofs;
	UINT64 descSize = (descs.size () ? descs.size () : 1) * sizeof(D3D12_RAYTRACING_INSTANCE_DESC);
	if (!upload_alloc (descSize, D3D12_RAYTRACING_INSTANCE_DESCS_BYTE_ALIGNMENT, &cpu, &gpu, &res, &ofs))
		return false;
	if (descs.size ())
		memcpy (cpu, descs.data (), (size_t)descSize);

	D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in = {};
	in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
	in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
	in.NumDescs = (UINT)descs.size ();
	in.InstanceDescs = gpu;
	in.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
	D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pre = {};
	dx.device->GetRaytracingAccelerationStructurePrebuildInfo (&in, &pre);
	if (!ensure_scratch (dx.tlasScratch, pre.ScratchDataSizeInBytes))
		return false;
	if (!dx.tlas.res || dx.tlasSize < pre.ResultDataMaxSizeInBytes)
	{
		if (dx.tlas.res)
			dx.frames[dx.frameIndex].garbage.push_back (dx.tlas.res.detach ());
		UINT64 cap = pre.ResultDataMaxSizeInBytes * 2;
		if (!create_buffer (dx.tlas, cap, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
			return false;
		dx.tlasSize = cap;
	}
	D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd = {};
	bd.Inputs = in;
	bd.DestAccelerationStructureData = dx.tlas.res->GetGPUVirtualAddress ();
	bd.ScratchAccelerationStructureData = dx.tlasScratch.res->GetGPUVirtualAddress ();
	dx.cmd->BuildRaytracingAccelerationStructure (&bd, 0, nullptr);
	uav_barrier_all ();
	return true;
}

static void convert_light (const rt_light_t *l, GpuLight &g, const std::vector<UINT> &remap)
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
	static int lightsMapVersion = -1;
	static int remapVersion = -1;
	static std::vector<UINT> remap;
	const GpuMeshRec *world = (rt_scene.world_mesh >= 0 && rt_scene.world_mesh < (int)dx.meshes.size ()) ? &dx.meshes[rt_scene.world_mesh] : nullptr;

	// cpu triangle index -> gpu arena index for emissive lights (world mesh partition order)
	if (world && (remapVersion != world->version || remap.size () != (size_t)rt_scene.meshes[rt_scene.world_mesh]->numtris))
	{
		rt_mesh_t *m = rt_scene.meshes[rt_scene.world_mesh];
		remap.assign (m->numtris, 0);
		UINT pos = 0;
		for (int pass=0 ; pass<3 ; pass++)
			for (int i=0 ; i<m->numtris ; i++)
			{
				int f = m->tris[i].flags;
				int cls = (f & (RT_TF_SKY | RT_TF_LIQUID | RT_TF_NOSHADOW)) ? 2 : ((f & RT_TF_ALPHATEST) ? 1 : 0);
				if (cls != pass) continue;
				remap[i] = world->triOffset + pos++;
			}
		remapVersion = world->version;
		lightsMapVersion = -1;		// emissive light references changed
	}

	UINT64 lightCap = ((UINT64)rt_scene.numstaticlights + MAX_DLIGHTS + 1) * sizeof(GpuLight);
	UINT64 listCap = ((UINT64)(rt_scene.lightlist_capacity > 0 ? rt_scene.lightlist_capacity : 1)) * sizeof(int);
	if (lightsMapVersion != rt_scene.map_version || !dx.lights.res || dx.lights.size < lightCap || !dx.lightlists.res || dx.lightlists.size < listCap)
	{
		std::vector<GpuLight> ls (rt_scene.numstaticlights + MAX_DLIGHTS + 1);
		for (int i=0 ; i<rt_scene.numstaticlights ; i++)
			convert_light (&rt_scene.lights[i], ls[i], remap);
		retire_visible (dx.lights.res);
		if (!create_buffer (dx.lights, lightCap, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON)) return false;
		if (!upload_buffer_range (dx.lights, 0, ls.data (), ls.size () * sizeof(GpuLight), SCENE_READ)) return false;
		ensure_srv_buffer (dx.lights, SLOT_LIGHTS, sizeof(GpuLight));

		retire_visible (dx.lightlists.res);
		if (!create_buffer (dx.lightlists, listCap, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON)) return false;
		if (rt_scene.lightlist_data && rt_scene.lightlist_size > 0)
			if (!upload_buffer_range (dx.lightlists, 0, rt_scene.lightlist_data, (UINT64)rt_scene.lightlist_size * sizeof(int), SCENE_READ)) return false;
		ensure_srv_buffer (dx.lightlists, SLOT_LIGHTLISTS, sizeof(int));
		lightsMapVersion = rt_scene.map_version;
	}

	// dynamic lights (appended after the static ones)
	{
		int ndl = rt_scene.numlights - rt_scene.numstaticlights;
		if (ndl > 0)
		{
			std::vector<GpuLight> dl (ndl);
			for (int i=0 ; i<ndl ; i++)
				convert_light (&rt_scene.lights[rt_scene.numstaticlights + i], dl[i], remap);
			if (!upload_buffer_range (dx.lights, (UINT64)rt_scene.numstaticlights * sizeof(GpuLight), dl.data (), (UINT64)ndl * sizeof(GpuLight), SCENE_READ)) return false;
		}
	}
	// per-frame instance light lists
	if (rt_scene.lightlist_data && rt_scene.frame_lightlist_pos > rt_scene.lightlist_size)
	{
		UINT64 ofs = (UINT64)rt_scene.lightlist_size * sizeof(int);
		UINT64 size = (UINT64)(rt_scene.frame_lightlist_pos - rt_scene.lightlist_size) * sizeof(int);
		if (!upload_buffer_range (dx.lightlists, ofs, rt_scene.lightlist_data + rt_scene.lightlist_size, size, SCENE_READ)) return false;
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
			convert_light (&rt_scene.lights[i], fl[i], remap);
		if (!upload_buffer_range (dx.lights, 0, fl.data (), (UINT64)flameEnd * sizeof(GpuLight), SCENE_READ)) return false;
	}

	return true;
}

// The engine's 8-bit 2D layer into the overlay image: the rows of vid.buffer that were written
// since the last upload (vid_rowdirty: what draws into the buffer marks them, see vid.h), a
// copy for every run of them; all of it for a new image and after a command list with an
// upload in it was thrown away.  (The whole buffer every frame was 8 MB at 3840x2160 for the
// processor to copy and for the bus to carry; in play a frame changes some ten rows of text,
// the crosshair and the status bar when it changes.)
static bool upload_overlay (void)
{
	const UINT w = vid.width, h = vid.height;
	if (!dx.overlay.res || dx.overlay.w != w || dx.overlay.h != h || dx.overlayStale || !vid_rowdirty || vid.rowbytes != w)
	{
		if (!upload_texture (dx.overlay, vid.buffer, w, h, 1, DXGI_FORMAT_R8_UINT))
			return false;
		ensure_srv_texture (dx.overlay, SLOT_OVERLAY, DXGI_FORMAT_R8_UINT);
		if (vid_rowdirty)
			memset (vid_rowdirty, 0, h);
		dx.overlayStale = false;
		return true;
	}
	const UINT pitch = (UINT)align_up (w, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
	bool open = false;
	for (UINT y=0 ; y<h ; )
	{
		if (!vid_rowdirty[y])
		{
			y++;
			continue;
		}
		// a run of rows, with gaps of a few clean rows taken along (fewer copies)
		UINT y1 = y + 1;
		for (UINT k=y1 ; k<h && k<y1+8 ; k++)
			if (vid_rowdirty[k])
				y1 = k + 1;
		while (y1 < h && vid_rowdirty[y1])
		{
			y1++;
			for (UINT k=y1 ; k<h && k<y1+8 ; k++)
				if (vid_rowdirty[k])
					y1 = k + 1;
		}
		void *cpu; D3D12_GPU_VIRTUAL_ADDRESS gpu; ID3D12Resource *src; UINT64 ofs;
		if (!upload_alloc ((UINT64)pitch * (y1 - y), D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, &cpu, &gpu, &src, &ofs))
			return false;
		for (UINT r=y ; r<y1 ; r++)
			memcpy ((byte *)cpu + (size_t)(r - y) * pitch, vid.buffer + (size_t)r * w, w);
		if (!open)
		{
			transition (dx.overlay.res, dx.overlay.state, D3D12_RESOURCE_STATE_COPY_DEST);
			open = true;
		}
		D3D12_TEXTURE_COPY_LOCATION dstl = {}, srcl = {};
		dstl.pResource = dx.overlay.res;
		dstl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		dstl.SubresourceIndex = 0;
		srcl.pResource = src;
		srcl.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		srcl.PlacedFootprint.Offset = ofs;
		srcl.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8_UINT;
		srcl.PlacedFootprint.Footprint.Width = w;
		srcl.PlacedFootprint.Footprint.Height = y1 - y;
		srcl.PlacedFootprint.Footprint.Depth = 1;
		srcl.PlacedFootprint.Footprint.RowPitch = pitch;
		dx.cmd->CopyTextureRegion (&dstl, 0, y, 0, &srcl, nullptr);
		memset (vid_rowdirty + y, 0, y1 - y);
		y = y1;
	}
	if (open)
		transition (dx.overlay.res, dx.overlay.state, SCENE_READ);
	return true;
}

extern "C" void DXR_NewMap (void)
{
	if (!dx.inited)
		return;
	if (dx.frameOpen)
	{
		dx.cmd->Close ();
		dx.frameOpen = false;
		dx.overlayStale = true;
	}
	wait_gpu_idle ();
	fg.havePrev = false;		// frame generation starts over with the new map
	fg.prevFence = 0;
	release_scene ();
	dxr_log ("new map: %i meshes, %i materials", rt_scene.nummeshes, rt_scene.nummats);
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
	// (TEST RTQ_FIXED_SEED: the same random numbers every frame, for comparing pictures)
	static const char *fixedSeed = getenv ("RTQ_FIXED_SEED");
	c.frame = { fixedSeed ? (uint)atoi (fixedSeed) : (uint)dx.frameCounter, (uint)spp, (uint)rt_bounces.value, rt_pathtrace.value > 0 ? 1u : 0u };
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
	c.heap = { SLOT_VERTICES, SLOT_TRIS, SLOT_MESHES, SLOT_INSTANCES };
	c.heap2 = { SLOT_MATERIALS, SLOT_TEXTURES, SLOT_LIGHTS, SLOT_LIGHTLISTS };
	c.heap3 = { SLOT_SURFS, SLOT_LIGHTDATA, cl.worldmodel && cl.worldmodel->lightdata_rgb ? (uint)SLOT_LIGHTDATA_RGB : 0u, SLOT_SKY0 };
	c.heap4 = { SLOT_SKY_SOLID, SLOT_SKY_ALPHA, SLOT_PALETTE, SLOT_OVERLAY };
	int h = dx.histIndex;		// (also the geometry's images by turns, see create_render_targets)
	c.heap5 = { SLOT_COLOR, SLOT_ALBEDO, SLOT_EMISSIVE, (uint)(h ? SLOT_NORMALDEPTH1 : SLOT_NORMALDEPTH0) };
	c.heap6 = { SLOT_WPOS, (uint)(h ? SLOT_OBJID1 : SLOT_OBJID0), (uint)(SLOT_HISTORY0 + h), (uint)(SLOT_HISTORY0 + (h ^ 1)) };
	c.heap7 = { (uint)(SLOT_MOMENTS0 + h), (uint)(SLOT_MOMENTS0 + (h ^ 1)), SLOT_TMP0, SLOT_TMP1 };
	c.heap8 = { SLOT_FINAL, (uint)(h ? SLOT_NORMALDEPTH0 : SLOT_NORMALDEPTH1), (uint)(h ? SLOT_OBJID0 : SLOT_OBJID1), SLOT_WPOS };	// (no shader reads .w)
	int pathtrace = rt_pathtrace.value > 0;
	int temporal = rt_accumulate.value > 0 && (pathtrace || rt_softshadows.value > 0);
	int spatial = rt_denoise.value > 0 && (pathtrace || rt_softshadows.value > 0);
	c.misc = { (uint)(cl.time * 1000.0), (uint)(temporal && dx.historyValid), (uint)spatial, (uint)(pathtrace ? 32 : 12) };
	c.misc2 = { rt_reflections.value > 0 ? 1u : 0u, rt_viewmodel.value > 0 ? 1u : 0u, (cl.worldmodel && cl.worldmodel->lightdata) ? 1u : 0u, (uint)rt_scene.nummats };
	c.sky_avg = { rt_scene.sky.avg[0], rt_scene.sky.avg[1], rt_scene.sky.avg[2], 0 };
	c.warp = { rt_scene.warp ? 1.0f : 0.0f, 3.0f * cam->vh / 200.0f, rt_scene.warp_phase, 0 };
	c.blend_scale = { rt_scene.blend_scale[0], rt_scene.blend_scale[1], rt_scene.blend_scale[2], 0 };
	c.blend_add = { rt_scene.blend_add[0], rt_scene.blend_add[1], rt_scene.blend_add[2], 0 };
	// upscaler: c.fsr stays zero here, the frame that runs the upscaler sets it
	c.heap9 = { SLOT_FSR_COLOR, SLOT_FSR_DEPTH, SLOT_FSR_MOTION, SLOT_FSR_OUT };
	c.heap10 = { SLOT_RASTER_COLOR, SLOT_RASTER_DEPTH, 0, 0 };
	c.raster = { SLOT_VISIBILITY, SLOT_LAYER0, SLOT_LAYER1, SLOT_LAYER2 };		// (the rasterizer's images, rt_mode 3)
	c.fsr_proj = { cam->znear > 0 ? cam->znear : 4.0f, FSR_ZFAR, 0, 0 };
	for (int i=0 ; i<64 ; i++)
	{
		float v = rt_scene.lightstyle[i];
		((float *)&c.lightstyles[i/4])[i&3] = v;
	}
}

static void dispatch_cs (ID3D12PipelineState *pso, const uint *constants4, int w, int h)
{
	dx.cmd->SetPipelineState (pso);
	dx.cmd->SetComputeRoot32BitConstants (2, 4, constants4, 0);
	dx.cmd->Dispatch ((w + 7) / 8, (h + 7) / 8, 1);
}

// An a-trous iteration of the denoiser with the given step: a group filters 8x8 pixels of the
// lattice of the step (denoise.hlsl), so there are step x step groups for every block of 8
// steps by 8 steps.
static void dispatch_atrous (ID3D12PipelineState *pso, const uint *constants4, int w, int h, uint step)
{
	dx.cmd->SetPipelineState (pso);
	dx.cmd->SetComputeRoot32BitConstants (2, 4, constants4, 0);
	dx.cmd->Dispatch (((w + 8 * step - 1) / (8 * step)) * step, ((h + 8 * step - 1) / (8 * step)) * step, 1);
}

static void read_timestamps (UINT slot)
{
	// results of the frame that previously used this slot
	UINT64 *p = nullptr;
	D3D12_RANGE rr = { slot * 4 * sizeof(UINT64), (slot + 1) * 4 * sizeof(UINT64) };
	if (FAILED (dx.queryReadback.res->Map (0, &rr, (void **)&p)) || !p)
		return;
	UINT64 *t = p + slot * 4;
	if (dx.timestampFreq && t[1] > t[0])
	{
		dx.gpuTraceMs = (double)(t[1] - t[0]) * 1000.0 / dx.timestampFreq;
		dx.gpuDenoiseMs = t[2] > t[1] ? (double)(t[2] - t[1]) * 1000.0 / dx.timestampFreq : 0;
		dx.gpuCompositeMs = t[3] > t[2] ? (double)(t[3] - t[2]) * 1000.0 / dx.timestampFreq : 0;
	}
	D3D12_RANGE wr = {0, 0};
	dx.queryReadback.res->Unmap (0, &wr);
}

// Starts recording the frame of the current slot: waits until the GPU finished
// the frame that used the slot before, then recycles what that frame retired.
// Returns false when the device is gone.
static bool begin_frame (void)
{
	FrameRes &f = dx.frames[dx.frameIndex];
	double tw = Sys_FloatTime ();
	if (f.fence && !wait_fence (f.fence, "frame slot"))
		return false;
	dx.slotWaitMs = (Sys_FloatTime () - tw) * 1000.0;
	// only a frame that resolved its queries left times in the slot (the second
	// command list of a frame that went through the neural rendering daemon did not)
	if (dx.slotTimed[dx.frameIndex])
		read_timestamps (dx.frameIndex);
	dx.slotTimed[dx.frameIndex] = false;
	if (dx.ngxTimed[dx.frameIndex])
		ngx_read_time (dx.frameIndex);
	dx.ngxTimed[dx.frameIndex] = false;
	dxr_check_device ("frame start");
	if (COM_CheckParm ("-dxrdebug"))
		dxr_dump_messages ();
	if (dxr_device_lost)
		return false;
	for (auto r : f.garbage) r->Release ();
	f.garbage.clear ();
	f.uploadPos = 0;
	f.alloc->Reset ();
	dx.cmd->Reset (f.alloc, nullptr);
	dx.frameOpen = true;
	ID3D12DescriptorHeap *heaps[] = { dx.heap };
	dx.cmd->SetDescriptorHeaps (1, heaps);
	return true;
}

// submits the open frame, optionally presents it, and moves on to the next slot
static void submit_frame (bool present)
{
	FrameRes &f = dx.frames[dx.frameIndex];
	HRESULT hr = S_OK;
	dx.cmd->Close ();
	dx.frameOpen = false;
	ID3D12CommandList *lists[] = { dx.cmd };
	dx.queue->ExecuteCommandLists (1, lists);
	if (present)
		hr = present_now ('P', 0, false);
	dx.fenceValue++;
	dx.queue->Signal (dx.fence, dx.fenceValue);
	f.fence = dx.fenceValue;
	if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET)
		dxr_check_device ("present");
	dx.frameCounter++;
	dx.frameIndex = (dx.frameIndex + 1) % FRAMES_IN_FLIGHT;
}

static bool write_constants (const FrameConstants &fc)
{
	void *p = nullptr;
	D3D12_RANGE rr = {0, 0};
	if (FAILED (dx.constants[dx.frameIndex].res->Map (0, &rr, &p)) || !p)
		return false;
	memcpy (p, &fc, sizeof(fc));
	dx.constants[dx.frameIndex].res->Unmap (0, nullptr);
	if (&fc != &dx.lastConstants)
		dx.lastConstants = fc;
	dx.haveConstants = true;
	return true;
}

// ---------------------------------------------------------------------------
// neural rendering: the 3D view through a DLSS-NR daemon (rt_nr)
//
// NVIDIA's DLSS 5 neural rendering network needs a GPU runtime of its own: the
// vendor's runs on RTX cards, "DLSS-NR on AMD" on Radeons (it hooks rt_fsr's
// upscaler call), and the open reimplementation dlss-nr-on-intel runs it
// through Vulkan cooperative matrices - on Intel Arc, and with the kernels of its
// Adreno port on a Snapdragon X2's Adreno.  That one is a separate process, a
// daemon that holds the model: a client sends it a finished frame over a named
// pipe and gets the frame back with the network's change applied.
//
// With rt_nr 1 this backend is such a client.  The frame is composited twice:
// first the 3D view alone, tone mapped, without the 2D layer, the underwater
// warp and the palette shift (composite.hlsl, nr.x = 1); that is read back and
// its viewport sent to the daemon; what returns is uploaded and composited again
// under the 2D layer (nr.x = 2).  The network therefore never sees the status
// bar, the console or the statistics, and the game waits for every frame: the
// frame rate is the daemon's.
//
// Protocol (dlss-nr-on-intel, src/layer/nr_daemon.py): one connection a frame;
// 16 bytes of header - 'NRN0', width, height, VkFormat - then width * height * 4
// bytes of pixels, and the same number of bytes come back.  The pipe is
// \\.\pipe\nr_rtquake, or what NR_LAYER_SOCKET names.  Without a daemon the
// view is shown as rendered and the pipe is tried again every two seconds.
// ---------------------------------------------------------------------------
// (The pipe, the settings file and the daemon the game starts are rt/rt_nr.c's, shared
// with the Vulkan backend.  The picture the network is given is the view at the size
// rt_nr_scale says, made by picture.hlsl with the motion of its pixels; what the
// network changed about it is added to the view at full size.)
static struct NrState
{
	std::vector<byte>	answer;			// the pixels as they came back
	double				retryAt = 0;	// no answer: the daemon is tried again after this time
	bool				answering = false;	// the last frame came back
	bool				said = false;	// why there is no answer was printed for this outage
	int					frames = 0;		// frames that came back
	double				ms = 0;			// round trip of the last one
	UINT				pitchIn = 0, pitchMotion = 0;	// rows of the readback buffer
	UINT64				motionOffset = 0;
} nr;

static const char *nr_pipe_name (void)
{
	return NR_PipeName ();
}

// the waits of the exchange present the previous frame's images when they fall due (rt_fg)
static qboolean nr_wait (void *event, unsigned long ms)
{
	return dxr_wait ((HANDLE)event, (DWORD)ms) ? 1 : 0;
}

// the network's picture (nw x nh) with its motion and their readback, and the view with
// the network's change (vw x vh): made again when a size changes
static bool nr_ensure (int nw, int nh, int vw, int vh, bool readback)
{
	auto image = [&](GpuTexture &t, DXGI_FORMAT fmt, int w, int h, UINT uavSlot, UINT srvSlot) -> bool
	{
		t = GpuTexture ();
		if (!create_texture (t, w, h, fmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
			return false;
		make_uav_texture (uavSlot, t.res, fmt);
		if (srvSlot)
		{
			make_srv_texture (srvSlot, t.res, fmt);
			t.srvOf = t.res.get ();
		}
		return true;
	};
	if (!dx.nrIn.res || (int)dx.nrIn.w != nw || (int)dx.nrIn.h != nh)
	{
		wait_gpu_idle ();
		nr.pitchIn = (UINT)align_up ((UINT64)nw * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
		nr.pitchMotion = (UINT)align_up ((UINT64)nw * 8, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
		nr.motionOffset = align_up ((UINT64)nr.pitchIn * nh, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
		if (!image (dx.nrIn, DXGI_FORMAT_R8G8B8A8_UNORM, nw, nh, SLOT_NR_IN_UAV, SLOT_NR_IN)
			|| !image (dx.nrMotion, DXGI_FORMAT_R32G32_FLOAT, nw, nh, SLOT_NR_MOTION_UAV, 0))
		{
			dx.nrIn = GpuTexture ();
			return false;
		}
	}
	// The in-process NVIDIA runtime stays on the GPU. Only a daemon needs
	// staging memory, including when switching providers without resizing.
	if (readback)
	{
		UINT64 bytes = nr.motionOffset + (UINT64)nr.pitchMotion * nh;
		if (!dx.nrReadback.res || dx.nrReadback.size < bytes)
		{
			if (!wait_gpu_idle () || !create_buffer (dx.nrReadback, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST))
				return false;
		}
		nr.answer.resize ((size_t)nw * nh * 4);
	}
	if (!dx.nrPic.res || (int)dx.nrPic.w != vw || (int)dx.nrPic.h != vh)
	{
		wait_gpu_idle ();
		if (!image (dx.nrPic, DXGI_FORMAT_R8G8B8A8_UNORM, vw, vh, SLOT_NRPIC_UAV, SLOT_NRPIC))
			return false;
	}
	return true;
}

// records the copy of an R8G8B8A8 / R32G32 texture into the readback buffer at offset, rows pitch apart
static void nr_copy_readback (GpuTexture &t, DXGI_FORMAT fmt, UINT64 offset, UINT pitch)
{
	D3D12_TEXTURE_COPY_LOCATION dstl = {}, srcl = {};
	dstl.pResource = dx.nrReadback.res;
	dstl.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	dstl.PlacedFootprint.Offset = offset;
	dstl.PlacedFootprint.Footprint.Format = fmt;
	dstl.PlacedFootprint.Footprint.Width = t.w;
	dstl.PlacedFootprint.Footprint.Height = t.h;
	dstl.PlacedFootprint.Footprint.Depth = 1;
	dstl.PlacedFootprint.Footprint.RowPitch = pitch;
	srcl.pResource = t.res;
	srcl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	srcl.SubresourceIndex = 0;
	transition (t.res, t.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
	dx.cmd->CopyTextureRegion (&dstl, 0, 0, 0, &srcl, nullptr);
	transition (t.res, t.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
}

// At shutdown: how many frames went through the daemon, and how many of them it was
// late for.  (A daemon whose output is redirected through a pipe can wait for its own
// log line; a script that starts one has the shell redirect it into a file instead.)
static void nr_summary (void)
{
	NR_Summary (nr.frames);
	nr.frames = 0;
}

// ---------------------------------------------------------------------------
// neural rendering on an RTX card: NVIDIA's own runtime in the frame (rt_nr)
//
// On an NVIDIA GPU rt_nr needs no daemon: rtquake_nvngx.dll (an optional library, see rtquake_nvngx.h)
// loads NVIDIA's DLSS 5 runtime, nvngx_dlssnr.dll, both next to the executable, and
// the network runs in this backend's own command list.  The picture it is given is
// the daemon's (picture.hlsl at rt_nr_scale, with the motion of its pixels, here
// without NaN); its answer goes to dx.ngxOut, and the second picture.hlsl pass adds
// what it changed to the view at full size, as for the daemon.  Nothing is read back
// and the frame is not split: the network costs its GPU time (a few milliseconds on
// an RTX 50) and nothing else.  rt_nr_ngx 0 leaves it out (the daemon or NeuralHub then).
// ---------------------------------------------------------------------------
static struct NgxState
{
	HMODULE				dll = nullptr;
	const rngx_api_t	*api = nullptr;
	int					state = 0;			// 1 = running on this device, -1 = it did not (said), 0 = not tried
	unsigned			w = 0, h = 0;		// the feature's size
	bool				reset = true;		// the next evaluation throws the history away
	double				last = 0;			// when the last picture went through
	int					scene = -1;			// rt_scene.map_version of that picture (a new map: no history)
	int					frames = 0;
	double				ms = 0;				// GPU time of the network, of the last frame whose times came back
	bool				said = false;		// a failed evaluation was reported
} ngx;

static void ngx_log (const char *line)
{
	dxr_log ("%s", line);
}

// rtquake_nvngx.dll and nvngx_dlssnr.dll next to the executable
static bool ngx_files (wchar_t *dir, size_t n)
{
	DWORD	len = GetModuleFileNameW (NULL, dir, (DWORD)n);
	if (!len || len >= n)
		return false;
	wchar_t	*slash = wcsrchr (dir, L'\\');
	if (!slash)
		return false;
	slash[1] = 0;
	std::wstring d (dir);
	return GetFileAttributesW ((d + L"rtquake_nvngx.dll").c_str ()) != INVALID_FILE_ATTRIBUTES
		&& GetFileAttributesW ((d + L"nvngx_dlssnr.dll").c_str ()) != INVALID_FILE_ATTRIBUTES;
}

// Whether rt_nr can run through NVIDIA's runtime: the files are there and the GPU the
// backend uses (or would choose: the one with the most memory) is NVIDIA's, and the
// runtime did not refuse it.  Asked by NR_Provider every frame, so the answers are kept.
extern "C" qboolean NR_NvidiaAvailable (void)
{
	static int files = -1, nvidiaFirst = -1;
	if (ngx.state < 0)
		return false;
	if (files < 0)
	{
		wchar_t dir[MAX_PATH];
		files = ngx_files (dir, MAX_PATH) ? 1 : 0;
	}
	if (!files)
		return false;
	if (dx.inited)
		return dx.vendorId == 0x10DE;
	if (nvidiaFirst < 0)
	{
		nvidiaFirst = 0;
		Com<IDXGIFactory1> f;
		if (SUCCEEDED (CreateDXGIFactory1 (IID_PPV_ARGS (&f))))
		{
			SIZE_T best = 0;
			for (UINT i = 0 ; ; i++)
			{
				Com<IDXGIAdapter1> a;
				if (f->EnumAdapters1 (i, &a) == DXGI_ERROR_NOT_FOUND)
					break;
				DXGI_ADAPTER_DESC1 d;
				a->GetDesc1 (&d);
				if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)
					continue;
				SIZE_T mem = d.DedicatedVideoMemory + d.SharedSystemMemory / 4;	// (as DXR_Init weighs them)
				if (mem > best)
				{
					best = mem;
					nvidiaFirst = d.VendorId == 0x10DE ? 1 : 0;
				}
			}
		}
	}
	return nvidiaFirst > 0;
}

// Loads the bridge and starts the runtime on this device, once.
static bool ngx_start (void)
{
	if (ngx.state)
		return ngx.state > 0;
	ngx.state = -1;
	wchar_t	dir[MAX_PATH];
	if (dx.vendorId != 0x10DE || !ngx_files (dir, MAX_PATH))
		return false;
	ngx.dll = LoadLibraryExW ((std::wstring (dir) + L"rtquake_nvngx.dll").c_str (), NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
	rngx_getapi_fn getApi = ngx.dll ? (rngx_getapi_fn)GetProcAddress (ngx.dll, "RNGX_GetApi") : nullptr;
	ngx.api = getApi ? getApi () : nullptr;
	if (!ngx.api || ngx.api->version != RNGX_API_VERSION)
	{
		dxr_log ("NR: rtquake_nvngx.dll %s: DLSS 5 does not run through NVIDIA's runtime", ngx.dll ? "is of another version" : "could not be loaded");
		ngx_stop ();
		ngx.state = -1;
		return false;
	}
	unsigned r = ngx.api->Init (dx.device, nullptr, dir, ngx_log);
	if (r)
	{
		dxr_log ("NR: NVIDIA's DLSS 5 runtime did not start on %s (0x%08X): rt_nr goes to a daemon or NeuralHub instead", dx.adapterName, r);
		ngx_stop ();
		ngx.state = -1;
		return false;
	}
	D3D12_QUERY_HEAP_DESC qh = {};
	qh.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
	qh.Count = FRAMES_IN_FLIGHT * 2;
	if (FAILED (dx.device->CreateQueryHeap (&qh, IID_PPV_ARGS (&dx.ngxQueries)))
		|| !create_buffer (dx.ngxQueryReadback, FRAMES_IN_FLIGHT * 2 * sizeof(UINT64), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST))
		dx.ngxQueries.reset ();		// (no times, the rest works)
	ngx.state = 1;
	ngx.reset = true;
	return true;
}

static void ngx_stop (void)
{
	if (ngx.api)
		ngx.api->Shutdown ();		// (the GPU is idle: DXR_Shutdown waited)
	if (ngx.dll)
		FreeLibrary (ngx.dll);
	int frames = ngx.frames;
	ngx = NgxState ();
	dx.ngxOut = GpuTexture ();
	dx.ngxQueries.reset ();
	dx.ngxQueryReadback = GpuBuffer ();
	if (frames)
		dxr_log ("NR: %i frames went through NVIDIA's DLSS 5 runtime", frames);
}

static void ngx_read_time (UINT slot)
{
	UINT64 *p = nullptr;
	D3D12_RANGE rr = { slot * 2 * sizeof(UINT64), (slot + 1) * 2 * sizeof(UINT64) };
	if (!dx.ngxQueryReadback.res || FAILED (dx.ngxQueryReadback.res->Map (0, &rr, (void **)&p)) || !p)
		return;
	UINT64 *t = p + slot * 2;
	if (dx.timestampFreq && t[1] > t[0])
		ngx.ms = (double)(t[1] - t[0]) * 1000.0 / dx.timestampFreq;
	D3D12_RANGE wr = {0, 0};
	dx.ngxQueryReadback.res->Unmap (0, &wr);
}

// The settings of the daemon's settings file, as NVIDIA's parameters: rt_nr_profile (the
// daemon's profiles: MLX-DLSS's three styles, "neutral" without the tone change, and
// Hogwarts Legacy's own tuning, dlss-nr-on-intel notes/phase73), rt_nr_intensity and
// rt_nr_detail (which scales the local structure).
static void ngx_settings (rngx_eval_t &e)
{
	float intensity = rt_nr_intensity.value, detail = rt_nr_detail.value;
	intensity = intensity < 0 ? 0 : (intensity > 2 ? 2 : intensity);
	detail = detail < 0 ? 0 : (detail > 2 ? 2 : detail);
	e.intensity = intensity;
	e.style = 0;
	e.localTone = 1.0f;
	e.localStructure = 1.0f;
	e.skinStructure = -1.0f;
	e.autoMask = 0;
	switch ((int)rt_nr_profile.value)
	{
	case 1: e.style = 1; break;				// natural
	case 2: e.style = 2; break;				// cinematic
	case 3: e.localTone = 0.0f; break;		// neutral: the detail, not the tone
	case 4:									// hogwarts
		e.localTone = 0.5f;
		e.localStructure = 0.84f;
		e.skinStructure = 0.27f;
		e.autoMask = 1;
		break;
	}
	e.localStructure *= detail;
}

// Records the network's evaluation of dx.nrIn (with dx.nrMotion) into dx.ngxOut, nw x nh.
// False: no answer this frame (why says so; the view is shown as rendered).
static bool ngx_evaluate (int nw, int nh, const char **why)
{
	if (!dx.ngxOut.res || (int)dx.ngxOut.w != nw || (int)dx.ngxOut.h != nh)
	{
		wait_gpu_idle ();
		dx.ngxOut = GpuTexture ();
		if (!create_texture (dx.ngxOut, nw, nh, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
		{
			dx.ngxOut = GpuTexture ();
			*why = "the network's picture could not be made";
			return false;
		}
	}
	if (ngx.w != (unsigned)nw || ngx.h != (unsigned)nh)
	{
		// the feature for this size; it is made in this frame's list, and the network runs
		// from the next frame on
		unsigned r = ngx.api->Create (dx.cmd, (unsigned)nw, (unsigned)nh, 0);
		if (r)
		{
			dxr_log ("NR: NVIDIA's runtime could not make the network for %ix%i (0x%08X): rt_nr goes to a daemon or NeuralHub instead", nw, nh, r);
			ngx.state = -1;		// (the runtime itself stays loaded until the backend stops)
			*why = "NVIDIA's runtime refused the network";
			return false;
		}
		if (!ngx.w)
			dxr_log ("NR: the 3D view goes through NVIDIA's DLSS 5 runtime %s on %s, %ix%i", ngx.api->RuntimeVersion (), dx.adapterName, nw, nh);
		ngx.w = (unsigned)nw;
		ngx.h = (unsigned)nh;
		ngx.reset = true;
		*why = "the network is being made";
		return false;
	}

	rngx_eval_t e = {};
	e.color = dx.nrIn.res;
	e.motion = dx.nrMotion.res;
	e.output = dx.ngxOut.res;
	e.width = (unsigned)nw;
	e.height = (unsigned)nh;
	e.motionScaleX = e.motionScaleY = 1.0f;		// (picture.hlsl writes them in the picture's pixels)
	// the history goes after a pause (a menu, the console, a load) and on a new map
	double now = Sys_FloatTime ();
	e.reset = ngx.reset || now - ngx.last > 0.5 || ngx.scene != rt_scene.map_version;
	ngx_settings (e);

	transition (dx.nrIn.res, dx.nrIn.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	transition (dx.nrMotion.res, dx.nrMotion.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	transition (dx.ngxOut.res, dx.ngxOut.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	UINT slot = dx.frameIndex;
	if (dx.ngxQueries)
		dx.cmd->EndQuery (dx.ngxQueries, D3D12_QUERY_TYPE_TIMESTAMP, slot * 2);
	unsigned r = ngx.api->Evaluate (dx.cmd, &e);
	if (dx.ngxQueries)
	{
		dx.cmd->EndQuery (dx.ngxQueries, D3D12_QUERY_TYPE_TIMESTAMP, slot * 2 + 1);
		dx.cmd->ResolveQueryData (dx.ngxQueries, D3D12_QUERY_TYPE_TIMESTAMP, slot * 2, 2, dx.ngxQueryReadback.res, slot * 2 * sizeof(UINT64));
		dx.ngxTimed[slot] = true;
	}
	// the list's descriptor heap and root signature are the runtime's now
	ID3D12DescriptorHeap *heaps[] = { dx.heap };
	dx.cmd->SetDescriptorHeaps (1, heaps);
	dx.cmd->SetComputeRootSignature (dx.csRootsig);
	uav_barrier (dx.ngxOut.res);
	transition (dx.nrMotion.res, dx.nrMotion.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	if (r)
	{
		if (!ngx.said)
			dxr_log ("NR: NVIDIA's runtime did not evaluate the network (0x%08X)", r);
		ngx.said = true;
		*why = "NVIDIA's runtime did not evaluate the network";
		return false;
	}
	ngx.said = false;
	ngx.reset = false;
	ngx.last = now;
	ngx.scene = rt_scene.map_version;
	ngx.frames++;
	return true;
}

// ---------------------------------------------------------------------------
// upscaler: AMD FSR through the FFX API (rt_fsr)
//
// With rt_fsr on, the image of the 3D view goes through FSR before the
// composite: the lit G-buffer of the tracer, or the view of the software
// rasterizer (DXR_RenderRasterFrame).  Besides the upscaling itself (render
// resolution -> viewport) the FFX dispatch is the interface that upscaler
// based post processing hooks into: DLSS-NR on AMD takes its color, depth and
// motion vectors from it.
//
// Only the SDK headers are compiled in (dxr/ffx).  The signed DLLs of the FSR
// SDK, amd_fidelityfx_loader_dx12.dll and the upscaler provider it loads
// (amd_fidelityfx_upscaler_dx12.dll), are expected next to the executable;
// without them rt_fsr has no effect.
// ---------------------------------------------------------------------------
static void fsr_message (uint32_t type, const wchar_t *message)
{
	char	buf[512];
	if (!message || !WideCharToMultiByte (CP_ACP, 0, message, -1, buf, sizeof(buf), nullptr, nullptr))
		return;
	buf[sizeof(buf) - 1] = 0;
	dxr_log ("FSR %s: %s", type == FFX_API_MESSAGE_TYPE_ERROR ? "error" : "warning", buf);
}

static bool fsr_load (void)
{
	// the loader of the FSR SDK 2.x, or the single DLL of the FSR 3.1 SDK
	static const wchar_t *names[] = { L"amd_fidelityfx_loader_dx12.dll", L"amd_fidelityfx_dx12.dll" };
	wchar_t	dir[MAX_PATH], path[MAX_PATH + 64];

	if (fsr.tried)
		return fsr.module != nullptr;
	fsr.tried = true;

	DWORD n = GetModuleFileNameW (nullptr, dir, MAX_PATH);
	if (n >= MAX_PATH)
		n = 0;
	while (n > 0 && dir[n-1] != L'\\' && dir[n-1] != L'/')
		n--;
	dir[n] = 0;
	const wchar_t *unusable = nullptr;		// a library that is there but did not load
	DWORD	unusableError = 0;
	for (const wchar_t *name : names)
	{
		swprintf (path, sizeof(path) / sizeof(path[0]), L"%ls%ls", dir, name);
		HMODULE m = LoadLibraryW (path);
		if (!m)
		{
			DWORD err = GetLastError ();
			if (!unusable && GetFileAttributesW (path) != INVALID_FILE_ATTRIBUTES)
			{
				unusable = name;
				unusableError = err;
			}
			continue;
		}
		fsr.CreateContext = (PfnFfxCreateContext)GetProcAddress (m, "ffxCreateContext");
		fsr.DestroyContext = (PfnFfxDestroyContext)GetProcAddress (m, "ffxDestroyContext");
		fsr.Query = (PfnFfxQuery)GetProcAddress (m, "ffxQuery");
		fsr.Dispatch = (PfnFfxDispatch)GetProcAddress (m, "ffxDispatch");
		if (fsr.CreateContext && fsr.DestroyContext && fsr.Query && fsr.Dispatch)
		{
			fsr.module = m;
			dxr_log ("FSR: loaded %ls", name);
			return true;
		}
		FreeLibrary (m);
	}
	if (unusable && unusableError == ERROR_BAD_EXE_FORMAT)
	{
		// the FSR SDK ships x64 DLLs only
#if defined(_M_ARM64)
		dxr_log ("FSR: %ls is an x64 library, which this ARM64 executable cannot load: use rtquake-arm64ec.exe (or the emulated rtquake.exe), rt_fsr has no effect", unusable);
#else
		dxr_log ("FSR: %ls is not a library for this executable's architecture, rt_fsr has no effect", unusable);
#endif
	}
	else if (unusable)
		dxr_log ("FSR: %ls could not be loaded (error %u), rt_fsr has no effect", unusable, (unsigned)unusableError);
	else
		dxr_log ("FSR: amd_fidelityfx_loader_dx12.dll (FSR SDK) not found next to the executable, rt_fsr has no effect");
	return false;
}

// destroys the upscaler context; the GPU must be idle
static void fsr_release (void)
{
	if (fsr.context)
	{
		fsr.DestroyContext (&fsr.context, nullptr);
		fsr.context = nullptr;
	}
	fsr.rw = fsr.rh = fsr.ow = fsr.oh = 0;
	fsr.reset = true;
}

// Makes sure the upscaler context and its textures exist for a render size and
// an output size.  A change of either recreates them, which waits for the GPU.
static bool fsr_ensure (int rw, int rh, int ow, int oh, uint32_t flags)
{
	if (fsr.failed || !fsr_load ())
		return false;
	if (fsr.context && fsr.rw == rw && fsr.rh == rh && fsr.ow == ow && fsr.oh == oh && fsr.flags == flags)
		return true;

	wait_gpu_idle ();
	fsr_release ();

	auto target = [&](GpuTexture &t, UINT slot, DXGI_FORMAT fmt, int w, int h) -> bool
	{
		if (!create_texture (t, w, h, fmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
			return false;
		make_uav_texture (slot, t.res, fmt);
		return true;
	};
	if (!target (dx.fsrColor, SLOT_FSR_COLOR, DXGI_FORMAT_R16G16B16A16_FLOAT, rw, rh)
		|| !target (dx.fsrDepth, SLOT_FSR_DEPTH, DXGI_FORMAT_R32_FLOAT, rw, rh)
		|| !target (dx.fsrMotion, SLOT_FSR_MOTION, DXGI_FORMAT_R16G16_FLOAT, rw, rh)
		|| !target (dx.fsrOut, SLOT_FSR_OUT, DXGI_FORMAT_R16G16B16A16_FLOAT, ow, oh))
	{
		fsr.failed = true;
		return false;
	}

	fsr.backendDesc = {};
	fsr.backendDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12;
	fsr.backendDesc.device = dx.device.get ();
	fsr.upscaleDesc = {};
	fsr.upscaleDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
	fsr.upscaleDesc.header.pNext = &fsr.backendDesc.header;
	fsr.upscaleDesc.flags = flags;
	fsr.upscaleDesc.maxRenderSize.width = (uint32_t)rw;
	fsr.upscaleDesc.maxRenderSize.height = (uint32_t)rh;
	fsr.upscaleDesc.maxUpscaleSize.width = (uint32_t)ow;
	fsr.upscaleDesc.maxUpscaleSize.height = (uint32_t)oh;
	fsr.upscaleDesc.fpMessage = fsr_message;
	ffxReturnCode_t rc = fsr.CreateContext (&fsr.context, &fsr.upscaleDesc.header, nullptr);
	if (rc != FFX_API_RETURN_OK || !fsr.context)
	{
		dxr_log ("FSR: ffxCreateContext failed (code %u), rt_fsr is off", (unsigned)rc);
		fsr.context = nullptr;
		fsr.failed = true;
		return false;
	}
	fsr.rw = rw; fsr.rh = rh; fsr.ow = ow; fsr.oh = oh;
	fsr.flags = flags;
	fsr.reset = true;
	{
		ffxQueryGetProviderVersion q = {};
		q.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
		const char *ver = (fsr.Query (&fsr.context, &q.header) == FFX_API_RETURN_OK && q.versionName) ? q.versionName : "?";
		dxr_log ("FSR: upscaler %s, %ix%i -> %ix%i%s", ver, rw, rh, ow, oh, (flags & FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE) ? ", HDR input" : "");
	}
	return true;
}

// Records the upscaler into the open frame: the inputs (fsr_prep.hlsl; mode 0
// reads the tracer's G-buffer, 1 the uploaded rasterizer view), then the FFX
// dispatch from the render size to the output size.  The compute root
// signature and the frame constants must be bound; they are bound again on
// return, because the upscaler sets its own heaps, signature and pipelines.
static bool fsr_dispatch (int mode, int rw, int rh, int ow, int oh)
{
	uint	k[4] = { (uint)mode, 0, 0, 0 };
	const rt_camera_t *cam = &rt_scene.cam;

	transition (dx.fsrColor.res, dx.fsrColor.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	transition (dx.fsrDepth.res, dx.fsrDepth.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	transition (dx.fsrMotion.res, dx.fsrMotion.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	dispatch_cs (dx.fsrPrepPso, k, rw, rh);
	transition (dx.fsrColor.res, dx.fsrColor.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	transition (dx.fsrDepth.res, dx.fsrDepth.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	transition (dx.fsrMotion.res, dx.fsrMotion.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	transition (dx.fsrOut.res, dx.fsrOut.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

	double now = Sys_FloatTime ();
	float ms = fsr.lastTime > 0 ? (float)((now - fsr.lastTime) * 1000.0) : 16.6f;
	if (ms < 1.0f) ms = 1.0f;
	if (ms > 100.0f) ms = 100.0f;
	fsr.lastTime = now;

	ffxDispatchDescUpscale d = {};
	d.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
	d.commandList = static_cast<ID3D12GraphicsCommandList *> (dx.cmd.get ());
	d.color = ffxApiGetResourceDX12 (dx.fsrColor.res, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	d.depth = ffxApiGetResourceDX12 (dx.fsrDepth.res, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	d.motionVectors = ffxApiGetResourceDX12 (dx.fsrMotion.res, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	d.output = ffxApiGetResourceDX12 (dx.fsrOut.res, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
	d.jitterOffset.x = 0;				// the view is not jittered
	d.jitterOffset.y = 0;
	d.motionVectorScale.x = 1;			// motion vectors are in render pixels
	d.motionVectorScale.y = 1;
	d.renderSize.width = (uint32_t)rw;
	d.renderSize.height = (uint32_t)rh;
	d.upscaleSize.width = (uint32_t)ow;
	d.upscaleSize.height = (uint32_t)oh;
	d.enableSharpening = false;
	d.sharpness = 0;
	d.frameTimeDelta = ms;
	d.preExposure = 1.0f;
	d.reset = fsr.reset;
	d.cameraNear = cam->znear > 0 ? cam->znear : 4.0f;
	d.cameraFar = FSR_ZFAR;
	d.cameraFovAngleVertical = 2.0f * atanf (cam->tany);
	d.viewSpaceToMetersFactor = 0.0254f;	// a Quake unit is about an inch
	d.flags = 0;
	ffxReturnCode_t rc = fsr.Dispatch (&fsr.context, &d.header);

	ID3D12DescriptorHeap *heaps[] = { dx.heap };
	dx.cmd->SetDescriptorHeaps (1, heaps);
	dx.cmd->SetComputeRootSignature (dx.csRootsig);
	dx.cmd->SetComputeRootConstantBufferView (0, dx.constants[dx.frameIndex].res->GetGPUVirtualAddress ());

	if (rc != FFX_API_RETURN_OK)
	{
		dxr_log ("FSR: ffxDispatch failed (code %u), rt_fsr is off", (unsigned)rc);
		fsr.failed = true;
		return false;
	}
	fsr.reset = false;
	uav_barrier (dx.fsrOut.res);
	return true;
}

// Console output can re-enter the screen update while the backend is in the
// middle of a frame (Con_Printf redraws the console as long as no map is up);
// the nested update is skipped.
static bool dxr_busy = false;
struct BusyScope
{
	BusyScope () { dxr_busy = true; }
	~BusyScope () { dxr_busy = false; }
};

// A frame whose uploads or acceleration structure builds failed must not reach
// the GPU: it would trace against structures that were never built.  It is
// dropped together with the scene state, which the next frame builds again;
// when that keeps failing the backend gives up and the CPU tracer takes over.
static void abort_frame (const char *why)
{
	dx.cmd->Close ();
	dx.frameOpen = false;
	dx.overlayStale = true;		// (an upload of the 2D layer may have been in the list)
	wait_gpu_idle ();
	release_scene ();
	dx.failedFrames++;
	dxr_log ("frame dropped: %s failed (%i in a row)", why, dx.failedFrames);
	if (dx.failedFrames >= 3 && !dxr_device_lost)
	{
		dxr_log ("giving up on DXR (use rt_mode 1)");
		dxr_device_lost = true;
		Cvar_SetValue ("rt_mode", 1);
	}
}

// ---------------------------------------------------------------------------
// frame generation (rt_fg)
//
// With rt_fg 1 the display gets two pictures for every frame the renderer
// makes: first a generated one, the 3D view as it was half way between the
// previous frame and this one (fg.hlsl), then, half a frame time later, the
// frame itself.  A path traced frame takes 40 to 80 ms here, and so does a
// frame that goes through the neural rendering daemon; what is shown moves
// twice as smoothly.  The price: a frame is seen half a frame time later than
// without, and the generated picture is made of the two frames' pictures and
// geometry, not rendered.
//
// The pictures.  A frame's picture is its 3D view as it is displayed, without
// the 2D layer, the underwater warp and the palette shift (the composite's nr
// mode 1, or what came back from the daemon); its geometry is written by
// fg.hlsl.  Both are kept for one frame.  The generated picture and the
// frame's own are then composited under the 2D layer like the network's
// picture (nr mode 2), the generated one with the warp phase and the palette
// shift half way.  These passes take constants of their own from the frame's
// upload ring (bind_constants).
//
// The presentation.  Both images are finished at the end of the frame's work
// on the GPU, and both are presented right away; the swap chain is told how
// long the first one stays.  A back buffer can only be written while it is the
// current one, so each image is copied into its buffer by a small command list
// of its own (the aux lists):
//
//   frame N:  ... trace, pictures, composites ...     the frame's list, no present
//             wait for frame N-1 (fg_throttle)
//             copy the generated image -> back buffer, Present (n)
//             copy the frame's own image -> the next back buffer, Present (1)
//
// The sync interval of a present is, in the flip model, the time its image
// stays on the screen at least, in refresh periods of the display.  n is half
// the frame time, so the display shows the generated frame for n periods, then
// the frame, and when the GPU has finished the next frame, its generated
// frame.  The timing is the swap chain's and exact to the vertical blank.
// (-fgprobewait shows it: two images a frame, n periods apart.)
//
// (A Present is an entry in the command queue like a command list: it takes
// effect when the GPU has done what was submitted before it.  Presenting the
// frame's own image later, from a timer, does not work for that reason: by
// then the next frame's list is in the queue, the image comes out behind it,
// together with that frame's generated one, and is never seen.  -fgprobe
// measures this.)
//
// The frame time is the smoothed time between rendered frames, and frames are
// only generated while it is at least two refresh periods: above that rate
// there is no room for a picture between two frames.  Two images are never
// handed to the display closer than a refresh period (see create_swapchain for
// what Qualcomm's display driver does with that): every present of this path
// waits its turn behind the one before it.
// ---------------------------------------------------------------------------
static void fg_reset (void)
{
	HANDLE tm = fg.timer;		// lives as long as the process
	fg.~FgState ();
	new (&fg) FgState ();
	fg.timer = tm;
}

// Makes sure the pictures and the geometry exist for a viewport and a render
// size, and images for as many generated frames as a frame can get; a change of
// any of that makes them again and starts without a previous frame.
static bool fg_ensure (int vw, int vh, int gw, int gh, int finals)
{
	if (fg.failed || !dx.fgPso)
		return false;
	if (fg.pic[0].res && fg.vw == vw && fg.vh == vh && fg.gw == gw && fg.gh == gh && fg.numFinal >= finals)
		return true;

	wait_gpu_idle ();		// nothing in flight reads the old images or their descriptors
	auto image = [&](GpuTexture &t, DXGI_FORMAT fmt, int w, int h, UINT srvSlot, UINT uavSlot) -> bool
	{
		t = GpuTexture ();
		if (!create_texture (t, w, h, fmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
			return false;
		make_uav_texture (uavSlot, t.res, fmt);
		if (srvSlot)
		{
			make_srv_texture (srvSlot, t.res, fmt);
			t.srvOf = t.res.get ();
		}
		return true;
	};
	bool ok = true;
	for (int i=0 ; i<2 && ok ; i++)
		ok = image (fg.pic[i], DXGI_FORMAT_R8G8B8A8_UNORM, vw, vh, SLOT_FG_PIC0 + i, SLOT_FG_PIC0_UAV + i)
			&& image (fg.geo[i], DXGI_FORMAT_R32G32_FLOAT, gw, gh, SLOT_FG_GEO0 + i, SLOT_FG_GEO0_UAV + i);
	ok = ok && image (fg.mid, DXGI_FORMAT_R8G8B8A8_UNORM, vw, vh, SLOT_FG_MID, SLOT_FG_MID_UAV);
	for (int i=0 ; i<FG_MAX_GENERATED ; i++)
	{
		if (i < finals)
			ok = ok && image (fg.final[i], DXGI_FORMAT_R8G8B8A8_UNORM, dx.width, dx.height, 0, SLOT_FG_FINAL + i);
		else
			fg.final[i] = GpuTexture ();
	}
	fg.numFinal = ok ? finals : 0;
	if (!ok)
	{
		dxr_log ("frame generation: its images could not be created, rt_fg is off");
		fg.failed = true;
		return false;
	}
	fg.vw = vw; fg.vh = vh; fg.gw = gw; fg.gh = gh;
	fg.havePrev = false;
	return true;
}

// Binds a copy of the constants for the passes recorded next.  The frame slot's own
// buffer (write_constants) is read when the GPU executes the list, so all passes of a
// list see what was written last; a pass that needs constants of its own takes them
// from the frame's upload ring.
static bool bind_constants (const FrameConstants &fc)
{
	void *cpu; D3D12_GPU_VIRTUAL_ADDRESS gpu;
	if (!upload_alloc (align_up (sizeof(fc), 256), 256, &cpu, &gpu, nullptr, nullptr))
		return false;
	memcpy (cpu, &fc, sizeof(fc));
	dx.cmd->SetComputeRootConstantBufferView (0, gpu);
	return true;
}

// a small command list outside the frame slots
static bool aux_begin (void)
{
	auto &a = dx.aux[dx.auxNext];
	if (a.fence && !wait_fence (a.fence, "present list"))
		return false;
	a.alloc->Reset ();
	dx.cmd->Reset (a.alloc, nullptr);
	return true;
}

static UINT64 aux_submit (void)
{
	dx.cmd->Close ();
	ID3D12CommandList *lists[] = { dx.cmd };
	dx.queue->ExecuteCommandLists (1, lists);
	dx.fenceValue++;
	dx.queue->Signal (dx.fence, dx.fenceValue);
	dx.aux[dx.auxNext].fence = dx.fenceValue;
	dx.auxNext = (dx.auxNext + 1) % AUX_LISTS;
	return dx.fenceValue;
}

// Copies a finished, window sized image into the current back buffer with a list of
// its own.  Returns the fence value that says the copy is done, 0 when it failed.
static UINT64 copy_to_backbuffer (GpuTexture &image)
{
	if (!aux_begin ())
		return 0;
	UINT bb = dx.swapchain->GetCurrentBackBufferIndex ();
	D3D12_RESOURCE_STATES bbstate = D3D12_RESOURCE_STATE_PRESENT;
	transition (dx.backbuffers[bb], bbstate, D3D12_RESOURCE_STATE_COPY_DEST);
	transition (image.res, image.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
	dx.cmd->CopyResource (dx.backbuffers[bb], image.res);
	transition (dx.backbuffers[bb], bbstate, D3D12_RESOURCE_STATE_PRESENT);
	transition (image.res, image.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	return aux_submit ();
}

static DWORD WINAPI probe_thread (void *)
{
	LONG next = 0;			// the call whose fence is watched
	bool armed = false;
	while (!probe.stop)
	{
		if (!armed && next < probe.numCalls)
		{
			dx.fence->SetEventOnCompletion (probe.calls[next].queued, probe.fenceEvent);
			armed = true;
		}
		HANDLE hs[3] = { probe.fenceEvent, probe.wake, probe.latency };
		DWORD r = WaitForMultipleObjects (probe.latency ? 3 : 2, hs, FALSE, 100);
		double now = probe_now ();
		if (r == WAIT_OBJECT_0 && armed)
		{
			probe.drained[next++] = now;
			probe.numDrained = next;
			armed = false;
		}
		else if (r == WAIT_OBJECT_0 + 2)
		{
			LONG i = probe.numSignals;
			if (i < PresentProbe::MAX)
			{
				probe.signals[i] = now;
				probe.numSignals = i + 1;
			}
		}
	}
	return 0;
}

static void probe_start (bool waitable)
{
	probe.latency = waitable ? dx.latency : nullptr;		// (the swap chain's, see create_swapchain)
	probe_now ();
	probe.wake = CreateEvent (nullptr, FALSE, FALSE, nullptr);
	probe.fenceEvent = CreateEvent (nullptr, FALSE, FALSE, nullptr);
	probe.stop = 0;
	probe.numCalls = 0;
	probe.numDrained = 0;
	probe.numSignals = 0;
	probe.thread = CreateThread (nullptr, 0, probe_thread, nullptr, 0, nullptr);
	dxr_log ("present probe: on%s", probe.latency ? " (the swap chain has a frame latency waitable object, latency 1)" : "");
}

// The summary: the images handed over, the refresh periods each was to stay (its sync
// interval; 0: until the next one, at once where the swap chain flips immediately), and
// how long after its Present the queue had finished what was submitted before it.
static void probe_summary (LONG n, LONG nd)
{
	if (n < 2)
		return;
	int hist[6] = {0}, numG = 0, numR = 0;
	double sumG = 0, sumR = 0, drain = 0, drainMax = 0;
	for (LONG i=0 ; i<n ; i++)
	{
		const PresentProbe::Call &c = probe.calls[i];
		hist[c.sync > 5 ? 5 : c.sync]++;
		if (c.kind == 'G') { sumG += c.sync; numG++; }
		else if (c.kind == 'R') { sumR += c.sync; numR++; }
		if (i < nd)
		{
			double d = probe.drained[i] - c.end;
			drain += d;
			if (d > drainMax) drainMax = d;
		}
	}
	double t = probe.calls[n - 1].begin - probe.calls[0].begin;
	dxr_log ("present probe: %i images handed over in %.1f s (%.1f a second); when they came on the screen a window cannot know (the frame statistics are the compositor's)",
		(int)n, t, t > 0 ? (n - 1) / t : 0.0);
	dxr_log ("present probe: an image was to stay 1 refresh period %i times, 2: %i, 3: %i, 4: %i, until the next one: %i", hist[1], hist[2], hist[3], hist[4] + hist[5], hist[0]);
	if (numG || numR)
		dxr_log ("present probe: a generated frame was to stay %.2f periods on average (%i), a frame after generated ones %.2f (%i)",
			numG ? sumG / numG : 0.0, numG, numR ? sumR / numR : 0.0, numR);
	if (nd > 0)
		dxr_log ("present probe: the queue was through with what came before a Present %.2f ms after it on average, %.1f ms at most",
			drain * 1000.0 / (nd < n ? nd : n), drainMax * 1000.0);
}

// stops the probe and prints what it saw
static void probe_stop (void)
{
	if (!probe.thread)
		return;
	Sleep (50);			// (the queue gets to the last presents' fences)
	probe.stop = 1;
	SetEvent (probe.wake);
	WaitForSingleObject (probe.thread, 2000);
	CloseHandle (probe.thread);
	probe.thread = nullptr;
	LONG n = probe.numCalls, nd = probe.numDrained, ns = probe.numSignals;
	double t0 = n ? probe.calls[0].begin : 0;
	dxr_log ("present probe: %i presents, %i fences seen, %i signals of the waitable object", (int)n, (int)nd, (int)ns);
	probe_summary (n, nd);
	// rt_log: per present its kind and sync interval, the time of the call (ms), how long
	// it took, and how long after it the queue had finished what was submitted before it
	if (rt_log.value > 0)
	{
		for (LONG i=0 ; i<n ; i+=8)
		{
			char line[700];
			int pos = 0;
			for (LONG k=i ; k<i+8 && k<n ; k++)
			{
				const PresentProbe::Call &c = probe.calls[k];
				pos += snprintf (line + pos, sizeof(line) - pos, "%c%i %.1f %.1f %.1f | ", c.kind, (int)c.sync, (c.begin - t0) * 1000.0, (c.end - c.begin) * 1000.0, k < nd ? (probe.drained[k] - c.end) * 1000.0 : -1.0);
			}
			dxr_log ("probe calls %i: %s", (int)i, line);
		}
		for (LONG i=0 ; i<ns ; i+=12)
		{
			char line[700];
			int pos = 0;
			for (LONG k=i ; k<i+12 && k<ns ; k++)
				pos += snprintf (line + pos, sizeof(line) - pos, "%.1f ", (probe.signals[k] - t0) * 1000.0);
			dxr_log ("probe signals %i: %s", (int)i, line);
		}
	}
	CloseHandle (probe.wake);
	CloseHandle (probe.fenceEvent);
	probe.latency = probe.wake = probe.fenceEvent = nullptr;
}

// Every present of the backend.  stay: the image stays on the screen for that many
// refresh periods of the display at least (the swap chain's sync interval, up to 4)
// and comes on when the one before it has had its time.  0: it takes the place of
// the one before it at the next vertical blank and gives way to a newer one - or
// comes on at once, where the swap chain was made for immediate flips (see
// want_tearing).  queued: one of the images of a frame with frame generation, which
// are handed over together and wait their turn in the swap chain.
static HRESULT present_now (char kind, UINT stay, bool queued)
{
	UINT sync = stay > 4 ? 4 : stay;
	// vid_vsync, and what follows frames that went through frame generation: an image
	// that takes the place of one still waiting in the swap chain would be a second flip
	// in a refresh period
	if (!sync && (vid_vsync.value > 0 || Sys_FloatTime () < fg.syncUntil))
		sync = 1;
	// A swap chain whose Present does not wait (rt_fg 2 and 3): what a plain one does for a
	// frame that waits its turn, hold the renderer back while three are waiting, is done
	// here.  (Not for the images of frame generation: fg_throttle paces those.)
	if (sync && !queued && dx.latency && !probe.thread)
		WaitForSingleObject (dx.latency, 100);
	double t0 = probe.thread ? probe_now () : 0;
	HRESULT hr = dx.swapchain->Present (sync, (!sync && dx.tearing && !queued) ? DXGI_PRESENT_ALLOW_TEARING : 0);
	dx.lastPresent = Sys_FloatTime ();
	dxr_images_presented++;
	if (probe.thread && probe.numCalls < PresentProbe::MAX)
	{
		PresentProbe::Call &c = probe.calls[probe.numCalls];
		c.kind = kind;
		c.sync = (char)sync;
		c.begin = t0;
		c.end = probe_now ();
		dx.fenceValue++;
		dx.queue->Signal (dx.fence, dx.fenceValue);
		c.queued = dx.fenceValue;
		probe.numCalls = probe.numCalls + 1;
		SetEvent (probe.wake);
	}
	return hr;
}

// notes when the GPU has finished the previous frame (rt_fg); called around the waits
static void fg_note (void)
{
	if (fg.prevFence && fg.prevDone == 0 && dx.fence && dx.fence->GetCompletedValue () >= fg.prevFence)
		fg.prevDone = Sys_FloatTime ();
}

// Waits for an event, at most ms milliseconds.  True: it was signaled.
static bool dxr_wait (HANDLE h, DWORD ms)
{
	fg_note ();
	bool signaled = WaitForSingleObject (h, ms) == WAIT_OBJECT_0;
	fg_note ();
	return signaled;
}

// The pace of the frames (rt_fg).  A frame's images are presented when the frame before
// it has had its time: the frame waits here until the GPU has finished that one, and
// then for half the frame time, which is when that frame's own image comes on.  So one
// list waits behind the one the GPU works on (it never idles), and no more than one
// (what is shown is not older than it has to be).  A frame the GPU finishes meanwhile
// ends the wait: the frames come faster than expected.  Returns the time waited.
static double fg_throttle (UINT64 thisFence)
{
	double t0 = Sys_FloatTime ();
	if (!fg.prevFence)
		return 0;
	while (!dxr_device_lost)
	{
		fg_note ();
		double now = Sys_FloatTime ();
		if (now - t0 > 1.0 || dx.fence->GetCompletedValue () >= thisFence)
			break;
		HANDLE hs[2];
		DWORD n = 0, ms = 50;
		if (fg.prevDone == 0)
		{
			// until the GPU has finished the previous frame
			if (SUCCEEDED (dx.fence->SetEventOnCompletion (fg.prevFence, dx.fenceEvent)))
				hs[n++] = dx.fenceEvent;
		}
		else
		{
			// ... and for half its frame time from then on, or until this frame is done
			double left = fg.prevDone + fg.prevGap - now;
			if (left <= 0)
				break;
			if (SUCCEEDED (dx.fence->SetEventOnCompletion (thisFence, dx.fenceEvent)))
				hs[n++] = dx.fenceEvent;
			if (fg.timer)
			{
				LARGE_INTEGER li;
				li.QuadPart = -(LONGLONG)(left * 1e7) - 1;		// relative, in 100 ns
				SetWaitableTimer (fg.timer, &li, 0, nullptr, nullptr, FALSE);
				hs[n++] = fg.timer;
			}
			else if ((DWORD)(left * 1000.0) + 1 < ms)
				ms = (DWORD)(left * 1000.0) + 1;
		}
		if (n)
			WaitForMultipleObjects (n, hs, FALSE, ms);
		else
			Sleep (1);
	}
	return Sys_FloatTime () - t0;
}

static void fg_mat_mul (const float a[3][4], const float b[3][4], float4 *rows)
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

// How every entity moved between the previous frame and this one, for the generated
// picture (GpuFgMotion by object id), recorded into the open list; remembers this
// frame's transforms for the next.  Returns the number of table entries, 0 when
// nothing is known to move but the camera.
static UINT fg_motion_table (bool wanted)
{
	int		frame = rt_scene.framecount, maxEnt = 0;

	for (int i=0 ; i<rt_scene.numinsts ; i++)
	{
		int e = rt_scene.insts[i].entity;
		if (e >= 1 && e + 1 < GFG_MAX_OBJECTS && e > maxEnt)
			maxEnt = e;
	}
	if (maxEnt == 0)
		return 0;
	if (fg.xf.size () < (size_t)maxEnt + 1)
	{
		FgState::Xf none = {};
		none.frame = -1;
		fg.xf.resize ((size_t)maxEnt + 1, none);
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
		FgState::Xf &p = fg.xf[e];
		if (wanted && p.frame == frame - 1 && memcmp (p.m, in->xform, sizeof(p.m)) != 0)
		{
			// an entity that jumped (a teleport, an entity number used anew) did not move there
			float d0 = in->xform[0][3] - p.m[0][3], d1 = in->xform[1][3] - p.m[1][3], d2 = in->xform[2][3] - p.m[2][3];
			if (d0 * d0 + d1 * d1 + d2 * d2 < 256.0f * 256.0f)
			{
				GpuFgMotion &m = table[(size_t)e + 1];
				fg_mat_mul (p.m, in->inv, &m.ba0);
				fg_mat_mul (in->xform, p.inv, &m.ab0);
				any = true;
			}
		}
		memcpy (p.m, in->xform, sizeof(p.m));
		memcpy (p.inv, in->inv, sizeof(p.inv));
		p.frame = frame;
	}
	if (!any)
		return 0;
	if (!upload_buffer (fg.motion, table.data (), table.size () * sizeof(GpuFgMotion), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE))
		return 0;
	ensure_srv_buffer (fg.motion, SLOT_FG_MOTION, sizeof(GpuFgMotion));
	return (UINT)table.size ();
}

// one line about frame generation for rt_info and the on-screen statistics
extern "C" void DXR_FrameGenInfo (char *buf, int size)
{
	if (!dx.inited || rt_fg.value <= 0)
		snprintf (buf, size, "off");
	else if (!dx.fgPso || fg.failed)
		snprintf (buf, size, "not available");
	else if (!fg.active)
	{
		// frames that come faster than every second refresh of the display need none between them
		const double refresh = dx.presentInterval / 1.05;
		if (fg.interval > 0)
			snprintf (buf, size, "on, idle: %.0f frames a second rendered, it starts below %.0f (2 refresh periods a frame)", 1.0 / fg.interval, 1.0 / (2.1 * refresh));
		else
			snprintf (buf, size, "on, idle");
	}
	else
		snprintf (buf, size, "on: %.0f frames a second rendered, %.0f shown", 1.0 / fg.interval, fg.lastImages / fg.interval);
}

// rt_fg asks for a swap chain of the other kind than the one there is (see
// create_swapchain): the backend has to be shut down and started again
extern "C" qboolean DXR_NeedsRestart (void)
{
	return dx.inited && !dxr_device_lost && (rt_fg.value >= 2) != dx.manyImages;
}

// how many images the backend has handed to the display so far
extern "C" int DXR_ImagesPresented (void)
{
	return dxr_images_presented;
}

// The scene of this frame on the GPU: materials and the static buffers when the map
// changed, the meshes the frame's instances use, the instance records and the lights, and
// for the tracer the acceleration structures (the rasterizer draws the triangles from the
// same buffers and needs none).  Returns what failed, or nullptr.
static const char *upload_scene (bool drawn)
{
	std::vector<int> toBuild;
	if (dx.uploadedMapVersion != rt_scene.map_version || dx.cpuMeshes.empty ())
	{
		if (!upload_materials ()) return "material upload";
		if (!upload_static_scene ()) return "static scene upload";
		dx.uploadedMapVersion = rt_scene.map_version;
	}
	else if (rt_scene.nummats != (int)dx.textures.size ())
	{
		if (!upload_materials ()) return "material upload";
	}
	dx.flamesFrame = false;
	for (int i=0 ; i<rt_scene.numinsts ; i++)
	{
		int mi = rt_scene.insts[i].mesh;
		bool nb = false;
		if (mi < 0 || !rt_scene.meshes[mi])
			continue;
		if (!build_mesh (mi, nb))
			continue;
		if (rt_scene.meshes[mi]->flags & RT_MESH_FLAME)
		{	// (no ray meets a flame's volume: no structure for it, and none in the scene's)
			dx.meshes[mi].dynHas[0] = dx.meshes[mi].dynHas[1] = false;
			dx.flamesFrame = true;
			continue;
		}
		if (nb)
			toBuild.push_back (mi);
	}
	if (!upload_arenas ()) return "geometry upload";
	if (!drawn)
	{
		for (size_t k=0 ; k<toBuild.size () ; k++)
			if (!build_mesh_blas (toBuild[k], rt_scene.meshes[toBuild[k]]->dynamic != 0))
				return "bottom level structure build";
		process_compactions ();
	}
	if (!upload_instances (drawn)) return "instance upload";
	if (!drawn && !build_tlas ()) return "top level structure build";
	if (!upload_lights ()) return "light upload";
	return nullptr;
}

// The GPU address the root's t0 gets: the scene's acceleration structure (a frame of the
// rasterizer has none, and nothing it runs traces)
static D3D12_GPU_VIRTUAL_ADDRESS tlas_address (void)
{
	return dx.tlas.res ? dx.tlas.res->GetGPUVirtualAddress () : 0;
}

// DLSS 5 through NeuralHub (rt_nr where no daemon runs, see rt/rt_nr.c): the mod runs
// NVIDIA's network inside the frame's own command list, at the upscaler's dispatch, so the
// view goes through the upscaler (FSR at the render size when rt_fsr is off)
static bool nr_through_upscaler (void)
{
	return NR_Provider () == NR_PROVIDER_NEURALHUB;
}

// says once (while rt_nr stays on) that DLSS 5 runs through NeuralHub, or why it does not
static void nr_hub_message (bool hub, bool ok, int rw, int rh, int ow, int oh)
{
	static bool hubSaid, noFsrSaid;
	if (rt_nr.value <= 0)
		hubSaid = noFsrSaid = false;
	if (hub && ok && !hubSaid)
		dxr_log ("NR: DLSS 5 runs through NeuralHub (DLSS-NR on AMD): no daemon here, the network runs in the upscaler's dispatch of every frame (%ix%i -> %ix%i)", rw, rh, ow, oh);
	else if (hub && !ok && !noFsrSaid)
		dxr_log ("NR: NeuralHub is loaded, but the upscaler it hooks could not be started (amd_fidelityfx_loader_dx12.dll beside the executable): no DLSS 5");
	hubSaid |= hub && ok;
	noFsrSaid |= hub && !ok;
}

// The render size as a fraction of the view: rt_dxr_scale, and with DLSS 5 through NeuralHub
// at most rt_nr_scale.  NeuralHub runs the network on the picture the upscaler gets, at the
// render size, and the network costs what its pixels cost: rt_nr_scale, the size of the
// picture the network is given, is that size (the upscaler takes it to the view's).
static float render_scale (void)
{
	float s = rt_dxr_scale.value > 0 ? rt_dxr_scale.value : 1.0f;
	if (nr_through_upscaler ())
	{
		float n = rt_nr_scale.value < 0.25f ? 0.25f : (rt_nr_scale.value > 1.0f ? 1.0f : rt_nr_scale.value);
		if (n < s)
			s = n;
	}
	return s;
}

// Whether this frame's view goes through the upscaler: rt_fsr, or DLSS 5 through NeuralHub.
// Sets dx.nrHub for DXR_Present, which then leaves the daemon alone.
static bool upscaler_for_frame (int rw, int rh, int ow, int oh)
{
	bool hub = nr_through_upscaler ();
	dx.nrHub = false;
	nr_hub_message (false, false, 0, 0, 0, 0);		// (rt_nr off: what is said is said again next time)
	if (rt_fsr.value <= 0 && !hub)
	{
		fsr.failed = false;		// switching rt_fsr off and on tries again
		return false;
	}
	bool ok = fsr_ensure (rw, rh, ow, oh, FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_AUTO_EXPOSURE);
	nr_hub_message (hub, ok, rw, rh, ow, oh);
	dx.nrHub = hub && ok;
	return ok;
}

// ---------------------------------------------------------------------------
// The flames (rt_flame, rt/rt_flame.c): their volumes into dx.flameAcc and dx.flameSpan
// (flame_ps adds up the light along the view's rays, against the view's depth), then into
// the view (flame_resolve, with the heat haze): the emissive image, or a lean frame's lit
// color.  After the view is shaded and denoised, before anything else reads it.  The frame
// constants must be written; the compute root signature is set again afterwards.
// ---------------------------------------------------------------------------
static bool flames_this_frame (void)
{
	return dx.flamesFrame && dx.flamePso && dx.flameResolvePso && rt_scene.flames;
}

// (drawn: a frame of the rasterizer, whose depth buffer is the view's depth for flame_ps;
// volumes: the volumes alone, into flameAcc and flameSpan, for the lean frame's one pass,
// which adds their light itself (finalPso): *volumes gets the rectangle, x1 = 0 for none)
static bool record_flames (bool lean, int rw, int rh, bool drawn, int *volumes = nullptr)
{
	struct FlameArgs { UINT inst, triBase; float strength; UINT depth; float sphere[4]; };
	struct FlameResolve { UINT lean; float haze, time, thick; UINT acc, span, origin, end; };

	// the part of the view the flames can cover: drawn, resolved and copied there alone
	int rect[4];
	if (volumes)
		volumes[0] = volumes[1] = volumes[2] = volumes[3] = 0;
	if (!RT_FlameScreenRect (rw, rh, rect))
		return true;			// (no flame in front of the camera)
	const D3D12_RECT box = { rect[0], rect[1], rect[2], rect[3] };
	if (!ensure_flame_targets (rw, rh))
		return false;
	uav_barrier_all ();			// (the view's depth is read)
	if (drawn)
		transition (dx.drawZ.res, dx.drawZ.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
	D3D12_CPU_DESCRIPTOR_HANDLE rtv[2];
	rtv[0] = dx.rtvHeap->GetCPUDescriptorHandleForHeapStart ();
	rtv[0].ptr += 4 * (SIZE_T)dx.rtvInc;
	rtv[1] = rtv[0];
	rtv[1].ptr += dx.rtvInc;
	transition (dx.flameAcc.res, dx.flameAcc.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
	transition (dx.flameSpan.res, dx.flameSpan.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
	const float clearAcc[4] = { 0, 0, 0, 0 }, clearSpan[4] = { 65504.0f, 0, 0, 0 };
	dx.cmd->ClearRenderTargetView (rtv[0], clearAcc, 1, &box);
	dx.cmd->ClearRenderTargetView (rtv[1], clearSpan, 1, &box);
	dx.cmd->OMSetRenderTargets (2, rtv, FALSE, nullptr);
	dx.cmd->SetGraphicsRootSignature (dx.rootsig);
	dx.cmd->SetGraphicsRootConstantBufferView (0, dx.constants[dx.frameIndex].res->GetGPUVirtualAddress ());
	dx.cmd->SetGraphicsRootShaderResourceView (1, tlas_address ());
	D3D12_VIEWPORT vp = { 0, 0, (float)rw, (float)rh, 0, 1 };
	dx.cmd->RSSetViewports (1, &vp);
	dx.cmd->RSSetScissorRects (1, &box);
	dx.cmd->IASetPrimitiveTopology (D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	dx.cmd->SetPipelineState (dx.flamePso);
	for (int i=0 ; i<rt_scene.numinsts ; i++)
	{
		const rt_instance_t *in = &rt_scene.insts[i];
		if (!(in->mask & RT_MASK_FLAME) || in->mesh < 0 || in->mesh >= (int)dx.meshes.size () || !rt_scene.meshes[in->mesh])
			continue;
		const GpuMeshRec &rec = dx.meshes[in->mesh];
		UINT ntri = rec.nOpaque + rec.nAlpha + rec.nSpecial;
		if (!rec.valid || !ntri)
			continue;
		FlameArgs a;
		a.inst = (UINT)i;
		a.triBase = rec.triOffset;
		a.strength = in->alpha;
		a.depth = drawn ? (UINT)SLOT_DRAWZ : 0u;
		float ex = in->bmax[0] - in->bmin[0], ey = in->bmax[1] - in->bmin[1], ez = in->bmax[2] - in->bmin[2];
		a.sphere[0] = 0.5f * (in->bmin[0] + in->bmax[0]);
		a.sphere[1] = 0.5f * (in->bmin[1] + in->bmax[1]);
		a.sphere[2] = 0.5f * (in->bmin[2] + in->bmax[2]);
		a.sphere[3] = 0.5f * sqrtf (ex * ex + ey * ey + ez * ez) + 1.0f;
		dx.cmd->SetGraphicsRoot32BitConstants (2, 8, &a, 0);
		dx.cmd->DrawInstanced (ntri * 3, 1, 0, 0);
	}
	transition (dx.flameAcc.res, dx.flameAcc.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	transition (dx.flameSpan.res, dx.flameSpan.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	if (volumes)
	{
		memcpy (volumes, rect, sizeof(rect));
		return true;
	}

	// into the view, through the haze (into tmp0, copied over: neighbors are read)
	FlameResolve r;
	r.lean = lean ? 1 : 0;
	r.haze = rt_flame_haze.value > 0 ? 2.5f * rt_flame_haze.value : 0.0f;
	r.time = (float)fmod (cl.time, 3600.0);
	r.thick = 14.0f;
	r.acc = SLOT_FLAME_ACC;
	r.span = SLOT_FLAME_SPAN;
	r.origin = (UINT)rect[0] | ((UINT)rect[1] << 16);
	r.end = (UINT)rect[2] | ((UINT)rect[3] << 16);
	dx.cmd->SetComputeRootSignature (dx.csRootsig);
	dx.cmd->SetComputeRootConstantBufferView (0, dx.constants[dx.frameIndex].res->GetGPUVirtualAddress ());
	dx.cmd->SetComputeRootShaderResourceView (1, tlas_address ());
	dx.cmd->SetPipelineState (dx.flameResolvePso);
	dx.cmd->SetComputeRoot32BitConstants (2, 8, &r, 0);
	dx.cmd->Dispatch ((UINT)(rect[2] - rect[0] + 7) / 8, (UINT)(rect[3] - rect[1] + 7) / 8, 1);
	uav_barrier_all ();
	GpuTexture &dst = lean ? dx.color : dx.emissive;
	transition (dst.res, dst.state, D3D12_RESOURCE_STATE_COPY_DEST);
	transition (dx.tmp[0].res, dx.tmp[0].state, D3D12_RESOURCE_STATE_COPY_SOURCE);
	{
		D3D12_TEXTURE_COPY_LOCATION dl = {}, sl = {};
		dl.pResource = dst.res;
		dl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		sl.pResource = dx.tmp[0].res;
		sl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		const D3D12_BOX b = { (UINT)rect[0], (UINT)rect[1], 0, (UINT)rect[2], (UINT)rect[3], 1 };
		dx.cmd->CopyTextureRegion (&dl, (UINT)rect[0], (UINT)rect[1], 0, &sl, &b);
	}
	transition (dst.res, dst.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	transition (dx.tmp[0].res, dx.tmp[0].state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	return true;
}

extern "C" void DXR_RenderFrame (void)
{
	if (!dx.inited || dxr_device_lost || dxr_busy)
		return;
	BusyScope busy;
	double t0 = Sys_FloatTime ();

	// A frame that was recorded but never presented (a second view in the same
	// update) is executed without a present: its command list carries uploads and
	// acceleration structure builds that the scene bookkeeping counts as done.
	if (dx.frameOpen)
	{
		submit_frame (false);
		if (!dx.rasterFrame && !dx.drawnFrame)
		{
			dx.histIndex ^= 1;
			dx.historyValid = true;
		}
	}
	dx.rasterFrame = false;
	dx.drawnFrame = false;
	dx.fusedFrame = false;

	if (!begin_frame ())
		return;
	UINT q0 = dx.frameIndex * 4;
	dx.cmd->EndQuery (dx.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 0);

	// resolution
	float dscale = render_scale ();
	int rw = (int)(rt_scene.cam.vw * dscale), rh = (int)(rt_scene.cam.vh * dscale);
	if (rw < 32) rw = 32; if (rh < 32) rh = 32;
	if (rw > rt_scene.cam.vw) rw = rt_scene.cam.vw;
	if (rh > rt_scene.cam.vh) rh = rt_scene.cam.vh;
	rw &= ~1; rh &= ~1;
	if (rw != dx.rw || rh != dx.rh)
	{
		wait_gpu_idle ();
		if (!create_render_targets (rw, rh))
		{
			dx.rw = dx.rh = 0;		// try again with the next frame
			abort_frame ("render targets");
			return;
		}
	}
	rt_scene.cam.w = rw;
	rt_scene.cam.h = rh;

	// upscaler (rt_fsr, and DLSS 5 through NeuralHub): the lit image goes through FSR
	// from the render resolution to the viewport; the tracer's image is linear radiance
	// before exposure
	int ow = rt_scene.cam.vw, oh = rt_scene.cam.vh;
	bool useFsr = upscaler_for_frame (rw, rh, ow, oh);

	// scene data (materials/static buffers when the map changed), the meshes
	// referenced this frame, acceleration structures and lights.  Nothing is traced
	// unless all of it reached the command list.
	{
		const char *failed = upload_scene (false);
		if (failed)
		{
			abort_frame (failed);
			return;
		}
	}

	// constants
	FrameConstants fc;
	fill_constants (fc, rw, rh);
	if (useFsr)
		fc.fsr = { 1, 0, (uint)ow, (uint)oh };
	if (!write_constants (fc))
	{
		dxr_check_device ("constants map");
		abort_frame ("constants map");
		return;
	}

	// --- trace ---
	dx.inlineMode = use_inline_tracer ();
	dx.cmd->SetComputeRootSignature (dx.rootsig);
	dx.cmd->SetComputeRootConstantBufferView (0, dx.constants[dx.frameIndex].res->GetGPUVirtualAddress ());
	dx.cmd->SetComputeRootShaderResourceView (1, tlas_address ());
	if (dx.inlineMode)
	{
		// one compute thread per pixel, all rays are inline queries
		dx.cmd->SetPipelineState (dx.inlinePso);
		dx.cmd->Dispatch ((rw + 7) / 8, (rh + 7) / 8, 1);
	}
	else
	{
		dx.cmd->SetPipelineState1 (dx.rtpso);
		D3D12_DISPATCH_RAYS_DESC dr = {};
		D3D12_GPU_VIRTUAL_ADDRESS sbt = dx.shaderTable.res->GetGPUVirtualAddress ();
		dr.RayGenerationShaderRecord.StartAddress = sbt;
		dr.RayGenerationShaderRecord.SizeInBytes = 64;
		dr.MissShaderTable.StartAddress = sbt + 64;
		dr.MissShaderTable.SizeInBytes = 64;
		dr.MissShaderTable.StrideInBytes = 64;
		dr.HitGroupTable.StartAddress = sbt + 128;
		dr.HitGroupTable.SizeInBytes = 64;
		dr.HitGroupTable.StrideInBytes = 64;
		dr.Width = rw;
		dr.Height = rh;
		dr.Depth = 1;
		dx.cmd->DispatchRays (&dr);
	}
	uav_barrier (dx.color.res);
	uav_barrier (dx.normalDepth[dx.histIndex].res);
	dx.cmd->EndQuery (dx.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 1);

	// --- denoise ---
	{
		int temporal = fc.misc.y != 0;
		int spatial = fc.misc.z != 0;
		uint k[4];
		dx.cmd->SetComputeRootSignature (dx.csRootsig);
		dx.cmd->SetComputeRootConstantBufferView (0, dx.constants[dx.frameIndex].res->GetGPUVirtualAddress ());
		dx.cmd->SetComputeRootShaderResourceView (1, tlas_address ());
		// the temporal pass (with accumulation off it keeps the history consistent), which also
		// writes the a-trous input, or the result when there is no spatial filter (with neither
		// the color stays the tracer's); then the a-trous iterations, the last of which writes the
		// result (denoise.hlsl)
		k[0] = 0; k[1] = spatial ? 1u : (temporal ? 2u : 0u); k[2] = 0; k[3] = 0;
		dispatch_cs (dx.denoisePso, k, rw, rh);
		uav_barrier_all ();
		if (spatial)
		{
			int ping = 0;
			for (int it=0 ; it<4 ; it++)
			{
				k[0] = 2; k[1] = 1u << it; k[2] = ((it == 0 && temporal) ? 1u : 0u) | (it == 3 ? 2u : 0u); k[3] = (uint)ping;
				dispatch_atrous (dx.denoisePso, k, rw, rh, 1u << it);
				uav_barrier_all ();
				ping ^= 1;
			}
		}
	}

	// --- the flames (rt_flame): into the view before anything reads it (counted with the denoiser) ---
	if (flames_this_frame () && !record_flames (false, rw, rh, false))
	{
		abort_frame ("the flames");
		return;
	}
	dx.cmd->EndQuery (dx.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 2);

	// --- upscaler ---
	if (useFsr && !fsr_dispatch (0, rw, rh, ow, oh))
	{
		// this frame's composite goes back to the G-buffer (the constants are read
		// when the GPU executes the list; the passes recorded so far ignore the field)
		fc.fsr = { 0, 0, 0, 0 };
		write_constants (fc);
	}

	// (the next traced frame reprojects with this one's geometry: the images by turns, see
	// create_render_targets)

	// the frame's command list stays open: DXR_Present adds the composite after the 2D layer is drawn
	// (the wait for the GPU in begin_frame is not the scene's: it is the stats' wait_ms)
	rt_scene.stats.scene_ms += (Sys_FloatTime () - t0) * 1000.0 - dx.slotWaitMs;
	rt_scene.stats.wait_ms = dx.slotWaitMs;
	rt_scene.stats.trace_ms = dx.gpuTraceMs;
	rt_scene.stats.denoise_ms = dx.gpuDenoiseMs;
	rt_scene.stats.present_ms = dx.gpuCompositeMs;
	rt_scene.stats.rays = rw * rh * (int)(fc.frame.y);
	rt_scene.stats.isa = dx.inlineMode ? "DXR inline" : "DXR";
	rt_scene.stats.threads = 0;
	rt_scene.stats.frame_spp = (int)fc.frame.y;
}

// Records the rasterizer's draws into the open command list: what is seen into the
// visibility image, then the sprites and particles into the layer images, against the
// depth of the rest.  A draw is a range of an instance's arena triangles (the opaque ones,
// the alpha tested ones, the special ones), named by four root constants (DrawArgs).
// The frame constants must be written.
static void draw_scene (int rw, int rh)
{
	struct DrawArgs { UINT inst, triBase, flags, pad; };
	D3D12_CPU_DESCRIPTOR_HANDLE rtv0 = dx.rtvHeap->GetCPUDescriptorHandleForHeapStart ();
	D3D12_CPU_DESCRIPTOR_HANDLE dsv = dx.dsvHeap->GetCPUDescriptorHandleForHeapStart ();
	dx.cmd->SetGraphicsRootSignature (dx.rootsig);
	dx.cmd->SetGraphicsRootConstantBufferView (0, dx.constants[dx.frameIndex].res->GetGPUVirtualAddress ());
	dx.cmd->SetGraphicsRootShaderResourceView (1, tlas_address ());
	D3D12_VIEWPORT vp = { 0, 0, (float)rw, (float)rh, 0, 1 };
	D3D12_RECT sc = { 0, 0, rw, rh };
	dx.cmd->RSSetViewports (1, &vp);
	dx.cmd->RSSetScissorRects (1, &sc);
	dx.cmd->IASetPrimitiveTopology (D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	transition (dx.drawZ.res, dx.drawZ.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
	for (int pass=0 ; pass<(dx.drawLayers ? 2 : 1) ; pass++)
	{
		D3D12_CPU_DESCRIPTOR_HANDLE rtv[3];
		int n = pass ? 3 : 1;
		for (int i=0 ; i<n ; i++)
		{
			GpuTexture &t = pass ? dx.drawLayer[i] : dx.visibility;
			transition (t.res, t.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
			rtv[i] = rtv0;
			rtv[i].ptr += (SIZE_T)(pass ? 1 + i : 0) * dx.rtvInc;
			// (the second layer image's alpha: what gets through the layers, everything)
			const float clear[4] = { 0, 0, 0, (pass && i == 1) ? 1.0f : 0.0f };
			dx.cmd->ClearRenderTargetView (rtv[i], clear, 0, nullptr);
		}
		if (!pass)
			dx.cmd->ClearDepthStencilView (dsv, D3D12_CLEAR_FLAG_DEPTH, 0.0f, 0, 0, nullptr);
		dx.cmd->OMSetRenderTargets (n, rtv, FALSE, &dsv);
		ID3D12PipelineState *bound = pass ? dx.billboardPso : dx.drawPso;
		dx.cmd->SetPipelineState (bound);
		if (pass)
			uav_barrier (dx.tiles.res);		// (billboard_ps marks the tiles the last frame's shading read)
		for (int i=0 ; i<rt_scene.numinsts ; i++)
		{
			const rt_instance_t *in = &rt_scene.insts[i];
			if (in->mesh < 0 || in->mesh >= (int)dx.meshes.size () || !rt_scene.meshes[in->mesh])
				continue;
			const GpuMeshRec &rec = dx.meshes[in->mesh];
			bool billboards = (rt_scene.meshes[in->mesh]->flags & RT_MESH_PARTICLES) != 0;
			if (!rec.valid || billboards != (pass == 1) || (rt_scene.meshes[in->mesh]->flags & RT_MESH_FLAME))
				continue;
			const UINT ranges[3][3] = {
				{ rec.triOffset, rec.nOpaque, 0 },
				{ rec.triOffset + rec.nOpaque, rec.nAlpha, 1 },
				{ rec.triOffset + rec.nOpaque + rec.nAlpha, rec.nSpecial, 0 } };
			for (int r=0 ; r<3 ; r++)
			{
				if (!ranges[r][1])
					continue;
				DrawArgs a = { (UINT)i, ranges[r][0], ranges[r][2], 0 };
				// (the alpha tested range: the pipeline whose shader can discard)
				ID3D12PipelineState *want = pass ? dx.billboardPso : (ranges[r][2] ? dx.drawAlphaPso : dx.drawPso);
				if (want != bound)
				{
					dx.cmd->SetPipelineState (want);
					bound = want;
				}
				dx.cmd->SetGraphicsRoot32BitConstants (2, 4, &a, 0);
				dx.cmd->DrawInstanced (ranges[r][1] * 3, 1, 0, 0);
			}
		}
	}
	uav_barrier (dx.tiles.res);			// (the shading kernel reads the marks)
	transition (dx.visibility.res, dx.visibility.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	for (int i=0 ; i<3 ; i++)
		transition (dx.drawLayer[i].res, dx.drawLayer[i].state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
}

// A frame of the rasterizer (rt_mode 3): the scene drawn by the standard graphics pipeline
// of Direct3D 12 instead of traced - what is seen at every pixel into a visibility image,
// the sprites and particles into three layer images (raster.hlsl) - then shaded by one
// compute thread a pixel into the tracer's G-buffer, lit by the map's lightmaps
// (pathtrace.hlsl with RT_RASTER: the Metal and Vulkan backends' rasterizer).  What comes
// after it (the upscaler and NeuralHub's DLSS 5, the daemon, frame generation, the
// composite) is the tracer's.  No acceleration structure is built, no ray is cast.  The
// frame is left open: DXR_Present composites it under the 2D layer.
extern "C" void DXR_RenderDrawnFrame (void)
{
	if (!dx.inited || dxr_device_lost || dxr_busy || !dx.canDraw)
		return;
	BusyScope busy;
	double t0 = Sys_FloatTime ();

	// a frame that was recorded but never presented (a second view in the same update) is
	// executed without a present: its command list carries uploads
	if (dx.frameOpen)
	{
		submit_frame (false);
		if (!dx.rasterFrame && !dx.drawnFrame)
		{
			dx.histIndex ^= 1;
			dx.historyValid = true;
		}
	}
	dx.rasterFrame = false;
	dx.drawnFrame = false;
	dx.fusedFrame = false;
	if (!begin_frame ())
		return;
	UINT q0 = dx.frameIndex * 4;
	dx.cmd->EndQuery (dx.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 0);

	// resolution (rt_dxr_scale, as for the tracer); the targets are made again for a new
	// size when no frame in flight uses them any more
	float dscale = render_scale ();
	int rw = (int)(rt_scene.cam.vw * dscale), rh = (int)(rt_scene.cam.vh * dscale);
	if (rw < 32) rw = 32; if (rh < 32) rh = 32;
	if (rw > rt_scene.cam.vw) rw = rt_scene.cam.vw;
	if (rh > rt_scene.cam.vh) rh = rt_scene.cam.vh;
	rw &= ~1; rh &= ~1;
	bool resize = rw != dx.rw || rh != dx.rh;
	bool redraw = !dx.visibility.res || (int)dx.visibility.w != rw || (int)dx.visibility.h != rh;
	if (resize || redraw)
		wait_gpu_idle ();
	if (resize && !create_render_targets (rw, rh))
	{
		dx.rw = dx.rh = 0;		// try again with the next frame
		abort_frame ("render targets");
		return;
	}
	if (!ensure_draw_targets (rw, rh))
	{
		abort_frame ("the rasterizer's render targets");
		return;
	}
	rt_scene.cam.w = rw;
	rt_scene.cam.h = rh;

	// upscaler (rt_fsr, and DLSS 5 through NeuralHub), as for the tracer
	int ow = rt_scene.cam.vw, oh = rt_scene.cam.vh;
	bool useFsr = upscaler_for_frame (rw, rh, ow, oh);

	const char *failed = upload_scene (true);
	if (failed)
	{
		abort_frame (failed);
		return;
	}

	// constants: one sample in the middle of every pixel, nothing for the denoiser to do
	FrameConstants fc;
	fill_constants (fc, rw, rh);
	fc.frame.y = 1;
	fc.frame.w = 0;
	fc.misc.y = fc.misc.z = 0;
	dx.drawLayers = false;
	for (int i=0 ; i<rt_scene.numinsts && !dx.drawLayers ; i++)
	{
		int mi = rt_scene.insts[i].mesh;
		if (mi >= 0 && mi < (int)dx.meshes.size () && rt_scene.meshes[mi] && (rt_scene.meshes[mi]->flags & RT_MESH_PARTICLES) && dx.meshes[mi].valid)
			dx.drawLayers = true;
	}
	if (!dx.drawLayers)
		fc.misc3.z |= 2;		// (nothing was drawn into the layer images)
	else
	{
		// the tiles of 8x8 pixels the billboards are drawn into get this frame's mark, and the
		// shading kernel reads the layer images there alone
		if (++dx.tileMark == 0)
			dx.tileMark = 1;
		fc.misc3.x = dx.tileMark;
		fc.misc3.w = SLOT_TILES;
	}
	// a lean frame: with neither the upscaler nor the network nor frame generation the
	// composite is all that reads the frame, and it gets the lit color alone.  (Frame
	// generation that is on but idle, while frames come faster than two refresh periods, as
	// the rasterizer's do, reads nothing: when it starts, DXR_Present, the next frame is not lean.)
	if (!useFsr && rt_nr.value <= 0 && (rt_fg.value <= 0 || !fg.active))
	{
		fc.misc3.z |= 1;
		fc.view = { GVIEW_LIT, 0, (uint)rw, (uint)rh };
	}
	// ... and a lean frame whose view is of the render size, neither warped nor a debug view,
	// is shaded where it is composited, in one pass with the flames (finalPso): its lit color
	// never goes to memory
	dx.fusedFrame = (fc.misc3.z & 1u) && dx.finalPso && rw == rt_scene.cam.vw && rh == rt_scene.cam.vh && fc.warp.x <= 0
		&& fc.flags.w == 0 && (int)fc.res.z + rw <= dx.width && (int)fc.res.w + rh <= dx.height;
	// (the flames (rt_flame) compare with the view depth: the depth buffer's, so that a lean
	// frame need not write the G-buffer's)
	bool flames = flames_this_frame ();
	if (useFsr)
		fc.fsr = { 1, 0, (uint)ow, (uint)oh };
	if (!write_constants (fc))
	{
		dxr_check_device ("constants map");
		abort_frame ("constants map");
		return;
	}

	// --- draw: the GPU rasterizes what is seen, one compute thread per pixel shades it ---
	draw_scene (rw, rh);
	if (dx.fusedFrame)
	{
		// (the one pass of DXR_Present shades it: the flames' volumes are all that is drawn here)
		int rect[4] = { 0, 0, 0, 0 };
		if (flames && !record_flames (true, rw, rh, true, rect))
		{
			abort_frame ("the flames");
			return;
		}
		UINT *a = dx.fusedArgs;
		bool lit = rect[2] > rect[0] && rect[3] > rect[1];
		float haze = rt_flame_haze.value > 0 ? 2.5f * rt_flame_haze.value : 0.0f, time = (float)fmod (cl.time, 3600.0), thick = 14.0f;
		a[0] = 0;
		memcpy (&a[1], &haze, 4);
		memcpy (&a[2], &time, 4);
		memcpy (&a[3], &thick, 4);
		a[4] = lit ? (UINT)SLOT_FLAME_ACC : 0u;
		a[5] = SLOT_FLAME_SPAN;
		a[6] = (UINT)rect[0] | ((UINT)rect[1] << 16);
		a[7] = (UINT)rect[2] | ((UINT)rect[3] << 16);
	}
	else
	{
		dx.cmd->SetComputeRootSignature (dx.csRootsig);
		dx.cmd->SetComputeRootConstantBufferView (0, dx.constants[dx.frameIndex].res->GetGPUVirtualAddress ());
		dx.cmd->SetComputeRootShaderResourceView (1, tlas_address ());
		uint k[4] = { 0, 0, 0, 0 };
		dispatch_cs (dx.shadePso, k, rw, rh);
		uav_barrier_all ();
		// --- the flames (rt_flame): into the view before anything reads it ---
		if (flames && !record_flames ((fc.misc3.z & 1u) != 0, rw, rh, true))
		{
			abort_frame ("the flames");
			return;
		}
	}
	dx.cmd->EndQuery (dx.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 1);
	dx.cmd->EndQuery (dx.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 2);

	// --- upscaler (and with it NeuralHub's network) ---
	if (useFsr && !fsr_dispatch (0, rw, rh, ow, oh))
	{
		fc.fsr = { 0, 0, 0, 0 };
		write_constants (fc);
		dx.nrHub = false;
	}

	// the frame's command list stays open: DXR_Present adds the composite after the 2D layer is drawn
	dx.drawnFrame = true;
	rt_scene.stats.scene_ms += (Sys_FloatTime () - t0) * 1000.0 - dx.slotWaitMs;
	rt_scene.stats.wait_ms = dx.slotWaitMs;
	rt_scene.stats.trace_ms = dx.gpuTraceMs;
	rt_scene.stats.denoise_ms = 0;
	rt_scene.stats.present_ms = dx.gpuCompositeMs;
	rt_scene.stats.rays = 0;
	rt_scene.stats.isa = "Direct3D 12 rasterizer";
	rt_scene.stats.threads = 0;
	rt_scene.stats.frame_spp = 1;
}

// The view of the software rasterizer through the upscaler (rt_mode 0 with
// rt_fsr 1).  The engine hands over the palette indices and the z codes of the
// 3D viewport (RT_RasterView); they are uploaded, turned into the upscaler
// inputs (fsr_prep.hlsl, mode 1) and upscaled, and the frame is left open:
// DXR_Present composites the result under the 2D layer like a traced frame.
// Returns false when the upscaler is not available.
extern "C" qboolean DXR_RenderRasterFrame (const byte *color, const unsigned short *zcodes, int w, int h)
{
	if (!dx.inited || dxr_device_lost || dxr_busy)
		return false;
	BusyScope busy;

	if (dx.frameOpen)
		submit_frame (false);		// recorded but never presented (a second view in the same update)
	dx.rasterFrame = false;
	dx.drawnFrame = false;
	dx.fusedFrame = false;
	// the rasterizer's image is display referred, linear after the palette lookup
	dx.nrHub = false;
	bool hub = nr_through_upscaler ();
	bool fsrOk = fsr_ensure (w, h, w, h, 0);
	nr_hub_message (hub, fsrOk, w, h, w, h);
	if (!fsrOk)
		return false;
	dx.nrHub = hub;		// (DLSS 5 through NeuralHub: the upscaler's dispatch is where it runs)
	if (!begin_frame ())
		return false;
	UINT q0 = dx.frameIndex * 4;
	dx.cmd->EndQuery (dx.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 0);

	rt_scene.cam.w = w;
	rt_scene.cam.h = h;
	FrameConstants fc;
	fill_constants (fc, w, h);
	fc.fsr = { 1, 1, (uint)w, (uint)h };
	bool ok = upload_texture (dx.rasterColor, color, w, h, 1, DXGI_FORMAT_R8_UINT)
		&& upload_texture (dx.rasterDepth, zcodes, w, h, 2, DXGI_FORMAT_R16_UINT)
		&& (dx.palette.res || upload_palette ())
		&& write_constants (fc);
	if (ok)
	{
		ensure_srv_texture (dx.rasterColor, SLOT_RASTER_COLOR, DXGI_FORMAT_R8_UINT);
		ensure_srv_texture (dx.rasterDepth, SLOT_RASTER_DEPTH, DXGI_FORMAT_R16_UINT);
		dx.cmd->SetComputeRootSignature (dx.csRootsig);
		dx.cmd->SetComputeRootConstantBufferView (0, dx.constants[dx.frameIndex].res->GetGPUVirtualAddress ());
		dx.cmd->EndQuery (dx.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 1);
		ok = fsr_dispatch (1, w, h, w, h);
	}
	if (!ok)
	{
		dx.cmd->Close ();
		dx.frameOpen = false;
		return false;
	}
	dx.cmd->EndQuery (dx.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 2);
	dx.rasterFrame = true;

	// timestamps of a raster frame: upload, upscaler (with whatever hooks it), composite
	rt_scene.stats.trace_ms = dx.gpuTraceMs;
	rt_scene.stats.denoise_ms = dx.gpuDenoiseMs;
	rt_scene.stats.present_ms = dx.gpuCompositeMs;
	rt_scene.stats.rays = 0;
	rt_scene.stats.isa = "rasterizer + FSR";
	rt_scene.stats.threads = 0;
	rt_scene.stats.frame_spp = 0;
	return true;
}

extern "C" void DXR_Present (void)
{
	if (!dx.inited || dxr_device_lost || dxr_busy)
		return;
	BusyScope busy;
	// the present probe is switched while the game runs (rt_fg_probe, the Video menu): what
	// it saw is said when it goes off (-fgprobewait's waitable object comes with the switch)
	if ((rt_fg_probe.value > 0) != (probe.thread != nullptr))
	{
		if (probe.thread)
			probe_stop ();
		else
			probe_start (COM_CheckParm ("-fgprobewait") && dx.latency);
	}
	bool view3d = dx.frameOpen;
	if (rt_fsr.value <= 0)
		fsr.failed = false;		// switching rt_fsr off and on tries again
	fg_note ();

	// --- frame generation (rt_fg): does a generated picture go before this frame? ---
	// The viewport and the render size are those of the frame's constants.
	int fvw = 0, fvh = 0, frw = 0, frh = 0;
	bool fgOn = false;
	double fgGap = 0;			// half the frame time to expect for the next frame
	int fgImages = 2;			// images this frame is presented as: the generated ones and itself
	const double refresh = dx.presentInterval / 1.05;
	if (rt_fg.value <= 0)
	{
		fg.failed = false;		// switching rt_fg off and on tries again
		fg.idleSaid = false;
		fg.idleSince = 0;
	}
	if (view3d && rt_fg.value > 0 && dx.haveConstants)
	{
		double now = Sys_FloatTime (), dt = now - fg.lastFrame;
		fg.lastFrame = now;
		if (dt > 0.004 && dt < 0.5)
		{
			// The renderer's own time, without what the presentation of generated frames made
			// it wait: the throttle before the previous frame's images, and the GPU waiting for
			// back buffers the display still shows, which begin_frame waited for.  The CPU's
			// time without those waits or the GPU's work (its timestamps), whichever is longer.
			// (Measured with the waits, a generated picture that came once stayed: its refresh
			// periods made the frames slower, two, three, four periods, which kept it there -
			// 47 frames a second became 12 on a 60 Hz display.  The Vulkan backend leaves out
			// its waits for the display the same way.)
			double gpu = (dx.gpuTraceMs + dx.gpuDenoiseMs + dx.gpuCompositeMs) * 0.001;
			double cpu = dt - fg.lastThrottle - dx.slotWaitMs * 0.001;
			double own = cpu > gpu ? cpu : gpu;
			if (own < dt)
				dt = own > 0.0005 ? own : 0.0005;
			fg.interval = fg.interval > 0 ? fg.interval + (dt - fg.interval) * 0.25 : dt;
			fg.recent[fg.recentNext++ % 5] = dt;
		}
		else
		{
			fg.interval = 0;		// the first frame, a pause, a level load
			memset (fg.recent, 0, sizeof(fg.recent));
		}
		fg.lastThrottle = 0;		// (this frame's own throttle comes with its images below)
		// The frame's own image goes out half a frame time after the generated one.  The
		// frame time to expect is the median of the last five: one frame that came early
		// or late (a hitch) does not move it, a change of pace does within three frames.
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
		// rt_fg_debug 8: a picture between any two frames, however fast they come (to look
		// at generated frames of a renderer that is too fast to need them)
		const bool always = ((int)rt_fg_debug.value & 8) != 0;
		if (always && fgGap < refresh)
			fgGap = refresh;
		// two refresh periods between frames leave room for a picture; some slack once it runs
		fg.active = always || fg.interval >= refresh * (fg.active ? 2.0 : 2.1);
		// As many generated frames as rt_fg allows and the frame time has refresh periods
		// for: every image stays one at least.  (A swap chain made for two images a frame
		// takes no more, see create_swapchain.)
		int most = (int)rt_fg.value;
		most = most < 1 ? 1 : (most > FG_MAX_GENERATED ? FG_MAX_GENERATED : most);
		if (dx.numBuffers < SWAP_BUFFERS_MANY)
			most = 1;
		{
			int fit = always ? most + 1 : (int)(fgGap * 2.0 / refresh + 0.05);
			fgImages = fit < 2 ? 2 : (fit > most + 1 ? most + 1 : fit);
			if (always && fgGap * 2.0 < fgImages * refresh)
				fgGap = fgImages * refresh * 0.5;
		}
		// (said once in the console when frames come too fast for a generated one between
		// them for two seconds: that rt_fg is on and nothing is generated is not a fault)
		if (!fg.active && fg.interval > 0)
		{
			if (!fg.idleSince)
				fg.idleSince = now;
			else if (!fg.idleSaid && now - fg.idleSince > 2.0)
			{
				dxr_log ("frame generation: idle while frames come faster than %.0f a second (%.0f now): a generated frame needs two refresh periods of this %.0f Hz display between two frames",
					1.0 / (2.1 * refresh), 1.0 / fg.interval, 1.0 / refresh);
				fg.idleSaid = true;
			}
		}
		else
			fg.idleSince = 0;
		frw = (int)dx.lastConstants.res.x; frh = (int)dx.lastConstants.res.y;
		fvw = (int)dx.lastConstants.res2.x; fvh = (int)dx.lastConstants.res2.y;
		// (a lean frame has no G-buffer for generated pictures: frame generation that was idle
		// starts with the next frame, which DXR_RenderDrawnFrame does not make lean any more)
		fgOn = fg.active && dx.lastConstants.view.x != GVIEW_LIT && fvw >= 32 && fvh >= 32 && frw >= 32 && frh >= 32
			&& (int)dx.lastConstants.res.z + fvw <= dx.width && (int)dx.lastConstants.res.w + fvh <= dx.height
			&& fg_ensure (fvw, fvh, frw, frh, most);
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
		// picture starts from a new frame, and that frame has none to wait for
		fg.havePrev = false;
		fg.prevFence = 0;
	}

	if (!view3d)
	{
		// No 3D view in this update (full screen console, loading, a dropped frame):
		// the 2D layer is composited alone, the swap chain never flips to a buffer
		// that was not rendered.  These updates come in bursts (every console print
		// while a demo or map loads, an uncapped timedemo before its map is up) and
		// each present is a flip for the display driver, so there is at most one per
		// refresh period; what a skipped update drew is shown by the next one.
		if (Sys_FloatTime () - dx.lastPresent < dx.presentInterval)
		{
			dx.numOverlaySkipped++;
			return;
		}
		// A frame that is still on the GPU flips when it completes, and a cheap 2D
		// frame queued behind it would flip right after: wait for it and let the next
		// update draw.
		if (dx.fence->GetCompletedValue () < dx.fenceValue)
		{
			wait_gpu_idle ();
			dx.lastPresent = Sys_FloatTime ();
			dx.numOverlaySkipped++;
			return;
		}
		if (!begin_frame ())
			return;
		FrameConstants fc;
		fill_constants (fc, dx.rw, dx.rh);
		fc.res = { (uint)dx.rw, (uint)dx.rh, 0, 0 };
		fc.res2 = { 0, 0, (uint)vid.width, (uint)vid.height };	// empty viewport: every pixel comes from the 2D layer
		fc.warp = { 0, 0, 0, 0 };
		fc.blend_scale = { 1, 1, 1, 0 };
		fc.blend_add = { 0, 0, 0, 0 };
		if ((!dx.palette.res && !upload_palette ()) || !write_constants (fc))
		{
			dx.cmd->Close ();
			dx.frameOpen = false;
			dx.overlayStale = true;
			return;
		}
	}
	UINT q0 = dx.frameIndex * 4;

	// --- composite with the 8-bit 2D layer (drawn by the engine after the 3D view) ---
	if (!upload_overlay ())
	{
		if (view3d)
			abort_frame ("2D layer upload");
		else
		{
			dx.cmd->Close ();
			dx.frameOpen = false;
			dx.overlayStale = true;
		}
		return;
	}
	// records a composite (the constants are bound) into an image of w x h pixels
	auto composite_into = [&](GpuTexture &target, int w, int h)
	{
		uint k[4] = {0,0,0,0};
		transition (dx.overlay.res, dx.overlay.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
		transition (target.res, target.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		dispatch_cs (dx.compositePso, k, w, h);
		uav_barrier (target.res);
	};
	// records the composite of the open command list into the final image
	auto composite = [&]()
	{
		dx.cmd->SetComputeRootSignature (dx.csRootsig);
		dx.cmd->SetComputeRootConstantBufferView (0, dx.constants[dx.frameIndex].res->GetGPUVirtualAddress ());
		// the composite does not trace; a 2D-only frame may come while the structures
		// of the previous map are gone, so it binds none (and a rasterizer frame has none)
		if (view3d && !dx.rasterFrame && !dx.drawnFrame)
			dx.cmd->SetComputeRootShaderResourceView (1, tlas_address ());
		if (view3d && dx.fusedFrame)
		{
			// the rasterizer's lean frame: shaded here, its flames added, composited (finalPso)
			transition (dx.overlay.res, dx.overlay.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
			transition (dx.finalTex.res, dx.finalTex.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			dx.cmd->SetComputeRootShaderResourceView (1, tlas_address ());
			dx.cmd->SetPipelineState (dx.finalPso);
			dx.cmd->SetComputeRoot32BitConstants (2, 8, dx.fusedArgs, 0);
			dx.cmd->Dispatch ((dx.width + 7) / 8, (dx.height + 7) / 8, 1);
			uav_barrier (dx.finalTex.res);
		}
		else
			composite_into (dx.finalTex, dx.width, dx.height);
	};

	// --- neural rendering (rt_nr): the 3D view through the daemon, then the composite ---
	if (rt_nr.value <= 0)
	{
		nr.retryAt = 0;			// switching rt_nr off and on tries the daemon at once
		nr.said = false;
		nr.answering = false;
		rt_scene.stats.nr_ms = 0;
	}
	// (DLSS 5 through NeuralHub ran in the upscaler's dispatch of the frame already: its time
	// is the upscaler's, the GPU time between the end of the frame's own work and the end of
	// the composite, of the last frame whose times came back)
	if (view3d && dx.nrHub)
		rt_scene.stats.nr_ms = dx.rasterFrame ? dx.gpuDenoiseMs : dx.gpuCompositeMs;	// (the software rasterizer's frame times its upscaler alone)
	bool viaDaemon = view3d && rt_nr.value > 0 && !dx.nrHub && dx.haveConstants && dx.picturePso && Sys_FloatTime () >= nr.retryAt;
	bool nrPicture = false;		// the network's picture is this frame's picture for frame generation already
	bool timed = false;			// this list resolves the frame's timestamps
	FrameConstants nrfc;
	int nw = 0, nh = 0, nvw = 0, nvh = 0;
	bool viaNgx = false;		// ... through NVIDIA's runtime in this list, not a daemon
	if (viaDaemon)
	{
		viaNgx = NR_Provider () == NR_PROVIDER_NVIDIA && ngx_start ();
		if (!viaNgx)
		{
			NR_Frame ();			// the settings file; the daemon started when none listens (rt_nr_autostart)
			NR_WaitForDaemon ();	// (a timed demo waits once for the daemon this game has just started)
		}
		nrfc = dx.lastConstants;
		nvw = (int)nrfc.res2.x; nvh = (int)nrfc.res2.y;
		// the picture the network is given: the view at rt_nr_scale, multiples of 8 pixels
		float s = rt_nr_scale.value;
		s = s < 0.25f ? 0.25f : (s > 1.0f ? 1.0f : s);
		nw = s >= 0.999f ? nvw : ((int)(nvw * s + 4) & ~7);
		nh = s >= 0.999f ? nvh : ((int)(nvh * s + 4) & ~7);
		if (nw < 32) nw = 32; if (nh < 32) nh = 32;
		if (nw > nvw) nw = nvw; if (nh > nvh) nh = nvh;
		viaDaemon = nvw >= 32 && nvh >= 32 && nr_ensure (nw, nh, nvw, nvh, !viaNgx);
	}
	if (viaDaemon)
	{
		// the picture the network is given, and the motion of its pixels
		FrameConstants c = nrfc;
		c.pic = { (uint)nw, (uint)nh, 0, SLOT_NR_IN_UAV };
		c.pic2 = { 0, 0, SLOT_NR_MOTION_UAV, viaNgx ? 1u : 0u };
		uint k[4] = { 0, 0, 0, 0 };
		dx.cmd->SetComputeRootSignature (dx.csRootsig);
		transition (dx.nrIn.res, dx.nrIn.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		transition (dx.nrMotion.res, dx.nrMotion.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		bool pictured = bind_constants (c);
		if (pictured)
		{
			dispatch_cs (dx.picturePso, k, nw, nh);
			uav_barrier_all ();
		}

		bool got = false;
		double exchange_ms = 0;
		const char *why = "the frame could not be read back";
		GpuTexture *answer = &dx.nrTex;		// what came back
		if (viaNgx)
		{
			// NVIDIA's runtime, in this list: nothing waits, the frame stays one list
			why = "the picture for the network could not be made";
			got = pictured && ngx_evaluate (nw, nh, &why);
			answer = &dx.ngxOut;
			dx.nrTex.srvOf = nullptr;		// (SLOT_NR is the runtime's picture now)
		}
		else
		{
			dx.ngxOut.srvOf = nullptr;
			nr_copy_readback (dx.nrIn, DXGI_FORMAT_R8G8B8A8_UNORM, 0, nr.pitchIn);
			nr_copy_readback (dx.nrMotion, DXGI_FORMAT_R32G32_FLOAT, nr.motionOffset, nr.pitchMotion);
			dx.cmd->EndQuery (dx.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 3);
			dx.cmd->ResolveQueryData (dx.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, q0, 4, dx.queryReadback.res, q0 * sizeof(UINT64));
			dx.slotTimed[dx.frameIndex] = true;
			submit_frame (false);

			// to the daemon and back; the time reported is the daemon's alone (the pipe both
			// ways and the network), not the wait before it for this frame's own work on the GPU
			if (wait_gpu_idle ())
			{
				byte *p = nullptr;
				D3D12_RANGE rr = {0, dx.nrReadback.size};
				if (SUCCEEDED (dx.nrReadback.res->Map (0, &rr, (void **)&p)) && p)
				{
					double t0 = Sys_FloatTime ();
					got = NR_Exchange (p, (int)nr.pitchIn, nw, nh, (const float *)(p + nr.motionOffset), (int)nr.pitchMotion, nr.answer.data (), &why, nr_wait) != 0;
					exchange_ms = (Sys_FloatTime () - t0) * 1000.0;
					D3D12_RANGE wr = {0, 0};
					dx.nrReadback.res->Unmap (0, &wr);
				}
			}
			if (dxr_device_lost || !begin_frame ())
				return;
			if (got && !upload_texture (dx.nrTex, nr.answer.data (), (UINT)nw, (UINT)nh, 4, DXGI_FORMAT_R8G8B8A8_UNORM))
			{
				got = false;
				why = "the picture that came back could not be uploaded";
			}
		}

		// the second command list of the frame (through NVIDIA's runtime still the first):
		// the view with the network's change (with frame generation straight into this
		// frame's picture), or without an answer the view as it was rendered, under the 2D layer
		GpuTexture &picture = fgOn ? fg.pic[fg.cur] : dx.nrPic;
		UINT pictureSlot = fgOn ? (UINT)(SLOT_FG_PIC0 + fg.cur) : (UINT)SLOT_NRPIC;
		UINT pictureUav = fgOn ? (UINT)(SLOT_FG_PIC0_UAV + fg.cur) : (UINT)SLOT_NRPIC_UAV;
		if (got)
		{
			ensure_srv_texture (*answer, SLOT_NR, DXGI_FORMAT_R8G8B8A8_UNORM);
			FrameConstants c2 = nrfc;
			c2.pic = { (uint)nvw, (uint)nvh, 1, pictureUav };
			c2.pic2 = { SLOT_NR_IN, SLOT_NR, 0, 0 };
			dx.cmd->SetComputeRootSignature (dx.csRootsig);
			transition (dx.nrIn.res, dx.nrIn.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
			transition (answer->res, answer->state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
			transition (picture.res, picture.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			got = bind_constants (c2);
			if (got)
			{
				dispatch_cs (dx.picturePso, k, nvw, nvh);
				uav_barrier (picture.res);
			}
			transition (picture.res, picture.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
			transition (dx.nrIn.res, dx.nrIn.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		}
		nrfc.nr = { got ? 2u : 0u, pictureSlot, 0, 0 };
		if (!write_constants (nrfc))
		{
			dx.cmd->Close ();
			dx.frameOpen = false;
			dx.overlayStale = true;
			return;
		}
		nrPicture = got;
		if (!fgOn)
			composite ();

		if (viaNgx)
		{
			// (the frame is one list, which resolves its timestamps as any other)
			timed = true;
			rt_scene.stats.nr_ms = got ? ngx.ms : 0;
		}
		else if (got)
		{
			nr.ms = exchange_ms;
			nr.frames++;
			if (!nr.answering)
				dxr_log ("NR: the 3D view goes through the daemon on %s, %ix%i of a %ix%i view", nr_pipe_name (), nw, nh, nvw, nvh);
			nr.answering = true;
			nr.said = false;
			rt_scene.stats.nr_ms = nr.ms;
		}
		else
		{
			if (!nr.said)
				dxr_log ("NR: %s (%s): the view is shown as rendered, the daemon is tried again", why, nr_pipe_name ());
			nr.said = true;
			nr.answering = false;
			// a daemon this game has just started loads its network: look again soon
			nr.retryAt = Sys_FloatTime () + (NR_ChildRunning () && NR_ChildAge () < 20.0 ? 0.25 : 2.0);
			rt_scene.stats.nr_ms = 0;
		}
	}
	else
	{
		if (!fgOn)
			composite ();
		timed = view3d;
	}

	// --- frame generation: this frame's picture and geometry, the generated picture, and
	// both images, the generated frame and the frame's own, under the 2D layer ---
	bool gen = false;		// a generated frame goes before this one
	// rt_fg_debug 16: no generated frame; the frame's own image is presented twice instead,
	// the way a generated frame and the frame are.  That tells what this way of presenting
	// does by itself.
	const bool twice = ((int)rt_fg_debug.value & 16) != 0;
	if (fgOn)
	{
		const int cur = fg.cur, prev = cur ^ 1;
		FrameConstants base = dx.lastConstants;		// this frame's
		base.nr = { 0, 0, 0, 0 };
		bool ok = true;

		dx.cmd->SetComputeRootSignature (dx.csRootsig);

		// the frame's picture: what came back from the network, or the 3D view alone
		// composited into an image that is the viewport
		if (!nrPicture)
		{
			FrameConstants c = base;
			c.nr = { 1, 0, 0, 0 };
			c.res.z = 0; c.res.w = 0;
			c.res2.z = (uint)fvw; c.res2.w = (uint)fvh;
			c.heap8.x = (uint)(SLOT_FG_PIC0_UAV + cur);
			ok = bind_constants (c);
			if (ok)
				composite_into (fg.pic[cur], fvw, fvh);
		}
		transition (fg.pic[cur].res, fg.pic[cur].state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

		// a picture between two frames needs both: the frame before this one, and no cut
		// between them (a teleporter, a turn too wide to have anything in common)
		{
			float ox = base.cam_org.x - base.prev_org.x, oy = base.cam_org.y - base.prev_org.y, oz = base.cam_org.z - base.prev_org.z;
			float turn = base.cam_forward.x * base.prev_forward.x + base.cam_forward.y * base.prev_forward.y + base.cam_forward.z * base.prev_forward.z;
			bool cut = ox * ox + oy * oy + oz * oz > 300.0f * 300.0f || turn < 0.3f;
			// (and each of the two images has to get a refresh period of the display)
			gen = ok && fg.havePrev && fg.prevFrame == rt_scene.framecount - 1 && !cut && fgGap >= refresh;
			if (twice)
				gen = false;
		}
		{
			// rt_fg_dlss: NVIDIA's frame generation network runs in the Mac's daemon; the Windows
			// daemons have none (NeuralHub's DLSS-FG answers games that call DLSS-FG themselves)
			static bool dlssSaid;
			if (rt_fg_dlss.value > 0 && !dlssSaid)
			{
				dxr_log ("rt_fg_dlss: the DLSS frame generation network has no runtime on this machine; the game's own generator makes the pictures");
				dlssSaid = true;
			}
		}

		// the frame's geometry, and how the entities moved since the previous frame
		UINT entries = dx.rasterFrame ? 0 : fg_motion_table (gen);
		transition (fg.geo[cur].res, fg.geo[cur].state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		{
			FrameConstants c = base;
			c.fg = { (uint)(SLOT_FG_GEO0_UAV + cur), 0, 0, 0 };
			uint k[4] = { 0, dx.rasterFrame ? 1u : 0u, 0, 0 };
			ok = ok && bind_constants (c);
			if (ok)
				dispatch_cs (dx.fgPso, k, frw, frh);
		}
		transition (fg.geo[cur].res, fg.geo[cur].state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

		for (int i=1 ; i<fgImages && gen && ok ; i++)
		{
			// a generated picture: the view at t between the previous frame (0) and this one (1)
			const float t = (float)i / (float)fgImages;
			FrameConstants c = base;
			c.fg = { (uint)(SLOT_FG_GEO0 + cur), (uint)(SLOT_FG_GEO0 + prev), (uint)(SLOT_FG_PIC0 + cur), (uint)(SLOT_FG_PIC0 + prev) };
			c.fg2 = { SLOT_FG_MID_UAV, SLOT_FG_MOTION, entries, ((int)rt_fg_debug.value & 2) ? 1u : 0u };
			c.fg3 = { t, 0, 0, 0 };
			uint k[4] = { 1, 0, 0, 0 };
			transition (fg.mid.res, fg.mid.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			ok = bind_constants (c);
			if (ok)
				dispatch_cs (dx.fgPso, k, fvw, fvh);
			transition (fg.mid.res, fg.mid.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

			// the generated frame: that picture under the 2D layer, the underwater warp and
			// the palette shift as far between the two frames' as the picture is
			// (rt_fg_debug 4: with a mark that says which generated frame of the frame it is)
			FrameConstants cg = base;
			cg.nr = { 2, SLOT_FG_MID, ((int)rt_fg_debug.value & 4) ? (uint)i : 0u, 0 };
			cg.heap8.x = (uint)(SLOT_FG_FINAL + i - 1);
			if (base.warp.x > 0 && fg.prevWarp.x > 0)
				cg.warp.z = fg.prevWarp.z + t * (base.warp.z - fg.prevWarp.z);
			cg.blend_scale = { fg.prevBlendScale.x + t * (base.blend_scale.x - fg.prevBlendScale.x), fg.prevBlendScale.y + t * (base.blend_scale.y - fg.prevBlendScale.y), fg.prevBlendScale.z + t * (base.blend_scale.z - fg.prevBlendScale.z), 0 };
			cg.blend_add = { fg.prevBlendAdd.x + t * (base.blend_add.x - fg.prevBlendAdd.x), fg.prevBlendAdd.y + t * (base.blend_add.y - fg.prevBlendAdd.y), fg.prevBlendAdd.z + t * (base.blend_add.z - fg.prevBlendAdd.z), 0 };
			ok = ok && bind_constants (cg);
			if (ok)
				composite_into (fg.final[i - 1], dx.width, dx.height);
		}
		gen = gen && ok;

		// the frame's own image: its picture under the 2D layer
		{
			FrameConstants cr = base;
			cr.nr = { 2, (uint)(SLOT_FG_PIC0 + cur), 0, 0 };
			if (ok && bind_constants (cr))
				composite_into (dx.finalTex, dx.width, dx.height);
			else
			{
				// (the upload ring could not be grown) the frame as without frame generation
				ok = false;
				gen = false;
				fg.failed = true;
				composite ();
			}
		}

		fg.prevWarp = base.warp;
		fg.prevBlendScale = base.blend_scale;
		fg.prevBlendAdd = base.blend_add;
		fg.prevFrame = rt_scene.framecount;
		fg.havePrev = ok;
		fg.cur = prev;
	}
	if (timed)
	{
		dx.cmd->EndQuery (dx.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 3);
		dx.cmd->ResolveQueryData (dx.queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, q0, 4, dx.queryReadback.res, q0 * sizeof(UINT64));
		dx.slotTimed[dx.frameIndex] = true;
	}

	if (fgOn)
	{
		// --- frame generation: the images go into back buffers one after the other, each
		// by a list of its own, and all are presented at once; the swap chain is told how
		// many refresh periods each generated frame stays before the next image takes its
		// place ---
		// the screenshot buffer gets the frame's own image, with rt_fg_debug 1 a generated
		// one (the first; + 32: the second, + 64: the third)
		int shotIndex = ((int)rt_fg_debug.value >> 5) & 3;
		if (shotIndex > fgImages - 2)
			shotIndex = fgImages - 2;
		dx.shotTex = (gen && ((int)rt_fg_debug.value & 1)) ? &fg.final[shotIndex] : &dx.finalTex;
		submit_frame (false);
		UINT64 frameFence = dx.fenceValue;

		// the frame before this one has its time first
		FgState::Trace tr = {};
		double tSubmit = Sys_FloatTime ();
		tr.dt = (float)((tSubmit - fg.traceLast) * 1000.0);
		fg.traceLast = tSubmit;
		tr.interval = (float)(fg.interval * 1000.0);
		fg.lastThrottle = fg_throttle (frameFence);
		tr.wait = (float)(fg.lastThrottle * 1000.0);
		if (fg.prevFence && fg.prevDone > 0)
			tr.ahead = (float)((fg.prevDone - tSubmit) * 1000.0);
		tr.how = '-';

		// Every present here has a sync interval of 1 or more: the swap chain keeps the
		// images a refresh period apart at least, in the order they were made, whatever
		// the pace of the frames.
		bool shown = false;
		HRESULT hr = S_OK;
		if (gen)
		{
			// every generated frame stays its share of the frame time, in refresh periods of
			// the display (a sync interval is 1 to 4), then the frame's own image comes on
			const double periods = fgGap * 2.0 / refresh;		// the frame time
			int before = 0;
			bool all = true;
			for (int i=1 ; i<fgImages && all ; i++)
			{
				int stay = (int)(i * periods / fgImages + 0.5) - before;
				stay = stay < 1 ? 1 : (stay > 4 ? 4 : stay);
				before += stay;
				all = copy_to_backbuffer (fg.final[i - 1]) != 0;
				if (all)
				{
					hr = present_now ('G', (UINT)stay, true);
					shown = true;
					all = SUCCEEDED (hr);
				}
			}
			if (all && copy_to_backbuffer (dx.finalTex))
			{
				hr = present_now ('R', 1, true);
				fg.generated++;
				fg.images += fgImages - 1;
				tr.how = 'g';
				tr.periods = (char)fgImages;
			}
		}
		else if (copy_to_backbuffer (dx.finalTex))
		{
			// no picture to put before this frame (the first one, a cut): the frame alone
			tr.how = 'p';
			if (twice && fgGap >= refresh)
			{
				// (rt_fg_debug 16) ... in two halves
				int periods = (int)(fgGap / refresh + 0.5);
				periods = periods < 1 ? 1 : (periods > 4 ? 4 : periods);
				hr = present_now ('P', (UINT)periods, true);
				if (SUCCEEDED (hr) && copy_to_backbuffer (dx.finalTex))
					hr = present_now ('P', 1, true);
				tr.how = 't';
				tr.periods = 2;
			}
			else
				hr = present_now ('P', 1, true);
			fg.plain++;
			shown = true;
		}
		if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET)
			dxr_check_device ("present");
		// what is presented outside this path in the next half second waits its turn as well
		fg.syncUntil = Sys_FloatTime () + 0.5;
		fg.lastImages = tr.how == 'g' ? fgImages : 1;
		// the next frame waits for this one
		fg.prevFence = dx.fenceValue;
		fg.prevDone = 0;
		fg.prevGap = fgGap;
		if (fg.numTrace < (int)(sizeof(fg.trace) / sizeof(fg.trace[0])))
			fg.trace[fg.numTrace++] = tr;
		if (shown) dx.numPresented++;
		else dx.numUnpresented++;
	}
	else
	{
	// --- copy the final image into the back buffer and into the readback buffer ---
	{
		UINT bb = dx.swapchain->GetCurrentBackBufferIndex ();
		D3D12_RESOURCE_STATES bbstate = D3D12_RESOURCE_STATE_PRESENT;
		transition (dx.backbuffers[bb], bbstate, D3D12_RESOURCE_STATE_COPY_DEST);
		transition (dx.finalTex.res, dx.finalTex.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
		dx.cmd->CopyResource (dx.backbuffers[bb], dx.finalTex.res);
		transition (dx.backbuffers[bb], bbstate, D3D12_RESOURCE_STATE_PRESENT);
		transition (dx.finalTex.res, dx.finalTex.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		// (a screenshot reads the image back when it is taken, DXR_ReadbackPresent: copied
		// into the readback buffer with every frame it was 33 MB a frame at 3840x2160 over the
		// bus, which took the GPU longer than the rest of a frame of the rasterizer)
		dx.shotTex = &dx.finalTex;
	}

	// Paced flips (Qualcomm): a second present within the same refresh period
	// would replace the flip that is still pending in the display driver, so the
	// frame is executed without one.  Rendering stays unthrottled (timedemo), the
	// next frame is shown instead.
	bool present = true;
	if (view3d && dx.paceFlips && !(vid_vsync.value > 0) && Sys_FloatTime () - dx.lastPresent < dx.presentInterval)
		present = false;
	submit_frame (present);
	if (!present) dx.numUnpresented++;
	else if (view3d) dx.numPresented++;
	else dx.numOverlayOnly++;
	}
	if (view3d)
	{
		if (dx.rasterFrame || dx.drawnFrame)
		{
			// nothing was traced: the denoiser's history is stale once the tracer comes back
			dx.rasterFrame = false;
			dx.drawnFrame = false;
			dx.fusedFrame = false;
			dx.historyValid = false;
		}
		else
		{
			dx.histIndex ^= 1;
			dx.historyValid = true;
		}
		dx.failedFrames = 0;
	}
}

// records the copy of a window sized image (in COPY_SOURCE state) into the readback buffer
static void record_readback (GpuTexture &image)
{
	D3D12_TEXTURE_COPY_LOCATION dstl = {}, srcl = {};
	dstl.pResource = dx.readback.res;
	dstl.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	dstl.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
	dstl.PlacedFootprint.Footprint.Width = dx.width;
	dstl.PlacedFootprint.Footprint.Height = dx.height;
	dstl.PlacedFootprint.Footprint.Depth = 1;
	dstl.PlacedFootprint.Footprint.RowPitch = (UINT)align_up (dx.width * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
	srcl.pResource = image.res;
	srcl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	srcl.SubresourceIndex = 0;
	dx.cmd->CopyTextureRegion (&dstl, 0, 0, 0, &srcl, nullptr);
}

// The image presented last, read back (rt_screenshot, rt_autoshot): it is copied into the
// readback buffer now, in a command list of its own.  The final image keeps it until the next
// frame is composited.
extern "C" qboolean DXR_ReadbackPresent (unsigned *dst)
{
	if (!dx.inited || !dx.readback.res)
		return false;
	if (dx.frameOpen)
		DXR_Present ();
	GpuTexture *shot = dx.shotTex;
	if (!shot || !shot->res || dxr_device_lost || dx.frameOpen || !begin_frame ())
		return false;
	D3D12_RESOURCE_STATES was = shot->state;
	transition (shot->res, shot->state, D3D12_RESOURCE_STATE_COPY_SOURCE);
	record_readback (*shot);
	transition (shot->res, shot->state, was);
	submit_frame (false);
	wait_gpu_idle ();
	byte *p = nullptr;
	D3D12_RANGE rr = {0, dx.readback.size};
	if (FAILED (dx.readback.res->Map (0, &rr, (void **)&p)))
		return false;
	UINT pitch = (UINT)align_up (dx.width * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
	for (int y=0 ; y<dx.height ; y++)
	{
		const unsigned *row = (const unsigned *)(p + (size_t)y * pitch);
		for (int x=0 ; x<dx.width ; x++)
		{
			unsigned c = row[x];		// R8G8B8A8 -> 0x00RRGGBB
			dst[y * dx.width + x] = 0xff000000u | ((c & 0xff) << 16) | (c & 0xff00) | ((c >> 16) & 0xff);
		}
	}
	D3D12_RANGE wr = {0, 0};
	dx.readback.res->Unmap (0, &wr);
	return true;
}
