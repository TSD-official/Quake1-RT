/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// vk_backend.cpp -- the Vulkan backend of the Windows builds (rt_api 1)
//
// The counterpart of the Direct3D 12 backend (dxr/dxr_backend.cpp) and of the
// Metal backend of the macOS build (mtl/mtl_backend.mm), behind the same DXR_
// functions (rt/rt_gpu.c hands the engine's calls to the backend that runs).
// Like the Metal backend it presents every frame of the game for as long as it
// runs, whatever renders it:
//
//   * the GPU tracer (rt_mode 2): the path tracer of dxr/shaders/pathtrace.hlsl
//     as a compute shader with ray queries (VK_KHR_ray_query) against a top
//     level acceleration structure rebuilt every frame, bottom level structures
//     per mesh (opaque / alpha tested geometry, the sky and liquids in a structure
//     of their own behind a mask bit, the particle mesh rebuilt every frame into
//     one of two), then the SVGF denoiser;
//   * the GPU rasterizer (rt_mode 3): the scene drawn into a visibility image
//     (dxr/shaders/raster.hlsl), shaded with the map's lightmaps by a kernel
//     (pathtrace.hlsl with RT_RASTER) that writes the tracer's G-buffer;
//   * the software rasterizer's own image (rt_mode 0) and the CPU tracer's
//     (rt_mode 1), which the composite takes as they are;
//   * the 2D layer alone (console, menus, loading).
//
// The shaders are those of the Direct3D 12 backend, compiled to SPIR-V with the
// Vulkan SDK's dxc (-spirv).  Their resources are bindless as in Direct3D 12:
// ResourceDescriptorHeap is one array of mutable descriptors
// (VK_EXT_mutable_descriptor_type, set 1), indexed by the slots of the frame
// constants; set 0 has the frame constants (a dynamic uniform buffer: every pass
// has its own copy), the acceleration structure and the two samplers; the
// constants of a single pass are push constants.
//
// Memory comes from a small sub-allocator (blocks of 64 MB); a frame slot's
// uploads go through a ring of host visible memory; resources a frame in flight
// may still use are destroyed when its slot comes round again.
//
// Presentation: the finished image (window sized, R8G8B8A8) is blitted into a
// swap chain image.  Without vid_vsync the swap chain is in mailbox mode where the
// driver has it (a newer frame takes the place of one that has not been shown, and
// no frame waits for the display: what DisplayFeed does on a Mac), else immediate
// (tearing, vid_tearing) or FIFO.  With vid_vsync it is FIFO.

#define VK_USE_PLATFORM_WIN32_KHR
#define NOMINMAX
#include <windows.h>
#include <vulkan/vulkan.h>
#include <vector>
#include <string>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdarg>
#include <algorithm>

#define RT_GPU_NAME(x)	VKB_##x
extern "C" {
#include "../rt/rt_gpu.h"
#include "../rt/rt_local.h"
#include "rtquake_amdnr.h"		// the interface of rtquake_amdnr.dll, an optional library (rt_nr on a Radeon's matrix cores)
extern cvar_t vid_vsync;
extern cvar_t vid_tearing;
extern cvar_t rt_fg;
extern cvar_t rt_fg_debug;
extern cvar_t rt_log;
extern cvar_t rt_fg_probe;
extern cvar_t rt_nr_scale;
extern cvar_t rt_nr_intensity;
extern cvar_t rt_nr_profile;
extern cvar_t rt_nr_detail;
extern cvar_t rt_nr_autostart;
extern cvar_t rt_nr_amd;
extern cvar_t rt_nr_async;
extern cvar_t rt_fg_dlss;
extern unsigned char vid_curpal[256*3];
extern unsigned *vid_rt_image;			// (winquake.h) the CPU tracer's image: screen sized, 0x00RRGGBB
extern int vid_rt_active;
int R_LightPoint (vec3_t p);
}
#include "../dxr/shaders/rt_shared.hlsli"

// SPIR-V of the shaders (vk_*_spv.h, built by CMakeLists.txt from dxr/shaders)
#include "vk_pathtrace_spv.h"
#include "vk_raster_shade_spv.h"
#include "vk_raster_final_spv.h"
#include "vk_denoise_spv.h"
#include "vk_composite_spv.h"
#include "vk_picture_spv.h"
#include "vk_fg_spv.h"
#include "vk_raster_vs_spv.h"
#include "vk_raster_ps_spv.h"
#include "vk_raster_alpha_ps_spv.h"
#include "vk_billboard_ps_spv.h"
#include "vk_flame_vs_spv.h"
#include "vk_flame_ps_spv.h"
#include "vk_flame_resolve_spv.h"

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------
static void vk_log (const char *fmt, ...)
{
	char	buf[1024];
	va_list	ap;
	va_start (ap, fmt);
	vsnprintf (buf, sizeof(buf), fmt, ap);
	va_end (ap);
	Con_Printf ("Vulkan: %s\n", buf);
}

#define VK_CHECK(expr) do { VkResult r__ = (expr); if (r__ != VK_SUCCESS) { vk_log ("%s failed (%d) at line %d", #expr, (int)r__, __LINE__); return false; } } while (0)

static VkDeviceSize align_up (VkDeviceSize v, VkDeviceSize a) { return (v + a - 1) & ~(a - 1); }

static bool vk_device_lost = false;
static bool wait_gpu_idle (void);
static void amd_stop (void);

// ---------------------------------------------------------------------------
// state
// ---------------------------------------------------------------------------
static const uint32_t	FRAMES_IN_FLIGHT = 2;
static const uint32_t	HEAP_SIZE = 16384;
static const int		FG_MAX_GENERATED = 3;
static const float		PROJ_ZFAR = 65536.0f;
static const VkDeviceSize UPLOAD_RING = 32ull << 20;		// upload memory of a frame slot to begin with
static const VkDeviceSize CONST_RING = 1ull << 20;		// frame constants of a frame slot (every pass has its own copy)
static const VkDeviceSize BLOCK_SIZE = 64ull << 20;		// memory blocks of the sub-allocator

// heap slots (FrameConstants names them), the Direct3D 12 backend's and the ones only
// this backend has
enum
{
	SLOT_VERTICES = 0, SLOT_TRIS, SLOT_MESHES, SLOT_INSTANCES, SLOT_MATERIALS, SLOT_LIGHTS, SLOT_LIGHTLISTS,
	SLOT_SURFS, SLOT_LIGHTDATA, SLOT_LIGHTDATA_RGB, SLOT_SKY0, SLOT_SKY5 = SLOT_SKY0 + 5,
	SLOT_SKY_SOLID, SLOT_SKY_ALPHA, SLOT_PALETTE, SLOT_OVERLAY,
	SLOT_COLOR, SLOT_ALBEDO, SLOT_EMISSIVE, SLOT_NORMALDEPTH0, SLOT_WPOS, SLOT_OBJID0,
	SLOT_HISTORY0, SLOT_HISTORY1, SLOT_MOMENTS0, SLOT_MOMENTS1, SLOT_TMP0, SLOT_TMP1,
	SLOT_NORMALDEPTH1, SLOT_OBJID1, SLOT_FINAL,		// (the geometry's second images, see create_render_targets)
	SLOT_RASTER_COLOR, SLOT_RASTER_DEPTH,	// the software rasterizer's view (DXR_RenderRasterFrame)
	SLOT_CURPAL,							// the palette as the engine shifted it (sRGB)
	SLOT_VISIBILITY, SLOT_LAYER0, SLOT_LAYER1, SLOT_LAYER2,	// the rasterizer (rt_mode 3)
	SLOT_VIEWPIC,							// a picture of the view (the CPU tracer's image, the view the network changed)
	SLOT_VIEWPIC_UAV,
	SLOT_NR_IN, SLOT_NR_OUT, SLOT_NR_IN_UAV, SLOT_NR_MOTION_UAV,	// the network's picture and its answer (rt_nr)
	SLOT_NRPIC, SLOT_NRPIC_UAV,				// the view with what the network changed, viewport sized
	SLOT_NRVIEW0_UAV, SLOT_NRVIEW1_UAV,		// the views the network's answer goes on a frame later (rt_nr_async)
	SLOT_FG_PIC0, SLOT_FG_PIC1, SLOT_FG_PIC0_UAV, SLOT_FG_PIC1_UAV,
	SLOT_FG_GEO0, SLOT_FG_GEO1, SLOT_FG_GEO0_UAV, SLOT_FG_GEO1_UAV,
	SLOT_FG_MID, SLOT_FG_MID_UAV, SLOT_FG_FINAL, SLOT_FG_FINAL_LAST = SLOT_FG_FINAL + FG_MAX_GENERATED - 1, SLOT_FG_MOTION,
	SLOT_FLAME_ACC, SLOT_FLAME_SPAN,		// the flames (rt_flame): their sums and the stretch of the ray through fire (flame.hlsl)
	SLOT_DRAWZ, SLOT_TILES,					// the rasterizer's depth buffer for flame_ps, its tiles of 8x8 pixels with billboards
	SLOT_TEXTURES			// material textures start here
};

// The types of this file have internal linkage (an anonymous namespace): the Direct3D 12
// backend has structures of the same names (FrameRes, GpuMeshRec, ...) with other
// members, and the linker would take one file's inline member functions for both.
namespace {

// --- memory ---
struct MemBlock
{
	VkDeviceMemory		mem = VK_NULL_HANDLE;
	VkDeviceSize		size = 0;
	uint32_t			type = 0;
	bool				image = false;		// (buffers and images never share a block: bufferImageGranularity)
	bool				dedicated = false;
	void				*map = nullptr;
	std::vector<std::pair<VkDeviceSize, VkDeviceSize>> freeList;	// offset, size; sorted by offset
};

struct Mem
{
	int					block = -1;
	VkDeviceSize		offset = 0, size = 0;
	void				*map = nullptr;
};

enum MemKind { MEM_DEVICE, MEM_UPLOAD, MEM_READBACK };

struct VBuf
{
	VkBuffer			buf = VK_NULL_HANDLE;
	Mem					mem;
	VkDeviceSize		size = 0;
	VkDeviceAddress		addr = 0;
	VkBuffer			heapOf = VK_NULL_HANDLE;	// the buffer the heap slot of this one was written for
};

struct VTex
{
	VkImage				img = VK_NULL_HANDLE;
	VkImageView			view = VK_NULL_HANDLE;
	Mem					mem;
	uint32_t			w = 0, h = 0;
	VkFormat			fmt = VK_FORMAT_UNDEFINED;
	VkImageLayout		layout = VK_IMAGE_LAYOUT_UNDEFINED;
	VkImageAspectFlags	aspect = VK_IMAGE_ASPECT_COLOR_BIT;
	VkImageView			heapOf = VK_NULL_HANDLE;
};

struct VAccel
{
	VkAccelerationStructureKHR as = VK_NULL_HANDLE;
	VBuf				buf;
	VkDeviceAddress		addr = 0;
};

// something a frame in flight may still use: destroyed when its slot comes round again
struct Garbage
{
	VkBuffer			buf = VK_NULL_HANDLE;
	VkImage				img = VK_NULL_HANDLE;
	VkImageView			view = VK_NULL_HANDLE;
	VkAccelerationStructureKHR as = VK_NULL_HANDLE;
	Mem					mem;
};

struct GpuMeshRec
{
	int					cpu_mesh = -1;
	int					version = -1;
	uint32_t			vertOffset = 0, numVerts = 0, vertCapacity = 0;
	uint32_t			triOffset = 0, nOpaque = 0, nAlpha = 0, nSpecial = 0, triCapacity = 0;
	uint32_t			idxOffset = 0;
	VAccel				blas, blasSpecial;
	// dynamic meshes (particles/sprites) are rebuilt every frame into one of
	// FRAMES_IN_FLIGHT structures per part; [0] = opaque/alpha part, [1] = special part
	VAccel				dynBlas[2][FRAMES_IN_FLIGHT];
	bool				dynHas[2] = { false, false };
	uint32_t			dynCur = 0;
	bool				dynamic = false;
	bool				valid = false;
};

struct FrameRes
{
	VkCommandPool		pool = VK_NULL_HANDLE;
	VkCommandBuffer		cmd = VK_NULL_HANDLE;
	VkFence				fence = VK_NULL_HANDLE;
	bool				submitted = false;
	VBuf				upload;
	VkDeviceSize		uploadPos = 0;
	VBuf				consts;
	VkDeviceSize		constPos = 0;
	VkDescriptorSet		set0 = VK_NULL_HANDLE;
	VkSemaphore			acquire = VK_NULL_HANDLE;	// the swap chain image is there
	bool				timed = false;				// the frame resolved its timestamps
	VkCommandBuffer		tail = VK_NULL_HANDLE;		// the frame's commands after its picture went to the network on the compute queue
	VkCommandBuffer		rec = VK_NULL_HANDLE;		// the one being recorded: cmd, then tail
	uint64_t			nrDone = 0;					// compLine's value once the network's pass of the frame is done
	std::vector<Garbage> garbage;
};

// the extension functions (vkGetDeviceProcAddr)
static PFN_vkCreateAccelerationStructureKHR				pvkCreateAccelerationStructureKHR;
static PFN_vkDestroyAccelerationStructureKHR			pvkDestroyAccelerationStructureKHR;
static PFN_vkGetAccelerationStructureBuildSizesKHR		pvkGetAccelerationStructureBuildSizesKHR;
static PFN_vkCmdBuildAccelerationStructuresKHR			pvkCmdBuildAccelerationStructuresKHR;
static PFN_vkGetAccelerationStructureDeviceAddressKHR	pvkGetAccelerationStructureDeviceAddressKHR;

static struct VkState
{
	bool				inited = false;
	HWND				hwnd = nullptr;
	int					width = 0, height = 0;
	int					rw = 0, rh = 0;
	VkInstance			instance = VK_NULL_HANDLE;
	VkPhysicalDevice	gpu = VK_NULL_HANDLE;
	VkDevice			device = VK_NULL_HANDLE;
	VkQueue				queue = VK_NULL_HANDLE;
	uint32_t			queueFamily = 0;
	// a queue of a family that computes without graphics: rtquake_amdnr.dll's network runs
	// there, beside the graphics queue's work (rt_nr_async); two timelines order the queues
	VkQueue				compQueue = VK_NULL_HANDLE;
	uint32_t			compFamily = 0;
	VkSemaphore			gfxLine = VK_NULL_HANDLE;		// signaled by the part of a frame that hands the network its picture
	VkSemaphore			compLine = VK_NULL_HANDLE;		// signaled by the network's passes
	uint64_t			gfxValue = 0, compValue = 0;	// the last values submitted
	uint64_t			tailWait = 0;					// the frame's last part waits for compLine to reach this (0: no wait)
	struct CompCmd
	{
		VkCommandPool	pool = VK_NULL_HANDLE;
		VkCommandBuffer	cmd = VK_NULL_HANDLE;
		uint64_t		done = 0;						// compLine's value once its pass is done
	}					comp[4];						// the network's passes, in turn
	int					compNext = 0;
	VkPhysicalDeviceMemoryProperties memProps = {};
	VkPhysicalDeviceProperties props = {};
	VkDeviceSize		uboAlign = 256;
	VkDeviceSize		scratchAlign = 256;
	bool				canTrace = false;			// acceleration structures and ray queries
	bool				coopMatrix = false;			// VK_KHR_cooperative_matrix is on (rtquake_amdnr.dll runs on it)
	bool				canDraw = false;			// the rasterizer's pipelines were made
	bool				fragStores = false;			// fragmentStoresAndAtomics: billboard_ps marks the tiles it draws into
	char				adapterName[256] = "none";
	uint32_t			vendorId = 0;
	double				timestampPeriod = 1.0;		// nanoseconds a tick

	// presentation
	VkSurfaceKHR		surface = VK_NULL_HANDLE;
	VkSwapchainKHR		swapchain = VK_NULL_HANDLE;
	VkFormat			swapFormat = VK_FORMAT_B8G8R8A8_UNORM;
	VkPresentModeKHR	presentMode = VK_PRESENT_MODE_FIFO_KHR;
	uint32_t			swapW = 0, swapH = 0;		// the swap chain's size (the window's client area)
	uint32_t			swapMinImages = 2;			// minImageCount of the surface: how many images may be acquired at once follows from it
	bool				swapVsync = false;			// what vid_vsync was when the swap chain was made
	std::vector<VkImage> swapImages;
	std::vector<VkSemaphore> presentSem;			// one per swap chain image: the image may be presented
	bool				swapStale = false;			// out of date: made again before the next present
	bool				haveMailbox = false, haveImmediate = false;

	// descriptors and pipelines
	VkDescriptorSetLayout set0Layout = VK_NULL_HANDLE, heapLayout = VK_NULL_HANDLE;
	VkDescriptorPool	pool = VK_NULL_HANDLE;
	VkDescriptorSet		heap = VK_NULL_HANDLE;
	VkPipelineLayout	layout = VK_NULL_HANDLE;
	VkSampler			linearWrap = VK_NULL_HANDLE, pointWrap = VK_NULL_HANDLE;
	VkPipeline			tracePso = VK_NULL_HANDLE, denoisePso = VK_NULL_HANDLE, compositePso = VK_NULL_HANDLE;
	VkPipeline			picturePso = VK_NULL_HANDLE, fgPso = VK_NULL_HANDLE, shadePso = VK_NULL_HANDLE;
	VkPipeline			finalPso = VK_NULL_HANDLE;		// the lean frame in one pass: shaded, the flames added, composited (RT_RASTER_FINAL)
	VkPipeline			drawPso = VK_NULL_HANDLE, drawAlphaPso = VK_NULL_HANDLE, billboardPso = VK_NULL_HANDLE;
	VkPipeline			flamePso = VK_NULL_HANDLE, flameResolvePso = VK_NULL_HANDLE;	// the flames' volumes (rt_flame, flame.hlsl)
	VkQueryPool			queries = VK_NULL_HANDLE;

	FrameRes			frames[FRAMES_IN_FLIGHT];
	uint32_t			frameIndex = 0;
	double				slotWaitMs = 0;		// begin_frame waited this long for the GPU (rt_scene.stats.wait_ms)
	int					frameCounter = 0;
	bool				frameOpen = false;			// a 3D view was recorded for this update (the command buffer is open)
	bool				cmdOpen = false;			// the slot's command buffer is recording

	// geometry arenas
	VBuf				vertices, tris, indices;
	std::vector<GpuVertex> cpuVerts;
	std::vector<GpuTri>	cpuTris;
	std::vector<uint32_t> cpuIdx;
	bool				arenaDirty = false;
	std::vector<int>	dirtyMeshes;
	std::vector<GpuMeshRec> meshes;
	VBuf				meshBuf;
	std::vector<GpuMesh> cpuMeshes;

	// scene data
	VBuf				materials, lights, lightlists, surfs, lightdata, lightdataRgb, palette, curpal, instances;
	byte                curpalBytes[256*3] = {};
	bool                curpalValid = false;
	std::vector<VTex>	textures;
	VTex				skyFaces[6], skySolid, skyAlpha, overlay;
	VAccel				tlas;
	VBuf				blasScratch, tlasScratch;
	int					sceneVersion = -1;
	int					uploadedMapVersion = -1;
	int					lightsMapVersion = -1;
	int					remapVersion = -1;
	std::vector<uint32_t> remap;

	// render targets
	VTex				color, albedo, emissive, normalDepth[2], wpos, objid[2], history[2], moments[2], tmp[2];
	VTex				finalTex;
	VTex				visibility, drawZ, drawLayer[3];		// the rasterizer's, render sized
	VTex				tiles;						// a mark for every tile of 8x8 pixels a billboard was drawn into (raster.hlsl)
	uint32_t			tileMark = 0;				// the mark of the open frame (FrameConstants.misc3.x)
	bool				tilesNew = false;			// the tiles were just made: cleared to no mark before their first use
	VTex				flameAcc, flameSpan;					// the flames' (rt_flame), render sized, made when first used
	VTex				rasterColor, rasterDepth;				// the software rasterizer's view
	VTex				viewPic;								// a picture of the view (the CPU tracer's image)
	// neural rendering (rt_nr): the picture the network is given and its motion (rt_nr_scale
	// sized), its answer, and the view with what it changed (viewport sized)
	VTex				nrIn, nrMotion, nrOut, nrPic;
	VBuf				nrReadback;
	std::vector<byte>	nrAnswer;
	double				nrRetryAt = 0;
	bool				nrAnswering = false, nrSaid = false;
	int					nrFrames = 0;
	VBuf				readback;
	VTex				*shot = nullptr;			// the window sized image presented last, which a screenshot reads back (DXR_ReadbackPresent)
	int					histIndex = 0;
	bool				historyValid = false;

	// the open frame
	FrameConstants		fc;
	bool				haveConstants = false;
	bool				rasterFrame = false;		// the open frame shows the software rasterizer's view
	bool				drawnFrame = false;			// ... was drawn by the GPU rasterizer
	bool				drawLayers = true;			// ... has sprites or particles
	bool				flamesFrame = false;		// ... has flames (rt_flame)
	bool				fusedFrame = false;			// ... is shaded in DXR_Present, with the flames and the composite (finalPso)
	uint32_t			fusedArgs[8] = {};			// its pass's constants (FinalArgs: the flames)
	bool				cpuFrame = false;			// this update's view is the CPU tracer's image
	bool				softFrame = false;			// this update's image is the software rasterizer's own
	int					failedFrames = 0;
	bool				fsrSaid = false;

	double				gpuTraceMs = 0, gpuDenoiseMs = 0, gpuCompositeMs = 0;
	double				lastPresent = 0;
	double				refresh = 1.0 / 60.0;
	int					numPresented = 0, numOverlayOnly = 0, numOverlaySkipped = 0;
	bool				swapMany = false;			// the swap chain was made for the images of frame generation (more of them, FIFO)
	VkSemaphore			acquireMany[FRAMES_IN_FLIGHT][8] = {};	// a frame with generated frames acquires up to eight images

	// the present probe (rt_fg_probe): VK_KHR_present_id2 and VK_KHR_present_wait2 say
	// when an image came on the screen
	bool				surfaceCaps2 = false;		// the instance has VK_KHR_get_surface_capabilities2
	bool				presentWait2 = false;		// the device has present ids and waits for them
	bool				swapPresentWait = false;	// ... and the swap chain was made for them
	uint64_t			presentId = 0;				// the id of the last present that had one
	uint32_t			swapGen = 0;				// counts the swap chains: an id belongs to one
	SRWLOCK				swapLock = SRWLOCK_INIT;	// acquires, presents and waits on the swap chain are externally synchronized
} vx;
static PFN_vkWaitForPresent2KHR						pvkWaitForPresent2KHR;
static PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR	pvkGetPhysicalDeviceSurfaceCapabilities2KHR;

// frame generation (rt_fg): the pictures of the last two frames (the 3D view as it is
// displayed), their geometry (view depth and object id of every render pixel), the
// generated picture, and the generated frames (such a picture under the 2D layer)
struct FgState
{
	VTex				pic[2], geo[2], mid, final[FG_MAX_GENERATED];
	int					numFinal = 0;
	VBuf				motion;			// a GpuFgMotion for every object id
	int					vw = 0, vh = 0, gw = 0, gh = 0;
	int					cur = 0;		// which of pic / geo belongs to the frame being made
	bool				havePrev = false;
	int					prevFrame = 0;
	float4				prevWarp = {}, prevBlendScale = {}, prevBlendAdd = {};
	struct Xf { float m[3][4]; float inv[3][4]; int frame; };
	std::vector<Xf>		xf;
	bool				failed = false;
	double				interval = 0;	// time between two rendered frames, smoothed (0 = not known)
	double				recent[5] = {};
	int					recentNext = 0;
	double				lastFrame = 0;
	double				lastWait = 0;	// what the last frame's presents waited for the display (taken off the frame time)
	bool				active = false;
	double				syncUntil = 0;	// until then the display's pace is kept (FIFO) after generated frames
	int					generated = 0, images = 0, plain = 0, lastImages = 1;
	bool				dlssSaid = false;
	double				idleSince = 0;	// rt_fg is on and frames have been too fast for it since then (0: they are not)
	bool				idleSaid = false;	// ... which was said in the console
};

}	// namespace

static FgState fg;

static std::vector<MemBlock> blocks;
static int vk_images_presented;

// ---------------------------------------------------------------------------
// memory
// ---------------------------------------------------------------------------
static int find_memory_type (uint32_t bits, MemKind kind)
{
	VkMemoryPropertyFlags want[3];
	int nwant = 0;
	if (kind == MEM_DEVICE)
	{
		want[nwant++] = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
		want[nwant++] = 0;
	}
	else if (kind == MEM_UPLOAD)
	{
		want[nwant++] = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
		want[nwant++] = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	}
	else
	{
		want[nwant++] = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
		want[nwant++] = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	}
	for (int w=0 ; w<nwant ; w++)
		for (uint32_t i=0 ; i<vx.memProps.memoryTypeCount ; i++)
			if ((bits & (1u << i)) && (vx.memProps.memoryTypes[i].propertyFlags & want[w]) == want[w])
				return (int)i;
	return -1;
}

static bool mem_alloc (const VkMemoryRequirements &req, MemKind kind, bool image, Mem &out)
{
	int type = find_memory_type (req.memoryTypeBits, kind);
	if (type < 0)
	{
		vk_log ("no memory type for an allocation of %llu bytes", (unsigned long long)req.size);
		return false;
	}
	bool host = kind != MEM_DEVICE;
	VkDeviceSize align = req.alignment ? req.alignment : 1;
	// a large allocation gets a block of its own
	if (req.size < BLOCK_SIZE / 2)
	{
		for (size_t b=0 ; b<blocks.size () ; b++)
		{
			MemBlock &k = blocks[b];
			if (!k.mem || k.dedicated || k.type != (uint32_t)type || k.image != image)
				continue;
			for (size_t f=0 ; f<k.freeList.size () ; f++)
			{
				VkDeviceSize ofs = align_up (k.freeList[f].first, align);
				VkDeviceSize end = k.freeList[f].first + k.freeList[f].second;
				if (ofs + req.size > end)
					continue;
				// split the free range: what lies before the aligned offset and after the allocation
				VkDeviceSize before = ofs - k.freeList[f].first, after = end - (ofs + req.size);
				VkDeviceSize start = k.freeList[f].first;
				k.freeList.erase (k.freeList.begin () + f);
				if (after > 0)
					k.freeList.insert (k.freeList.begin () + f, std::make_pair (ofs + req.size, after));
				if (before > 0)
					k.freeList.insert (k.freeList.begin () + f, std::make_pair (start, before));
				out.block = (int)b;
				out.offset = ofs;
				out.size = req.size;
				out.map = k.map ? (char *)k.map + ofs : nullptr;
				return true;
			}
		}
	}
	MemBlock k;
	k.size = req.size < BLOCK_SIZE / 2 ? BLOCK_SIZE : req.size;
	k.type = (uint32_t)type;
	k.image = image;
	k.dedicated = req.size >= BLOCK_SIZE / 2;
	VkMemoryAllocateFlagsInfo flags = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO };
	flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
	VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
	ai.pNext = image ? nullptr : &flags;
	ai.allocationSize = k.size;
	ai.memoryTypeIndex = (uint32_t)type;
	if (vkAllocateMemory (vx.device, &ai, nullptr, &k.mem) != VK_SUCCESS)
	{
		vk_log ("could not allocate %llu MB of memory", (unsigned long long)(k.size >> 20));
		return false;
	}
	if (host && vkMapMemory (vx.device, k.mem, 0, VK_WHOLE_SIZE, 0, &k.map) != VK_SUCCESS)
	{
		vkFreeMemory (vx.device, k.mem, nullptr);
		return false;
	}
	if (req.size < k.size)
		k.freeList.push_back (std::make_pair (req.size, k.size - req.size));
	// a block that was freed whole is used again
	int slot = -1;
	for (size_t b=0 ; b<blocks.size () && slot < 0 ; b++)
		if (!blocks[b].mem)
			slot = (int)b;
	if (slot < 0)
	{
		slot = (int)blocks.size ();
		blocks.push_back (k);
	}
	else
		blocks[slot] = k;
	out.block = slot;
	out.offset = 0;
	out.size = req.size;
	out.map = blocks[slot].map;
	return true;
}

static void mem_free (Mem &m)
{
	if (m.block < 0 || m.block >= (int)blocks.size ())
	{
		m = Mem ();
		return;
	}
	MemBlock &k = blocks[m.block];
	if (k.dedicated)
	{
		if (k.map) vkUnmapMemory (vx.device, k.mem);
		vkFreeMemory (vx.device, k.mem, nullptr);
		k = MemBlock ();
		m = Mem ();
		return;
	}
	// back into the free list, merged with its neighbours
	auto &fl = k.freeList;
	size_t i = 0;
	while (i < fl.size () && fl[i].first < m.offset)
		i++;
	fl.insert (fl.begin () + i, std::make_pair (m.offset, m.size));
	if (i + 1 < fl.size () && fl[i].first + fl[i].second == fl[i+1].first)
	{
		fl[i].second += fl[i+1].second;
		fl.erase (fl.begin () + i + 1);
	}
	if (i > 0 && fl[i-1].first + fl[i-1].second == fl[i].first)
	{
		fl[i-1].second += fl[i].second;
		fl.erase (fl.begin () + i);
	}
	m = Mem ();
}

static void free_blocks (void)
{
	for (auto &k : blocks)
	{
		if (!k.mem)
			continue;
		if (k.map) vkUnmapMemory (vx.device, k.mem);
		vkFreeMemory (vx.device, k.mem, nullptr);
	}
	blocks.clear ();
}

// ---------------------------------------------------------------------------
// resources
// ---------------------------------------------------------------------------
static const VkBufferUsageFlags BUF_STORAGE = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
	| VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

static void destroy_buffer (VBuf &b)
{
	if (b.buf) vkDestroyBuffer (vx.device, b.buf, nullptr);
	mem_free (b.mem);
	b = VBuf ();
}

static void destroy_texture (VTex &t)
{
	if (t.view) vkDestroyImageView (vx.device, t.view, nullptr);
	if (t.img) vkDestroyImage (vx.device, t.img, nullptr);
	mem_free (t.mem);
	t = VTex ();
}

static void destroy_accel (VAccel &a)
{
	if (a.as) pvkDestroyAccelerationStructureKHR (vx.device, a.as, nullptr);
	destroy_buffer (a.buf);
	a = VAccel ();
}

// hands a resource to the current slot's garbage: destroyed when the slot comes round again
static void retire_buffer (VBuf &b)
{
	if (!b.buf)
		return;
	Garbage g;
	g.buf = b.buf;
	g.mem = b.mem;
	vx.frames[vx.frameIndex].garbage.push_back (g);
	b = VBuf ();
}

static void retire_texture (VTex &t)
{
	if (!t.img)
		return;
	Garbage g;
	g.img = t.img;
	g.view = t.view;
	g.mem = t.mem;
	vx.frames[vx.frameIndex].garbage.push_back (g);
	t = VTex ();
}

static void retire_accel (VAccel &a)
{
	if (!a.as)
		return;
	Garbage g;
	g.as = a.as;
	g.buf = a.buf.buf;
	g.mem = a.buf.mem;
	vx.frames[vx.frameIndex].garbage.push_back (g);
	a = VAccel ();
}

static void collect_garbage (FrameRes &f)
{
	for (auto &g : f.garbage)
	{
		if (g.as) pvkDestroyAccelerationStructureKHR (vx.device, g.as, nullptr);
		if (g.view) vkDestroyImageView (vx.device, g.view, nullptr);
		if (g.img) vkDestroyImage (vx.device, g.img, nullptr);
		if (g.buf) vkDestroyBuffer (vx.device, g.buf, nullptr);
		mem_free (g.mem);
	}
	f.garbage.clear ();
}

static bool create_buffer (VBuf &b, VkDeviceSize size, VkBufferUsageFlags usage, MemKind kind, bool shared = false)
{
	VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bi.size = size < 256 ? 256 : size;
	bi.usage = usage;
	bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	// (shared: the graphics queue's family and the compute queue's use it, the network's buffers)
	uint32_t families[2] = { vx.queueFamily, vx.compFamily };
	if (shared && vx.compQueue)
	{
		bi.sharingMode = VK_SHARING_MODE_CONCURRENT;
		bi.queueFamilyIndexCount = 2;
		bi.pQueueFamilyIndices = families;
	}
	b = VBuf ();
	VK_CHECK (vkCreateBuffer (vx.device, &bi, nullptr, &b.buf));
	VkMemoryRequirements req;
	vkGetBufferMemoryRequirements (vx.device, b.buf, &req);
	if (!mem_alloc (req, kind, false, b.mem))
	{
		vkDestroyBuffer (vx.device, b.buf, nullptr);
		b = VBuf ();
		return false;
	}
	VK_CHECK (vkBindBufferMemory (vx.device, b.buf, blocks[b.mem.block].mem, b.mem.offset));
	b.size = bi.size;
	if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
	{
		VkBufferDeviceAddressInfo ai = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
		ai.buffer = b.buf;
		b.addr = vkGetBufferDeviceAddress (vx.device, &ai);
	}
	return true;
}

static bool create_texture (VTex &t, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT)
{
	VkImageCreateInfo ii = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ii.imageType = VK_IMAGE_TYPE_2D;
	ii.format = fmt;
	ii.extent = { w, h, 1 };
	ii.mipLevels = 1;
	ii.arrayLayers = 1;
	ii.samples = VK_SAMPLE_COUNT_1_BIT;
	ii.tiling = VK_IMAGE_TILING_OPTIMAL;
	ii.usage = usage;
	ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	t = VTex ();
	VK_CHECK (vkCreateImage (vx.device, &ii, nullptr, &t.img));
	VkMemoryRequirements req;
	vkGetImageMemoryRequirements (vx.device, t.img, &req);
	if (!mem_alloc (req, MEM_DEVICE, true, t.mem))
	{
		vkDestroyImage (vx.device, t.img, nullptr);
		t = VTex ();
		return false;
	}
	VK_CHECK (vkBindImageMemory (vx.device, t.img, blocks[t.mem.block].mem, t.mem.offset));
	VkImageViewCreateInfo vi = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	vi.image = t.img;
	vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vi.format = fmt;
	vi.subresourceRange = { aspect, 0, 1, 0, 1 };
	VK_CHECK (vkCreateImageView (vx.device, &vi, nullptr, &t.view));
	t.w = w; t.h = h; t.fmt = fmt; t.aspect = aspect;
	t.layout = VK_IMAGE_LAYOUT_UNDEFINED;
	return true;
}

// ---------------------------------------------------------------------------
// commands: barriers, the heap
// ---------------------------------------------------------------------------
static VkCommandBuffer cmd (void)
{
	return vx.frames[vx.frameIndex].rec;
}

// orders everything that came before against everything that follows (as the Direct3D
// 12 backend's UAV barriers on all resources do)
static void barrier_all (void)
{
	VkMemoryBarrier2 mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
	mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
	VkDependencyInfo di = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	di.memoryBarrierCount = 1;
	di.pMemoryBarriers = &mb;
	vkCmdPipelineBarrier2 (cmd (), &di);
}

static void transition_image (VkImage img, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to)
{
	VkImageMemoryBarrier2 ib = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	ib.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	ib.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
	ib.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	ib.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
	ib.oldLayout = from;
	ib.newLayout = to;
	ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	ib.image = img;
	ib.subresourceRange = { aspect, 0, 1, 0, 1 };
	VkDependencyInfo di = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	di.imageMemoryBarrierCount = 1;
	di.pImageMemoryBarriers = &ib;
	vkCmdPipelineBarrier2 (cmd (), &di);
}

static void transition (VTex &t, VkImageLayout to)
{
	if (t.layout == to)
		return;
	transition_image (t.img, t.aspect, t.layout, to);
	t.layout = to;
}

static void heap_write (uint32_t slot, VkDescriptorType type, const VkDescriptorImageInfo *ii, const VkDescriptorBufferInfo *bi)
{
	VkWriteDescriptorSet w = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	w.dstSet = vx.heap;
	w.dstBinding = 0;
	w.dstArrayElement = slot;
	w.descriptorCount = 1;
	w.descriptorType = type;
	w.pImageInfo = ii;
	w.pBufferInfo = bi;
	vkUpdateDescriptorSets (vx.device, 1, &w, 0, nullptr);
}

static void heap_buffer (uint32_t slot, VkBuffer b, VkDeviceSize size)
{
	VkDescriptorBufferInfo bi = { b, 0, size };
	heap_write (slot, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi);
}

static void heap_sampled (uint32_t slot, VkImageView v, VkImageLayout layout)
{
	VkDescriptorImageInfo ii = { VK_NULL_HANDLE, v, layout };
	heap_write (slot, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii, nullptr);
}

static void heap_storage (uint32_t slot, VkImageView v)
{
	VkDescriptorImageInfo ii = { VK_NULL_HANDLE, v, VK_IMAGE_LAYOUT_GENERAL };
	heap_write (slot, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii, nullptr);
}

// the slot of a buffer that changes during play is written only when the buffer behind
// it changes: a frame in flight may read the slot (retire_visible waits for the GPU)
static void ensure_heap_buffer (VBuf &b, uint32_t slot)
{
	if (b.heapOf == b.buf)
		return;
	heap_buffer (slot, b.buf, VK_WHOLE_SIZE);
	b.heapOf = b.buf;
}

static void ensure_heap_sampled (VTex &t, uint32_t slot)
{
	if (t.heapOf == t.view)
		return;
	heap_sampled (slot, t.view, VK_IMAGE_LAYOUT_GENERAL);
	t.heapOf = t.view;
}

// A buffer or texture whose heap slot frames in flight read is replaced (it grew, a map
// loaded): those frames must finish before the slot is rewritten.  Rare.
static void retire_visible_buffer (VBuf &b)
{
	if (!b.buf)
		return;
	wait_gpu_idle ();
	retire_buffer (b);
}

static void retire_visible_texture (VTex &t)
{
	if (!t.img)
		return;
	wait_gpu_idle ();
	retire_texture (t);
}

// ---------------------------------------------------------------------------
// uploads: a ring of host visible memory per frame slot
// ---------------------------------------------------------------------------
static bool upload_alloc (VkDeviceSize size, VkDeviceSize align, void **cpu, VkBuffer *buf, VkDeviceSize *offset, VkDeviceAddress *addr = nullptr)
{
	FrameRes &f = vx.frames[vx.frameIndex];
	VkDeviceSize pos = align_up (f.uploadPos, align);
	if (!f.upload.buf || pos + size > f.upload.size)
	{
		VkDeviceSize newsize = f.upload.size ? f.upload.size * 2 : UPLOAD_RING;
		while (newsize < size + (1 << 20)) newsize *= 2;
		retire_buffer (f.upload);
		if (!create_buffer (f.upload, newsize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
			| VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, MEM_UPLOAD))
			return false;
		pos = 0;
	}
	*cpu = (char *)f.upload.mem.map + pos;
	*buf = f.upload.buf;
	*offset = pos;
	if (addr) *addr = f.upload.addr + pos;
	f.uploadPos = pos + size;
	return true;
}

static bool upload_buffer_range (VBuf &dst, VkDeviceSize offset, const void *data, VkDeviceSize size)
{
	if (size == 0)
		return true;
	void *cpu; VkBuffer src; VkDeviceSize ofs;
	if (!upload_alloc (size, 16, &cpu, &src, &ofs))
		return false;
	memcpy (cpu, data, (size_t)size);
	VkBufferCopy c = { ofs, offset, size };
	vkCmdCopyBuffer (cmd (), src, dst.buf, 1, &c);
	return true;
}

// uploads into a device buffer, made or grown as needed
static bool upload_buffer (VBuf &dst, const void *data, VkDeviceSize size)
{
	if (size == 0)
		size = 16;
	if (!dst.buf || dst.size < size)
	{
		retire_visible_buffer (dst);
		VkDeviceSize cap = 4096;
		while (cap < size) cap *= 2;
		if (!create_buffer (dst, cap, BUF_STORAGE, MEM_DEVICE))
			return false;
	}
	if (!data)
		return true;
	return upload_buffer_range (dst, 0, data, size);
}

static bool upload_texture (VTex &t, const void *data, uint32_t w, uint32_t h, uint32_t bpp, VkFormat fmt, VkImageLayout finalLayout = VK_IMAGE_LAYOUT_GENERAL)
{
	if (!t.img || t.w != w || t.h != h || t.fmt != fmt)
	{
		retire_visible_texture (t);
		// (sampled only: an sRGB format is no storage image)
		if (!create_texture (t, w, h, fmt, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT))
			return false;
	}
	VkDeviceSize size = (VkDeviceSize)w * h * bpp;
	void *cpu; VkBuffer src; VkDeviceSize ofs;
	if (!upload_alloc (size, 16, &cpu, &src, &ofs))
		return false;
	memcpy (cpu, data, (size_t)size);
	transition (t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
	VkBufferImageCopy c = {};
	c.bufferOffset = ofs;
	c.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	c.imageExtent = { w, h, 1 };
	vkCmdCopyBufferToImage (cmd (), src, t.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
	transition (t, finalLayout);
	return true;
}

// ---------------------------------------------------------------------------
// frames
// ---------------------------------------------------------------------------
static bool wait_fence_slot (FrameRes &f)
{
	if (!f.submitted)
		return true;
	for (;;)
	{
		VkResult r = vkWaitForFences (vx.device, 1, &f.fence, VK_TRUE, 2000000000ull);
		if (r == VK_SUCCESS)
			break;
		if (r == VK_ERROR_DEVICE_LOST)
		{
			if (!vk_device_lost)
				vk_log ("the device was lost - disabling the Vulkan tracer (rt_mode 1 renders)");
			vk_device_lost = true;
			Cvar_SetValue ("rt_mode", 1);
			return false;
		}
		if (r != VK_TIMEOUT)
			return false;
		vk_log ("warning: waiting more than 2 seconds for the GPU");
	}
	f.submitted = false;
	return true;
}

// waits until the timelines of the queues reach these values (0: that one is not waited for)
static bool wait_lines (uint64_t gfx, uint64_t comp)
{
	VkSemaphore sems[2];
	uint64_t values[2];
	uint32_t n = 0;
	if (gfx && vx.gfxLine) { sems[n] = vx.gfxLine; values[n++] = gfx; }
	if (comp && vx.compLine) { sems[n] = vx.compLine; values[n++] = comp; }
	if (!n)
		return true;
	VkSemaphoreWaitInfo wi = { VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
	wi.semaphoreCount = n;
	wi.pSemaphores = sems;
	wi.pValues = values;
	for (;;)
	{
		VkResult r = vkWaitSemaphores (vx.device, &wi, 2000000000ull);
		if (r == VK_SUCCESS)
			return true;
		if (r == VK_ERROR_DEVICE_LOST)
		{
			if (!vk_device_lost)
				vk_log ("the device was lost - disabling the Vulkan tracer (rt_mode 1 renders)");
			vk_device_lost = true;
			Cvar_SetValue ("rt_mode", 1);
			return false;
		}
		if (r != VK_TIMEOUT)
			return false;
		vk_log ("warning: waiting more than 2 seconds for the GPU");
	}
}

static bool wait_gpu_idle (void)
{
	if (!vx.device)
		return false;
	// (a slot whose command buffer is being recorded has nothing on the GPU, but the part of
	// it that went to the GPU before the network's pass, and the passes, the timelines say)
	for (uint32_t i=0 ; i<FRAMES_IN_FLIGHT ; i++)
		if (!wait_fence_slot (vx.frames[i]))
			return false;
	return wait_lines (vx.gfxValue, vx.compValue);
}

static void read_timestamps (uint32_t slot)
{
	uint64_t t[4] = {};
	if (vkGetQueryPoolResults (vx.device, vx.queries, slot * 4, 4, sizeof(t), t, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
		return;
	double k = vx.timestampPeriod / 1e6;
	if (t[1] > t[0])
	{
		vx.gpuTraceMs = (double)(t[1] - t[0]) * k;
		vx.gpuDenoiseMs = t[2] > t[1] ? (double)(t[2] - t[1]) * k : 0;
		vx.gpuCompositeMs = t[3] > t[2] ? (double)(t[3] - t[2]) * k : 0;
	}
}

// Starts recording the frame of the current slot: waits until the GPU finished the
// frame that used the slot before, then recycles what that frame retired.
static bool begin_frame (void)
{
	FrameRes &f = vx.frames[vx.frameIndex];
	double tw = Sys_FloatTime ();
	if (!wait_fence_slot (f))
		return false;
	// With the network a frame behind (rt_nr_async), the frame that used the slot is done
	// before its network's pass, which the frame after it shows: that pass too.  The frames
	// are then recorded no further ahead of the screen than when every frame waits for its
	// own network, and the network's queue does not fill up ahead of it.
	if (f.nrDone && !wait_lines (0, f.nrDone))
		return false;
	f.nrDone = 0;
	vx.slotWaitMs = (Sys_FloatTime () - tw) * 1000.0;
	if (f.timed)
		read_timestamps (vx.frameIndex);
	f.timed = false;
	collect_garbage (f);
	f.uploadPos = 0;
	f.constPos = 0;
	vkResetCommandPool (vx.device, f.pool, 0);
	VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	f.rec = f.cmd;
	vx.tailWait = 0;
	if (vkBeginCommandBuffer (f.cmd, &bi) != VK_SUCCESS)
		return false;
	vkCmdResetQueryPool (f.cmd, vx.queries, vx.frameIndex * 4, 4);
	vx.cmdOpen = true;
	// images that were made since the last frame start in an undefined layout: the
	// shaders see every render target in the general one
	VTex *targets[] = { &vx.color, &vx.albedo, &vx.emissive, &vx.normalDepth[0], &vx.wpos, &vx.objid[0], &vx.history[0], &vx.history[1],
		&vx.moments[0], &vx.moments[1], &vx.tmp[0], &vx.tmp[1], &vx.normalDepth[1], &vx.objid[1], &vx.finalTex,
		&vx.nrIn, &vx.nrMotion, &vx.nrPic };
	for (VTex *t : targets)
		if (t->img && t->layout == VK_IMAGE_LAYOUT_UNDEFINED)
			transition (*t, VK_IMAGE_LAYOUT_GENERAL);
	return true;
}

static void timestamp (int index)
{
	vkCmdWriteTimestamp2 (cmd (), VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, vx.queries, vx.frameIndex * 4 + index);
}

// Submits the slot's command buffer, waiting for the swap chain images it copies into
// (where the copies are made: the frame's earlier work does not wait for the display)
// and signaling their present semaphores, and moves on to the next slot.  (After its
// picture went to the network on the compute queue, the command buffer is the frame's
// second, which waits for the network's pass whose answer it puts on the view.)
static bool submit_frame (int nimages = 0, const uint32_t *images = nullptr, const VkSemaphore *acquires = nullptr)
{
	FrameRes &f = vx.frames[vx.frameIndex];
	vkEndCommandBuffer (f.rec);
	vx.cmdOpen = false;
	vx.frameOpen = false;
	vkResetFences (vx.device, 1, &f.fence);
	VkSemaphoreSubmitInfo waits[9] = {}, signals[8] = {};
	if (nimages > 8) nimages = 8;
	for (int k=0 ; k<nimages ; k++)
	{
		waits[k].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
		waits[k].semaphore = acquires[k];
		waits[k].stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
		signals[k].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
		signals[k].semaphore = vx.presentSem[images[k]];
		signals[k].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	}
	uint32_t nwaits = (uint32_t)nimages;
	if (vx.tailWait)
	{
		waits[nwaits].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
		waits[nwaits].semaphore = vx.compLine;
		waits[nwaits].value = vx.tailWait;
		waits[nwaits].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		nwaits++;
		vx.tailWait = 0;
	}
	VkCommandBufferSubmitInfo cb = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	cb.commandBuffer = f.rec;
	VkSubmitInfo2 si = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	si.waitSemaphoreInfoCount = nwaits;
	si.pWaitSemaphoreInfos = waits;
	si.commandBufferInfoCount = 1;
	si.pCommandBufferInfos = &cb;
	si.signalSemaphoreInfoCount = (uint32_t)nimages;
	si.pSignalSemaphoreInfos = signals;
	VkResult r = vkQueueSubmit2 (vx.queue, 1, &si, f.fence);
	if (r != VK_SUCCESS)
	{
		if (r == VK_ERROR_DEVICE_LOST)
		{
			vk_device_lost = true;
			Cvar_SetValue ("rt_mode", 1);
		}
		vk_log ("vkQueueSubmit2 failed (%d)", (int)r);
		return false;
	}
	f.submitted = true;
	vx.frameCounter++;
	vx.frameIndex = (vx.frameIndex + 1) % FRAMES_IN_FLIGHT;
	return true;
}

// A frame that was recorded but is not presented (a minimized window, a failed pass, a
// size change): its commands are submitted all the same, without a swap chain image.
// They are what the backend knows to have happened - the uploads, the acceleration
// structures, the layouts its images were put in - and thrown away, the images would
// not be in the layouts the backend thinks they are in.
static void discard_frame (void)
{
	if (vx.cmdOpen)
		submit_frame ();
	vx.cmdOpen = false;
	vx.frameOpen = false;
}

// binds a copy of the constants for the passes recorded next (every pass has its own)
static bool bind_constants (const FrameConstants &fc, VkPipelineBindPoint bp = VK_PIPELINE_BIND_POINT_COMPUTE)
{
	FrameRes &f = vx.frames[vx.frameIndex];
	VkDeviceSize pos = align_up (f.constPos, vx.uboAlign);
	if (pos + sizeof(fc) > f.consts.size)
	{
		vk_log ("the frame constants of a frame do not fit their ring");
		return false;
	}
	memcpy ((char *)f.consts.mem.map + pos, &fc, sizeof(fc));
	f.constPos = pos + sizeof(fc);
	uint32_t dyn = (uint32_t)pos;
	VkDescriptorSet sets[2] = { f.set0, vx.heap };
	vkCmdBindDescriptorSets (cmd (), bp, vx.layout, 0, 2, sets, 1, &dyn);
	return true;
}

static void dispatch (VkPipeline pso, const uint32_t *k4, int w, int h)
{
	vkCmdBindPipeline (cmd (), VK_PIPELINE_BIND_POINT_COMPUTE, pso);
	uint32_t zero[4] = { 0, 0, 0, 0 };
	vkCmdPushConstants (cmd (), vx.layout, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, k4 ? k4 : zero);
	vkCmdDispatch (cmd (), (uint32_t)(w + 7) / 8, (uint32_t)(h + 7) / 8, 1);
}

// an a-trous iteration of the denoiser with the given step: a group filters 8x8 pixels of the
// lattice of the step (denoise.hlsl), step x step groups for every block of 8 steps by 8 steps
static void dispatch_atrous (VkPipeline pso, const uint32_t *k4, int w, int h, uint32_t step)
{
	vkCmdBindPipeline (cmd (), VK_PIPELINE_BIND_POINT_COMPUTE, pso);
	vkCmdPushConstants (cmd (), vx.layout, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, k4);
	vkCmdDispatch (cmd (), ((uint32_t)(w + 8 * step - 1) / (8 * step)) * step, ((uint32_t)(h + 8 * step - 1) / (8 * step)) * step, 1);
}

// ---------------------------------------------------------------------------
// device, swap chain, pipelines
// ---------------------------------------------------------------------------
static bool create_swapchain (void);

static VkShaderModule make_module (const unsigned char *code, size_t size)
{
	std::vector<uint32_t> words ((size + 3) / 4);
	memcpy (words.data (), code, size);
	VkShaderModuleCreateInfo ci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	ci.codeSize = size;
	ci.pCode = words.data ();
	VkShaderModule m = VK_NULL_HANDLE;
	if (vkCreateShaderModule (vx.device, &ci, nullptr, &m) != VK_SUCCESS)
		return VK_NULL_HANDLE;
	return m;
}

static VkPipeline make_compute (const unsigned char *code, size_t size, const char *name)
{
	VkShaderModule m = make_module (code, size);
	if (!m)
	{
		vk_log ("the shader %s could not be loaded", name);
		return VK_NULL_HANDLE;
	}
	VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	ci.stage.module = m;
	ci.stage.pName = "main";
	ci.layout = vx.layout;
	VkPipeline p = VK_NULL_HANDLE;
	if (vkCreateComputePipelines (vx.device, VK_NULL_HANDLE, 1, &ci, nullptr, &p) != VK_SUCCESS)
	{
		vk_log ("the shader %s did not compile", name);
		p = VK_NULL_HANDLE;
	}
	vkDestroyShaderModule (vx.device, m, nullptr);
	return p;
}

// the rasterizer's pipelines (raster.hlsl): what is seen into the visibility image with
// depth (reversed: nearer is greater), and the sprites and particles added up into the
// three layer images against that depth
// (kind: 0 the opaque ranges, 1 the sprites and particles, 2 the alpha tested ranges)
static VkPipeline make_draw_pipeline (int kind)
{
	const bool billboards = kind == 1;
	VkShaderModule vs = make_module (g_vk_raster_vs, sizeof(g_vk_raster_vs));
	VkShaderModule ps = billboards ? make_module (g_vk_billboard_ps, sizeof(g_vk_billboard_ps))
		: kind == 2 ? make_module (g_vk_raster_alpha_ps, sizeof(g_vk_raster_alpha_ps)) : make_module (g_vk_raster_ps, sizeof(g_vk_raster_ps));
	VkPipeline p = VK_NULL_HANDLE;
	if (vs && ps)
	{
		VkPipelineShaderStageCreateInfo st[2] = {};
		st[0].sType = st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
		st[0].module = vs;
		st[0].pName = "raster_vs";
		st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
		st[1].module = ps;
		st[1].pName = billboards ? "billboard_ps" : kind == 2 ? "raster_alpha_ps" : "raster_ps";
		VkPipelineVertexInputStateCreateInfo vi = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
		VkPipelineInputAssemblyStateCreateInfo ia = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
		ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
		VkPipelineViewportStateCreateInfo vp = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
		vp.viewportCount = 1;
		vp.scissorCount = 1;
		VkPipelineRasterizationStateCreateInfo rs = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
		rs.polygonMode = VK_POLYGON_MODE_FILL;
		rs.cullMode = VK_CULL_MODE_NONE;
		rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
		rs.lineWidth = 1.0f;
		VkPipelineMultisampleStateCreateInfo ms = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
		ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
		VkPipelineDepthStencilStateCreateInfo ds = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
		ds.depthTestEnable = VK_TRUE;
		ds.depthWriteEnable = billboards ? VK_FALSE : VK_TRUE;
		ds.depthCompareOp = billboards ? VK_COMPARE_OP_GREATER_OR_EQUAL : VK_COMPARE_OP_GREATER;
		VkPipelineColorBlendAttachmentState att[3] = {};
		for (int i=0 ; i<3 ; i++)
		{
			att[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
			if (billboards)
			{
				// everything adds up, but the alpha of the second layer image: that is what the
				// layers let through, the product of 1 - coverage
				att[i].blendEnable = VK_TRUE;
				att[i].colorBlendOp = att[i].alphaBlendOp = VK_BLEND_OP_ADD;
				att[i].srcColorBlendFactor = att[i].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
				att[i].srcAlphaBlendFactor = i == 1 ? VK_BLEND_FACTOR_ZERO : VK_BLEND_FACTOR_ONE;
				att[i].dstAlphaBlendFactor = i == 1 ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_ONE;
			}
		}
		VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
		cb.attachmentCount = billboards ? 3 : 1;
		cb.pAttachments = att;
		VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		VkPipelineDynamicStateCreateInfo dy = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
		dy.dynamicStateCount = 2;
		dy.pDynamicStates = dyn;
		VkFormat colorFmts[3] = { VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT };
		VkFormat visFmt = VK_FORMAT_R32G32_UINT;
		VkPipelineRenderingCreateInfo ri = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
		ri.colorAttachmentCount = billboards ? 3 : 1;
		ri.pColorAttachmentFormats = billboards ? colorFmts : &visFmt;
		ri.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
		VkGraphicsPipelineCreateInfo ci = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
		ci.pNext = &ri;
		ci.stageCount = 2;
		ci.pStages = st;
		ci.pVertexInputState = &vi;
		ci.pInputAssemblyState = &ia;
		ci.pViewportState = &vp;
		ci.pRasterizationState = &rs;
		ci.pMultisampleState = &ms;
		ci.pDepthStencilState = &ds;
		ci.pColorBlendState = &cb;
		ci.pDynamicState = &dy;
		ci.layout = vx.layout;
		if (vkCreateGraphicsPipelines (vx.device, VK_NULL_HANDLE, 1, &ci, nullptr, &p) != VK_SUCCESS)
			p = VK_NULL_HANDLE;
	}
	if (vs) vkDestroyShaderModule (vx.device, vs, nullptr);
	if (ps) vkDestroyShaderModule (vx.device, ps, nullptr);
	return p;
}

// the flames' volumes (flame.hlsl): every face adds into the first image (rgb: the fire's
// light, a: the length inside, both with the sign of the side the ray crosses it from); the
// second keeps the nearest entry (red, blended to the minimum) and the farthest exit (alpha, to
// the maximum).  No depth (flame_ps compares with the view's depth itself), both sides.
static VkPipeline make_flame_pipeline (void)
{
	VkShaderModule vs = make_module (g_vk_flame_vs, sizeof(g_vk_flame_vs));
	VkShaderModule ps = make_module (g_vk_flame_ps, sizeof(g_vk_flame_ps));
	VkPipeline p = VK_NULL_HANDLE;
	if (vs && ps)
	{
		VkPipelineShaderStageCreateInfo st[2] = {};
		st[0].sType = st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
		st[0].module = vs;
		st[0].pName = "flame_vs";
		st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
		st[1].module = ps;
		st[1].pName = "flame_ps";
		VkPipelineVertexInputStateCreateInfo vi = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
		VkPipelineInputAssemblyStateCreateInfo ia = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
		ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
		VkPipelineViewportStateCreateInfo vp = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
		vp.viewportCount = 1;
		vp.scissorCount = 1;
		VkPipelineRasterizationStateCreateInfo rs = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
		rs.polygonMode = VK_POLYGON_MODE_FILL;
		rs.cullMode = VK_CULL_MODE_NONE;
		rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
		rs.lineWidth = 1.0f;
		VkPipelineMultisampleStateCreateInfo ms = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
		ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
		VkPipelineDepthStencilStateCreateInfo ds = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
		VkPipelineColorBlendAttachmentState att[2] = {};
		for (int i=0 ; i<2 ; i++)
		{
			att[i].blendEnable = VK_TRUE;
			att[i].srcColorBlendFactor = att[i].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
			att[i].srcAlphaBlendFactor = att[i].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
			att[i].colorBlendOp = i ? VK_BLEND_OP_MIN : VK_BLEND_OP_ADD;
			att[i].alphaBlendOp = i ? VK_BLEND_OP_MAX : VK_BLEND_OP_ADD;
			att[i].colorWriteMask = i ? (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_A_BIT)
				: (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT);
		}
		VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
		cb.attachmentCount = 2;
		cb.pAttachments = att;
		VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		VkPipelineDynamicStateCreateInfo dy = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
		dy.dynamicStateCount = 2;
		dy.pDynamicStates = dyn;
		VkFormat colorFmts[2] = { VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT };
		VkPipelineRenderingCreateInfo ri = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
		ri.colorAttachmentCount = 2;
		ri.pColorAttachmentFormats = colorFmts;
		VkGraphicsPipelineCreateInfo ci = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
		ci.pNext = &ri;
		ci.stageCount = 2;
		ci.pStages = st;
		ci.pVertexInputState = &vi;
		ci.pInputAssemblyState = &ia;
		ci.pViewportState = &vp;
		ci.pRasterizationState = &rs;
		ci.pMultisampleState = &ms;
		ci.pDepthStencilState = &ds;
		ci.pColorBlendState = &cb;
		ci.pDynamicState = &dy;
		ci.layout = vx.layout;
		if (vkCreateGraphicsPipelines (vx.device, VK_NULL_HANDLE, 1, &ci, nullptr, &p) != VK_SUCCESS)
			p = VK_NULL_HANDLE;
	}
	if (vs) vkDestroyShaderModule (vx.device, vs, nullptr);
	if (ps) vkDestroyShaderModule (vx.device, ps, nullptr);
	return p;
}

static bool create_layouts (void)
{
	// samplers: s0 linear wrap, s1 point wrap
	VkSamplerCreateInfo si = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
	si.magFilter = si.minFilter = VK_FILTER_LINEAR;
	si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
	si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	si.maxLod = VK_LOD_CLAMP_NONE;
	VK_CHECK (vkCreateSampler (vx.device, &si, nullptr, &vx.linearWrap));
	si.magFilter = si.minFilter = VK_FILTER_NEAREST;
	si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
	VK_CHECK (vkCreateSampler (vx.device, &si, nullptr, &vx.pointWrap));

	// set 0: b0 the frame constants, t0 the acceleration structure (binding 2), s0 and s1
	// (bindings 4 and 5) -- the register shifts of the SPIR-V (CMakeLists.txt)
	VkDescriptorSetLayoutBinding b0[4] = {};
	b0[0].binding = 0;
	b0[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
	b0[0].descriptorCount = 1;
	b0[0].stageFlags = VK_SHADER_STAGE_ALL;
	b0[1].binding = 2;
	b0[1].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
	b0[1].descriptorCount = 1;
	b0[1].stageFlags = VK_SHADER_STAGE_ALL;
	b0[2].binding = 4;
	b0[2].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
	b0[2].descriptorCount = 1;
	b0[2].stageFlags = VK_SHADER_STAGE_ALL;
	b0[2].pImmutableSamplers = &vx.linearWrap;
	b0[3].binding = 5;
	b0[3].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
	b0[3].descriptorCount = 1;
	b0[3].stageFlags = VK_SHADER_STAGE_ALL;
	b0[3].pImmutableSamplers = &vx.pointWrap;
	VkDescriptorBindingFlags f0[4] = { 0, VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, 0, 0 };
	if (!vx.canTrace)
	{
		// (no acceleration structures: the binding is left out, and so is the tracer)
		b0[1] = b0[3];
		b0[1].pImmutableSamplers = &vx.pointWrap;
		f0[1] = 0;
	}
	VkDescriptorSetLayoutBindingFlagsCreateInfo bf0 = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO };
	bf0.bindingCount = vx.canTrace ? 4 : 3;
	bf0.pBindingFlags = f0;
	VkDescriptorSetLayoutCreateInfo l0 = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	l0.pNext = &bf0;
	l0.bindingCount = vx.canTrace ? 4 : 3;
	l0.pBindings = b0;
	VK_CHECK (vkCreateDescriptorSetLayout (vx.device, &l0, nullptr, &vx.set0Layout));

	// set 1: the heap, one array of mutable descriptors
	VkDescriptorType types[3] = { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER };
	VkMutableDescriptorTypeListEXT tl = { 3, types };
	VkMutableDescriptorTypeCreateInfoEXT mt = { VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT };
	mt.mutableDescriptorTypeListCount = 1;
	mt.pMutableDescriptorTypeLists = &tl;
	VkDescriptorBindingFlags f1 = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
	VkDescriptorSetLayoutBindingFlagsCreateInfo bf1 = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO };
	bf1.pNext = &mt;
	bf1.bindingCount = 1;
	bf1.pBindingFlags = &f1;
	VkDescriptorSetLayoutBinding b1 = {};
	b1.binding = 0;
	b1.descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
	b1.descriptorCount = HEAP_SIZE;
	b1.stageFlags = VK_SHADER_STAGE_ALL;
	VkDescriptorSetLayoutCreateInfo l1 = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	l1.pNext = &bf1;
	l1.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
	l1.bindingCount = 1;
	l1.pBindings = &b1;
	VK_CHECK (vkCreateDescriptorSetLayout (vx.device, &l1, nullptr, &vx.heapLayout));

	VkDescriptorSetLayout sets[2] = { vx.set0Layout, vx.heapLayout };
	VkPushConstantRange pr = { VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32 };	// (16 bytes for most passes, 32 for the flames)
	VkPipelineLayoutCreateInfo pl = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	pl.setLayoutCount = 2;
	pl.pSetLayouts = sets;
	pl.pushConstantRangeCount = 1;
	pl.pPushConstantRanges = &pr;
	VK_CHECK (vkCreatePipelineLayout (vx.device, &pl, nullptr, &vx.layout));

	// the pool: the heap, and set 0 of every frame slot
	VkDescriptorPoolSize ps[4] = {};
	ps[0].type = VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
	ps[0].descriptorCount = HEAP_SIZE;
	ps[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
	ps[1].descriptorCount = FRAMES_IN_FLIGHT;
	ps[2].type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
	ps[2].descriptorCount = FRAMES_IN_FLIGHT;
	ps[3].type = VK_DESCRIPTOR_TYPE_SAMPLER;
	ps[3].descriptorCount = FRAMES_IN_FLIGHT * 2;
	VkMutableDescriptorTypeCreateInfoEXT mtp = { VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT };
	VkMutableDescriptorTypeListEXT tlp[4] = { { 3, types }, { 0, nullptr }, { 0, nullptr }, { 0, nullptr } };
	mtp.mutableDescriptorTypeListCount = 4;
	mtp.pMutableDescriptorTypeLists = tlp;
	if (!vx.canTrace)
		ps[2] = ps[3];		// (no acceleration structure descriptors)
	VkDescriptorPoolCreateInfo pi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	pi.pNext = &mtp;
	pi.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
	pi.maxSets = 1 + FRAMES_IN_FLIGHT;
	pi.poolSizeCount = vx.canTrace ? 4 : 3;
	pi.pPoolSizes = ps;
	VK_CHECK (vkCreateDescriptorPool (vx.device, &pi, nullptr, &vx.pool));

	VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ai.descriptorPool = vx.pool;
	ai.descriptorSetCount = 1;
	ai.pSetLayouts = &vx.heapLayout;
	VK_CHECK (vkAllocateDescriptorSets (vx.device, &ai, &vx.heap));
	for (uint32_t i=0 ; i<FRAMES_IN_FLIGHT ; i++)
	{
		ai.pSetLayouts = &vx.set0Layout;
		VK_CHECK (vkAllocateDescriptorSets (vx.device, &ai, &vx.frames[i].set0));
	}
	return true;
}

static bool create_pipelines (void)
{
	vx.compositePso = make_compute (g_vk_composite, sizeof(g_vk_composite), "composite");
	vx.picturePso = make_compute (g_vk_picture, sizeof(g_vk_picture), "picture");
	if (!vx.compositePso || !vx.picturePso)
		return false;
	if (vx.canTrace)
	{
		vx.tracePso = make_compute (g_vk_pathtrace, sizeof(g_vk_pathtrace), "pathtrace");
		vx.denoisePso = make_compute (g_vk_denoise, sizeof(g_vk_denoise), "denoise");
		if (!vx.tracePso || !vx.denoisePso)
		{
			vk_log ("the tracer's shaders are not available: rt_mode 2 falls back to the CPU tracer");
			vx.canTrace = false;
		}
	}
	// the rasterizer: without it rt_mode 3 falls back to the software rasterizer
	vx.shadePso = make_compute (g_vk_raster_shade, sizeof(g_vk_raster_shade), "raster_shade");
	vx.finalPso = make_compute (g_vk_raster_final, sizeof(g_vk_raster_final), "raster_final");	// (without it a lean frame takes the three passes)
	vx.drawPso = make_draw_pipeline (0);
	vx.drawAlphaPso = make_draw_pipeline (2);
	vx.billboardPso = make_draw_pipeline (1);
	if (!vx.denoisePso)
		vx.denoisePso = make_compute (g_vk_denoise, sizeof(g_vk_denoise), "denoise");
	vx.canDraw = vx.shadePso && vx.drawPso && vx.drawAlphaPso && vx.billboardPso;
	if (!vx.canDraw)
		vk_log ("the rasterizer's pipelines could not be made: rt_mode 3 is not available");
	vx.fgPso = make_compute (g_vk_fg, sizeof(g_vk_fg), "fg");
	// the flames' volumes (rt_flame): without them the flames are Quake's models
	vx.flamePso = make_flame_pipeline ();
	vx.flameResolvePso = vx.flamePso ? make_compute (g_vk_flame_resolve, sizeof(g_vk_flame_resolve), "flame_resolve") : VK_NULL_HANDLE;
	rt_gpu_flames = (vx.flamePso && vx.flameResolvePso) ? 1 : 0;
	if (!rt_gpu_flames)
		vk_log ("the flames' pipelines could not be made: rt_flame draws Quake's models");
	return true;
}

static bool create_render_targets (int rw, int rh)
{
	const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	VkFormat momentsFmt = VK_FORMAT_R32G32B32A32_SFLOAT;
	{
		VkFormatProperties fp = {};
		vkGetPhysicalDeviceFormatProperties (vx.gpu, VK_FORMAT_R32G32_SFLOAT, &fp);
		if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)
			momentsFmt = VK_FORMAT_R32G32_SFLOAT;
	}
	struct { VTex *t; uint32_t slot; VkFormat fmt; } list[] = {
		{ &vx.color, SLOT_COLOR, VK_FORMAT_R16G16B16A16_SFLOAT },
		{ &vx.albedo, SLOT_ALBEDO, VK_FORMAT_R16G16B16A16_SFLOAT },
		{ &vx.emissive, SLOT_EMISSIVE, VK_FORMAT_R16G16B16A16_SFLOAT },
		// (the geometry the denoiser reprojects with: two images of each by turns, see the
		// Direct3D 12 backend's create_render_targets)
		{ &vx.normalDepth[0], SLOT_NORMALDEPTH0, VK_FORMAT_R32G32B32A32_SFLOAT },
		{ &vx.normalDepth[1], SLOT_NORMALDEPTH1, VK_FORMAT_R32G32B32A32_SFLOAT },
		{ &vx.wpos, SLOT_WPOS, VK_FORMAT_R32G32B32A32_SFLOAT },
		{ &vx.objid[0], SLOT_OBJID0, VK_FORMAT_R32_UINT },
		{ &vx.objid[1], SLOT_OBJID1, VK_FORMAT_R32_UINT },
		{ &vx.history[0], SLOT_HISTORY0, VK_FORMAT_R16G16B16A16_SFLOAT },
		{ &vx.history[1], SLOT_HISTORY1, VK_FORMAT_R16G16B16A16_SFLOAT },
		{ &vx.moments[0], SLOT_MOMENTS0, momentsFmt },		// (two numbers: RG32F where it can be a storage image)
		{ &vx.moments[1], SLOT_MOMENTS1, momentsFmt },
		{ &vx.tmp[0], SLOT_TMP0, VK_FORMAT_R16G16B16A16_SFLOAT },
		{ &vx.tmp[1], SLOT_TMP1, VK_FORMAT_R16G16B16A16_SFLOAT },
	};
	// (the flames' images are made at the new size when they are used: ensure_flame_targets)
	destroy_texture (vx.flameAcc);
	destroy_texture (vx.flameSpan);
	for (auto &e : list)
	{
		destroy_texture (*e.t);
		if (!create_texture (*e.t, rw, rh, e.fmt, usage))
			return false;
		heap_storage (e.slot, e.t->view);
	}
	vx.rw = rw;
	vx.rh = rh;
	vx.historyValid = false;
	return true;
}

// what the rasterizer draws into, at the render resolution: made when it is first used
static bool ensure_draw_targets (int rw, int rh)
{
	if (vx.visibility.img && (int)vx.visibility.w == rw && (int)vx.visibility.h == rh)
		return true;
	destroy_texture (vx.visibility);
	destroy_texture (vx.drawZ);
	destroy_texture (vx.tiles);
	for (int i=0 ; i<3 ; i++)
		destroy_texture (vx.drawLayer[i]);
	const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	// (the depth buffer is sampled too: flame_ps compares with it)
	bool ok = create_texture (vx.visibility, rw, rh, VK_FORMAT_R32G32_UINT, usage)
		&& create_texture (vx.drawZ, rw, rh, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_DEPTH_BIT)
		&& create_texture (vx.tiles, (rw + 7) / 8, (rh + 7) / 8, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
	for (int i=0 ; i<3 && ok ; i++)
		ok = create_texture (vx.drawLayer[i], rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, usage);
	if (!ok)
	{
		destroy_texture (vx.visibility);
		return false;
	}
	heap_storage (SLOT_VISIBILITY, vx.visibility.view);
	for (int i=0 ; i<3 ; i++)
		heap_storage (SLOT_LAYER0 + i, vx.drawLayer[i].view);
	heap_sampled (SLOT_DRAWZ, vx.drawZ.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	heap_storage (SLOT_TILES, vx.tiles.view);
	vx.tilesNew = true;
	return true;
}

// the flames' images (rt_flame), render sized: color attachments of flame_ps, storage images
// of flame_resolve.  Made when a frame first has flames (create_render_targets drops them
// when the size changes, with the GPU idle).
static bool ensure_flame_targets (int rw, int rh)
{
	if (vx.flameAcc.img && (int)vx.flameAcc.w == rw && (int)vx.flameAcc.h == rh)
		return true;
	if (vx.flameAcc.img)
		wait_gpu_idle ();		// (frames in flight use them)
	destroy_texture (vx.flameAcc);
	destroy_texture (vx.flameSpan);
	const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
	if (!create_texture (vx.flameAcc, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, usage)
		|| !create_texture (vx.flameSpan, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, usage))
	{
		destroy_texture (vx.flameAcc);
		destroy_texture (vx.flameSpan);
		return false;
	}
	heap_storage (SLOT_FLAME_ACC, vx.flameAcc.view);
	heap_storage (SLOT_FLAME_SPAN, vx.flameSpan.view);
	return true;
}

static bool choose_present_mode (bool vsync, VkPresentModeKHR &mode)
{
	mode = VK_PRESENT_MODE_FIFO_KHR;
	if (!vsync)
	{
		if (vx.haveMailbox)
			mode = VK_PRESENT_MODE_MAILBOX_KHR;
		else if (vx.haveImmediate && vid_tearing.value != 0)
			mode = VK_PRESENT_MODE_IMMEDIATE_KHR;
	}
	return true;
}

// ---------------------------------------------------------------------------
// rt_fg_probe, the -fgprobe switch (a diagnostic): when does an image come on the
// screen?  Where the swap chain was made for present ids and waits for them
// (VK_KHR_present_id2 and VK_KHR_present_wait2), every present carries an id, and a
// thread asks the swap chain every half millisecond which of them have been
// presented.  When the probe is switched off, or the backend shuts down, the times
// between them are printed in refresh periods of the display (rt_log: each one), as
// the Metal backend does: the backend's counts say what was handed over, this says
// what was shown.  The swap chain is externally synchronized: the thread's questions
// and the main thread's acquires and presents take turns (vx.swapLock).
//
// A driver that has the extensions without answering (AMD's, November 2026: every
// question comes back VK_ERROR_UNKNOWN) gets what can be known without it: when the
// images were handed over, how many refresh periods each was to stay (in FIFO mode,
// which frame generation uses, the display keeps to that as long as the next image is
// there in time), and how long frames waited for swap chain images.
// ---------------------------------------------------------------------------
namespace {
struct PresentProbe
{
	enum { MAX = 16384 };
	bool			on = false;
	bool			said = false;			// "this swap chain cannot say" was said
	HANDLE			thread = nullptr;
	volatile LONG	stop = 0;
	volatile LONG	asking = 0;				// the thread asks the swap chain (it stops where the driver cannot answer)
	volatile LONG	count = 0;				// presents noted
	volatile LONG	done = 0;				// ... and answered
	double			handed[MAX];			// when present i was handed over
	double			shown[MAX];				// when it came on the screen (0: it never did, as far as the swap chain said)
	uint64_t		id[MAX];
	uint32_t		gen[MAX];				// the swap chain it went to
	char			kind[MAX];				// G a generated frame, R a frame after generated ones, P any other, S the same image once more
	double			waited = 0, waitedMax = 0;	// how long frames waited for swap chain images
	int				waits = 0;
	int				stale = 0;				// answers from a swap chain that was gone
	VkResult		error = VK_SUCCESS;		// the driver could not answer
};
}
static PresentProbe probe;

static double probe_now (void)
{
	static LARGE_INTEGER freq;		// (set before the thread starts)
	LARGE_INTEGER t;
	if (!freq.QuadPart)
		QueryPerformanceFrequency (&freq);
	QueryPerformanceCounter (&t);
	return (double)t.QuadPart / (double)freq.QuadPart;
}

static DWORD WINAPI probe_thread (void *)
{
	// (a high resolution timer where Windows has them: the answers are half a millisecond exact)
	HANDLE timer = CreateWaitableTimerExW (nullptr, nullptr, 0x00000002 /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION */, TIMER_ALL_ACCESS);
	LONG next = 0;
	while (!probe.stop && probe.asking)
	{
		while (next < probe.count && !probe.stop)
		{
			if (!probe.id[next])
			{
				next++;			// (a present without an id: nothing to ask)
				InterlockedExchange (&probe.done, next);
				continue;
			}
			AcquireSRWLockExclusive (&vx.swapLock);
			bool gone = !vx.swapchain || probe.gen[next] != vx.swapGen;	// (a swap chain that is gone says nothing any more)
			VkResult r = VK_ERROR_OUT_OF_DATE_KHR;
			if (!gone)
			{
				VkPresentWait2InfoKHR wi = { VK_STRUCTURE_TYPE_PRESENT_WAIT_2_INFO_KHR };
				wi.presentId = probe.id[next];
				wi.timeout = 0;
				r = pvkWaitForPresent2KHR (vx.device, vx.swapchain, &wi);
			}
			ReleaseSRWLockExclusive (&vx.swapLock);
			double now = probe_now ();
			if (r == VK_TIMEOUT || r == VK_NOT_READY)
			{
				if (now - probe.handed[next] < 2.0)
					break;					// not yet
				probe.shown[next] = 0;		// (two seconds: it never came)
			}
			else if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR)
				probe.shown[next] = now;
			else if (gone || r == VK_ERROR_OUT_OF_DATE_KHR)
			{
				probe.shown[next] = 0;
				probe.stale++;
			}
			else
			{
				probe.error = r;			// the driver cannot answer: what is known without it
				probe.asking = 0;
				break;
			}
			next++;
			InterlockedExchange (&probe.done, next);
		}
		LARGE_INTEGER due;
		due.QuadPart = -5000;		// half a millisecond from now
		if (timer && SetWaitableTimer (timer, &due, 0, nullptr, nullptr, FALSE))
			WaitForSingleObject (timer, 10);
		else
			Sleep (1);
	}
	if (timer)
		CloseHandle (timer);
	return 0;
}

// the images handed over have their answers, or `seconds` went by
static void probe_catch_up (double seconds)
{
	double t0 = probe_now ();
	while (probe.thread && probe.asking && probe.done < probe.count && probe_now () - t0 < seconds)
		Sleep (1);
}

// what is known without the swap chain's answers: the images handed over, and the
// refresh periods each was to stay (one present for each, the repeats are S)
static void probe_summary_unanswered (int n)
{
	int images = 0, hist[8] = {0}, numG = 0, numR = 0;
	double sumG = 0, sumR = 0, first = 0, last = 0;
	for (int i=0 ; i<n ; i++)
	{
		if (probe.kind[i] == 'S')
			continue;
		int stay = 1;
		while (i + stay < n && probe.kind[i + stay] == 'S')
			stay++;
		images++;
		if (!first) first = probe.handed[i];
		last = probe.handed[i];
		hist[stay > 7 ? 7 : stay]++;
		if (probe.kind[i] == 'G') { sumG += stay; numG++; }
		else if (probe.kind[i] == 'R') { sumR += stay; numR++; }
	}
	vk_log ("present probe: %i images handed over (%i presents) in %.1f s (%.1f a second); when they came on the screen is not known",
		images, n, last - first, last > first ? (images - 1) / (last - first) : 0.0);
	vk_log ("present probe: an image was to stay 1 refresh period %i times, 2: %i, 3: %i, 4: %i, 5: %i, 6: %i, longer: %i%s",
		hist[1], hist[2], hist[3], hist[4], hist[5], hist[6], hist[7],
		vx.presentMode == VK_PRESENT_MODE_FIFO_KHR ? " (FIFO: the display keeps to it while the next image is there in time)" : "");
	if (numG || numR)
		vk_log ("present probe: a generated frame was to stay %.2f periods on average (%i), a frame after generated ones %.2f (%i)",
			numG ? sumG / numG : 0.0, numG, numR ? sumR / numR : 0.0, numR);
}

static void probe_summary (void)
{
	int n = (int)probe.count;
	if (n < 2)
	{
		vk_log ("present probe: %i presents", n);
		return;
	}
	if (probe.waits > 0)
		vk_log ("present probe: a frame waited %.2f ms on average for its swap chain images, %.1f ms at most (the display's pace)",
			probe.waited * 1000.0 / probe.waits, probe.waitedMax * 1000.0);
	if (!probe.thread || probe.error != VK_SUCCESS)
	{
		if (probe.error != VK_SUCCESS)
			vk_log ("present probe: the driver did not say when the images came on the screen (vkWaitForPresent2KHR answered %d)", (int)probe.error);
		probe_summary_unanswered (n);
		return;
	}
	n = (int)probe.done;
	// (an image that stays n refresh periods is presented n times, the repeats are S: it is
	// one image on the screen until the next one comes)
	const double period = vx.refresh;
	int images = 0, never = 0, hist[8] = {0}, shownCount = 0;
	double last = 0, first = 0, sumG = 0, sumR = 0;
	int numG = 0, numR = 0;
	char before = 0;		// the kind of the image before
	for (int i=0 ; i<n ; i++)
	{
		if (probe.kind[i] == 'S')
			continue;
		images++;
		double t = probe.shown[i];
		if (t <= 0) { never++; before = probe.kind[i]; continue; }
		if (!first) first = t;
		if (last > 0)
		{
			double periods = (t - last) / period;
			int b = (int)(periods + 0.5);
			hist[b < 0 ? 0 : (b > 7 ? 7 : b)]++;
			// how long the image before this one stayed
			if (before == 'G') { sumG += periods; numG++; }
			else if (before == 'R') { sumR += periods; numR++; }
		}
		last = t;
		before = probe.kind[i];
		shownCount++;
	}
	vk_log ("present probe: %i images handed over (%i presents), %i came on the screen in %.1f s (%.1f a second), %i never did", images, n, shownCount, last - first,
		last > first ? (shownCount - 1) / (last - first) : 0.0, never);
	vk_log ("present probe: an image stayed 1 refresh period %i times, 2: %i, 3: %i, 4: %i, 5: %i, 6: %i, longer: %i, less than half: %i",
		hist[1], hist[2], hist[3], hist[4], hist[5], hist[6], hist[7], hist[0]);
	if (probe.stale)
		vk_log ("present probe: %i presents went to a swap chain that was made again before it answered", probe.stale);
	if (numG || numR)
		vk_log ("present probe: a generated frame stayed %.2f periods on average (%i), a frame after generated ones %.2f (%i)",
			numG ? sumG / numG : 0.0, numG, numR ? sumR / numR : 0.0, numR);
	if (never > 0)
	{
		// which ones never came on: runs of them, by index
		char line[400];
		int pos = 0, runs = 0;
		for (int i=0 ; i<n && pos < 340 ; i++)
		{
			if (probe.shown[i] > 0 || probe.kind[i] == 'S')
				continue;
			int k = i;
			while (k + 1 < n && probe.shown[k + 1] <= 0 && probe.kind[k + 1] != 'S') k++;
			pos += snprintf (line + pos, sizeof(line) - pos, k > i ? "%i-%i " : "%i ", i, k);
			runs++;
			i = k;
		}
		vk_log ("present probe: never shown (%i runs): %s", runs, line);
	}
	if (rt_log.value > 0)
	{
		for (int i=0 ; i<n && i<1200 ; i+=16)
		{
			char line[512];
			int pos = 0;
			for (int k=i ; k<i+16 && k<n ; k++)
				pos += snprintf (line + pos, sizeof(line) - pos, "%c%.1f ", probe.kind[k], probe.shown[k] > 0 ? (probe.shown[k] - first) * 1000.0 : -1.0);
			vk_log ("probe %4i: %s", i, line);
		}
	}
}

static void probe_start (void)
{
	probe.on = true;
	probe.count = probe.done = 0;
	probe.stop = 0;
	probe.waited = probe.waitedMax = 0;
	probe.waits = 0;
	probe.stale = 0;
	probe.error = VK_SUCCESS;
	probe_now ();
	if (!vx.swapPresentWait || !pvkWaitForPresent2KHR)
	{
		if (!probe.said)
			vk_log ("present probe: on; this swap chain cannot say when its images come on the screen (that needs VK_KHR_present_wait2)");
		probe.said = true;
		return;
	}
	probe.asking = 1;
	probe.thread = CreateThread (nullptr, 0, probe_thread, nullptr, 0, nullptr);
	if (!probe.thread)
		probe.asking = 0;
	vk_log ("present probe: on");
}

// stops the probe and prints what it saw
static void probe_stop (void)
{
	if (!probe.on)
		return;
	probe_catch_up (0.25);		// (the last images are on their way)
	probe.on = false;
	if (probe.thread)
	{
		probe.stop = 1;
		WaitForSingleObject (probe.thread, 2000);
	}
	probe_summary ();
	if (probe.thread)
		CloseHandle (probe.thread);
	probe.thread = nullptr;
	probe.asking = 0;
}

// an image of the swap chain to copy into; the present probe asks between the tries
static VkResult acquire_image (VkSemaphore s, uint32_t *image)
{
	if (!probe.asking)
	{
		AcquireSRWLockExclusive (&vx.swapLock);
		VkResult r = vkAcquireNextImageKHR (vx.device, vx.swapchain, 2000000000ull, s, VK_NULL_HANDLE, image);
		ReleaseSRWLockExclusive (&vx.swapLock);
		return r;
	}
	double t0 = probe_now ();
	for (;;)
	{
		AcquireSRWLockExclusive (&vx.swapLock);
		VkResult r = vkAcquireNextImageKHR (vx.device, vx.swapchain, 500000ull, s, VK_NULL_HANDLE, image);
		ReleaseSRWLockExclusive (&vx.swapLock);
		if ((r != VK_TIMEOUT && r != VK_NOT_READY) || probe_now () - t0 > 2.0)
			return r;
		SwitchToThread ();
	}
}

// presents a swap chain image (with an id where the swap chain takes them); the probe notes it
static VkResult present_image (uint32_t index, char kind)
{
	VkPresentInfoKHR pi = { VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
	pi.waitSemaphoreCount = 1;
	pi.pWaitSemaphores = &vx.presentSem[index];
	pi.swapchainCount = 1;
	pi.pSwapchains = &vx.swapchain;
	pi.pImageIndices = &index;
	uint64_t pid = 0;
	VkPresentId2KHR ids = { VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR };
	if (vx.swapPresentWait)
	{
		pid = ++vx.presentId;
		ids.swapchainCount = 1;
		ids.pPresentIds = &pid;
		pi.pNext = &ids;
	}
	AcquireSRWLockExclusive (&vx.swapLock);
	VkResult r = vkQueuePresentKHR (vx.queue, &pi);
	ReleaseSRWLockExclusive (&vx.swapLock);
	if (probe.on && probe.count < PresentProbe::MAX)
	{
		LONG i = probe.count;
		probe.handed[i] = probe_now ();
		probe.id[i] = pid;
		probe.gen[i] = vx.swapGen;
		probe.kind[i] = kind;
		probe.shown[i] = 0;
		InterlockedExchange (&probe.count, i + 1);
	}
	return r;
}

static void destroy_swapchain (void)
{
	for (auto s : vx.presentSem)
		vkDestroySemaphore (vx.device, s, nullptr);
	vx.presentSem.clear ();
	vx.swapImages.clear ();
	AcquireSRWLockExclusive (&vx.swapLock);		// (the present probe's thread may be asking it)
	if (vx.swapchain)
		vkDestroySwapchainKHR (vx.device, vx.swapchain, nullptr);
	vx.swapchain = VK_NULL_HANDLE;
	vx.swapGen++;
	ReleaseSRWLockExclusive (&vx.swapLock);
}

static bool create_swapchain (void)
{
	VkSurfaceCapabilitiesKHR caps;
	VK_CHECK (vkGetPhysicalDeviceSurfaceCapabilitiesKHR (vx.gpu, vx.surface, &caps));
	uint32_t n = 0;
	vkGetPhysicalDeviceSurfacePresentModesKHR (vx.gpu, vx.surface, &n, nullptr);
	std::vector<VkPresentModeKHR> modes (n);
	vkGetPhysicalDeviceSurfacePresentModesKHR (vx.gpu, vx.surface, &n, modes.data ());
	vx.haveMailbox = std::find (modes.begin (), modes.end (), VK_PRESENT_MODE_MAILBOX_KHR) != modes.end ();
	vx.haveImmediate = std::find (modes.begin (), modes.end (), VK_PRESENT_MODE_IMMEDIATE_KHR) != modes.end ();
	vx.swapVsync = vid_vsync.value > 0;
	// (frame generation: the display's pace, FIFO, with room for the images of two frames)
	choose_present_mode (vx.swapVsync || vx.swapMany, vx.presentMode);

	n = 0;
	vkGetPhysicalDeviceSurfaceFormatsKHR (vx.gpu, vx.surface, &n, nullptr);
	std::vector<VkSurfaceFormatKHR> fmts (n);
	vkGetPhysicalDeviceSurfaceFormatsKHR (vx.gpu, vx.surface, &n, fmts.data ());
	VkSurfaceFormatKHR fmt = fmts.empty () ? VkSurfaceFormatKHR { VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR } : fmts[0];
	for (auto &f : fmts)
		if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
		{
			fmt = f;
			break;
		}
	vx.swapFormat = fmt.format;

	VkExtent2D ext = caps.currentExtent;
	if (ext.width == 0xFFFFFFFFu)
		ext = { (uint32_t)vx.width, (uint32_t)vx.height };
	if (ext.width == 0 || ext.height == 0)
		return false;		// minimized: made when the window comes back
	uint32_t count = caps.minImageCount + 1;
	if (count < 3) count = 3;
	if (vx.swapMany && count < 8) count = 8;
	if (caps.maxImageCount && count > caps.maxImageCount)
		count = caps.maxImageCount;

	VkSwapchainKHR old = vx.swapchain;
	VkSwapchainCreateInfoKHR ci = { VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR };
	ci.surface = vx.surface;
	ci.minImageCount = count;
	ci.imageFormat = fmt.format;
	ci.imageColorSpace = fmt.colorSpace;
	ci.imageExtent = ext;
	ci.imageArrayLayers = 1;
	ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
	ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
	ci.preTransform = caps.currentTransform;
	ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
	ci.presentMode = vx.presentMode;
	ci.clipped = VK_TRUE;
	ci.oldSwapchain = old;
	// a swap chain that can say when its images come on the screen (the present probe)
	vx.swapPresentWait = false;
	if (vx.presentWait2)
	{
		VkPhysicalDeviceSurfaceInfo2KHR si = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR };
		si.surface = vx.surface;
		VkSurfaceCapabilitiesPresentWait2KHR w2 = { VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR };
		VkSurfaceCapabilitiesPresentId2KHR i2 = { VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR };
		i2.pNext = &w2;
		VkSurfaceCapabilities2KHR c2 = { VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR };
		c2.pNext = &i2;
		if (pvkGetPhysicalDeviceSurfaceCapabilities2KHR (vx.gpu, &si, &c2) == VK_SUCCESS && i2.presentId2Supported && w2.presentWait2Supported)
		{
			ci.flags |= VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR | VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR;
			vx.swapPresentWait = true;
		}
	}
	VkSwapchainKHR sc = VK_NULL_HANDLE;
	VK_CHECK (vkCreateSwapchainKHR (vx.device, &ci, nullptr, &sc));
	if (old)
	{
		vx.swapchain = old;
		destroy_swapchain ();
	}
	AcquireSRWLockExclusive (&vx.swapLock);
	vx.swapchain = sc;
	vx.swapGen++;
	ReleaseSRWLockExclusive (&vx.swapLock);
	vx.swapW = ext.width;
	vx.swapH = ext.height;
	vx.swapMinImages = caps.minImageCount ? caps.minImageCount : 2;
	n = 0;
	vkGetSwapchainImagesKHR (vx.device, sc, &n, nullptr);
	vx.swapImages.resize (n);
	vkGetSwapchainImagesKHR (vx.device, sc, &n, vx.swapImages.data ());
	vx.presentSem.resize (n);
	for (uint32_t i=0 ; i<n ; i++)
	{
		VkSemaphoreCreateInfo s = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
		VK_CHECK (vkCreateSemaphore (vx.device, &s, nullptr, &vx.presentSem[i]));
	}
	vx.swapStale = false;
	const char *mode = vx.presentMode == VK_PRESENT_MODE_MAILBOX_KHR ? "mailbox (a newer frame takes the place of one not yet shown)"
		: vx.presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR ? "immediate (tearing)" : "FIFO (vertical sync)";
	vk_log ("presentation: %ux%u, %u images, %s", ext.width, ext.height, n, mode);
	return true;
}

extern "C" qboolean DXR_Available (void)
{
	return !vk_device_lost;
}

extern "C" qboolean DXR_CanTrace (void)
{
	return vx.inited && vx.canTrace && !vk_device_lost;
}

extern "C" qboolean DXR_CanDraw (void)
{
	return vx.inited && vx.canDraw && !vk_device_lost;
}

extern "C" const char *DXR_AdapterName (void)
{
	return vx.adapterName;
}

extern "C" void DXR_CrashDump (FILE *f)
{
	fprintf (f, "Vulkan backend: %s, %s\n", vx.adapterName, vk_device_lost ? "device lost" : "device ok");
}

static bool has_extension (const std::vector<VkExtensionProperties> &list, const char *name)
{
	for (auto &e : list)
		if (!strcmp (e.extensionName, name))
			return true;
	return false;
}

static void release_scene (void);

// -vkdebug: what the validation layer says goes to the console (and qconsole.log)
static VkDebugUtilsMessengerEXT vk_messenger = VK_NULL_HANDLE;
static int vk_messages;

static VKAPI_ATTR VkBool32 VKAPI_CALL vk_debug_message (VkDebugUtilsMessageSeverityFlagBitsEXT sev, VkDebugUtilsMessageTypeFlagsEXT type,
	const VkDebugUtilsMessengerCallbackDataEXT *d, void *user)
{
	if (sev >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT && vk_messages < 300)
	{
		char	buf[1200];
		vk_messages++;
		snprintf (buf, sizeof(buf), "%s", d && d->pMessage ? d->pMessage : "?");
		Con_Printf ("Vulkan %s: %s\n", sev >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT ? "ERROR" : "warning", buf);
	}
	return VK_FALSE;
}

static bool init_device (void)
{
	// the loader is linked to be loaded late: a machine without it has no Vulkan
	if (!LoadLibraryA ("vulkan-1.dll"))
	{
		vk_log ("vulkan-1.dll is not there (no Vulkan driver)");
		return false;
	}
	bool debug = COM_CheckParm ("-vkdebug") != 0;
	// (the surface's capabilities through VK_KHR_get_surface_capabilities2 say whether its
	// swap chains can say when an image came on the screen: the present probe)
	const char *instExt[4] = { VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME };
	uint32_t ninst = 2;
	{
		uint32_t ne = 0;
		vkEnumerateInstanceExtensionProperties (nullptr, &ne, nullptr);
		std::vector<VkExtensionProperties> ext (ne);
		vkEnumerateInstanceExtensionProperties (nullptr, &ne, ext.data ());
		vx.surfaceCaps2 = has_extension (ext, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
		if (vx.surfaceCaps2)
			instExt[ninst++] = VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME;
	}
	instExt[ninst] = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
	const char *layers[1] = { "VK_LAYER_KHRONOS_validation" };
	VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
	app.pApplicationName = "RTQuake";
	app.pEngineName = "RTQuake";
	app.apiVersion = VK_API_VERSION_1_3;
	VkInstanceCreateInfo ii = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
	ii.pApplicationInfo = &app;
	ii.enabledExtensionCount = debug ? ninst + 1 : ninst;
	ii.ppEnabledExtensionNames = instExt;
	ii.enabledLayerCount = debug ? 1 : 0;
	ii.ppEnabledLayerNames = layers;
	VkResult r = vkCreateInstance (&ii, nullptr, &vx.instance);
	if (r != VK_SUCCESS && debug)
	{
		vk_log ("the validation layer is not there, going on without it");
		ii.enabledExtensionCount = ninst;
		ii.enabledLayerCount = 0;
		r = vkCreateInstance (&ii, nullptr, &vx.instance);
	}
	if (r == VK_SUCCESS && vx.surfaceCaps2)
	{
		pvkGetPhysicalDeviceSurfaceCapabilities2KHR = (PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR)vkGetInstanceProcAddr (vx.instance, "vkGetPhysicalDeviceSurfaceCapabilities2KHR");
		vx.surfaceCaps2 = pvkGetPhysicalDeviceSurfaceCapabilities2KHR != nullptr;
	}
	if (r != VK_SUCCESS)
	{
		vk_log ("vkCreateInstance failed (%d): no Vulkan 1.3 driver", (int)r);
		return false;
	}
	else if (debug)
	{
		vk_log ("validation layer on (-vkdebug)");
		PFN_vkCreateDebugUtilsMessengerEXT create = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr (vx.instance, "vkCreateDebugUtilsMessengerEXT");
		if (create)
		{
			VkDebugUtilsMessengerCreateInfoEXT mi = { VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT };
			mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
			mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
			mi.pfnUserCallback = vk_debug_message;
			create (vx.instance, &mi, nullptr, &vk_messenger);
		}
	}

	VkWin32SurfaceCreateInfoKHR sci = { VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR };
	sci.hinstance = GetModuleHandle (nullptr);
	sci.hwnd = vx.hwnd;
	VK_CHECK (vkCreateWin32SurfaceKHR (vx.instance, &sci, nullptr, &vx.surface));

	// the GPU: Vulkan 1.3 with mutable descriptors and a queue that can present; the one
	// that also traces, and of those a discrete one, first
	uint32_t n = 0;
	vkEnumeratePhysicalDevices (vx.instance, &n, nullptr);
	std::vector<VkPhysicalDevice> gpus (n);
	vkEnumeratePhysicalDevices (vx.instance, &n, gpus.data ());
	int bestScore = -1;
	for (auto pd : gpus)
	{
		VkPhysicalDeviceProperties p;
		vkGetPhysicalDeviceProperties (pd, &p);
		if (p.apiVersion < VK_API_VERSION_1_3)
			continue;
		uint32_t ne = 0;
		vkEnumerateDeviceExtensionProperties (pd, nullptr, &ne, nullptr);
		std::vector<VkExtensionProperties> ext (ne);
		vkEnumerateDeviceExtensionProperties (pd, nullptr, &ne, ext.data ());
		if (!has_extension (ext, VK_KHR_SWAPCHAIN_EXTENSION_NAME) || !has_extension (ext, VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME))
			continue;
		uint32_t nq = 0;
		vkGetPhysicalDeviceQueueFamilyProperties (pd, &nq, nullptr);
		std::vector<VkQueueFamilyProperties> qf (nq);
		vkGetPhysicalDeviceQueueFamilyProperties (pd, &nq, qf.data ());
		int family = -1;
		for (uint32_t q=0 ; q<nq && family < 0 ; q++)
		{
			VkBool32 present = VK_FALSE;
			vkGetPhysicalDeviceSurfaceSupportKHR (pd, q, vx.surface, &present);
			if ((qf[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT) && present && qf[q].timestampValidBits)
				family = (int)q;
		}
		if (family < 0)
			continue;
		bool trace = has_extension (ext, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) && has_extension (ext, VK_KHR_RAY_QUERY_EXTENSION_NAME)
			&& has_extension (ext, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
		int score = (trace ? 4 : 0) + (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1 : 0));
		if (score > bestScore)
		{
			bestScore = score;
			vx.gpu = pd;
			vx.queueFamily = (uint32_t)family;
			vx.canTrace = trace;
			vx.props = p;
			vx.presentWait2 = vx.surfaceCaps2 && has_extension (ext, VK_KHR_PRESENT_ID_2_EXTENSION_NAME) && has_extension (ext, VK_KHR_PRESENT_WAIT_2_EXTENSION_NAME);
			vx.coopMatrix = has_extension (ext, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
		}
	}
	if (!vx.gpu)
	{
		vk_log ("no GPU with Vulkan 1.3, mutable descriptors and a queue that presents to the window");
		return false;
	}
	strncpy (vx.adapterName, vx.props.deviceName, sizeof(vx.adapterName) - 1);
	vx.vendorId = vx.props.vendorID;
	vx.timestampPeriod = vx.props.limits.timestampPeriod;
	vx.uboAlign = vx.props.limits.minUniformBufferOffsetAlignment ? vx.props.limits.minUniformBufferOffsetAlignment : 256;
	vkGetPhysicalDeviceMemoryProperties (vx.gpu, &vx.memProps);

	// the features
	VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mut = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT };
	VkPhysicalDeviceRayQueryFeaturesKHR rq = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR };
	VkPhysicalDeviceAccelerationStructureFeaturesKHR asf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR };
	VkPhysicalDeviceVulkan13Features f13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
	VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
	VkPhysicalDeviceVulkan11Features f11 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
	VkPhysicalDevicePresentId2FeaturesKHR pid2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR };
	VkPhysicalDevicePresentWait2FeaturesKHR pw2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR };
	VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
	VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
	pid2.pNext = &pw2;
	// (the chain's end: the present probe's features, where the device has them)
	auto chain_tail = [&](void) -> void * { return vx.presentWait2 ? (void *)&pid2 : nullptr; };
	f2.pNext = &f11;
	f11.pNext = &f12;
	f12.pNext = &f13;
	f13.pNext = vx.coopMatrix ? (void *)&cmf : (void *)&mut;		// (the matrix cores, for rtquake_amdnr.dll)
	cmf.pNext = &mut;
	mut.pNext = vx.canTrace ? (void *)&asf : chain_tail ();
	asf.pNext = &rq;
	rq.pNext = chain_tail ();
	vkGetPhysicalDeviceFeatures2 (vx.gpu, &f2);
	if (vx.presentWait2 && (!pid2.presentId2 || !pw2.presentWait2))
		vx.presentWait2 = false;
	if (!mut.mutableDescriptorType || !f12.bufferDeviceAddress || !f12.descriptorBindingPartiallyBound || !f12.runtimeDescriptorArray
		|| !f12.descriptorBindingUpdateUnusedWhilePending || !f13.dynamicRendering || !f13.synchronization2)
	{
		vk_log ("%s lacks what this backend needs (mutable descriptors, buffer device addresses, descriptor indexing, dynamic rendering, synchronization2)", vx.adapterName);
		return false;
	}
	if (vx.canTrace && (!asf.accelerationStructure || !rq.rayQuery))
		vx.canTrace = false;
	if (vx.coopMatrix && !cmf.cooperativeMatrix)
		vx.coopMatrix = false;
	cmf.cooperativeMatrixRobustBufferAccess = VK_FALSE;
	if (!vx.coopMatrix)
		f13.pNext = &mut;

	// enable what is used (the rest of what the driver reported stays as it was: on)
	VkPhysicalDeviceFeatures2 en = f2;
	en.features = {};
	en.features.shaderStorageImageReadWithoutFormat = f2.features.shaderStorageImageReadWithoutFormat;
	en.features.shaderStorageImageWriteWithoutFormat = f2.features.shaderStorageImageWriteWithoutFormat;
	en.features.shaderInt64 = f2.features.shaderInt64;
	en.features.shaderInt16 = f2.features.shaderInt16;
	en.features.fragmentStoresAndAtomics = f2.features.fragmentStoresAndAtomics;
	vx.fragStores = f2.features.fragmentStoresAndAtomics != VK_FALSE;
	en.features.shaderStorageImageExtendedFormats = f2.features.shaderStorageImageExtendedFormats;
	en.features.independentBlend = f2.features.independentBlend;	// (the rasterizer's layer images blend their alpha differently)
	mut.pNext = vx.canTrace ? (void *)&asf : chain_tail ();
	rq.pNext = chain_tail ();
	asf.accelerationStructureCaptureReplay = VK_FALSE;
	asf.accelerationStructureIndirectBuild = VK_FALSE;
	asf.accelerationStructureHostCommands = VK_FALSE;
	// (no robustness and no capture/replay: they cost and nothing needs them)
	f13.robustImageAccess = VK_FALSE;
	f12.bufferDeviceAddressCaptureReplay = VK_FALSE;
	f12.bufferDeviceAddressMultiDevice = VK_FALSE;
	f11.protectedMemory = VK_FALSE;

	const char *devExt[10];
	uint32_t ndev = 0;
	devExt[ndev++] = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
	devExt[ndev++] = VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME;
	if (vx.canTrace)
	{
		devExt[ndev++] = VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME;
		devExt[ndev++] = VK_KHR_RAY_QUERY_EXTENSION_NAME;
		devExt[ndev++] = VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME;
	}
	if (vx.presentWait2)
	{
		devExt[ndev++] = VK_KHR_PRESENT_ID_2_EXTENSION_NAME;
		devExt[ndev++] = VK_KHR_PRESENT_WAIT_2_EXTENSION_NAME;
	}
	if (vx.coopMatrix)
		devExt[ndev++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
	// and a queue of a family that computes without graphics, when the device has one and
	// timeline semaphores: rtquake_amdnr.dll's network runs there, beside the graphics
	// queue's work (rt_nr_async)
	int compFamily = -1;
	if (vx.coopMatrix && f12.timelineSemaphore)
	{
		uint32_t nq = 0;
		vkGetPhysicalDeviceQueueFamilyProperties (vx.gpu, &nq, nullptr);
		std::vector<VkQueueFamilyProperties> qf (nq);
		vkGetPhysicalDeviceQueueFamilyProperties (vx.gpu, &nq, qf.data ());
		for (uint32_t q=0 ; q<nq && compFamily < 0 ; q++)
			if ((qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qf[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) && qf[q].timestampValidBits && q != vx.queueFamily)
				compFamily = (int)q;
	}
	float prio = 1.0f;
	VkDeviceQueueCreateInfo qi[2] = { { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO }, { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO } };
	qi[0].queueFamilyIndex = vx.queueFamily;
	qi[0].queueCount = 1;
	qi[0].pQueuePriorities = &prio;
	qi[1] = qi[0];
	qi[1].queueFamilyIndex = (uint32_t)compFamily;
	VkDeviceCreateInfo di = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
	di.pNext = &en;
	di.queueCreateInfoCount = compFamily >= 0 ? 2 : 1;
	di.pQueueCreateInfos = qi;
	di.enabledExtensionCount = ndev;
	di.ppEnabledExtensionNames = devExt;
	r = vkCreateDevice (vx.gpu, &di, nullptr, &vx.device);
	if (r != VK_SUCCESS)
	{
		vk_log ("vkCreateDevice failed (%d)", (int)r);
		return false;
	}
	vkGetDeviceQueue (vx.device, vx.queueFamily, 0, &vx.queue);
	if (compFamily >= 0)
	{
		vx.compFamily = (uint32_t)compFamily;
		vkGetDeviceQueue (vx.device, vx.compFamily, 0, &vx.compQueue);
	}
	if (vx.presentWait2)
	{
		pvkWaitForPresent2KHR = (PFN_vkWaitForPresent2KHR)vkGetDeviceProcAddr (vx.device, "vkWaitForPresent2KHR");
		vx.presentWait2 = pvkWaitForPresent2KHR != nullptr;
	}
	if (vx.canTrace)
	{
		pvkCreateAccelerationStructureKHR = (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr (vx.device, "vkCreateAccelerationStructureKHR");
		pvkDestroyAccelerationStructureKHR = (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr (vx.device, "vkDestroyAccelerationStructureKHR");
		pvkGetAccelerationStructureBuildSizesKHR = (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr (vx.device, "vkGetAccelerationStructureBuildSizesKHR");
		pvkCmdBuildAccelerationStructuresKHR = (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr (vx.device, "vkCmdBuildAccelerationStructuresKHR");
		pvkGetAccelerationStructureDeviceAddressKHR = (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr (vx.device, "vkGetAccelerationStructureDeviceAddressKHR");
		if (!pvkCreateAccelerationStructureKHR || !pvkDestroyAccelerationStructureKHR || !pvkGetAccelerationStructureBuildSizesKHR
			|| !pvkCmdBuildAccelerationStructuresKHR || !pvkGetAccelerationStructureDeviceAddressKHR)
			vx.canTrace = false;
		VkPhysicalDeviceAccelerationStructurePropertiesKHR ap = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR };
		VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
		p2.pNext = &ap;
		vkGetPhysicalDeviceProperties2 (vx.gpu, &p2);
		vx.scratchAlign = ap.minAccelerationStructureScratchOffsetAlignment ? ap.minAccelerationStructureScratchOffsetAlignment : 256;
	}
	return true;
}

extern "C" qboolean DXR_Init (void *hwnd, int width, int height)
{
	if (vx.inited)
		return true;
	vx.hwnd = (HWND)hwnd;
	vx.width = width;
	vx.height = height;
	vk_device_lost = false;
	if (!init_device ())
	{
		DXR_Shutdown ();
		return false;
	}
	bool ok = create_layouts () && create_pipelines ();
	for (uint32_t i=0 ; i<FRAMES_IN_FLIGHT && ok ; i++)
	{
		FrameRes &f = vx.frames[i];
		VkCommandPoolCreateInfo pi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
		pi.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
		pi.queueFamilyIndex = vx.queueFamily;
		ok = vkCreateCommandPool (vx.device, &pi, nullptr, &f.pool) == VK_SUCCESS;
		VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
		ai.commandPool = f.pool;
		ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		ai.commandBufferCount = 2;
		VkCommandBuffer two[2] = {};
		ok = ok && vkAllocateCommandBuffers (vx.device, &ai, two) == VK_SUCCESS;
		f.cmd = f.rec = two[0];
		f.tail = two[1];
		VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
		ok = ok && vkCreateFence (vx.device, &fi, nullptr, &f.fence) == VK_SUCCESS;
		VkSemaphoreCreateInfo si = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
		ok = ok && vkCreateSemaphore (vx.device, &si, nullptr, &f.acquire) == VK_SUCCESS;
		for (int k=0 ; k<8 && ok ; k++)
			ok = vkCreateSemaphore (vx.device, &si, nullptr, &vx.acquireMany[i][k]) == VK_SUCCESS;
		ok = ok && create_buffer (f.consts, CONST_RING, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, MEM_UPLOAD);
		if (ok)
		{
			VkDescriptorBufferInfo bi = { f.consts.buf, 0, align_up (sizeof(FrameConstants), 16) };
			VkWriteDescriptorSet w = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
			w.dstSet = f.set0;
			w.dstBinding = 0;
			w.descriptorCount = 1;
			w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
			w.pBufferInfo = &bi;
			vkUpdateDescriptorSets (vx.device, 1, &w, 0, nullptr);
		}
	}
	if (ok && vx.compQueue)
	{
		// the network's passes on the compute queue: their command buffers and the timelines
		VkSemaphoreTypeCreateInfo ti = { VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
		ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
		VkSemaphoreCreateInfo si = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
		si.pNext = &ti;
		bool made = vkCreateSemaphore (vx.device, &si, nullptr, &vx.gfxLine) == VK_SUCCESS
			&& vkCreateSemaphore (vx.device, &si, nullptr, &vx.compLine) == VK_SUCCESS;
		for (auto &c : vx.comp)
		{
			VkCommandPoolCreateInfo pi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
			pi.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
			pi.queueFamilyIndex = vx.compFamily;
			made = made && vkCreateCommandPool (vx.device, &pi, nullptr, &c.pool) == VK_SUCCESS;
			VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
			ai.commandPool = c.pool;
			ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
			ai.commandBufferCount = 1;
			made = made && vkAllocateCommandBuffers (vx.device, &ai, &c.cmd) == VK_SUCCESS;
		}
		if (!made)
			vx.compQueue = VK_NULL_HANDLE;		// (the network runs in the frame's command buffer)
	}
	if (ok)
	{
		VkQueryPoolCreateInfo qi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
		qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
		qi.queryCount = FRAMES_IN_FLIGHT * 4;
		ok = vkCreateQueryPool (vx.device, &qi, nullptr, &vx.queries) == VK_SUCCESS;
	}
	ok = ok && create_swapchain ();
	ok = ok && create_texture (vx.finalTex, width, height, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
	if (ok)
		heap_storage (SLOT_FINAL, vx.finalTex.view);
	ok = ok && create_buffer (vx.readback, (VkDeviceSize)width * height * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MEM_READBACK);
	ok = ok && create_render_targets (64, 64);
	if (!ok)
	{
		vk_log ("the backend could not be started");
		DXR_Shutdown ();
		return false;
	}
	{
		DEVMODEA dm = {};
		dm.dmSize = sizeof(dm);
		int hz = 60;
		if (EnumDisplaySettingsA (nullptr, ENUM_CURRENT_SETTINGS, &dm) && dm.dmDisplayFrequency > 1)
			hz = (int)dm.dmDisplayFrequency;
		vx.refresh = 1.0 / hz;
	}
	vx.sceneVersion = -1;
	vx.uploadedMapVersion = -1;
	vx.frameCounter = 0;
	vx.inited = true;
	vk_log ("adapter: %s (vendor %04x, Vulkan %u.%u, %s)", vx.adapterName, vx.vendorId, VK_API_VERSION_MAJOR (vx.props.apiVersion), VK_API_VERSION_MINOR (vx.props.apiVersion),
		vx.canTrace ? "ray queries" : "no ray tracing");
	return true;
}

// forgets every mesh, acceleration structure and texture of the scene; the GPU must
// be idle.  The next frame uploads and builds everything again.
static void release_scene (void)
{
	for (auto &m : vx.meshes)
	{
		destroy_accel (m.blas);
		destroy_accel (m.blasSpecial);
		for (int p=0 ; p<2 ; p++)
			for (uint32_t s=0 ; s<FRAMES_IN_FLIGHT ; s++)
				destroy_accel (m.dynBlas[p][s]);
	}
	vx.meshes.clear ();
	vx.cpuVerts.clear ();
	vx.cpuTris.clear ();
	vx.cpuIdx.clear ();
	vx.cpuMeshes.clear ();
	vx.dirtyMeshes.clear ();
	vx.arenaDirty = true;
	for (auto &t : vx.textures)
		destroy_texture (t);
	vx.textures.clear ();
	vx.sceneVersion++;
	vx.uploadedMapVersion = -1;
	vx.lightsMapVersion = -1;
	vx.remapVersion = -1;
	vx.historyValid = false;
}

extern "C" void DXR_Shutdown (void)
{
	if (vx.device)
	{
		if (vx.cmdOpen)
			discard_frame ();
		vkDeviceWaitIdle (vx.device);
		if (probe.on)
			probe_stop ();		// (what it saw is said; its thread asks the swap chain, which goes now)
		for (uint32_t i=0 ; i<FRAMES_IN_FLIGHT ; i++)
		{
			FrameRes &f = vx.frames[i];
			f.submitted = false;
			collect_garbage (f);
			destroy_buffer (f.upload);
			destroy_buffer (f.consts);
			if (f.fence) vkDestroyFence (vx.device, f.fence, nullptr);
			if (f.acquire) vkDestroySemaphore (vx.device, f.acquire, nullptr);
			for (int k=0 ; k<8 ; k++)
				if (vx.acquireMany[i][k]) vkDestroySemaphore (vx.device, vx.acquireMany[i][k], nullptr);
			if (f.pool) vkDestroyCommandPool (vx.device, f.pool, nullptr);
		}
		for (auto &c : vx.comp)
			if (c.pool) vkDestroyCommandPool (vx.device, c.pool, nullptr);
		if (vx.gfxLine) vkDestroySemaphore (vx.device, vx.gfxLine, nullptr);
		if (vx.compLine) vkDestroySemaphore (vx.device, vx.compLine, nullptr);
		release_scene ();
		destroy_accel (vx.tlas);
		NR_Summary (vx.nrFrames);
		amd_stop ();			// (the GPU is idle)
		if (fg.generated > 0 || fg.plain > 0)
			vk_log ("frame generation: %i frames with %i generated frames before them, %i frames without one", fg.generated, fg.images, fg.plain);
		for (int i=0 ; i<2 ; i++)
		{
			destroy_texture (fg.pic[i]);
			destroy_texture (fg.geo[i]);
		}
		destroy_texture (fg.mid);
		for (int i=0 ; i<FG_MAX_GENERATED ; i++)
			destroy_texture (fg.final[i]);
		destroy_buffer (fg.motion);
		fg.~FgState ();
		new (&fg) FgState ();
		VBuf *bufs[] = { &vx.vertices, &vx.tris, &vx.indices, &vx.meshBuf, &vx.materials, &vx.lights, &vx.lightlists, &vx.surfs, &vx.lightdata,
			&vx.lightdataRgb, &vx.palette, &vx.curpal, &vx.instances, &vx.blasScratch, &vx.tlasScratch, &vx.readback, &vx.nrReadback };
		for (VBuf *b : bufs)
			destroy_buffer (*b);
		VTex *texs[] = { &vx.skyFaces[0], &vx.skyFaces[1], &vx.skyFaces[2], &vx.skyFaces[3], &vx.skyFaces[4], &vx.skyFaces[5], &vx.skySolid, &vx.skyAlpha,
			&vx.overlay, &vx.color, &vx.albedo, &vx.emissive, &vx.normalDepth[0], &vx.wpos, &vx.objid[0], &vx.history[0], &vx.history[1],
			&vx.moments[0], &vx.moments[1], &vx.tmp[0], &vx.tmp[1], &vx.normalDepth[1], &vx.objid[1], &vx.finalTex,
			&vx.visibility, &vx.drawZ, &vx.drawLayer[0], &vx.drawLayer[1], &vx.drawLayer[2], &vx.tiles, &vx.rasterColor, &vx.rasterDepth, &vx.viewPic,
			&vx.nrIn, &vx.nrMotion, &vx.nrOut, &vx.nrPic, &vx.flameAcc, &vx.flameSpan };
		for (VTex *t : texs)
			destroy_texture (*t);
		VkPipeline psos[] = { vx.tracePso, vx.denoisePso, vx.compositePso, vx.picturePso, vx.fgPso, vx.shadePso, vx.finalPso, vx.drawPso, vx.drawAlphaPso, vx.billboardPso,
			vx.flamePso, vx.flameResolvePso };
		for (VkPipeline p : psos)
			if (p) vkDestroyPipeline (vx.device, p, nullptr);
		rt_gpu_flames = 0;		// (no backend draws the flames' volumes now)
		if (vx.queries) vkDestroyQueryPool (vx.device, vx.queries, nullptr);
		if (vx.layout) vkDestroyPipelineLayout (vx.device, vx.layout, nullptr);
		if (vx.pool) vkDestroyDescriptorPool (vx.device, vx.pool, nullptr);
		if (vx.set0Layout) vkDestroyDescriptorSetLayout (vx.device, vx.set0Layout, nullptr);
		if (vx.heapLayout) vkDestroyDescriptorSetLayout (vx.device, vx.heapLayout, nullptr);
		if (vx.linearWrap) vkDestroySampler (vx.device, vx.linearWrap, nullptr);
		if (vx.pointWrap) vkDestroySampler (vx.device, vx.pointWrap, nullptr);
		destroy_swapchain ();
		free_blocks ();
		vkDestroyDevice (vx.device, nullptr);
	}
	if (vx.surface) vkDestroySurfaceKHR (vx.instance, vx.surface, nullptr);
	if (vk_messenger)
	{
		PFN_vkDestroyDebugUtilsMessengerEXT destroy = (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr (vx.instance, "vkDestroyDebugUtilsMessengerEXT");
		if (destroy)
			destroy (vx.instance, vk_messenger, nullptr);
		vk_messenger = VK_NULL_HANDLE;
	}
	if (vx.instance) vkDestroyInstance (vx.instance, nullptr);
	bool was = vx.inited;
	int presented = vx.numPresented, overlay = vx.numOverlayOnly, skipped = vx.numOverlaySkipped;
	vx.~VkState ();
	new (&vx) VkState ();
	if (was)
		vk_log ("shut down (%i frames presented, %i more 2D only, %i 2D updates skipped)", presented, overlay, skipped);
}

// ---------------------------------------------------------------------------
// scene upload (the Direct3D 12 backend's, in Vulkan)
// ---------------------------------------------------------------------------
static bool upload_materials (void)
{
	std::vector<GpuMaterial> mats (rt_scene.nummats ? rt_scene.nummats : 1);
	if ((int)vx.textures.size () < rt_scene.nummats)
		vx.textures.resize (rt_scene.nummats);
	if (SLOT_TEXTURES + rt_scene.nummats > (int)HEAP_SIZE)
	{
		vk_log ("%i materials do not fit the descriptor heap", rt_scene.nummats);
		return false;
	}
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
		if (m->gpu_id != vx.sceneVersion || !vx.textures[i].img)
		{
			if (m->rgba && m->width > 0)
			{
				if (!upload_texture (vx.textures[i], m->rgba, m->width, m->height, 4, VK_FORMAT_R8G8B8A8_SRGB))
					return false;
				ensure_heap_sampled (vx.textures[i], SLOT_TEXTURES + i);
			}
			((rt_material_t *)m)->gpu_id = vx.sceneVersion;
		}
	}
	// every material slot holds a valid descriptor: materials without pixels alias the first real texture
	{
		VTex *fallback = nullptr;
		for (int i=0 ; i<rt_scene.nummats && !fallback ; i++)
			if (vx.textures[i].img)
				fallback = &vx.textures[i];
		for (int i=0 ; i<rt_scene.nummats && fallback ; i++)
			if (!vx.textures[i].img && vx.textures[i].heapOf != fallback->view)
			{
				heap_sampled (SLOT_TEXTURES + i, fallback->view, VK_IMAGE_LAYOUT_GENERAL);
				vx.textures[i].heapOf = fallback->view;
			}
	}
	if (!upload_buffer (vx.materials, mats.data (), mats.size () * sizeof(GpuMaterial)))
		return false;
	ensure_heap_buffer (vx.materials, SLOT_MATERIALS);
	return true;
}

static int palette_version = -1;		// rt_scene.map_version the palette was uploaded for

static bool upload_palette (void)
{
	float4 pal[256];
	palette_version = rt_scene.map_version;
	for (int i=0 ; i<256 ; i++)
	{
		pal[i].x = rt_scene.palette_linear[i][0];
		pal[i].y = rt_scene.palette_linear[i][1];
		pal[i].z = rt_scene.palette_linear[i][2];
		pal[i].w = 1;
	}
	if (!upload_buffer (vx.palette, pal, sizeof(pal)))
		return false;
	ensure_heap_buffer (vx.palette, SLOT_PALETTE);
	return true;
}

// The base palette as the scene has it (rt_scene.palette_linear, made when a map loads).
// This backend runs before the first map does: what it uploaded then was nothing.
static bool ensure_palette (void)
{
	if (vx.palette.buf && palette_version == rt_scene.map_version)
		return true;
	return upload_palette ();
}

// the palette as the engine shifted it (gamma, the color shifts of the software renderer):
// what the 2D layer of a finished picture and the software rasterizer's own image show
static bool upload_curpal (void)
{
	if (vx.curpal.buf && vx.curpalValid && !memcmp (vx.curpalBytes, vid_curpal, sizeof(vx.curpalBytes)))
		return true;
	float4 pal[256];
	for (int i=0 ; i<256 ; i++)
		pal[i] = { vid_curpal[i*3] / 255.0f, vid_curpal[i*3+1] / 255.0f, vid_curpal[i*3+2] / 255.0f, 1 };
	if (!vx.curpal.buf && !upload_buffer (vx.curpal, nullptr, sizeof(pal)))
		return false;
	ensure_heap_buffer (vx.curpal, SLOT_CURPAL);
	if (!upload_buffer_range (vx.curpal, 0, pal, sizeof(pal)))
		return false;
	memcpy (vx.curpalBytes, vid_curpal, sizeof(vx.curpalBytes));
	vx.curpalValid = true;
	return true;
}

static bool upload_static_scene (void)
{
	// surfaces
	{
		std::vector<GpuSurf> s (rt_scene.numsurfs ? rt_scene.numsurfs : 1);
		memset (s.data (), 0, s.size () * sizeof(GpuSurf));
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
		retire_visible_buffer (vx.surfs);
		if (!upload_buffer (vx.surfs, s.data (), s.size () * sizeof(GpuSurf))) return false;
		ensure_heap_buffer (vx.surfs, SLOT_SURFS);
	}
	// lightmaps
	{
		model_t *world = cl.worldmodel;
		int lmsize = 0;
		if (world && world->lightdata)
		{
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
		retire_visible_buffer (vx.lightdata);
		retire_visible_buffer (vx.lightdataRgb);
		if (lmsize > 0)
		{
			std::vector<byte> lm ((size_t)align_up (lmsize, 4), 0);
			memcpy (lm.data (), world->lightdata, lmsize);
			if (!upload_buffer (vx.lightdata, lm.data (), lm.size ())) return false;
			ensure_heap_buffer (vx.lightdata, SLOT_LIGHTDATA);
			if (world->lightdata_rgb)
			{
				std::vector<byte> rgb ((size_t)align_up (lmsize * 3 + 4, 4), 0);
				memcpy (rgb.data (), world->lightdata_rgb, lmsize * 3);
				if (!upload_buffer (vx.lightdataRgb, rgb.data (), rgb.size ())) return false;
				ensure_heap_buffer (vx.lightdataRgb, SLOT_LIGHTDATA_RGB);
			}
			else
				heap_buffer (SLOT_LIGHTDATA_RGB, vx.lightdata.buf, VK_WHOLE_SIZE);
		}
		else
		{
			static const unsigned zero[4] = { 0, 0, 0, 0 };
			if (!upload_buffer (vx.lightdata, zero, 16)) return false;
			ensure_heap_buffer (vx.lightdata, SLOT_LIGHTDATA);
			heap_buffer (SLOT_LIGHTDATA_RGB, vx.lightdata.buf, VK_WHOLE_SIZE);
		}
	}
	if (!upload_palette ())
		return false;
	// sky
	{
		static unsigned black[4] = { 0, 0, 0, 0 };
		for (int i=0 ; i<6 ; i++)
		{
			if (rt_scene.sky.has_box && rt_scene.sky.faces[i])
			{
				if (!upload_texture (vx.skyFaces[i], rt_scene.sky.faces[i], rt_scene.sky.size, rt_scene.sky.size, 4, VK_FORMAT_R8G8B8A8_SRGB)) return false;
			}
			else if (!upload_texture (vx.skyFaces[i], black, 2, 2, 4, VK_FORMAT_R8G8B8A8_SRGB))
				return false;
			ensure_heap_sampled (vx.skyFaces[i], SLOT_SKY0 + i);
		}
		if (rt_scene.sky.has_classic)
		{
			if (!upload_texture (vx.skySolid, rt_scene.sky.sky_solid, 128, 128, 1, VK_FORMAT_R8_UINT)) return false;
			if (!upload_texture (vx.skyAlpha, rt_scene.sky.sky_alpha, 128, 128, 1, VK_FORMAT_R8_UINT)) return false;
		}
		else
		{
			static byte z[16] = { 0 };
			if (!upload_texture (vx.skySolid, z, 4, 4, 1, VK_FORMAT_R8_UINT)) return false;
			if (!upload_texture (vx.skyAlpha, z, 4, 4, 1, VK_FORMAT_R8_UINT)) return false;
		}
		ensure_heap_sampled (vx.skySolid, SLOT_SKY_SOLID);
		ensure_heap_sampled (vx.skyAlpha, SLOT_SKY_ALPHA);
	}
	return true;
}

static int tri_class (int f)
{
	return (f & (RT_TF_SKY | RT_TF_LIQUID | RT_TF_NOSHADOW)) ? 2 : ((f & RT_TF_ALPHATEST) ? 1 : 0);
}

// a cpu mesh into arena data (the acceleration structures are built later)
static bool build_mesh (int cpuIndex, bool &needsBuild)
{
	rt_mesh_t *m = rt_scene.meshes[cpuIndex];
	if ((int)vx.meshes.size () <= cpuIndex)
		vx.meshes.resize (cpuIndex + 1);
	GpuMeshRec &rec = vx.meshes[cpuIndex];
	needsBuild = false;
	if (rec.valid && rec.version == m->gpu_version)
		return true;

	std::vector<int> order;
	order.reserve (m->numtris);
	uint32_t nOpaque = 0, nAlpha = 0, nSpecial = 0;
	for (int pass=0 ; pass<3 ; pass++)
		for (int i=0 ; i<m->numtris ; i++)
		{
			if (tri_class (m->tris[i].flags) != pass) continue;
			order.push_back (i);
			if (pass == 0) nOpaque++; else if (pass == 1) nAlpha++; else nSpecial++;
		}

	bool reuse = rec.valid && (uint32_t)m->numverts <= rec.vertCapacity && (uint32_t)m->numtris <= rec.triCapacity;
	// the previous structures may still be in use by frames in flight
	retire_accel (rec.blas);
	retire_accel (rec.blasSpecial);
	if (!reuse)
	{
		uint32_t vcap = m->numverts, tcap = m->numtris;
		if (m->dynamic)
		{
			vcap = (vcap * 3 / 2 + 1023) & ~1023u;
			tcap = (tcap * 3 / 2 + 1023) & ~1023u;
		}
		rec.vertOffset = (uint32_t)vx.cpuVerts.size ();
		rec.vertCapacity = vcap;
		rec.triOffset = (uint32_t)vx.cpuTris.size ();
		rec.triCapacity = tcap;
		rec.idxOffset = (uint32_t)vx.cpuIdx.size ();
		vx.cpuVerts.resize (rec.vertOffset + vcap);
		vx.cpuTris.resize (rec.triOffset + tcap);
		vx.cpuIdx.resize (rec.idxOffset + tcap * 3);
	}
	rec.numVerts = m->numverts;
	rec.nOpaque = nOpaque; rec.nAlpha = nAlpha; rec.nSpecial = nSpecial;
	vx.dirtyMeshes.push_back (cpuIndex);
	for (int i=0 ; i<m->numverts ; i++)
	{
		const rt_vertex_t *v = &m->verts[i];
		GpuVertex &g = vx.cpuVerts[rec.vertOffset + i];
		g.px = v->pos[0]; g.py = v->pos[1]; g.pz = v->pos[2];
		g.u = v->uv[0]; g.v = v->uv[1];
		g.nx = v->nrm[0]; g.ny = v->nrm[1]; g.nz = v->nrm[2];
	}
	for (int k=0 ; k<m->numtris ; k++)
	{
		const rt_tri_t *t = &m->tris[order[k]];
		GpuTri &g = vx.cpuTris[rec.triOffset + k];
		g.v0 = rec.vertOffset + t->v[0];
		g.v1 = rec.vertOffset + t->v[1];
		g.v2 = rec.vertOffset + t->v[2];
		g.matflags = (uint32_t)t->mat | ((uint32_t)t->flags << 16);
		g.surf = t->surf;
		vx.cpuIdx[rec.idxOffset + k*3 + 0] = t->v[0];
		vx.cpuIdx[rec.idxOffset + k*3 + 1] = t->v[1];
		vx.cpuIdx[rec.idxOffset + k*3 + 2] = t->v[2];
	}
	rec.cpu_mesh = cpuIndex;
	rec.version = m->gpu_version;
	rec.dynamic = m->dynamic != 0;
	rec.valid = true;
	needsBuild = true;
	return true;
}

static bool upload_arenas (void)
{
	if (!vx.arenaDirty && vx.dirtyMeshes.empty ())
		return true;
	VkDeviceSize vbytes = vx.cpuVerts.size () * sizeof(GpuVertex), tbytes = vx.cpuTris.size () * sizeof(GpuTri), ibytes = vx.cpuIdx.size () * sizeof(uint32_t);
	bool full = vx.arenaDirty || !vx.vertices.buf || vx.vertices.size < vbytes || vx.tris.size < tbytes || vx.indices.size < ibytes;
	if (full)
	{
		auto grown = [](VkDeviceSize need) { VkDeviceSize cap = 1 << 20; while (cap < need) cap *= 2; return cap + cap / 2; };
		if (!vx.vertices.buf || vx.vertices.size < vbytes) { retire_visible_buffer (vx.vertices); if (!create_buffer (vx.vertices, grown (vbytes), BUF_STORAGE, MEM_DEVICE)) return false; }
		if (!vx.tris.buf || vx.tris.size < tbytes) { retire_visible_buffer (vx.tris); if (!create_buffer (vx.tris, grown (tbytes), BUF_STORAGE, MEM_DEVICE)) return false; }
		if (!vx.indices.buf || vx.indices.size < ibytes) { retire_visible_buffer (vx.indices); if (!create_buffer (vx.indices, grown (ibytes), BUF_STORAGE, MEM_DEVICE)) return false; }
		if (!upload_buffer_range (vx.vertices, 0, vx.cpuVerts.data (), vbytes)) return false;
		if (!upload_buffer_range (vx.tris, 0, vx.cpuTris.data (), tbytes)) return false;
		if (!upload_buffer_range (vx.indices, 0, vx.cpuIdx.data (), ibytes)) return false;
	}
	else
	{
		for (int mi : vx.dirtyMeshes)
		{
			const GpuMeshRec &r = vx.meshes[mi];
			uint32_t ntri = r.nOpaque + r.nAlpha + r.nSpecial;
			if (!upload_buffer_range (vx.vertices, (VkDeviceSize)r.vertOffset * sizeof(GpuVertex), &vx.cpuVerts[r.vertOffset], (VkDeviceSize)r.numVerts * sizeof(GpuVertex))) return false;
			if (!upload_buffer_range (vx.tris, (VkDeviceSize)r.triOffset * sizeof(GpuTri), &vx.cpuTris[r.triOffset], (VkDeviceSize)ntri * sizeof(GpuTri))) return false;
			if (!upload_buffer_range (vx.indices, (VkDeviceSize)r.idxOffset * sizeof(uint32_t), &vx.cpuIdx[r.idxOffset], (VkDeviceSize)ntri * 3 * sizeof(uint32_t))) return false;
		}
	}
	vx.dirtyMeshes.clear ();
	ensure_heap_buffer (vx.vertices, SLOT_VERTICES);
	ensure_heap_buffer (vx.tris, SLOT_TRIS);
	bool meshTableChanged = !vx.meshBuf.buf || vx.cpuMeshes.size () != vx.meshes.size ();
	vx.cpuMeshes.resize (vx.meshes.size ());
	for (size_t i=0 ; i<vx.meshes.size () ; i++)
	{
		const GpuMeshRec &r = vx.meshes[i];
		GpuMesh &g = vx.cpuMeshes[i];
		// Animation changes vertices, but usually leaves this table unchanged.
		meshTableChanged |= g.vertOffset != r.vertOffset || g.triOffset != r.triOffset
			|| g.nOpaque != r.nOpaque || g.nAlpha != r.nAlpha || g.nSpecial != r.nSpecial;
		g.vertOffset = r.vertOffset; g.triOffset = r.triOffset;
		g.nOpaque = r.nOpaque; g.nAlpha = r.nAlpha; g.nSpecial = r.nSpecial;
		g.flags = 0; g.pad0 = g.pad1 = 0;
	}
	if (meshTableChanged && !upload_buffer (vx.meshBuf, vx.cpuMeshes.data (), (vx.cpuMeshes.size () ? vx.cpuMeshes.size () : 1) * sizeof(GpuMesh)))
	{
		vx.cpuMeshes.clear ();	// retry the table upload after a failed allocation
		return false;
	}
	ensure_heap_buffer (vx.meshBuf, SLOT_MESHES);
	vx.arenaDirty = false;
	// the uploads come before what reads them (the builds, the shaders)
	barrier_all ();
	return true;
}

static bool ensure_scratch (VBuf &scratch, VkDeviceSize size)
{
	size = align_up (size, vx.scratchAlign) + vx.scratchAlign;
	if (scratch.buf && scratch.size >= size)
		return true;
	retire_buffer (scratch);
	VkDeviceSize cap = 4 << 20;
	while (cap < size) cap *= 2;
	return create_buffer (scratch, cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, MEM_DEVICE);
}

static VkDeviceAddress scratch_addr (const VBuf &scratch)
{
	return align_up (scratch.addr, vx.scratchAlign);
}

static bool create_accel (VAccel &a, VkDeviceSize size, VkAccelerationStructureTypeKHR type)
{
	if (!create_buffer (a.buf, size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, MEM_DEVICE))
		return false;
	VkAccelerationStructureCreateInfoKHR ci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR };
	ci.buffer = a.buf.buf;
	ci.size = size;
	ci.type = type;
	VK_CHECK (pvkCreateAccelerationStructureKHR (vx.device, &ci, nullptr, &a.as));
	VkAccelerationStructureDeviceAddressInfoKHR ai = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR };
	ai.accelerationStructure = a.as;
	a.addr = pvkGetAccelerationStructureDeviceAddressKHR (vx.device, &ai);
	return true;
}

static void as_barrier (void)
{
	VkMemoryBarrier2 mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	mb.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
	mb.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
	mb.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	mb.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
	VkDependencyInfo di = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	di.memoryBarrierCount = 1;
	di.pMemoryBarriers = &mb;
	vkCmdPipelineBarrier2 (cmd (), &di);
}

// builds one bottom level structure over the triangle range [firstTri, firstTri + nOpaque + nAlpha)
static bool build_blas (GpuMeshRec &rec, int meshIndex, uint32_t firstTri, uint32_t nOpaque, uint32_t nAlpha, VAccel &out, bool fastBuild, bool special)
{
	uint32_t ranges[2][2] = { { firstTri, nOpaque }, { firstTri + nOpaque, nAlpha } };
	uint32_t ngeom = (nAlpha > 0) ? 2 : (nOpaque > 0 ? 1 : 0);
	bool billboard = meshIndex >= 0 && meshIndex < rt_scene.nummeshes && rt_scene.meshes[meshIndex] && (rt_scene.meshes[meshIndex]->flags & RT_MESH_PARTICLES);
	if (ngeom == 0)
		return true;
	VkAccelerationStructureGeometryKHR geoms[2] = {};
	VkAccelerationStructureBuildRangeInfoKHR br[2] = {};
	uint32_t counts[2] = {};
	for (uint32_t g=0 ; g<ngeom ; g++)
	{
		VkAccelerationStructureGeometryKHR &d = geoms[g];
		d.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
		d.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
		d.flags = (g == 0 && !billboard) ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;
		VkAccelerationStructureGeometryTrianglesDataKHR &t = d.geometry.triangles;
		t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
		t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
		t.vertexData.deviceAddress = vx.vertices.addr + (VkDeviceAddress)rec.vertOffset * sizeof(GpuVertex);
		t.vertexStride = sizeof(GpuVertex);
		t.maxVertex = rec.numVerts ? rec.numVerts - 1 : 0;
		t.indexType = VK_INDEX_TYPE_UINT32;
		t.indexData.deviceAddress = vx.indices.addr + ((VkDeviceAddress)rec.idxOffset + (VkDeviceAddress)(ranges[g][0] - rec.triOffset) * 3) * sizeof(uint32_t);
		counts[g] = ranges[g][1];
		br[g].primitiveCount = ranges[g][1];		// geometry 0 may be empty (keeps the alpha range at index 1)
	}
	VkAccelerationStructureBuildGeometryInfoKHR bi = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
	bi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
	bi.flags = fastBuild ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
	bi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	bi.geometryCount = ngeom;
	bi.pGeometries = geoms;
	VkAccelerationStructureBuildSizesInfoKHR sz = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
	pvkGetAccelerationStructureBuildSizesKHR (vx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, counts, &sz);
	if (sz.accelerationStructureSize == 0)
	{
		if (rec.dynamic)
			rec.dynHas[special ? 1 : 0] = false;
		return true;
	}
	if (!ensure_scratch (vx.blasScratch, sz.buildScratchSize))
		return false;
	// static meshes arrive here with an empty slot; dynamic meshes reuse their ring structure while it is large enough
	if (!out.as || out.buf.size < sz.accelerationStructureSize)
	{
		retire_accel (out);
		VkDeviceSize size = rec.dynamic ? align_up (sz.accelerationStructureSize + sz.accelerationStructureSize / 2, 65536) : sz.accelerationStructureSize;
		if (!create_accel (out, size, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR))
			return false;
	}
	bi.dstAccelerationStructure = out.as;
	bi.scratchData.deviceAddress = scratch_addr (vx.blasScratch);
	const VkAccelerationStructureBuildRangeInfoKHR *pbr = br;
	pvkCmdBuildAccelerationStructuresKHR (cmd (), 1, &bi, &pbr);
	as_barrier ();		// the builds of a frame share the scratch buffer
	return true;
}

static const VAccel *mesh_blas (const GpuMeshRec &rec, int part)
{
	if (rec.dynamic)
		return rec.dynHas[part] ? &rec.dynBlas[part][rec.dynCur] : nullptr;
	const VAccel *a = part ? &rec.blasSpecial : &rec.blas;
	return a->as ? a : nullptr;
}

static bool build_mesh_blas (int cpuIndex, bool fastBuild)
{
	GpuMeshRec &rec = vx.meshes[cpuIndex];
	VAccel &outMain = rec.dynamic ? rec.dynBlas[0][vx.frameIndex] : rec.blas;
	VAccel &outSpecial = rec.dynamic ? rec.dynBlas[1][vx.frameIndex] : rec.blasSpecial;
	if (rec.dynamic)
	{
		rec.dynCur = vx.frameIndex;
		rec.dynHas[0] = rec.nOpaque + rec.nAlpha > 0;
		rec.dynHas[1] = rec.nSpecial > 0;
	}
	if (rec.nOpaque + rec.nAlpha > 0)
		if (!build_blas (rec, cpuIndex, rec.triOffset, rec.nOpaque, rec.nAlpha, outMain, fastBuild, false))
			return false;
	if (rec.nSpecial > 0)
		if (!build_blas (rec, cpuIndex, rec.triOffset + rec.nOpaque + rec.nAlpha, rec.nSpecial, 0, outSpecial, fastBuild, true))
			return false;
	return true;
}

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

// The instance records of a frame.  The rasterizer needs no acceleration structure,
// but what the tracer finds with a ray it has to be told: the light of an entity that
// has no lightmaps, the software renderer's (R_DrawEntitiesOnList, R_DrawViewModel).
static bool upload_instances (bool drawn)
{
	std::vector<GpuInstance> infos (rt_scene.numinsts ? rt_scene.numinsts : 1);
	memset (infos.data (), 0, infos.size () * sizeof(GpuInstance));
	for (int i=0 ; i<rt_scene.numinsts ; i++)
	{
		const rt_instance_t *in = &rt_scene.insts[i];
		GpuInstance &g = infos[i];
		fill_instance (in, g);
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
	if (!upload_buffer (vx.instances, infos.data (), infos.size () * sizeof(GpuInstance)))
		return false;
	ensure_heap_buffer (vx.instances, SLOT_INSTANCES);
	return true;
}

static bool build_tlas (void)
{
	std::vector<VkAccelerationStructureInstanceKHR> descs;
	descs.reserve (rt_scene.numinsts * 2);
	for (int i=0 ; i<rt_scene.numinsts ; i++)
	{
		const rt_instance_t *in = &rt_scene.insts[i];
		if (in->mesh < 0 || in->mesh >= (int)vx.meshes.size ())
			continue;
		const GpuMeshRec &rec = vx.meshes[in->mesh];
		if (!rec.valid)
			continue;
		for (int part=0 ; part<2 ; part++)
		{
			const VAccel *blas = mesh_blas (rec, part);
			if (!blas)
				continue;
			VkAccelerationStructureInstanceKHR d = {};
			for (int r=0 ; r<3 ; r++)
				for (int c=0 ; c<4 ; c++)
					d.transform.matrix[r][c] = in->xform[r][c];
			d.instanceCustomIndex = (uint32_t)i | (part ? GINST_SPECIAL_BIT : 0);
			// billboards keep their own mask (particles | sprite) so that only the translucent pass sees them
			d.mask = (part && !(rt_scene.meshes[in->mesh]->flags & RT_MESH_PARTICLES)) ? GMASK_SPECIAL : (in->mask & 0x7f);
			d.instanceShaderBindingTableRecordOffset = 0;
			d.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
			d.accelerationStructureReference = blas->addr;
			descs.push_back (d);
		}
	}
	void *cpu; VkBuffer buf; VkDeviceSize ofs; VkDeviceAddress addr;
	VkDeviceSize descSize = (descs.size () ? descs.size () : 1) * sizeof(VkAccelerationStructureInstanceKHR);
	if (!upload_alloc (descSize, 16, &cpu, &buf, &ofs, &addr))
		return false;
	if (descs.size ())
		memcpy (cpu, descs.data (), (size_t)descSize);

	VkAccelerationStructureGeometryKHR geom = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
	geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
	geom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
	geom.geometry.instances.data.deviceAddress = addr;
	VkAccelerationStructureBuildGeometryInfoKHR bi = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
	bi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
	bi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
	bi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	bi.geometryCount = 1;
	bi.pGeometries = &geom;
	uint32_t count = (uint32_t)descs.size ();
	VkAccelerationStructureBuildSizesInfoKHR sz = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
	pvkGetAccelerationStructureBuildSizesKHR (vx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, &count, &sz);
	if (!ensure_scratch (vx.tlasScratch, sz.buildScratchSize))
		return false;
	if (!vx.tlas.as || vx.tlas.buf.size < sz.accelerationStructureSize)
	{
		retire_accel (vx.tlas);
		if (!create_accel (vx.tlas, sz.accelerationStructureSize * 2, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR))
			return false;
	}
	bi.dstAccelerationStructure = vx.tlas.as;
	bi.scratchData.deviceAddress = scratch_addr (vx.tlasScratch);
	VkAccelerationStructureBuildRangeInfoKHR br = {};
	br.primitiveCount = count;
	const VkAccelerationStructureBuildRangeInfoKHR *pbr = &br;
	pvkCmdBuildAccelerationStructuresKHR (cmd (), 1, &bi, &pbr);
	as_barrier ();

	// set 0 of this frame slot names the structure (this frame has not bound it yet)
	VkWriteDescriptorSetAccelerationStructureKHR wa = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR };
	wa.accelerationStructureCount = 1;
	wa.pAccelerationStructures = &vx.tlas.as;
	VkWriteDescriptorSet w = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	w.pNext = &wa;
	w.dstSet = vx.frames[vx.frameIndex].set0;
	w.dstBinding = 2;
	w.descriptorCount = 1;
	w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
	vkUpdateDescriptorSets (vx.device, 1, &w, 0, nullptr);
	return true;
}

static void convert_light (const rt_light_t *l, GpuLight &g, const std::vector<uint32_t> &remap)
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

static bool upload_lights (void)
{
	const GpuMeshRec *world = (rt_scene.world_mesh >= 0 && rt_scene.world_mesh < (int)vx.meshes.size ()) ? &vx.meshes[rt_scene.world_mesh] : nullptr;
	// cpu triangle index -> arena index for the emissive lights (the world mesh's partition order)
	if (world && (vx.remapVersion != world->version || vx.remap.size () != (size_t)rt_scene.meshes[rt_scene.world_mesh]->numtris))
	{
		rt_mesh_t *m = rt_scene.meshes[rt_scene.world_mesh];
		vx.remap.assign (m->numtris, 0);
		uint32_t pos = 0;
		for (int pass=0 ; pass<3 ; pass++)
			for (int i=0 ; i<m->numtris ; i++)
				if (tri_class (m->tris[i].flags) == pass)
					vx.remap[i] = world->triOffset + pos++;
		vx.remapVersion = world->version;
		vx.lightsMapVersion = -1;
	}
	VkDeviceSize lightCap = ((VkDeviceSize)rt_scene.numstaticlights + MAX_DLIGHTS + 1) * sizeof(GpuLight);
	VkDeviceSize listCap = ((VkDeviceSize)(rt_scene.lightlist_capacity > 0 ? rt_scene.lightlist_capacity : 1)) * sizeof(int);
	if (vx.lightsMapVersion != rt_scene.map_version || !vx.lights.buf || vx.lights.size < lightCap || !vx.lightlists.buf || vx.lightlists.size < listCap)
	{
		std::vector<GpuLight> ls (rt_scene.numstaticlights + MAX_DLIGHTS + 1);
		memset (ls.data (), 0, ls.size () * sizeof(GpuLight));
		for (int i=0 ; i<rt_scene.numstaticlights ; i++)
			convert_light (&rt_scene.lights[i], ls[i], vx.remap);
		retire_visible_buffer (vx.lights);
		if (!create_buffer (vx.lights, lightCap, BUF_STORAGE, MEM_DEVICE)) return false;
		if (!upload_buffer_range (vx.lights, 0, ls.data (), ls.size () * sizeof(GpuLight))) return false;
		ensure_heap_buffer (vx.lights, SLOT_LIGHTS);
		retire_visible_buffer (vx.lightlists);
		if (!create_buffer (vx.lightlists, listCap, BUF_STORAGE, MEM_DEVICE)) return false;
		if (rt_scene.lightlist_data && rt_scene.lightlist_size > 0)
			if (!upload_buffer_range (vx.lightlists, 0, rt_scene.lightlist_data, (VkDeviceSize)rt_scene.lightlist_size * sizeof(int))) return false;
		ensure_heap_buffer (vx.lightlists, SLOT_LIGHTLISTS);
		vx.lightsMapVersion = rt_scene.map_version;
	}
	int ndl = rt_scene.numlights - rt_scene.numstaticlights;
	if (ndl > 0)
	{
		std::vector<GpuLight> dl (ndl);
		for (int i=0 ; i<ndl ; i++)
			convert_light (&rt_scene.lights[rt_scene.numstaticlights + i], dl[i], vx.remap);
		if (!upload_buffer_range (vx.lights, (VkDeviceSize)rt_scene.numstaticlights * sizeof(GpuLight), dl.data (), (VkDeviceSize)ndl * sizeof(GpuLight))) return false;
	}
	if (rt_scene.lightlist_data && rt_scene.frame_lightlist_pos > rt_scene.lightlist_size)
	{
		VkDeviceSize ofs = (VkDeviceSize)rt_scene.lightlist_size * sizeof(int);
		VkDeviceSize size = (VkDeviceSize)(rt_scene.frame_lightlist_pos - rt_scene.lightlist_size) * sizeof(int);
		if (!upload_buffer_range (vx.lightlists, ofs, rt_scene.lightlist_data + rt_scene.lightlist_size, size)) return false;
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
			convert_light (&rt_scene.lights[i], fl[i], vx.remap);
		if (!upload_buffer_range (vx.lights, 0, fl.data (), (VkDeviceSize)flameEnd * sizeof(GpuLight))) return false;
	}

	return true;
}

// The engine's 8-bit 2D layer into the overlay image: the rows of vid.buffer that were written
// since the last upload (vid_rowdirty, see vid.h), a copy for every run of them; all of it for
// a new image.  (The whole buffer every frame was 8 MB at 3840x2160 for the processor to copy
// and for the bus to carry.)  A frame that is not presented is submitted all the same
// (discard_frame), so no upload is lost.
static bool upload_overlay (void)
{
	const uint32_t w = vid.width, h = vid.height;
	if (!vx.overlay.img || vx.overlay.w != w || vx.overlay.h != h || !vid_rowdirty || vid.rowbytes != w)
	{
		if (!upload_texture (vx.overlay, vid.buffer, w, h, 1, VK_FORMAT_R8_UINT))
			return false;
		ensure_heap_sampled (vx.overlay, SLOT_OVERLAY);
		if (vid_rowdirty)
			memset (vid_rowdirty, 0, h);
		return true;
	}
	bool open = false;
	for (uint32_t y=0 ; y<h ; )
	{
		if (!vid_rowdirty[y])
		{
			y++;
			continue;
		}
		// a run of rows, with gaps of a few clean rows taken along (fewer copies)
		uint32_t y1 = y + 1;
		for (uint32_t k=y1 ; k<h && k<y1+8 ; k++)
			if (vid_rowdirty[k])
				y1 = k + 1;
		while (y1 < h && vid_rowdirty[y1])
		{
			y1++;
			for (uint32_t k=y1 ; k<h && k<y1+8 ; k++)
				if (vid_rowdirty[k])
					y1 = k + 1;
		}
		void *cpu; VkBuffer src; VkDeviceSize ofs;
		if (!upload_alloc ((VkDeviceSize)w * (y1 - y), 16, &cpu, &src, &ofs))
			return false;
		memcpy (cpu, vid.buffer + (size_t)y * w, (size_t)w * (y1 - y));
		if (!open)
		{
			transition (vx.overlay, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
			open = true;
		}
		VkBufferImageCopy c = {};
		c.bufferOffset = ofs;
		c.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		c.imageOffset = { 0, (int32_t)y, 0 };
		c.imageExtent = { w, y1 - y, 1 };
		vkCmdCopyBufferToImage (cmd (), src, vx.overlay.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
		memset (vid_rowdirty + y, 0, y1 - y);
		y = y1;
	}
	if (open)
		transition (vx.overlay, VK_IMAGE_LAYOUT_GENERAL);
	return true;
}

extern "C" void DXR_NewMap (void)
{
	if (!vx.inited)
		return;
	if (vx.cmdOpen)
		discard_frame ();
	wait_gpu_idle ();
	release_scene ();
	fg.havePrev = false;		// frame generation starts over with the new map
	vk_log ("new map: %i meshes, %i materials", rt_scene.nummeshes, rt_scene.nummats);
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
	c.frame = { fixedSeed ? (uint)atoi (fixedSeed) : (uint)vx.frameCounter, (uint)spp, (uint)rt_bounces.value, rt_pathtrace.value > 0 ? 1u : 0u };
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
	int h = vx.histIndex;		// (also the geometry's images by turns)
	c.heap5 = { SLOT_COLOR, SLOT_ALBEDO, SLOT_EMISSIVE, (uint)(h ? SLOT_NORMALDEPTH1 : SLOT_NORMALDEPTH0) };
	c.heap6 = { SLOT_WPOS, (uint)(h ? SLOT_OBJID1 : SLOT_OBJID0), (uint)(SLOT_HISTORY0 + h), (uint)(SLOT_HISTORY0 + (h ^ 1)) };
	c.heap7 = { (uint)(SLOT_MOMENTS0 + h), (uint)(SLOT_MOMENTS0 + (h ^ 1)), SLOT_TMP0, SLOT_TMP1 };
	c.heap8 = { SLOT_FINAL, (uint)(h ? SLOT_NORMALDEPTH0 : SLOT_NORMALDEPTH1), (uint)(h ? SLOT_OBJID0 : SLOT_OBJID1), SLOT_WPOS };	// (no shader reads .w)
	int pathtrace = rt_pathtrace.value > 0;
	int temporal = rt_accumulate.value > 0 && (pathtrace || rt_softshadows.value > 0);
	int spatial = rt_denoise.value > 0 && (pathtrace || rt_softshadows.value > 0);
	c.misc = { (uint)(cl.time * 1000.0), (uint)(temporal && vx.historyValid), (uint)spatial, (uint)(pathtrace ? 32 : 12) };
	c.misc2 = { rt_reflections.value > 0 ? 1u : 0u, rt_viewmodel.value > 0 ? 1u : 0u, (cl.worldmodel && cl.worldmodel->lightdata) ? 1u : 0u, (uint)rt_scene.nummats };
	c.sky_avg = { rt_scene.sky.avg[0], rt_scene.sky.avg[1], rt_scene.sky.avg[2], 0 };
	c.warp = { rt_scene.warp ? 1.0f : 0.0f, 3.0f * cam->vh / 200.0f, rt_scene.warp_phase, 0 };
	c.blend_scale = { rt_scene.blend_scale[0], rt_scene.blend_scale[1], rt_scene.blend_scale[2], 0 };
	c.blend_add = { rt_scene.blend_add[0], rt_scene.blend_add[1], rt_scene.blend_add[2], 0 };
	c.heap10 = { SLOT_RASTER_COLOR, SLOT_RASTER_DEPTH, 0, 0 };
	c.fsr_proj = { cam->znear > 0 ? cam->znear : 4.0f, PROJ_ZFAR, 0, 0 };
	for (int i=0 ; i<64 ; i++)
		((float *)&c.lightstyles[i/4])[i&3] = rt_scene.lightstyle[i];
	c.view = { GVIEW_GBUFFER, 0, (uint)rw, (uint)rh };
	c.comp = { 0, SLOT_CURPAL, 0, 0 };
	c.raster = { SLOT_VISIBILITY, SLOT_LAYER0, SLOT_LAYER0 + 1, SLOT_LAYER0 + 2 };
}

// Console output can re-enter the screen update while the backend is in the middle
// of a frame (Con_Printf redraws the console as long as no map is up); the nested
// update is skipped.
static bool vk_busy = false;
namespace {
struct BusyScope
{
	BusyScope () { vk_busy = true; }
	~BusyScope () { vk_busy = false; }
};
}

static void abort_frame (const char *why)
{
	discard_frame ();
	wait_gpu_idle ();
	release_scene ();
	vx.failedFrames++;
	vk_log ("frame dropped: %s failed (%i in a row)", why, vx.failedFrames);
	if (vx.failedFrames >= 3 && !vk_device_lost)
	{
		vk_log ("giving up on the GPU renderers (rt_mode 1 renders)");
		vk_device_lost = true;
		Cvar_SetValue ("rt_mode", 1);
	}
}

// the scene of this frame on the GPU: materials, static buffers, the meshes the frame's
// instances use, and for the tracer their acceleration structures
static const char *upload_scene (bool drawn)
{
	std::vector<int> toBuild;
	if (vx.uploadedMapVersion != rt_scene.map_version || vx.cpuMeshes.empty ())
	{
		if (!upload_materials ()) return "material upload";
		if (!upload_static_scene ()) return "static scene upload";
		vx.uploadedMapVersion = rt_scene.map_version;
	}
	else if (rt_scene.nummats != (int)vx.textures.size ())
	{
		if (!upload_materials ()) return "material upload";
	}
	vx.flamesFrame = false;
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
			vx.meshes[mi].dynHas[0] = vx.meshes[mi].dynHas[1] = false;
			vx.flamesFrame = true;
			continue;
		}
		if (nb)
			toBuild.push_back (mi);
	}
	if (!upload_arenas ()) return "geometry upload";
	if (!drawn)
		for (size_t k=0 ; k<toBuild.size () ; k++)
			if (!build_mesh_blas (toBuild[k], rt_scene.meshes[toBuild[k]]->dynamic != 0))
				return "bottom level structure build";
	if (!upload_instances (drawn)) return "instance upload";
	if (!drawn && !build_tlas ()) return "top level structure build";
	if (!upload_lights ()) return "light upload";
	barrier_all ();
	return nullptr;
}

// records the rasterizer's draws (rt_mode 3): what is seen into the visibility image,
// then the sprites and particles into the layer images
static bool draw_scene (const FrameConstants &fc, int rw, int rh)
{
	struct DrawArgs { uint32_t inst, triBase, flags, pad; };
	if (vx.tilesNew)
	{
		// (a new image's contents are undefined: no mark of a frame to come may be in it)
		transition (vx.tiles, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
		VkClearColorValue zero = {};
		VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		vkCmdClearColorImage (cmd (), vx.tiles.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
		vx.tilesNew = false;
	}
	transition (vx.tiles, VK_IMAGE_LAYOUT_GENERAL);
	transition (vx.visibility, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	transition (vx.drawZ, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
	if (!bind_constants (fc, VK_PIPELINE_BIND_POINT_GRAPHICS))
		return false;
	VkViewport vp = { 0, 0, (float)rw, (float)rh, 0, 1 };
	VkRect2D sc = { { 0, 0 }, { (uint32_t)rw, (uint32_t)rh } };
	for (int pass=0 ; pass<(vx.drawLayers ? 2 : 1) ; pass++)
	{
		VkRenderingAttachmentInfo ca[3] = {};
		int ncol = pass ? 3 : 1;
		for (int i=0 ; i<ncol ; i++)
		{
			VTex &t = pass ? vx.drawLayer[i] : vx.visibility;
			if (pass)
				transition (t, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
			ca[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
			ca[i].imageView = t.view;
			ca[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
			ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
			ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
			if (pass)
			{
				// (the second one's alpha: everything gets through)
				ca[i].clearValue.color.float32[3] = i == 1 ? 1.0f : 0.0f;
			}
		}
		VkRenderingAttachmentInfo za = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
		za.imageView = vx.drawZ.view;
		za.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
		za.loadOp = pass ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
		za.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		za.clearValue.depthStencil.depth = 0.0f;		// infinitely far (depth is reversed)
		VkRenderingInfo ri = { VK_STRUCTURE_TYPE_RENDERING_INFO };
		ri.renderArea = sc;
		ri.layerCount = 1;
		ri.colorAttachmentCount = ncol;
		ri.pColorAttachments = ca;
		ri.pDepthAttachment = &za;
		if (pass)
			barrier_all ();		// (billboard_ps marks the tiles the last frame's shading read)
		vkCmdBeginRendering (cmd (), &ri);
		VkPipeline bound = pass ? vx.billboardPso : vx.drawPso;
		vkCmdBindPipeline (cmd (), VK_PIPELINE_BIND_POINT_GRAPHICS, bound);
		vkCmdSetViewport (cmd (), 0, 1, &vp);
		vkCmdSetScissor (cmd (), 0, 1, &sc);
		for (int i=0 ; i<rt_scene.numinsts ; i++)
		{
			const rt_instance_t *in = &rt_scene.insts[i];
			if (in->mesh < 0 || in->mesh >= (int)vx.meshes.size () || !rt_scene.meshes[in->mesh])
				continue;
			const GpuMeshRec &rec = vx.meshes[in->mesh];
			bool billboards = (rt_scene.meshes[in->mesh]->flags & RT_MESH_PARTICLES) != 0;
			if (!rec.valid || billboards != (pass == 1) || (rt_scene.meshes[in->mesh]->flags & RT_MESH_FLAME))
				continue;
			const uint32_t ranges[3][3] = {
				{ rec.triOffset, rec.nOpaque, 0 },
				{ rec.triOffset + rec.nOpaque, rec.nAlpha, 1 },
				{ rec.triOffset + rec.nOpaque + rec.nAlpha, rec.nSpecial, 0 } };
			for (int r=0 ; r<3 ; r++)
			{
				if (!ranges[r][1])
					continue;
				DrawArgs a = { (uint32_t)i, ranges[r][0], ranges[r][2], 0 };
				// (the alpha tested range: the pipeline whose shader can discard)
				VkPipeline want = pass ? vx.billboardPso : (ranges[r][2] ? vx.drawAlphaPso : vx.drawPso);
				if (want != bound)
				{
					vkCmdBindPipeline (cmd (), VK_PIPELINE_BIND_POINT_GRAPHICS, want);
					bound = want;
				}
				vkCmdPushConstants (cmd (), vx.layout, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, &a);
				vkCmdDraw (cmd (), ranges[r][1] * 3, 1, 0, 0);
			}
		}
		vkCmdEndRendering (cmd ());
	}
	transition (vx.visibility, VK_IMAGE_LAYOUT_GENERAL);
	for (int i=0 ; i<3 ; i++)
		if (vx.drawLayer[i].layout != VK_IMAGE_LAYOUT_UNDEFINED)
			transition (vx.drawLayer[i], VK_IMAGE_LAYOUT_GENERAL);
	return true;
}

// The flames (rt_flame, rt/rt_flame.c): their volumes into vx.flameAcc and vx.flameSpan
// (flame_ps adds up the light along the view's rays, against the view's depth), then into
// the view (flame_resolve, with the heat haze): the emissive image, or a lean frame's lit
// color.  After the view is shaded and denoised, before anything else reads it.
static bool flames_this_frame (void)
{
	return vx.flamesFrame && vx.flamePso && vx.flameResolvePso && rt_scene.flames;
}

// (drawn: a frame of the rasterizer, whose depth buffer is the view's depth for flame_ps;
// volumes: the volumes alone, into flameAcc and flameSpan, for the lean frame's one pass,
// which adds their light itself (finalPso): *volumes gets the rectangle, x1 = 0 for none)
static bool record_flames (const FrameConstants &fc, bool lean, int rw, int rh, bool drawn, int *volumes = nullptr)
{
	struct FlameArgs { uint32_t inst, triBase; float strength; uint32_t depth; float sphere[4]; };
	struct FlameResolve { uint32_t lean; float haze, time, thick; uint32_t acc, span, origin, end; };
	const VkShaderStageFlags stages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

	// the part of the view the flames can cover: drawn, resolved and copied there alone
	int rect[4];
	if (volumes)
		volumes[0] = volumes[1] = volumes[2] = volumes[3] = 0;
	if (!RT_FlameScreenRect (rw, rh, rect))
		return true;			// (no flame in front of the camera)
	const VkRect2D box = { { rect[0], rect[1] }, { (uint32_t)(rect[2] - rect[0]), (uint32_t)(rect[3] - rect[1]) } };
	if (!ensure_flame_targets (rw, rh))
		return false;
	barrier_all ();			// (the view's depth is read)
	if (drawn)
		transition (vx.drawZ, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	transition (vx.flameAcc, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	transition (vx.flameSpan, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	if (!bind_constants (fc, VK_PIPELINE_BIND_POINT_GRAPHICS))
		return false;
	VkRenderingAttachmentInfo ca[2] = {};
	for (int i=0 ; i<2 ; i++)
	{
		ca[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
		ca[i].imageView = i ? vx.flameSpan.view : vx.flameAcc.view;
		ca[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
		ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	}
	ca[1].clearValue.color.float32[0] = 65504.0f;		// (the nearest entry: none)
	VkViewport vp = { 0, 0, (float)rw, (float)rh, 0, 1 };
	VkRenderingInfo ri = { VK_STRUCTURE_TYPE_RENDERING_INFO };
	ri.renderArea = box;		// (the clear too)
	ri.layerCount = 1;
	ri.colorAttachmentCount = 2;
	ri.pColorAttachments = ca;
	vkCmdBeginRendering (cmd (), &ri);
	vkCmdBindPipeline (cmd (), VK_PIPELINE_BIND_POINT_GRAPHICS, vx.flamePso);
	vkCmdSetViewport (cmd (), 0, 1, &vp);
	vkCmdSetScissor (cmd (), 0, 1, &box);
	for (int i=0 ; i<rt_scene.numinsts ; i++)
	{
		const rt_instance_t *in = &rt_scene.insts[i];
		if (!(in->mask & RT_MASK_FLAME) || in->mesh < 0 || in->mesh >= (int)vx.meshes.size () || !rt_scene.meshes[in->mesh])
			continue;
		const GpuMeshRec &rec = vx.meshes[in->mesh];
		uint32_t ntri = rec.nOpaque + rec.nAlpha + rec.nSpecial;
		if (!rec.valid || !ntri)
			continue;
		FlameArgs a;
		a.inst = (uint32_t)i;
		a.triBase = rec.triOffset;
		a.strength = in->alpha;
		a.depth = drawn ? (uint32_t)SLOT_DRAWZ : 0u;
		float ex = in->bmax[0] - in->bmin[0], ey = in->bmax[1] - in->bmin[1], ez = in->bmax[2] - in->bmin[2];
		a.sphere[0] = 0.5f * (in->bmin[0] + in->bmax[0]);
		a.sphere[1] = 0.5f * (in->bmin[1] + in->bmax[1]);
		a.sphere[2] = 0.5f * (in->bmin[2] + in->bmax[2]);
		a.sphere[3] = 0.5f * sqrtf (ex * ex + ey * ey + ez * ez) + 1.0f;
		vkCmdPushConstants (cmd (), vx.layout, stages, 0, sizeof(a), &a);
		vkCmdDraw (cmd (), ntri * 3, 1, 0, 0);
	}
	vkCmdEndRendering (cmd ());
	transition (vx.flameAcc, VK_IMAGE_LAYOUT_GENERAL);
	transition (vx.flameSpan, VK_IMAGE_LAYOUT_GENERAL);
	if (volumes)
	{
		memcpy (volumes, rect, sizeof(rect));
		return true;
	}

	// into the view, through the haze (into tmp0, copied over: neighbors are read)
	if (!bind_constants (fc))
		return false;
	FlameResolve r;
	r.lean = lean ? 1 : 0;
	r.haze = rt_flame_haze.value > 0 ? 2.5f * rt_flame_haze.value : 0.0f;
	r.time = (float)fmod (cl.time, 3600.0);
	r.thick = 14.0f;
	r.acc = SLOT_FLAME_ACC;
	r.span = SLOT_FLAME_SPAN;
	r.origin = (uint32_t)rect[0] | ((uint32_t)rect[1] << 16);
	r.end = (uint32_t)rect[2] | ((uint32_t)rect[3] << 16);
	vkCmdBindPipeline (cmd (), VK_PIPELINE_BIND_POINT_COMPUTE, vx.flameResolvePso);
	vkCmdPushConstants (cmd (), vx.layout, stages, 0, sizeof(r), &r);
	vkCmdDispatch (cmd (), (uint32_t)(rect[2] - rect[0] + 7) / 8, (uint32_t)(rect[3] - rect[1] + 7) / 8, 1);
	barrier_all ();
	VTex &dst = lean ? vx.color : vx.emissive;
	VkImageCopy c = {};
	c.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	c.dstSubresource = c.srcSubresource;
	c.srcOffset = c.dstOffset = { rect[0], rect[1], 0 };
	c.extent = { (uint32_t)(rect[2] - rect[0]), (uint32_t)(rect[3] - rect[1]), 1 };
	vkCmdCopyImage (cmd (), vx.tmp[0].img, VK_IMAGE_LAYOUT_GENERAL, dst.img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
	barrier_all ();
	return true;
}

// a frame of the backend's own: traced (rt_mode 2), or drawn (rt_mode 3)
static void render_frame (bool drawn)
{
	if (!vx.inited || vk_device_lost || vk_busy || !(drawn ? vx.canDraw : vx.canTrace))
		return;
	BusyScope busy;
	double t0 = Sys_FloatTime ();

	// a frame that was recorded but never presented (a second view in the same update)
	// is executed without a present: its commands carry uploads and builds
	if (vx.frameOpen)
	{
		submit_frame (false, 0);
		if (!vx.rasterFrame && !vx.drawnFrame)
		{
			vx.histIndex ^= 1;
			vx.historyValid = true;
		}
	}
	vx.cpuFrame = vx.softFrame = vx.rasterFrame = vx.fusedFrame = false;
	if (!begin_frame ())
		return;
	timestamp (0);

	float dscale = rt_dxr_scale.value > 0 ? rt_dxr_scale.value : 1.0f;
	int rw = (int)(rt_scene.cam.vw * dscale), rh = (int)(rt_scene.cam.vh * dscale);
	if (rw < 32) rw = 32; if (rh < 32) rh = 32;
	if (rw > rt_scene.cam.vw) rw = rt_scene.cam.vw;
	if (rh > rt_scene.cam.vh) rh = rt_scene.cam.vh;
	rw &= ~1; rh &= ~1;
	if (rw != vx.rw || rh != vx.rh)
	{
		discard_frame ();
		wait_gpu_idle ();
		bool ok = create_render_targets (rw, rh);
		if (!begin_frame ())
			return;
		if (!ok)
		{
			vx.rw = vx.rh = 0;
			abort_frame ("render targets");
			return;
		}
		timestamp (0);
	}
	if (drawn && !ensure_draw_targets (rw, rh))
	{
		abort_frame ("the rasterizer's render targets");
		return;
	}
	rt_scene.cam.w = rw;
	rt_scene.cam.h = rh;
	if (rt_fsr.value > 0 && !vx.fsrSaid)
	{
		vk_log ("rt_fsr: the FSR upscaler is a Direct3D 12 library; the Vulkan backend shows the view without it (rt_api 0 for FSR)");
		vx.fsrSaid = true;
	}

	const char *failed = upload_scene (drawn);
	if (failed)
	{
		abort_frame (failed);
		return;
	}

	FrameConstants fc;
	fill_constants (fc, rw, rh);
	if (drawn)
	{
		// one sample in the middle of every pixel, and nothing for the denoiser to do
		fc.frame.y = 1;
		fc.frame.w = 0;
		fc.misc.y = fc.misc.z = 0;
		vx.drawLayers = false;
		for (int i=0 ; i<rt_scene.numinsts && !vx.drawLayers ; i++)
		{
			int mi = rt_scene.insts[i].mesh;
			if (mi >= 0 && mi < (int)vx.meshes.size () && rt_scene.meshes[mi] && (rt_scene.meshes[mi]->flags & RT_MESH_PARTICLES) && vx.meshes[mi].valid)
				vx.drawLayers = true;
		}
		if (!vx.drawLayers)
			fc.misc3.z |= 2;
		else if (vx.fragStores)
		{
			// the tiles of 8x8 pixels the billboards are drawn into get this frame's mark, and the
			// shading kernel reads the layer images there alone
			if (++vx.tileMark == 0)
				vx.tileMark = 1;
			fc.misc3.x = vx.tileMark;
			fc.misc3.w = SLOT_TILES;
		}
		// a lean frame: with neither the network nor frame generation the composite is all
		// that reads the frame, and it gets the lit color alone.  (Frame generation that is on
		// but idle, while frames come faster than two refresh periods, as the rasterizer's do,
		// reads nothing: when it starts, DXR_Present, the next frame is not lean.)
		if (rt_nr.value <= 0 && (rt_fg.value <= 0 || !fg.active))
		{
			fc.misc3.z |= 1;
			fc.view = { GVIEW_LIT, 0, (uint)rw, (uint)rh };
		}
	}
	// ... and a lean frame whose view is of the render size, neither warped nor a debug view,
	// is shaded where it is composited, in one pass with the flames (finalPso): its lit color
	// never goes to memory
	vx.fusedFrame = drawn && (fc.misc3.z & 1u) && vx.finalPso && rw == rt_scene.cam.vw && rh == rt_scene.cam.vh && fc.warp.x <= 0
		&& fc.flags.w == 0 && (int)fc.res.z + rw <= vx.width && (int)fc.res.w + rh <= vx.height;
	// (the flames (rt_flame) compare with the view depth: in a drawn frame the depth buffer's,
	// so that a lean frame need not write the G-buffer's)
	bool flames = flames_this_frame ();
	vx.fc = fc;
	vx.haveConstants = true;

	if (drawn)
	{
		// --- draw: the GPU rasterizes what is seen, one compute thread per pixel shades it ---
		if (!draw_scene (fc, rw, rh) || !bind_constants (fc))
		{
			abort_frame ("the draw");
			return;
		}
		barrier_all ();
		if (vx.fusedFrame)
		{
			// (the one pass of DXR_Present shades it: the flames' volumes are all that is drawn here)
			int rect[4] = { 0, 0, 0, 0 };
			if (flames && !record_flames (fc, true, rw, rh, true, rect))
			{
				abort_frame ("the flames");
				return;
			}
			uint32_t *a = vx.fusedArgs;
			bool lit = rect[2] > rect[0] && rect[3] > rect[1];
			float haze = rt_flame_haze.value > 0 ? 2.5f * rt_flame_haze.value : 0.0f, time = (float)fmod (cl.time, 3600.0), thick = 14.0f;
			a[0] = 0;
			memcpy (&a[1], &haze, 4);
			memcpy (&a[2], &time, 4);
			memcpy (&a[3], &thick, 4);
			a[4] = lit ? (uint32_t)SLOT_FLAME_ACC : 0u;
			a[5] = SLOT_FLAME_SPAN;
			a[6] = (uint32_t)rect[0] | ((uint32_t)rect[1] << 16);
			a[7] = (uint32_t)rect[2] | ((uint32_t)rect[3] << 16);
			barrier_all ();
		}
		else
		{
			dispatch (vx.shadePso, nullptr, rw, rh);
			barrier_all ();
			// --- the flames (rt_flame): into the view before anything reads it ---
			if (flames && !record_flames (fc, (fc.misc3.z & 1u) != 0, rw, rh, true))
			{
				abort_frame ("the flames");
				return;
			}
		}
		timestamp (1);
		timestamp (2);
	}
	else
	{
		// --- trace: one compute thread per pixel, all rays are ray queries ---
		if (!bind_constants (fc))
		{
			abort_frame ("constants");
			return;
		}
		dispatch (vx.tracePso, nullptr, rw, rh);
		barrier_all ();
		timestamp (1);

		// --- denoise ---
		int temporal = fc.misc.y != 0;
		int spatial = fc.misc.z != 0;
		// the temporal pass (with accumulation off it keeps the history consistent), which also
		// writes the a-trous input, or the result when there is no spatial filter; then the a-trous
		// iterations, the last of which writes the result (denoise.hlsl)
		uint32_t k[4] = { 0, spatial ? 1u : (temporal ? 2u : 0u), 0, 0 };
		dispatch (vx.denoisePso, k, rw, rh);
		barrier_all ();
		if (spatial)
		{
			int ping = 0;
			for (int it=0 ; it<4 ; it++)
			{
				k[0] = 2; k[1] = 1u << it; k[2] = ((it == 0 && temporal) ? 1u : 0u) | (it == 3 ? 2u : 0u); k[3] = (uint32_t)ping;
				dispatch_atrous (vx.denoisePso, k, rw, rh, 1u << it);
				barrier_all ();
				ping ^= 1;
			}
		}

		// --- the flames (rt_flame): into the view before anything reads it (counted with the denoiser) ---
		if (flames && !record_flames (fc, false, rw, rh, false))
		{
			abort_frame ("the flames");
			return;
		}
		timestamp (2);
		// (the next traced frame reprojects with this one's geometry: the images by turns)
	}

	// the frame's command buffer stays open: DXR_Present adds the composite after the 2D layer is drawn
	vx.frameOpen = true;
	vx.drawnFrame = drawn;
	// (the wait for the GPU in begin_frame is not the scene's: it is the stats' wait_ms)
	rt_scene.stats.scene_ms += (Sys_FloatTime () - t0) * 1000.0 - vx.slotWaitMs;
	rt_scene.stats.wait_ms = vx.slotWaitMs;
	rt_scene.stats.trace_ms = vx.gpuTraceMs;
	rt_scene.stats.denoise_ms = drawn ? 0 : vx.gpuDenoiseMs;
	rt_scene.stats.present_ms = vx.gpuCompositeMs;
	rt_scene.stats.rays = drawn ? 0 : rw * rh * (int)fc.frame.y;
	rt_scene.stats.isa = drawn ? "Vulkan rasterizer" : "Vulkan RT";
	rt_scene.stats.threads = 0;
	rt_scene.stats.frame_spp = (int)fc.frame.y;
}

extern "C" void DXR_RenderFrame (void)
{
	render_frame (false);
}

extern "C" void DXR_RenderDrawnFrame (void)
{
	render_frame (true);
}

// The view of the software rasterizer through the backend (rt_mode 0 with rt_nr or
// rt_fg): the palette indices and the z codes of the viewport, as the composite and the
// pictures read them.  The frame is left open: DXR_Present composites the view under the
// 2D layer like a traced frame.
extern "C" qboolean DXR_RenderRasterFrame (const byte *color, const unsigned short *zcodes, int w, int h)
{
	if (!vx.inited || vk_device_lost || vk_busy)
		return false;
	BusyScope busy;
	if (vx.frameOpen)
	{
		submit_frame (false, 0);
		if (!vx.rasterFrame && !vx.drawnFrame)
		{
			vx.histIndex ^= 1;
			vx.historyValid = true;
		}
	}
	vx.cpuFrame = vx.softFrame = false;
	if (!begin_frame ())
		return false;
	timestamp (0);
	rt_scene.cam.w = w;
	rt_scene.cam.h = h;
	FrameConstants fc;
	fill_constants (fc, w, h);
	fc.view = { GVIEW_RASTER, 1, (uint)w, (uint)h };
	bool ok = upload_texture (vx.rasterColor, color, w, h, 1, VK_FORMAT_R8_UINT)
		&& upload_texture (vx.rasterDepth, zcodes, w, h, 2, VK_FORMAT_R16_UINT)
		&& ensure_palette ();
	if (!ok)
	{
		discard_frame ();
		return false;
	}
	ensure_heap_sampled (vx.rasterColor, SLOT_RASTER_COLOR);
	ensure_heap_sampled (vx.rasterDepth, SLOT_RASTER_DEPTH);
	timestamp (1);
	timestamp (2);
	vx.fc = fc;
	vx.haveConstants = true;
	vx.rasterFrame = true;
	vx.drawnFrame = false;
	vx.fusedFrame = false;
	vx.frameOpen = true;
	rt_scene.stats.trace_ms = vx.gpuTraceMs;
	rt_scene.stats.denoise_ms = 0;
	rt_scene.stats.present_ms = vx.gpuCompositeMs;
	rt_scene.stats.rays = 0;
	rt_scene.stats.isa = "rasterizer";
	rt_scene.stats.threads = 0;
	rt_scene.stats.frame_spp = 0;
	return true;
}

extern "C" void DXR_RenderCpuFrame (void)
{
	vx.cpuFrame = true;
}

extern "C" void DXR_RenderSoftFrame (void)
{
	vx.softFrame = true;
}

extern "C" void DXR_FrameGenInfo (char *buf, int size)
{
	if (!vx.inited || rt_fg.value <= 0)
		snprintf (buf, size, "off");
	else if (!vx.fgPso || fg.failed)
		snprintf (buf, size, "not available");
	else if (!fg.active)
	{
		if (fg.interval > 0)
			snprintf (buf, size, "on, idle: %.0f frames a second rendered, it starts below %.0f (2 refresh periods a frame)", 1.0 / fg.interval, 1.0 / (2.1 * vx.refresh));
		else
			snprintf (buf, size, "on, idle");
	}
	else
		snprintf (buf, size, "on: %.0f frames a second rendered, %.0f shown", 1.0 / fg.interval, fg.lastImages / fg.interval);
}

extern "C" qboolean DXR_NeedsRestart (void)
{
	return false;
}

extern "C" int DXR_ImagesPresented (void)
{
	return vk_images_presented;
}

// ---------------------------------------------------------------------------
// presentation
// ---------------------------------------------------------------------------
// the swap chain is made again when the present mode it was made for is not what
// vid_vsync and frame generation ask for, or when it is out of date
static bool ensure_swapchain (bool many)
{
	if (vx.swapchain && !vx.swapStale && (vid_vsync.value > 0) == vx.swapVsync && many == vx.swapMany)
		return true;
	vx.swapMany = many;
	wait_gpu_idle ();
	vkDeviceWaitIdle (vx.device);		// (the presents still queued use the old swap chain and its semaphores)
	probe_catch_up (0.1);				// (the present probe has its answers from the old one)
	return create_swapchain ();
}

// ---------------------------------------------------------------------------
// neural rendering: the 3D view through the daemon (rt_nr, rt/rt_nr.c)
//
// The view alone, tone mapped, without the 2D layer, the warp and the palette shift,
// is made at the size rt_nr_scale says (picture.hlsl), with the motion of every one of
// its pixels; both go to the daemon, and the game waits for the answer (the frame rate
// is the network's).  What the network changed about its picture is added to the view
// at full size, and that picture goes under the 2D layer (the composite's picture
// mode), with the warp and the palette shift after it.  The network never sees the
// status bar, the console or the statistics.  Without a daemon the view is shown as
// rendered and the pipe is tried again.
// ---------------------------------------------------------------------------
static bool ensure_nr_targets (int nw, int nh, int vw, int vh, bool readback)
{
	const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
		| VK_IMAGE_USAGE_TRANSFER_DST_BIT;	// (the picture a frame before was given, back for its answer: rt_nr_async)
	if (!vx.nrIn.img || (int)vx.nrIn.w != nw || (int)vx.nrIn.h != nh)
	{
		wait_gpu_idle ();
		destroy_texture (vx.nrIn);
		destroy_texture (vx.nrMotion);
		if (!create_texture (vx.nrIn, nw, nh, VK_FORMAT_R8G8B8A8_UNORM, usage)
			|| !create_texture (vx.nrMotion, nw, nh, VK_FORMAT_R32G32_SFLOAT, usage))
		{
			destroy_texture (vx.nrIn);
			return false;
		}
		heap_storage (SLOT_NR_IN_UAV, vx.nrIn.view);
		heap_sampled (SLOT_NR_IN, vx.nrIn.view, VK_IMAGE_LAYOUT_GENERAL);
		heap_storage (SLOT_NR_MOTION_UAV, vx.nrMotion.view);
		transition (vx.nrIn, VK_IMAGE_LAYOUT_GENERAL);
		transition (vx.nrMotion, VK_IMAGE_LAYOUT_GENERAL);
	}
	// The native AMD runtime never reads the image back to the CPU. Allocate
	// daemon staging lazily, also when changing providers at the same size.
	if (readback)
	{
		VkDeviceSize bytes = (VkDeviceSize)nw * nh * 12;
		if (!vx.nrReadback.buf || vx.nrReadback.size < bytes)
		{
			if (!wait_gpu_idle ())
				return false;
			destroy_buffer (vx.nrReadback);
			if (!create_buffer (vx.nrReadback, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MEM_READBACK))
				return false;
		}
		vx.nrAnswer.resize ((size_t)nw * nh * 4);
	}
	if (!vx.nrPic.img || (int)vx.nrPic.w != vw || (int)vx.nrPic.h != vh)
	{
		wait_gpu_idle ();
		destroy_texture (vx.nrPic);
		if (!create_texture (vx.nrPic, vw, vh, VK_FORMAT_R8G8B8A8_UNORM, usage))
			return false;
		heap_storage (SLOT_NRPIC_UAV, vx.nrPic.view);
		heap_sampled (SLOT_NRPIC, vx.nrPic.view, VK_IMAGE_LAYOUT_GENERAL);
		transition (vx.nrPic, VK_IMAGE_LAYOUT_GENERAL);
	}
	return true;
}

// ---------------------------------------------------------------------------
// neural rendering on a Radeon: rtquake_amdnr.dll in the frame (rt_nr)
//
// rtquake_amdnr.dll (an optional library, see rtquake_amdnr.h) runs the network with kernels of its own on the GPU's matrix
// cores (VK_KHR_cooperative_matrix: v_wmma on RDNA 3 and later), from the network's weights
// (a file of its own; neither is part of this repository).  The picture it is given is the daemon's
// (picture.hlsl at rt_nr_scale, with the motion of its pixels); it is copied into a buffer
// the DLL reads, the DLL records the network into this frame's command buffer, and its
// answer is copied into vx.nrOut, from which the second picture pass adds what the network
// changed to the view at full size, as for the daemon.  Nothing is read back.  rt_nr_amd 0
// leaves it out (the daemon then).
//
// Where the GPU has a queue that computes without graphics (every Radeon), the network runs
// there: the frame's commands up to its picture go to the GPU, the network's pass to the
// compute queue after them, and the rest of the frame (the answer on the view, the 2D layer,
// the presents) in a second command buffer, which waits for the pass.  With rt_nr_async (and
// without frame generation) it waits for the frame before's pass instead, which ran beside
// this frame's tracing, and puts that answer on the view of that frame (kept, float32: the
// picture is the one the frame itself would have had): the network costs the GPU time it
// could not share, and the 3D view is a frame late (the 2D layer is not).
// ---------------------------------------------------------------------------
static struct AmdNr
{
	HMODULE				dll = nullptr;
	const ramd_api_t	*api = nullptr;
	int					state = 0;			// 1 = running on this device, -1 = it did not (said), 0 = not tried
	int					ready = -1;			// the DLL and its weights are there (asked once)
	bool				reset = true;		// the next picture throws the history away
	double				last = 0;			// when the last picture went through
	int					scene = -1;			// rt_scene.map_version of that picture
	int					frames = 0;
	int					w = 0, h = 0;		// the size of the picture the buffers are for
	// the picture, its motion and the answer, as the DLL reads and writes them: on the compute
	// queue two of each (a frame's pass and the frame before's), in the frame one
	struct Entry
	{
		VBuf			in, motion, out;
		uint64_t		done = 0;			// compLine's value once the pass that used them last is done
	}					ring[2];
	int					next = 0;			// the entry of the next pass
	VTex				view[2];			// rt_nr_async: the view of each entry's frame as it was displayed (float32)
	// rt_nr_async: the pass of the frame before (its entry, when it is done, what it was for)
	bool				behind = false;
	int					behindEntry = 0, behindFrame = -1, behindVw = 0, behindVh = 0;
	uint64_t			behindDone = 0;
	bool				asyncSaid = false;
} amd;

static void amd_log (const char *line)
{
	vk_log ("%s", line);
}

static bool amd_load (void)
{
	if (amd.api)
		return true;
	wchar_t dir[MAX_PATH];
	DWORD len = GetModuleFileNameW (NULL, dir, MAX_PATH);
	if (!len || len >= MAX_PATH)
		return false;
	wchar_t *slash = wcsrchr (dir, L'\\');
	if (!slash)
		return false;
	slash[1] = 0;
	std::wstring path = std::wstring (dir) + L"rtquake_amdnr.dll";
	if (GetFileAttributesW (path.c_str ()) == INVALID_FILE_ATTRIBUTES)
		return false;
	amd.dll = LoadLibraryExW (path.c_str (), NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
	ramd_getapi_fn getApi = amd.dll ? (ramd_getapi_fn)GetProcAddress (amd.dll, "RAMD_GetApi") : nullptr;
	amd.api = getApi ? getApi () : nullptr;
	if (!amd.api || amd.api->version != RAMD_API_VERSION)
	{
		vk_log ("NR: rtquake_amdnr.dll %s: DLSS 5 does not run on the matrix cores", amd.dll ? "is of another version" : "could not be loaded");
		if (amd.dll)
			FreeLibrary (amd.dll);
		amd.dll = nullptr;
		amd.api = nullptr;
		return false;
	}
	return true;
}

// Whether rt_nr can run through rtquake_amdnr.dll: the DLL and the network's weights are
// there, and (once the Vulkan backend runs) its GPU has the matrix cores and the DLL did
// not refuse it.  Asked by NR_Provider every frame, so the answers are kept.
extern "C" qboolean NR_AmdAvailable (void)
{
	if (amd.state < 0)
		return false;
	if (amd.ready < 0)
		amd.ready = amd_load () && amd.api->Ready () ? 1 : 0;
	if (!amd.ready)
		return false;
	if (vx.device && !vx.coopMatrix)
	{
		amd.state = -1;		// (this GPU has no matrix cores the DLL can use: not again)
		return false;
	}
	return true;
}

// starts the DLL on this device, once
static bool amd_start (void)
{
	if (amd.state)
		return amd.state > 0;
	amd.state = -1;
	if (!vx.coopMatrix || !amd_load ())
		return false;
	vk_log ("NR: loading the network for the matrix cores of %s (rtquake_amdnr.dll)", vx.adapterName);
	// (on the compute queue, where there is one: everything of the DLL's lives there)
	if (amd.api->Init (vx.instance, vx.gpu, vx.device, vx.compQueue ? vx.compQueue : vx.queue, vx.compQueue ? vx.compFamily : vx.queueFamily,
		vkGetInstanceProcAddr, nullptr, amd_log))
	{
		vk_log ("NR: rtquake_amdnr.dll did not start on %s: rt_nr goes to a daemon instead", vx.adapterName);
		return false;
	}
	amd.state = 1;
	amd.reset = true;
	return true;
}

static void amd_stop (void)
{
	if (amd.api && amd.state > 0)
		amd.api->Shutdown ();
	for (auto &e : amd.ring)
	{
		destroy_buffer (e.in);
		destroy_buffer (e.motion);
		destroy_buffer (e.out);
	}
	destroy_texture (amd.view[0]);
	destroy_texture (amd.view[1]);
	if (amd.frames)
		vk_log ("NR: %i frames went through rtquake_amdnr.dll", amd.frames);
	if (amd.dll)
		FreeLibrary (amd.dll);
	// (a refusal is remembered: otherwise the backends would take turns at it)
	int state = amd.state < 0 ? -1 : 0, ready = amd.ready;
	amd = AmdNr ();
	amd.state = state;
	amd.ready = ready;
}

// the settings as the DLL takes them: the daemon's profiles (as ngx_settings in the
// Direct3D 12 backend), rt_nr_intensity, rt_nr_detail (which scales the local structure)
static void amd_settings (ramd_eval_t &e)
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

// the DLL's buffers for a picture of nw x nh and the image its answer is copied into (made
// again, the GPU idle, when the size changes)
static bool amd_buffers (int nw, int nh, const char **why)
{
	if (amd.w == nw && amd.h == nh)
		return true;
	wait_gpu_idle ();
	const VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
		| VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	bool ok = true;
	for (int i=0 ; i<2 ; i++)
	{
		AmdNr::Entry &e = amd.ring[i];
		destroy_buffer (e.in);
		destroy_buffer (e.motion);
		destroy_buffer (e.out);
		e.done = 0;
		if (i && !vx.compQueue)
			continue;		// (in the frame: one)
		ok = ok && create_buffer (e.in, (VkDeviceSize)nw * nh * 4, u, MEM_DEVICE, true) && create_buffer (e.motion, (VkDeviceSize)nw * nh * 8, u, MEM_DEVICE, true)
			&& create_buffer (e.out, (VkDeviceSize)nw * nh * 4, u, MEM_DEVICE, true);
	}
	amd.behind = false;
	if (!ok)
	{
		*why = "no memory for the network's picture";
		amd.w = amd.h = 0;
		return false;
	}
	if (vx.nrOut.img && (vx.nrOut.w != (uint32_t)nw || vx.nrOut.h != (uint32_t)nh))
		destroy_texture (vx.nrOut);
	if (!vx.nrOut.img && !create_texture (vx.nrOut, nw, nh, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT))
	{
		*why = "the network's answer has no image";
		return false;
	}
	amd.w = nw;
	amd.h = nh;
	amd.reset = true;
	if (!amd.frames)
		vk_log ("NR: the 3D view goes through rtquake_amdnr.dll (%s), %ix%i%s", amd.api->Describe (), nw, nh, vx.compQueue ? ", on the compute queue" : "");
	return true;
}

// what the DLL is given for a pass on the ring's entry i
static void amd_eval (ramd_eval_t &e, int i, int nw, int nh, double now)
{
	e = {};
	e.color = amd.ring[i].in.addr;
	e.motion = amd.ring[i].motion.addr;
	e.output = amd.ring[i].out.addr;
	e.width = (unsigned)nw;
	e.height = (unsigned)nh;
	// the history goes after a pause (a menu, the console, a load) and on a new map
	e.reset = amd.reset || now - amd.last > 0.5 || amd.scene != rt_scene.map_version;
	amd_settings (e);
}

static void amd_passed (double now)
{
	amd.reset = false;
	amd.last = now;
	amd.scene = rt_scene.map_version;
	amd.frames++;
}

// In the frame's command buffer (a GPU without a compute queue): records the copy-out of the
// network's picture, the DLL's pass and the copy-in of its answer into vx.nrOut (nw x nh);
// false: no answer this frame (why says so)
static bool amd_evaluate (int nw, int nh, const char **why)
{
	if (!amd_buffers (nw, nh, why))
		return false;
	AmdNr::Entry &r = amd.ring[0];
	VkBufferImageCopy cp = {};
	cp.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	cp.imageExtent = { (uint32_t)nw, (uint32_t)nh, 1 };
	vkCmdCopyImageToBuffer (cmd (), vx.nrIn.img, VK_IMAGE_LAYOUT_GENERAL, r.in.buf, 1, &cp);
	vkCmdCopyImageToBuffer (cmd (), vx.nrMotion.img, VK_IMAGE_LAYOUT_GENERAL, r.motion.buf, 1, &cp);
	barrier_all ();
	ramd_eval_t e;
	double now = Sys_FloatTime ();
	amd_eval (e, 0, nw, nh, now);
	if (amd.api->Evaluate (cmd (), &e))
	{
		*why = "rtquake_amdnr.dll could not run the network (its log says why)";
		return false;
	}
	barrier_all ();
	transition (vx.nrOut, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
	vkCmdCopyBufferToImage (cmd (), r.out.buf, vx.nrOut.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
	transition (vx.nrOut, VK_IMAGE_LAYOUT_GENERAL);
	amd_passed (now);
	return true;
}

// The frame's commands so far go to the graphics queue (signaling gfxLine; their copies into
// the ring's entry once compLine reached `after`, the pass that used it last), the network's
// pass of e is recorded into the next of the compute command buffers and goes to the compute
// queue after them (signaling compLine), and the frame goes on in its second command buffer.
// Returns compLine's value once the pass is done; 0: it was not recorded (why says so) - the
// frame goes on all the same, unless the device went away (vx.cmdOpen is false then).
static uint64_t amd_split (uint64_t after, const ramd_eval_t &e, const char **why)
{
	FrameRes &f = vx.frames[vx.frameIndex];
	auto failed = [](VkResult r, const char *what) -> uint64_t
	{
		if (r == VK_ERROR_DEVICE_LOST)
		{
			vk_device_lost = true;
			Cvar_SetValue ("rt_mode", 1);
		}
		vk_log ("%s failed (%d)", what, (int)r);
		vx.cmdOpen = false;
		vx.frameOpen = false;
		return 0;
	};
	vkEndCommandBuffer (f.rec);
	VkSemaphoreSubmitInfo wait = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	wait.semaphore = vx.compLine;
	wait.value = after;
	wait.stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
	VkSemaphoreSubmitInfo signal = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	signal.semaphore = vx.gfxLine;
	signal.value = vx.gfxValue + 1;
	signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	VkCommandBufferSubmitInfo cb = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	cb.commandBuffer = f.rec;
	VkSubmitInfo2 si = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	si.waitSemaphoreInfoCount = after ? 1 : 0;
	si.pWaitSemaphoreInfos = &wait;
	si.commandBufferInfoCount = 1;
	si.pCommandBufferInfos = &cb;
	si.signalSemaphoreInfoCount = 1;
	si.pSignalSemaphoreInfos = &signal;
	VkResult r = vkQueueSubmit2 (vx.queue, 1, &si, VK_NULL_HANDLE);
	if (r != VK_SUCCESS)
		return failed (r, "vkQueueSubmit2 (the frame up to the network's picture)");
	vx.gfxValue++;
	VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	f.rec = f.tail;
	r = vkBeginCommandBuffer (f.tail, &bi);
	if (r != VK_SUCCESS)
		return failed (r, "vkBeginCommandBuffer");

	// the pass (its command buffer is free once the pass recorded in it four passes ago is done)
	VkState::CompCmd &c = vx.comp[vx.compNext];
	vx.compNext = (vx.compNext + 1) % 4;
	if (!wait_lines (0, c.done))
		return failed (VK_ERROR_DEVICE_LOST, "waiting for the compute queue");
	vkResetCommandPool (vx.device, c.pool, 0);
	if (vkBeginCommandBuffer (c.cmd, &bi) != VK_SUCCESS)
	{
		*why = "the network's command buffer could not be begun";
		return 0;
	}
	{
		// (after the passes before it on this queue: the DLL's own buffers)
		VkMemoryBarrier2 mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
		mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
		mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
		VkDependencyInfo di = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		di.memoryBarrierCount = 1;
		di.pMemoryBarriers = &mb;
		vkCmdPipelineBarrier2 (c.cmd, &di);
	}
	int refused = amd.api->Evaluate (c.cmd, &e);
	vkEndCommandBuffer (c.cmd);
	if (refused)
	{
		*why = "rtquake_amdnr.dll could not run the network (its log says why)";
		return 0;
	}
	VkSemaphoreSubmitInfo picture = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	picture.semaphore = vx.gfxLine;
	picture.value = vx.gfxValue;
	picture.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	VkSemaphoreSubmitInfo done = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	done.semaphore = vx.compLine;
	done.value = vx.compValue + 1;
	done.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	cb.commandBuffer = c.cmd;
	si.waitSemaphoreInfoCount = 1;
	si.pWaitSemaphoreInfos = &picture;
	si.pSignalSemaphoreInfos = &done;
	r = vkQueueSubmit2 (vx.compQueue, 1, &si, VK_NULL_HANDLE);
	if (r != VK_SUCCESS)
		return failed (r, "vkQueueSubmit2 (the network's pass)");
	vx.compValue++;
	c.done = vx.compValue;
	return vx.compValue;
}

// rt_nr_async: the two views of the frames whose passes are in the ring (viewport sized,
// float32: exactly the view the picture pass reads)
static bool amd_views (int vw, int vh)
{
	if (amd.view[0].img && amd.view[1].img && (int)amd.view[0].w == vw && (int)amd.view[0].h == vh)
		return true;
	wait_gpu_idle ();
	amd.behind = false;
	for (int i=0 ; i<2 ; i++)
	{
		destroy_texture (amd.view[i]);
		if (!create_texture (amd.view[i], vw, vh, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT))
		{
			destroy_texture (amd.view[0]);
			return false;
		}
		heap_storage (SLOT_NRVIEW0_UAV + i, amd.view[i].view);
		transition (amd.view[i], VK_IMAGE_LAYOUT_GENERAL);
	}
	return true;
}

// On the compute queue (where the DLL was started): the network's picture and its motion go
// into the ring's next entry, the frame's first part to the GPU, the pass to the compute
// queue, and in the frame's second part an answer goes on the view into the picture
// pictureUav names: this frame's (the frame waits for its pass), or with rt_nr_async (mayLag:
// not with frame generation) the frame before's on that frame's view (its pass is done or
// nearly: it ran beside this frame's tracing).  False: no answer (why says so).
static bool amd_queue_frame (const FrameConstants &base, int vw, int vh, int nw, int nh, uint32_t pictureUav, bool mayLag, const char **why)
{
	if (!amd_buffers (nw, nh, why))
		return false;
	bool lag = mayLag && rt_nr_async.value > 0 && amd_views (vw, vh);
	const int i = amd.next;
	amd.next ^= 1;
	AmdNr::Entry &r = amd.ring[i];
	VkBufferImageCopy cp = {};
	cp.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	cp.imageExtent = { (uint32_t)nw, (uint32_t)nh, 1 };
	vkCmdCopyImageToBuffer (cmd (), vx.nrIn.img, VK_IMAGE_LAYOUT_GENERAL, r.in.buf, 1, &cp);
	vkCmdCopyImageToBuffer (cmd (), vx.nrMotion.img, VK_IMAGE_LAYOUT_GENERAL, r.motion.buf, 1, &cp);
	if (lag)
	{
		// the view as this frame displays it, for its answer a frame later
		FrameConstants c = base;
		c.pic = { (uint)vw, (uint)vh, 0, (uint)(SLOT_NRVIEW0_UAV + i) };
		c.pic2 = { 0, 0, 0, 0 };
		lag = bind_constants (c);
		if (lag)
			dispatch (vx.picturePso, nullptr, vw, vh);
	}
	barrier_all ();

	ramd_eval_t e;
	double now = Sys_FloatTime ();
	amd_eval (e, i, nw, nh, now);
	uint64_t done = amd_split (r.done, e, why);
	if (!done)
	{
		amd.behind = false;
		return false;
	}
	r.done = done;
	vx.frames[vx.frameIndex].nrDone = done;
	amd_passed (now);
	if (lag && !amd.asyncSaid)
	{
		vk_log ("NR: the network of a frame runs on the compute queue beside the next frame's tracing; the 3D view is shown a frame later (rt_nr_async 0: in its frame)");
		amd.asyncSaid = true;
	}

	// whose answer: the frame before's when its pass was for the same view (the first frame
	// of a run, a new size: this frame's)
	const bool before = lag && amd.behind && amd.behindFrame == vx.frameCounter - 1 && amd.behindVw == vw && amd.behindVh == vh;
	const int k = before ? amd.behindEntry : i;
	vx.tailWait = before ? amd.behindDone : done;
	amd.behind = lag;
	amd.behindEntry = i;
	amd.behindDone = done;
	amd.behindFrame = vx.frameCounter;
	amd.behindVw = vw;
	amd.behindVh = vh;

	// the answer (and for the frame before, the picture it was given) into the images the
	// picture pass reads, then the answer on the view
	transition (vx.nrOut, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
	vkCmdCopyBufferToImage (cmd (), amd.ring[k].out.buf, vx.nrOut.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
	transition (vx.nrOut, VK_IMAGE_LAYOUT_GENERAL);
	if (before)
		vkCmdCopyBufferToImage (cmd (), amd.ring[k].in.buf, vx.nrIn.img, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
	ensure_heap_sampled (vx.nrOut, SLOT_NR_OUT);
	barrier_all ();
	FrameConstants c2 = base;
	c2.pic = { (uint)vw, (uint)vh, before ? 2u : 1u, pictureUav };
	c2.pic2 = { SLOT_NR_IN, SLOT_NR_OUT, 0, before ? (uint)(SLOT_NRVIEW0_UAV + k) : 0u };
	if (!bind_constants (c2))
		return false;
	dispatch (vx.picturePso, nullptr, vw, vh);
	barrier_all ();
	return true;
}

// Records the network's picture, hands the frame's commands to the GPU, waits, sends
// the picture to the daemon and opens the frame's second command buffer, in which the
// view with the network's change is made into vx.nrPic.  False: the view is shown as
// rendered (the command buffer is open either way, unless the device went away).
// Through rtquake_amdnr.dll the network runs on the compute queue instead (mayLag: its
// answer may be the frame before's, rt_nr_async), or in the frame's own command buffer.
static bool nr_frame (const FrameConstants &base, int vw, int vh, uint32_t pictureUav, bool mayLag)
{
	bool viaAmd = NR_Provider () == NR_PROVIDER_AMD && amd_start ();
	if (!viaAmd)
	{
		NR_Frame ();
		NR_WaitForDaemon ();
	}
	float s = rt_nr_scale.value;
	s = s < 0.25f ? 0.25f : (s > 1.0f ? 1.0f : s);
	int nw = s >= 0.999f ? vw : ((int)(vw * s + 4) & ~7), nh = s >= 0.999f ? vh : ((int)(vh * s + 4) & ~7);
	if (nw < 32) nw = 32; if (nh < 32) nh = 32;
	if (nw > vw) nw = vw; if (nh > vh) nh = vh;
	if (!ensure_nr_targets (nw, nh, vw, vh, !viaAmd))
		return false;

	// the picture the network is given, and its motion
	FrameConstants c = base;
	c.pic = { (uint)nw, (uint)nh, 0, SLOT_NR_IN_UAV };
	c.pic2 = { 0, 0, SLOT_NR_MOTION_UAV, 0 };
	if (!bind_constants (c))
		return false;
	dispatch (vx.picturePso, nullptr, nw, nh);
	barrier_all ();
	if (viaAmd)
	{
		const char *why = "the picture for the network could not be made";
		bool got;
		if (vx.compQueue)
		{
			got = amd_queue_frame (base, vw, vh, nw, nh, pictureUav, mayLag, &why);
			if (!vx.cmdOpen)
				return false;		// (the device went away)
		}
		else if ((got = amd_evaluate (nw, nh, &why)))
		{
			ensure_heap_sampled (vx.nrOut, SLOT_NR_OUT);
			barrier_all ();
			FrameConstants c2 = base;
			c2.pic = { (uint)vw, (uint)vh, 1, pictureUav };
			c2.pic2 = { SLOT_NR_IN, SLOT_NR_OUT, 0, 0 };
			got = bind_constants (c2);
			if (got)
			{
				dispatch (vx.picturePso, nullptr, vw, vh);
				barrier_all ();
			}
		}
		if (got)
		{
			vx.nrAnswering = true;		// (counted in amd.frames: vx.nrFrames are the daemon's)
			vx.nrSaid = false;
			rt_scene.stats.nr_ms = amd.api->GpuMs ();
		}
		else
		{
			if (!vx.nrSaid)
				vk_log ("NR: %s: the view is shown as rendered", why);
			vx.nrSaid = true;
			vx.nrAnswering = false;
			vx.nrRetryAt = Sys_FloatTime () + 2.0;
			rt_scene.stats.nr_ms = 0;
		}
		return got;
	}
	VkBufferImageCopy cp = {};
	cp.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	cp.imageExtent = { (uint32_t)nw, (uint32_t)nh, 1 };
	vkCmdCopyImageToBuffer (cmd (), vx.nrIn.img, VK_IMAGE_LAYOUT_GENERAL, vx.nrReadback.buf, 1, &cp);
	cp.bufferOffset = (VkDeviceSize)nw * nh * 4;
	vkCmdCopyImageToBuffer (cmd (), vx.nrMotion.img, VK_IMAGE_LAYOUT_GENERAL, vx.nrReadback.buf, 1, &cp);
	timestamp (3);
	vx.frames[vx.frameIndex].timed = true;
	bool keepOpen = vx.frameOpen;
	if (!submit_frame (false, 0) || !wait_gpu_idle ())
		return false;

	// to the daemon and back; the time reported is the daemon's alone (the pipe both ways
	// and the network), not the wait before it for this frame's own work on the GPU
	const char *why = "the frame could not be handed over";
	const byte *map = (const byte *)vx.nrReadback.mem.map;
	double t0 = Sys_FloatTime ();
	bool got = NR_Exchange (map, nw * 4, nw, nh, (const float *)(map + (size_t)nw * nh * 4), nw * 8, vx.nrAnswer.data (), &why, nullptr);
	double ms = (Sys_FloatTime () - t0) * 1000.0;
	if (!begin_frame ())
		return false;
	vx.frameOpen = keepOpen;		// (the frame goes on in its second command buffer)
	if (got)
	{
		got = upload_texture (vx.nrOut, vx.nrAnswer.data (), nw, nh, 4, VK_FORMAT_R8G8B8A8_UNORM);
		if (got)
		{
			ensure_heap_sampled (vx.nrOut, SLOT_NR_OUT);
			barrier_all ();
			FrameConstants c2 = base;
			c2.pic = { (uint)vw, (uint)vh, 1, pictureUav };
			c2.pic2 = { SLOT_NR_IN, SLOT_NR_OUT, 0, 0 };
			got = bind_constants (c2);
			if (got)
			{
				dispatch (vx.picturePso, nullptr, vw, vh);
				barrier_all ();
			}
		}
		else
			why = "the picture that came back could not be uploaded";
	}
	if (got)
	{
		vx.nrFrames++;
		if (!vx.nrAnswering)
			vk_log ("NR: the 3D view goes through the daemon on %s, %ix%i of a %ix%i view", NR_PipeName (), nw, nh, vw, vh);
		vx.nrAnswering = true;
		vx.nrSaid = false;
		rt_scene.stats.nr_ms = ms;
	}
	else
	{
		if (!vx.nrSaid)
			vk_log ("NR: %s (%s): the view is shown as rendered, the daemon is tried again", why, NR_PipeName ());
		vx.nrSaid = true;
		vx.nrAnswering = false;
		// a daemon this game has just started loads its network: look again soon
		vx.nrRetryAt = Sys_FloatTime () + (NR_ChildRunning () && NR_ChildAge () < 20.0 ? 0.25 : 2.0);
		rt_scene.stats.nr_ms = 0;
	}
	return got;
}

// records a composite into a window sized image (the composite's constants are its own)
static bool record_composite (FrameConstants c, VTex &target, uint32_t targetSlot)
{
	transition (vx.overlay, VK_IMAGE_LAYOUT_GENERAL);
	transition (target, VK_IMAGE_LAYOUT_GENERAL);
	c.heap8.x = targetSlot;
	if (!bind_constants (c))
		return false;
	dispatch (vx.compositePso, nullptr, vx.width, vx.height);
	barrier_all ();
	return true;
}

// ---------------------------------------------------------------------------
// frame generation (rt_fg)
//
// The pictures are the Direct3D 12 backend's (RTQUAKE.md, "Frame generation";
// fg.hlsl): every frame keeps its picture (the 3D view as it is displayed) and its
// geometry, and a picture between two frames is put together from both frames'
// and composited under the 2D layer like any other picture.
//
// The presentation is this backend's own.  While frames are generated the swap
// chain is in FIFO mode, where every present is on the screen for one refresh
// period at least: a generated frame that is to stay n periods is presented n
// times, each time into a swap chain image of its own, all of a frame's images in
// one submission, in their order.  The display does the timing.  A frame waits
// for swap chain images where the images of the frame before it have not been
// taken yet; that wait is the display's, not the renderer's, and is taken off the
// frame time that decides how many generated frames a frame gets.
// ---------------------------------------------------------------------------
static bool fg_ensure (int vw, int vh, int gw, int gh, int finals)
{
	if (fg.failed || !vx.fgPso)
		return false;
	if (fg.pic[0].img && fg.vw == vw && fg.vh == vh && fg.gw == gw && fg.gh == gh && fg.numFinal >= finals)
		return true;
	wait_gpu_idle ();		// nothing in flight reads the old images or their descriptors
	const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
	auto image = [&](VTex &t, VkFormat fmt, int w, int h, uint32_t srvSlot, uint32_t uavSlot) -> bool
	{
		destroy_texture (t);
		if (!create_texture (t, w, h, fmt, usage))
			return false;
		heap_storage (uavSlot, t.view);
		if (srvSlot)
			heap_sampled (srvSlot, t.view, VK_IMAGE_LAYOUT_GENERAL);
		transition (t, VK_IMAGE_LAYOUT_GENERAL);
		return true;
	};
	bool ok = true;
	for (int i=0 ; i<2 && ok ; i++)
		ok = image (fg.pic[i], VK_FORMAT_R8G8B8A8_UNORM, vw, vh, SLOT_FG_PIC0 + i, SLOT_FG_PIC0_UAV + i)
			&& image (fg.geo[i], VK_FORMAT_R32G32_SFLOAT, gw, gh, SLOT_FG_GEO0 + i, SLOT_FG_GEO0_UAV + i);
	ok = ok && image (fg.mid, VK_FORMAT_R8G8B8A8_UNORM, vw, vh, SLOT_FG_MID, SLOT_FG_MID_UAV);
	for (int i=0 ; i<FG_MAX_GENERATED ; i++)
	{
		if (i < finals)
			ok = ok && image (fg.final[i], VK_FORMAT_R8G8B8A8_UNORM, vx.width, vx.height, 0, SLOT_FG_FINAL + i);
		else
			destroy_texture (fg.final[i]);
	}
	fg.numFinal = ok ? finals : 0;
	if (!ok)
	{
		vk_log ("frame generation: its images could not be created, rt_fg is off");
		fg.failed = true;
		return false;
	}
	fg.vw = vw; fg.vh = vh; fg.gw = gw; fg.gh = gh;
	fg.havePrev = false;
	return true;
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

// How every entity moved between the previous frame and this one (GpuFgMotion by object
// id), uploaded into the open command buffer; remembers this frame's transforms for the
// next.  Returns the number of table entries, 0 when nothing is known to move but the camera.
static uint32_t fg_motion_table (bool wanted)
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
	if (!upload_buffer (fg.motion, table.data (), table.size () * sizeof(GpuFgMotion)))
		return 0;
	ensure_heap_buffer (fg.motion, SLOT_FG_MOTION);
	barrier_all ();
	return (uint32_t)table.size ();
}

// an image to put on the screen for `stay` refresh periods (frame generation)
namespace {
struct ShowItem
{
	VTex	*image;
	int		stay;
	char	kind;		// for the present probe: G a generated frame, R a frame after generated ones, P any other
};
}

// Acquires a swap chain image for every present of the list (an image that stays n
// periods is presented n times), blits the images into them and the screenshot's into
// the readback buffer in the frame's command buffer, submits it and presents them in
// their order.  The submission waits for the images where the copies are made: the
// frame's earlier work does not wait for the display.
static void present_images (const ShowItem *items, int count, VTex *shot)
{
	uint32_t	idx[8];
	VkSemaphore	sems[8];
	VTex		*src[8];
	char		kinds[8];
	int			n = 0;
	int			most = (int)vx.swapImages.size () - (int)vx.swapMinImages + 1;
	if (most > 8) most = 8;
	if (most < 1) most = 1;
	double w0 = Sys_FloatTime ();
	for (int i=0 ; i<count && n<most ; i++)
		for (int r=0 ; r<items[i].stay && n<most ; r++)
		{
			VkSemaphore s = vx.acquireMany[vx.frameIndex][n];
			uint32_t image = 0;
			VkResult res = acquire_image (s, &image);
			if (res == VK_ERROR_OUT_OF_DATE_KHR || res == VK_SUBOPTIMAL_KHR)
				vx.swapStale = true;
			if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR)
			{
				i = count;		// (no more images: what was acquired is presented)
				break;
			}
			idx[n] = image;
			sems[n] = s;
			src[n] = items[i].image;
			kinds[n] = items[i].kind;
			n++;
		}
	fg.lastWait = Sys_FloatTime () - w0;
	if (probe.thread)
	{
		probe.waited += fg.lastWait;
		probe.waits++;
		if (fg.lastWait > probe.waitedMax)
			probe.waitedMax = fg.lastWait;
	}

	for (int k=0 ; k<n ; k++)
		transition (*src[k], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
	bool same = vx.swapW == (uint32_t)vx.width && vx.swapH == (uint32_t)vx.height;
	for (int k=0 ; k<n ; k++)
	{
		transition_image (vx.swapImages[idx[k]], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
		VkImageBlit b = {};
		b.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		b.dstSubresource = b.srcSubresource;
		b.srcOffsets[1] = { vx.width, vx.height, 1 };
		b.dstOffsets[1] = { (int32_t)vx.swapW, (int32_t)vx.swapH, 1 };
		// (a window larger than the image, the fullscreen window of a smaller mode: stretched)
		vkCmdBlitImage (cmd (), src[k]->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vx.swapImages[idx[k]], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b,
			same ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
		transition_image (vx.swapImages[idx[k]], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
	}
	// (a screenshot reads the image back when it is taken, DXR_ReadbackPresent: copied into
	// the readback buffer with every frame it was 33 MB a frame at 3840x2160 over the bus)
	vx.shot = shot;
	for (int k=0 ; k<n ; k++)
		transition (*src[k], VK_IMAGE_LAYOUT_GENERAL);
	vx.frames[vx.frameIndex].timed = true;
	if (!submit_frame (n, idx, sems))
		return;
	for (int k=0 ; k<n ; k++)
	{
		// (an image that stays n periods is presented n times: the probe asks about its first)
		VkResult r = present_image (idx[k], k > 0 && src[k] == src[k-1] ? 'S' : kinds[k]);
		if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR)
			vx.swapStale = true;
		else if (r == VK_ERROR_DEVICE_LOST)
		{
			vk_device_lost = true;
			Cvar_SetValue ("rt_mode", 1);
			break;
		}
		vk_images_presented++;
	}
}

extern "C" void DXR_Present (void)
{
	if (!vx.inited || vk_device_lost || vk_busy)
		return;
	BusyScope busy;
	// the present probe is switched while the game runs (rt_fg_probe, the Video menu): what
	// it saw is said when it goes off
	if ((rt_fg_probe.value > 0) != probe.on)
	{
		if (probe.on)
			probe_stop ();
		else
			probe_start ();
	}
	bool view3d = vx.frameOpen;
	bool cpuView = !view3d && vx.cpuFrame && vid_rt_active && vid_rt_image && rt_scene.cam.vw > 0;
	bool softView = !view3d && vx.softFrame;
	vx.cpuFrame = vx.softFrame = false;
	double now = Sys_FloatTime ();
	const double refresh = vx.refresh;

	// --- frame generation (rt_fg): do generated pictures go before this frame? ---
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
	if (view3d && rt_fg.value > 0 && vx.haveConstants)
	{
		double dt = now - fg.lastFrame;
		fg.lastFrame = now;
		if (dt > 0.002 && dt < 0.5)
		{
			// (the renderer's own time: without what the frame waited for the display)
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
		// rt_fg_debug 8: a picture between any two frames, however fast they come
		const bool always = ((int)rt_fg_debug.value & 8) != 0;
		if (always && fgGap < refresh)
			fgGap = refresh;
		// two refresh periods between frames leave room for a picture; some slack once it runs
		fg.active = always || fg.interval >= refresh * (fg.active ? 1.9 : 2.1);
		// (said once in the console when frames come too fast for a generated one between them
		// for two seconds: that rt_fg is on and nothing is generated is not a fault)
		if (!fg.active && fg.interval > 0)
		{
			if (!fg.idleSince)
				fg.idleSince = now;
			else if (!fg.idleSaid && now - fg.idleSince > 2.0)
			{
				vk_log ("frame generation: idle while frames come faster than %.0f a second (%.0f now): a generated frame needs two refresh periods of this %.0f Hz display between two frames",
					1.0 / (2.1 * refresh), 1.0 / fg.interval, 1.0 / refresh);
				fg.idleSaid = true;
			}
		}
		else
			fg.idleSince = 0;
		// as many generated frames as rt_fg allows and the frame time has refresh periods for
		int most = (int)rt_fg.value;
		most = most < 1 ? 1 : (most > FG_MAX_GENERATED ? FG_MAX_GENERATED : most);
		{
			// (a frame keeps the images the one before it had while it is within a seventh of a
			// refresh period of having room for them: their number does not go up and down with the noise)
			const double room = fgGap * 2.0 / refresh;
			int fit = always ? most + 1 : (int)(room + 0.05);
			if (!always && fg.lastImages > fit && (int)(room + 0.15) >= fg.lastImages)
				fit = fg.lastImages;
			fgImages = fit < 2 ? 2 : (fit > most + 1 ? most + 1 : fit);
			if (always && fgGap * 2.0 < fgImages * refresh)
				fgGap = fgImages * refresh * 0.5;
		}
		frw = (int)vx.fc.res.x; frh = (int)vx.fc.res.y;
		fvw = (int)vx.fc.res2.x; fvh = (int)vx.fc.res2.y;
		// (a lean frame has no G-buffer for generated pictures: frame generation that was idle
		// starts with the next frame, which render_frame does not make lean any more)
		fgOn = fg.active && vx.fc.view.x != GVIEW_LIT && fvw >= 32 && fvh >= 32 && frw >= 32 && frh >= 32
			&& (int)vx.fc.res.z + fvw <= vx.width && (int)vx.fc.res.w + fvh <= vx.height
			&& fg_ensure (fvw, fvh, frw, frh, most);
	}
	else
	{
		fg.active = false;
		fg.interval = 0;
		fg.lastFrame = 0;
	}
	if (!fgOn)
		fg.havePrev = false;		// the next generated picture starts from a new frame

	if (!view3d)
	{
		// No 3D view of the backend's in this update.  The software rasterizer's own image
		// and the CPU tracer's are frames like any other; the rest (full screen console,
		// loading) comes in bursts: at most one of those per refresh period.
		if (!cpuView && !softView && now - vx.lastPresent < refresh)
		{
			vx.numOverlaySkipped++;
			return;
		}
		if (!begin_frame ())
			return;
		timestamp (0);
		timestamp (1);
		timestamp (2);
		fill_constants (vx.fc, 32, 32);
		vx.fc.res = { 32, 32, 0, 0 };
		vx.fc.res2 = { 0, 0, (uint)vid.width, (uint)vid.height };	// empty viewport: every pixel comes from the 2D layer
		vx.fc.view = { GVIEW_NONE, 1, 32, 32 };
		vx.fc.warp = { 0, 0, 0, 0 };
		vx.fc.blend_scale = { 1, 1, 1, 0 };
		vx.fc.blend_add = { 0, 0, 0, 0 };
		vx.haveConstants = false;
	}

	// with frame generation, and half a second after it, the swap chain keeps the display's pace
	if (!ensure_swapchain (fgOn || now < fg.syncUntil))
	{
		// (a minimized window: nothing can be presented; the frame is thrown away)
		discard_frame ();
		return;
	}
	if (!upload_overlay () || !upload_curpal () || !ensure_palette ())
	{
		if (view3d)
			abort_frame ("2D layer upload");
		else
			discard_frame ();
		return;
	}
	barrier_all ();

	FrameConstants base = vx.fc;
	bool gen = false;						// generated frames go before this one
	VTex *shot = &vx.finalTex;				// what a screenshot takes
	const bool twice = ((int)rt_fg_debug.value & 16) != 0;
	if (cpuView)
	{
		// --- the CPU tracer's image: a finished picture of the viewport ---
		const rt_camera_t *cam = &rt_scene.cam;
		int cx = cam->vx, cy = cam->vy, cw = cam->vw, ch = cam->vh;
		bool ok = cx >= 0 && cy >= 0 && cx + cw <= (int)vid.width && cy + ch <= (int)vid.height;
		if (ok)
		{
			std::vector<unsigned> pic ((size_t)cw * ch);
			for (int y=0 ; y<ch ; y++)
				memcpy (&pic[(size_t)y * cw], vid_rt_image + (size_t)(cy + y) * vid.width + cx, (size_t)cw * 4);
			// 0x00RRGGBB a word: B8G8R8A8 in memory
			ok = upload_texture (vx.viewPic, pic.data (), cw, ch, 4, VK_FORMAT_B8G8R8A8_UNORM);
			if (ok)
				ensure_heap_sampled (vx.viewPic, SLOT_VIEWPIC);
		}
		barrier_all ();
		FrameConstants c = base;
		c.res = { (uint)cw, (uint)ch, (uint)cx, (uint)cy };
		c.res2 = { (uint)cw, (uint)ch, (uint)vid.width, (uint)vid.height };
		c.nr = { ok ? 2u : 0u, SLOT_VIEWPIC, 0, 0 };
		c.comp = { 1, SLOT_CURPAL, 0, 0 };
		if (!ok)
		{
			c.res2.x = c.res2.y = 0;		// (the 2D layer alone)
			c.view.x = GVIEW_NONE;
		}
		record_composite (c, vx.finalTex, SLOT_FINAL);
	}
	else if (!view3d)
	{
		// --- the 2D layer alone (the software rasterizer's own image is its 3D view), with the
		// palette as the engine shifted it ---
		FrameConstants c = base;
		c.comp = { 1, SLOT_CURPAL, 0, 0 };
		record_composite (c, vx.finalTex, SLOT_FINAL);
	}
	else
	{
		const int vw = (int)base.res2.x, vh = (int)base.res2.y;

		// --- neural rendering (rt_nr): the 3D view through the daemon; with frame
		// generation the view with the network's change is this frame's picture ---
		bool nrPicture = false;
		if (rt_nr.value <= 0)
		{
			vx.nrRetryAt = 0;		// switching rt_nr off and on tries the daemon at once
			vx.nrSaid = false;
			vx.nrAnswering = false;
			rt_scene.stats.nr_ms = 0;
		}
		else if (now >= vx.nrRetryAt && vw >= 32 && vh >= 32 && base.view.x != GVIEW_LIT)
		{
			nrPicture = nr_frame (base, vw, vh, fgOn ? (uint32_t)(SLOT_FG_PIC0_UAV + fg.cur) : (uint32_t)SLOT_NRPIC_UAV, !fgOn);
			if (!vx.cmdOpen)
				return;		// (the device went away)
		}

		if (fgOn)
		{
			const int cur = fg.cur, prev = cur ^ 1;
			// the frame's picture: the view with the network's change, or the view as it is displayed
			if (!nrPicture)
			{
				FrameConstants c = base;
				c.pic = { (uint)vw, (uint)vh, 0, (uint)(SLOT_FG_PIC0_UAV + cur) };
				c.pic2 = { 0, 0, 0, 0 };
				if (bind_constants (c))
				{
					dispatch (vx.picturePso, nullptr, vw, vh);
					barrier_all ();
				}
			}
			// a picture between two frames needs both: the frame before this one, and no cut
			// between them (a teleporter, a turn too wide to have anything in common)
			{
				float ox = base.cam_org.x - base.prev_org.x, oy = base.cam_org.y - base.prev_org.y, oz = base.cam_org.z - base.prev_org.z;
				float turn = base.cam_forward.x * base.prev_forward.x + base.cam_forward.y * base.prev_forward.y + base.cam_forward.z * base.prev_forward.z;
				bool cut = ox * ox + oy * oy + oz * oz > 300.0f * 300.0f || turn < 0.3f;
				// (and each of the images has to get a refresh period of the display)
				gen = fg.havePrev && fg.prevFrame == rt_scene.framecount - 1 && !cut && fgGap >= refresh * 0.95 && !twice;
			}
			if (rt_fg_dlss.value > 0 && !fg.dlssSaid)
			{
				vk_log ("rt_fg_dlss: the DLSS frame generation network has no runtime on this machine; the game's own generator makes the pictures");
				fg.dlssSaid = true;
			}

			// the frame's geometry, and how the entities moved since the previous frame
			uint32_t entries = vx.rasterFrame ? 0 : fg_motion_table (gen);
			{
				FrameConstants c = base;
				c.fg = { (uint)(SLOT_FG_GEO0_UAV + cur), 0, 0, 0 };
				uint32_t k[4] = { 0, vx.rasterFrame ? 1u : 0u, 0, 0 };
				if (bind_constants (c))
				{
					dispatch (vx.fgPso, k, frw, frh);
					barrier_all ();
				}
			}
			for (int i=1 ; i<fgImages && gen ; i++)
			{
				// a generated picture: the view at t between the previous frame (0) and this one (1)
				const float t = (float)i / (float)fgImages;
				FrameConstants c = base;
				c.fg = { (uint)(SLOT_FG_GEO0 + cur), (uint)(SLOT_FG_GEO0 + prev), (uint)(SLOT_FG_PIC0 + cur), (uint)(SLOT_FG_PIC0 + prev) };
				c.fg2 = { SLOT_FG_MID_UAV, SLOT_FG_MOTION, entries, ((int)rt_fg_debug.value & 2) ? 1u : 0u };
				c.fg3 = { t, 0, 0, 0 };
				uint32_t k[4] = { 1, 0, 0, 0 };
				if (bind_constants (c))
				{
					dispatch (vx.fgPso, k, fvw, fvh);
					barrier_all ();
				}
				// the generated frame: that picture under the 2D layer, the underwater warp and
				// the palette shift as far between the two frames' as the picture is
				// (rt_fg_debug 4: with a mark that says which generated frame of the frame it is)
				FrameConstants cg = base;
				cg.nr = { 2, SLOT_FG_MID, ((int)rt_fg_debug.value & 4) ? (uint)i : 0u, 0 };
				if (base.warp.x > 0 && fg.prevWarp.x > 0)
					cg.warp.z = fg.prevWarp.z + t * (base.warp.z - fg.prevWarp.z);
				cg.blend_scale = { fg.prevBlendScale.x + t * (base.blend_scale.x - fg.prevBlendScale.x), fg.prevBlendScale.y + t * (base.blend_scale.y - fg.prevBlendScale.y), fg.prevBlendScale.z + t * (base.blend_scale.z - fg.prevBlendScale.z), 0 };
				cg.blend_add = { fg.prevBlendAdd.x + t * (base.blend_add.x - fg.prevBlendAdd.x), fg.prevBlendAdd.y + t * (base.blend_add.y - fg.prevBlendAdd.y), fg.prevBlendAdd.z + t * (base.blend_add.z - fg.prevBlendAdd.z), 0 };
				record_composite (cg, fg.final[i - 1], SLOT_FG_FINAL + i - 1);
			}
			// the frame's own image: its picture under the 2D layer
			FrameConstants cr = base;
			cr.nr = { 2, (uint)(SLOT_FG_PIC0 + cur), 0, 0 };
			record_composite (cr, vx.finalTex, SLOT_FINAL);
			// the screenshot takes the frame's own image, with rt_fg_debug 1 a generated one
			// (the first; + 32: the second, + 64: the third)
			if (gen && ((int)rt_fg_debug.value & 1))
			{
				int shotIndex = ((int)rt_fg_debug.value >> 5) & 3;
				if (shotIndex > fgImages - 2)
					shotIndex = fgImages - 2;
				shot = &fg.final[shotIndex];
			}
			fg.prevWarp = base.warp;
			fg.prevBlendScale = base.blend_scale;
			fg.prevBlendAdd = base.blend_add;
			fg.prevFrame = rt_scene.framecount;
			fg.havePrev = true;
			fg.cur = prev;
		}
		else if (vx.fusedFrame && !nrPicture)
		{
			// the rasterizer's lean frame: shaded here, its flames added, composited (finalPso)
			FrameConstants c = base;
			c.heap8.x = SLOT_FINAL;
			transition (vx.overlay, VK_IMAGE_LAYOUT_GENERAL);
			transition (vx.finalTex, VK_IMAGE_LAYOUT_GENERAL);
			if (bind_constants (c))
			{
				vkCmdBindPipeline (cmd (), VK_PIPELINE_BIND_POINT_COMPUTE, vx.finalPso);
				vkCmdPushConstants (cmd (), vx.layout, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, vx.fusedArgs);
				vkCmdDispatch (cmd (), (uint32_t)(vx.width + 7) / 8, (uint32_t)(vx.height + 7) / 8, 1);
				barrier_all ();
			}
		}
		else
		{
			FrameConstants c = base;
			if (nrPicture)
				c.nr = { 2, SLOT_NRPIC, 0, 0 };		// the picture with the network's change is the 3D view
			record_composite (c, vx.finalTex, SLOT_FINAL);
		}
	}
	timestamp (3);

	// --- presentation ---
	ShowItem items[FG_MAX_GENERATED + 2];
	int nitems = 0;
	if (fgOn)
	{
		if (gen)
		{
			// every generated frame stays its share of the frame time, in refresh periods of
			// the display, then the frame's own image comes on
			const double periods = fgGap * 2.0 / refresh;
			int before = 0;
			for (int i=1 ; i<fgImages ; i++)
			{
				int stay = (int)(i * periods / fgImages + 0.5) - before;
				stay = stay < 1 ? 1 : (stay > 4 ? 4 : stay);
				before += stay;
				items[nitems++] = { &fg.final[i - 1], stay, 'G' };
			}
			items[nitems++] = { &vx.finalTex, 1, 'R' };
			fg.generated++;
			fg.images += fgImages - 1;
			fg.lastImages = fgImages;
		}
		else
		{
			// no picture to put before this frame (the first one, a cut): the frame alone
			items[nitems++] = { &vx.finalTex, 1, 'P' };
			if (twice && fgGap >= refresh)
			{
				// (rt_fg_debug 16) ... in two halves
				int stay = (int)(fgGap / refresh + 0.5);
				items[0].stay = stay < 1 ? 1 : (stay > 4 ? 4 : stay);
				items[nitems++] = { &vx.finalTex, 1, 'P' };
			}
			fg.plain++;
			fg.lastImages = 1;
		}
		// what is presented outside this path in the next half second keeps the display's pace
		fg.syncUntil = Sys_FloatTime () + 0.5;
	}
	else
		items[nitems++] = { &vx.finalTex, 1, 'P' };
	present_images (items, nitems, shot);
	if (view3d || cpuView || softView) vx.numPresented++;
	else vx.numOverlayOnly++;
	vx.lastPresent = Sys_FloatTime ();

	if (view3d)
	{
		if (vx.rasterFrame || vx.drawnFrame)
			vx.historyValid = false;	// nothing was traced: the denoiser's history is stale once the tracer comes back
		else
		{
			vx.histIndex ^= 1;
			vx.historyValid = true;
		}
		vx.failedFrames = 0;
	}
	vx.rasterFrame = vx.drawnFrame = vx.fusedFrame = false;
}

// The image presented last, read back (rt_screenshot, rt_autoshot): it is copied into the
// readback buffer now, in a command buffer of its own.  The final image keeps it until the
// next frame is composited.
extern "C" qboolean DXR_ReadbackPresent (unsigned *dst)
{
	if (!vx.inited || !vx.readback.buf)
		return false;
	if (vx.frameOpen)
		DXR_Present ();
	VTex *shot = vx.shot;
	if (!shot || !shot->img || vk_device_lost || vx.cmdOpen || !begin_frame ())
		return false;
	VkImageLayout was = shot->layout;
	transition (*shot, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
	{
		VkBufferImageCopy c = {};
		c.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		c.imageExtent = { (uint32_t)vx.width, (uint32_t)vx.height, 1 };
		vkCmdCopyImageToBuffer (cmd (), shot->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vx.readback.buf, 1, &c);
	}
	transition (*shot, was);
	if (!submit_frame ())
		return false;
	wait_gpu_idle ();
	const unsigned *src = (const unsigned *)vx.readback.mem.map;
	for (int i=0 ; i<vx.width * vx.height ; i++)
	{
		unsigned c = src[i];		// R8G8B8A8 -> 0x00RRGGBB
		dst[i] = 0xff000000u | ((c & 0xff) << 16) | (c & 0xff00) | ((c >> 16) & 0xff);
	}
	return true;
}
