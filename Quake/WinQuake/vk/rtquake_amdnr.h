/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rtquake_amdnr.h -- neural rendering (rt_nr) on AMD Radeon cards: the C interface of
// rtquake_amdnr.dll, an optional library that records the network's pass into the Vulkan
// backend's own command buffer (compute shaders on the matrix cores of RDNA 3 and later,
// Vulkan cooperative matrices).  The library itself is not part of this repository; this
// is what the game expects of it.
//
// The game loads the DLL with LoadLibrary and takes the functions below with GetProcAddress
// (RAMD_GetApi), so rtquake.exe runs unchanged where it is not.

#ifndef RTQUAKE_AMDNR_H
#define RTQUAKE_AMDNR_H

#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RAMD_API_VERSION	1

// what the network is given each frame: buffers of the caller's device, by address
typedef struct ramd_eval_s
{
	VkDeviceAddress	color;		// width x height R8G8B8A8 (one uint a pixel, rows packed)
	VkDeviceAddress	motion;		// width x height float32 pairs: where the point was in the previous frame minus
								// where it is now, in pixels; NaN where it was not in view; or 0 (no motion)
	VkDeviceAddress	output;		// width x height R8G8B8A8: the picture with the network's change
	unsigned	width, height;
	int			reset;			// 1: the history is thrown away (a cut, a new map)
	float		intensity;		// 0-2, 1 = the network's own strength
	float		localTone;		// 0-2
	float		localStructure;	// 0-2
	float		skinStructure;	// -1-2, read with the automatic mask only
	int			style;			// 0 default, 1 natural, 2 cinematic
	int			autoMask;		// 1: the network finds skin by itself (skinStructure acts)
} ramd_eval_t;

// log lines of the DLL go to this function of the game's (may be NULL)
typedef void (*ramd_log_fn) (const char *line);

typedef struct ramd_api_s
{
	int			version;		// RAMD_API_VERSION

	// Starts on the caller's device and reads the weights (a logical safetensors file; NULL:
	// looked for next to the DLL and in ..\DLSS5 beside the game), uploading them through
	// `queue`.  The device needs VK_KHR_cooperative_matrix (16x16x16 half, float32
	// accumulators, subgroup scope) and Vulkan 1.3 with buffer device addresses, 16-bit
	// storage, float16 and int64 arithmetic, subgroup size control and the memory model on.
	// 0 = running; otherwise the log said why.
	int			(*Init) (VkInstance instance, VkPhysicalDevice physical, VkDevice device, VkQueue queue, uint32_t queueFamily,
					PFN_vkGetInstanceProcAddr gipa, const wchar_t *weights, ramd_log_fn log);

	// Records one picture's pass into cmd (compute dispatches; the DLL binds pipelines and
	// push constants of its own: the caller binds its own again afterwards).  The writes of
	// color and motion before it must be made visible to compute shaders by the caller, and
	// the output's to whatever reads it after.  The first call for a size allocates the
	// activations (which waits for the queue).  0 = recorded.
	int			(*Evaluate) (VkCommandBuffer cmd, const ramd_eval_t *e);

	// the GPU time of the last pass whose timestamps have come back, in ms (0: none yet)
	float		(*GpuMs) (void);

	// Releases the memory of the size in use (the GPU must be done with it), and everything
	// with Shutdown.
	void		(*Release) (void);
	void		(*Shutdown) (void);

	// what runs, e.g. "preset A (71 blocks), AMD Radeon(TM) 8060S Graphics" ("" before Init)
	const char *(*Describe) (void);

	// 1 when the weights are there to be found (no device needed: whether to start at all)
	int			(*Ready) (void);
} ramd_api_t;

typedef const ramd_api_t *(*ramd_getapi_fn) (void);

#ifdef RTQUAKE_AMDNR_BUILD
__declspec(dllexport) const ramd_api_t *RAMD_GetApi (void);
#endif

#ifdef __cplusplus
}
#endif

#endif
