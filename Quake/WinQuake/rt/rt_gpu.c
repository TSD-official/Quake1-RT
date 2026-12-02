/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_gpu.c -- which GPU backend runs (rt_api), and the DXR_ functions of the
// Windows builds, which hand every call to it.
//
// Two backends live in the Windows executable, behind the same functions
// (rt_local.h, the list in rt_gpu.h):
//
//   rt_api 0  Direct3D 12 with DirectX Raytracing (dxr/dxr_backend.cpp).  It runs
//             while a renderer needs it (rt_mode 2, rt_mode 0 through the upscaler);
//             the other frames are presented with GDI, as they always were.
//   rt_api 1  Vulkan with ray queries (vk/vk_backend.cpp).  It presents every frame
//             of the game for as long as it runs, whatever renders it - the GPU
//             tracer, the GPU rasterizer (rt_mode 3), the CPU tracer's image, the
//             software rasterizer's own - as the Metal backend does on a Mac.
//
// rt_api is archived; -vulkan and -d3d12 say it for one run.  A change while the
// game runs stops the one backend and starts the other between two frames.  A
// machine where Vulkan cannot be started gets Direct3D 12.

#include "rt_local.h"

#ifdef __APPLE__
//============================================================================
// macOS: one backend, Metal, which presents every frame of the build
//============================================================================
// rt_api is the Windows builds' choice between Direct3D 12 and Vulkan.  It is
// registered here as well and left alone, so that a config.cfg shared with a
// Windows machine keeps its line where it was (a cvar nobody registers is
// "Unknown command" when the file is executed, and missing when it is written).
static cvar_t	rt_api = {"rt_api", "0", true};

int RT_GpuApi (void)				{ return RT_API_METAL; }
const char *RT_GpuApiName (void)	{ return "Metal"; }
qboolean RT_GpuPresentsAll (void)	{ return true; }
qboolean RT_GpuEnsure (void)		{ return true; }
void RT_GpuInit (void)				{ Cvar_RegisterVariable (&rt_api); }

#elif defined(RTQUAKE_HAS_DXR)
//============================================================================
// Windows: Direct3D 12 and Vulkan
//============================================================================
#include "rt_gpu.h"
#include "winquake.h"

// the backends' own functions: D3D_Init, VKB_Init, ...
#define RT_GPU_DECLARE(ret, name, params, args)	ret D3D_##name params; ret VKB_##name params;
RT_GPU_FUNCTIONS (RT_GPU_DECLARE)

#ifndef RTQUAKE_HAS_VULKAN
// a build without the Vulkan SDK: the backend that cannot be started
qboolean VKB_Available (void)				{ return false; }
qboolean VKB_Init (void *hwnd, int width, int height) { return false; }
void VKB_Shutdown (void)					{ }
void VKB_NewMap (void)						{ }
void VKB_RenderFrame (void)					{ }
qboolean VKB_RenderRasterFrame (const byte *color, const unsigned short *zcodes, int w, int h) { return false; }
void VKB_Present (void)						{ }
qboolean VKB_ReadbackPresent (unsigned *dst){ return false; }
const char *VKB_AdapterName (void)			{ return "none"; }
void VKB_FrameGenInfo (char *buf, int size)	{ snprintf (buf, size, "off"); }
qboolean VKB_NeedsRestart (void)			{ return false; }
int VKB_ImagesPresented (void)				{ return 0; }
qboolean VKB_CanTrace (void)				{ return false; }
qboolean VKB_CanDraw (void)					{ return false; }
void VKB_RenderDrawnFrame (void)			{ }
void VKB_RenderCpuFrame (void)				{ }
void VKB_RenderSoftFrame (void)				{ }
void VKB_CrashDump (FILE *f)				{ }
#endif

cvar_t	rt_api = {"rt_api", "0", true};

static int	gpu_running = -1;		// the backend DXR_Init started (RT_API_*), -1: none
static int	gpu_vulkan_failed;		// Vulkan could not be started: Direct3D 12 from then on
static int	gpu_said;				// why not was printed

void RT_GpuSwitched (void);			// rt_main.c: the backend changed, every renderer starts anew

// DLSS 5 through NeuralHub (rt_nr where no daemon runs, rt_nr.c) or through NVIDIA's own
// runtime on an RTX card: both run the network inside Direct3D 12 frames only, so while it
// is asked for Direct3D 12 renders, whatever rt_api says (rt_api is left as it is: with
// rt_nr off the backend it names comes back)
static int gpu_nr_needs_d3d12 (void)
{
	int p = NR_Provider ();
	return p == NR_PROVIDER_NEURALHUB || p == NR_PROVIDER_NVIDIA;
}

// DLSS 5 through rtquake_amdnr.dll (rt_nr on a Radeon): it runs inside Vulkan frames, so
// while it is asked for Vulkan renders, whatever rt_api says (rt_api is left as it is)
static int gpu_nr_needs_vulkan (void)
{
	return NR_Provider () == NR_PROVIDER_AMD;
}

// the backend rt_api asks for
static int gpu_selected (void)
{
	if (gpu_vulkan_failed)
		return RT_API_D3D12;
	if (gpu_nr_needs_vulkan ())
		return RT_API_VULKAN;
	if ((int)rt_api.value == RT_API_VULKAN && !gpu_nr_needs_d3d12 ())
		return RT_API_VULKAN;
	return RT_API_D3D12;
}

// the backend the calls go to: the one that runs, or the one that would be started
static int gpu_target (void)
{
	return gpu_running >= 0 ? gpu_running : gpu_selected ();
}

void RT_GpuInit (void)
{
	Cvar_RegisterVariable (&rt_api);
	// (command line switches are executed after the config files)
	if (COM_CheckParm ("-vulkan"))
		Cbuf_AddText ("rt_api 1\n");
	if (COM_CheckParm ("-d3d12"))
		Cbuf_AddText ("rt_api 0\n");
}

int RT_GpuApi (void)
{
	return gpu_target ();
}

const char *RT_GpuApiName (void)
{
	return gpu_target () == RT_API_VULKAN ? "Vulkan" : "Direct3D 12";
}

qboolean RT_GpuPresentsAll (void)
{
	return gpu_running == RT_API_VULKAN;
}

// Called before every frame and every screen update: the Vulkan backend is
// started when rt_api asks for it and stopped when it no longer does.  (The
// Direct3D 12 backend is started and stopped by the renderers, see rt_main.c.)
qboolean RT_GpuEnsure (void)
{
	int		want = gpu_selected ();

	if (gpu_running == RT_API_VULKAN && want != RT_API_VULKAN)
	{
		// back to Direct3D 12 and GDI
		DXR_Shutdown ();
		vid_rt_present = NULL;
		RT_GpuSwitched ();
		if ((int)rt_api.value == RT_API_VULKAN && gpu_nr_needs_d3d12 ())
			Con_Printf ("RT: DLSS 5 (rt_nr) runs through %s, which works in Direct3D 12 frames: Direct3D 12 renders while rt_nr is on, then Vulkan again\n",
				NR_Provider () == NR_PROVIDER_NVIDIA ? "NVIDIA's runtime" : "NeuralHub");
		else if ((int)rt_api.value != RT_API_VULKAN)
			Con_Printf ("RT: DLSS 5 (rt_nr) through rtquake_amdnr.dll is off or not available: Direct3D 12 renders again (rt_api 0)\n");
		else
			Con_Printf ("RT: the Vulkan backend has stopped, Direct3D 12 renders from here on\n");
		return false;
	}
	if (want == RT_API_VULKAN && gpu_running != RT_API_VULKAN)
	{
		if (!mainwindow || !vid.width || !vid.height)
			return false;
		if (gpu_running == RT_API_D3D12)
		{
			DXR_Shutdown ();
			vid_rt_present = NULL;
		}
		if (!VKB_Init (mainwindow, vid.width, vid.height))
		{
			gpu_vulkan_failed = 1;
			if (!gpu_said)
				Con_Printf ("RT: Vulkan is not available on this machine, Direct3D 12 renders instead\n");
			gpu_said = 1;
			RT_GpuSwitched ();
			return false;
		}
		gpu_running = RT_API_VULKAN;
		vid_rt_present = DXR_Present;
		RT_GpuSwitched ();
		if ((int)rt_api.value != RT_API_VULKAN && gpu_nr_needs_vulkan ())
			Con_Printf ("RT: DLSS 5 (rt_nr) runs through rtquake_amdnr.dll, which works in Vulkan frames: Vulkan renders while rt_nr is on\n");
		return true;
	}
	return gpu_running == RT_API_VULKAN;
}

//============================================================================
// the DXR_ functions: to the backend that runs
//============================================================================
qboolean DXR_Init (void *hwnd, int width, int height)
{
	if (gpu_running >= 0)
		return true;
	if (gpu_selected () == RT_API_VULKAN)
	{
		if (!VKB_Init (hwnd, width, height))
			return false;
		gpu_running = RT_API_VULKAN;
		return true;
	}
	if (!D3D_Init (hwnd, width, height))
		return false;
	gpu_running = RT_API_D3D12;
	return true;
}

void DXR_Shutdown (void)
{
	if (gpu_running == RT_API_VULKAN)
		VKB_Shutdown ();
	else if (gpu_running == RT_API_D3D12)
		D3D_Shutdown ();
	gpu_running = -1;
}

#define RT_GPU_VK	(gpu_target () == RT_API_VULKAN)

qboolean DXR_Available (void)				{ return RT_GPU_VK ? VKB_Available () : D3D_Available (); }
void DXR_NewMap (void)						{ if (RT_GPU_VK) VKB_NewMap (); else D3D_NewMap (); }
void DXR_RenderFrame (void)					{ if (RT_GPU_VK) VKB_RenderFrame (); else D3D_RenderFrame (); }
qboolean DXR_RenderRasterFrame (const byte *color, const unsigned short *zcodes, int w, int h)
{
	return RT_GPU_VK ? VKB_RenderRasterFrame (color, zcodes, w, h) : D3D_RenderRasterFrame (color, zcodes, w, h);
}
void DXR_Present (void)						{ if (RT_GPU_VK) VKB_Present (); else D3D_Present (); }
qboolean DXR_ReadbackPresent (unsigned *dst){ return RT_GPU_VK ? VKB_ReadbackPresent (dst) : D3D_ReadbackPresent (dst); }
const char *DXR_AdapterName (void)			{ return RT_GPU_VK ? VKB_AdapterName () : D3D_AdapterName (); }
void DXR_FrameGenInfo (char *buf, int size)	{ if (RT_GPU_VK) VKB_FrameGenInfo (buf, size); else D3D_FrameGenInfo (buf, size); }
qboolean DXR_NeedsRestart (void)			{ return RT_GPU_VK ? VKB_NeedsRestart () : D3D_NeedsRestart (); }
int DXR_ImagesPresented (void)				{ return RT_GPU_VK ? VKB_ImagesPresented () : D3D_ImagesPresented (); }
qboolean DXR_CanTrace (void)				{ return RT_GPU_VK ? VKB_CanTrace () : D3D_CanTrace (); }
qboolean DXR_CanDraw (void)					{ return RT_GPU_VK ? VKB_CanDraw () : D3D_CanDraw (); }
void DXR_RenderDrawnFrame (void)			{ if (RT_GPU_VK) VKB_RenderDrawnFrame (); else D3D_RenderDrawnFrame (); }
void DXR_RenderCpuFrame (void)				{ if (RT_GPU_VK) VKB_RenderCpuFrame (); else D3D_RenderCpuFrame (); }
void DXR_RenderSoftFrame (void)				{ if (RT_GPU_VK) VKB_RenderSoftFrame (); else D3D_RenderSoftFrame (); }
void DXR_CrashDump (FILE *f)				{ if (RT_GPU_VK) VKB_CrashDump (f); else D3D_CrashDump (f); }

#else
//============================================================================
// a build without a GPU backend
//============================================================================
int RT_GpuApi (void)				{ return RT_API_D3D12; }
const char *RT_GpuApiName (void)	{ return "none"; }
qboolean RT_GpuPresentsAll (void)	{ return false; }
qboolean RT_GpuEnsure (void)		{ return false; }
void RT_GpuInit (void)				{ }
#endif
