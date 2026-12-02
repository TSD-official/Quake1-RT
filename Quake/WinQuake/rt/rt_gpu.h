/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_gpu.h -- the functions of a GPU backend (rt_local.h, the DXR_ functions), as
// one list.
//
// The Windows builds have two backends in one executable: Direct3D 12 with
// DirectX Raytracing (dxr/dxr_backend.cpp) and Vulkan with its ray queries
// (vk/vk_backend.cpp).  rt_api says which one runs (rt/rt_gpu.c); the engine
// calls the DXR_ functions, and rt_gpu.c hands each call to the backend that is
// running.  A backend defines its functions under a prefix of its own:
//
//   #define RT_GPU_NAME(x)	D3D_##x		(or VKB_##x)
//   #include "../rt/rt_gpu.h"			(before rt_local.h: the DXR_ names become its own)
//
// The macOS build has one backend (Metal) and none of this.

#ifndef RT_GPU_H
#define RT_GPU_H

// X (return type, name, parameters, arguments)
#define RT_GPU_FUNCTIONS(X) \
	X (qboolean,		Available,			(void),																	()) \
	X (qboolean,		Init,				(void *hwnd, int width, int height),									(hwnd, width, height)) \
	X (void,			Shutdown,			(void),																	()) \
	X (void,			NewMap,				(void),																	()) \
	X (void,			RenderFrame,		(void),																	()) \
	X (qboolean,		RenderRasterFrame,	(const byte *color, const unsigned short *zcodes, int w, int h),		(color, zcodes, w, h)) \
	X (void,			Present,			(void),																	()) \
	X (qboolean,		ReadbackPresent,	(unsigned *dst),														(dst)) \
	X (const char *,	AdapterName,		(void),																	()) \
	X (void,			FrameGenInfo,		(char *buf, int size),													(buf, size)) \
	X (qboolean,		NeedsRestart,		(void),																	()) \
	X (int,				ImagesPresented,	(void),																	()) \
	X (qboolean,		CanTrace,			(void),																	()) \
	X (qboolean,		CanDraw,			(void),																	()) \
	X (void,			RenderDrawnFrame,	(void),																	()) \
	X (void,			RenderCpuFrame,		(void),																	()) \
	X (void,			RenderSoftFrame,	(void),																	()) \
	X (void,			CrashDump,			(FILE *f),																(f))

#ifdef RT_GPU_NAME
// a backend: the DXR_ names of rt_local.h are its own functions
#define DXR_Available			RT_GPU_NAME (Available)
#define DXR_Init				RT_GPU_NAME (Init)
#define DXR_Shutdown			RT_GPU_NAME (Shutdown)
#define DXR_NewMap				RT_GPU_NAME (NewMap)
#define DXR_RenderFrame			RT_GPU_NAME (RenderFrame)
#define DXR_RenderRasterFrame	RT_GPU_NAME (RenderRasterFrame)
#define DXR_Present				RT_GPU_NAME (Present)
#define DXR_ReadbackPresent		RT_GPU_NAME (ReadbackPresent)
#define DXR_AdapterName			RT_GPU_NAME (AdapterName)
#define DXR_FrameGenInfo		RT_GPU_NAME (FrameGenInfo)
#define DXR_NeedsRestart		RT_GPU_NAME (NeedsRestart)
#define DXR_ImagesPresented		RT_GPU_NAME (ImagesPresented)
#define DXR_CanTrace			RT_GPU_NAME (CanTrace)
#define DXR_CanDraw				RT_GPU_NAME (CanDraw)
#define DXR_RenderDrawnFrame	RT_GPU_NAME (RenderDrawnFrame)
#define DXR_RenderCpuFrame		RT_GPU_NAME (RenderCpuFrame)
#define DXR_RenderSoftFrame		RT_GPU_NAME (RenderSoftFrame)
#define DXR_CrashDump			RT_GPU_NAME (CrashDump)
#endif

#endif
