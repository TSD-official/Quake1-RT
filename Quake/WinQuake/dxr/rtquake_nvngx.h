/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rtquake_nvngx.h -- neural rendering (rt_nr) on NVIDIA RTX cards: the C interface
// of rtquake_nvngx.dll, an optional library that records the network's evaluation
// into the Direct3D 12 backend's own command list.  The library itself is not part
// of this repository; this is what the game expects of it.
//
// The game loads the library with LoadLibrary and takes the functions below with
// GetProcAddress (RNGX_GetApi), so rtquake.exe runs unchanged where it is not.

#ifndef RTQUAKE_NVNGX_H
#define RTQUAKE_NVNGX_H

#ifdef __cplusplus
extern "C" {
#endif

struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

#define RNGX_API_VERSION	1

// what the network is given each frame (all resources on the device given to init)
typedef struct rngx_eval_s
{
	struct ID3D12Resource	*color;		// the picture (R8G8B8A8_UNORM or R16G16B16A16_FLOAT), in a shader readable state
	struct ID3D12Resource	*motion;	// per pixel: where it was in the previous frame minus where it is now, in pixels (R32G32 / R16G16 float), or NULL
	struct ID3D12Resource	*depth;		// or NULL
	struct ID3D12Resource	*output;	// the picture with the network's change, the color's size, in UNORDERED_ACCESS
	unsigned	width, height;			// of color and output (the feature's size)
	float		motionScaleX, motionScaleY;	// motion * scale = pixels (1, 1 for the game's motion)
	int			reset;					// 1: the history is thrown away (a cut, a new map)
	float		intensity;				// 0-2, 1 = the network's own strength
	float		localTone;				// 0-2
	float		localStructure;			// 0-2
	float		skinStructure;			// -1-2, read with the automatic mask only
	int			style;					// 0 default, 1 natural, 2 cinematic
	int			autoMask;				// 1: the network finds skin by itself (skinStructure acts)
	int			depthInverted;
} rngx_eval_t;

// log lines of the library go to this function of the game's (may be NULL)
typedef void (*rngx_log_fn) (const char *line);

typedef struct rngx_api_s
{
	int			version;				// RNGX_API_VERSION

	// Loads the runtime (dll: its path, NULL = nvngx_dlssnr.dll next to the library) and gives
	// it the device.  dataPath: a writable folder for NGX's own files.  0 = done, otherwise a
	// failure that the log has explained (NGX result codes are 0xBAD000xx).
	unsigned	(*Init) (struct ID3D12Device *device, const wchar_t *dll, const wchar_t *dataPath, rngx_log_fn log);

	// Creates the feature for pictures of width x height; records into cmd (which the game
	// executes before the first Evaluate).  preset: 0 = the runtime's default.
	unsigned	(*Create) (struct ID3D12GraphicsCommandList *cmd, unsigned width, unsigned height, unsigned preset);

	// Records the network's evaluation of one picture into cmd.  The command list's
	// descriptor heaps, root signatures and pipeline state are the runtime's afterwards:
	// the caller sets its own again.
	unsigned	(*Evaluate) (struct ID3D12GraphicsCommandList *cmd, const rngx_eval_t *e);

	// Releases the feature (the GPU must be done with it), and the runtime with Shutdown.
	void		(*Release) (void);
	void		(*Shutdown) (void);

	// the runtime's file version, e.g. "310.8.0.0" ("" before Init)
	const char *(*RuntimeVersion) (void);
} rngx_api_t;

typedef const rngx_api_t *(*rngx_getapi_fn) (void);

#ifdef RTQUAKE_NVNGX_BUILD
__declspec(dllexport) const rngx_api_t *RNGX_GetApi (void);
#endif

#ifdef __cplusplus
}
#endif

#endif
