/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt.h -- public interface of the ray tracing subsystem (used by the engine)

#ifndef RT_H
#define RT_H

// renderer selection
extern cvar_t	rt_mode;			// 0 = classic software rasterizer, 1 = CPU ray tracer (SIMD), 2 = DirectX Raytracing
extern cvar_t	rt_pathtrace;		// 0 = direct lighting ray tracing, 1 = path tracing (global illumination)
extern cvar_t	rt_bounces;			// path tracing: maximum number of indirect bounces
extern cvar_t	rt_spp;				// samples per pixel per frame
extern cvar_t	rt_scale;			// internal resolution scale (0.25 .. 1.0)
extern cvar_t	rt_denoise;			// 0 = off, 1 = temporal + spatial (SVGF-style) denoising
extern cvar_t	rt_accumulate;		// temporal accumulation
extern cvar_t	rt_exposure;		// tonemapper exposure
extern cvar_t	rt_tonemap;			// 0 = clamp, 1 = ACES, 2 = Reinhard
extern cvar_t	rt_simd;			// 0 = auto, 1 = SSE4.1, 2 = AVX2, 3 = AVX-512
extern cvar_t	rt_threads;			// 0 = auto
extern cvar_t	rt_sun;				// sun light scale
extern cvar_t	rt_sky;				// visible sky brightness
extern cvar_t	rt_skylight;		// sky ambient (sunlight2) scale
extern cvar_t	rt_lightscale;		// entity light scale
extern cvar_t	rt_emissive;		// emissive surface scale
extern cvar_t	rt_falloff;			// 0 = map compiler falloff formulas, 1 = physical inverse square
extern cvar_t	rt_lightmap_indirect;	// RT mode: amount of baked lightmap used as indirect light
extern cvar_t	rt_shadowlights;	// RT mode: max shadow rays per hit
extern cvar_t	rt_softshadows;		// stochastic soft shadows from light radius
extern cvar_t	rt_reflections;		// specular reflections on liquids/metals
extern cvar_t	rt_viewmodel;		// draw the weapon
extern cvar_t	rt_particles;		// particle size (world units, 0 = off)
extern cvar_t	rt_particle_alpha;	// particle coverage at the center (0 = pure additive glow)
extern cvar_t	rt_texfilter;		// 0 = nearest, 1 = bilinear
extern cvar_t	rt_showstats;		// overlay statistics
extern cvar_t	rt_dlights;			// dynamic lights
extern cvar_t	rt_lightstyles;		// animated light styles
extern cvar_t	rt_normalmaps;		// (reserved)
extern cvar_t	rt_maxlights;		// path tracing: RIS candidate count
extern cvar_t	rt_dxr_scale;		// DXR internal resolution scale
extern cvar_t	rt_debug;			// debug views: 1 albedo, 2 normals, 3 light list size, 4 lightmap, 5 direct, 6 depth, 7 instance
extern cvar_t	rt_fsr;				// 1 = the 3D view goes through the AMD FSR upscaler on the GPU (rt_mode 2, and rt_mode 0 through Direct3D 12)
extern cvar_t	rt_nr;				// 1 = the 3D view goes through a DLSS-NR daemon (neural rendering) before the 2D layer; frames of the Direct3D 12 backend only
extern cvar_t	rt_fg;				// frame generation: up to that many generated frames (1 to 3) are presented before every rendered one; frames of the Direct3D 12 backend only
extern cvar_t	rt_fg_debug;		// frame generation: 1 = screenshots take a generated frame (+32, +64: the second, the third), 2 = it shows where its pixels came from, 4 = generated frames carry a mark, 8 = generate between any two frames, 16 = no generated frame, the frame twice

void RT_Init (void);
void RT_Shutdown (void);
void RT_NewMap (void);				// called from R_NewMap after the world model is loaded
qboolean RT_Active (void);			// true when a ray tracing backend renders the 3D view
void RT_RenderView (void);			// replaces the rasterizer in R_RenderView_
// rt_mode 0 with rt_fsr 1: the software rasterizer's view is presented through
// Direct3D 12 and the upscaler instead of GDI
qboolean RT_RasterUpscaled (void);	// true while that path is selected (the presentation then warps and tints like the tracers)
void RT_RasterBeforeViewModel (void);	// called from R_RenderView_ around R_DrawViewModel: the weapon's pixels get no motion
void RT_RasterAfterViewModel (void);
void RT_RasterView (void);			// called from R_RenderView_ after the rasterizer drew the 3D view
void RT_ViewChanged (void);			// window/refdef changed
void RT_Prep_f (void);				// "rt_prep": process the current game directory for ray tracing
qboolean RT_PrepCommandLine (void);	// -rtprep <gamedir>: batch process, returns true if handled
const char *RT_DefaultConfig (void);	// built-in rt/rtquake.cfg text (rt_prep output; executed directly when a game directory has none)
int RT_CountParticles (void);		// number of live client particles (diagnostics)
int RT_ImagesPresented (void);		// images the Direct3D 12 backend has handed to the display so far: frames and generated frames (rt_fg)

#endif
