/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_main.c -- ray tracing subsystem entry points, cvars, CPU dispatch and the
// per-frame orchestration shared by the CPU and DXR backends.

#include "rt_local.h"
#ifdef _WIN32
#include "winquake.h"
#else
#include "mac/macquake.h"
#include <sys/sysctl.h>
#endif
#include "r_local.h"
#include "d_local.h"
#ifdef _MSC_VER
#include <intrin.h>
#endif

// what the GPU backend is (rt/rt_gpu.c): in the Windows builds Direct3D 12 with DirectX
// Raytracing (dxr/dxr_backend.cpp) or Vulkan with its ray queries (vk/vk_backend.cpp),
// as rt_api says; Metal with its ray tracing in the macOS build (mtl/mtl_backend.mm).
// All of them implement the DXR_ functions of rt_local.h.
static const char *gpu_tracer_name (void)
{
	switch (RT_GpuApi ())
	{
	case RT_API_METAL:	return "Metal ray tracing";
	case RT_API_VULKAN:	return "Vulkan ray tracing";
	default:			return "DirectX Raytracing";
	}
}

static const char *gpu_upscaler_name (void)
{
	return RT_GpuApi () == RT_API_METAL ? "MetalFX" : "FSR";
}

// what draws the 3D view: 0 the software rasterizer, 1 the CPU tracer, 2 the GPU tracer
// (DirectX Raytracing, Vulkan or Metal ray tracing; falls back to 1), 3 rasterization on
// the GPU: the backends that present every frame (Metal, and Vulkan with rt_api 1) draw
// the scene and light it with the lightmaps, without a ray (Direct3D 12 takes 3 for 2)
cvar_t	rt_mode = {"rt_mode", "2", true};
cvar_t	rt_pathtrace = {"rt_pathtrace", "1", true};
cvar_t	rt_bounces = {"rt_bounces", "2", true};
cvar_t	rt_spp = {"rt_spp", "1", true};
cvar_t	rt_scale = {"rt_scale", "0.5", true};
cvar_t	rt_denoise = {"rt_denoise", "1", true};
cvar_t	rt_accumulate = {"rt_accumulate", "1", true};
cvar_t	rt_exposure = {"rt_exposure", "1.0", true};
cvar_t	rt_tonemap = {"rt_tonemap", "1", true};
cvar_t	rt_simd = {"rt_simd", "0", true};
cvar_t	rt_threads = {"rt_threads", "0", true};
cvar_t	rt_sun = {"rt_sun", "1.0", true};
cvar_t	rt_sky = {"rt_sky", "1.0", true};
cvar_t	rt_skylight = {"rt_skylight", "1.0", true};
cvar_t	rt_lightscale = {"rt_lightscale", "1.0", true};
cvar_t	rt_emissive = {"rt_emissive", "1.0", true};
cvar_t	rt_falloff = {"rt_falloff", "0", true};
cvar_t	rt_lightmap_indirect = {"rt_lightmap_indirect", "1.0", true};
cvar_t	rt_shadowlights = {"rt_shadowlights", "6", true};
cvar_t	rt_softshadows = {"rt_softshadows", "0", true};
cvar_t	rt_reflections = {"rt_reflections", "1", true};
cvar_t	rt_viewmodel = {"rt_viewmodel", "1", true};
cvar_t	rt_particles = {"rt_particles", "2.0", true};
cvar_t	rt_particle_alpha = {"rt_particle_alpha", "0.5", true};
cvar_t	rt_texfilter = {"rt_texfilter", "0", true};
cvar_t	rt_showstats = {"rt_showstats", "0", true};
cvar_t	rt_dlights = {"rt_dlights", "1", true};
cvar_t	rt_lightstyles = {"rt_lightstyles", "1", true};
cvar_t	rt_normalmaps = {"rt_normalmaps", "0", true};
cvar_t	rt_maxlights = {"rt_maxlights", "8", true};
cvar_t	rt_debug = {"rt_debug", "0", true};
cvar_t	rt_dxr_scale = {"rt_dxr_scale", "1.0", true};
cvar_t	rt_dxr_inline = {"rt_dxr_inline", "-1", true};	// DXR path tracer variant: -1 per adapter, 0 raytracing pipeline, 1 compute shader with inline ray queries
// 1 = the 3D view goes through the AMD FSR upscaler on the GPU before the 2D
// layer is composited: the traced image in rt_mode 2, and in rt_mode 0 the
// software rasterizer's view, which is then presented by the Direct3D 12
// backend instead of GDI.  Needs the FSR SDK's DLLs next to the executable.
cvar_t	rt_fsr = {"rt_fsr", "0", true};
// 1 = the finished 3D view (tone mapped, before the 2D layer) is sent to a
// DLSS-NR daemon over a named pipe and what comes back is shown in its place:
// NVIDIA's DLSS 5 neural rendering network, run by a separate process (see
// RTQUAKE.md, "Neural rendering").  Frames presented by the Direct3D 12
// backend only: rt_mode 2, and rt_mode 0 together with rt_fsr 1.
cvar_t	rt_nr = {"rt_nr", "0", true};
// Frame generation: before every frame the Direct3D 12 backend presents
// generated ones, the 3D view as it was on the way from the previous frame to
// this one, and then the frame itself (RTQUAKE.md, "Frame generation").  The
// value is how many at most, 1 to 3; a frame gets as many as its frame time has
// refresh periods of the display for, each image one at least, and none while
// the frames are less than two periods apart.  1: one, half way (two images a
// frame).  3: at 15 frames a second on a 60 Hz display three, a new image every
// refresh.
cvar_t	rt_fg = {"rt_fg", "0", true};
// frame generation, for looking at it (the values add up): 1 = screenshots take
// a generated frame instead of the rendered one (the first; + 32 the second,
// + 64 the third), 2 = the generated picture shows where its pixels came from
// (as they are: found in both frames; green: only in this frame; blue: only in
// the previous one; yellow: a near miss; red: in neither), 4 = generated frames
// carry a white square in the corner of the view, one place further right for
// each of a frame (seen together: as many squares as generated frames), 8 = as
// many pictures as rt_fg says between any two frames, however fast they come,
// 16 = no generated frame, the frame itself is presented twice instead (what
// the presentation alone does to the frame rate)
cvar_t	rt_fg_debug = {"rt_fg_debug", "0", true};
// The macOS build (mtl/mtl_backend.mm, RTQUAKE.md "macOS").  The daemon of rt_nr
// is rtquake-nr there: NVIDIA's networks on the Apple GPU through MLX-DLSS.
// (These cvars are that build's.  The others register them as well and leave
// them alone, so that a config.cfg that goes from one machine to another keeps
// its lines.)
// rt_nr_scale: the size of the picture the network is given, as a fraction of
// the view (0.25 to 1); its cost follows the pixels, and what it changes about
// its picture is applied to the full view.  rt_nr_intensity: how much of that
// change (0 to 2).  rt_nr_profile: 0 standard, 1 natural, 2 cinematic,
// 3 neutral.  rt_nr_detail: strength of the fine part of the change (0 to 8).
// rt_nr_autostart: the game starts the daemon when none is listening.
cvar_t	rt_nr_scale = {"rt_nr_scale", "1", true};
cvar_t	rt_nr_intensity = {"rt_nr_intensity", "1", true};
cvar_t	rt_nr_profile = {"rt_nr_profile", "0", true};
cvar_t	rt_nr_detail = {"rt_nr_detail", "1", true};
cvar_t	rt_nr_autostart = {"rt_nr_autostart", "1", true};
// rt_nr_ngx: on an NVIDIA RTX card with rtquake_nvngx.dll and nvngx_dlssnr.dll next to the
// executable, rt_nr runs through NVIDIA's own DLSS 5 runtime inside the Direct3D 12 frames
// (no daemon); 0 leaves it out
cvar_t	rt_nr_ngx = {"rt_nr_ngx", "1", true};
// rt_nr_amd: with rtquake_amdnr.dll next to the executable and the network's weights,
// rt_nr runs on the GPU's matrix cores inside the Vulkan backend's frames (no daemon);
// 0 leaves it out
cvar_t	rt_nr_amd = {"rt_nr_amd", "1", true};
// rt_nr_async: through rtquake_amdnr.dll, the network of a frame runs on the GPU's compute
// queue beside the next frame's tracing, and its answer is shown on that frame's view a frame
// later (the picture is the same; the 3D view is a frame late, the 2D layer is not); 0: every
// frame waits for its own network.  Not with frame generation (rt_fg), which keeps it in the frame.
cvar_t	rt_nr_async = {"rt_nr_async", "1", true};
// 1 = the generated frames of rt_fg come from NVIDIA's DLSS frame generation
// network (the same daemon) instead of the game's own generator: made of the
// two frames' pictures alone, whatever moved in them.
cvar_t	rt_fg_dlss = {"rt_fg_dlss", "0", true};

// Diagnostics that used to be command line switches only, as variables: the Video menu
// switches them while the game runs.  rt_log (-rtlog): a line about every twentieth frame
// in the console, and what else the backends log with it.  rt_fg_probe (-fgprobe, the
// Metal backend): when every image that is presented comes on the screen, summed up in
// the console when it is switched off again or the game ends.
cvar_t	rt_log = {"rt_log", "0", true};
cvar_t	rt_fg_probe = {"rt_fg_probe", "0", true};

// A saved density chosen in the menu; -1 keeps the map's fog and fog commands.
cvar_t	rt_fog_override = {"rt_fog_override", "-1", true};

// cvars/commands used by modern (Kex) mods so that they stop complaining
static cvar_t	campaign = {"campaign", "0", false};
static cvar_t	scr_usekfont = {"scr_usekfont", "0", false};
static cvar_t	rt_fogdensity = {"rt_fogdensity", "0", false};

static int		rt_initialized;
// what is actually running: 0 = software rasterizer (presented with GDI, or by a
// backend that presents every frame), 1 = CPU tracer, 2 = the GPU tracer, 3 = software
// rasterizer whose view the GPU backend takes (rt_mode 0 with rt_fsr 1; with a backend
// that presents every frame also with rt_nr or rt_fg), 4 = the GPU backend's own
// rasterizer (rt_mode 3: Metal, Vulkan)
static int		rt_active_mode;
#define RT_BACKEND_MODE(m)	((m) == 2 || (m) == 3 || (m) == 4)	// modes that own the Direct3D 12 backend
#define RT_GPU_VIEW(m)		((m) == 2 || (m) == 4)	// the backend makes the 3D view itself: traced, or drawn
// whether the backend is running: the Direct3D 12 backend with the mode; Metal and Vulkan
// always, they present every frame (see switch_mode)
#define RT_BACKEND_RUNS()	(RT_GpuPresentsAll () || RT_BACKEND_MODE (rt_active_mode))
static int		rt_dxr_failed;
static int		rt_overlay_frames;

// DLSS 5 through NeuralHub (rt/rt_nr.c, NR_Provider): rt_nr where no daemon runs, on a
// Radeon with the mod.  The Direct3D 12 backend runs it at the upscaler's dispatch, so the
// software rasterizer's view goes through the upscaler for it as for rt_fsr.
static qboolean nr_through_upscaler (void)
{
#if defined(_WIN32) && defined(RTQUAKE_HAS_DXR)
	return NR_Provider () == NR_PROVIDER_NEURALHUB;
#else
	return false;
#endif
}

// DLSS 5 through NVIDIA's own runtime on an RTX card (NR_Provider): it runs in the Direct3D 12
// backend's frames, and the software rasterizer's view reaches those only through the
// upscaler (DXR_RenderRasterFrame), as for NeuralHub; the network then takes the composited view
static qboolean nr_in_d3d12_frames (void)
{
#if defined(_WIN32) && defined(RTQUAKE_HAS_DXR)
	int p = NR_Provider ();
	return p == NR_PROVIDER_NEURALHUB || p == NR_PROVIDER_NVIDIA;
#else
	return false;
#endif
}

// who runs the network, for the statistics: " (NeuralHub)", " (NVIDIA)" or "" (a daemon)
static const char *nr_tag (void)
{
#if defined(_WIN32) && defined(RTQUAKE_HAS_DXR)
	return NR_ProviderTag ();
#else
	return "";
#endif
}

//============================================================================
// CPU feature detection
//============================================================================
#ifdef RT_ARCH_ARM64

// NEON with fused multiply-add is part of the ARM64 baseline, so there is a
// single kernel set and nothing to dispatch.  SVE2 is only reported: the
// vectors of current Windows on ARM processors are 128 bits wide, the same
// as NEON, so SVE kernels would not process more lanes.
static char	cpu_features[64];

#ifdef _WIN32
static void detect_cpu (void)
{
	strcpy (cpu_features, "NEON");
	if (IsProcessorFeaturePresent (PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE))
		strcat (cpu_features, ", dotprod");
#ifdef PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE
	if (IsProcessorFeaturePresent (PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE))
		strcat (cpu_features, ", SVE2");
	else if (IsProcessorFeaturePresent (PF_ARM_SVE_INSTRUCTIONS_AVAILABLE))
		strcat (cpu_features, ", SVE");
#endif
}
#else
// Apple silicon: the system says what the processor has (hw.optional.arm.FEAT_*).
// SME is reported like SVE2 on Windows: the kernels are NEON, whose registers
// are as wide as the streaming vectors would have to be to gain anything.
static int cpu_has (const char *name)
{
	int		v = 0;
	size_t	len = sizeof(v);
	return !sysctlbyname (name, &v, &len, NULL, 0) && v;
}

static void detect_cpu (void)
{
	strcpy (cpu_features, "NEON");
	if (cpu_has ("hw.optional.arm.FEAT_DotProd"))
		strcat (cpu_features, ", dotprod");
	if (cpu_has ("hw.optional.arm.FEAT_SME2"))
		strcat (cpu_features, ", SME2");
	else if (cpu_has ("hw.optional.arm.FEAT_SME"))
		strcat (cpu_features, ", SME");
}
#endif

static void select_kernels (void)
{
	if (rt_kern != &rt_kernels_neon)
	{
		rt_kern = &rt_kernels_neon;
		Con_Printf ("RT: traversal kernels: %s\n", rt_kern->name);
	}
}

#else

static qboolean have_avx2, have_avx512;
static char	cpu_features[64] = "AVX2 no, AVX-512 no";

static void detect_cpu (void)
{
	int		info[4];
	int		osxsave, avx, fma, avx2, avx512f, avx512vl, avx512bw, avx512dq;
	unsigned long long xcr0 = 0;

	__cpuid (info, 0);
	if (info[0] < 7)
		return;
	__cpuid (info, 1);
	osxsave = (info[2] >> 27) & 1;
	avx = (info[2] >> 28) & 1;
	fma = (info[2] >> 12) & 1;
	__cpuidex (info, 7, 0);
	avx2 = (info[1] >> 5) & 1;
	avx512f = (info[1] >> 16) & 1;
	avx512dq = (info[1] >> 17) & 1;
	avx512bw = (info[1] >> 30) & 1;
	avx512vl = (info[1] >> 31) & 1;
	if (osxsave)
		xcr0 = _xgetbv (0);
	have_avx2 = avx && fma && avx2 && ((xcr0 & 6) == 6);
	have_avx512 = have_avx2 && avx512f && avx512vl && avx512bw && avx512dq && ((xcr0 & 0xe6) == 0xe6);
	sprintf (cpu_features, "AVX2 %s, AVX-512 %s", have_avx2 ? "yes" : "no", have_avx512 ? "yes" : "no");
}

static void select_kernels (void)
{
	int		want = (int)rt_simd.value;
	const rt_kernels_t *k = &rt_kernels_sse4;

	if (want == 0)
	{
		if (have_avx512) k = &rt_kernels_avx512;
		else if (have_avx2) k = &rt_kernels_avx2;
	}
	else if (want == 3 && have_avx512) k = &rt_kernels_avx512;
	else if (want >= 2 && have_avx2) k = &rt_kernels_avx2;
	if (k != rt_kern)
	{
		rt_kern = k;
		Con_Printf ("RT: traversal kernels: %s\n", k->name);
	}
}

#endif

//============================================================================
// commands
//============================================================================
static void RT_Fog_f (void)
{
	if (Cmd_Argc () >= 2)
		rt_scene.map_fog_density = rt_scene.fog[0] = (float)atof (Cmd_Argv (1));
	if (Cmd_Argc () >= 5)
	{
		rt_scene.fog[1] = (float)atof (Cmd_Argv (2));
		rt_scene.fog[2] = (float)atof (Cmd_Argv (3));
		rt_scene.fog[3] = (float)atof (Cmd_Argv (4));
	}
}

static void RT_Info_f (void)
{
	const char *api = RT_GpuApiName ();

	Con_Printf ("RTQuake ray tracing status\n");
	Con_Printf ("  GPU backend (rt_api): %s%s\n", api, RT_GpuPresentsAll () ? ", presents every frame" : "");
	if (rt_active_mode == 2)
		Con_Printf ("  mode: %s\n", gpu_tracer_name ());
	else if (rt_active_mode == 1)
		Con_Printf ("  mode: CPU\n");
	else if (rt_active_mode == 4)
		Con_Printf ("  mode: %s rasterizer (the scene drawn by the GPU, lit by the lightmaps)\n", api);
	else if (rt_active_mode == 3 && rt_fsr.value > 0)
		Con_Printf ("  mode: software rasterizer through %s and the upscaler\n", api);
	else if (rt_active_mode == 3)
		Con_Printf ("  mode: software rasterizer, its view through %s\n", api);
	else
		Con_Printf ("  mode: software rasterizer\n");
	Con_Printf ("  upscaler (rt_fsr): %s\n", rt_fsr.value > 0 ? "on" : "off");
	if (rt_nr.value > 0 && nr_through_upscaler ())
		Con_Printf ("  neural rendering (rt_nr): on, DLSS 5 through NeuralHub (DLSS-NR on AMD), at the upscaler of the Direct3D 12 frames%s\n",
			rt_scene.stats.nr_ms > 0 ? va (", %.1f ms a frame on the GPU", rt_scene.stats.nr_ms) : "");
#if defined(_WIN32) && defined(RTQUAKE_HAS_DXR)
	else if (rt_nr.value > 0 && NR_Provider () == NR_PROVIDER_NVIDIA)
		Con_Printf ("  neural rendering (rt_nr): on, DLSS 5 through NVIDIA's runtime (nvngx_dlssnr.dll) in the Direct3D 12 frames%s\n",
			rt_scene.stats.nr_ms > 0 ? va (", %.1f ms a frame on the GPU", rt_scene.stats.nr_ms) : "");
#endif
	else if (rt_nr.value > 0)
		Con_Printf ("  neural rendering (rt_nr): on, %s\n", rt_scene.stats.nr_ms > 0 ? va ("%.1f ms a frame through the daemon", rt_scene.stats.nr_ms) : "no frame came back from a daemon yet");
	else
		Con_Printf ("  neural rendering (rt_nr): off\n");
#ifdef RTQUAKE_HAS_DXR
	{
		char	fgline[160];
		if (RT_BACKEND_MODE (rt_active_mode))
			DXR_FrameGenInfo (fgline, sizeof(fgline));
		else if (rt_fg.value > 0)
			snprintf (fgline, sizeof(fgline), "on, but this renderer is not presented by %s", api);
		else
			strcpy (fgline, "off");
		Con_Printf ("  frame generation (rt_fg): %s\n", fgline);
	}
#endif
	Con_Printf ("  CPU kernels: %s (%s), %i threads\n", rt_kern ? rt_kern->name : "-", cpu_features, RT_ThreadCount ());
	Con_Printf ("  particles: %i live\n", RT_CountParticles ());
	if (rt_scene.loaded)
	{
		Con_Printf ("  meshes %i, instances %i, materials %i\n", rt_scene.nummeshes, rt_scene.numinsts, rt_scene.nummats);
		Con_Printf ("  lights: %i static (%i emissive triangles), sun %s, skybox %s\n", rt_scene.numstaticlights, 0, rt_scene.sun.present ? "yes" : "no", rt_scene.sky.has_box ? rt_scene.sky.name : "none");
		Con_Printf ("  last frame: scene %.1f ms, trace %.1f ms, denoise %.1f ms, %i rays\n", rt_scene.stats.scene_ms, rt_scene.stats.trace_ms, rt_scene.stats.denoise_ms, rt_scene.stats.rays);
	}
#ifdef RTQUAKE_HAS_DXR
	Con_Printf ("  %s adapter: %s\n", api, DXR_AdapterName ());
#endif
}

static void RT_Reload_f (void)
{
	if (cl.worldmodel)
		RT_NewMap ();
}

//============================================================================
// init / shutdown
//============================================================================
void RT_Init (void)
{
	int		i;

	Cvar_RegisterVariable (&rt_mode);
	Cvar_RegisterVariable (&rt_pathtrace);
	Cvar_RegisterVariable (&rt_bounces);
	Cvar_RegisterVariable (&rt_spp);
	Cvar_RegisterVariable (&rt_scale);
	Cvar_RegisterVariable (&rt_denoise);
	Cvar_RegisterVariable (&rt_accumulate);
	Cvar_RegisterVariable (&rt_exposure);
	Cvar_RegisterVariable (&rt_tonemap);
	Cvar_RegisterVariable (&rt_simd);
	Cvar_RegisterVariable (&rt_threads);
	Cvar_RegisterVariable (&rt_sun);
	Cvar_RegisterVariable (&rt_sky);
	Cvar_RegisterVariable (&rt_skylight);
	Cvar_RegisterVariable (&rt_lightscale);
	Cvar_RegisterVariable (&rt_emissive);
	Cvar_RegisterVariable (&rt_falloff);
	Cvar_RegisterVariable (&rt_lightmap_indirect);
	Cvar_RegisterVariable (&rt_shadowlights);
	Cvar_RegisterVariable (&rt_softshadows);
	Cvar_RegisterVariable (&rt_reflections);
	Cvar_RegisterVariable (&rt_viewmodel);
	Cvar_RegisterVariable (&rt_particles);
	Cvar_RegisterVariable (&rt_particle_alpha);
	Cvar_RegisterVariable (&rt_texfilter);
	Cvar_RegisterVariable (&rt_showstats);
	Cvar_RegisterVariable (&rt_dlights);
	Cvar_RegisterVariable (&rt_lightstyles);
	Cvar_RegisterVariable (&rt_normalmaps);
	Cvar_RegisterVariable (&rt_maxlights);
	Cvar_RegisterVariable (&rt_debug);
	Cvar_RegisterVariable (&rt_dxr_scale);
	Cvar_RegisterVariable (&rt_dxr_inline);
	Cvar_RegisterVariable (&rt_fsr);
	Cvar_RegisterVariable (&rt_nr);
	Cvar_RegisterVariable (&rt_fg);
	Cvar_RegisterVariable (&rt_fg_debug);
	Cvar_RegisterVariable (&rt_nr_scale);		// (the macOS build's, see above)
	Cvar_RegisterVariable (&rt_nr_intensity);
	Cvar_RegisterVariable (&rt_nr_profile);
	Cvar_RegisterVariable (&rt_nr_detail);
	Cvar_RegisterVariable (&rt_nr_autostart);
	Cvar_RegisterVariable (&rt_nr_ngx);
	Cvar_RegisterVariable (&rt_nr_amd);
	Cvar_RegisterVariable (&rt_nr_async);
	Cvar_RegisterVariable (&rt_fg_dlss);
	Cvar_RegisterVariable (&rt_log);
	Cvar_RegisterVariable (&rt_fg_probe);
	Cvar_RegisterVariable (&rt_fog_override);
	Cvar_RegisterVariable (&campaign);
	Cvar_RegisterVariable (&scr_usekfont);
	Cvar_RegisterVariable (&rt_fogdensity);
	RT_GpuInit ();		// rt_api (registered last: the lines config.cfg had keep their places)
	RT_FlameInit ();	// (after it, for the same reason)

	Cmd_AddCommand ("fog", RT_Fog_f);
	Cmd_AddCommand ("rt_info", RT_Info_f);
	Cmd_AddCommand ("rt_reload", RT_Reload_f);
	Cmd_AddCommand ("rt_prep", RT_Prep_f);

	detect_cpu ();
	RT_MaterialsInit ();
	RT_SceneInit ();
	rt_scene.cpu_bvh = 1;
	RT_CPUInit ();
	RT_ThreadsInit ((int)rt_threads.value);
	select_kernels ();

	// command line switches are applied after the config files have been executed
	if ((i = COM_CheckParm ("-rtmode")) && i < com_argc-1)
		Cbuf_AddText (va ("rt_mode %i\n", atoi (com_argv[i+1])));
	if (COM_CheckParm ("-rt"))
		Cbuf_AddText ("rt_mode 1\n");
	if (COM_CheckParm ("-dxr"))
		Cbuf_AddText ("rt_mode 2\n");
	if ((i = COM_CheckParm ("-rtscale")) && i < com_argc-1)
		Cbuf_AddText (va ("rt_scale %s\n", com_argv[i+1]));
	if (COM_CheckParm ("-rtlog"))
		Cbuf_AddText ("rt_log 1\n");
	if (COM_CheckParm ("-fgprobe") || COM_CheckParm ("-fgprobewait"))
		Cbuf_AddText ("rt_fg_probe 1\n");
	if (COM_CheckParm ("-nothreads"))
		RT_ThreadsInit (1);

	rt_initialized = 1;
	Con_Printf ("RTQuake ray tracing initialized (%s, %i threads)\n", cpu_features, RT_ThreadCount ());
}

void RT_Shutdown (void)
{
	if (!rt_initialized)
		return;
#ifdef RTQUAKE_HAS_DXR
	if (RT_BACKEND_RUNS ())
		DXR_Shutdown ();
#ifdef _WIN32
	NR_Shutdown ();		// the neural rendering daemon this game started ends with it
#endif
#endif
	RT_CPUShutdown ();
	RT_SceneShutdown ();
	RT_ThreadsShutdown ();
	rt_initialized = 0;
}

void RT_NewMap (void)
{
	double	t0 = Sys_FloatTime ();

	if (!rt_initialized || !cl.worldmodel)
		return;
	RT_SceneNewMap ();
#ifdef RTQUAKE_HAS_DXR
	if (RT_BACKEND_RUNS ())
		DXR_NewMap ();
#endif
	Con_Printf ("RT: scene built in %.0f ms (%i tris, %i lights, %i materials)\n", (Sys_FloatTime () - t0) * 1000.0,
		rt_scene.world_mesh >= 0 ? rt_scene.meshes[rt_scene.world_mesh]->numtris : 0, rt_scene.numstaticlights, rt_scene.nummats);
}

void RT_ViewChanged (void)
{
}

qboolean RT_Active (void)
{
	return rt_initialized && rt_scene.loaded && rt_mode.value > 0 && cl.worldmodel != NULL;
}

// Images the Direct3D 12 backend has handed to the display so far: frames and the
// frames generated between them (rt_fg).  A timed demo counts the frames it renders;
// this is what it puts on the screen.
int RT_ImagesPresented (void)
{
#ifdef RTQUAKE_HAS_DXR
	return DXR_ImagesPresented ();
#else
	return 0;
#endif
}

//============================================================================
// per frame
//============================================================================
static void setup_camera (void)
{
	rt_camera_t	*c = &rt_scene.cam;
	vec3_t		f, r, u;

	rt_scene.prevcam = rt_scene.cam;
	AngleVectors (r_refdef.viewangles, f, r, u);
	c->org[0] = r_refdef.vieworg[0]; c->org[1] = r_refdef.vieworg[1]; c->org[2] = r_refdef.vieworg[2];
	c->forward[0] = f[0]; c->forward[1] = f[1]; c->forward[2] = f[2];
	c->right[0] = r[0]; c->right[1] = r[1]; c->right[2] = r[2];
	c->up[0] = u[0]; c->up[1] = u[1]; c->up[2] = u[2];
	c->tanx = tanf (r_refdef.fov_x * 0.5f * RT_PI / 180.0f);
	c->tany = tanf (r_refdef.fov_y * 0.5f * RT_PI / 180.0f);
	c->vx = r_refdef.vrect.x;
	c->vy = r_refdef.vrect.y;
	c->vw = r_refdef.vrect.width;
	c->vh = r_refdef.vrect.height;
	c->znear = 4.0f;
	if (c->w == 0) { c->w = c->vw; c->h = c->vh; }
	if (rt_scene.prevcam.w == 0)
		rt_scene.prevcam = *c;
}

// The backend that runs has changed (rt/rt_gpu.c: rt_api, a backend that could not be
// started): whatever ran is forgotten, and the next frame switches to its renderer anew.
void RT_GpuSwitched (void)
{
	rt_active_mode = 0;
	rt_dxr_failed = 0;
}

#ifdef RTQUAKE_HAS_DXR
// A backend that presents every frame (Metal on macOS, Vulkan with rt_api 1), whatever
// renders it, and lives as long as the window does (VID_Init or RT_GpuEnsure starts it).
// A change of mode only says what the 3D view is made of.
static void switch_mode_presenting (int want)
{
	if (want == 4 && !DXR_CanDraw ())
	{
		// (the software rasterizer draws the next frame: rt_mode 0 is not a mode of RT_RenderView)
		Con_Printf ("RT: the %s rasterizer is unavailable, falling back to the software rasterizer\n", RT_GpuApiName ());
		Cvar_SetValue ("rt_mode", 0);
		want = 0;
	}
	if (want == 2 && (rt_dxr_failed || !DXR_CanTrace ()))
	{
		if (!rt_dxr_failed)
			Con_Printf ("RT: %s unavailable, falling back to the CPU tracer\n", gpu_tracer_name ());
		rt_dxr_failed = 1;
		Cvar_SetValue ("rt_mode", 1);
		want = 1;
	}
	if (want == rt_active_mode)
		return;
	if (RT_GPU_VIEW (want))
		DXR_NewMap ();		// the tracer and the rasterizer start from an empty scene
	rt_active_mode = want;
	rt_scene.cpu_bvh = (want == 1);
	if (want == 1)
		RT_BuildMissingBVHs ();
}
#endif

static void switch_mode (int want)
{
#ifdef RTQUAKE_HAS_DXR
	if (RT_GpuPresentsAll ())
	{
		switch_mode_presenting (want);
		return;
	}
#endif
#ifdef RTQUAKE_HAS_DXR
	// rt_fg wants a swap chain of the other kind than the backend has (two images a
	// frame, or up to four): the backend starts again, as when the mode changes
	if (RT_BACKEND_MODE (rt_active_mode) && RT_BACKEND_MODE (want) && DXR_NeedsRestart ())
	{
		DXR_Shutdown ();
		vid_rt_present = NULL;
		rt_active_mode = 0;
	}
#endif
	if (want == rt_active_mode)
		return;
#ifdef RTQUAKE_HAS_DXR
	if (RT_BACKEND_MODE (rt_active_mode) && !RT_BACKEND_MODE (want))
	{
		DXR_Shutdown ();
		vid_rt_present = NULL;
	}
	if (RT_BACKEND_MODE (want))
	{
		qboolean running = RT_BACKEND_MODE (rt_active_mode);	// (the backend keeps running)
		if (!running && (rt_dxr_failed || !DXR_Init (mainwindow, vid.width, vid.height)))
		{
			if (!rt_dxr_failed)
				Con_Printf (want == 2 ? "RT: DirectX Raytracing unavailable, falling back to the CPU tracer\n"
					: want == 4 ? "RT: the Direct3D 12 backend is unavailable, the software rasterizer draws rt_mode 3\n"
					: "RT: the Direct3D 12 backend is unavailable, rt_fsr has no effect\n");
			rt_dxr_failed = 1;
			if (want == 2)
			{
				Cvar_SetValue ("rt_mode", 1);
				want = 1;
			}
			else
				want = 0;
		}
		else
		{
			if (!running)
				vid_rt_present = DXR_Present;
			if (want == 4 && !DXR_CanDraw ())
			{
				// (without its pipelines the software rasterizer draws from the next frame on)
				Con_Printf ("RT: the Direct3D 12 rasterizer is unavailable, falling back to the software rasterizer\n");
				Cvar_SetValue ("rt_mode", 0);
				DXR_Shutdown ();
				vid_rt_present = NULL;
				want = 0;
			}
			else if (RT_GPU_VIEW (want))
				DXR_NewMap ();		// the tracer and the rasterizer start from an empty scene
		}
	}
#else
	if (want == 2)
	{
		Con_Printf ("RT: this build has no DXR backend, using the CPU tracer\n");
		Cvar_SetValue ("rt_mode", 1);
		want = 1;
	}
	if (want == 3)
		want = 0;
#endif
	rt_active_mode = want;
	rt_scene.cpu_bvh = (want == 1);
	if (want == 1)
		RT_BuildMissingBVHs ();
}

// what the presentation applies on top of the traced image: the classic
// underwater screen warp and the palette color shift (water tint, damage,
// bonus and powerup flashes), both taken from the engine's state
static void setup_presentation (void)
{
	int		i, k;
	float	s[3] = {1, 1, 1}, a[3] = {0, 0, 0};

	rt_scene.warp = (r_waterwarp.value > 0 && r_viewleaf && r_viewleaf->contents <= CONTENTS_WATER);
	rt_scene.warp_phase = (float)(cl.time * 20.0);		// SPEED of D_WarpScreen
	// the same sequential blend V_UpdatePalette applies to the palette:
	// c += percent * (dest - c) / 256 for every shift
	for (i=0 ; i<NUM_CSHIFTS ; i++)
	{
		float p = cl.cshifts[i].percent / 256.0f;
		if (p <= 0)
			continue;
		if (p > 1) p = 1;
		for (k=0 ; k<3 ; k++)
		{
			s[k] *= 1.0f - p;
			a[k] = a[k] * (1.0f - p) + cl.cshifts[i].destcolor[k] * p;
		}
	}
	for (k=0 ; k<3 ; k++)
	{
		rt_scene.blend_scale[k] = s[k];
		rt_scene.blend_add[k] = a[k] / 255.0f;
	}
}

// The 3D view of the 8-bit buffer becomes see-through (index 255) for the view the backend
// puts under it.  Only the rows that something was drawn into since the last fill are filled
// again (vid_rowdrawn: the 2D layer of the frame before, the software renderer's view): the
// others are see-through still.  The rows filled are marked for the backend, which uploads
// only the rows that changed (vid_rowdirty); at 3840x2160 the whole fill and the whole upload
// were 8 MB each a frame.
static void fill_overlay (void)
{
	static vrect_t	last;
	int		y, x0 = r_refdef.vrect.x, y0 = r_refdef.vrect.y, w = r_refdef.vrect.width, h = r_refdef.vrect.height;
	byte	*row = vid.buffer + y0 * vid.rowbytes + x0;
	// every row: where no marks are kept, for a view of another place or size, and for the
	// interleaved views of lcd_x (whose rows are not those of the buffer)
	qboolean all = !vid_rowdrawn || !vid_rowdirty || x0 != last.x || y0 != last.y || w != last.width || h != last.height
		|| vid.rowbytes != vid.width;

	for (y=0 ; y<h ; y++, row += vid.rowbytes)
	{
		if (!all && !vid_rowdrawn[y0 + y])
			continue;
		memset (row, 255, w);
		if (vid_rowdirty && y0 + y < (int)vid.height)
			vid_rowdirty[y0 + y] = 1;
	}
	if (vid_rowdrawn && vid_rowdirty)
	{
		if (all)
			memset (vid_rowdirty, 1, vid.height);
		memset (vid_rowdrawn, 0, vid.height);
	}
	last.x = x0;
	last.y = y0;
	last.width = w;
	last.height = h;
}

static void draw_stats (void)
{
	char	line[128];
	int		y = r_refdef.vrect.y + 8, x = r_refdef.vrect.x + 8;
	const rt_stats_t *s = &rt_scene.stats;

	if (rt_showstats.value <= 0)
		return;
	if (host_timing.valid)
	{
		// the frame as a whole (host.c): frames and ticks of the game logic a second, the
		// logic's time a tick, the time of the frame's rendering and presenting
		sprintf (line, "%.0f fps, logic %.0f ticks/s %.2fms, render %.2fms, %.0f%% busy",
			host_timing.fps, host_timing.tps, host_timing.tick_ms, host_timing.render_ms, host_timing.busy * 100.0);
		line[(vid.width - x) / 8 < (int)sizeof(line) - 1 ? (vid.width - x) / 8 : (int)sizeof(line) - 1] = 0;
		Draw_String (x, y, line); y += 8;
	}
#ifdef RTQUAKE_HAS_DXR
	if (rt_active_mode == 3)
	{
		// rasterizer through the upscaler: GPU times of the upload, the upscaler
		// (with whatever hooks its dispatch) and the composite
		sprintf (line, "%s %s %ix%i", s->isa ? s->isa : "rasterizer", DXR_AdapterName (), rt_scene.cam.w, rt_scene.cam.h);
		Draw_String (x, y, line); y += 8;
		sprintf (line, "upload %.1fms upscaler %.1fms composite %.1fms", s->trace_ms, s->denoise_ms, s->present_ms);
		Draw_String (x, y, line); y += 8;
		if (rt_nr.value > 0)
		{
			sprintf (line, "neural rendering %.1fms%s", s->nr_ms, nr_tag ());
			Draw_String (x, y, line); y += 8;
		}
		if (rt_fg.value > 0)
		{
			strcpy (line, "frame generation ");
			DXR_FrameGenInfo (line + strlen (line), (int)(sizeof(line) - strlen (line)));
			line[(vid.width - x) / 8 < (int)sizeof(line) - 1 ? (vid.width - x) / 8 : (int)sizeof(line) - 1] = 0;
			Draw_String (x, y, line);
		}
		return;
	}
	if (rt_active_mode == 4)
	{
		// the backend's rasterizer: nothing is traced, so there are no rays, samples or bounces to report
		sprintf (line, "%s %s%s%s %ix%i", s->isa ? s->isa : "rasterizer", DXR_AdapterName (), rt_fsr.value > 0 ? " + " : "", rt_fsr.value > 0 ? gpu_upscaler_name () : "", rt_scene.cam.w, rt_scene.cam.h);
		Draw_String (x, y, line); y += 8;
		sprintf (line, "scene %.1fms draw %.1fms composite %.1fms GPU wait %.1fms inst %i", s->scene_ms, s->trace_ms, s->present_ms, s->wait_ms, s->instances);
		Draw_String (x, y, line); y += 8;
	}
	else if (rt_active_mode == 2)
		sprintf (line, "%s %s %s%s%s", s->isa ? s->isa : "DXR", rt_pathtrace.value > 0 ? "path tracing" : "ray tracing", DXR_AdapterName (), rt_fsr.value > 0 ? " + " : "", rt_fsr.value > 0 ? gpu_upscaler_name () : "");
	else
#endif
		sprintf (line, "CPU %s %s x%i threads, %ix%i", rt_pathtrace.value > 0 ? "path tracing" : "ray tracing", s->isa ? s->isa : "", s->threads, rt_scene.cam.w, rt_scene.cam.h);
	if (rt_active_mode != 4)
	{
		Draw_String (x, y, line); y += 8;
		if (rt_active_mode == 2)		// (the CPU waited for the GPU's frame before last, not part of the scene)
			sprintf (line, "scene %.1fms trace %.1fms denoise %.1fms GPU wait %.1fms rays %.2fM", s->scene_ms, s->trace_ms, s->denoise_ms, s->wait_ms, s->rays / 1e6);
		else
			sprintf (line, "scene %.1fms trace %.1fms denoise %.1fms rays %.2fM", s->scene_ms, s->trace_ms, s->denoise_ms, s->rays / 1e6);
		Draw_String (x, y, line); y += 8;
		sprintf (line, "inst %i lights %i spp %i bounces %i", s->instances, rt_scene.numlights, s->frame_spp, (int)rt_bounces.value);
		Draw_String (x, y, line); y += 8;
	}
#ifdef RTQUAKE_HAS_DXR
	if (rt_nr.value > 0 && RT_GPU_VIEW (rt_active_mode))
	{
		sprintf (line, "neural rendering %.1fms%s", s->nr_ms, nr_tag ());
		Draw_String (x, y, line); y += 8;
	}
	if (rt_fg.value > 0 && RT_GPU_VIEW (rt_active_mode))
	{
		strcpy (line, "frame generation ");
		DXR_FrameGenInfo (line + strlen (line), (int)(sizeof(line) - strlen (line)));
		line[(vid.width - x) / 8 < (int)sizeof(line) - 1 ? (vid.width - x) / 8 : (int)sizeof(line) - 1] = 0;
		Draw_String (x, y, line);
	}
#endif
}

//============================================================================
// software rasterizer through the upscaler (rt_mode 0 with rt_fsr 1)
//
// The classic renderer draws the 3D view as always.  Afterwards the viewport's
// palette indices and z-buffer are handed to the Direct3D 12 backend, which
// turns them into color, depth and motion vectors, runs the upscaler on them
// and presents the result under the 2D layer exactly like a traced frame (the
// viewport of the 8-bit buffer is filled with the see-through index).  The
// underwater warp and the palette color shift are applied by the presentation,
// as for the tracers, so the software warp stays off (r_upscaled).
//============================================================================
static byte				*raster_color;		// palette indices of the viewport
static unsigned short	*raster_zcodes;		// z codes of the viewport, see RT_RasterView
static short			*raster_zpre;		// z-buffer of the viewport before the weapon model was drawn
static byte				*raster_weapon;		// 1 where the weapon model was drawn
static int				raster_alloc;		// pixels the buffers hold
static int				raster_weapon_valid;	// raster_weapon belongs to the current frame

static qboolean raster_buffers (int n)
{
	if (n <= raster_alloc)
		return true;
	free (raster_color); free (raster_zcodes); free (raster_zpre); free (raster_weapon);
	raster_color = (byte *)malloc (n);
	raster_zcodes = (unsigned short *)malloc (n * sizeof(unsigned short));
	raster_zpre = (short *)malloc (n * sizeof(short));
	raster_weapon = (byte *)malloc (n);
	if (!raster_color || !raster_zcodes || !raster_zpre || !raster_weapon)
	{
		raster_alloc = 0;
		return false;
	}
	raster_alloc = n;
	return true;
}

// Called while a frame of the rasterizer is set up (R_SetupFrame): selects the
// path for this frame and returns true when the view will go through the
// upscaler.  rt_fsr 0 leaves whatever presents the rasterizer alone.
qboolean RT_RasterUpscaled (void)
{
	if (rt_initialized)
		RT_GpuEnsure ();		// (rt_api: the Vulkan backend presents the rasterizer's frames as well)
	if (RT_GpuPresentsAll ())
	{
		// a backend that presents every frame needs no upscaler to take the rasterizer's
		// view: neural rendering and frame generation ask for it as well
		if (!rt_initialized || !cl.worldmodel || rt_mode.value > 0 || (rt_fsr.value <= 0 && rt_nr.value <= 0 && rt_fg.value <= 0))
		{
			if (rt_active_mode == 3)
				switch_mode (0);
			return false;
		}
	}
	else if (!rt_initialized || !cl.worldmodel || rt_mode.value > 0 || (rt_fsr.value <= 0 && !nr_in_d3d12_frames ()))
		return false;
	if (rt_dxr_failed)
	{
		// no Direct3D 12 device (any more): the rasterizer presents with GDI again
		if (rt_active_mode == 3)
			switch_mode (0);
		return false;
	}
	switch_mode (3);
	return rt_active_mode == 3;
}

static qboolean raster_active (void)
{
	return r_upscaled && rt_active_mode == 3 && r_refdef.vrect.width >= 32 && r_refdef.vrect.height >= 32
		&& raster_buffers (r_refdef.vrect.width * r_refdef.vrect.height);
}

// The weapon model moves with the camera, so its pixels must not get the
// motion of a world point at their depth: the z-buffer of the viewport is
// compared before and after the model is drawn.
void RT_RasterBeforeViewModel (void)
{
	int		y, vw = r_refdef.vrect.width, vh = r_refdef.vrect.height;

	raster_weapon_valid = 0;
	if (!raster_active ())
		return;
	for (y=0 ; y<vh ; y++)
		memcpy (raster_zpre + y * vw, d_pzbuffer + (r_refdef.vrect.y + y) * d_zwidth + r_refdef.vrect.x, vw * sizeof(short));
	raster_weapon_valid = 1;
}

void RT_RasterAfterViewModel (void)
{
	int		x, y, vw = r_refdef.vrect.width, vh = r_refdef.vrect.height;

	if (!raster_weapon_valid)
		return;
	for (y=0 ; y<vh ; y++)
	{
		const short *z = d_pzbuffer + (r_refdef.vrect.y + y) * d_zwidth + r_refdef.vrect.x;
		const short *pre = raster_zpre + y * vw;
		byte *w = raster_weapon + y * vw;
		for (x=0 ; x<vw ; x++)
			w[x] = z[x] != pre[x];
	}
}

// Called after the rasterizer drew the 3D view.  The z-buffer holds 1/z * 0x8000
// (negative for the background, which r_upscaled also makes of the sky); the
// backend gets it as codes: low 15 bits = that value (0 = infinitely far),
// bit 15 = weapon model.
void RT_RasterView (void)
{
#ifdef RTQUAKE_HAS_DXR
	int		x, y, vx = r_refdef.vrect.x, vy = r_refdef.vrect.y, vw = r_refdef.vrect.width, vh = r_refdef.vrect.height;

	if (!raster_active ())
	{
		if (RT_GpuPresentsAll ())
			DXR_RenderSoftFrame ();		// the backend presents the rasterizer's own image as a frame
		return;
	}
	for (y=0 ; y<vh ; y++)
	{
		const short *z = d_pzbuffer + (vy + y) * d_zwidth + vx;
		const byte *w = raster_weapon_valid ? raster_weapon + y * vw : NULL;
		unsigned short *out = raster_zcodes + y * vw;

		memcpy (raster_color + y * vw, vid.buffer + (vy + y) * vid.rowbytes + vx, vw);
		for (x=0 ; x<vw ; x++)
		{
			unsigned short code = z[x] > 0 ? (unsigned short)z[x] : 0;
			if (w && w[x])
				code |= 0x8000;
			out[x] = code;
		}
	}
	raster_weapon_valid = 0;

	setup_camera ();
	setup_presentation ();
	if (!DXR_RenderRasterFrame (raster_color, raster_zcodes, vw, vh))
	{
		if (!DXR_Available ())
			rt_dxr_failed = 1;		// the device was lost; the tracer falls back as well
		if (RT_GpuPresentsAll ())
			DXR_RenderSoftFrame ();
		return;		// the 8-bit frame is presented as it is
	}
	rt_scene.framecount++;
	vid_rt_active = 1;
	fill_overlay ();
	draw_stats ();
	if (rt_log.value > 0 && (rt_scene.framecount % 20) == 1)
	{
		Con_Printf ("RT frame %i: rasterizer %ix%i through the upscaler, upload %.1f ms, upscaler %.1f ms, composite %.1f ms\n",
			rt_scene.framecount, vw, vh, rt_scene.stats.trace_ms, rt_scene.stats.denoise_ms, rt_scene.stats.present_ms);
		if (rt_nr.value > 0)
			Con_Printf ("RT frame %i: neural rendering %.1f ms\n", rt_scene.framecount, rt_scene.stats.nr_ms);
	}
#endif
}

void RT_RenderView (void)
{
	double	t0, t1;
	int		want = (int)rt_mode.value;

	if (want < 0) want = 0;
	RT_GpuEnsure ();		// (rt_api: the Vulkan backend is started or stopped between two frames)
#ifdef RTQUAKE_HAS_DXR
	// rt_mode 3: the GPU backend's rasterizer (4 among the modes that are running): Metal's,
	// Vulkan's, or the standard graphics pipeline of Direct3D 12
	if (want > 3) want = 3;
	if (want == 3) want = 4;
#else
	if (want > 2) want = 2;
#endif
	switch_mode (want);
	if (rt_active_mode == 0)
		return;

	if (rt_threads.value != RT_ThreadCount () && rt_threads.value > 0)
		RT_ThreadsInit ((int)rt_threads.value);
	select_kernels ();

	t0 = Sys_FloatTime ();
	setup_camera ();
	setup_presentation ();
	RT_LightsFrame ();
	rt_scene.statics = (rt_active_mode == 4);	// the rasterizer shows the static entities, as the software renderer does
	// Quake's flames as volumes: a backend that draws them, and a view it makes itself
	rt_scene.flames = rt_flame.value > 0 && rt_gpu_flames && RT_GPU_VIEW (rt_active_mode);
	RT_FlameBeginFrame ();
	RT_SceneBuildFrame ();
	RT_FlameLightsFrame ();
	RT_FlameEndFrame ();
	t1 = Sys_FloatTime ();
	rt_scene.stats.scene_ms = (t1 - t0) * 1000.0;
	rt_scene.framecount++;
	rt_scene.stats.meshes_built = 0;

#ifdef RTQUAKE_HAS_DXR
	if (rt_active_mode == 4)
		DXR_RenderDrawnFrame ();
	else
#endif
	if (rt_active_mode == 2)
	{
#ifdef RTQUAKE_HAS_DXR
		DXR_RenderFrame ();
		if (!DXR_Available ())
		{
			// the device was lost: fall back to the CPU tracer from the next frame on
			rt_dxr_failed = 1;
			Cvar_SetValue ("rt_mode", 1);
		}
#endif
	}
	else
	{
		RT_CPURender ();
#ifdef RTQUAKE_HAS_DXR
		if (RT_GpuPresentsAll ())
			DXR_RenderCpuFrame ();		// the backend presents the CPU tracer's image as well
#endif
	}

	vid_rt_active = 1;
	fill_overlay ();
	draw_stats ();

	if (rt_log.value > 0 && rt_scene.framecount == 30)
	{
		int i;
		for (i=0 ; i<rt_scene.numinsts ; i++)
		{
			const rt_instance_t *in = &rt_scene.insts[i];
			const rt_mesh_t *mesh = rt_scene.meshes[in->mesh];
			int nl = in->lightlist >= 0 ? rt_scene.lightlist_data[in->lightlist] : -1;
			Con_Printf ("RT inst %i: mesh %i (%s, %i tris, flags %i) mask %x ent %i lights %i xf [%.2f %.2f %.2f | %.1f] [%.2f %.2f %.2f | %.1f] [%.2f %.2f %.2f | %.1f] bbox (%.0f %.0f %.0f)-(%.0f %.0f %.0f)\n",
				i, in->mesh, mesh->model ? mesh->model->name : "-", mesh->numtris, mesh->flags, in->mask, in->entity, nl,
				in->xform[0][0], in->xform[0][1], in->xform[0][2], in->xform[0][3],
				in->xform[1][0], in->xform[1][1], in->xform[1][2], in->xform[1][3],
				in->xform[2][0], in->xform[2][1], in->xform[2][2], in->xform[2][3],
				in->bmin[0], in->bmin[1], in->bmin[2], in->bmax[0], in->bmax[1], in->bmax[2]);
		}
	}
	if (rt_log.value > 0 && (rt_scene.framecount % 20) == 1)
	{
		Con_Printf ("RT frame %i: scene %.1f ms, trace %.1f ms, denoise %.1f ms, present %.1f ms, GPU wait %.1f ms, %.2fM rays, %i inst, %i lights, %i particles (%s, %i threads, %ix%i)\n",
			rt_scene.framecount, rt_scene.stats.scene_ms, rt_scene.stats.trace_ms, rt_scene.stats.denoise_ms, rt_scene.stats.present_ms,
			RT_GPU_VIEW (rt_active_mode) ? rt_scene.stats.wait_ms : 0.0,
			rt_scene.stats.rays / 1e6, rt_scene.numinsts, rt_scene.numlights, RT_CountParticles (), rt_scene.stats.isa ? rt_scene.stats.isa : "-", rt_scene.stats.threads, rt_scene.cam.w, rt_scene.cam.h);
		if (rt_nr.value > 0 && RT_GPU_VIEW (rt_active_mode))
			Con_Printf ("RT frame %i: neural rendering %.1f ms\n", rt_scene.framecount, rt_scene.stats.nr_ms);
	}
}
