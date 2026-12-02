/*
Copyright (C) 1996-1997 Id Software, Inc.
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.

See the GNU General Public License for more details.
*/
// vid_menu.c -- the Video Options menu of RTQuake (Options, Video Options).
//
// Everything about the picture that has a console variable can be set here while
// the game runs: the display and its mode, the view, which renderer draws it and
// how, the light, the effects, neural rendering and frame generation, the
// software rasterizer's own settings, and the diagnostics (statistics, debug
// views, the logs: what -condebug, -rtlog, -fgprobe and -stdout switch on for a
// whole run).  The menu is a table: a page is a list of items, an item names its
// variable and says how it is changed (on and off, one of a few named values, a
// number in a range, a bit of a number), and one piece of code draws and changes
// all of them.  An item whose variable this build does not have is left out, so
// the table is the same for every build.  A new variable gets a line in its page.
//
// Keys: up and down choose an item, left and right change it, Enter switches or
// runs it, Page Up and Page Down (or left and right on the title) turn the page,
// Home and End go to the first and the last item, Escape goes back to the options.

#ifdef RTQUAKE_HAS_RT
#include "rt/rt_local.h"		// (the scene, for the fog; it includes quakedef.h, which has no guard)
#else
#include "quakedef.h"
#endif
#ifdef _WIN32
#include "winquake.h"
#else
#include "mac/macquake.h"
#endif

extern void M_Print (int cx, int cy, char *str);
extern void M_PrintWhite (int cx, int cy, char *str);
extern void M_DrawCharacter (int cx, int line, int num);
extern void M_DrawPic (int x, int y, qpic_t *pic);
extern void M_Menu_Options_f (void);
extern cvar_t	v_gamma;

//============================================================================
// the table
//============================================================================
enum { VMI_TOGGLE, VMI_CHOICE, VMI_RANGE, VMI_BIT, VMI_CUSTOM, VMI_ACTION, VMI_TEXT };

// where an item is shown
#define VMW_ALL		0
#define VMW_MAC		1		// the macOS build (Metal)
#define VMW_WIN		2		// the Windows builds (Direct3D 12, Vulkan)
#ifdef _WIN32
#define VMW_HERE	VMW_WIN
#else
#define VMW_HERE	VMW_MAC
#endif

#define VMF_ZERO_MAX	1	// a value of 0 stands for the largest one
#define VMF_ZERO_AUTO	2	// 0 is shown as "auto"
#define VMF_CONSOLE		4	// what the action prints is read in the console: it comes down

typedef struct menuitem_s
{
	int			kind;
	int			where;
	int			flags;
	char		*label;				// at most 20 characters
	char		*name;				// the console variable (or what the help line calls the item)
	float		lo, hi, step;		// VMI_RANGE (and the slider of a VMI_CUSTOM); VMI_BIT: lo is the bit
	char		*choices;			// VMI_CHOICE: "value=name|value=name"
	char		*help;				// up to two lines of 38 characters
	float		(*get) (void);		// VMI_CUSTOM
	void		(*set) (int dir);	// VMI_CUSTOM, and a VMI_ACTION that is a function
	char		*(*text) (void);	// VMI_CUSTOM, VMI_TEXT: the value as text
	char		*command;			// VMI_ACTION
} menuitem_t;

#define VM_TOGGLE(where, label, name, help)					{ VMI_TOGGLE, where, 0, label, name, 0, 1, 1, NULL, help, NULL, NULL, NULL, NULL }
#define VM_CHOICE(where, label, name, choices, help)			{ VMI_CHOICE, where, 0, label, name, 0, 0, 0, choices, help, NULL, NULL, NULL, NULL }
#define VM_RANGE(where, flags, label, name, lo, hi, step, help)	{ VMI_RANGE, where, flags, label, name, lo, hi, step, NULL, help, NULL, NULL, NULL, NULL }
#define VM_BIT(where, label, name, bit, help)					{ VMI_BIT, where, 0, label, name, bit, 0, 0, NULL, help, NULL, NULL, NULL, NULL }
#define VM_CUSTOM(where, label, name, lo, hi, get, set, text, help)	{ VMI_CUSTOM, where, 0, label, name, lo, hi, 0, NULL, help, get, set, text, NULL }
#define VM_ACTION(where, flags, label, command, help)			{ VMI_ACTION, where, flags, label, command, 0, 0, 0, NULL, help, NULL, NULL, NULL, command }
#define VM_ACTIONFN(where, label, name, fn, help)				{ VMI_ACTION, where, 0, label, name, 0, 0, 0, NULL, help, NULL, fn, NULL, NULL }
#define VM_TEXT(where, label, text, help)						{ VMI_TEXT, where, 0, label, "", 0, 0, 0, NULL, help, NULL, NULL, text, NULL }

typedef struct menupage_s
{
	char		*title;
	menuitem_t	*items;
	int			count;
} menupage_t;

#define VM_COUNT(a)	((int)(sizeof(a) / sizeof(a[0])))

//============================================================================
// items that are not a variable
//============================================================================

// --- brightness: the gamma of the palette, 1 (dark) to 0.5 (bright), as in the options ---
static float brightness_get (void)
{
	return (1.0f - v_gamma.value) / 0.5f;
}

static void brightness_set (int dir)
{
	float	g = v_gamma.value - dir * 0.05f;

	if (g < 0.5f) g = 0.5f;
	if (g > 1.0f) g = 1.0f;
	Cvar_SetValue ("gamma", g);
}

static char *onoff_text (float v)
{
	return v ? "on" : "off";
}

#ifdef RTQUAKE_HAS_RT
// --- fog: a saved override, or the density supplied by the map ---
static float fog_get (void)
{
	return rt_fog_override.value < 0 ? rt_scene.map_fog_density : rt_fog_override.value;
}

static void fog_set (int dir)
{
	float	d = fog_get () + dir * 0.01f;

	if (d < 0)
	{
		Cvar_Set ("rt_fog_override", "-1");
		return;
	}
	if (d > 1) d = 1;
	Cvar_Set ("rt_fog_override", va ("%.2f", d));
}

static char *fog_text (void)
{
	return rt_fog_override.value < 0 ? "map" : va ("%.2f", rt_fog_override.value);
}
#endif

// --- the video mode: chosen here, set and made by "Apply" (vid_restart) ---
// What the items show is the mode the game runs in when the menu comes up, whatever
// the saved variables say (the command line may have said otherwise).
static struct { int w, h; } vid_sizes[] =
{
	{640, 480}, {800, 600}, {960, 540}, {1024, 768}, {1280, 720}, {1280, 800}, {1440, 900}, {1600, 900},
	{1680, 1050}, {1920, 1080}, {1920, 1200}, {2560, 1440}, {2560, 1600}, {3024, 1890}, {3840, 2160},
	{0, 0}		// the display's own size
};
#define NUM_VID_SIZES	VM_COUNT (vid_sizes)

static int	pend_mode;				// 0 a window, 1 a fullscreen window, 2 the display for the game alone
static int	pend_stale;				// frames until the items show the mode that "Apply" has made
static int	pend_size;				// index into vid_sizes, or NUM_VID_SIZES: the size the game runs at
static int	pend_w, pend_h;			// ... which is this

#ifdef __APPLE__
#define VID_EXCLUSIVE()	MacVID_IsExclusive ()
#else
#define VID_EXCLUSIVE()	VID_IsExclusive ()
#endif

static void video_pending_reset (void)
{
	int		i;

	pend_mode = VID_EXCLUSIVE () ? 2 : (modestate == MS_WINDOWED ? 0 : 1);
	pend_w = vid.width;
	pend_h = vid.height;
	pend_size = NUM_VID_SIZES;
	for (i=0 ; i<NUM_VID_SIZES ; i++)
		if (vid_sizes[i].w == pend_w && vid_sizes[i].h == pend_h)
			pend_size = i;
}

static char *mode_text (void)
{
	return pend_mode == 2 ? "exclusive" : (pend_mode == 1 ? "fullscreen" : "window");
}

static void mode_set (int dir)
{
	pend_mode = (pend_mode + dir + 3) % 3;
}

static char *size_text (void)
{
	if (pend_size >= NUM_VID_SIZES)
		return va ("%ix%i", pend_w, pend_h);
	if (vid_sizes[pend_size].w == 0)
		return "the display's";
	return va ("%ix%i", vid_sizes[pend_size].w, vid_sizes[pend_size].h);
}

static void size_set (int dir)
{
	// (the size the game runs at is one more place in the list when it is none of the list's)
	int		n = NUM_VID_SIZES + 1;

	pend_size = (pend_size + dir + n) % n;
	if (pend_size == NUM_VID_SIZES)
	{
		int		i;
		for (i=0 ; i<NUM_VID_SIZES ; i++)
			if (vid_sizes[i].w == pend_w && vid_sizes[i].h == pend_h)
				pend_size = dir > 0 ? 0 : NUM_VID_SIZES - 1;		// it is in the list: no extra place
	}
}

static void video_apply (int dir)
{
	int		w = pend_size >= NUM_VID_SIZES ? pend_w : vid_sizes[pend_size].w;
	int		h = pend_size >= NUM_VID_SIZES ? pend_h : vid_sizes[pend_size].h;

	Cvar_Set ("vid_fullscreen", va ("%i", pend_mode));
	Cvar_Set ("vid_width", va ("%i", w));
	Cvar_Set ("vid_height", va ("%i", h));
	Cbuf_AddText ("vid_restart\n");
	// (what was asked for is not always what could be made: a display that has no such mode,
	// one that could not be taken for the game alone, the display's own size)
	pend_stale = 3;
}

//============================================================================
// the pages
//============================================================================
static menuitem_t page_display[] =
{
	VM_CUSTOM (VMW_ALL, "Video mode", "vid_fullscreen", 0, 0, NULL, mode_set, mode_text, "a window, a window over the whole\ndisplay, or the display for the game"),
	VM_CUSTOM (VMW_ALL, "Resolution", "vid_width, vid_height", 0, 0, NULL, size_set, size_text, "the size the game draws at; exclusive\nputs the display into that mode"),
	VM_CHOICE (VMW_ALL, "Refresh rate", "vid_refresh", "0=highest|24=24 Hz|30=30 Hz|50=50 Hz|60=60 Hz|100=100 Hz|120=120 Hz|144=144 Hz|240=240 Hz", "of the exclusive display's mode\n(the nearest the display has)"),
	VM_TOGGLE (VMW_MAC, "Pixel sized window", "vid_hidpi", "on a scaled (Retina) display: a window\nas many pixels large as the image"),
	VM_TOGGLE (VMW_WIN, "Pixel sized window", "vid_hidpi", "on a scaled display: a window as many\npixels large as the image (DPI aware)"),
	VM_ACTIONFN (VMW_ALL, "Apply video mode", "vid_restart", video_apply, "makes the window again with the mode,\nresolution and refresh rate above"),
	VM_TOGGLE (VMW_ALL, "Vertical sync", "vid_vsync", "frames wait for the display's refresh"),
	VM_CHOICE (VMW_ALL, "Max frame rate", "host_maxfps", "72=72 (classic)|100=100|120=120|144=144|165=165|200=200|240=240|250=250|360=360|500=500|1000=1000|0=no limit", "frames a second at most; above 72 the\ngame logic keeps its own 72 Hz clock"),
	VM_CHOICE (VMW_WIN, "Immediate flips", "vid_tearing", "-1=auto|0=off|1=on", "tearing with vertical sync off; read\nwhen the GPU backend starts"),
	VM_CUSTOM (VMW_ALL, "Brightness", "gamma", 0, 1, brightness_get, brightness_set, NULL, "of the palette: the 2D layer and the\nsoftware rasterizer"),
	VM_RANGE (VMW_ALL, 0, "Screen size", "viewsize", 30, 120, 10, "the size of the 3D view; 110 and 120\ntake the status bar away"),
};

static menuitem_t page_view[] =
{
	VM_RANGE (VMW_ALL, 0, "Field of view", "fov", 50, 130, 5, "horizontal, in degrees"),
	VM_TOGGLE (VMW_ALL, "Crosshair", "crosshair", ""),
	VM_RANGE (VMW_ALL, 0, "Crosshair right", "cl_crossx", -160, 160, 1, "where the crosshair is, in pixels of\nthe 2D layer from the middle"),
	VM_RANGE (VMW_ALL, 0, "Crosshair down", "cl_crossy", -100, 100, 1, "where the crosshair is, in pixels of\nthe 2D layer from the middle"),
	VM_TOGGLE (VMW_ALL, "Weapon model", "r_drawviewmodel", "the weapon in the player's hand"),
	VM_TOGGLE (VMW_ALL, "Underwater warp", "r_waterwarp", "the view waves under water"),
	VM_TOGGLE (VMW_ALL, "Third person view", "chase_active", "the camera follows the player"),
	VM_RANGE (VMW_ALL, 0, "Camera back", "chase_back", 0, 400, 10, "third person: behind the player"),
	VM_RANGE (VMW_ALL, 0, "Camera up", "chase_up", -64, 128, 4, "third person: above the player"),
	VM_RANGE (VMW_ALL, 0, "Camera right", "chase_right", -128, 128, 4, "third person: beside the player"),
	VM_RANGE (VMW_ALL, 0, "View bob", "cl_bob", 0, 0.1f, 0.005f, "how far the view moves with the\nplayer's steps"),
	VM_RANGE (VMW_ALL, 0, "Bob cycle", "cl_bobcycle", 0.1f, 2, 0.05f, "seconds a step of the bob takes"),
	VM_RANGE (VMW_ALL, 0, "Bob up", "cl_bobup", 0.05f, 0.95f, 0.05f, "the part of a step the view rises in"),
	VM_RANGE (VMW_ALL, 0, "Strafe roll", "cl_rollangle", 0, 10, 0.5f, "degrees the view leans when the\nplayer moves sideways"),
	VM_RANGE (VMW_ALL, 0, "Roll speed", "cl_rollspeed", 50, 800, 50, "the sideways speed of the whole lean"),
	VM_RANGE (VMW_ALL, 0, "Damage kick pitch", "v_kickpitch", 0, 2, 0.1f, "how far a hit throws the view"),
	VM_RANGE (VMW_ALL, 0, "Damage kick roll", "v_kickroll", 0, 2, 0.1f, "how far a hit throws the view"),
	VM_RANGE (VMW_ALL, 0, "Damage kick time", "v_kicktime", 0.1f, 2, 0.1f, "seconds a hit throws the view for"),
	VM_RANGE (VMW_ALL, 0, "Idle sway", "v_idlescale", 0, 10, 0.5f, "the view sways by itself (levels and\ncycles below)"),
	VM_RANGE (VMW_ALL, 0, "Sway yaw level", "v_iyaw_level", 0, 2, 0.1f, ""),
	VM_RANGE (VMW_ALL, 0, "Sway roll level", "v_iroll_level", 0, 2, 0.1f, ""),
	VM_RANGE (VMW_ALL, 0, "Sway pitch level", "v_ipitch_level", 0, 2, 0.1f, ""),
	VM_RANGE (VMW_ALL, 0, "Sway yaw cycle", "v_iyaw_cycle", 0, 8, 0.25f, ""),
	VM_RANGE (VMW_ALL, 0, "Sway roll cycle", "v_iroll_cycle", 0, 8, 0.25f, ""),
	VM_RANGE (VMW_ALL, 0, "Sway pitch cycle", "v_ipitch_cycle", 0, 8, 0.25f, ""),
	VM_RANGE (VMW_ALL, 0, "View forward", "scr_ofsx", -32, 32, 1, "the eye is moved from where it is"),
	VM_RANGE (VMW_ALL, 0, "View right", "scr_ofsy", -32, 32, 1, "the eye is moved from where it is"),
	VM_RANGE (VMW_ALL, 0, "View up", "scr_ofsz", -32, 32, 1, "the eye is moved from where it is"),
	VM_TOGGLE (VMW_ALL, "No interpolation", "cl_nolerp", "things move in the server's steps"),
	VM_TOGGLE (VMW_ALL, "Smooth monster steps", "r_lerpmove", "monsters glide between the steps the\nserver moves them in, 10 a second"),
	VM_TOGGLE (VMW_ALL, "Smooth animation", "r_lerpmodels", "models blend from one animation frame\nto the next (10 frames a second)"),
	VM_RANGE (VMW_ALL, 0, "Message time", "scr_centertime", 0, 10, 0.5f, "seconds a message in the middle of\nthe view stays"),
	VM_RANGE (VMW_ALL, 0, "Message speed", "scr_printspeed", 1, 32, 1, "characters a second of the text\nbetween the episodes"),
};

static menuitem_t page_renderer[] =
{
	VM_CHOICE (VMW_MAC, "Renderer", "rt_mode", "0=software|1=CPU tracer|2=Metal tracing|3=Metal raster", "0 software rasterizer, 1 CPU tracer,\n2 GPU ray tracing, 3 GPU rasterizer"),
	VM_CHOICE (VMW_WIN, "Renderer", "rt_mode", "0=software|1=CPU tracer|2=GPU tracing|3=GPU raster", "1 CPU tracer, 2 GPU ray tracing, 3 GPU\nrasterizer (the graphics pipeline)"),
	VM_CHOICE (VMW_WIN, "Graphics API", "rt_api", "0=Direct3D 12|1=Vulkan", "Vulkan presents every frame; FSR and\nNeuralHub's DLSS 5: Direct3D 12"),
	VM_CHOICE (VMW_ALL, "Tracing", "rt_pathtrace", "0=ray tracing|1=path tracing", "direct light with shadows and the\nlightmaps, or paths with bounces"),
	VM_RANGE (VMW_ALL, VMF_ZERO_MAX, "GPU render scale", "rt_dxr_scale", 0.25f, 1, 0.05f, "render size of the GPU's view as a\nfraction of the 3D view"),
	VM_RANGE (VMW_ALL, 0, "CPU render scale", "rt_scale", 0.1f, 1, 0.05f, "render size of the CPU tracer"),
	VM_TOGGLE (VMW_MAC, "Upscaler (MetalFX)", "rt_fsr", "the view goes through MetalFX's\ntemporal scaler (also anti-aliasing)"),
	VM_TOGGLE (VMW_WIN, "Upscaler (FSR)", "rt_fsr", "the view goes through the AMD FSR\nupscaler"),
	VM_RANGE (VMW_ALL, 0, "Samples per pixel", "rt_spp", 1, 16, 1, "paths traced for every pixel"),
	VM_RANGE (VMW_ALL, 0, "Bounces", "rt_bounces", 0, 16, 1, "of a path (path tracing)"),
	VM_TOGGLE (VMW_ALL, "Denoiser", "rt_denoise", "the spatial filter of the tracers"),
	VM_TOGGLE (VMW_ALL, "Accumulation", "rt_accumulate", "frames are added up over time"),
	VM_TOGGLE (VMW_ALL, "Texture filter", "rt_texfilter", "bilinear instead of the nearest texel"),
	VM_RANGE (VMW_ALL, VMF_ZERO_AUTO, "CPU threads", "rt_threads", 0, 64, 1, "of the CPU tracer (auto: all cores)"),
#if !defined(_M_ARM64) && !defined(_M_ARM64EC) && !defined(__aarch64__)
	// (x64 only: the ARM64 builds always use NEON, and a value set there would carry
	// over to an x64 machine through a shared config.cfg)
	VM_CHOICE (VMW_WIN, "SIMD kernels", "rt_simd", "0=auto|1=SSE4|2=AVX2|3=AVX-512", "of the CPU tracer and its denoiser"),
#endif
	VM_CHOICE (VMW_WIN, "DXR variant", "rt_dxr_inline", "-1=auto|0=pipeline|1=inline", "raytracing pipeline or a compute\nshader with inline ray queries"),
};

static menuitem_t page_light[] =
{
	VM_RANGE (VMW_ALL, 0, "Exposure", "rt_exposure", 0.1f, 4, 0.05f, "brightness of the traced or drawn view"),
	VM_CHOICE (VMW_ALL, "Tone mapping", "rt_tonemap", "0=clamp|1=ACES|2=Reinhard", "how radiance becomes a color"),
	VM_RANGE (VMW_ALL, 0, "Light scale", "rt_lightscale", 0, 4, 0.1f, "of the map's lights"),
	VM_RANGE (VMW_ALL, 0, "Emissive", "rt_emissive", 0, 8, 0.1f, "of textures that emit"),
	VM_RANGE (VMW_ALL, 0, "Sun", "rt_sun", 0, 4, 0.1f, "of the map's sunlight"),
	VM_RANGE (VMW_ALL, 0, "Sky", "rt_sky", 0, 4, 0.1f, "brightness of the sky that is seen"),
	VM_RANGE (VMW_ALL, 0, "Sky light", "rt_skylight", 0, 4, 0.1f, "of the light that comes from the sky"),
	VM_RANGE (VMW_ALL, 0, "Lightmap indirect", "rt_lightmap_indirect", 0, 2, 0.05f, "ray tracing: indirect light taken\nfrom the lightmaps"),
	VM_TOGGLE (VMW_ALL, "Physical falloff", "rt_falloff", "inverse square instead of the map\ncompiler's formulas"),
	VM_RANGE (VMW_ALL, 0, "Shadowed lights", "rt_shadowlights", 0, 16, 1, "ray tracing: lights of a surface that\nget a shadow ray (on the GPU: up to 8)"),
	VM_TOGGLE (VMW_ALL, "Soft shadows", "rt_softshadows", "lights have a size"),
	VM_RANGE (VMW_ALL, 0, "Light candidates", "rt_maxlights", 1, 32, 1, "path tracing: lights looked at for\nevery sample"),
	VM_RANGE (VMW_ALL, 0, "Dynamic lights", "rt_dlights", 0, 4, 0.1f, "brightness of muzzle flashes,\nexplosions and rockets (0: none)"),
	VM_TOGGLE (VMW_ALL, "Light styles", "rt_lightstyles", "flickering and switched lights"),
	VM_TOGGLE (VMW_ALL, "Reflections", "rt_reflections", "ray tracing: liquids reflect and let\nlight through"),
	VM_CHOICE (VMW_ALL, "Flames", "rt_flame", "0=Quake's model|300=300 triangles|900=900 triangles|2000=2000 triangles", "fire of torches and braziers: the GPU\nviews make it a volume of light"),
	VM_TOGGLE (VMW_ALL, "Heat haze", "rt_flame_haze", "what is seen through a flame wavers"),
	VM_RANGE (VMW_ALL, 0, "Flame brightness", "rt_flame_bright", 0.25f, 3, 0.05f, "of the volumes of fire"),
};

static menuitem_t page_effects[] =
{
	VM_TOGGLE (VMW_ALL, "Weapon in the view", "rt_viewmodel", "of the tracers and the GPU rasterizer"),
	VM_RANGE (VMW_ALL, 0, "Particle size", "rt_particles", 0, 8, 0.25f, "0: no particles"),
	VM_RANGE (VMW_ALL, 0, "Particle opacity", "rt_particle_alpha", 0, 1, 0.05f, ""),
#ifdef RTQUAKE_HAS_RT
	VM_CUSTOM (VMW_ALL, "Fog density", "rt_fog_override", 0, 1, fog_get, fog_set, fog_text, "saved density; left past 0 restores\nthe map's own fog"),
#endif
};

static menuitem_t page_neural[] =
{
	VM_TOGGLE (VMW_MAC, "DLSS 5 neural render", "rt_nr", "the 3D view goes through NVIDIA's\nnetwork (the daemon)"),
	VM_TOGGLE (VMW_WIN, "DLSS 5 neural render", "rt_nr", "the 3D view goes through NVIDIA's\nnetwork (RTX: in the game; else a daemon)"),
	VM_TOGGLE (VMW_WIN, "NVIDIA runtime (RTX)", "rt_nr_ngx", "on an RTX card the network runs in the\ngame (nvngx_dlssnr.dll), no daemon"),
	VM_TOGGLE (VMW_WIN, "AMD matrix cores", "rt_nr_amd", "on a Radeon the network runs in the\ngame (rtquake_amdnr.dll), no daemon"),
	VM_TOGGLE (VMW_WIN, "AMD network beside", "rt_nr_async", "the network runs beside the next\nframe's tracing: faster, a frame late"),
	VM_RANGE (VMW_ALL, 0, "Network scale", "rt_nr_scale", 0.25f, 1, 0.05f, "size of the picture the network gets;\nits cost follows the pixels"),
	VM_RANGE (VMW_ALL, 0, "Network intensity", "rt_nr_intensity", 0, 2, 0.05f, "how much of the network's change is\napplied"),
	VM_CHOICE (VMW_MAC, "Network profile", "rt_nr_profile", "0=standard|1=natural|2=cinematic|3=neutral", ""),
	VM_CHOICE (VMW_WIN, "Network profile", "rt_nr_profile", "0=standard|1=natural|2=cinematic|3=neutral|4=hogwarts", "the style the network is asked for"),
	VM_RANGE (VMW_MAC, 0, "Network detail", "rt_nr_detail", 0, 8, 0.25f, "strength of the fine part of the\nchange"),
	VM_RANGE (VMW_WIN, 0, "Network detail", "rt_nr_detail", 0, 2, 0.05f, "strength of the fine part of the\nchange"),
	VM_TOGGLE (VMW_MAC, "Start the daemon", "rt_nr_autostart", "the game starts rtquake-nr when none\nis listening"),
	VM_TOGGLE (VMW_WIN, "Start the daemon", "rt_nr_autostart", "the game starts the daemon when none\nlistens (rtquake-nr.cmd)"),
	VM_CHOICE (VMW_ALL, "Frame generation", "rt_fg", "0=off|1=1 frame|2=up to 2|3=up to 3", "generated frames before every\nrendered one"),
	VM_TOGGLE (VMW_ALL, "DLSS frame generator", "rt_fg_dlss", "generated frames come from NVIDIA's\nnetwork instead of the game's"),
};

static menuitem_t page_classic[] =
{
	VM_RANGE (VMW_ALL, 0, "Mip level cap", "d_mipcap", 0, 3, 1, "the sharpest mip level that is used"),
	VM_RANGE (VMW_ALL, 0, "Mip scale", "d_mipscale", 0.25f, 4, 0.25f, "how soon coarser mip levels are used"),
	VM_TOGGLE (VMW_ALL, "Perspective spans 16", "d_subdiv16", "perspective every 16 pixels instead\nof 8"),
	VM_TOGGLE (VMW_ALL, "Parallel spans", "r_softthreads", "the textured spans are drawn on all\ncores (d_soft.c)"),
	VM_TOGGLE (VMW_ALL, "Fullbright", "r_fullbright", "no lightmaps"),
	VM_RANGE (VMW_ALL, 0, "Ambient light", "r_ambient", 0, 255, 8, "the least light of the lightmaps"),
	VM_TOGGLE (VMW_ALL, "Draw entities", "r_drawentities", ""),
	VM_TOGGLE (VMW_ALL, "Flat shading", "r_drawflat", "surfaces in one color each"),
	VM_TOGGLE (VMW_ALL, "Draw order", "r_draworder", "back to front"),
	VM_RANGE (VMW_ALL, 0, "Clear color", "r_clearcolor", 0, 255, 1, "palette index of what is not drawn"),
	VM_RANGE (VMW_ALL, 0, "Surface limit", "r_maxsurfs", 0, 262144, 8192, "0: the default; read when a map loads"),
	VM_RANGE (VMW_ALL, 0, "Edge limit", "r_maxedges", 0, 524288, 16384, "0: the default; read when a map loads"),
	VM_RANGE (VMW_ALL, 0, "Model detail base", "r_aliastransbase", 0, 1000, 50, "when models are drawn in full detail"),
	VM_RANGE (VMW_ALL, 0, "Model detail adjust", "r_aliastransadj", 0, 1000, 50, ""),
	VM_RANGE (VMW_ALL, 0, "Stereo eye distance", "lcd_x", 0, 16, 0.5f, "two views in alternate lines for LCD\nglasses: software rasterizer only"),
	VM_RANGE (VMW_ALL, 0, "Stereo eye angle", "lcd_yaw", 0, 8, 0.25f, "how far the two views turn inward"),
};

static menuitem_t page_debug[] =
{
	VM_TOGGLE (VMW_ALL, "Statistics on screen", "rt_showstats", "the renderer's times in the view"),
	VM_CHOICE (VMW_ALL, "Debug view", "rt_debug", "0=off|1=albedo|2=normals|3=light lists|4=lightmap|5=light|6=depth|7=instances", "what the tracers and the GPU\nrasterizer show instead of the view"),
	VM_TOGGLE (VMW_ALL, "Developer messages", "developer", "the console prints what is meant for\ndevelopers"),
	VM_TOGGLE (VMW_ALL, "Console log file", "con_debuglog", "the console is written to\nqconsole.log in the game directory"),
	VM_TOGGLE (VMW_ALL, "Renderer log", "rt_log", "-rtlog: a line about every twentieth\nframe in the console"),
	VM_TOGGLE (VMW_ALL, "Console to terminal", "con_stdout", "the console is echoed to the standard\noutput"),
	VM_TOGGLE (VMW_ALL, "Present probe", "rt_fg_probe", "-fgprobe: when images come on screen;\nsummed up when switched off"),
	VM_TOGGLE (VMW_ALL, "Host timings", "host_speeds", "once a second: frames, ticks and the\ntime of logic, rendering and sound"),
	VM_TOGGLE (VMW_ALL, "Rasterizer timings", "r_speeds", "software rasterizer"),
	VM_TOGGLE (VMW_ALL, "Rasterizer stages", "r_dspeeds", "software rasterizer"),
	VM_TOGGLE (VMW_ALL, "Time graph", "r_timegraph", "software rasterizer"),
	VM_RANGE (VMW_ALL, 0, "Time graph height", "r_graphheight", 2, 64, 2, "software rasterizer"),
	VM_TOGGLE (VMW_ALL, "Model statistics", "r_polymodelstats", "software rasterizer"),
	VM_TOGGLE (VMW_ALL, "Report surfaces", "r_reportsurfout", "surfaces the rasterizer had no room for"),
	VM_TOGGLE (VMW_ALL, "Report edges", "r_reportedgeout", "edges the rasterizer had no room for"),
	VM_TOGGLE (VMW_ALL, "Count surfaces", "r_numsurfs", "the most surfaces of a frame so far"),
	VM_TOGGLE (VMW_ALL, "Count edges", "r_numedges", "the most edges of a frame so far"),
	VM_CHOICE (VMW_ALL, "Network messages", "cl_shownet", "0=off|1=sizes|2=everything", "what arrives from the server"),
	VM_TOGGLE (VMW_ALL, "Slow frame mark", "showturtle", "a turtle when a frame takes long"),
	VM_TOGGLE (VMW_ALL, "Low memory mark", "showram", ""),
	VM_TOGGLE (VMW_ALL, "Pause mark", "showpause", ""),
	VM_RANGE (VMW_ALL, 0, "Console speed", "scr_conspeed", 100, 4000, 100, "how fast the console comes down"),
	VM_RANGE (VMW_ALL, 0, "Notify time", "con_notifytime", 0, 10, 0.5f, "seconds a console line stays at the\ntop of the view"),
	VM_BIT (VMW_ALL, "FG: shot generated", "rt_fg_debug", 1, "screenshots take a generated frame"),
	VM_BIT (VMW_ALL, "FG: ... the second", "rt_fg_debug", 32, "of the generated frames, with the\nline above"),
	VM_BIT (VMW_ALL, "FG: ... the third", "rt_fg_debug", 64, "of the generated frames, with the\nline above"),
	VM_BIT (VMW_ALL, "FG: pixel sources", "rt_fg_debug", 2, "generated frames show where their\npixels came from"),
	VM_BIT (VMW_ALL, "FG: mark generated", "rt_fg_debug", 4, "generated frames carry a white square"),
	VM_BIT (VMW_ALL, "FG: at any rate", "rt_fg_debug", 8, "frames are generated however fast the\nrenderer is"),
	VM_BIT (VMW_ALL, "FG: present twice", "rt_fg_debug", 16, "no generated frame: the frame itself\nis presented twice"),
	VM_ACTION (VMW_ALL, VMF_CONSOLE, "Renderer info", "rt_info", "prints the renderer's state into the\nconsole"),
	VM_ACTION (VMW_ALL, 0, "Screenshot", "rt_screenshot", "writes rtquakeNNN.png into the game\ndirectory"),
	VM_ACTION (VMW_ALL, 0, "Rebuild the scene", "rt_reload", "the tracers' scene is made again from\nthe map"),
	VM_ACTION (VMW_ALL, 0, "Go to console", "toggleconsole", ""),
};

static menupage_t pages[] =
{
	{ "Display", page_display, VM_COUNT (page_display) },
	{ "View", page_view, VM_COUNT (page_view) },
	{ "Renderer", page_renderer, VM_COUNT (page_renderer) },
	{ "Light", page_light, VM_COUNT (page_light) },
	{ "Effects", page_effects, VM_COUNT (page_effects) },
	{ "DLSS 5 and frames", page_neural, VM_COUNT (page_neural) },
	{ "Software rasterizer", page_classic, VM_COUNT (page_classic) },
	{ "Diagnostics", page_debug, VM_COUNT (page_debug) },
};
#define NUM_PAGES	VM_COUNT (pages)

//============================================================================
// the menu
//============================================================================
#define MENU_ROWS		14			// items on the screen at a time
#define MENU_ITEMS_Y	48			// (the line above them and the one below say that the list goes on)
#define MENU_LABEL_END	176			// labels end here
#define MENU_VALUE_X	196
#define MENU_MAX_ITEMS	64

static int	menu_page;
static int	menu_cursor = -1;		// -1: the title of the page
static int	menu_top;				// first item on the screen
static int	menu_lastframe = -100;	// host_framecount when the menu was last drawn

// the items of a page that this build has, in order
static int visible_items (menupage_t *page, menuitem_t **out)
{
	int		i, n = 0;

	for (i=0 ; i<page->count && n<MENU_MAX_ITEMS ; i++)
	{
		menuitem_t *it = &page->items[i];
		if (it->where != VMW_ALL && it->where != VMW_HERE)
			continue;
		if ((it->kind == VMI_TOGGLE || it->kind == VMI_CHOICE || it->kind == VMI_RANGE || it->kind == VMI_BIT) && !Cvar_FindVar (it->name))
			continue;
		out[n++] = it;
	}
	return n;
}

// the name of a value among an item's choices (NULL: it is none of them)
static char *choice_name (menuitem_t *it, float value, int *index, int *count)
{
	static char	name[32];
	char	*p = it->choices;
	int		i = 0, found = -1;

	name[0] = 0;
	while (*p)
	{
		float	v = (float)atof (p);
		char	*eq = strchr (p, '='), *end;

		if (!eq)
			break;
		end = strchr (eq, '|');
		if (!end)
			end = eq + strlen (eq);
		if (v == value && found < 0)
		{
			int len = (int)(end - eq - 1);
			if (len > (int)sizeof(name) - 1)
				len = (int)sizeof(name) - 1;
			memcpy (name, eq + 1, len);
			name[len] = 0;
			found = i;
		}
		i++;
		p = *end ? end + 1 : end;
	}
	if (index) *index = found;
	if (count) *count = i;
	return found >= 0 ? name : NULL;
}

// the value of an item's choice number n
static float choice_value (menuitem_t *it, int n)
{
	char	*p = it->choices;

	while (n > 0 && *p)
	{
		p = strchr (p, '|');
		if (!p)
			return 0;
		p++;
		n--;
	}
	return (float)atof (p);
}

static void set_number (char *name, float v)
{
	// (as few digits as say it: 0.35, not 0.350000)
	Cvar_Set (name, va ("%g", v));
}

static void item_change (menuitem_t *it, int dir)
{
	float	v;

	switch (it->kind)
	{
	case VMI_TOGGLE:
		set_number (it->name, Cvar_VariableValue (it->name) ? 0 : 1);
		break;

	case VMI_CHOICE:
		{
			int		index, count;

			choice_name (it, Cvar_VariableValue (it->name), &index, &count);
			if (count < 1)
				break;
			// (a value that is none of the choices goes to the first or the last of them)
			if (index < 0)
				index = dir > 0 ? 0 : count - 1;
			else
				index = (index + dir + count) % count;
			set_number (it->name, choice_value (it, index));
		}
		break;

	case VMI_RANGE:
		v = Cvar_VariableValue (it->name);
		if ((it->flags & VMF_ZERO_MAX) && v <= 0)
			v = it->hi;
		// (on the grid of the step, so that the value does not drift)
		v = it->lo + (float)floor ((v - it->lo) / it->step + 0.5) * it->step + dir * it->step;
		if (v < it->lo) v = it->lo;
		if (v > it->hi) v = it->hi;
		set_number (it->name, (float)floor (v * 1000.0 + 0.5) / 1000.0f);
		break;

	case VMI_BIT:
		set_number (it->name, (float)((int)Cvar_VariableValue (it->name) ^ (int)it->lo));
		break;

	case VMI_CUSTOM:
		if (it->set)
			it->set (dir);
		break;
	}
}

static void item_run (menuitem_t *it)
{
	if (it->kind != VMI_ACTION)
	{
		item_change (it, 1);
		return;
	}
	if (it->set)
		it->set (1);
	if (it->command)
	{
		if ((it->flags & VMF_CONSOLE) || !strcmp (it->command, "toggleconsole"))
			Host_WriteConfiguration ();
		if (it->flags & VMF_CONSOLE)
			Cbuf_AddText ("toggleconsole\n");
		Cbuf_AddText (it->command);
		Cbuf_AddText ("\n");
	}
}

// how a number that moves in such steps is printed: with as many decimals as the step has
static char *step_format (float step)
{
	float	hundredths = step * 100.0f;

	if (step == (float)(int)step)
		return "%.0f";
	return (float)fabs (hundredths - (float)floor (hundredths + 0.5)) < 0.01f ? "%.2f" : "%.3f";
}

// a slider of six places with the value's position on it
static void draw_slider (int x, int y, float range)
{
	int		i;

	if (range < 0) range = 0;
	if (range > 1) range = 1;
	M_DrawCharacter (x, y, 128);
	for (i=0 ; i<6 ; i++)
		M_DrawCharacter (x + 8 + i*8, y, 129);
	M_DrawCharacter (x + 8 + i*8, y, 130);
	M_DrawCharacter (x + 8 + (int)(5*8 * range), y, 131);
}

static void draw_item (menuitem_t *it, int y)
{
	float	v;
	char	*name;
	int		len = (int)strlen (it->label);

	M_Print (MENU_LABEL_END - len * 8, y, it->label);
	switch (it->kind)
	{
	case VMI_TOGGLE:
		M_Print (MENU_VALUE_X, y, onoff_text (Cvar_VariableValue (it->name)));
		break;

	case VMI_BIT:
		M_Print (MENU_VALUE_X, y, onoff_text ((float)((int)Cvar_VariableValue (it->name) & (int)it->lo)));
		break;

	case VMI_CHOICE:
		v = Cvar_VariableValue (it->name);
		name = choice_name (it, v, NULL, NULL);
		M_Print (MENU_VALUE_X, y, name ? name : va ("%g", v));
		break;

	case VMI_RANGE:
		v = Cvar_VariableValue (it->name);
		if ((it->flags & VMF_ZERO_MAX) && v <= 0)
			v = it->hi;
		draw_slider (MENU_VALUE_X, y, (v - it->lo) / (it->hi - it->lo));
		if ((it->flags & VMF_ZERO_AUTO) && v == 0)
			M_Print (MENU_VALUE_X + 72, y, "auto");
		else
			M_Print (MENU_VALUE_X + 72, y, va (step_format (it->step), v));
		break;

	case VMI_CUSTOM:
		if (it->hi > it->lo && it->get)
			draw_slider (MENU_VALUE_X, y, (it->get () - it->lo) / (it->hi - it->lo));
		if (it->text)
			M_Print (it->hi > it->lo ? MENU_VALUE_X + 72 : MENU_VALUE_X, y, it->text ());
		break;

	case VMI_TEXT:
		if (it->text)
			M_Print (MENU_VALUE_X, y, it->text ());
		break;
	}
}

// what the lines under the list say about an item: its console name and value, and what it is for
static void draw_help (menuitem_t *it)
{
	char	line[48], *p, *nl;
	int		y = 172, n;

	if ((it->kind == VMI_TOGGLE || it->kind == VMI_CHOICE || it->kind == VMI_RANGE || it->kind == VMI_BIT))
		sprintf (line, "%.24s \"%.12s\"", it->name, Cvar_VariableString (it->name));
	else if (it->kind == VMI_ACTION && it->command)
		sprintf (line, "%.38s", it->command);
	else
		sprintf (line, "%.38s", it->name);
	M_PrintWhite (160 - (int)strlen (line) * 4, y, line);
	y += 10;

	for (p = it->help ; p && *p ; p = nl ? nl + 1 : NULL)
	{
		nl = strchr (p, '\n');
		n = nl ? (int)(nl - p) : (int)strlen (p);
		if (n > 39) n = 39;
		memcpy (line, p, n);
		line[n] = 0;
		M_Print (160 - n * 4, y, line);
		y += 8;
	}
}

static void VID_MenuDraw (void)
{
	static int	have_title = -1;
	menuitem_t	*items[MENU_MAX_ITEMS];
	menupage_t	*page;
	char		line[48];
	int			i, n;

	// the menu has come up (it was not on the screen a frame ago)
	if (host_framecount - menu_lastframe > 1 || (pend_stale > 0 && --pend_stale == 0))
		video_pending_reset ();
	menu_lastframe = host_framecount;

	if (have_title < 0)
	{
		int		h;
		have_title = COM_OpenFile ("gfx/vidmodes.lmp", &h) >= 0;
		if (have_title)
			COM_CloseFile (h);
	}
	if (have_title)
	{
		qpic_t *p = Draw_CachePic ("gfx/vidmodes.lmp");
		M_DrawPic ((320 - p->width) / 2, 4, p);
	}
	else
		M_PrintWhite (160 - 13 * 4, 12, "Video Options");

	if (menu_page < 0 || menu_page >= NUM_PAGES)
		menu_page = 0;
	page = &pages[menu_page];
	n = visible_items (page, items);
	if (menu_cursor >= n)
		menu_cursor = n - 1;

	// the title of the page: the pages are turned with it
	sprintf (line, "< %s >", page->title);
	M_PrintWhite (160 - (int)strlen (line) * 4, 32, line);
	sprintf (line, "%i/%i", menu_page + 1, NUM_PAGES);
	M_Print (320 - 8 - (int)strlen (line) * 8, 32, line);
	if (menu_cursor < 0)
		M_DrawCharacter (160 - ((int)strlen (page->title) + 4) * 4 - 16, 32, 12 + ((int)(realtime * 4) & 1));

	// the items, the ones around the cursor when there are more than fit
	if (menu_cursor >= 0)
	{
		if (menu_cursor < menu_top)
			menu_top = menu_cursor;
		if (menu_cursor >= menu_top + MENU_ROWS)
			menu_top = menu_cursor - MENU_ROWS + 1;
	}
	if (menu_top > n - MENU_ROWS)
		menu_top = n - MENU_ROWS;
	if (menu_top < 0)
		menu_top = 0;
	for (i=menu_top ; i<n && i<menu_top + MENU_ROWS ; i++)
		draw_item (items[i], MENU_ITEMS_Y + (i - menu_top) * 8);
	if (menu_top > 0)
		M_PrintWhite (160 - 4 * 4, MENU_ITEMS_Y - 8, "more");
	if (menu_top + MENU_ROWS < n)
		M_PrintWhite (160 - 4 * 4, MENU_ITEMS_Y + MENU_ROWS * 8, "more");

	if (menu_cursor >= 0)
	{
		M_DrawCharacter (MENU_LABEL_END + 8, MENU_ITEMS_Y + (menu_cursor - menu_top) * 8, 12 + ((int)(realtime * 4) & 1));
		draw_help (items[menu_cursor]);
	}
	else
	{
		static char	*keys[] = { "left, right: the other pages", "up, down: the settings of this one", "Enter: change   Escape: back" };

		for (i=0 ; i<3 ; i++)
			M_Print (160 - (int)strlen (keys[i]) * 4, 172 + i * 9, keys[i]);
	}
}

static void turn_page (int dir)
{
	menu_page = (menu_page + dir + NUM_PAGES) % NUM_PAGES;
	menu_top = 0;
	if (menu_cursor > 0)
		menu_cursor = 0;
}

static void VID_MenuKey (int key)
{
	menuitem_t	*items[MENU_MAX_ITEMS];
	int			n;

	if (menu_page < 0 || menu_page >= NUM_PAGES)
		menu_page = 0;
	n = visible_items (&pages[menu_page], items);

	switch (key)
	{
	case K_ESCAPE:
		S_LocalSound ("misc/menu1.wav");
		M_Menu_Options_f ();
		break;

	case K_UPARROW:
	case K_MWHEELUP:
		S_LocalSound ("misc/menu1.wav");
		menu_cursor--;
		if (menu_cursor < -1)
			menu_cursor = n - 1;
		break;

	case K_DOWNARROW:
	case K_MWHEELDOWN:
		S_LocalSound ("misc/menu1.wav");
		menu_cursor++;
		if (menu_cursor >= n)
			menu_cursor = -1;
		break;

	case K_HOME:
		S_LocalSound ("misc/menu1.wav");
		menu_cursor = n ? 0 : -1;
		break;

	case K_END:
		S_LocalSound ("misc/menu1.wav");
		menu_cursor = n - 1;
		break;

	case K_PGUP:
		S_LocalSound ("misc/menu2.wav");
		turn_page (-1);
		break;

	case K_PGDN:
	case K_TAB:
		S_LocalSound ("misc/menu2.wav");
		turn_page (1);
		break;

	case K_LEFTARROW:
	case K_RIGHTARROW:
		if (menu_cursor < 0)
		{
			S_LocalSound ("misc/menu2.wav");
			turn_page (key == K_LEFTARROW ? -1 : 1);
		}
		else if (menu_cursor < n && items[menu_cursor]->kind != VMI_ACTION && items[menu_cursor]->kind != VMI_TEXT)
		{
			S_LocalSound ("misc/menu3.wav");
			item_change (items[menu_cursor], key == K_LEFTARROW ? -1 : 1);
		}
		break;

	case K_ENTER:
		if (menu_cursor < 0)
		{
			S_LocalSound ("misc/menu2.wav");
			turn_page (1);
		}
		else if (menu_cursor < n && items[menu_cursor]->kind != VMI_TEXT)
		{
			S_LocalSound ("misc/menu2.wav");
			item_run (items[menu_cursor]);
		}
		break;
	}
}

void VID_MenuInit (void)
{
	vid_menudrawfn = VID_MenuDraw;
	vid_menukeyfn = VID_MenuKey;
}
