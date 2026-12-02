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
// vid_rt.c -- Win32 video driver for RTQuake.
//
// The classic software renderer and all 2D drawing still target the 8-bit
// paletted framebuffer (vid.buffer).  This driver converts that buffer to
// 32-bit on every update and blits it with GDI.  When a ray tracing backend
// is active, the 3D viewport of the 8-bit buffer is filled with palette index
// 255 (Quake's transparent color) and those pixels are replaced by the RT image
// during the conversion, so the HUD/console/menus composite on top of the
// ray traced frame without touching any of the original 2D code.  The DXR
// backend installs vid_rt_present and performs that composite on the GPU.
//
// The macOS build uses this driver as well.  There the window, the keyboard and
// the mouse are mac/vid_mac.m's, and the Metal backend (mtl/mtl_backend.mm)
// presents every frame: vid_rt_present is set for as long as the window exists.

#include "quakedef.h"
#ifdef _WIN32
#include "winquake.h"
#include "resource.h"
#else
#include "mac/macquake.h"
#endif
#include "d_local.h"

viddef_t	vid;				// global video state

unsigned short	d_8to16table[256];
unsigned		d_8to24table[256];
unsigned char	vid_curpal[256*3];

#ifdef _WIN32
HWND		mainwindow;
qboolean	ActiveApp, Minimized;
qboolean	DDActive;
#endif
modestate_t	modestate = MS_UNINIT;

#ifdef _WIN32
int			window_center_x, window_center_y, window_x, window_y, window_width, window_height;
RECT		window_rect;
#endif

cvar_t		vid_mode = {"vid_mode","0", false};
cvar_t		_windowed_mouse = {"_windowed_mouse","1", true};
cvar_t		vid_width = {"vid_width","1280", true};
cvar_t		vid_height = {"vid_height","720", true};
cvar_t		vid_fullscreen = {"vid_fullscreen","0", true};
// The macOS build's: the refresh rate of the mode an exclusive display is put into (0: the
// highest that mode comes with), and a window as many physical pixels large as the image
// (on a display that is scaled).  What the switches -refresh and -hidpi say for one run.
// (The other builds register them and leave them alone, as with the rt_nr_ variables.)
cvar_t		vid_refresh = {"vid_refresh","0", true};
cvar_t		vid_hidpi = {"vid_hidpi","0", true};
cvar_t		vid_vsync = {"vid_vsync","0", true};
// DXR presentation with vid_vsync 0: 1 = immediate flips (tearing), 0 = flips on the
// vertical blank only, -1 = per adapter (off on Qualcomm Adreno, whose display driver
// hangs the machine on immediate flips).  Read when the DXR backend starts.
cvar_t		vid_tearing = {"vid_tearing","-1", true};

// RT hooks
unsigned	*vid_rt_image;
int			vid_rt_active;
void		(*vid_rt_present)(void);
int			vid_rt_frames;

static qboolean	vid_initialized;
static unsigned	*present_buf;

// the rows of vid.buffer written since the GPU backend uploaded them / since the 3D view was
// made see-through (vid.h)
byte	*vid_rowdirty, *vid_rowdrawn;

void VID_MarkRows (int y, int height)
{
	int		y1 = y + height;

	if (!vid_rowdirty)
		return;
	if (y < 0)
		y = 0;
	if (y1 > (int)vid.height)
		y1 = (int)vid.height;
	if (y1 <= y)
		return;
	memset (vid_rowdirty + y, 1, y1 - y);
	memset (vid_rowdrawn + y, 1, y1 - y);
}
#ifdef _WIN32
static BITMAPINFO	present_bmi;
static int		win_client_w, win_client_h;
#endif
static short	*vid_zbuffer;
static byte		*vid_surfcache;
static int		vid_surfcachesize;

// the renderer's log (rt_log, the -rtlog switch) also counts the frames presented here
#ifdef RTQUAKE_HAS_RT
extern cvar_t	rt_log;
#define VID_RTLOG	(rt_log.value > 0)
#else
#define VID_RTLOG	(COM_CheckParm ("-rtlog") != 0)
#endif

// autoshot: write a PNG after N presented frames and quit (used for headless testing)
static int		autoshot_frames = -1;
static char		autoshot_name[MAX_OSPATH];

#ifdef _WIN32
static void VID_UpdateWindowStatus (void);
static void ClearAllStates (void);
static void AppActivate (BOOL fActive, BOOL minimize);
LONG WINAPI MainWndProc (HWND hWnd, UINT uMsg, WPARAM wParam, LPARAM lParam);
#else
qboolean DXR_Init (void *hwnd, int width, int height);	// the Metal backend (mtl/mtl_backend.mm)
void DXR_Present (void);
#endif
void VID_RTScreenshot_f (void);
void VID_AutoShot_f (void);
void DXR_Shutdown (void);
static void VID_Restart_f (void);
static void VID_ReadSavedMode (void);
#ifdef _WIN32
void RT_GpuSwitched (void);			// rt/rt_main.c: the backend that runs is gone, every renderer starts anew
static qboolean VID_CreateWindowWin (int width, int height, int fullscreen);
static void VID_DestroyWindowWin (void);
static int		vid_refresh_once;	// -refresh <Hz>: the exclusive mode's refresh rate for this run
static int		vid_hidpi_once;		// -hidpi: a window of physical pixels for this run
#endif
static void VID_FitMode (int *width, int *height, int fullscreen, int sw, int sh);
qboolean DXR_ReadbackPresent (unsigned *dst);	// dxr backend: copy of the presented frame
#ifdef _WIN32
qboolean RT_GpuEnsure (void);					// rt/rt_gpu.c
#endif
#ifndef RTQUAKE_HAS_DXR
qboolean DXR_ReadbackPresent (unsigned *dst) { return false; }
#endif

/*
=================
VID_AllocBuffers
=================
*/
static void VID_AllocBuffers (int width, int height)
{
	int		zsize, tsize;

	zsize = width * height * sizeof (short);
	tsize = D_SurfaceCacheForRes (width, height) * 4;

	vid.buffer = (pixel_t *)calloc (width * height, 1);
	vid_zbuffer = (short *)calloc (1, zsize);
	vid_surfcache = (byte *)calloc (1, tsize);
	vid_surfcachesize = tsize;
	present_buf = (unsigned *)calloc (width * height, sizeof (unsigned));
	// (a new buffer: every row is new to the backend and to the view's fill)
	vid_rowdirty = (byte *)malloc (height);
	vid_rowdrawn = (byte *)malloc (height);

	if (!vid.buffer || !vid_zbuffer || !vid_surfcache || !present_buf || !vid_rowdirty || !vid_rowdrawn)
		Sys_Error ("VID_AllocBuffers: out of memory");
	memset (vid_rowdirty, 1, height);
	memset (vid_rowdrawn, 1, height);

	d_pzbuffer = vid_zbuffer;

#ifdef _WIN32
	memset (&present_bmi, 0, sizeof(present_bmi));
	present_bmi.bmiHeader.biSize = sizeof (BITMAPINFOHEADER);
	present_bmi.bmiHeader.biWidth = width;
	present_bmi.bmiHeader.biHeight = -height;		// top-down
	present_bmi.bmiHeader.biPlanes = 1;
	present_bmi.bmiHeader.biBitCount = 32;
	present_bmi.bmiHeader.biCompression = BI_RGB;
#endif
}

/*
=================
VID_SetPalette
=================
*/
void VID_SetPalette (unsigned char *palette)
{
	int		i;
	byte	*pal = palette;

	for (i=0 ; i<256 ; i++, pal+=3)
	{
		unsigned r = pal[0], g = pal[1], b = pal[2];
		d_8to24table[i] = 0xff000000u | (r<<16) | (g<<8) | b;		// DIB: B,G,R,X in memory
		d_8to16table[i] = (unsigned short)(((r>>3)<<11) | ((g>>2)<<5) | (b>>3));
	}
	memcpy (vid_curpal, palette, sizeof(vid_curpal));
}

void VID_ShiftPalette (unsigned char *palette)
{
	VID_SetPalette (palette);
}

/*
=================
VID_FitMode

A size the engine can draw at: within its limits, a multiple of eight wide.  No size
(0) is the display's own in fullscreen and the default window otherwise.
=================
*/
static void VID_FitMode (int *width, int *height, int fullscreen, int sw, int sh)
{
	if (*width <= 0 || *height <= 0)
	{
		*width = fullscreen ? sw : 1280;
		*height = fullscreen ? sh : 720;
	}
	if (*width < 320) *width = 320;
	if (*height < 200) *height = 200;
	if (*width > MAXWIDTH) *width = MAXWIDTH;
	if (*height > MAXHEIGHT) *height = MAXHEIGHT;
	*width &= ~7;
}

/*
=================
VID_ReadSavedMode

The video mode the game wrote into config.cfg when it last ended: the lines of the vid_
variables that say how the window is made.
=================
*/
static void VID_ReadSavedMode (void)
{
	static char	*names[] = { "vid_fullscreen", "vid_width", "vid_height", "vid_refresh", "vid_hidpi" };
	char	*data, *line, *end, name[64], value[64];
	int		i;

	data = (char *)COM_LoadTempFile ("config.cfg");
	if (!data)
		return;
	for (line = data ; *line ; line = end)
	{
		char	save;

		for (end = line ; *end && *end != '\n' ; end++)
			;
		save = *end;
		*end = 0;
		// (a line is a name and its value: vid_width "1920")
		{
			char *p = COM_Parse (line);
			strncpy (name, com_token, sizeof(name) - 1);
			name[sizeof(name) - 1] = 0;
			value[0] = 0;
			if (p)
			{
				COM_Parse (p);
				strncpy (value, com_token, sizeof(value) - 1);
				value[sizeof(value) - 1] = 0;
			}
		}
		*end = save;
		if (*end)
			end++;
		for (i=0 ; i<(int)(sizeof(names) / sizeof(names[0])) ; i++)
			if (!strcmp (name, names[i]) && value[0])
				Cvar_Set (names[i], value);
	}
}

#ifdef _WIN32
/*
=================
Windows: the window and the display

vid_fullscreen 0 is a window of vid_width x vid_height; 1 a window without a frame that
covers the display it is on, the image stretched to it; 2 the display for the game
alone: put into the mode that has exactly the game's size (ChangeDisplaySettingsEx), at
vid_refresh (0: the highest rate that mode comes with; -refresh says it for a run), and
the window over it.  A display without such a mode keeps its own, as with 1.  The
display goes back to the desktop's mode when the game ends, before an error is shown,
and while another application is in front.

vid_hidpi 1 (-hidpi for a run) makes the window per monitor DPI aware: on a scaled
display it is as many physical pixels large as the image, where Windows would otherwise
magnify it by the display's scale.  The exclusive display is always taken that way.
=================
*/
static qboolean	vid_exclusive;			// the display runs in the mode of the game's size
static qboolean	vid_exclusive_away;		// ... and is the desktop's again while another application is in front
static DEVMODEA	vid_exclusive_mode;
static char		vid_exclusive_device[CCHDEVICENAME + 1];
static qboolean	vid_wndclass;

qboolean VID_IsExclusive (void)
{
	return vid_exclusive;
}

// the DPI awareness of the windows this thread makes from here on (Windows 10 1607 and later)
static void VID_DpiAware (qboolean aware)
{
	typedef void *(WINAPI *SetThreadDpiAwarenessContextFn) (void *);
	static SetThreadDpiAwarenessContextFn fn;
	static qboolean tried;
	if (!tried)
	{
		tried = true;
		fn = (SetThreadDpiAwarenessContextFn)GetProcAddress (GetModuleHandleA ("user32.dll"), "SetThreadDpiAwarenessContext");
	}
	if (fn)
		fn (aware ? (void *)(INT_PTR)-4 : (void *)(INT_PTR)-1);		// DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, _UNAWARE
}

// the display the game's window is on (the primary one before there is a window)
static void VID_MonitorOf (RECT *r, char *device, int devsize)
{
	POINT		zero = { 0, 0 };
	HMONITOR	m = mainwindow ? MonitorFromWindow (mainwindow, MONITOR_DEFAULTTOPRIMARY) : MonitorFromPoint (zero, MONITOR_DEFAULTTOPRIMARY);
	MONITORINFOEXA mi;
	memset (&mi, 0, sizeof(mi));
	mi.cbSize = sizeof(mi);
	if (!GetMonitorInfoA (m, (MONITORINFO *)&mi))
	{
		r->left = r->top = 0;
		r->right = GetSystemMetrics (SM_CXSCREEN);
		r->bottom = GetSystemMetrics (SM_CYSCREEN);
		if (device) device[0] = 0;
		return;
	}
	*r = mi.rcMonitor;
	if (device)
		Q_strncpy (device, mi.szDevice, devsize);
}

// the display for the game alone, in the mode of width x height: the refresh rate asked
// for (the nearest one), or the highest that mode comes with
static qboolean VID_SetExclusiveMode (int width, int height, const char *device)
{
	DEVMODEA	dm, best;
	int			i, want = vid_refresh_once > 0 ? vid_refresh_once : (int)vid_refresh.value, found = 0;

	memset (&best, 0, sizeof(best));
	for (i=0 ; ; i++)
	{
		memset (&dm, 0, sizeof(dm));
		dm.dmSize = sizeof(dm);
		if (!EnumDisplaySettingsA (device[0] ? device : NULL, i, &dm))
			break;
		if ((int)dm.dmPelsWidth != width || (int)dm.dmPelsHeight != height || dm.dmBitsPerPel < 24)
			continue;
		if (!found
			|| (want > 0 && abs ((int)dm.dmDisplayFrequency - want) < abs ((int)best.dmDisplayFrequency - want))
			|| (want <= 0 && dm.dmDisplayFrequency > best.dmDisplayFrequency))
			best = dm;
		found = 1;
	}
	if (!found)
	{
		Con_SafePrintf ("Video: the display has no %ix%i mode: the image is stretched to its own\n", width, height);
		return false;
	}
	best.dmFields = DM_PELSWIDTH | DM_PELSHEIGHT | DM_BITSPERPEL | DM_DISPLAYFREQUENCY;
	i = ChangeDisplaySettingsExA (device[0] ? device : NULL, &best, NULL, CDS_FULLSCREEN, NULL);
	if (i != DISP_CHANGE_SUCCESSFUL)
	{
		// (once more with the rate the driver chooses)
		best.dmFields = DM_PELSWIDTH | DM_PELSHEIGHT | DM_BITSPERPEL;
		if (ChangeDisplaySettingsExA (device[0] ? device : NULL, &best, NULL, CDS_FULLSCREEN, NULL) != DISP_CHANGE_SUCCESSFUL)
		{
			Con_SafePrintf ("Video: the display did not take its %ix%i mode (%i): the image is stretched to its own\n", width, height, i);
			return false;
		}
		memset (&dm, 0, sizeof(dm));
		dm.dmSize = sizeof(dm);
		if (EnumDisplaySettingsA (device[0] ? device : NULL, ENUM_CURRENT_SETTINGS, &dm))
			best.dmDisplayFrequency = dm.dmDisplayFrequency;
	}
	vid_exclusive = true;
	vid_exclusive_away = false;
	vid_exclusive_mode = best;
	Q_strncpy (vid_exclusive_device, device, sizeof(vid_exclusive_device));
	Con_SafePrintf ("Video: the display runs in its %ix%i mode at %i Hz while it is the game's\n", width, height, (int)best.dmDisplayFrequency);
	return true;
}

static void VID_RestoreDesktopMode (void)
{
	if (!vid_exclusive)
		return;
	ChangeDisplaySettingsExA (vid_exclusive_device[0] ? vid_exclusive_device : NULL, NULL, NULL, 0, NULL);
	vid_exclusive = false;
	vid_exclusive_away = false;
}

static qboolean VID_CreateWindowWin (int width, int height, int fullscreen)
{
	RECT		rect, mon;
	DWORD		style, exstyle;
	char		device[CCHDEVICENAME + 1];

	if (!vid_wndclass)
	{
		WNDCLASS	wc;
		memset (&wc, 0, sizeof(wc));
		wc.style         = CS_OWNDC;
		wc.lpfnWndProc   = (WNDPROC)MainWndProc;
		wc.hInstance     = global_hInstance;
		wc.hIcon         = LoadIcon (global_hInstance, MAKEINTRESOURCE(IDI_ICON2));
		wc.hCursor       = LoadCursor (NULL, IDC_ARROW);
		wc.hbrBackground = (HBRUSH)GetStockObject (BLACK_BRUSH);
		wc.lpszClassName = "RTQuake";
		if (!RegisterClass (&wc))
			Sys_Error ("Couldn't register window class");
		vid_wndclass = true;
	}

	VID_DpiAware (vid_hidpi_once || vid_hidpi.value > 0 || fullscreen == 2);
	VID_MonitorOf (&mon, device, sizeof(device));
	if (fullscreen == 2)
	{
		if (VID_SetExclusiveMode (width, height, device))
			VID_MonitorOf (&mon, NULL, 0);		// (the display's rectangle in its new mode)
		else
			fullscreen = 1;						// (VID_SetExclusiveMode said why)
	}
	if (fullscreen)
	{
		style = WS_POPUP;
		exstyle = WS_EX_APPWINDOW;
		rect = mon;
		win_client_w = mon.right - mon.left;
		win_client_h = mon.bottom - mon.top;
		modestate = MS_FULLDIB;
	}
	else
	{
		style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
		exstyle = 0;
		rect.left = 0; rect.top = 0; rect.right = width; rect.bottom = height;
		AdjustWindowRectEx (&rect, style, FALSE, exstyle);
		win_client_w = width;
		win_client_h = height;
		modestate = MS_WINDOWED;
	}

	mainwindow = CreateWindowEx (exstyle, "RTQuake", "RTQuake - ray traced Quake", style,
		fullscreen ? mon.left : CW_USEDEFAULT, fullscreen ? mon.top : CW_USEDEFAULT,
		rect.right - rect.left, rect.bottom - rect.top,
		NULL, NULL, global_hInstance, NULL);
	if (!mainwindow)
	{
		VID_RestoreDesktopMode ();
		return false;
	}
	ShowWindow (mainwindow, SW_SHOWDEFAULT);
	UpdateWindow (mainwindow);
	SetForegroundWindow (mainwindow);
	return true;
}

static void VID_DestroyWindowWin (void)
{
	if (mainwindow)
		DestroyWindow (mainwindow);
	mainwindow = NULL;
	VID_RestoreDesktopMode ();
}

// before an error is shown: the exclusive display is the desktop's again, and the window
// out of the way of the message (sys_win.c, Sys_Error)
void VID_LeaveExclusive (void)
{
	if (!vid_exclusive)
		return;
	if (mainwindow)
		ShowWindow (mainwindow, SW_HIDE);
	VID_RestoreDesktopMode ();
}

// another application comes in front: the exclusive display is the desktop's while it is,
// and the game's window waits minimized; back in front, the display is the game's again
static void VID_ExclusiveFocus (BOOL active)
{
	if (!vid_exclusive || !mainwindow)
		return;
	if (!active && !vid_exclusive_away)
	{
		ChangeDisplaySettingsExA (vid_exclusive_device[0] ? vid_exclusive_device : NULL, NULL, NULL, 0, NULL);
		vid_exclusive_away = true;
		ShowWindow (mainwindow, SW_MINIMIZE);
	}
	else if (active && vid_exclusive_away)
	{
		RECT mon;
		vid_exclusive_away = false;
		ChangeDisplaySettingsExA (vid_exclusive_device[0] ? vid_exclusive_device : NULL, &vid_exclusive_mode, NULL, CDS_FULLSCREEN, NULL);
		ShowWindow (mainwindow, SW_RESTORE);
		VID_MonitorOf (&mon, NULL, 0);
		SetWindowPos (mainwindow, HWND_TOP, mon.left, mon.top, mon.right - mon.left, mon.bottom - mon.top, SWP_SHOWWINDOW);
	}
}
#endif

/*
=================
VID_Init
=================
*/
void VID_Init (unsigned char *palette)
{
	int			i, width, height, fullscreen;
	char		*modename;
	int			sw, sh;

	Cvar_RegisterVariable (&vid_mode);
	Cvar_RegisterVariable (&_windowed_mouse);
	Cvar_RegisterVariable (&vid_width);
	Cvar_RegisterVariable (&vid_height);
	Cvar_RegisterVariable (&vid_fullscreen);
	Cvar_RegisterVariable (&vid_refresh);
	Cvar_RegisterVariable (&vid_hidpi);
	Cvar_RegisterVariable (&vid_vsync);
	Cvar_RegisterVariable (&vid_tearing);

	Cmd_AddCommand ("rt_screenshot", VID_RTScreenshot_f);
	Cmd_AddCommand ("rt_autoshot", VID_AutoShot_f);
	VID_MenuInit ();

	// The window is made before config.cfg is executed, so what the game saved there of the
	// video mode (the Video menu's settings) is looked up now.  The command line goes first.
	Cmd_AddCommand ("vid_restart", VID_Restart_f);
	VID_ReadSavedMode ();
#ifdef _WIN32
	if ((i = COM_CheckParm ("-refresh")) && i < com_argc-1)
		vid_refresh_once = Q_atoi (com_argv[i+1]);
	vid_hidpi_once = COM_CheckParm ("-hidpi") != 0;
	VID_DpiAware (vid_hidpi_once || vid_hidpi.value > 0 || COM_CheckParm ("-exclusive"));	// (the display's size below is in the window's pixels)
#endif
	width = (int)vid_width.value;
	height = (int)vid_height.value;
	fullscreen = (int)vid_fullscreen.value;

	if ((i = COM_CheckParm ("-width")) && i < com_argc-1)
		width = Q_atoi (com_argv[i+1]);
	if ((i = COM_CheckParm ("-height")) && i < com_argc-1)
		height = Q_atoi (com_argv[i+1]);
	if (COM_CheckParm ("-fullscreen"))
		fullscreen = 1;
	// RTQuake: -exclusive.  The display becomes the game's alone and runs in the mode of the
	// game's size: captured on a Mac (mac/vid_mac.m), put into that mode with
	// ChangeDisplaySettingsEx on Windows (VID_CreateWindowWin).
	if (COM_CheckParm ("-exclusive"))
		fullscreen = 2;
	if (COM_CheckParm ("-window"))
		fullscreen = 0;

#ifdef _WIN32
	{
		RECT mon;
		VID_MonitorOf (&mon, NULL, 0);
		sw = mon.right - mon.left;
		sh = mon.bottom - mon.top;
	}
#else
	MacVID_ScreenSize (&sw, &sh);
#endif
	// a fullscreen asked for on the command line without a size is the display's own size;
	// one that was saved has the size that was saved with it (0: the display's own)
	if ((COM_CheckParm ("-fullscreen") || COM_CheckParm ("-exclusive")) && !COM_CheckParm ("-width"))
		width = height = 0;
	VID_FitMode (&width, &height, fullscreen, sw, sh);
	modename = fullscreen ? "fullscreen" : "windowed";

#ifdef _WIN32
	if (!VID_CreateWindowWin (width, height, fullscreen))
		Sys_Error ("Couldn't create window");
	if (vid_exclusive)
		modename = "exclusive fullscreen";
#else
	// (mac/vid_mac.m: a window with a Metal layer; mainwindow is that layer)
	if (!MacVID_CreateWindow (width, height, fullscreen))
		Sys_Error ("Couldn't create window");
	modestate = fullscreen ? MS_FULLDIB : MS_WINDOWED;
#endif

	vid.width = vid.conwidth = width;
	vid.height = vid.conheight = height;
	vid.rowbytes = vid.conrowbytes = width;
	vid.aspect = ((float)height / (float)width) * (320.0f / 240.0f);
	vid.numpages = 1;
	vid.colormap = host_colormap;
	vid.fullbright = 256 - LittleLong (*((int *)vid.colormap + 2048));
	vid.maxwarpwidth = WARP_WIDTH;
	vid.maxwarpheight = WARP_HEIGHT;
	vid.direct = NULL;

	VID_AllocBuffers (width, height);
	vid.conbuffer = vid.buffer;
	D_InitCaches (vid_surfcache, vid_surfcachesize);

	VID_SetPalette (palette);

	vid_initialized = true;
	vid.recalc_refdef = 1;
#ifdef _WIN32
	VID_UpdateWindowStatus ();
#else
	// the Metal backend presents every frame of this build, whatever renders it
	if (!DXR_Init (mainwindow, width, height))
		Sys_Error ("Metal is not available: the game has nothing to present with");
	vid_rt_present = DXR_Present;
	if (MacVID_IsExclusive ())
		modename = "exclusive fullscreen";
#endif

	Con_SafePrintf ("Video: %ix%i %s\n", width, height, modename);
}

/*
=================
VID_Shutdown
=================
*/
void VID_Shutdown (void)
{
	if (vid_initialized)
	{
		vid_initialized = false;
#ifdef _WIN32
		VID_DestroyWindowWin ();		// (an exclusive display is the desktop's again)
#else
		MacVID_DestroyWindow ();
#endif
	}
}

/*
=================
VID_Restart_f

Makes the window again, and what depends on its size, for the video mode the vid_
variables say now (the "Apply" of the Video menu): vid_fullscreen (0 a window, 1 a
fullscreen window, 2 the display for the game alone), vid_width and vid_height (0: the
display's own size), vid_refresh, vid_hidpi.  The game goes on where it was.  The command
is executed between two frames (the command buffer), never from inside the window's
events or a screen update.
=================
*/
static void VID_Restart_f (void)
{
	int			width, height, fullscreen, sw, sh;
	qboolean	disabled = scr_disabled_for_loading;

	if (!vid_initialized)
		return;
	width = (int)vid_width.value;
	height = (int)vid_height.value;
	fullscreen = (int)vid_fullscreen.value;
	if (fullscreen < 0) fullscreen = 0;
	if (fullscreen > 2) fullscreen = 2;

	// (what is printed meanwhile is not drawn: there is nothing to draw into for a moment)
	scr_disabled_for_loading = true;

	// the backend draws into the window: it goes first and comes back with the next frame
	// (Windows: rt_main.c starts the Direct3D 12 backend again, rt_gpu.c the Vulkan one)
#ifdef _WIN32
#ifdef RTQUAKE_HAS_DXR
	DXR_Shutdown ();
	RT_GpuSwitched ();
#endif
	vid_rt_present = NULL;
	vid_refresh_once = 0;			// (the switches were for the mode the game started in)
	vid_hidpi_once = 0;
	IN_DeactivateMouse ();
	VID_DestroyWindowWin ();		// (an exclusive display is the desktop's again, and its size the desktop's)
	VID_DpiAware (vid_hidpi.value > 0 || fullscreen == 2);
	{
		RECT mon;
		VID_MonitorOf (&mon, NULL, 0);
		sw = mon.right - mon.left;
		sh = mon.bottom - mon.top;
	}
	VID_FitMode (&width, &height, fullscreen, sw, sh);
	if (!VID_CreateWindowWin (width, height, fullscreen))
		Sys_Error ("Couldn't create window");
#else
	DXR_Shutdown ();
	vid_rt_present = NULL;
	MacVID_DestroyWindow ();		// (an exclusive display is the desktop's again, and its size the desktop's)
	MacVID_ScreenSize (&sw, &sh);
	VID_FitMode (&width, &height, fullscreen, sw, sh);

	if (!MacVID_CreateWindow (width, height, fullscreen))
		Sys_Error ("Couldn't create window");
	modestate = fullscreen ? MS_FULLDIB : MS_WINDOWED;
#endif

	if (width != (int)vid.width || height != (int)vid.height)
	{
		// the 8-bit buffer, the z-buffer and the surface cache have the old size; the
		// surfaces let go of what they have in the cache before it is freed
		D_FlushCaches ();
		free (vid.buffer);
		free (vid_zbuffer);
		free (vid_surfcache);
		free (present_buf);
		free (vid_rowdirty);
		free (vid_rowdrawn);
		vid_rowdirty = vid_rowdrawn = NULL;
		vid.width = vid.conwidth = width;
		vid.height = vid.conheight = height;
		vid.rowbytes = vid.conrowbytes = width;
		vid.aspect = ((float)height / (float)width) * (320.0f / 240.0f);
		VID_AllocBuffers (width, height);
		vid.conbuffer = vid.buffer;
		D_InitCaches (vid_surfcache, vid_surfcachesize);
	}
	vid.recalc_refdef = 1;

#ifdef _WIN32
	VID_UpdateWindowStatus ();
	ClearAllStates ();
	scr_disabled_for_loading = disabled;
	Con_Printf ("Video: %ix%i %s\n", width, height, vid_exclusive ? "exclusive fullscreen" : fullscreen ? "fullscreen" : "windowed");
#else
	if (!DXR_Init (mainwindow, width, height))
		Sys_Error ("Metal is not available: the game has nothing to present with");
	vid_rt_present = DXR_Present;
	scr_disabled_for_loading = disabled;
	Con_Printf ("Video: %ix%i %s\n", width, height, MacVID_IsExclusive () ? "exclusive fullscreen" : fullscreen ? "fullscreen" : "windowed");
#endif
}

/*
=================
VID_ComposePresentBuffer

Convert the 8-bit buffer (composited with the RT image) to 32-bit.
=================
*/
static void VID_ComposePresentBuffer (void)
{
	int			i, n;
	byte		*src;
	unsigned	*dst, *pal;

	src = vid.buffer;
	dst = present_buf;
	pal = d_8to24table;
	n = vid.width * vid.height;

	if (vid_rt_active && vid_rt_image)
	{
		unsigned *rt = vid_rt_image;
		for (i=0 ; i<n ; i++)
		{
			unsigned idx = src[i];
			dst[i] = (idx == 255) ? (rt[i] | 0xff000000u) : pal[idx];
		}
	}
	else
	{
		for (i=0 ; i<n ; i++)
			dst[i] = pal[src[i]];
	}
}

const unsigned *VID_GetPresentBuffer (void)
{
	return present_buf;
}

#ifndef _WIN32
// (never called: the Metal backend presents, see VID_Init)
static void VID_Blit (void)
{
}
#else
static void VID_Blit (void)
{
	HDC		hdc;

	if (!mainwindow)
		return;
	hdc = GetDC (mainwindow);
	if (win_client_w == (int)vid.width && win_client_h == (int)vid.height)
		SetDIBitsToDevice (hdc, 0, 0, vid.width, vid.height, 0, 0, 0, vid.height,
			present_buf, &present_bmi, DIB_RGB_COLORS);
	else
	{
		SetStretchBltMode (hdc, COLORONCOLOR);
		StretchDIBits (hdc, 0, 0, win_client_w, win_client_h, 0, 0, vid.width, vid.height,
			present_buf, &present_bmi, DIB_RGB_COLORS, SRCCOPY);
	}
	ReleaseDC (mainwindow, hdc);
}
#endif

static void VID_CheckAutoShot (void)
{
	vid_rt_frames++;
	if (VID_RTLOG && (vid_rt_frames % 100) == 0)
		Con_Printf ("VID: presented frame %i at %.2f s\n", vid_rt_frames, Sys_FloatTime ());
	if (autoshot_frames >= 0 && vid_rt_frames >= autoshot_frames)
	{
		autoshot_frames = -1;
		if (vid_rt_present)
		{
			if (!DXR_ReadbackPresent (present_buf))
				Con_Printf ("rt_autoshot: readback failed\n");
		}
		VID_WritePNG (autoshot_name, present_buf, vid.width, vid.height);
		Con_Printf ("rt_autoshot: wrote %s\n", autoshot_name);
		// leave immediately (the "quit" command would ask for confirmation in-game)
		CL_Disconnect ();
		Host_ShutdownServer (false);
		Sys_Quit ();
	}
}

void VID_Update (vrect_t *rects)
{
	if (!vid_initialized)
		return;

#if defined(_WIN32) && defined(RTQUAKE_HAS_RT)
	// rt_api 1: the Vulkan backend presents every update, those without a 3D view too
	// (rt/rt_gpu.c starts it here when nothing else has yet)
	RT_GpuEnsure ();
#endif
	if (vid_rt_present)
	{
		vid_rt_present ();
	}
	else
	{
		VID_ComposePresentBuffer ();
		VID_Blit ();
	}

	VID_CheckAutoShot ();
}

/*
=================
Screenshots (PNG, from the final composited 32-bit frame)
=================
*/
static unsigned png_crc_table[256];
static unsigned png_crc (const byte *buf, int len, unsigned crc)
{
	int	i;
	if (!png_crc_table[1])
	{
		unsigned c; int n, k;
		for (n=0 ; n<256 ; n++)
		{
			c = (unsigned)n;
			for (k=0 ; k<8 ; k++)
				c = (c & 1) ? 0xedb88320u ^ (c >> 1) : c >> 1;
			png_crc_table[n] = c;
		}
	}
	for (i=0 ; i<len ; i++)
		crc = png_crc_table[(crc ^ buf[i]) & 0xff] ^ (crc >> 8);
	return crc;
}

static void png_write_chunk (FILE *f, const char *type, const byte *data, int len)
{
	byte	hdr[8];
	unsigned crc;
	hdr[0] = (len>>24)&255; hdr[1] = (len>>16)&255; hdr[2] = (len>>8)&255; hdr[3] = len&255;
	memcpy (hdr+4, type, 4);
	fwrite (hdr, 1, 8, f);
	if (len)
		fwrite (data, 1, len, f);
	crc = png_crc (hdr+4, 4, 0xffffffffu);
	if (len)
		crc = png_crc (data, len, crc);
	crc ^= 0xffffffffu;
	hdr[0] = (crc>>24)&255; hdr[1] = (crc>>16)&255; hdr[2] = (crc>>8)&255; hdr[3] = crc&255;
	fwrite (hdr, 1, 4, f);
}

void VID_WritePNG (const char *path, const unsigned *bgra, int width, int height)
{
	FILE		*f;
	byte		*raw, *z, ihdr[13];
	int			rawlen, zlen, x, y, pos, nblocks, i, remaining;
	unsigned	a = 1, b = 0;

	f = fopen (path, "wb");
	if (!f)
	{
		Con_Printf ("VID_WritePNG: couldn't open %s\n", path);
		return;
	}

	rawlen = height * (1 + width*3);
	raw = (byte *)malloc (rawlen);
	pos = 0;
	for (y=0 ; y<height ; y++)
	{
		raw[pos++] = 0;		// filter: none
		for (x=0 ; x<width ; x++)
		{
			unsigned p = bgra[y*width + x];
			raw[pos++] = (p>>16)&255;
			raw[pos++] = (p>>8)&255;
			raw[pos++] = p&255;
		}
	}
	for (i=0 ; i<rawlen ; i++)
	{
		a = (a + raw[i]) % 65521;
		b = (b + a) % 65521;
	}

	nblocks = (rawlen + 65534) / 65535;
	zlen = 2 + rawlen + nblocks*5 + 4;
	z = (byte *)malloc (zlen);
	pos = 0;
	z[pos++] = 0x78; z[pos++] = 0x01;
	remaining = rawlen;
	i = 0;
	while (remaining > 0)
	{
		int n = remaining > 65535 ? 65535 : remaining;
		z[pos++] = (n == remaining) ? 1 : 0;
		z[pos++] = n & 255; z[pos++] = (n>>8)&255;
		z[pos++] = (~n) & 255; z[pos++] = ((~n)>>8)&255;
		memcpy (z+pos, raw+i, n);
		pos += n; i += n; remaining -= n;
	}
	{
		unsigned adler = (b<<16) | a;
		z[pos++] = (adler>>24)&255; z[pos++] = (adler>>16)&255; z[pos++] = (adler>>8)&255; z[pos++] = adler&255;
	}

	fwrite ("\x89PNG\r\n\x1a\n", 1, 8, f);
	ihdr[0] = (width>>24)&255; ihdr[1] = (width>>16)&255; ihdr[2] = (width>>8)&255; ihdr[3] = width&255;
	ihdr[4] = (height>>24)&255; ihdr[5] = (height>>16)&255; ihdr[6] = (height>>8)&255; ihdr[7] = height&255;
	ihdr[8] = 8; ihdr[9] = 2; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
	png_write_chunk (f, "IHDR", ihdr, 13);
	png_write_chunk (f, "IDAT", z, pos);
	png_write_chunk (f, "IEND", NULL, 0);
	fclose (f);
	free (raw);
	free (z);
}

void VID_RTScreenshot_f (void)
{
	char	name[MAX_OSPATH];
	int		i;

	if (Cmd_Argc () >= 2)
		sprintf (name, "%s/%s", com_gamedir, Cmd_Argv (1));
	else
	{
		for (i=0 ; i<=999 ; i++)
		{
			sprintf (name, "%s/rtquake%03i.png", com_gamedir, i);
			if (Sys_FileTime (name) == -1)
				break;
		}
	}
	if (vid_rt_present)
		DXR_ReadbackPresent (present_buf);
	else
		VID_ComposePresentBuffer ();
	VID_WritePNG (name, present_buf, vid.width, vid.height);
	Con_Printf ("Wrote %s\n", name);
}

void VID_AutoShot_f (void)
{
	if (Cmd_Argc () < 3)
	{
		Con_Printf ("usage: rt_autoshot <frames> <filename>\n");
		return;
	}
	autoshot_frames = vid_rt_frames + Q_atoi (Cmd_Argv (1));
	if (strchr (Cmd_Argv (2), ':') || Cmd_Argv (2)[0] == '/' || Cmd_Argv (2)[0] == '\\')
		strcpy (autoshot_name, Cmd_Argv (2));
	else
		sprintf (autoshot_name, "%s/%s", com_gamedir, Cmd_Argv (2));
}

/*
=================
Misc interface functions required by the engine
=================
*/
int VID_SetMode (int modenum, unsigned char *palette)
{
	VID_SetPalette (palette);
	return 1;
}

#ifdef _WIN32		// (macros that expand to nothing elsewhere, see quakedef.h)
void VID_LockBuffer (void) {}
void VID_UnlockBuffer (void) {}
#endif
int VID_ForceUnlockedAndReturnState (void) { return 0; }
void VID_ForceLockState (int lk) {}
void VID_SetDefaultMode (void) {}
void VID_HandlePause (qboolean pause)
{
	if ((modestate == MS_WINDOWED) && _windowed_mouse.value)
	{
		if (pause) { IN_DeactivateMouse (); IN_ShowMouse (); }
		else { IN_ActivateMouse (); IN_HideMouse (); }
	}
}

void D_BeginDirectRect (int x, int y, byte *pbitmap, int width, int height) {}
void D_EndDirectRect (int x, int y, int width, int height) {}

#ifdef _WIN32
/*
=================
Window handling
=================
*/
static void VID_UpdateWindowStatus (void)
{
	RECT	r;
	POINT	p;

	if (!mainwindow)
		return;
	GetClientRect (mainwindow, &r);
	p.x = 0; p.y = 0;
	ClientToScreen (mainwindow, &p);
	window_rect.left = p.x;
	window_rect.top = p.y;
	window_rect.right = p.x + r.right;
	window_rect.bottom = p.y + r.bottom;
	window_x = p.x;
	window_y = p.y;
	window_width = r.right;
	window_height = r.bottom;
	window_center_x = (window_rect.left + window_rect.right) / 2;
	window_center_y = (window_rect.top + window_rect.bottom) / 2;
	IN_UpdateClipCursor ();
}

static void ClearAllStates (void)
{
	int		i;

	for (i=0 ; i<256 ; i++)
		Key_Event (i, false);
	Key_ClearStates ();
	IN_ClearStates ();
}

static void AppActivate (BOOL fActive, BOOL minimize)
{
	static BOOL	sound_active;

	ActiveApp = fActive;
	Minimized = minimize;
	VID_ExclusiveFocus (fActive);

	if (!ActiveApp && sound_active)
	{
		S_BlockSound ();
		S_ClearBuffer ();
		sound_active = false;
	}
	else if (ActiveApp && !sound_active)
	{
		S_UnblockSound ();
		S_ClearBuffer ();
		sound_active = true;
	}

	if (ActiveApp)
	{
		if (modestate == MS_FULLDIB || _windowed_mouse.value)
		{
			IN_ActivateMouse ();
			IN_HideMouse ();
		}
	}
	else
	{
		IN_DeactivateMouse ();
		IN_ShowMouse ();
	}
}

static byte scantokey[128] =
{
//  0           1       2       3       4       5       6       7
//  8           9       A       B       C       D       E       F
	0  ,    27,     '1',    '2',    '3',    '4',    '5',    '6',
	'7',    '8',    '9',    '0',    '-',    '=',    K_BACKSPACE, 9, // 0
	'q',    'w',    'e',    'r',    't',    'y',    'u',    'i',
	'o',    'p',    '[',    ']',    13 ,    K_CTRL,'a',  's',      // 1
	'd',    'f',    'g',    'h',    'j',    'k',    'l',    ';',
	'\'' ,    '`',    K_SHIFT,'\\',  'z',    'x',    'c',    'v',      // 2
	'b',    'n',    'm',    ',',    '.',    '/',    K_SHIFT,'*',
	K_ALT,' ',   0  ,    K_F1, K_F2, K_F3, K_F4, K_F5,   // 3
	K_F6, K_F7, K_F8, K_F9, K_F10,  K_PAUSE,    0  , K_HOME,
	K_UPARROW,K_PGUP,'-',K_LEFTARROW,'5',K_RIGHTARROW,'+',K_END, //4
	K_DOWNARROW,K_PGDN,K_INS,K_DEL,0,0,             0,              K_F11,
	K_F12,0  ,    0  ,    0  ,    0  ,    0  ,    0  ,    0,        // 5
	0  ,    0  ,    0  ,    0  ,    0  ,    0  ,    0  ,    0,
	0  ,    0  ,    0  ,    0  ,    0  ,    0  ,    0  ,    0,        // 6
	0  ,    0  ,    0  ,    0  ,    0  ,    0  ,    0  ,    0,
	0  ,    0  ,    0  ,    0  ,    0  ,    0  ,    0  ,    0         // 7
};

static int MapKey (LPARAM key)
{
	int k = (int)((key>>16)&255);
	if (k > 127)
		return 0;
	return scantokey[k];
}

LONG WINAPI MainWndProc (HWND hWnd, UINT uMsg, WPARAM wParam, LPARAM lParam)
{
	LONG			lRet = 0;
	int				fActive, fMinimized, temp;
	PAINTSTRUCT		ps;

	switch (uMsg)
	{
		case WM_CREATE:
			break;

		case WM_SYSCOMMAND:
			switch (wParam & ~0x0F)
			{
				case SC_SCREENSAVE:
				case SC_MONITORPOWER:
					if (modestate != MS_WINDOWED)
						break;
				default:
					lRet = (LONG)DefWindowProc (hWnd, uMsg, wParam, lParam);
			}
			break;

		case WM_MOVE:
			VID_UpdateWindowStatus ();
			break;

		case WM_SIZE:
			Minimized = false;
			if (!(wParam & SIZE_RESTORED))
			{
				if (wParam & SIZE_MINIMIZED)
					Minimized = true;
			}
			VID_UpdateWindowStatus ();
			break;

		case WM_SYSCHAR:
			break;

		case WM_ACTIVATE:
			fActive = LOWORD(wParam);
			fMinimized = (BOOL) HIWORD(wParam);
			AppActivate (!(fActive == WA_INACTIVE), fMinimized);
			ClearAllStates ();
			break;

		case WM_PAINT:
			BeginPaint (hWnd, &ps);
			if (vid_initialized && present_buf && !vid_rt_present)
				VID_Blit ();
			EndPaint (hWnd, &ps);
			break;

		case WM_KEYDOWN:
		case WM_SYSKEYDOWN:
			Key_Event (MapKey (lParam), true);
			break;

		case WM_KEYUP:
		case WM_SYSKEYUP:
			Key_Event (MapKey (lParam), false);
			break;

		case WM_LBUTTONDOWN:
		case WM_LBUTTONUP:
		case WM_RBUTTONDOWN:
		case WM_RBUTTONUP:
		case WM_MBUTTONDOWN:
		case WM_MBUTTONUP:
		case WM_MOUSEMOVE:
			temp = 0;
			if (wParam & MK_LBUTTON)
				temp |= 1;
			if (wParam & MK_RBUTTON)
				temp |= 2;
			if (wParam & MK_MBUTTON)
				temp |= 4;
			IN_MouseEvent (temp);
			break;

		case WM_MOUSEWHEEL:
			if ((short) HIWORD(wParam) > 0)
			{
				Key_Event (K_MWHEELUP, true);
				Key_Event (K_MWHEELUP, false);
			}
			else
			{
				Key_Event (K_MWHEELDOWN, true);
				Key_Event (K_MWHEELDOWN, false);
			}
			break;

		case WM_CLOSE:
			Sys_Quit ();
			break;

		default:
			lRet = (LONG)DefWindowProc (hWnd, uMsg, wParam, lParam);
			break;
	}

	return lRet;
}
#endif	// _WIN32
