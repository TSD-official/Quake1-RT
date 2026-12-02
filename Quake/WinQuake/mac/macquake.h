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
// macquake.h -- what the shared code takes from winquake.h in the Windows
// builds, for the macOS build (Apple silicon, Metal).
//
// The platform code of this build: mac/sys_mac.m (start, files, time, errors),
// mac/vid_mac.m (the window, the keyboard and the mouse), mac/snd_mac.c (sound
// through Core Audio) and mtl/mtl_backend.mm, the Metal backend, which presents
// every frame of this build and traces with Metal ray tracing.

#ifndef __MACQUAKE_H__
#define __MACQUAKE_H__

typedef enum {MS_WINDOWED, MS_FULLSCREEN, MS_FULLDIB, MS_UNINIT} modestate_t;

extern modestate_t	modestate;

// the CAMetalLayer of the game's window (what the Metal backend draws into)
extern void			*mainwindow;
extern qboolean		ActiveApp, Minimized;

extern cvar_t		_windowed_mouse;
extern cvar_t		vid_refresh, vid_hidpi;		// (vid_rt.c) what -refresh and -hidpi say for one run

int VID_ForceUnlockedAndReturnState (void);
void VID_ForceLockState (int lk);
void VID_SetDefaultMode (void);

void IN_ShowMouse (void);
void IN_DeactivateMouse (void);
void IN_HideMouse (void);
void IN_ActivateMouse (void);
void IN_ClearStates (void);
void IN_UpdateClipCursor (void);

void S_BlockSound (void);
void S_UnblockSound (void);

// RTQuake video hooks (vid_rt.c)
extern unsigned	*vid_rt_image;		// screen-sized 0x00RRGGBB image shown where the 8-bit buffer holds 255
extern int		vid_rt_active;		// nonzero while an RT backend owns the 3D viewport
extern void		(*vid_rt_present)(void);	// presentation: always the Metal backend's in this build
extern int		vid_rt_frames;		// number of presented frames
void VID_WritePNG (const char *path, const unsigned *bgra, int width, int height);
const unsigned *VID_GetPresentBuffer (void);
void VID_MenuInit (void);

// the window (mac/vid_mac.m)
void MacVID_ScreenSize (int *width, int *height);	// the main display, in pixels
// Opens the game's window with a Metal layer of width x height pixels and returns
// the layer.  A window shows the image at one pixel a point (magnified on a Retina
// display, -hidpi: at the display's own pixel size); fullscreen 1: a borderless window
// that covers the display, the image stretched over it; fullscreen 2 (-exclusive): the
// display is captured for the game and put into the mode of that size, if it has one.
void *MacVID_CreateWindow (int width, int height, int fullscreen);
void MacVID_DestroyWindow (void);
qboolean MacVID_IsExclusive (void);	// the display is the game's alone (it could be captured)
// A fullscreen window makes room for what the system is about to show (an alert): it
// leaves the screen, and an exclusive display goes back to the desktop.
void MacVID_StepAside (void);
void MacVID_PumpEvents (void);		// the window's events: keys, mouse, focus, close
// the console is echoed to the standard output (the -stdout switch); set: 0 or 1, -1 only asks
int Sys_StdoutEcho (int set);
void MacVID_SetVsync (int on);		// presents wait for the display's refresh (see mtl_backend.mm)
double MacVID_RefreshRate (void);	// refreshes a second of the display the window is on

#endif
