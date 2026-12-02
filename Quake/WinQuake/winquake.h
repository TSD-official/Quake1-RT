/*
Copyright (C) 1996-1997 Id Software, Inc.

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.

See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program; if not, write to the Free Software
Foundation, Inc., 59 Temple Place - Suite 330, Boston, MA  02111-1307, USA.

*/
// winquake.h: Win32-specific Quake header file (RTQuake: MGL/DirectDraw removed)

#ifndef __WINQUAKE_H__
#define __WINQUAKE_H__

#include <windows.h>
#ifndef WM_MOUSEWHEEL
#define WM_MOUSEWHEEL                   0x020A
#endif

#ifndef SERVERONLY
#include <dsound.h>
#endif

extern	HINSTANCE	global_hInstance;
extern	int			global_nCmdShow;

#ifndef SERVERONLY

extern qboolean			DDActive;
extern LPDIRECTSOUND pDS;
extern LPDIRECTSOUNDBUFFER pDSBuf;

extern DWORD gSndBufSize;

void	VID_LockBuffer (void);
void	VID_UnlockBuffer (void);

#endif

typedef enum {MS_WINDOWED, MS_FULLSCREEN, MS_FULLDIB, MS_UNINIT} modestate_t;

extern modestate_t	modestate;

extern HWND			mainwindow;
extern qboolean		ActiveApp, Minimized;

extern qboolean	WinNT;

int VID_ForceUnlockedAndReturnState (void);
void VID_ForceLockState (int lk);

void IN_ShowMouse (void);
void IN_DeactivateMouse (void);
void IN_HideMouse (void);
void IN_ActivateMouse (void);
void IN_RestoreOriginalMouseState (void);
void IN_SetQuakeMouseState (void);
void IN_MouseEvent (int mstate);
void IN_ClearStates (void);

extern qboolean	winsock_lib_initialized;

extern cvar_t		_windowed_mouse;

extern int		window_center_x, window_center_y;
extern RECT		window_rect;

extern qboolean	mouseinitialized;
extern HWND		hwnd_dialog;

extern HANDLE	hinput, houtput;

void IN_UpdateClipCursor (void);
void CenterWindow(HWND hWndCenter, int width, int height, BOOL lefttopjustify);

void S_BlockSound (void);
void S_UnblockSound (void);

void VID_SetDefaultMode (void);

// RTQuake video hooks (vid_rt.c)
extern unsigned	*vid_rt_image;		// screen-sized 0x00RRGGBB image shown where the 8-bit buffer holds 255
extern int		vid_rt_active;		// nonzero while an RT backend owns the 3D viewport
extern void		(*vid_rt_present)(void);	// if set, presentation is delegated (D3D12 swapchain)
// the console is echoed to the standard output (the -stdout switch); set: 0 or 1, -1 only asks (sys_win.c)
int Sys_StdoutEcho (int set);
// the video mode of the Windows builds (vid_rt.c): a window, the fullscreen window, or the
// display in the mode of the game's size (exclusive)
qboolean VID_IsExclusive (void);
void VID_LeaveExclusive (void);			// before an error is shown: the display is the desktop's again
extern int		vid_rt_frames;		// number of presented frames
void VID_WritePNG (const char *path, const unsigned *bgra, int width, int height);
const unsigned *VID_GetPresentBuffer (void);
void VID_MenuInit (void);

#endif
