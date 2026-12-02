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
// vid_mac.m -- the window of the macOS build, its keyboard and its mouse.
//
// vid_rt.c is the video driver of this build as well: the 8-bit buffer, the
// palette, screenshots.  What it does through Win32 there is here: a Cocoa
// window whose view is backed by a Metal layer, and the events of that window
// turned into Quake's key events and mouse movement (what in_win.c and the
// window procedure of vid_rt.c do on Windows).  The game runs its own loop, so
// the events are taken from the queue once a frame (MacVID_PumpEvents).
//
// The image.  The Metal layer's drawable has the size the game renders at
// (-width, -height); Core Animation scales it to the view.  A window is that
// many points large, so on a Retina display the image is magnified by the
// display's scale (2), pixel for pixel; -hidpi makes the window that many
// physical pixels large instead.  -fullscreen is a borderless window over the
// whole display (below the camera housing), the image stretched to it.
//
// -exclusive is the fullscreen in which the display is the game's alone: the
// display is captured (CGDisplayCapture: nothing else is drawn on it, and no
// other application hears of what happens to it) and put into the mode that has
// exactly the game's size in pixels, at the highest refresh rate that mode comes
// with.  The image is then the display's own picture, pixel for pixel, and a
// display that refreshes faster at a lower resolution does so: a 4K television
// at 60 Hz runs at 120 Hz in 1920x1080.  A display that has no mode of the
// game's size keeps its own, and the image is stretched to it as in -fullscreen.
// The display goes back to the desktop, in the mode it had, when the game ends,
// when another application comes to the front, and before an error is shown.

#import <Cocoa/Cocoa.h>
#import <QuartzCore/CAMetalLayer.h>
#import <Metal/Metal.h>
#include <Carbon/Carbon.h>		// kVK_ virtual key codes
#include <IOKit/graphics/IOGraphicsTypes.h>	// kDisplayModeInterlacedFlag

#include "quakedef.h"
#include "macquake.h"

void			*mainwindow;

static NSWindow		*vid_window;
static NSView		*vid_view;
static CAMetalLayer	*vid_layer;
static qboolean		vid_quit;				// the window was asked to close
static qboolean		vid_fullscreen_window;	// the window covers its display (-fullscreen, -exclusive)
static qboolean		vid_front;				// ... and is where it belongs while the game is the application in front
static qboolean		vid_was_active;			// the game has been the application in front since the window was made
static double		vid_window_time;		// Sys_FloatTime when the window was made

// -exclusive
static qboolean		vid_exclusive;			// the display is to be the game's alone
static qboolean		vid_exclusive_on;		// ... and is, now
static CGDirectDisplayID vid_display;		// the display the window is on
static CGDisplayModeRef	vid_desktop_mode;	// the mode the game found it in
static CGDisplayModeRef	vid_game_mode;		// the mode it has while it is the game's (NULL: the same)
static struct { CGDirectDisplayID display; CGPoint origin; } vid_arrangement[16];	// where the displays lay before that mode
static uint32_t		vid_arrangement_count;

// mouse
cvar_t			m_filter = {"m_filter", "0"};
// (there is no joystick code in this build; the cvar keeps its line in a config.cfg
// that is shared with the Windows builds)
cvar_t			in_joystick = {"joystick", "0", true};
static qboolean	mouse_avail;			// not -nomouse
static qboolean	mouse_captured;			// the pointer is hidden and its movement is the game's
static float	mouse_dx, mouse_dy;		// movement since the last IN_Move
static float	mouse_seen_dx, mouse_seen_dy;	// all movement that arrived (-inputtest reads it)
static float	old_mouse_x, old_mouse_y;
static unsigned	mouse_buttons_down;
static unsigned	key_modifiers;			// modifier flags of the last flagsChanged event

static void ClearAllStates (void);

//============================================================================
// window
//============================================================================
@interface QuakeView : NSView
@end

@implementation QuakeView
- (BOOL)acceptsFirstResponder { return YES; }
- (BOOL)isOpaque { return YES; }
- (BOOL)acceptsFirstMouse:(NSEvent *)event { return YES; }
// the keys are taken from the event queue (MacVID_PumpEvents); nothing is left to beep about
- (void)keyDown:(NSEvent *)event {}
- (void)keyUp:(NSEvent *)event {}
@end

// A window without a title bar does not become the key window of its own accord
// (-[NSWindow canBecomeKeyWindow] is NO for it), and the fullscreen window has
// none.  The game takes the pointer while its window is the key window: in
// fullscreen it never was, and the mouse did nothing there.
@interface QuakeWindow : NSWindow
@end

@implementation QuakeWindow
- (BOOL)canBecomeKeyWindow { return YES; }
- (BOOL)canBecomeMainWindow { return YES; }
@end

@interface QuakeWindowDelegate : NSObject <NSWindowDelegate>
@end

@implementation QuakeWindowDelegate
- (BOOL)windowShouldClose:(NSWindow *)sender
{
	vid_quit = true;		// Sys_Quit from the frame loop, not from inside the event
	return NO;
}

// "Quit RTQuake" of the menu, Command-Q.  (Not performClose: a window without a close
// button, the fullscreen window, answers that with a beep.)
- (void)quitGame:(id)sender
{
	vid_quit = true;
}

- (void)windowDidBecomeKey:(NSNotification *)note
{
	ActiveApp = true;
	ClearAllStates ();
}

- (void)windowDidResignKey:(NSNotification *)note
{
	ActiveApp = false;
	IN_DeactivateMouse ();
	ClearAllStates ();
}

- (void)windowDidMiniaturize:(NSNotification *)note { Minimized = true; }
- (void)windowDidDeminiaturize:(NSNotification *)note { Minimized = false; }
@end

static QuakeWindowDelegate	*vid_delegate;

// the screen of the game's display, as AppKit sees it now (in the mode the display has now)
static NSScreen *MacVID_Screen (void)
{
	if (vid_display)
	{
		for (NSScreen *screen in [NSScreen screens])
			if ([screen.deviceDescription[@"NSScreenNumber"] unsignedIntValue] == vid_display)
				return screen;
	}
	return vid_window.screen ?: [NSScreen mainScreen];
}

void MacVID_ScreenSize (int *width, int *height)
{
	@autoreleasepool
	{
		NSScreen	*screen = MacVID_Screen ();
		NSRect		frame = screen.frame;
		CGFloat		scale = screen.backingScaleFactor;

		// (the strip beside the camera housing is not used)
		frame.size.height -= screen.safeAreaInsets.top;
		*width = (int)(frame.size.width * scale);
		*height = (int)(frame.size.height * scale);
	}
}

double MacVID_RefreshRate (void)
{
	NSScreen	*screen;
	NSInteger	hz;

	// (the mode the game put its display into says it at once and exactly)
	if (vid_exclusive_on && vid_game_mode && CGDisplayModeGetRefreshRate (vid_game_mode) > 1)
		return CGDisplayModeGetRefreshRate (vid_game_mode);
	screen = vid_window.screen ?: [NSScreen mainScreen];
	hz = screen.maximumFramesPerSecond;
	return hz > 1 ? (double)hz : 60.0;
}

void MacVID_SetVsync (int on)
{
	if (vid_layer && vid_layer.displaySyncEnabled != (on != 0))
		vid_layer.displaySyncEnabled = (on != 0);
}

qboolean MacVID_IsExclusive (void)
{
	return vid_exclusive;
}

static void MacVID_MakeMenu (void)
{
	NSMenu		*bar = [[NSMenu alloc] init];
	NSMenuItem	*appItem = [[NSMenuItem alloc] init];
	NSMenu		*appMenu = [[NSMenu alloc] init];
	NSMenuItem	*quit;

	[appMenu addItemWithTitle:@"Hide RTQuake" action:@selector(hide:) keyEquivalent:@"h"];
	[appMenu addItem:[NSMenuItem separatorItem]];
	quit = [appMenu addItemWithTitle:@"Quit RTQuake" action:@selector(quitGame:) keyEquivalent:@"q"];
	quit.target = vid_delegate;
	appItem.submenu = appMenu;
	[bar addItem:appItem];
	NSApp.mainMenu = bar;
}

//============================================================================
// -exclusive: the display is the game's alone
//============================================================================

// The mode the display has while it is the game's: one of exactly the game's size in
// pixels, so that the image is the display's own picture and nothing scales it.  Of
// those a mode whose points are its pixels rather than a HiDPI one, and of those the
// one with the highest refresh rate (-refresh <Hz>, vid_refresh: with the rate nearest to
// that).
// A display without such a mode keeps the one it is in.
static void MacVID_ChooseMode (int width, int height)
{
	NSDictionary		*options = @{ (__bridge NSString *)kCGDisplayShowDuplicateLowResolutionModes : @YES };
	NSArray				*modes = CFBridgingRelease (CGDisplayCopyAllDisplayModes (vid_display, (__bridge CFDictionaryRef)options));
	CGDisplayModeRef	best = NULL;
	double				want = 0, best_hz = 0;
	int					i, best_rank = -1;

	if ((i = COM_CheckParm ("-refresh")) && i < com_argc-1)
		want = Q_atof (com_argv[i+1]);
	else if (vid_refresh.value > 0)
		want = vid_refresh.value;

	vid_desktop_mode = CGDisplayCopyDisplayMode (vid_display);
	vid_game_mode = NULL;
	for (id m in modes)
	{
		CGDisplayModeRef	mode = (__bridge CGDisplayModeRef)m;
		double				hz = CGDisplayModeGetRefreshRate (mode);
		int					rank;
		qboolean			better;

		if ((int)CGDisplayModeGetPixelWidth (mode) != width || (int)CGDisplayModeGetPixelHeight (mode) != height)
			continue;
		if (CGDisplayModeGetIOFlags (mode) & kDisplayModeInterlacedFlag)
			continue;
		rank = ((int)CGDisplayModeGetWidth (mode) == width ? 2 : 0) + (CGDisplayModeIsUsableForDesktopGUI (mode) ? 1 : 0);
		if (rank != best_rank)
			better = rank > best_rank;
		else if (want > 0)
			better = fabs (hz - want) < fabs (best_hz - want);
		else
			better = hz > best_hz;
		if (!best || better)
		{
			best = mode;
			best_rank = rank;
			best_hz = hz;
		}
	}

	if (!best)
	{
		Con_SafePrintf ("Video: the display has no mode of %ix%i pixels: it keeps its %ix%i, and the image is scaled to that\n", width, height,
			(int)CGDisplayModeGetPixelWidth (vid_desktop_mode), (int)CGDisplayModeGetPixelHeight (vid_desktop_mode));
		return;
	}
	if (vid_desktop_mode && CFEqual (best, vid_desktop_mode))
		return;				// the display is in that mode already
	vid_game_mode = CGDisplayModeRetain (best);
	Con_SafePrintf ("Video: the display runs in its %ix%i mode at %.0f Hz while it is the game's (the desktop: %ix%i at %.0f Hz)\n", width, height, best_hz,
		(int)CGDisplayModeGetPixelWidth (vid_desktop_mode), (int)CGDisplayModeGetPixelHeight (vid_desktop_mode), CGDisplayModeGetRefreshRate (vid_desktop_mode));
}

// The display becomes the game's: captured, and in the game's mode.  Only this display:
// the others stay as they are and can be used.  (A captured display changes its mode
// without the other applications being told, so their windows stay where they are.)
static qboolean MacVID_EnterExclusive (void)
{
	if (vid_exclusive_on)
		return true;
	if (CGDisplayCapture (vid_display) != kCGErrorSuccess)
		return false;
	vid_exclusive_on = true;
	if (vid_game_mode)
	{
		// (a display of another size is laid out anew among the others: where they all lie now)
		CGDirectDisplayID	displays[16];
		uint32_t			i;

		vid_arrangement_count = 0;
		if (CGGetActiveDisplayList (16, displays, &vid_arrangement_count) != kCGErrorSuccess)
			vid_arrangement_count = 0;
		for (i=0 ; i<vid_arrangement_count ; i++)
		{
			vid_arrangement[i].display = displays[i];
			vid_arrangement[i].origin = CGDisplayBounds (displays[i]).origin;
		}
		if (CGDisplaySetDisplayMode (vid_display, vid_game_mode, NULL) != kCGErrorSuccess)
		{
			// (the display stays in the desktop's mode; the image is scaled to it)
			CGDisplayModeRelease (vid_game_mode);
			vid_game_mode = NULL;
		}
		else
		{
			// AppKit's screen follows the display, and the window is laid out by that screen
			double	until = Sys_FloatTime () + 0.5;
			size_t	w = CGDisplayModeGetWidth (vid_game_mode), h = CGDisplayModeGetHeight (vid_game_mode);

			while (Sys_FloatTime () < until)
			{
				NSRect frame = MacVID_Screen ().frame;
				if ((size_t)frame.size.width == w && (size_t)frame.size.height == h)
					break;
				CFRunLoopRunInMode (kCFRunLoopDefaultMode, 0.005, false);
				usleep (1000);
			}
		}
	}
	return true;
}

// The display goes back to the desktop: in the mode it had, and where it lay among the
// other displays.  The mode alone is not enough while the game lives on (another
// application in front): the system has laid the displays out anew for the game's mode,
// and going back to the desktop's mode does not undo that; a television above the
// built-in display was beside it from then on, until the game ended.
static void MacVID_LeaveExclusive (void)
{
	if (!vid_exclusive_on)
		return;
	if (vid_game_mode && vid_desktop_mode)
	{
		CGDisplayConfigRef	config;
		CGError				err = CGBeginDisplayConfiguration (&config);
		uint32_t			i;

		if (err == kCGErrorSuccess)
		{
			CGConfigureDisplayWithDisplayMode (config, vid_display, vid_desktop_mode, NULL);
			for (i=0 ; i<vid_arrangement_count ; i++)
				CGConfigureDisplayOrigin (config, vid_arrangement[i].display, (int32_t)vid_arrangement[i].origin.x, (int32_t)vid_arrangement[i].origin.y);
			err = CGCompleteDisplayConfiguration (config, kCGConfigureForAppOnly);
		}
		// (what the user has set up in the system's settings, if that could not be done)
		if (err != kCGErrorSuccess)
			CGRestorePermanentDisplayConfiguration ();
	}
	CGDisplayRelease (vid_display);
	vid_exclusive_on = false;
}

//============================================================================
// the fullscreen window and the application in front
//============================================================================

// what a fullscreen window covers of a screen: all of it but the strip beside the camera housing
static NSRect MacVID_FullscreenFrame (NSScreen *screen)
{
	NSRect	frame = screen.frame;

	frame.size.height -= screen.safeAreaInsets.top;
	return frame;
}

// Puts the fullscreen window where it belongs while the game is the application in
// front, or out of the way of the application that is.
//
// In front the window lies above the menu bar and the Dock, which are hidden; on a
// display that is the game's alone, above the shield that covers that display.  A
// window up there lies above the windows of every application, so it comes down when
// another application comes to the front (Command-Tab), which could otherwise not be
// seen.  A fullscreen window then is a window like any other.  An exclusive display
// goes back to the desktop, and the game waits as a minimized one does until it is in
// front again.
static void MacVID_SetFront (qboolean front)
{
	if (!vid_window || !vid_fullscreen_window)
		return;
	vid_front = front;
	if (front)
	{
		if (vid_exclusive && !vid_exclusive_on)
		{
			// (a display that cannot be captured any more: a fullscreen window from here on)
			if (!MacVID_EnterExclusive ())
				vid_exclusive = false;
			else if (vid_was_active)
				Con_Printf ("Video: the game is in front again: the display is the game's\n");
		}
		[vid_window setFrame:MacVID_FullscreenFrame (MacVID_Screen ()) display:YES];
		vid_window.level = vid_exclusive_on ? CGShieldingWindowLevel () : NSMainMenuWindowLevel + 1;
		NSApp.presentationOptions = NSApplicationPresentationHideDock | NSApplicationPresentationHideMenuBar;
		[vid_window makeKeyAndOrderFront:nil];
		Minimized = false;
	}
	else
	{
		IN_DeactivateMouse ();
		if (vid_exclusive_on)
		{
			[vid_window orderOut:nil];
			MacVID_LeaveExclusive ();
			Minimized = true;
			Con_Printf ("Video: the game is not the application in front: the display is the desktop's until it is\n");
		}
		else
			vid_window.level = NSNormalWindowLevel;
	}
}

// once a frame: is the game still the application in front?
static void MacVID_UpdateFront (void)
{
	qboolean	active;

	if (!vid_window || !vid_fullscreen_window)
		return;
	active = NSApp.active;
	if (active)
		vid_was_active = true;
	// (a game that was just started is on its way to the front: it has three seconds for that)
	else if (!vid_was_active && Sys_FloatTime () - vid_window_time < 3.0)
		return;
	if (active != vid_front)
		MacVID_SetFront (active);
}

// The system is about to show something of its own (the alert of Sys_Error): a
// fullscreen window makes room for it.  That window lies above everything else on its
// display, an alert included, and a game that waits for a click on an alert nobody can
// see is a game that stands still for no visible reason.
void MacVID_StepAside (void)
{
	@autoreleasepool
	{
		IN_DeactivateMouse ();
		if (!vid_window || !vid_fullscreen_window)
			return;
		[vid_window orderOut:nil];
		MacVID_LeaveExclusive ();
		NSApp.presentationOptions = NSApplicationPresentationDefault;
		vid_front = false;
	}
}

void *MacVID_CreateWindow (int width, int height, int fullscreen)
{
	@autoreleasepool
	{
		// (the display the keyboard is on; a window made again stays on its display)
		NSScreen			*screen = MacVID_Screen ();
		CGFloat				scale;
		NSRect				frame;
		NSWindowStyleMask	style;

		vid_fullscreen_window = fullscreen != 0;
		vid_exclusive = fullscreen == 2;
		vid_display = [screen.deviceDescription[@"NSScreenNumber"] unsignedIntValue];
		if (vid_exclusive)
		{
			MacVID_ChooseMode (width, height);
			if (MacVID_EnterExclusive ())
				screen = MacVID_Screen ();		// as it is in the game's mode
			else
			{
				Con_SafePrintf ("Video: the display could not be captured: -exclusive is a fullscreen window this time\n");
				vid_exclusive = false;
			}
		}
		scale = screen.backingScaleFactor;
		if (fullscreen)
		{
			frame = MacVID_FullscreenFrame (screen);
			style = NSWindowStyleMaskBorderless;
		}
		else
		{
			CGFloat k = (COM_CheckParm ("-hidpi") || vid_hidpi.value > 0) ? 1.0 / scale : 1.0;
			frame = NSMakeRect (0, 0, width * k, height * k);
			style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable;
		}

		vid_window = [[QuakeWindow alloc] initWithContentRect:frame styleMask:style backing:NSBackingStoreBuffered defer:NO screen:screen];
		vid_window.title = @"RTQuake - ray traced Quake";
		vid_window.releasedWhenClosed = NO;
		vid_window.acceptsMouseMovedEvents = YES;
		vid_window.backgroundColor = [NSColor blackColor];
		vid_window.opaque = YES;
		vid_delegate = [[QuakeWindowDelegate alloc] init];
		vid_window.delegate = vid_delegate;

		vid_layer = [CAMetalLayer layer];
		vid_layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
		vid_layer.framebufferOnly = NO;			// the backend copies its finished image into the drawable
		vid_layer.drawableSize = CGSizeMake (width, height);
		vid_layer.opaque = YES;
		vid_layer.displaySyncEnabled = NO;		// vid_vsync and frame generation switch it on (MacVID_SetVsync)
		vid_layer.maximumDrawableCount = 3;
		vid_layer.allowsNextDrawableTimeout = YES;
		vid_layer.contentsGravity = kCAGravityResize;
		// whole pixels where the image is magnified by a whole number (a window on a Retina display)
		{
			double mx = frame.size.width * scale / width, my = frame.size.height * scale / height;
			BOOL whole = fabs (mx - floor (mx + 0.5)) < 0.01 && fabs (my - floor (my + 0.5)) < 0.01 && fabs (mx - my) < 0.01;
			vid_layer.magnificationFilter = whole ? kCAFilterNearest : kCAFilterLinear;
			vid_layer.minificationFilter = kCAFilterLinear;
		}

		vid_view = [[QuakeView alloc] initWithFrame:NSMakeRect (0, 0, frame.size.width, frame.size.height)];
		vid_view.layer = vid_layer;				// layer hosting: the view shows this layer
		vid_view.wantsLayer = YES;
		vid_window.contentView = vid_view;
		[vid_window makeFirstResponder:vid_view];

		MacVID_MakeMenu ();
		vid_window_time = Sys_FloatTime ();
		vid_was_active = false;
		if (fullscreen)
			MacVID_SetFront (true);
		else
		{
			[vid_window center];
			[vid_window makeKeyAndOrderFront:nil];
		}
		[NSApp activateIgnoringOtherApps:YES];

		mainwindow = (__bridge void *)vid_layer;
		ActiveApp = true;
		Minimized = false;
		MacVID_PumpEvents ();
		return mainwindow;
	}
}

void MacVID_DestroyWindow (void)
{
	@autoreleasepool
	{
		IN_DeactivateMouse ();
		if (vid_window)
		{
			vid_window.delegate = nil;
			[vid_window orderOut:nil];
			[vid_window close];
		}
		// (after the window: nobody sees the image stretched over the desktop's mode)
		MacVID_LeaveExclusive ();
		if (vid_game_mode)
			CGDisplayModeRelease (vid_game_mode);
		if (vid_desktop_mode)
			CGDisplayModeRelease (vid_desktop_mode);
		vid_game_mode = vid_desktop_mode = NULL;
		vid_window = nil;
		vid_view = nil;
		vid_layer = nil;
		mainwindow = NULL;
	}
}

//============================================================================
// keyboard
//============================================================================
static int MapKey (unsigned short code)
{
	switch (code)
	{
	case kVK_ANSI_A: return 'a';	case kVK_ANSI_B: return 'b';	case kVK_ANSI_C: return 'c';
	case kVK_ANSI_D: return 'd';	case kVK_ANSI_E: return 'e';	case kVK_ANSI_F: return 'f';
	case kVK_ANSI_G: return 'g';	case kVK_ANSI_H: return 'h';	case kVK_ANSI_I: return 'i';
	case kVK_ANSI_J: return 'j';	case kVK_ANSI_K: return 'k';	case kVK_ANSI_L: return 'l';
	case kVK_ANSI_M: return 'm';	case kVK_ANSI_N: return 'n';	case kVK_ANSI_O: return 'o';
	case kVK_ANSI_P: return 'p';	case kVK_ANSI_Q: return 'q';	case kVK_ANSI_R: return 'r';
	case kVK_ANSI_S: return 's';	case kVK_ANSI_T: return 't';	case kVK_ANSI_U: return 'u';
	case kVK_ANSI_V: return 'v';	case kVK_ANSI_W: return 'w';	case kVK_ANSI_X: return 'x';
	case kVK_ANSI_Y: return 'y';	case kVK_ANSI_Z: return 'z';
	case kVK_ANSI_0: return '0';	case kVK_ANSI_1: return '1';	case kVK_ANSI_2: return '2';
	case kVK_ANSI_3: return '3';	case kVK_ANSI_4: return '4';	case kVK_ANSI_5: return '5';
	case kVK_ANSI_6: return '6';	case kVK_ANSI_7: return '7';	case kVK_ANSI_8: return '8';
	case kVK_ANSI_9: return '9';
	case kVK_ANSI_Minus: return '-';		case kVK_ANSI_Equal: return '=';
	case kVK_ANSI_LeftBracket: return '[';	case kVK_ANSI_RightBracket: return ']';
	case kVK_ANSI_Semicolon: return ';';	case kVK_ANSI_Quote: return '\'';
	case kVK_ANSI_Backslash: return '\\';	case kVK_ANSI_Comma: return ',';
	case kVK_ANSI_Period: return '.';		case kVK_ANSI_Slash: return '/';
	case kVK_ANSI_Grave: return '`';		case kVK_ISO_Section: return '`';
	case kVK_Return: return K_ENTER;		case kVK_Tab: return K_TAB;
	case kVK_Space: return K_SPACE;			case kVK_Delete: return K_BACKSPACE;
	case kVK_Escape: return K_ESCAPE;		case kVK_ForwardDelete: return K_DEL;
	case kVK_Help: return K_INS;			case kVK_Home: return K_HOME;
	case kVK_End: return K_END;				case kVK_PageUp: return K_PGUP;
	case kVK_PageDown: return K_PGDN;
	case kVK_LeftArrow: return K_LEFTARROW;	case kVK_RightArrow: return K_RIGHTARROW;
	case kVK_UpArrow: return K_UPARROW;		case kVK_DownArrow: return K_DOWNARROW;
	case kVK_F1: return K_F1;	case kVK_F2: return K_F2;	case kVK_F3: return K_F3;
	case kVK_F4: return K_F4;	case kVK_F5: return K_F5;	case kVK_F6: return K_F6;
	case kVK_F7: return K_F7;	case kVK_F8: return K_F8;	case kVK_F9: return K_F9;
	case kVK_F10: return K_F10;	case kVK_F11: return K_F11;	case kVK_F12: return K_F12;
	case kVK_F15: return K_PAUSE;
	// the keypad, as the PC keyboard's with Num Lock off
	case kVK_ANSI_Keypad0: return K_INS;		case kVK_ANSI_Keypad1: return K_END;
	case kVK_ANSI_Keypad2: return K_DOWNARROW;	case kVK_ANSI_Keypad3: return K_PGDN;
	case kVK_ANSI_Keypad4: return K_LEFTARROW;	case kVK_ANSI_Keypad5: return '5';
	case kVK_ANSI_Keypad6: return K_RIGHTARROW;	case kVK_ANSI_Keypad7: return K_HOME;
	case kVK_ANSI_Keypad8: return K_UPARROW;	case kVK_ANSI_Keypad9: return K_PGUP;
	case kVK_ANSI_KeypadDecimal: return K_DEL;	case kVK_ANSI_KeypadEnter: return K_ENTER;
	case kVK_ANSI_KeypadPlus: return '+';		case kVK_ANSI_KeypadMinus: return '-';
	case kVK_ANSI_KeypadMultiply: return '*';	case kVK_ANSI_KeypadDivide: return '/';
	}
	return 0;
}

// a modifier key went down or up: the event only says which modifiers are down now
static void MacVID_Modifiers (unsigned flags)
{
	static const struct { unsigned mask; int key; } mods[] =
	{
		{ NSEventModifierFlagShift, K_SHIFT },
		{ NSEventModifierFlagControl, K_CTRL },
		{ NSEventModifierFlagOption, K_ALT },
	};
	int		i;

	for (i=0 ; i<3 ; i++)
		if ((flags ^ key_modifiers) & mods[i].mask)
			Key_Event (mods[i].key, (flags & mods[i].mask) != 0);
	key_modifiers = flags;
}

static void ClearAllStates (void)
{
	int		i;

	for (i=0 ; i<256 ; i++)
		Key_Event (i, false);
	Key_ClearStates ();
	IN_ClearStates ();
	key_modifiers = 0;
	mouse_buttons_down = 0;
}

//============================================================================
// mouse
//============================================================================
// A click goes to the window that lies under the pointer, and the pointer stays where
// it is while it is the game's.  One that stands outside the game's window (on the
// other display, over the terminal the game was started from) is brought into the
// window first: the fire button would otherwise bring another application to the front.
static void MacVID_PointerIntoWindow (void)
{
	NSRect	area;
	NSPoint	at;
	CGFloat	top;

	if (!vid_window)
		return;
	area = [vid_window contentRectForFrameRect:vid_window.frame];
	at = [NSEvent mouseLocation];
	if (NSPointInRect (at, area))
		return;
	// (Quartz counts from the top left corner of the main display, AppKit from its bottom left one)
	top = CGDisplayBounds (CGMainDisplayID ()).size.height;
	CGWarpMouseCursorPosition (CGPointMake (NSMidX (area), top - NSMidY (area)));
}

void IN_ActivateMouse (void)
{
	if (!mouse_avail || mouse_captured)
		return;
	MacVID_PointerIntoWindow ();
	// the pointer stays where it is, hidden; its movement arrives as deltas
	CGAssociateMouseAndMouseCursorPosition (false);
	[NSCursor hide];
	mouse_captured = true;
	mouse_dx = mouse_dy = 0;
	old_mouse_x = old_mouse_y = 0;
}

void IN_DeactivateMouse (void)
{
	int		i;

	if (!mouse_captured)
		return;
	CGAssociateMouseAndMouseCursorPosition (true);
	[NSCursor unhide];
	mouse_captured = false;
	// no button stays down behind the game's back
	for (i=0 ; i<3 ; i++)
		if (mouse_buttons_down & (1u << i))
			Key_Event (K_MOUSE1 + i, false);
	mouse_buttons_down = 0;
}

void IN_ShowMouse (void) {}
void IN_HideMouse (void) {}
void IN_UpdateClipCursor (void) {}

// The pointer is the game's while it plays: the window is in front, and the
// player is in the game rather than in the console or a menu.  A fullscreen
// window keeps it there too, and whatever _windowed_mouse says, as in the Windows
// builds: that setting is the window's.  -nomouse leaves the pointer alone.
static void MacVID_UpdateMouse (void)
{
	// (asked, not remembered: a game started from a terminal does not always come to
	// the front, and the pointer of whoever works in another window is not the game's)
	ActiveApp = NSApp.active && vid_window.keyWindow;

	qboolean want = mouse_avail && ActiveApp && !Minimized
		&& (vid_fullscreen_window || (_windowed_mouse.value && key_dest == key_game && !cl.paused && cls.state == ca_connected && !cls.demoplayback));

	if (want && !mouse_captured)
		IN_ActivateMouse ();
	else if (!want && mouse_captured)
		IN_DeactivateMouse ();
}

static void MacVID_MouseButton (int button, qboolean down)
{
	if (button < 0 || button > 2)
		return;
	if (down)
		mouse_buttons_down |= 1u << button;
	else
		mouse_buttons_down &= ~(1u << button);
	Key_Event (K_MOUSE1 + button, down);
}

void IN_Init (void)
{
	Cvar_RegisterVariable (&m_filter);
	Cvar_RegisterVariable (&in_joystick);
	mouse_avail = !COM_CheckParm ("-nomouse");
}

void IN_Shutdown (void)
{
	IN_DeactivateMouse ();
}

void IN_Commands (void)
{
}

void IN_Accumulate (void)
{
}

void IN_ClearStates (void)
{
	mouse_dx = mouse_dy = 0;
	old_mouse_x = old_mouse_y = 0;
}

/*
===========
IN_Move

the mouse part of in_win.c's IN_MouseMove
===========
*/
void IN_Move (usercmd_t *cmd)
{
	float	mx, my, mouse_x, mouse_y;

	if (!mouse_captured)
		return;

	mx = mouse_dx;
	my = mouse_dy;
	mouse_dx = mouse_dy = 0;

	if (m_filter.value)
	{
		mouse_x = (mx + old_mouse_x) * 0.5f;
		mouse_y = (my + old_mouse_y) * 0.5f;
	}
	else
	{
		mouse_x = mx;
		mouse_y = my;
	}

	old_mouse_x = mx;
	old_mouse_y = my;

	mouse_x *= sensitivity.value;
	mouse_y *= sensitivity.value;

// add mouse X/Y movement to cmd
	if ( (in_strafe.state & 1) || (lookstrafe.value && (in_mlook.state & 1) ))
		cmd->sidemove += m_side.value * mouse_x;
	else
		cl.viewangles[YAW] -= m_yaw.value * mouse_x;

	if (in_mlook.state & 1)
		V_StopPitchDrift ();

	if ( (in_mlook.state & 1) && !(in_strafe.state & 1))
	{
		cl.viewangles[PITCH] += m_pitch.value * mouse_y;
		if (cl.viewangles[PITCH] > 80)
			cl.viewangles[PITCH] = 80;
		if (cl.viewangles[PITCH] < -70)
			cl.viewangles[PITCH] = -70;
	}
	else
	{
		if ((in_strafe.state & 1) && noclip_anglehack)
			cmd->upmove -= m_forward.value * mouse_y;
		else
			cmd->forwardmove -= m_forward.value * mouse_y;
	}
}

//============================================================================
// -inputtest (a diagnostic): posts a few key and mouse events to the game's own
// event queue and logs what arrived, to check the way from an event to the
// game without hands on the keyboard: the console key, a typed command, the
// console key again, then mouse movement and a button with the pointer taken
// for a moment.  Start it with a map (+map start); the lines are in the console
// log (-condebug).
//============================================================================
static void MacVID_PostKey (unsigned short code)
{
	int		down;

	for (down=1 ; down>=0 ; down--)
	{
		NSEvent *e = [NSEvent keyEventWithType:(down ? NSEventTypeKeyDown : NSEventTypeKeyUp) location:NSZeroPoint modifierFlags:0
			timestamp:[NSProcessInfo processInfo].systemUptime windowNumber:vid_window.windowNumber context:nil
			characters:@"" charactersIgnoringModifiers:@"" isARepeat:NO keyCode:code];
		[NSApp postEvent:e atStart:NO];
	}
}

static void MacVID_PostMouse (CGEventType type, int dx, int dy)
{
	CGEventRef	ev = CGEventCreateMouseEvent (NULL, type, CGPointMake (100, 100), kCGMouseButtonLeft);

	CGEventSetIntegerValueField (ev, kCGMouseEventDeltaX, dx);
	CGEventSetIntegerValueField (ev, kCGMouseEventDeltaY, dy);
	[NSApp postEvent:[NSEvent eventWithCGEvent:ev] atStart:NO];
	CFRelease (ev);
}

static void MacVID_InputTest (void)
{
	static int		step, wait;
	static qboolean	had_mouse;
	static float	yaw, pitch;
	static const unsigned short typed[] = { kVK_ANSI_E, kVK_ANSI_C, kVK_ANSI_H, kVK_ANSI_O, kVK_Space,
		kVK_ANSI_K, kVK_ANSI_E, kVK_ANSI_Y, kVK_ANSI_S, kVK_Return };
	int				i;

	if (cls.state != ca_connected || cls.signon != SIGNONS || ++wait < 60)
		return;
	switch (step)
	{
	case 0:
		MacVID_PostKey (kVK_ANSI_Grave);
		break;
	case 5:
		Con_Printf ("inputtest: the console key %s\n", key_dest == key_console ? "opened the console" : "did NOT open the console");
		for (i=0 ; i<(int)(sizeof(typed) / sizeof(typed[0])) ; i++)
			MacVID_PostKey (typed[i]);		// "echo keys" and Enter: the console prints "keys"
		break;
	case 10:
		MacVID_PostKey (kVK_ANSI_Grave);
		break;
	case 15:
		Con_Printf ("inputtest: the console key %s\n", key_dest == key_game ? "closed the console" : "did NOT close the console");
		// what the game goes by when it takes the pointer itself (MacVID_UpdateMouse, which
		// this test stands in for): a window that is not the key window never gets it
		Con_Printf ("inputtest: the game is %sthe application in front and its %s %sthe key window: it %s the pointer\n",
			NSApp.active ? "" : "NOT ", vid_fullscreen_window ? (vid_exclusive_on ? "exclusive display's window is" : "fullscreen window is") : "window is",
			vid_window.keyWindow ? "" : "NOT ", (NSApp.active && vid_window.keyWindow) ? "takes" : "would NOT take");
		had_mouse = mouse_avail;
		mouse_avail = true;
		IN_ActivateMouse ();
		mouse_seen_dx = mouse_seen_dy = 0;
		yaw = cl.viewangles[YAW];
		pitch = cl.viewangles[PITCH];
		MacVID_PostMouse (kCGEventMouseMoved, 40, -10);
		MacVID_PostMouse (kCGEventLeftMouseDown, 0, 0);
		break;
	case 16:
		// (the frame in between has turned the movement into view angles, IN_Move: all of it,
		// or half with m_filter; up and down turns the view only with mouse look on)
		Con_Printf ("inputtest: mouse movement %s (%.0f %.0f of 40 -10) and turned the view by %.2f %.2f degrees (%.2f %.2f expected), the button %s\n",
			(mouse_seen_dx == 40 && mouse_seen_dy == -10) ? "arrived" : "did NOT arrive", mouse_seen_dx, mouse_seen_dy,
			cl.viewangles[YAW] - yaw, cl.viewangles[PITCH] - pitch,
			-40 * sensitivity.value * m_yaw.value * (m_filter.value ? 0.5f : 1.0f),
			(in_mlook.state & 1) ? -10 * sensitivity.value * m_pitch.value * (m_filter.value ? 0.5f : 1.0f) : 0.0f,
			(mouse_buttons_down & 1) ? "went down" : "did NOT go down");
		MacVID_PostMouse (kCGEventLeftMouseUp, 0, 0);
		break;
	case 17:
		Con_Printf ("inputtest: the button %s\n", (mouse_buttons_down & 1) ? "did NOT go up" : "went up");
		IN_DeactivateMouse ();
		mouse_avail = had_mouse;
		break;
	}
	if (step <= 17)
		step++;
}

//============================================================================
// events
//============================================================================
void MacVID_PumpEvents (void)
{
	static int	inputtest = -1;

	if (inputtest < 0)
		inputtest = COM_CheckParm ("-inputtest") != 0;
	if (inputtest)
		MacVID_InputTest ();

	@autoreleasepool
	{
		NSEvent	*event;

		while ((event = [NSApp nextEventMatchingMask:NSEventMaskAny untilDate:nil inMode:NSDefaultRunLoopMode dequeue:YES]) != nil)
		{
			switch (event.type)
			{
			case NSEventTypeKeyDown:
			case NSEventTypeKeyUp:
				// Command combinations are the system's and the menu's (Command-Q, Command-H,
				// Command-Tab).  A key that goes up is the game's in any case: it may have gone
				// down before Command did.
				if (event.modifierFlags & NSEventModifierFlagCommand)
					[NSApp sendEvent:event];
				if (event.type == NSEventTypeKeyUp || !(event.modifierFlags & NSEventModifierFlagCommand))
				{
					int key = MapKey (event.keyCode);
					if (key)
						Key_Event (key, event.type == NSEventTypeKeyDown);
				}
				break;

			case NSEventTypeFlagsChanged:
				MacVID_Modifiers ((unsigned)event.modifierFlags);
				[NSApp sendEvent:event];
				break;

			case NSEventTypeLeftMouseDown:
			case NSEventTypeRightMouseDown:
			case NSEventTypeOtherMouseDown:
			case NSEventTypeLeftMouseUp:
			case NSEventTypeRightMouseUp:
			case NSEventTypeOtherMouseUp:
				if (mouse_captured)
				{
					qboolean down = event.type == NSEventTypeLeftMouseDown || event.type == NSEventTypeRightMouseDown || event.type == NSEventTypeOtherMouseDown;
					MacVID_MouseButton ((int)event.buttonNumber, down);
				}
				else
					[NSApp sendEvent:event];		// the title bar, the window buttons
				break;

			case NSEventTypeMouseMoved:
			case NSEventTypeLeftMouseDragged:
			case NSEventTypeRightMouseDragged:
			case NSEventTypeOtherMouseDragged:
				if (mouse_captured)
				{
					mouse_dx += (float)event.deltaX;
					mouse_dy += (float)event.deltaY;
					mouse_seen_dx += (float)event.deltaX;
					mouse_seen_dy += (float)event.deltaY;
				}
				else
					[NSApp sendEvent:event];
				break;

			case NSEventTypeScrollWheel:
				if (event.window == vid_window && event.scrollingDeltaY != 0)
				{
					int key = event.scrollingDeltaY > 0 ? K_MWHEELUP : K_MWHEELDOWN;
					Key_Event (key, true);
					Key_Event (key, false);
				}
				break;

			default:
				[NSApp sendEvent:event];
				break;
			}
		}

		MacVID_UpdateFront ();
		if (!inputtest)
			MacVID_UpdateMouse ();
	}

	if (vid_quit)
	{
		vid_quit = false;
		Sys_Quit ();
	}
}
