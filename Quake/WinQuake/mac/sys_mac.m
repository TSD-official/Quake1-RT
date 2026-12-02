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
// sys_mac.m -- macOS system interface code (what sys_win.c is to the Windows builds)

#import <Cocoa/Cocoa.h>
#include <mach/mach_time.h>
#include <sys/sysctl.h>
#include <sys/stat.h>
#include <sys/select.h>
#include <sys/event.h>
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
#include <errno.h>

#include "quakedef.h"
#include "macquake.h"

#define MINIMUM_MAC_MEMORY		0x10000000
#define PAUSE_SLEEP		50				// sleep time on pause or minimization

qboolean	isDedicated;
qboolean	ActiveApp = true, Minimized;


static qboolean	sys_stdout;				// -stdout: the console is echoed to the standard output
static char		sys_cwd[1024];

/*
===============================================================================

FILE IO

===============================================================================
*/

#define	MAX_HANDLES		10
static FILE	*sys_handles[MAX_HANDLES];

static int findhandle (void)
{
	int		i;

	for (i=1 ; i<MAX_HANDLES ; i++)
		if (!sys_handles[i])
			return i;
	Sys_Error ("out of handles");
	return -1;
}

static int filelength (FILE *f)
{
	long	pos, end;

	pos = ftell (f);
	fseek (f, 0, SEEK_END);
	end = ftell (f);
	fseek (f, pos, SEEK_SET);

	return (int)end;
}

int Sys_FileOpenRead (char *path, int *hndl)
{
	FILE	*f;
	int		i;

	i = findhandle ();

	f = fopen (path, "rb");
	if (!f)
	{
		*hndl = -1;
		return -1;
	}
	sys_handles[i] = f;
	*hndl = i;

	return filelength (f);
}

int Sys_FileOpenWrite (char *path)
{
	FILE	*f;
	int		i;

	i = findhandle ();

	f = fopen (path, "wb");
	if (!f)
		Sys_Error ("Error opening %s: %s", path, strerror (errno));
	sys_handles[i] = f;

	return i;
}

void Sys_FileClose (int handle)
{
	fclose (sys_handles[handle]);
	sys_handles[handle] = NULL;
}

void Sys_FileSeek (int handle, int position)
{
	fseek (sys_handles[handle], position, SEEK_SET);
}

int Sys_FileRead (int handle, void *dest, int count)
{
	return (int)fread (dest, 1, count, sys_handles[handle]);
}

int Sys_FileWrite (int handle, void *data, int count)
{
	return (int)fwrite (data, 1, count, sys_handles[handle]);
}

int	Sys_FileTime (char *path)
{
	struct stat	st;

	if (stat (path, &st) == -1)
		return -1;
	return (int)st.st_mtime;
}

void Sys_mkdir (char *path)
{
	mkdir (path, 0777);
}

/*
===============================================================================

SYSTEM IO

===============================================================================
*/

void Sys_MakeCodeWriteable (unsigned long startaddr, unsigned long length)
{
}

// the floating point control of the x86 builds: nothing to do on ARM64
void Sys_SetFPCW (void) {}
void Sys_LowFPPrecision (void) {}
void Sys_HighFPPrecision (void) {}

void Sys_DebugLog (char *file, char *fmt, ...)
{
	va_list	argptr;
	FILE	*f;

	f = fopen (file, "a");
	if (!f)
		return;
	va_start (argptr, fmt);
	vfprintf (f, fmt, argptr);
	va_end (argptr);
	fclose (f);
}

void Sys_Error (char *error, ...)
{
	va_list		argptr;
	char		text[1024];
	static int	in_sys_error0, in_sys_error1;

	va_start (argptr, error);
	vsnprintf (text, sizeof(text), error, argptr);
	va_end (argptr);

	fprintf (stderr, "Sys_Error: %s\n", text);
	// (and where a game that was not started from a terminal leaves its trace: the console log)
	if (con_debuglog.value)
		Con_DebugLog (va ("%s/qconsole.log", com_gamedir), "Sys_Error: %.900s\n", text);

	if (isDedicated)
		;
	// headless/test mode writes the error to a file instead of asking
	else if (COM_CheckParm ("-nomsgbox"))
	{
		FILE	*f = fopen ("rtquake_error.txt", "w");
		if (f)
		{
			fprintf (f, "%s\n", text);
			fclose (f);
		}
	}
	else if (!in_sys_error0)
	{
		in_sys_error0 = 1;
		IN_DeactivateMouse ();
		IN_ShowMouse ();
		// a fullscreen window lies above the alert: it leaves the screen first, or the game
		// would wait, its last image standing, for a click on an alert that cannot be seen
		MacVID_StepAside ();
		@autoreleasepool
		{
			// (and in front of whatever application is in front, where it is seen)
			[NSApp activateIgnoringOtherApps:YES];
			NSAlert *alert = [[NSAlert alloc] init];
			alert.messageText = @"Quake Error";
			alert.informativeText = [NSString stringWithUTF8String:text] ?: @"?";
			alert.alertStyle = NSAlertStyleCritical;
			[alert runModal];
		}
	}

	if (!in_sys_error1)
	{
		in_sys_error1 = 1;
		Host_Shutdown ();
	}

	exit (1);
}

void Sys_Printf (char *fmt, ...)
{
	va_list		argptr;

	if (!isDedicated && !Sys_StdoutEcho (-1))
		return;
	va_start (argptr, fmt);
	vprintf (fmt, argptr);
	va_end (argptr);
	fflush (stdout);
}

int Sys_StdoutEcho (int set)
{
	if (con_initialized)
		sys_stdout = con_stdout.value != 0;
	if (set >= 0)
	{
		sys_stdout = set != 0;
		if (con_initialized)
			Cvar_Set ("con_stdout", sys_stdout ? "1" : "0");
	}
	return sys_stdout;
}

void Sys_Quit (void)
{
	Host_Shutdown ();
	exit (0);
}

/*
================
Sys_FloatTime
================
*/
double Sys_FloatTime (void)
{
	static uint64_t	start;
	static double	scale;
	uint64_t		now = mach_absolute_time ();

	if (!start)
	{
		mach_timebase_info_data_t	tb;
		mach_timebase_info (&tb);
		scale = (double)tb.numer / (double)tb.denom * 1e-9;
		start = now;
	}
	return (double)(now - start) * scale;
}

char *Sys_ConsoleInput (void)
{
	static char	text[256];
	int			len;
	fd_set		fdset;
	struct timeval timeout;

	if (!isDedicated)
		return NULL;

	FD_ZERO (&fdset);
	FD_SET (0, &fdset);		// stdin
	timeout.tv_sec = 0;
	timeout.tv_usec = 0;
	if (select (1, &fdset, NULL, NULL, &timeout) == -1 || !FD_ISSET (0, &fdset))
		return NULL;

	len = (int)read (0, text, sizeof(text));
	if (len < 1)
		return NULL;
	text[len-1] = 0;		// rip off the newline

	return text;
}

void Sys_Sleep (void)
{
	usleep (1000);
}

/*
================
Sys_WaitFor

RTQuake: sleeps for about this many seconds (the main loop between two frames,
host_maxfps; sys_win.c has the same with a high resolution waitable timer).
macOS gives usleep, nanosleep and mach_wait_until a leeway that grows with the
time asked for, the game's NSActivityLatencyCritical notwithstanding: on the M5
Max here (macOS 27.2) every such sleep lasted half as long again (1 ms: 1.5 ms,
3.5 ms: 5.3 ms), so host_maxfps 250 rendered 234 frames a second and 120 only
105.  A kqueue timer marked critical (NOTE_CRITICAL) wakes 16 to 38
microseconds after its time (the median; 80 at most in 1200 tries).
================
*/
void Sys_WaitFor (double seconds)
{
	static int		kq = -2;
	struct kevent	ev, out;

	if (seconds <= 0)
		return;
	if (seconds > 0.1)
		seconds = 0.1;
	if (kq == -2)
		kq = kqueue ();
	if (kq >= 0)
	{
		EV_SET (&ev, 1, EVFILT_TIMER, EV_ADD | EV_ONESHOT, NOTE_NSECONDS | NOTE_CRITICAL, (int64_t)(seconds * 1e9), 0);
		if (kevent (kq, &ev, 1, &out, 1, NULL) >= 0 || errno == EINTR)
			return;
	}
	usleep ((useconds_t)(seconds * 1e6));
}

void Sys_SendKeyEvents (void)
{
	if (!isDedicated)
		MacVID_PumpEvents ();
}

/*
==============================================================================

 the crash handler: what was running, into rtquake_crash.txt

==============================================================================
*/
static void Sys_CrashHandler (int sig, siginfo_t *info, void *context)
{
	static volatile sig_atomic_t	crashing;
	void	*frames[64];
	int		n, fd;
	char	line[256];

	if (crashing)
		_exit (3);
	crashing = 1;

	fd = open ("rtquake_crash.txt", O_WRONLY | O_CREAT | O_TRUNC, 0644);
	snprintf (line, sizeof(line), "RTQuake crashed: signal %i (%s), address %p\n", sig,
		sig == SIGSEGV ? "SIGSEGV" : sig == SIGBUS ? "SIGBUS" : sig == SIGILL ? "SIGILL" : sig == SIGFPE ? "SIGFPE" : sig == SIGABRT ? "SIGABRT" : "?",
		info ? info->si_addr : NULL);
	write (2, line, strlen (line));
	n = backtrace (frames, 64);
	backtrace_symbols_fd (frames, n, 2);
	if (fd >= 0)
	{
		write (fd, line, strlen (line));
		backtrace_symbols_fd (frames, n, fd);
		close (fd);
	}

	// let the system write its own report as well
	signal (sig, SIG_DFL);
	raise (sig);
}

static void Sys_InstallCrashHandler (void)
{
	static const int	sigs[] = { SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT };
	struct sigaction	sa;
	int					i;

	memset (&sa, 0, sizeof(sa));
	sa.sa_sigaction = Sys_CrashHandler;
	sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
	sigemptyset (&sa.sa_mask);
	for (i=0 ; i<(int)(sizeof(sigs) / sizeof(sigs[0])) ; i++)
		sigaction (sigs[i], &sa, NULL);
	signal (SIGPIPE, SIG_IGN);		// a neural rendering daemon that went away is not the end of the game
}

/*
==================
main
==================
*/
int main (int argc, char **argv)
{
	quakeparms_t	parms;
	double			time, oldtime, newtime;
	int				t;
	id				activity;

	Sys_InstallCrashHandler ();

	if (!getcwd (sys_cwd, sizeof(sys_cwd)))
		Sys_Error ("Couldn't determine current directory");
	if (sys_cwd[strlen (sys_cwd) - 1] == '/')
		sys_cwd[strlen (sys_cwd) - 1] = 0;

	memset (&parms, 0, sizeof(parms));
	parms.basedir = sys_cwd;
	parms.cachedir = NULL;

	COM_InitArgv (argc, argv);

	parms.argc = com_argc;
	parms.argv = com_argv;

	isDedicated = (COM_CheckParm ("-dedicated") != 0);
	sys_stdout = (COM_CheckParm ("-stdout") != 0);

// RTQuake: default to a 1 GB hunk (modern maps are large), capped to half the
// physical memory, overridable with -heapsize <kilobytes>
	{
		uint64_t	phys = 0, want = 0x40000000ull;
		size_t		len = sizeof(phys);
		if (!sysctlbyname ("hw.memsize", &phys, &len, NULL, 0) && phys && want > phys / 2)
			want = phys / 2;
		if (want < MINIMUM_MAC_MEMORY)
			want = MINIMUM_MAC_MEMORY;
		parms.memsize = (int)want;
	}

	if (COM_CheckParm ("-heapsize"))
	{
		t = COM_CheckParm ("-heapsize") + 1;

		if (t < com_argc)
			parms.memsize = Q_atoi (com_argv[t]) * 1024;
	}

	// (the pages come zeroed from the system when they are first touched)
	parms.membase = malloc (parms.memsize);

	if (!parms.membase)
		Sys_Error ("Not enough memory free\n");

	@autoreleasepool
	{
		if (!isDedicated)
		{
			[NSApplication sharedApplication];
			[NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
			[NSApp finishLaunching];
		}
		// the game renders whether its window is in front or not: no App Nap, no timer coalescing
		activity = [[NSProcessInfo processInfo] beginActivityWithOptions:(NSActivityUserInitiated | NSActivityLatencyCritical)
			reason:@"RTQuake renders in real time"];
		(void)activity;

		Sys_Printf ("Host_Init\n");
		Host_Init (&parms);
	}

	oldtime = Sys_FloatTime ();

    /* main loop */
	while (1)
	{
		@autoreleasepool
		{
			if (isDedicated)
			{
				newtime = Sys_FloatTime ();
				time = newtime - oldtime;

				while (time < sys_ticrate.value)
				{
					Sys_Sleep ();
					newtime = Sys_FloatTime ();
					time = newtime - oldtime;
				}
			}
			else
			{
			// yield the CPU for a little while when paused in the background or minimized
				if ((cl.paused && !ActiveApp) || Minimized)
				{
					usleep (PAUSE_SLEEP * 1000);
					scr_skipupdate = 1;		// no point in bothering to draw
				}

				newtime = Sys_FloatTime ();
				time = newtime - oldtime;

				// RTQuake: sleep until host_maxfps allows the next frame instead of asking
				// for it in a busy loop.  The timer of Sys_WaitFor is exact to a few tens of
				// microseconds here, so the last tenth of a millisecond is spun through
				// (Host_Frame returns until the frame is due), not the last half as on Windows.
				{
					double	wait = Host_FrameWait (time);

					if (wait > 0.0003)
					{
						Sys_WaitFor (wait - 0.0001);
						newtime = Sys_FloatTime ();
						time = newtime - oldtime;
					}
				}
			}

			Host_Frame (time);
			oldtime = newtime;
		}
	}

    /* return success of application */
    return 0;
}
