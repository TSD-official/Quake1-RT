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
// sys_win.c -- Win32 system interface code

#include "quakedef.h"
#include "winquake.h"
#include "errno.h"
#include <direct.h>		// _mkdir
#include "resource.h"
#include "conproc.h"

#define MINIMUM_WIN_MEMORY		0x10000000
#define MAXIMUM_WIN_MEMORY		0x40000000

#define CONSOLE_ERROR_TIMEOUT	60.0	// # of seconds to wait on Sys_Error running
										//  dedicated before exiting
#define PAUSE_SLEEP		50				// sleep time on pause or minimization
#define NOT_FOCUS_SLEEP	20				// sleep time when not focus

int			starttime;
qboolean	ActiveApp, Minimized;
qboolean	WinNT;

static double		pfreq;
static double		curtime = 0.0;
static double		lastcurtime = 0.0;
static int			lowshift;
qboolean			isDedicated;
static qboolean		sc_return_on_enter = false;
HANDLE				hinput, houtput;

static char			*tracking_tag = "Clams & Mooses";

static HANDLE	tevent;
static HANDLE	hFile;
static HANDLE	heventParent;
static HANDLE	heventChild;

void MaskExceptions (void);
void Sys_InitFloatTime (void);
void Sys_PushFPCW_SetHigh (void);
void Sys_PopFPCW (void);

volatile int					sys_checksum;


/*
================
Sys_PageIn
================
*/
void Sys_PageIn (void *ptr, int size)
{
	byte	*x;
	int		m, sum;

// touch all the memory to make sure it's there: one read per page.
// RTQuake: the original read every word four times, 16 pages apart (to keep
// Win 95 from noticing the page-in), adding each one to the volatile
// checksum.  With the 1 GB hunk that was two billion volatile updates at
// every start: 6.5 seconds in the ARM64 build and 14 in the ARM64EC build,
// whose volatile accesses are acquire/release instructions (x64 semantics).
	x = (byte *)ptr;
	sum = 0;

	for (m=0 ; m<size ; m += 0x1000)
		sum += x[m];

	sys_checksum += sum;
}


/*
===============================================================================

FILE IO

===============================================================================
*/

#define	MAX_HANDLES		10
FILE	*sys_handles[MAX_HANDLES];

int		findhandle (void)
{
	int		i;
	
	for (i=1 ; i<MAX_HANDLES ; i++)
		if (!sys_handles[i])
			return i;
	Sys_Error ("out of handles");
	return -1;
}

/*
================
filelength
================
*/
int filelength (FILE *f)
{
	int		pos;
	int		end;
	int		t;

	t = VID_ForceUnlockedAndReturnState ();

	pos = ftell (f);
	fseek (f, 0, SEEK_END);
	end = ftell (f);
	fseek (f, pos, SEEK_SET);

	VID_ForceLockState (t);

	return end;
}

int Sys_FileOpenRead (char *path, int *hndl)
{
	FILE	*f;
	int		i, retval;
	int		t;

	t = VID_ForceUnlockedAndReturnState ();

	i = findhandle ();

	f = fopen(path, "rb");

	if (!f)
	{
		*hndl = -1;
		retval = -1;
	}
	else
	{
		sys_handles[i] = f;
		*hndl = i;
		retval = filelength(f);
	}

	VID_ForceLockState (t);

	return retval;
}

int Sys_FileOpenWrite (char *path)
{
	FILE	*f;
	int		i;
	int		t;

	t = VID_ForceUnlockedAndReturnState ();
	
	i = findhandle ();

	f = fopen(path, "wb");
	if (!f)
		Sys_Error ("Error opening %s: %s", path,strerror(errno));
	sys_handles[i] = f;
	
	VID_ForceLockState (t);

	return i;
}

void Sys_FileClose (int handle)
{
	int		t;

	t = VID_ForceUnlockedAndReturnState ();
	fclose (sys_handles[handle]);
	sys_handles[handle] = NULL;
	VID_ForceLockState (t);
}

void Sys_FileSeek (int handle, int position)
{
	int		t;

	t = VID_ForceUnlockedAndReturnState ();
	fseek (sys_handles[handle], position, SEEK_SET);
	VID_ForceLockState (t);
}

int Sys_FileRead (int handle, void *dest, int count)
{
	int		t, x;

	t = VID_ForceUnlockedAndReturnState ();
	x = fread (dest, 1, count, sys_handles[handle]);
	VID_ForceLockState (t);
	return x;
}

int Sys_FileWrite (int handle, void *data, int count)
{
	int		t, x;

	t = VID_ForceUnlockedAndReturnState ();
	x = fwrite (data, 1, count, sys_handles[handle]);
	VID_ForceLockState (t);
	return x;
}

int	Sys_FileTime (char *path)
{
	FILE	*f;
	int		t, retval;

	t = VID_ForceUnlockedAndReturnState ();
	
	f = fopen(path, "rb");

	if (f)
	{
		fclose(f);
		retval = 1;
	}
	else
	{
		retval = -1;
	}
	
	VID_ForceLockState (t);
	return retval;
}

void Sys_mkdir (char *path)
{
	_mkdir (path);
}


/*
===============================================================================

SYSTEM IO

===============================================================================
*/

/*
================
Sys_MakeCodeWriteable
================
*/
void Sys_MakeCodeWriteable (unsigned long startaddr, unsigned long length)
{
	DWORD  flOldProtect;

	if (!VirtualProtect((LPVOID)startaddr, length, PAGE_READWRITE, &flOldProtect))
   		Sys_Error("Protection change failed\n");
}


#ifndef _M_IX86

void Sys_SetFPCW (void)
{
}

void Sys_PushFPCW_SetHigh (void)
{
}

void Sys_PopFPCW (void)
{
}

void MaskExceptions (void)
{
}

#endif

/*
================
Sys_Init
================
*/
void Sys_Init (void)
{
	LARGE_INTEGER	PerformanceFreq;
	unsigned int	lowpart, highpart;
	OSVERSIONINFO	vinfo;

	MaskExceptions ();
	Sys_SetFPCW ();

	if (!QueryPerformanceFrequency (&PerformanceFreq))
		Sys_Error ("No hardware timer available");

// get 32 out of the 64 time bits such that we have around
// 1 microsecond resolution
	lowpart = (unsigned int)PerformanceFreq.LowPart;
	highpart = (unsigned int)PerformanceFreq.HighPart;
	lowshift = 0;

	while (highpart || (lowpart > 2000000.0))
	{
		lowshift++;
		lowpart >>= 1;
		lowpart |= (highpart & 1) << 31;
		highpart >>= 1;
	}

	pfreq = 1.0 / (double)lowpart;

	Sys_InitFloatTime ();

	vinfo.dwOSVersionInfoSize = sizeof(vinfo);

	if (!GetVersionEx (&vinfo))
		Sys_Error ("Couldn't get OS info");

	if ((vinfo.dwMajorVersion < 4) ||
		(vinfo.dwPlatformId == VER_PLATFORM_WIN32s))
	{
		Sys_Error ("WinQuake requires at least Win95 or NT 4.0");
	}

	if (vinfo.dwPlatformId == VER_PLATFORM_WIN32_NT)
		WinNT = true;
	else
		WinNT = false;
}


void Sys_Error (char *error, ...)
{
	va_list		argptr;
	char		text[1024], text2[1024];
	char		*text3 = "Press Enter to exit\n";
	char		*text4 = "***********************************\n";
	char		*text5 = "\n";
	DWORD		dummy;
	double		starttime;
	static int	in_sys_error0 = 0;
	static int	in_sys_error1 = 0;
	static int	in_sys_error2 = 0;
	static int	in_sys_error3 = 0;

	if (!in_sys_error3)
	{
		in_sys_error3 = 1;
		VID_ForceUnlockedAndReturnState ();
		VID_LeaveExclusive ();		// RTQuake: an exclusive display is the desktop's again before the message
	}

	va_start (argptr, error);
	vsprintf (text, error, argptr);
	va_end (argptr);

	if (isDedicated)
	{
		va_start (argptr, error);
		vsprintf (text, error, argptr);
		va_end (argptr);

		sprintf (text2, "ERROR: %s\n", text);
		WriteFile (houtput, text5, strlen (text5), &dummy, NULL);
		WriteFile (houtput, text4, strlen (text4), &dummy, NULL);
		WriteFile (houtput, text2, strlen (text2), &dummy, NULL);
		WriteFile (houtput, text3, strlen (text3), &dummy, NULL);
		WriteFile (houtput, text4, strlen (text4), &dummy, NULL);


		starttime = Sys_FloatTime ();
		sc_return_on_enter = true;	// so Enter will get us out of here

		while (!Sys_ConsoleInput () &&
				((Sys_FloatTime () - starttime) < CONSOLE_ERROR_TIMEOUT))
		{
		}
	}
	else
	{
	// RTQuake: headless/test mode writes the error to a file instead of blocking
		if (COM_CheckParm ("-nomsgbox"))
		{
			FILE	*f = fopen ("rtquake_error.txt", "w");
			if (f)
			{
				fprintf (f, "%s\n", text);
				fclose (f);
			}
			fprintf (stderr, "Sys_Error: %s\n", text);
		}
		else if (!in_sys_error0)
		{
			in_sys_error0 = 1;
			VID_SetDefaultMode ();
			MessageBox(NULL, text, "Quake Error",
					   MB_OK | MB_SETFOREGROUND | MB_ICONSTOP);
		}
		else
		{
			MessageBox(NULL, text, "Double Quake Error",
					   MB_OK | MB_SETFOREGROUND | MB_ICONSTOP);
		}
	}

	if (!in_sys_error1)
	{
		in_sys_error1 = 1;
		Host_Shutdown ();
	}

// shut down QHOST hooks if necessary
	if (!in_sys_error2)
	{
		in_sys_error2 = 1;
		DeinitConProc ();
	}

	exit (1);
}

// RTQuake: -stdout echoes the console to the standard output, as on the Mac: where the
// game's output is redirected (a file, a pipe), or the console of the program that
// started it.  The Video menu switches it while the game runs (Sys_StdoutEcho).
static qboolean	sys_stdout;
static HANDLE	sys_stdout_handle;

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
	if (sys_stdout && !sys_stdout_handle)
	{
		HANDLE h = GetStdHandle (STD_OUTPUT_HANDLE);
		if (!h || h == INVALID_HANDLE_VALUE || GetFileType (h) == FILE_TYPE_UNKNOWN)
		{
			h = NULL;
			// (a GUI program has no console of its own: the one it was started from)
			if (AttachConsole (ATTACH_PARENT_PROCESS))
				h = CreateFileA ("CONOUT$", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, 0, NULL);
			if (h == INVALID_HANDLE_VALUE)
				h = NULL;
		}
		sys_stdout_handle = h;
	}
	return sys_stdout;
}

void Sys_Printf (char *fmt, ...)
{
	va_list		argptr;
	char		text[1024];
	DWORD		dummy;

	if (isDedicated)
	{
		va_start (argptr,fmt);
		vsprintf (text, fmt, argptr);
		va_end (argptr);

		WriteFile(houtput, text, strlen (text), &dummy, NULL);
	}
	else if (Sys_StdoutEcho (-1) && sys_stdout_handle)
	{
		va_start (argptr,fmt);
		_vsnprintf (text, sizeof(text) - 1, fmt, argptr);
		va_end (argptr);
		text[sizeof(text) - 1] = 0;
		WriteFile (sys_stdout_handle, text, (DWORD)strlen (text), &dummy, NULL);
	}
}

void Sys_Quit (void)
{

	VID_ForceUnlockedAndReturnState ();

	Host_Shutdown();

	if (tevent)
		CloseHandle (tevent);

	if (isDedicated)
		FreeConsole ();

// shut down QHOST hooks if necessary
	DeinitConProc ();

	exit (0);
}


/*
================
Sys_FloatTime
================
*/
double Sys_FloatTime (void)
{
	static LARGE_INTEGER	start;
	static double			invfreq;
	LARGE_INTEGER			now;

	if (!invfreq)
	{
		LARGE_INTEGER	f;
		QueryPerformanceFrequency (&f);
		invfreq = 1.0 / (double)f.QuadPart;
		QueryPerformanceCounter (&start);
	}
	QueryPerformanceCounter (&now);
	return (double)(now.QuadPart - start.QuadPart) * invfreq + curtime;
}


/*
================
Sys_InitFloatTime
================
*/
void Sys_InitFloatTime (void)
{
	int		j;

	Sys_FloatTime ();

	j = COM_CheckParm("-starttime");

	if (j)
	{
		curtime = (double) (Q_atof(com_argv[j+1]));
	}
	else
	{
		curtime = 0.0;
	}

	lastcurtime = curtime;
}


char *Sys_ConsoleInput (void)
{
	static char	text[256];
	static int		len;
	INPUT_RECORD	recs[1024];
	int		count;
	int		i, dummy;
	int		ch, numread, numevents;

	if (!isDedicated)
		return NULL;


	for ( ;; )
	{
		if (!GetNumberOfConsoleInputEvents (hinput, &numevents))
			Sys_Error ("Error getting # of console events");

		if (numevents <= 0)
			break;

		if (!ReadConsoleInput(hinput, recs, 1, &numread))
			Sys_Error ("Error reading console input");

		if (numread != 1)
			Sys_Error ("Couldn't read console input");

		if (recs[0].EventType == KEY_EVENT)
		{
			if (!recs[0].Event.KeyEvent.bKeyDown)
			{
				ch = recs[0].Event.KeyEvent.uChar.AsciiChar;

				switch (ch)
				{
					case '\r':
						WriteFile(houtput, "\r\n", 2, &dummy, NULL);	

						if (len)
						{
							text[len] = 0;
							len = 0;
							return text;
						}
						else if (sc_return_on_enter)
						{
						// special case to allow exiting from the error handler on Enter
							text[0] = '\r';
							len = 0;
							return text;
						}

						break;

					case '\b':
						WriteFile(houtput, "\b \b", 3, &dummy, NULL);	
						if (len)
						{
							len--;
						}
						break;

					default:
						if (ch >= ' ')
						{
							WriteFile(houtput, &ch, 1, &dummy, NULL);	
							text[len] = ch;
							len = (len + 1) & 0xff;
						}

						break;

				}
			}
		}
	}

	return NULL;
}

void Sys_Sleep (void)
{
	Sleep (1);
}

/*
================
Sys_WaitFor

RTQuake: sleeps for about this many seconds (the main loop between two frames,
host_maxfps).  A high resolution waitable timer is exact to a fraction of a
millisecond; where the system has none, an ordinary timer at the timer period
timeBeginPeriod set does.
================
*/
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION	0x00000002
#endif

void Sys_WaitFor (double seconds)
{
	static HANDLE	timer;
	static qboolean	tried;
	LARGE_INTEGER	due;

	if (!tried)
	{
		tried = true;
		timer = CreateWaitableTimerExW (NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
		if (!timer)
		{
			timeBeginPeriod (1);
			timer = CreateWaitableTimerExW (NULL, NULL, 0, TIMER_ALL_ACCESS);
		}
	}
	if (seconds <= 0)
		return;
	if (seconds > 0.1)
		seconds = 0.1;
	due.QuadPart = -(LONGLONG)(seconds * 1e7);
	if (timer && SetWaitableTimer (timer, &due, 0, NULL, NULL, FALSE))
		WaitForSingleObject (timer, 200);
	else
		Sleep (0);
}


void Sys_SendKeyEvents (void)
{
    MSG        msg;

	while (PeekMessage (&msg, NULL, 0, 0, PM_NOREMOVE))
	{
	// we always update if there are any event, even if we're paused
		scr_skipupdate = 0;

		if (!GetMessage (&msg, NULL, 0, 0))
			Sys_Quit ();

      	TranslateMessage (&msg);
      	DispatchMessage (&msg);
	}
}


/*
==============================================================================

 WINDOWS CRAP

==============================================================================
*/


/*
==================
WinMain
==================
*/
void SleepUntilInput (int time)
{

	MsgWaitForMultipleObjects(1, &tevent, FALSE, time, QS_ALLINPUT);
}


/*
==================
WinMain
==================
*/
HINSTANCE	global_hInstance;
int			global_nCmdShow;
char		*argv[MAX_NUM_ARGVS];
static char	*empty_string = "";
HWND		hwnd_dialog;


/*
==================
Sys_CrashHandler

RTQuake: writes the exception and a symbolized stack trace to rtquake_crash.txt
==================
*/
#include <dbghelp.h>
#pragma comment(lib, "dbghelp.lib")

// one line of the stack trace: function + offset (file:line), or the bare address
static void Sys_CrashFrame (FILE *f, HANDLE process, DWORD64 pc)
{
	char	symbuf[sizeof(SYMBOL_INFO) + 256];
	SYMBOL_INFO *sym = (SYMBOL_INFO *)symbuf;
	IMAGEHLP_LINE64 line;
	DWORD	disp;
	DWORD64	disp64;

	memset (symbuf, 0, sizeof(symbuf));
	sym->SizeOfStruct = sizeof(SYMBOL_INFO);
	sym->MaxNameLen = 255;
	line.SizeOfStruct = sizeof(line);
	if (SymFromAddr (process, pc, &disp64, sym))
	{
		if (SymGetLineFromAddr64 (process, pc, &disp, &line))
			fprintf (f, "  %s + 0x%llx  (%s:%u)\n", sym->Name, (unsigned long long)disp64, line.FileName, (unsigned)line.LineNumber);
		else
			fprintf (f, "  %s + 0x%llx\n", sym->Name, (unsigned long long)disp64);
	}
	else
		fprintf (f, "  %p\n", (void *)pc);
}

static LONG WINAPI Sys_CrashHandler (EXCEPTION_POINTERS *ep)
{
	FILE	*f = fopen ("rtquake_crash.txt", "w");
	HANDLE	process = GetCurrentProcess ();
	int		i;

	if (!f)
		return EXCEPTION_CONTINUE_SEARCH;
	fprintf (f, "RTQuake crash: exception 0x%08x at %p\n", (unsigned)ep->ExceptionRecord->ExceptionCode, ep->ExceptionRecord->ExceptionAddress);
	if (ep->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && ep->ExceptionRecord->NumberParameters >= 2)
		fprintf (f, "access violation: %s address %p\n", ep->ExceptionRecord->ExceptionInformation[0] ? "writing" : "reading", (void *)ep->ExceptionRecord->ExceptionInformation[1]);
	SymSetOptions (SYMOPT_LOAD_LINES | SYMOPT_UNDNAME);
	SymInitialize (process, NULL, TRUE);
#if defined(_M_ARM64EC)
	{
		// ARM64EC: the process is x64 to Windows and so is its CONTEXT, but dbghelp's
		// x64 stack walker does not follow ARM64EC frames.  The frames are unwound
		// with the functions the exception dispatcher itself uses, which handle
		// ARM64EC code and emulated x64 code (the FSR libraries, a mod) alike.
		CONTEXT ctx = *ep->ContextRecord;

		// the copy has no extended state behind it (CONTEXT_EX, XSAVE area)
		ctx.ContextFlags &= (CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT);
		for (i=0 ; i<64 && ctx.Rip ; i++)
		{
			DWORD64	base = 0, establisher = 0;
			PVOID	handlerData = NULL;
			PRUNTIME_FUNCTION fn;

			Sys_CrashFrame (f, process, ctx.Rip);
			fn = RtlLookupFunctionEntry (ctx.Rip, &base, NULL);
			if (fn)
				RtlVirtualUnwind (UNW_FLAG_NHANDLER, base, ctx.Rip, fn, &ctx, &handlerData, &establisher, NULL);
			else if (RtlIsEcCode (ctx.Rip))
			{
				// leaf function in ARM64EC code: the return address is in the link register
				DWORD64 lr = ((ARM64EC_NT_CONTEXT *)&ctx)->Lr;
				if (lr == ctx.Rip)
					break;
				ctx.Rip = lr;
			}
			else
			{
				// leaf function in x64 code: the return address is on top of the stack
				if (IsBadReadPtr ((void *)ctx.Rsp, 8))
					break;
				ctx.Rip = *(DWORD64 *)ctx.Rsp;
				ctx.Rsp += 8;
			}
		}
	}
#else
	{
		// walk from the faulting context
		CONTEXT ctx = *ep->ContextRecord;
		STACKFRAME64 sf;
		DWORD machine;
		memset (&sf, 0, sizeof(sf));
#if defined(_M_ARM64)
		machine = IMAGE_FILE_MACHINE_ARM64;
		sf.AddrPC.Offset = ctx.Pc; sf.AddrPC.Mode = AddrModeFlat;
		sf.AddrFrame.Offset = ctx.Fp; sf.AddrFrame.Mode = AddrModeFlat;
		sf.AddrStack.Offset = ctx.Sp; sf.AddrStack.Mode = AddrModeFlat;
#else
		machine = IMAGE_FILE_MACHINE_AMD64;
		sf.AddrPC.Offset = ctx.Rip; sf.AddrPC.Mode = AddrModeFlat;
		sf.AddrFrame.Offset = ctx.Rbp; sf.AddrFrame.Mode = AddrModeFlat;
		sf.AddrStack.Offset = ctx.Rsp; sf.AddrStack.Mode = AddrModeFlat;
#endif
		for (i=0 ; i<64 ; i++)
		{
			if (!StackWalk64 (machine, process, GetCurrentThread (), &sf, &ctx, NULL, SymFunctionTableAccess64, SymGetModuleBase64, NULL))
				break;
			if (!sf.AddrPC.Offset)
				break;
			Sys_CrashFrame (f, process, sf.AddrPC.Offset);
		}
	}
#endif
#ifdef RTQUAKE_HAS_DXR
	{
		extern void DXR_CrashDump (FILE *f);
		DXR_CrashDump (f);
	}
#endif
	fclose (f);
	return EXCEPTION_EXECUTE_HANDLER;
}

int WINAPI WinMain (HINSTANCE hInstance, HINSTANCE hPrevInstance, LPSTR lpCmdLine, int nCmdShow)
{
	SetUnhandledExceptionFilter (Sys_CrashHandler);
    MSG				msg;
	quakeparms_t	parms;
	double			time, oldtime, newtime, wait;
	MEMORYSTATUS	lpBuffer;
	static	char	cwd[1024];
	int				t;
	RECT			rect;

    /* previous instances do not exist in Win32 */
    if (hPrevInstance)
        return 0;

	global_hInstance = hInstance;
	global_nCmdShow = nCmdShow;

	lpBuffer.dwLength = sizeof(MEMORYSTATUS);
	GlobalMemoryStatus (&lpBuffer);

	if (!GetCurrentDirectory (sizeof(cwd), cwd))
		Sys_Error ("Couldn't determine current directory");

	if (cwd[Q_strlen(cwd)-1] == '/')
		cwd[Q_strlen(cwd)-1] = 0;

	parms.basedir = cwd;
	parms.cachedir = NULL;

	parms.argc = 1;
	argv[0] = empty_string;

	while (*lpCmdLine && (parms.argc < MAX_NUM_ARGVS))
	{
		while (*lpCmdLine && ((*lpCmdLine <= 32) || (*lpCmdLine > 126)))
			lpCmdLine++;

		if (*lpCmdLine)
		{
			argv[parms.argc] = lpCmdLine;
			parms.argc++;

			while (*lpCmdLine && ((*lpCmdLine > 32) && (*lpCmdLine <= 126)))
				lpCmdLine++;

			if (*lpCmdLine)
			{
				*lpCmdLine = 0;
				lpCmdLine++;
			}
			
		}
	}

	parms.argv = argv;

	COM_InitArgv (parms.argc, parms.argv);

	parms.argc = com_argc;
	parms.argv = com_argv;

	isDedicated = (COM_CheckParm ("-dedicated") != 0);
	if (COM_CheckParm ("-stdout"))
		Sys_StdoutEcho (1);		// RTQuake: the console on the standard output (as on the Mac)

	if (!isDedicated)
	{
		hwnd_dialog = NULL;
	}

// RTQuake: default to a 1 GB hunk (modern maps are large), capped to half the
// physical memory, overridable with -heapsize <kilobytes>
	{
		MEMORYSTATUSEX	ms;
		unsigned __int64	want = 0x40000000ull;
		ms.dwLength = sizeof(ms);
		if (GlobalMemoryStatusEx (&ms) && want > ms.ullTotalPhys / 2)
			want = ms.ullTotalPhys / 2;
		if (want < MINIMUM_WIN_MEMORY)
			want = MINIMUM_WIN_MEMORY;
		parms.memsize = (int)want;
	}

	if (COM_CheckParm ("-heapsize"))
	{
		t = COM_CheckParm("-heapsize") + 1;

		if (t < com_argc)
			parms.memsize = Q_atoi (com_argv[t]) * 1024;
	}

	parms.membase = malloc (parms.memsize);

	if (!parms.membase)
		Sys_Error ("Not enough memory free; check disk space\n");

	Sys_PageIn (parms.membase, parms.memsize);

	tevent = CreateEvent(NULL, FALSE, FALSE, NULL);

	if (!tevent)
		Sys_Error ("Couldn't create event");

	if (isDedicated)
	{
		if (!AllocConsole ())
		{
			Sys_Error ("Couldn't create dedicated server console");
		}

		hinput = GetStdHandle (STD_INPUT_HANDLE);
		houtput = GetStdHandle (STD_OUTPUT_HANDLE);

	// give QHOST a chance to hook into the console
		if ((t = COM_CheckParm ("-HFILE")) > 0)
		{
			if (t < com_argc)
				hFile = (HANDLE)Q_atoi (com_argv[t+1]);
		}
			
		if ((t = COM_CheckParm ("-HPARENT")) > 0)
		{
			if (t < com_argc)
				heventParent = (HANDLE)Q_atoi (com_argv[t+1]);
		}
			
		if ((t = COM_CheckParm ("-HCHILD")) > 0)
		{
			if (t < com_argc)
				heventChild = (HANDLE)Q_atoi (com_argv[t+1]);
		}

		InitConProc (hFile, heventParent, heventChild);
	}

	Sys_Init ();

// because sound is off until we become active
	S_BlockSound ();

	Sys_Printf ("Host_Init\n");
	Host_Init (&parms);

	oldtime = Sys_FloatTime ();

    /* main window message loop */
	while (1)
	{
		if (isDedicated)
		{
			newtime = Sys_FloatTime ();
			time = newtime - oldtime;

			while (time < sys_ticrate.value )
			{
				Sys_Sleep();
				newtime = Sys_FloatTime ();
				time = newtime - oldtime;
			}
		}
		else
		{
		// yield the CPU for a little while when paused, minimized, or not the focus
			if ((cl.paused && (!ActiveApp && !DDActive)) || Minimized || block_drawing)
			{
				SleepUntilInput (PAUSE_SLEEP);
				scr_skipupdate = 1;		// no point in bothering to draw
			}
			else if (!ActiveApp && !DDActive)
			{
				SleepUntilInput (NOT_FOCUS_SLEEP);
			}

			newtime = Sys_FloatTime ();
			time = newtime - oldtime;

			// RTQuake: sleep until host_maxfps allows the next frame instead of asking
			// for it in a busy loop; the last half millisecond is still spun through
			// (Host_Frame returns until the frame is due), the timer is not that exact
			wait = Host_FrameWait (time);
			if (wait > 0.001)
			{
				Sys_WaitFor (wait - 0.0005);
				newtime = Sys_FloatTime ();
				time = newtime - oldtime;
			}
		}

		Host_Frame (time);
		oldtime = newtime;
	}

    /* return success of application */
    return TRUE;
}


// RTQuake: FPU precision control was x86 assembly (sys_wina.s); no-ops on x64
void Sys_LowFPPrecision (void) {}
void Sys_HighFPPrecision (void) {}
