/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_nr.c -- the neural rendering daemon of the Windows builds (rt_nr): the pipe
// the 3D view goes through, the settings the daemon is given, and the daemon the
// game starts.  The Direct3D 12 and the Vulkan backend are its clients.
//
// The daemon holds NVIDIA's DLSS 5 neural rendering network (dlss-nr-on-intel's
// src/layer/nr_daemon.py, or anything that speaks its protocol).  It listens on a
// named pipe, \\.\pipe\nr_rtquake or what NR_LAYER_SOCKET names, and takes one
// frame a connection: 16 bytes of header (magic, width, height, VkFormat), the
// pixels (R8G8B8A8), and with the magic 'NRN2' the motion of every pixel after
// them (two float32: where its point was in the previous frame minus where it is
// now, in pixels; NaN where it was not in view), which its history follows.  The
// same number of pixel bytes comes back with the network's change applied.
//
// The settings are a JSON file that the daemon reads again whenever it changes
// (its --settings): rt_nr_profile, rt_nr_intensity and rt_nr_detail are written
// there when they change, so they act on the next frame the network draws.  The
// size of the picture (rt_nr_scale) is the game's own business: the backend sends
// the view at that size and adds what the network changed to the view at full
// size (picture.hlsl).
//
// With rt_nr_autostart the game starts the daemon when none listens: the command
// in rtquake-nr.cmd next to the executable (it gets the pipe and the settings file
// as its arguments), or dlss-nr-on-intel's own Python and nr_daemon.py in
// ..\DLSS5\dlss-nr-on-intel beside the game's directory.  Its output goes to
// nr_daemon.log in the base directory.  The daemon lives in a job object of the
// game's: it ends with the game, whatever becomes of either.

#include "rt_local.h"

#if defined(_WIN32) && defined(RTQUAKE_HAS_DXR)
#include <windows.h>
#include <stdint.h>

extern cvar_t rt_nr_scale;
extern cvar_t rt_nr_intensity;
extern cvar_t rt_nr_profile;
extern cvar_t rt_nr_detail;
extern cvar_t rt_nr_autostart;
extern cvar_t rt_nr_ngx;
extern cvar_t rt_nr_amd;

static struct
{
	// the settings as the file has them
	char		settingsPath[MAX_OSPATH];
	int			written;			// the file exists with the values below
	int			profile;
	float		intensity, detail;
	// the daemon this game started
	HANDLE		job;
	HANDLE		process;
	double		started;
	int			spawnFailed;		// nothing to start was found (said once)
	int			earlyExits;			// it ended by itself soon after it was started, so many times in a row
	double		spawnAfter;			// ... and is not started again before this time
	int			said;
	// statistics
	int			lateTakes;
	double		lateTakeMs;
} nrs;

static const char *nr_profiles[] = { "standard", "natural", "cinematic", "neutral", "hogwarts" };
#define NR_NUM_PROFILES	((int)(sizeof(nr_profiles) / sizeof(nr_profiles[0])))

const char *NR_PipeName (void)
{
	const char *name = getenv ("NR_LAYER_SOCKET");
	return (name && *name) ? name : "\\\\.\\pipe\\nr_rtquake";
}

const char *NR_ProfileName (int index)
{
	if (index < 0 || index >= NR_NUM_PROFILES)
		index = 0;
	return nr_profiles[index];
}

// The settings file, written again when one of the cvars it holds has changed.  It is
// written beside and then moved into place, so that the daemon never reads half of it.
static void NR_SyncSettings (void)
{
	int		profile = (int)rt_nr_profile.value;
	float	intensity = rt_nr_intensity.value, detail = rt_nr_detail.value;
	char	tmp[MAX_OSPATH + 8];
	FILE	*f;

	if (!nrs.settingsPath[0])
		snprintf (nrs.settingsPath, sizeof(nrs.settingsPath), "%s/nr_settings.json", host_parms.basedir);
	if (profile < 0 || profile >= NR_NUM_PROFILES) profile = 0;
	if (intensity < 0) intensity = 0;
	if (intensity > 2) intensity = 2;
	if (detail < 0) detail = 0;
	if (detail > 2) detail = 2;		// (the daemon's detail_strength: 0 to 2)
	if (nrs.written && profile == nrs.profile && intensity == nrs.intensity && detail == nrs.detail)
		return;
	snprintf (tmp, sizeof(tmp), "%s.new", nrs.settingsPath);
	f = fopen (tmp, "wb");
	if (!f)
		return;
	// render_scale stays 1: the game hands over the picture at the size rt_nr_scale says
	fprintf (f, "{\n  \"profile\": \"%s\",\n  \"intensity\": %.3f,\n  \"detail_strength\": %.3f,\n  \"colour_strength\": 1.0,\n  \"render_scale\": 1.0\n}\n",
		nr_profiles[profile], intensity, detail);
	fclose (f);
	if (!MoveFileExA (tmp, nrs.settingsPath, MOVEFILE_REPLACE_EXISTING))
		return;
	nrs.written = 1;
	nrs.profile = profile;
	nrs.intensity = intensity;
	nrs.detail = detail;
}

const char *NR_SettingsPath (void)
{
	NR_SyncSettings ();
	return nrs.settingsPath;
}

// The daemon this game started has ended.  One that ends by itself soon after it was
// started (nothing to load, an error while it loads: nr_daemon.log says which) is started
// again later and later, not every time the game looks for it, each start loading 300 MB
// of weights: the Metal backend started 520 of them in four minutes (2026-11-16, a socket
// path too long for its daemon), and here a daemon that fails as it starts was started
// again every two seconds.  One that served for a while is started again at once.
static void NR_ChildGone (void)
{
	double	now = Sys_FloatTime (), lived = now - nrs.started;

	CloseHandle (nrs.process);
	nrs.process = NULL;
	if (lived < 15.0)
	{
		double	delay;
		nrs.earlyExits++;
		delay = 2.0 * (double)(1 << (nrs.earlyExits < 5 ? nrs.earlyExits : 5));	// 4, 8, 16, 32, 64 s
		nrs.spawnAfter = now + delay;
		Con_Printf ("NR: the daemon ended within %.1f s of its start (%s/nr_daemon.log says why); it is started again in %.0f s\n",
			lived, host_parms.basedir, delay);
	}
	else
		nrs.earlyExits = 0;
}

qboolean NR_ChildRunning (void)
{
	if (!nrs.process)
		return false;
	if (WaitForSingleObject (nrs.process, 0) == WAIT_OBJECT_0)
	{
		NR_ChildGone ();
		return false;
	}
	return true;
}

double NR_ChildAge (void)
{
	return nrs.process ? Sys_FloatTime () - nrs.started : 1e9;
}

static qboolean file_exists (const char *path)
{
	return GetFileAttributesA (path) != INVALID_FILE_ATTRIBUTES;
}

// Whether this machine runs the program at `path`: its PE header names the processor it
// was built for, and an ARM64 program does not run on an x64 Windows (dlss-nr-on-intel's
// work\ holds the ARM64 Python where it was built on a Snapdragon).  Asked before it is
// started, because a GUI process that starts it anyway gets the system's "This app can't
// run on your PC" box, which waits for a click that a game in front of it never gets.
static qboolean runs_here (const char *path, unsigned *machine)
{
	BYTE		head[0x400];
	DWORD		got = 0;
	USHORT		processMachine = 0, nativeMachine = 0;
	HANDLE		f = CreateFileA (path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, 0, NULL);
	LONG		pe;
	typedef BOOL (WINAPI *IsWow64Process2Fn) (HANDLE, USHORT *, USHORT *);
	IsWow64Process2Fn wow;

	*machine = 0;
	if (f == INVALID_HANDLE_VALUE)
		return true;		// (CreateProcess says what is wrong with it)
	ReadFile (f, head, sizeof(head), &got, NULL);
	CloseHandle (f);
	if (got < 0x40 || head[0] != 'M' || head[1] != 'Z')
		return true;		// (not a program: a script, which its interpreter runs)
	pe = *(LONG *)(head + 0x3c);
	if (pe < 0 || pe + 6 > (LONG)got || memcmp (head + pe, "PE\0\0", 4))
		return true;
	*machine = *(USHORT *)(head + pe + 4);
	wow = (IsWow64Process2Fn)GetProcAddress (GetModuleHandleA ("kernel32.dll"), "IsWow64Process2");
	if (!wow || !wow (GetCurrentProcess (), &processMachine, &nativeMachine))
		return true;
	if (*machine == IMAGE_FILE_MACHINE_ARM64)
		return nativeMachine == IMAGE_FILE_MACHINE_ARM64;
	if (*machine == IMAGE_FILE_MACHINE_AMD64)
		return nativeMachine == IMAGE_FILE_MACHINE_AMD64 || nativeMachine == IMAGE_FILE_MACHINE_ARM64;
	return true;
}

// Starts the daemon (rt_nr_autostart), when none listens and none this game started is
// still loading its network.
static void NR_Spawn (void)
{
	char		exe[MAX_PATH], cmdline[3 * MAX_OSPATH + 256], log[MAX_OSPATH + 32], dir[MAX_OSPATH + 64], cwd[MAX_OSPATH + 64];
	char		*slash;
	STARTUPINFOA si;
	PROCESS_INFORMATION pi;
	SECURITY_ATTRIBUTES sa;
	HANDLE		logfile;
	DWORD		n;

	if (NR_ChildRunning () || nrs.spawnFailed || Sys_FloatTime () < nrs.spawnAfter)
		return;
	n = GetModuleFileNameA (NULL, exe, sizeof(exe));
	if (!n || n >= sizeof(exe))
		return;
	slash = strrchr (exe, '\\');
	if (!slash)
		return;
	*slash = 0;

	// what to start: rtquake-nr.cmd next to the executable, or dlss-nr-on-intel beside the game
	snprintf (dir, sizeof(dir), "%s\\rtquake-nr.cmd", exe);
	snprintf (cwd, sizeof(cwd), "%s", exe);
	if (file_exists (dir))
		snprintf (cmdline, sizeof(cmdline), "cmd.exe /c \"\"%s\" \"%s\" \"%s\"\"", dir, NR_PipeName (), NR_SettingsPath ());
	else
	{
		char root[MAX_OSPATH + 64], python[MAX_OSPATH + 96], script[MAX_OSPATH + 96];
		const char *env = getenv ("RTQUAKE_NR_ROOT");
		if (env && *env)
			snprintf (root, sizeof(root), "%s", env);
		else
			snprintf (root, sizeof(root), "%s\\..\\DLSS5\\dlss-nr-on-intel", host_parms.basedir);
		snprintf (python, sizeof(python), "%s\\work\\python\\python.exe", root);
		snprintf (script, sizeof(script), "%s\\src\\layer\\nr_daemon.py", root);
		if (!file_exists (python) || !file_exists (script))
		{
			Con_Printf ("NR: no daemon listens on %s, and there is none to start (rtquake-nr.cmd next to the executable, or %s)\n", NR_PipeName (), python);
			nrs.spawnFailed = 1;
			return;
		}
		{
			unsigned machine;
			if (!runs_here (python, &machine))
			{
				Con_Printf ("NR: no daemon listens on %s, and the one there is to start is built for another processor (%s is %s): rtquake-nr.cmd next to the executable can name another\n",
					NR_PipeName (), python, machine == IMAGE_FILE_MACHINE_ARM64 ? "ARM64" : "not for this machine");
				nrs.spawnFailed = 1;
				return;
			}
		}
		snprintf (cmdline, sizeof(cmdline), "\"%s\" \"%s\" --socket %s --settings \"%s\"", python, script, NR_PipeName (), NR_SettingsPath ());
		snprintf (cwd, sizeof(cwd), "%s", root);
	}

	snprintf (log, sizeof(log), "%s/nr_daemon.log", host_parms.basedir);
	memset (&sa, 0, sizeof(sa));
	sa.nLength = sizeof(sa);
	sa.bInheritHandle = TRUE;
	logfile = CreateFileA (log, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
	memset (&si, 0, sizeof(si));
	si.cb = sizeof(si);
	si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
	si.wShowWindow = SW_HIDE;
	si.hStdInput = NULL;
	si.hStdOutput = logfile != INVALID_HANDLE_VALUE ? logfile : NULL;
	si.hStdError = si.hStdOutput;
	if (!nrs.job)
	{
		JOBOBJECT_EXTENDED_LIMIT_INFORMATION li;
		nrs.job = CreateJobObjectA (NULL, NULL);
		memset (&li, 0, sizeof(li));
		li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
		if (nrs.job)
			SetInformationJobObject (nrs.job, JobObjectExtendedLimitInformation, &li, sizeof(li));
	}
	memset (&pi, 0, sizeof(pi));
	// (no box of the system's that waits for a click: what fails is said in the console)
	{
		DWORD	oldMode = 0;
		BOOL	started;
		SetThreadErrorMode (SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX, &oldMode);
		started = CreateProcessA (NULL, cmdline, NULL, NULL, TRUE, CREATE_NO_WINDOW | CREATE_SUSPENDED, NULL, cwd, &si, &pi);
		n = GetLastError ();
		SetThreadErrorMode (oldMode, NULL);
		SetLastError (n);
		if (!started)
			pi.hProcess = NULL;
	}
	if (pi.hProcess)
	{
		if (nrs.job)
			AssignProcessToJobObject (nrs.job, pi.hProcess);
		ResumeThread (pi.hThread);
		CloseHandle (pi.hThread);
		nrs.process = pi.hProcess;
		nrs.started = Sys_FloatTime ();
		Con_Printf ("NR: started the daemon (its log: %s)\n", log);
	}
	else
	{
		Con_Printf ("NR: the daemon could not be started (error %u): %s\n", (unsigned)GetLastError (), cmdline);
		nrs.spawnFailed = 1;
	}
	if (logfile != INVALID_HANDLE_VALUE)
		CloseHandle (logfile);
}

// a daemon listens on the pipe (without taking a frame from it): an instance of the pipe
// is there, free or busy (1 = NMPWAIT_NOWAIT; 0 would be the pipe's default wait)
static qboolean NR_Listening (void)
{
	return WaitNamedPipeA (NR_PipeName (), 1) || GetLastError () == ERROR_SEM_TIMEOUT;
}

// NeuralHub ("DLSS-NR on AMD", danielblnc): NVIDIA's DLSS 5 network reimplemented for
// Radeons.  Its stub (winmm.dll beside the executable) loads its runtime into the game,
// and the runtime runs the network inside the game's own Direct3D 12 command list,
// wherever the game calls an upscaler (FSR, DLSS, XeSS).
qboolean NR_NeuralHub (void)
{
	return GetModuleHandleA ("neuralhub_host.dll") != NULL;
}

// Who runs the network for rt_nr.  On an RTX card with NVIDIA's runtime next to the game
// (rtquake_nvngx.dll and nvngx_dlssnr.dll), that runtime, in the Direct3D 12 backend's own
// frames: nothing is faster (rt_nr_ngx 0 leaves it out).  On a GPU with matrix cores the
// Vulkan backend reaches (a Radeon of RDNA 3 or later) with rtquake_amdnr.dll and the
// network's weights next to the game, that DLL, in the Vulkan backend's frames (rt_nr_amd 0
// leaves it out).  Then a daemon that listens on
// the pipe, or that this game started and that is loading its network (it takes either
// backend's frames).
// Where none runs and NeuralHub is loaded, NeuralHub: the Direct3D 12 backend sends the
// view through the upscaler, at whose dispatch it runs the network (on a Radeon, where
// dlss-nr-on-intel's kernels do not run, that is how DLSS 5 runs).  Otherwise the daemon,
// which with rt_nr_autostart is started, and without which the view is shown as rendered.
int NR_Provider (void)
{
	if (rt_nr.value <= 0)
		return NR_PROVIDER_NONE;
	if (rt_nr_ngx.value > 0 && NR_NvidiaAvailable ())
		return NR_PROVIDER_NVIDIA;
	if (rt_nr_amd.value > 0 && NR_AmdAvailable ())
		return NR_PROVIDER_AMD;
	if (NR_ChildRunning () || NR_Listening ())
		return NR_PROVIDER_DAEMON;
	if (NR_NeuralHub ())
		return NR_PROVIDER_NEURALHUB;
	return NR_PROVIDER_DAEMON;
}

const char *NR_ProviderTag (void)
{
	switch (NR_Provider ())
	{
	case NR_PROVIDER_NEURALHUB:	return " (NeuralHub)";
	case NR_PROVIDER_NVIDIA:	return " (NVIDIA)";
	case NR_PROVIDER_AMD:		return " (AMD)";
	}
	return "";
}

// Once a frame while rt_nr is on: the settings, and with rt_nr_autostart the daemon
// when none listens.
void NR_Frame (void)
{
	NR_SyncSettings ();
	if (rt_nr_autostart.value > 0 && !NR_Listening ())
		NR_Spawn ();
}

// the daemon this game started is being started, and a timed demo waits for it (once,
// twenty seconds at most): what it measures is a frame through the network
void NR_WaitForDaemon (void)
{
	static double until;
	if (!cls.timedemo)
	{
		until = 0;
		return;
	}
	if (NR_Listening ())
		return;
	if (until <= 0)
		until = Sys_FloatTime () + 20.0;
	while (Sys_FloatTime () < until && NR_ChildRunning () && !NR_Listening ())
		Sleep (20);
}

// one overlapped read or write that gives up after a time: a daemon that hangs must
// not hang the game with it
static qboolean nr_transfer (HANDLE h, HANDLE event, byte *data, size_t count, qboolean write, DWORD timeout_ms, qboolean (*wait)(void *, unsigned long))
{
	while (count > 0)
	{
		OVERLAPPED ov;
		DWORD chunk = (DWORD)(count > (16u << 20) ? (16u << 20) : count), done = 0;
		BOOL ok;
		memset (&ov, 0, sizeof(ov));
		ov.hEvent = event;
		ok = write ? WriteFile (h, data, chunk, NULL, &ov) : ReadFile (h, data, chunk, NULL, &ov);
		if (!ok && GetLastError () != ERROR_IO_PENDING)
			return false;
		if (!(wait ? wait (event, timeout_ms) : WaitForSingleObject (event, timeout_ms) == WAIT_OBJECT_0))
		{
			CancelIo (h);
			GetOverlappedResult (h, &ov, &done, TRUE);
			return false;
		}
		if (!GetOverlappedResult (h, &ov, &done, FALSE) || done == 0)
			return false;
		data += done;
		count -= done;
	}
	return true;
}

// Sends a w x h R8G8B8A8 picture (rows `pitch` bytes apart) and, when motion is given,
// its motion vectors (w x h pairs of float32, rows motionPitch bytes apart), and receives the answer into `answer`
// (w x h x 4 bytes).  `why` names what failed; `wait` waits for an event (NULL: plainly).
qboolean NR_Exchange (const byte *pixels, int pitch, int w, int h, const float *motion, int motionPitch, byte *answer, const char **why, qboolean (*wait)(void *, unsigned long))
{
	static byte	*request;
	static size_t requestSize;
	const uint32_t header[4] = { motion ? 0x324E524Eu : 0x304E524Eu, (uint32_t)w, (uint32_t)h, 37u };	// 'NRN2' / 'NRN0', VK_FORMAT_R8G8B8A8_UNORM
	size_t		bytes = (size_t)w * h * 4, mbytes = motion ? (size_t)w * h * 8 : 0, total = 16 + bytes + mbytes;
	HANDLE		pipe = INVALID_HANDLE_VALUE, event;
	qboolean	ok;
	double		t1, t2;
	int			attempt, y;
	static int	frames;

	if (requestSize < total)
	{
		free (request);
		request = (byte *)malloc (total);
		requestSize = request ? total : 0;
		if (!request)
		{
			*why = "no memory for the request";
			return false;
		}
	}
	memcpy (request, header, 16);
	for (y=0 ; y<h ; y++)
		memcpy (request + 16 + (size_t)y * w * 4, pixels + (size_t)y * pitch, (size_t)w * 4);
	if (motion)
		for (y=0 ; y<h ; y++)
			memcpy (request + 16 + bytes + (size_t)y * w * 8, (const byte *)motion + (size_t)y * motionPitch, (size_t)w * 8);

	// the daemon answers one connection at a time; right after a frame its next pipe
	// instance may not be listening yet
	for (attempt = 0 ; attempt < 3 && pipe == INVALID_HANDLE_VALUE ; attempt++)
	{
		pipe = CreateFileA (NR_PipeName (), GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, NULL);
		if (pipe == INVALID_HANDLE_VALUE)
		{
			if (GetLastError () != ERROR_PIPE_BUSY)
				break;
			WaitNamedPipeA (NR_PipeName (), 1000);
		}
	}
	if (pipe == INVALID_HANDLE_VALUE)
	{
		*why = NR_ChildRunning () ? "the daemon is starting (it loads its network)" : "no daemon is listening on the pipe";
		return false;
	}
	event = CreateEventA (NULL, TRUE, FALSE, NULL);
	ok = event != NULL;
	t1 = Sys_FloatTime ();
	if (ok && !nr_transfer (pipe, event, request, total, true, 10000, wait))
	{
		*why = "the daemon did not take the frame";
		ok = false;
	}
	t2 = Sys_FloatTime ();
	// the first frame of a size compiles the daemon's pipelines and uploads the model
	if (ok && !nr_transfer (pipe, event, answer, bytes, false, 60000, wait))
	{
		*why = "the daemon did not answer the frame (nr_daemon.log says why)";
		ok = false;
	}
	// A frame is sent in a millisecond or two when the daemon is waiting for it.  When it is
	// not, the frame waits in the pipe; counted, because that time is the frame rate's.
	if (ok && ++frames > 3 && t2 - t1 > 0.008)
	{
		nrs.lateTakes++;
		nrs.lateTakeMs += (t2 - t1) * 1000.0;
	}
	if (event) CloseHandle (event);
	CloseHandle (pipe);
	return ok;
}

// at shutdown: how many frames waited for the daemon to take them
void NR_Summary (int frames)
{
	if (frames > 0)
	{
		if (nrs.lateTakes > 0)
			Con_Printf ("NR: %i frames went through the daemon; %i of them waited for it to take them, %.0f ms on average\n", frames, nrs.lateTakes, nrs.lateTakeMs / nrs.lateTakes);
		else
			Con_Printf ("NR: %i frames went through the daemon\n", frames);
	}
	nrs.lateTakes = 0;
	nrs.lateTakeMs = 0;
}

// the game ends: the daemon it started ends with it (closing the job ends what is in it)
void NR_Shutdown (void)
{
	if (nrs.process)
	{
		TerminateProcess (nrs.process, 0);
		WaitForSingleObject (nrs.process, 2000);
		CloseHandle (nrs.process);
		nrs.process = NULL;
	}
	if (nrs.job)
	{
		CloseHandle (nrs.job);
		nrs.job = NULL;
	}
	nrs.spawnFailed = 0;
	nrs.earlyExits = 0;
	nrs.spawnAfter = 0;
}
#endif
