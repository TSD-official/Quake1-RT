# RTQuake — ray tracing and path tracing for the original Quake source

RTQuake adds two ray traced renderers to id Software's 1996/1999 GPL Quake
source (`Quake/WinQuake`), ported to a modern 64-bit MSVC build:

* a **CPU ray/path tracer** with SIMD BVH traversal (SSE4.1 / AVX2 / AVX-512
  selected at run time on x64, NEON in the ARM64 build) running on all cores, and
* a **DirectX Raytracing (DXR 1.1)** backend on Direct3D 12 with hardware
  acceleration structures, bindless resources and inline ray queries.

Both share one scene representation extracted from the engine (world BSP,
brush models, alias models, sprites, particles, map lights, lightmaps, sky),
one material model and one denoiser design. The classic software rasterizer
also supports parallel surface drawing and optional, runtime-selected
AVX-512 depth spans; see [software renderer performance](docs/software-renderer-performance.md).
The existing 2D layer (console, menus, HUD) composites over the rendered view.

On a Mac with Apple silicon the same engine builds with Apple clang, and a
**Metal** backend (Metal ray tracing, MetalFX and frame generation) takes the
place of the Direct3D one: see "macOS (Apple silicon): Metal and frame
generation".

The `mg3` game directory (Quake Enhanced / MachineGames episode in BSP2 format)
is the primary target; `rt_prep` processes a game directory for ray tracing.

## Building

Requirements: Visual Studio 2022 Build Tools (MSVC x64), Windows SDK 10.0.26100
(ships `dxc.exe` with DXIL signing), CMake 3.20+, Ninja; for the Vulkan
backend the Vulkan SDK (1.4.363 here: its headers, `vulkan-1.lib` and its own
`dxc.exe`, which writes SPIR-V; `VULKAN_SDK` set).

```
cd Quake\WinQuake
build.bat                      (configures build\ with Ninja and builds)
build.bat -DRTQUAKE_DXR=OFF    (CPU tracer only, no D3D12 dependency)
build.bat -DRTQUAKE_VULKAN=OFF (no Vulkan backend: rt_api 1 runs Direct3D 12)
```

The executable is written to the root of the repository as `rtquake.exe`. HLSL shaders
are compiled at build time with `dxc -T lib_6_6 / cs_6_6` and embedded, and
a second time to SPIR-V for the Vulkan backend (see "The Vulkan backend").

On a Mac `./build_mac.sh` builds `rtquake-mac` (Apple clang, Metal instead of
Direct3D 12): see "macOS (Apple silicon): Metal and frame generation".

### ARM64 (Windows on Arm)

`build_arm64.bat` configures `build-arm64\` with Ninja and the MSVC ARM64
compiler and writes `rtquake-arm64.exe` next to the x64
executable. The toolchain environment is taken from the first of: the current
shell if it is an ARM64 developer prompt, a script named by `RTQUAKE_ARM64_ENV`,
a portable MSVC in `%LOCALAPPDATA%\Programs\MSVC` (`devenv-arm64.cmd`), or a
Visual Studio 2022 installation with the "MSVC ARM64 build tools" (native on an
ARM64 machine, the x64 hosted cross compiler elsewhere). CMake and Ninja must be
on `PATH`; the Windows SDK's ARM64 `dxc.exe` is used when the build runs on an
ARM64 machine.

```
cd Quake\WinQuake
build_arm64.bat                                NEON, /arch:armv8.2 (every Windows 11 ARM64 processor)
build_arm64.bat -DRTQUAKE_ARM_ARCH=native      /arch: level of the build machine (probed at configure time)
build_arm64.bat -DRTQUAKE_ARM_ARCH=armv8.7     explicit level, armv8.0 ... armv9.4
build_arm64.bat -DRTQUAKE_DXR=OFF              CPU tracer only
```

The ARM64 build differs from the x64 one in:

* `rt_kernels.c` is compiled once with `RT_ISA_NEON`: BVH8 nodes and
  8-triangle packs are tested as two 4-wide halves with fused multiply-adds,
  the ray constants are broadcast once per ray, lane masks come from a single
  horizontal add (NEON has no movemask). NEON with FMA is part of the ARM64
  baseline, so there is one kernel set and `rt_simd` has no effect. SVE2 is
  detected and reported by `rt_info`, but the vectors of current Windows on
  Arm processors are 128 bits wide (the same as NEON), so SVE kernels would
  not process more lanes.
* the a-trous pass of the CPU denoiser (`rt_denoise.c`) runs on NEON, four
  pixels per iteration with vectorized exponentials; the border band of the
  filter footprint uses the scalar code. Output matches the scalar filter to
  within one 8-bit step.
* whole program optimization (`/GL`, `/LTCG`) is on.
* `RTQUAKE_ARM_ARCH=native` probes the processor with `cmake/arm64_host_arch.c`
  (LSE, dotprod, RCPC, LSE2, SVE2, SME decide the level). With MSVC 19.44 the
  level made no measurable difference (the compiler only keys atomics and
  acquire loads on it), so the portable baseline is the default.

Changes that came out of the ARM port but apply to both builds: rays are
counted per thread instead of with one shared atomic per ray (the contended
cache line cost 20% on 18 cores), and in path tracing mode a blocked shadow ray
is one trace instead of two (the static/dynamic occluder split is only used by
the ray tracing mode).

### ARM64EC: the ARM64 build that loads x64 DLLs

`build_arm64ec.bat` builds `rtquake-arm64ec.exe` in `build-arm64ec\`, with the
toolchain and the switches of `build_arm64.bat`. The script puts `/arm64EC`
into `CFLAGS`/`CXXFLAGS`, from which CMake takes the target (it links with
`/machine:arm64ec`); the ARM64 libraries of MSVC 14.44 and of the Windows SDK
10.0.26100 contain the ARM64EC objects, so nothing else has to be installed.

```
cd Quake\WinQuake
build_arm64ec.bat
```

ARM64EC is ARM64 machine code with the x64 calling convention and data layout,
in a process that Windows treats as x64. The engine and the NEON kernels run
natively; x64 DLLs loaded into the process run under the Prism emulator, and
the compiler generates the thunks for every call between the two. That is what
`rt_fsr` needs on Windows on Arm: the FSR SDK's signed DLLs exist as x64
binaries only. `rtquake-arm64.exe` cannot load them
(`rt_fsr 1` then says that the library is an x64 one), and `rtquake.exe` runs
under emulation as a whole. See "FSR upscaler" for what runs on a
Snapdragon.

What the ARM64EC build needed:

* a prototype at every call of a function with a variable argument list. Such
  a function stores its register arguments below the address its caller
  passes in `x4`, and only a caller that saw the prototype passes one;
  otherwise the function writes to wherever `x4` points. `console.c` called
  the C runtime's `open` without `<io.h>` (with `-condebug` the first build
  died in the C runtime at the second console line) and `host.c` called
  `Con_DebugLog` without a declaration. The other functions that were called
  undeclared (`_mkdir`, `IN_Accumulate`, `SV_RecursiveHullCheck` in
  `chase.c`) are declared now as well; `/W3` without `/wd4013` lists them.
* the crash handler unwinds the stack with `RtlLookupFunctionEntry` and
  `RtlVirtualUnwind` (a leaf function returns through the link register).
  dbghelp's `StackWalk64` loses an ARM64EC stack after the first frame, as
  `IMAGE_FILE_MACHINE_AMD64` and as `IMAGE_FILE_MACHINE_ARM64EC`.
* `volatile` accesses are acquire/release instructions (`ldar`/`stlr`, the
  x64 semantics); this is what made the old page-in loop of the hunk take 14
  seconds at every start (see "What the engine port changed").

`IsProcessorFeaturePresent` does not report SVE to an ARM64EC process, so the
start-up line lists `NEON, dotprod` where the ARM64 build lists `SVE2` too.

`timedemo demo1` on the Snapdragon X2 Elite (969 frames, 1280x720 window, all
three executables built from the same source and run with the same
`config.cfg` on 2026-11-10; the settings differ from the ones of the table in
"Measured on a Snapdragon X2 Elite", so compare within this table only):

| renderer                                     | x64 (emulated) | ARM64EC   | ARM64     |
|----------------------------------------------|----------------|-----------|-----------|
| classic software rasterizer                  | 183 fps        | 285 fps   | 273 fps   |
| software rasterizer through FSR (`rt_fsr 1`) | 173 fps        | 215 fps   | no FSR    |
| CPU ray tracing (640x336)                    |                | 20.2 fps  | 22.5 fps  |
| CPU path tracing (640x336)                   |                | 17.5 fps  | 19.0 fps  |
| DXR ray tracing (1280x672)                   |                | 21.4 fps (with FSR) | 21.0 fps |
| DXR path tracing (1280x672)                  | 27.3 fps (with FSR) | 27.8 fps, 27.3 fps with FSR | 27.7 fps |

The CPU tracers are 8 to 10% slower than in the ARM64 build (ARM64EC code may
use 16 of the 32 NEON registers and fewer integer registers, the price of
sharing a register context with x64 code); everything else is the same within
the noise, and both are far ahead of the emulated x64 build wherever the
processor does the work.

### DXR on Qualcomm Adreno

The DXR backend has two variants of the same path tracer, selected per adapter
by `rt_dxr_inline` (-1 auto, 0 raytracing pipeline, 1 compute shader):

* the raytracing pipeline (`DispatchRays`, hit group + miss shader) used on
  AMD and NVIDIA, and
* a compute shader (`pathtrace.hlsl` compiled with `RT_INLINE`, `cs_6_6`) in
  which closest hits are inline ray queries as well, so the whole path runs in
  one compute thread without shader table dispatch or payload traffic.

Adreno runs the compute variant 1.6x faster than its raytracing pipeline, so
it is the default for Qualcomm adapters (vendor id `0x4D4F4351`). Two shader
changes were needed for the Qualcomm driver: the K strongest lights of the
ray tracing mode are kept with statically indexed register arrays (unrolled
insertion), because dynamically indexed local arrays made the driver's
compiler fail with an internal assertion once `direct_lighting` was
instantiated twice in a compute shader, and the same arrays produced black
patches in the images of the old shader on Adreno. The denoiser's history and
a-trous ping-pong textures are half floats (the filter is bandwidth bound on
integrated GPUs; moments stay 32 bit), which is also 2.5 ms per frame on
Adreno.

### Presentation on Qualcomm Adreno (whole-system freezes in fullscreen)

Running the DXR renderer in a fullscreen window on the Snapdragon machine froze
the whole system several times (hardware watchdog resets, later bugcheck 0x133
`DPC_WATCHDOG_VIOLATION`), most easily by opening the console in game or by
entering `timedemo demo1`. The minidump of the bugcheck shows the cause:
processor 0 was four interrupts deep, and the trap frame log
(`nt!KiTrapFrameLogCpu0`) has the Qualcomm display driver `qcdxkm8480.sys`
inside its HSync flip interrupt path, logging "Address mismatch on main pipe",
"Stale HSync interrupt detected" and "ExportAddSurface: no more room to add a
new surface", on top of a USB host controller interrupt routine that never got
to run again. An "HSync flip" is how that driver performs an immediate flip,
which is what `Present(0, DXGI_PRESENT_ALLOW_TEARING)` becomes once a borderless
window that covers the screen is promoted to independent flip. A windowed
swap chain is composed by DWM and never takes that path, so windowed runs were
always stable.

The backend made this worse: whenever no 3D view was drawn (console forced up
while a demo or map loads, where every console print redraws the screen, and
the uncapped frames at the start of a timedemo) it called `Present` without
rendering anything, a burst of immediate flips to stale buffers. Now:

* `vid_tearing` (-1 per adapter, 0 never, 1 allowed; read when the DXR backend
  starts) decides whether the swap chain is created for immediate flips at all.
  The default turns them off on Qualcomm adapters; `vid_vsync 0` then means
  "do not wait in Present", the flip itself happens on a vertical blank.
* an update without a 3D view composites the 2D layer alone (the console is
  drawn, the swap chain never flips to a buffer that was not rendered), at most
  once per refresh period, and never queued behind a frame that is still on the
  GPU (it would flip right after that frame).
* on Qualcomm adapters a 3D frame that is ready within the refresh period of
  the previous present is executed but not presented, so the display driver
  never gets a second flip while one is pending, and rendering stays
  unthrottled (timedemo results do not change).
* a frame whose uploads or acceleration structure builds fail is dropped and
  the scene state rebuilt, instead of tracing against structures that were
  never built; a frame recorded without a present (two views in one update) is
  executed, because the scene bookkeeping already counts its builds as done.

A config in the game directory (`condemo.cfg` here; it is not part of the
repository) scripts the sequence (map, console opened in game, timedemo);
`DXR: shut down (...)` in the log counts presented frames, 2D-only frames and
skipped presents.

### GPU synchronization in the DXR backend

The first suspect for those freezes was invalid GPU work. That turned out not to
be the cause, but the review found D3D12 rules the backend broke, which hand
the GPU stale or corrupt data only *sometimes*; all of them are fixed:

* every acceleration structure build of a frame used the same scratch buffer
  with only a UAV barrier on the *result* between builds, so a BLAS build
  could start while the previous one was still writing the scratch memory
  (corrupt BLAS, traversal into garbage).  Builds and compaction copies are
  now followed by a global UAV barrier (`uav_barrier_all`).
* descriptors in the shader visible heap were rewritten every frame, and
  buffers behind them replaced when they grew (instances, materials, mesh
  table, vertex/triangle arenas, lights) while the previous frame was still
  reading them.  Views are now written once per resource over its whole
  capacity (`ensure_srv_buffer`/`ensure_srv_texture`), and a resource whose
  descriptor is live is only replaced after the GPU drained (`retire_visible`).
  Material slots without pixels alias a real texture instead of holding an
  unwritten descriptor, and the shaders clamp the texture index
  (`misc2.w` = material count), texture sizes and light list lengths.
* the fence waits gave up after 8/10 seconds and then recycled the frame's
  allocator, upload ring and retired structures under the running GPU; a
  frame recorded without a present was discarded the same way.  `wait_fence`
  now waits for completion (or device removal) and a dropped frame drains the
  GPU first.
* the particle/sprite BLAS was a new committed resource every frame; dynamic
  meshes now rotate through `FRAMES_IN_FLIGHT` buffers per part (`dynBlas`).
* `DXR_NewMap` released the compaction buffers twice (manual `Release` plus
  the `Com<>` destructor) and `DXR_Shutdown` left pending compactions behind
  for the next device.

Verified on the Snapdragon X2 Elite (driver 32.0.181.0): 76 s of the demo
loop in ray tracing mode at 960x600 with up to 1.1K particles and 46
instances, memory flat (1.4 GB private incl. the 1 GB hunk, 255 MB GPU).

## Running

Quake data layout: the game directories lie next to the executables, in the
root of the repository: `id1` (your own copy, for example the re-release's;
needed for palette, HUD graphics and stock monsters) and, in the examples
here, `mg3`.  The commands are given from that directory (`-basedir <dir>`
names another one).

```
rtquake.exe -game mg3 +map start
```

Renderer selection (console or command line `+rt_mode N`, `-rt`, `-dxr`):

| cvar / switch        | meaning                                                   |
|----------------------|-----------------------------------------------------------|
| `rt_mode 0`          | classic software rasterizer                               |
| (default `rt_mode 2`)| DXR when available, otherwise the CPU tracer              |
| `rt_mode 1` / `-rt`  | CPU ray tracer (SIMD, multithreaded)                       |
| `rt_mode 2` / `-dxr` | GPU ray tracing: DirectX Raytracing, or Vulkan ray queries with `rt_api 1` (falls back to CPU if unavailable) |
| `rt_mode 3`          | the GPU rasterizer: the scene drawn by the graphics pipeline of Direct3D 12 or Vulkan, lit by the lightmaps, see "The GPU rasterizer on Windows" |
| `rt_api 0` / `-d3d12`| the GPU backend is Direct3D 12 (the default)               |
| `rt_api 1` / `-vulkan`| the GPU backend is Vulkan, which presents every frame, see "The Vulkan backend" |
| `rt_pathtrace 0`     | ray tracing: traced direct light + shadows, baked indirect |
| `rt_pathtrace 1`     | path tracing: global illumination, NEE, RIS light sampling |

`rt_mode` and `rt_pathtrace` are archived in `config.cfg`, so the renderer used
last is restored on the next start; `+rt_mode 2 +rt_pathtrace 1` on the command
line overrides whatever `config.cfg` says.

Other useful cvars (all archived in `config.cfg`):

| cvar                   | default | notes                                                        |
|------------------------|---------|--------------------------------------------------------------|
| `rt_scale`             | 0.5     | CPU internal resolution scale                                 |
| `rt_dxr_scale`         | 1.0     | DXR internal resolution scale                                 |
| `rt_spp`               | 1       | samples per pixel per frame                                   |
| `rt_bounces`           | 2       | path tracing bounces                                          |
| `rt_denoise`           | 1       | SVGF-style temporal + a-trous denoiser                        |
| `rt_accumulate`        | 1       | temporal accumulation                                         |
| `rt_maxlights`         | 8       | RIS candidates per shading point (path tracing)              |
| `rt_shadowlights`      | 6       | shadow rays per shading point (ray tracing mode)             |
| `rt_softshadows`       | 0       | stochastic soft shadows from light radius / sun penumbra     |
| `rt_lightmap_indirect` | 1.0     | ray tracing mode: baked indirect light weight                 |
| `rt_sun`, `rt_skylight`, `rt_sky` | 1.0 | sun, sky dome light and visible sky scales          |
| `rt_lightscale`, `rt_emissive` | 1.0 | entity light and emissive surface scales                |
| `rt_falloff`           | 0       | 0 = map compiler formulas (delay/wait), 1 = inverse square   |
| `rt_exposure`, `rt_tonemap` | 1.0, 1 | tonemapping (0 clamp, 1 ACES, 2 Reinhard)               |
| `rt_reflections`       | 1       | Fresnel reflections/transmission on liquids                  |
| `rt_flame`             | 900     | the fire of torches and braziers in the GPU views (`rt_mode 2`, `3`; Metal, Direct3D 12, Vulkan): 0 Quake's model, else the triangles of a volume of light (300, 900, 2000 in the menu); see "Fire as a volume of light" |
| `rt_flame_haze`        | 1       | what is seen through such a flame wavers with its heat        |
| `rt_flame_bright`      | 1       | the light of the volumes of fire, a factor                   |
| `rt_viewmodel`         | 1       | draw the weapon model                                        |
| `rt_particles`         | 2.0     | particle radius in world units (0 = no particles)            |
| `rt_particle_alpha`    | 0.5     | particle coverage at the center (0 = pure additive glow)     |
| `rt_dlights`           | 1.0     | dynamic light scale (explosions, rockets, muzzle flashes)    |
| `rt_texfilter`         | 0       | 0 nearest, 1 bilinear                                        |
| `rt_simd`              | 0       | 0 auto, 1 SSE4.1, 2 AVX2, 3 AVX-512 (x64; the ARM64 build always uses NEON) |
| `rt_dxr_inline`        | -1      | DXR variant: -1 per adapter, 0 raytracing pipeline, 1 compute shader with inline ray queries |
| `vid_vsync`            | 0       | DXR presentation: 1 waits for the vertical blank in Present      |
| `vid_tearing`          | -1      | DXR presentation with `vid_vsync 0`: 1 immediate flips (tearing), 0 flips on the vertical blank, -1 per adapter (off on Qualcomm Adreno); applies when the DXR backend starts |
| `rt_fsr`               | 0       | 1 = the 3D view goes through the AMD FSR upscaler before the 2D layer (DXR, and the software rasterizer through Direct3D 12), see "FSR upscaler" |
| `rt_nr`                | 0       | 1 = the 3D view goes through a neural rendering provider before the 2D layer, where there is one (the 3D views of either GPU backend); saved in config.cfg; see "Neural rendering" |
| `rt_nr_scale`          | 1       | the size of the picture the provider gets, as a fraction of the view (0.25 to 1); what the network changed is added to the view at full size |
| `rt_nr_intensity`, `rt_nr_profile`, `rt_nr_detail` | 1, 0, 1 | the network's knobs, handed on to the provider: how much of its change is applied, its style (0 standard, 1 natural, 2 cinematic, 3 neutral, 4 hogwarts), the strength of the fine part |
| `rt_nr_autostart`      | 1       | where the provider is a daemon, the game starts it when none listens (`rtquake-nr.cmd` next to the executable) |
| `rt_fg`                | 0       | frame generation: up to that many generated frames (1 to 3) are shown before every rendered one, as many as the display has refresh periods for (3D views of either GPU backend, while they are at least two refresh periods apart); see "Frame generation" |
| `rt_fg_dlss`           | 0       | generated frames from a provider's own frame generation network (macOS, where the provider has one); the Windows builds say so once and generate their own |
| `rt_fg_probe`          | 0       | the present probe (`-fgprobe` sets it): when it is switched off, what it saw is summed up; saved in config.cfg |
| `rt_api`               | 0       | 0 Direct3D 12, 1 Vulkan; switched while the game runs |
| `vid_fullscreen`, `vid_width`, `vid_height`, `vid_refresh`, `vid_hidpi` | 0, 1280, 720, 0, 0 | the video mode `vid_restart` makes (Windows and macOS), see "Video modes on Windows" |
| `rt_fg_debug`          | 0       | frame generation, the values add up: 1 screenshots take a generated frame (+32 the second, +64 the third), 2 it shows where its pixels came from, 4 generated frames carry a white square, 8 generate between any two frames, 16 no generated frame but the frame presented twice; saved in config.cfg |
| `rt_threads`           | 0       | 0 = all logical processors                                   |
| `rt_showstats`         | 0       | on-screen timings; the first line is the frame's as a whole (frames and ticks of the game logic a second, the logic's time a tick, rendering, how busy the main thread was), the GPU modes add the time the CPU waited for the GPU ("GPU wait") |
| `host_maxfps`          | 250     | frames a second the client renders at most, 0 = no limit; above 72 the game logic keeps its own clock of at most 72 ticks a second, 72 and below is the original (a tick every frame); see "Game logic and rendering on their own clocks" |
| `r_lerpmove`           | 1       | the monsters (what the server moves in steps, `MOVETYPE_STEP`) go smoothly from step to step instead of jumping ten times a second; `cl_nolerp 1` turns it off as well; see "Monsters between their steps and animation frames" |
| `r_lerpmodels`         | 1       | alias models (monsters, players, the weapon in the hand) go from one animation frame to the next in 0.1 s instead of changing ten times a second; `cl_nolerp 1` turns it off as well |
| `host_speeds`          | 0       | 1 = once a second in the console: frames and ticks a second, how fast the game time ran, the time of input, of a tick of the game logic, of the client, of rendering and of sound, and how busy the frames kept the main thread |
| `rt_debug`             | 0       | 1 albedo, 2 normals, 3 light list size, 4 lightmap, 5 direct, 6 depth, 7 instance |
| `rt_log`               | 0       | 1 = a line about every twentieth frame in the console, and what else `-rtlog` logs (the switch sets it); saved in config.cfg |

Commands: `rt_info` (status, including the live particle count), `rt_reload` (rebuild the scene), `rt_prep`
(process the game directory), `rt_screenshot [file]` (PNG of the final frame),
`rt_autoshot <frames> <file>` (headless testing: screenshot then exit), `fog`,
`setpos x y z [pitch yaw roll]` (teleport, turns noclip on; a testing aid).

Command line: `-rtmode N`, `-rtscale S`, `-nothreads`, `-rtlog` (frame timings
in `qconsole.log`; it sets `rt_log 1`), `-dxrdebug` (D3D12 debug layer),
`-rtprep` (process the game directory and exit), `-nomsgbox` (errors to
`rtquake_error.txt`), `-fgprobe` and `-fgprobewait` (the present probe, see
"Frame generation"), `-vulkan` and `-d3d12` (`rt_api` for the run),
`-vkdebug` (the Vulkan validation layer, its messages in the console),
`-exclusive` (the display in the mode of the game's size), `-refresh <Hz>`
(that mode's rate for the run), `-hidpi` (a window of physical pixels for the
run), `-stdout` (the console on the standard output: a redirected one, or the
console the game was started from), `-sndspeed <rate>` (the mixer's rate,
11025 by default).  The command `vid_restart` makes the window again for the
`vid_` variables.  What only the macOS build has (`-inputtest`) is in "macOS
(Apple silicon): Metal and frame generation".

Sound: `volume` (0 to 1, the slider of the options menu, archived),
`soundinfo` (device format and how the mixer keeps up), `snd_mixahead_auto`
(see "What the engine port changed"); `-nosound`, `-wavonly`.  There is no
music.

### The Video menu

Options, Video Options (console: `menu_video`) sets everything about the
picture that has a console variable, and the diagnostics that were command
line switches only, while the game runs.  It is one table (`vid_menu.c`, the
same file in every build): a page is a list of items, an item names its
variable and says how it is changed (on and off, one of a few named values, a
number in a range, a bit of a number), and an item whose variable the build
does not have is left out.  Up and down choose an item, left and right change
it, Enter switches or runs it, Page Up and Page Down (or left and right on
the page's title) turn the page, Home and End go to the first and the last
item, Escape goes back to the options.  The lines under the list give the
item's console name with its value and say what it is for, so the menu is
also where the names are looked up.  What is set here is the variable's
value. All settings in these menus are saved in `config.cfg` when leaving
Options, Video Options or Customize Controls, and when quitting. This includes
FOV, camera settings, neural rendering and diagnostics. The saved fog density
(`rt_fog_override`) overrides the map's density; choosing `map` (left past zero,
or `rt_fog_override -1` in the console) restores the map's fog. Log file and
terminal output settings use `con_debuglog` and `con_stdout`; `-condebug` and
`-stdout` still enable them for a run.

| page                | what it sets |
|---------------------|--------------|
| Display             | the video mode (a window, the fullscreen window, the exclusive display), the resolution, `vid_refresh`, `vid_hidpi` and "Apply video mode" (`vid_restart`), see "Video modes on Windows" and "Building and running" of the macOS section; `vid_vsync`, "Max frame rate" (`host_maxfps`), the brightness (`gamma`), `viewsize`; Windows: `vid_tearing` |
| View                | `fov`, `crosshair`, `cl_crossx`, `cl_crossy`, `r_drawviewmodel`, `r_waterwarp`, the third person camera (`chase_active`, `chase_back`, `chase_up`, `chase_right`), the bob (`cl_bob`, `cl_bobcycle`, `cl_bobup`), the lean (`cl_rollangle`, `cl_rollspeed`), the kick of a hit (`v_kickpitch`, `v_kickroll`, `v_kicktime`), the idle sway (`v_idlescale` with its three levels and cycles), the eye's offset (`scr_ofsx`, `scr_ofsy`, `scr_ofsz`), `cl_nolerp`, "Smooth monster steps" (`r_lerpmove`), "Smooth animation" (`r_lerpmodels`), `scr_centertime`, `scr_printspeed` |
| Renderer            | `rt_mode` by name, `rt_pathtrace`, `rt_dxr_scale`, `rt_scale`, `rt_fsr`, `rt_spp`, `rt_bounces`, `rt_denoise`, `rt_accumulate`, `rt_texfilter`, `rt_threads`; Windows: `rt_api` (the graphics API), `rt_simd` (x64 builds only), `rt_dxr_inline` |
| Light               | `rt_exposure`, `rt_tonemap`, `rt_lightscale`, `rt_emissive`, `rt_sun`, `rt_sky`, `rt_skylight`, `rt_lightmap_indirect`, `rt_falloff`, `rt_shadowlights`, `rt_softshadows`, `rt_maxlights`, `rt_dlights`, `rt_lightstyles`, `rt_reflections`, "Flames" (`rt_flame`), "Heat haze" (`rt_flame_haze`), "Flame brightness" (`rt_flame_bright`) |
| Effects             | `rt_viewmodel`, `rt_particles`, `rt_particle_alpha`, saved fog density (`rt_fog_override`, -1 uses the map's density) |
| DLSS 5 and frames   | `rt_nr`, `rt_nr_scale`, `rt_nr_intensity`, `rt_nr_profile` (Windows also `hogwarts`), `rt_nr_detail`, `rt_nr_autostart`, `rt_fg`, `rt_fg_dlss` |
| Software rasterizer | `d_mipcap`, `d_mipscale`, `d_subdiv16`, `r_fullbright`, `r_ambient`, `r_drawentities`, `r_drawflat`, `r_draworder`, `r_clearcolor`, `r_maxsurfs`, `r_maxedges`, `r_aliastransbase`, `r_aliastransadj`, `lcd_x` and `lcd_yaw` (the interleaved stereo of 1996: the other renderers draw half a view with it) |
| Diagnostics         | `rt_showstats`, `rt_debug` by name, `developer`, the console's log file (what `-condebug` switches on for a run), `rt_log` (`-rtlog`), the console on the terminal (`-stdout`), `rt_fg_probe` (`-fgprobe`); `host_speeds`, `r_speeds`, `r_dspeeds`, `r_timegraph`, `r_graphheight`, `r_polymodelstats`, `r_reportsurfout`, `r_reportedgeout`, `r_numsurfs`, `r_numedges`, `cl_shownet`, `showturtle`, `showram`, `showpause`, `scr_conspeed`, `con_notifytime`, the bits of `rt_fg_debug` one by one, and the commands `rt_info` (the console comes down with it), `rt_screenshot`, `rt_reload`, `toggleconsole` |

Not in the menu, because they are read once when the game starts:
`-heapsize`, `-particles`, `-surfcachesize`, `-dxrdebug`, `-vkdebug`,
`-fgprobewait`, `-sndspeed`, `-nomouse`.
`rt_normalmaps` is registered and reserved: nothing reads it. Diagnostics
are saved with the other options; `-rtlog` and `-fgprobe` override their
saved values when supplied on the command line.

Checked on the Mac (2026-11-12) with key presses sent as HID events of the
system: all eight pages drawn; a value of every kind of item changed and, where
it is archived, found in `config.cfg` afterwards; the video mode taken from a
1280x720 window to the fullscreen window, to the exclusive display (1920x1080
at 120 Hz on a 3840x2160 desktop) and back with "Apply video mode", the
displays where they were afterwards; `rt_log`, `rt_fg_probe`, the debug view,
two bits of `rt_fg_debug`, the fog, the brightness and the console on the
terminal switched from their pages.  On Windows (x64, Radeon 8060S,
2026-11-13) the same table builds and runs; the video mode was taken from a
1280x720 window to the fullscreen window, to the exclusive display (1280x720
at 60 Hz on a 2880x1800 panel) and back to a 960x540 window with
`vid_restart`, under Direct3D 12 and under Vulkan, the rasterizer and
frame generation included.

### Video modes on Windows (`vid_restart`, `-exclusive`)

The window is made as on the Mac (`vid_rt.c`): `vid_fullscreen 0` is a
window of `vid_width` x `vid_height`, 1 a window without a frame over the
whole display it is on, the image stretched to it, and 2 the display for the
game alone, put into the mode that has exactly the game's size
(`ChangeDisplaySettingsEx` with `CDS_FULLSCREEN`) at `vid_refresh` (0: the
highest rate of that mode; the nearest one otherwise), with the window over
it.  A display that has no such mode, or does not take it, keeps its own and
gets the fullscreen window, and the console says which it was.  The display
is the desktop's again when the game ends, before an error is shown, and
while another application is in front (the game's window waits minimized).
`vid_hidpi 1` makes the window per-monitor DPI aware: on a scaled display it
is as many physical pixels large as the image, where Windows would otherwise
magnify it; the exclusive display is always taken that way.

The `vid_` variables are archived, and what `config.cfg` says of them is read
before the window is made; the command line goes first (`-window`,
`-fullscreen`, `-exclusive`, `-width`, `-height`, `-refresh`, `-hidpi`; a
fullscreen asked for there without a size is the display's own).
`vid_restart`, the menu's "Apply video mode", makes the window again between
two frames: the GPU backend stops, the 8-bit buffer, the z-buffer and the
surface cache get the new size, and the backend that `rt_api` names starts
again with the next frame; the game goes on where it was.

## FSR upscaler (`rt_fsr`)

`rt_fsr 1` sends the image of the 3D view through AMD's FSR upscaler (FFX API)
before the 2D layer is composited:

```
rtquake.exe -game mg3 +rt_mode 2 +rt_fsr 1 +map start     DXR tracer through FSR
rtquake.exe -game mg3 +rt_mode 0 +rt_fsr 1 +map start     software rasterizer through FSR
```

* `rt_mode 2`: the lit, denoised image is upscaled from the render resolution
  (`rt_dxr_scale`) to the viewport, in place of the composite's bilinear filter.
  With `rt_dxr_scale 1` FSR runs as an anti-aliasing pass.
* `rt_mode 0`: the classic rasterizer draws the view as always; the viewport's
  palette indices and z-buffer are uploaded and the frame is presented by the
  Direct3D 12 backend instead of GDI (`RT_RasterView`, `DXR_RenderRasterFrame`).
  The underwater warp and the palette color shift come from the presentation,
  as for the tracers, so the 320x200 software warp buffer is not used.
* `rt_mode 1` (CPU tracer) ignores it.

It needs the signed DLLs of the FSR SDK next to the executable:
`amd_fidelityfx_loader_dx12.dll` and `amd_fidelityfx_upscaler_dx12.dll` (FSR SDK
2.3.0, `Kits/FidelityFX/signedbin`, MIT license; the headers in `dxr/ffx` are
from the same release).  They are loaded at run time; without them the cvar has
no effect and a line in the console says so.  The provider that runs is printed
when the context is created (`DXR: FSR: upscaler 4.1.2 *, 1280x672 -> 1280x672`;
the star is the version the AMD driver supplies in place of the DLL's own).

The DLLs are x64 binaries.  On Windows on Arm they load into
`rtquake-arm64ec.exe` (see "ARM64EC") and into the emulated `rtquake.exe`, not
into `rtquake-arm64.exe`.  On the Adreno X2-90 the provider is the analytic
upscaler, `DXR: FSR: upscaler 3.1.5` (FSR 4 is for Radeon cards); see "FSR on a
Snapdragon X2 Elite" below for what it costs and gives there.

What the upscaler gets (`dxr/shaders/fsr_prep.hlsl`), at render resolution:

| input          | tracer (`rt_mode 2`)                             | rasterizer (`rt_mode 0`)                         |
|----------------|--------------------------------------------------|--------------------------------------------------|
| color          | radiance before exposure (color x albedo + emissive, fog), HDR flag, FSR's auto exposure | palette lookup, linear, display referred |
| depth          | view depth of the G-buffer                        | the 16-bit 1/z buffer                            |
| motion vectors | world position projected with the previous camera | depth reprojected with the previous camera       |

Depth is a standard projection (near plane 4, far plane 65536, 0 = near).
Motion vectors are in render pixels and describe the camera only: moving
monsters, doors and particles get the motion of a static point at their depth.
The weapon model is marked (object id 0 in the G-buffer; in the rasterizer the
pixels whose z changed while `R_DrawViewModel` ran) and gets no motion, and the
sky lies at infinity (`r_upscaled` makes the rasterizer write the background z
for sky spans), so its motion is the camera rotation alone.  The view is not
jittered.

### Neural rendering (`rt_nr`)

`rt_nr 1` sends the 3D view through a neural rendering network before the 2D
layer is composited.  The engine has the game's side of it only: the backend
makes the picture the network is given, at `rt_nr_scale` of the view's size
and with the motion of its pixels (`dxr/shaders/picture.hlsl`), hands it to a
provider, and adds what came back changed to the view at full size
(`rt/rt_nr.c`, `NR_Provider`, and the passes around it in the GPU backends).
`rt_nr_intensity`, `rt_nr_profile` and `rt_nr_detail` are handed on to the
provider.

A provider is a program or a library of its own: a daemon the game reaches
over a named pipe (Windows) or a Unix domain socket with shared memory (macOS,
`mac/nr_protocol.h`), or a DLL next to the executable with one of the two
interfaces `dxr/rtquake_nvngx.h` and `vk/rtquake_amdnr.h` (`rt_nr_ngx`,
`rt_nr_amd`, `rt_nr_async`).  None is part of this repository, and the build
makes none.  Without one `rt_nr 1` leaves the picture as it is, and the
console says that there is none.

### FSR on a Snapdragon X2 Elite (Adreno X2-90)

With `rtquake-arm64ec.exe` (verified on 2026-11-10 in a window) `rt_fsr 1`
loads the x64 FSR DLLs into the ARM64EC process, creates the context
(`upscaler 3.1.5`) and dispatches every frame in `rt_mode 0` and `rt_mode 2`.
FSR as the upscaler of the ray traced view, path tracing, `timedemo demo1`,
1280x720 window (viewport 1280x672):

| render resolution (`rt_dxr_scale`) | bilinear composite | FSR 3.1.5 (`rt_fsr 1`) |
|------------------------------------|--------------------|------------------------|
| 1280x672 (1.0)                     | 27.8 fps           | 27.3 fps               |
| 856x450 (0.67)                     | 60.1 fps           | 57.4 fps               |
| 640x336 (0.5)                      | 101.4 fps          | 97.0 fps               |

By these frame rates the upscaler costs 0.5 to 0.8 ms per frame on top of
the composite.  From half resolution its geometry edges are clean where
the bilinear filter shows the steps of the low resolution; texture detail
stays at the render resolution in both, because the view is not jittered.
With the software rasterizer (`rt_mode 0`) the upscaler takes 4.8 to 5.0 ms
of GPU time at 1280x672 (1.3 ms on the Radeon 8060S).

## Frame generation (`rt_fg`)

With `rt_fg` on, the display gets more images than the renderer makes frames:
before every frame it shows generated ones, the 3D view as it was on the way
from the previous frame to this one, and then the frame itself.  `rt_fg 1`
generates one, the view half way: two images a frame.  `rt_fg 2` and `3`
generate up to that many, as many as the frame time has refresh periods of
the display for, every image staying one period at least: at 13 frames a
second on a 60 Hz display `rt_fg 3` shows four images a frame, a new one every
refresh.  It is for the slow renderers: a path traced frame takes 50 to 100 ms
on the Snapdragon.  What
it costs: the frame itself comes on the screen later than without (half a
frame time with one generated frame, three quarters with three), and the
generated pictures are made of the two frames' pictures and geometry, not
rendered.

It does not make the renderer faster, and a `timedemo` says so: that counts
the frames that were rendered and plays the demo at their pace, so its frame
rate and the speed of the demo stay what they are.  With frame generation it
prints a second line (`3870 images shown  53.7 a second (frame generation)`).
What frame generation does is to be seen where the game runs in real time, in
play and in `playdemo`.  `rt_info` and `rt_showstats 1` say what happens
(`frame generation on: 13 frames a second rendered, 54 shown`), and with
`rt_fg_debug 4` every generated frame carries a white square in the corner of
the view, one place further right for each generated frame of a frame.  The
eye adds them up: three squares are three generated frames between two
rendered ones, no square is no generated frame on the screen.

It works for the frames the Direct3D 12 backend presents (`rt_mode 2` and 3,
and `rt_mode 0` with `rt_fsr 1`), with `rt_fsr` and `rt_nr` or without, and
only while the frames are at least two refresh periods of the display apart
(33 ms at 60 Hz, 17 ms at 120 Hz): faster frames leave no room for a picture
between them, and the frame is presented as without `rt_fg`.  That is not a
fault, and since 2026-11-13 the game says so: after two seconds of it the
console has "frame generation: idle while frames come faster than 57 a second
(72 now): a generated frame needs two refresh periods of this 120 Hz display
between two frames", and `rt_showstats` says from what frame rate down it
works.  The GPU rasterizer alone is far above that.
The cvar is archived.

What "two refresh periods apart" is measured on, since 2026-11-14 in the
Direct3D 12 backend as in the Vulkan one: the renderer's own time for a frame,
without what the presentation of generated frames made it wait.  The Direct3D
12 backend took the time between two frames as it came, and that includes the
refresh periods the generated images stay on the screen (`fg_throttle` before
them, and the GPU waiting for back buffers the display still shows, which the
next frame's `begin_frame` waits for).  One frame that came late (a level
load, a hitch) switched frame generation on, its periods made the next frames
two, three, four periods long, which kept it on: the GPU path tracer's 47
frames a second became 12 on a 60 Hz display, in the build before as well
(387 of 388 frames with generated ones in a run where 3 would have been
right).  Now the frame's time is the CPU's time without those waits or the
GPU's work by its timestamps, whichever is longer (`DXR_Present`): the same
runs stay at 48 frames a second with frame generation idle, a frame rate
capped at 25 (`host_maxfps 25`) gets one generated frame a frame on that
display.

The picture (`dxr/shaders/fg.hlsl`).  Every frame keeps its picture (the 3D
view as it is displayed, without the 2D layer) and its geometry: view depth
and object id of every render pixel, from the tracer's G-buffer or the
rasterizer's z-buffer.  A generated picture lies at a place between the two
frames: 1/2 for one generated frame, 1/4, 2/4 and 3/4 for three.  For a pixel
of it the shader looks for the surface point seen there from the camera at
that place, in both frames: it follows where the point found at a place of a
frame lands in the view between (both cameras, and for entities the rigid
motion between the two frames, a table by object id) and corrects the place,
three steps with a secant estimate.  Found in both frames, the two pictures
are blended where they show the same surface, and the nearer one wins where
they do not; found in one, that one is taken (what the camera or an entity
uncovered); found in neither, the two pictures are blended as they are.  The
pictures are sampled with a Catmull-Rom filter.  The weapon is taken from the
frame as it is.  The 2D layer comes after: status bar, console and menu are
those of the frame, the underwater warp and the palette shift lie between the
two frames' like the picture.  Two frames with nothing in common (a
teleporter, a turn of more than about 70 degrees) get no picture between them.
What moves without the geometry saying so is not followed: particles and
sprites, the frames of a model's animation, light that changes.

The presentation.  All images of a frame are finished at the end of the
frame's work on the GPU and all are presented at once, each copied into its
back buffer by a small command list of its own: every generated frame with
its share of the frame time as the sync interval, the frame with 1.  The sync
interval of a present is, in the flip model, the time its image stays on the
screen at least, in refresh periods (1 to 4).  The swap chain does the timing,
to the vertical blank, and keeps the images a refresh period apart whatever
happens, which is what Qualcomm's display driver needs (see "Presentation on
Qualcomm Adreno").  A frame waits for the one before it (`fg_throttle`): until
the GPU has finished that frame, then for half its frame time.  So the GPU
always has the next list waiting and never more than one.

More than two images a frame need another swap chain.  The `Present` of a
plain one waits when three images are queued, and the next frame would wait
with it; a swap chain with a frame latency waitable object leaves the waiting
to the program, its `Present` returns at once, and the images wait in its
buffers, eight instead of five (up to four images of a frame and two of the
frame before it at a time).  `rt_fg 2` and `3` make the swap chain that way;
going from `rt_fg 0` or `1` to more, or back, starts the backend again, a
short stop like a change of `rt_mode`.  (`vid_vsync 1` on that swap chain: the
backend waits for the latency object itself before a present outside frame
generation.)

The first version presented the frame's own image later, from a timer, half a
frame time after the generated one.  That looks right in every number the
program can take itself and shows nothing on the screen: a `Present` is an
entry in the command queue like a command list, by then the next frame's list
was in the queue, and the image came out behind it, together with that
frame's generated one, which replaced it at once.  What settles such questions
on this machine, where `IDXGISwapChain::GetFrameStatistics` reports nothing
for a window: `-fgprobe` signals a fence behind every `Present` and notes when
the queue got there, `-fgprobewait` also creates the swap chain with a frame
latency waitable object, which the system signals for every image that comes
on; `DXR_Shutdown` prints both with `-rtlog`.  With the timer the two images
of a frame left the queue within 2 ms of each other, every 55 ms.  Now
(60 Hz; path tracing with 4 samples in a 960x540 window):

| scene                                   | `rt_fg` | rendered      | the images of a frame                                                        | shown         |
|-----------------------------------------|---------|---------------|------------------------------------------------------------------------------|---------------|
| `demo1`, frames 50 to 76 ms apart       | 1       | 16.7 a second | the generated one for 2 refresh periods (126 of 132), the frame for 1 to 3   | 33.3 a second |
| `map start`, frames 100 ms apart        | 1       | 10.0 a second | the generated one for 3 periods (90 of 99), the frame for 3 (81 of 98)       | 20.0 a second |
| `demo1`, frames 59 to 89 ms apart       | 3       | 14.1 a second | four (107 frames) or three (49), each generated one for 1 period, rarely 2   | 50.9 a second |
| `map start`, frames 107 ms apart        | 3       | 9.3 a second  | four, the generated ones for 2, 1 and 2 periods, the frame for 1 or 2        | 36.8 a second |

Measured on the Snapdragon X2 Elite (2026-11-11, window not in the
foreground, power mode Balanced; on battery or on mains, which is said with
each number):

* `timedemo demo1`, path tracing, 4 samples, 960x540, on mains: 14.1 fps
  without, 14.3 fps and 28.6 images a second with `rt_fg 1`, 13.6 fps and 50.7
  images a second with `rt_fg 3` (2632 generated frames for 969 rendered ones).
  On battery it was 15.4 without and 15.5 with `rt_fg 1`.  One generated frame
  takes 0.4 to 0.8 ms of GPU time a frame (the composite stage 0.9 to 1.0 ms
  instead of 0.5 at 960x540, 1.5 to 2.1 instead of 0.9 at 1280x720); three
  cost 4 % of the frame rate here.  The list of a frame was submitted 24 ms
  (demo1) and 48 ms (`map start`) before the GPU finished the frame before it.
* one generated frame against the frame that belongs there (ray tracing, the
  demo at 20 and at 40 frames a second, PSNR of the 3D view; two runs of the
  same frame differ by 47 dB): 34.3 to 35.1 dB where a plain blend of the two
  frames has 26.4, 30.1 to 31.1 against 22.4 in a fast turn, 34.4 to 34.7
  against 30.6 in a slow one; fine detail 87 to 97 % of the true frame's.
* three generated frames, 74 ms between the rendered ones
  (the demo at 13.5 and at 54 frames a second), at 1/4, 2/4 and 3/4:
  35.2, 35.6 and 37.6 dB in a slow passage (a blend of the two frames with the
  same weights: 32.1 to 32.2), 29.6, 31.2 and 34.0 (blend 21.3, 23.9, 26.8),
  and 36.3, 36.5 and 36.2 in a fast turn (blend 22.5 to 23.0).
* things that change under it, scripted (console and menu over the view,
  `rt_fg` 0, 1 and 3 in turn, view size, `rt_dxr_scale`, a new map, pause, ray
  tracing and back, the CPU tracer and back), with path tracing,
  with `rt_fg 1` and with `rt_fg 3`: 1600 to 1700 frames each, no
  error.  About 20 frames were not presented, in the parts where the frames
  came faster than the display refreshes.

Not tested: fullscreen (every DXR run in a fullscreen window is a risk on
this machine, see "Presentation on Qualcomm Adreno") and other adapters than
the Adreno (there the first image may be an immediate flip without `rt_fg`;
with it every present has a sync interval).

## The Vulkan backend (`rt_api 1`)

The Windows executable has two GPU backends behind the same `DXR_` functions
(`rt/rt_local.h`, the list in `rt/rt_gpu.h`): Direct3D 12 (`dxr/`) and Vulkan
(`vk/vk_backend.cpp`).  `rt_api` says which (0 Direct3D 12, the default; 1
Vulkan; archived; `-vulkan` and `-d3d12` for a run), and `rt/rt_gpu.c` hands
every call to the one that runs.  A change while the game runs stops the one
backend and starts the other between two frames.  The Vulkan loader
(`vulkan-1.dll`) is linked to be loaded late, so a machine without Vulkan
runs, and gets Direct3D 12 with a line in the console.  A build without the
Vulkan SDK has the backend that cannot be started (`RTQUAKE_VULKAN=OFF`, or
no SDK found).

The Vulkan backend works as the Metal backend does on a Mac: it presents every
frame of the game for as long as it runs, whatever renders it.

| `rt_mode` | what the Vulkan backend shows |
|-----------|-------------------------------|
| 0 | the software rasterizer's own image: the 8-bit buffer through the palette (and through the backend's 3D path where frame generation takes it) |
| 1 | the CPU tracer's image under the 2D layer |
| 2 | the GPU tracer: ray tracing or path tracing (`rt_pathtrace`) with `VK_KHR_ray_query` in one compute shader, the denoiser, the composite |
| 3 | the GPU rasterizer: the meshes drawn with dynamic rendering into a visibility buffer and three translucent layers (sprites and particles), every pixel then shaded by one compute thread from its triangle (`raster.hlsl`, the Metal rasterizer's design) |

The shaders are the Direct3D 12 backend's HLSL, compiled a second time to
SPIR-V with the Vulkan SDK's dxc (`-spirv`): Shader Model 6.6's
`ResourceDescriptorHeap` becomes one array of mutable descriptors (set 1,
binding 0), b0/t0/s0/s1 the bindings of set 0, b1 the push constants, and the
rasterizer is drawn with `-fvk-invert-y` and a reversed infinite depth.  The
backend has its own memory sub-allocator, an upload ring and a ring for the
constants of every pass, and frees what a frame used when the GPU is done with
it.  It needs Vulkan 1.3 with mutable descriptors, buffer device addresses,
descriptor indexing, dynamic rendering and synchronization2; the tracer also
needs acceleration structures and ray queries (without them `rt_mode 2` falls
back to the CPU tracer, and the rasterizer and everything else still run).

What the Direct3D 12 backend does with the 3D view, the Vulkan one does too:
the underwater warp and the palette shift in the composite, neural rendering
(`rt_nr`, the same knobs), frame generation (`rt_fg`, the same
`fg.hlsl`), screenshots (`rt_screenshot`, `rt_autoshot`), `rt_showstats`,
`rt_info`.  Not the FSR upscaler: it is a Direct3D 12 library, and `rt_fsr 1`
says once that the view goes on without it.

Frame generation presents differently from Direct3D 12's sync intervals.
While generated frames are made (and half a second after), the swap chain is
in FIFO mode with eight images or more: a generated frame that is to stay n
refresh periods is presented n times, each time into a swap chain image of its
own, all of a frame's images copied in one submission (which waits for the
images where the copies are made) and presented in their order, and the
display does the timing.  A frame waits for swap chain images where the ones
before it have not been taken yet; that wait is the display's, not the
renderer's, and is taken off the frame time that decides how many generated
frames a frame gets.

`-vkdebug` turns on the validation layer, its messages in the console.  Every
renderer, frame generation (with the rasterizer and the tracer)
and `vid_restart` run without a message
(Radeon 8060S, driver 26.10.1, 2026-11-13).  Two traps it found, kept in the
code: images transitioned in a command buffer that was then thrown away are
not in the layout the backend thinks (a frame that is not presented is now
submitted without a swap chain image instead), and the backend's structs live
in an anonymous namespace (`VkState`, `FrameRes` and others have namesakes in
`dxr_backend.cpp`, and one executable may not have two classes of a name).

The present probe (`rt_fg_probe`) asks the swap chain when each image came on
the screen where it can say (`VK_KHR_present_id2`, `VK_KHR_present_wait2`).
AMD's driver offers both and answers every question `VK_ERROR_UNKNOWN`; the
probe then says what is known without it: the images handed over, the refresh
periods each was to stay, and how long frames waited for swap chain images.

Measured on the development machine (Ryzen AI MAX+ 395, Radeon 8060S,
`timedemo demo1`, 1280x720 window, vertical sync off, 2026-11-13):

| renderer | Direct3D 12 | Vulkan |
|----------|-------------|--------|
| path tracing (`rt_mode 2`, `rt_pathtrace 1`) | 74.5 fps | 76.6 fps |
| ray tracing (`rt_mode 2`, `rt_pathtrace 0`) | 71.2 fps | 88.7 fps |
| the GPU rasterizer (`rt_mode 3`) | 1684 fps (measured later the same day, when Vulkan's was 1259) | 1380 fps |
| the software rasterizer (`rt_mode 0`) | 489 fps (GDI) | 527 fps |

The two tracers draw the same picture: the mean difference of a frame of
`start` between Vulkan and Direct3D 12 is 0.32 of 765 (the sum of the three
channels) with ray tracing, 1.6 with path tracing (its noise), and the
rasterizer's frame differs from the Direct3D 12 tracer's by 0.9.

## The GPU rasterizer on Windows (`rt_mode 3`)

`rt_mode 3` draws the scene with the GPU's graphics pipeline instead of tracing
it, in both backends - Direct3D 12's standard pipeline (no DXR in it: no
acceleration structure is built, no ray is cast) and Vulkan's - the way the
Metal backend does on a Mac (see "The rasterizer of the Metal backend").  The
two share their shaders:

1. `raster.hlsl`, `raster_vs` and `raster_ps`: the tracer's triangles, fetched
   from its buffers by the number of the vertex (no vertex or index buffer, no
   input layout), are drawn with a reversed infinite depth into a visibility
   image, R32G32_UINT: the triangle and the instance record + 1 a pixel shows.
   A draw is a range of an instance's arena triangles (opaque, alpha tested,
   special), named by four root constants (Direct3D 12) or push constants
   (Vulkan).  The alpha tested ranges have a pixel shader of their own
   (`raster_alpha_ps`): the opaque ones' has no `discard`, so the depth test
   goes before it.
2. `billboard_ps`: the sprites and particles into three half float images,
   against the depth of the rest without writing it, with blending that adds
   up what `apply_translucent` adds up along a ray; every tile of 8x8 pixels it
   draws into gets the frame's mark.
3. `pathtrace.hlsl` compiled with `RT_RASTER`, one compute thread a pixel:
   where on its triangle the pixel's ray meets it (as the tracer works it
   out), the material, the light of the map's lightmaps (with their styles;
   for an entity without them what `R_LightPoint` finds under it, as the
   software renderer lights it) and the dynamic lights, unshadowed - the
   tracer's G-buffer, with the layer images of step 2 where the tiles are
   marked.  The composite, the upscaler, neural rendering
   and frame generation take it as a traced frame.  With
   none of those (frame generation that is on but idle counts as none) the
   frame is "lean": the lit color is all it makes, and where the view is of the
   render size, neither warped nor a debug view, it is made in one pass with
   the flames and the composite (`RT_RASTER_FINAL`), see "The GPU rasterizer at
   3840x2160 (2026-11-17)".

In Direct3D 12 (`dxr/dxr_backend.cpp`: `DXR_RenderDrawnFrame`, `draw_scene`,
`make_draw_pso`, `ensure_draw_targets`) the graphics pipelines use the compute
passes' root signature (b0 the frame constants, b1 four root constants, the
heap indexed directly), the render target and depth views live in two small
heaps of their own, and the scene's buffers and textures are kept in a state
both the compute and the pixel shaders read (`SCENE_READ`).  The adapter has to
be the one the tracer needs (DXR 1.1, Shader Model 6.6); without the
rasterizer's pipelines `rt_mode 3` falls back to the software rasterizer.

Checked on the Radeon 8060S, 2026-11-13: the Direct3D 12 rasterizer's frame of
`start` is the Vulkan rasterizer's to the pixel (mean difference 0.00 of 765);
neither the debug layer (`-dxrdebug`) nor the validation layer (`-vkdebug`)
reports anything; switching `rt_mode` 2, 3, 0, 3 with `rt_fsr`, 2 while the
game runs.  `timedemo demo1`, 1280x720 window: 1684 fps in Direct3D 12, 1259
in Vulkan (the tracers: 71 to 89, see "The Vulkan backend").

## Game logic and rendering on their own clocks (`host_maxfps`)

Quake ran everything at one pace: `Host_FilterTime` let a frame through at
most every 1/72 s, and every frame was a tick of the server (QuakeC, physics,
the messages to the clients), the client's reading of them and the
rendering.  So the GPU rasterizer, 1700 frames a second in a timed demo,
showed 72 in play, on a 120 Hz display unevenly, and the main loop asked for
the next frame in a busy loop: one core at 100 % for nothing.

Since 2026-11-14 the game logic and the frames run on clocks of their own when
`host_maxfps` (default 250, 0 = no limit, archived, Video menu "Max frame
rate") is above 72 (`host.c`, `_Host_Frame`):

* the server's logic runs in ticks of at least 1/72 s of game time (half a
  millisecond earlier still counts, so that two frames of a 144 Hz display
  are a tick however the clock rounds them); a tick takes the game time since
  the one before, as the QuakeSpasm family of ports does: at 250 frames a
  second every fourth frame is a tick (62.5 a second), at 120 every second
  (60), at 144 every second (72), above 1000 about 71;
* the commands to the server go with the ticks (`CL_SendCmd`), and the input
  of every frame is gathered for them (`CL_AccumulateCmd`): the view turns
  with the mouse and the turning keys in every frame, the movement the mouse
  makes (strafing, moving without mouse look) is added up, the speeds of a
  joystick's axes are averaged over the frames (`IN_MoveParts`);
* the client draws every frame and puts what moves between the two last ticks
  it got (`CL_LerpPoint`, which Quake did only for a remote server and for
  demos): what moves lags up to one tick behind the server, as it does on a
  server across the network, while the mouse view is immediate;
* the main loop sleeps until the next frame is due (`Sys_WaitFor`: a high
  resolution waitable timer on Windows, the last half millisecond still spun
  through; on the Mac a kqueue timer marked critical and the last tenth of a
  millisecond, see "Changes to the shared code on a Mac" in the macOS section:
  `usleep` sleeps half as long again there);
* the lower bound of a frame's time is 0.1 ms (was 1 ms: above 1000 frames a
  second the game ran faster than the clock).

`host_maxfps 72` and below is Quake as it was: a tick in every frame, nothing
interpolated for a local server.  A timed demo runs as fast as it can as
before, one message a frame.

Measured on the development machine, 2026-11-14 (mg3, "Through the First
Arch": 98080 triangles, 412 lights; 1280x720 window):

| renderer, `host_maxfps`         | frames/s | ticks/s | a tick  | main thread busy |
|---------------------------------|----------|---------|---------|------------------|
| GPU rasterizer D3D12, 72        | 72       | 72      | 0.12 ms | 7 % (the busy loop made it 100 %) |
| GPU rasterizer D3D12, 250       | 250      | 62-63   | 0.13 ms | 15 %             |
| GPU rasterizer D3D12, 0         | ~1650    | 70-72   | 0.13 ms | 100 %            |
| GPU rasterizer Vulkan, 0        | ~1100    | 70-71   | 0.12 ms | 100 %            |
| software rasterizer 1920x1080, 0 | 160-180 (GDI), ~200 (Vulkan) | 55-68 | 0.15 ms | 100 % |
| GPU path tracer, 250            | 47-48    | 47-48   | 0.17 ms | 100 % (waiting for the GPU) |

The game time ran at 99 to 101 % of the clock in all of them.  Running
forward on `start`, the camera moved 0.78 to 0.81 units in every frame at 250
frames a second (a tick every fourth), 1.63 to 1.69 at 120 and 2.75 to 2.88 at
72: 200 units a second each time, and no frame without movement.

Why the logic does not get a thread of its own: a tick costs 0.12 to 0.3 ms
(the measurements above), once in about 14 ms, and it shares with the client
the network's message buffer (`net_message`), the console, the command
buffer, the zone allocator and `Host_Error`'s jump out of the frame.  A
thread for it would save at most that tenth of a millisecond, for locks around
all of those.  The GPU already works beside the CPU: both backends keep two
frames in flight, and a GPU mode's CPU time is a small part of its frame (see
"Where the time of a frame goes").

`host_speeds 1` prints once a second where the frames' time went (`250
frames/s, 62 ticks/s (game time 100%): input 0.00, logic 0.13 a tick, client
0.00, render 0.61, sound 0.00 ms; busy 16%`; it printed whole milliseconds
every frame), and the first line of `rt_showstats` is the same in short.

### Monsters between their steps and animation frames (`r_lerpmove`, `r_lerpmodels`, 2026-11-16)

A monster in Quake moves only when it thinks: ten times a second its QuakeC
(`ai_walk`, `ai_run` and the like) takes a step of a few units and sets the
next frame of its animation (`MOVETYPE_STEP`).  The server marks such an
entity `U_NOLERP` ("don't mess up the step animation"), and the client put it
on the spot of the last message: with the frames faster than the ticks it
stood on a step for six or seven ticks and then jumped.  At 250 frames a
second a walking monster did not move in 96 % of the frames and moved 30 to
110 times its mean speed in the others; in the frames after the first one
between two ticks it was even put between the last two messages (a tick
back, then forward again).  Its animation changed frames ten times a second.

Both are smoothed now, on by default; `cl_nolerp 1` turns them off with the
rest of the interpolation, each has a switch of its own (Video menu, View):

* **steps** (`r_lerpmove`, `CL_LerpStep` in `cl_main.c`): a step starts where
  the monster is shown when the step comes and ends on the server's spot
  0.1 s and one tick later (with 72 ticks a second some steps come a tick
  late, and the monster should not stop before the next one); its angles turn
  with it.  A spot that changes in two messages in a row (falling, carried by
  a platform) is followed within a tick; a jump of more than 100 units is a
  teleport and is not shown as a move.  The monster is shown up to a step
  behind the server, as a remote server's entities are a message behind;
* **animation frames** (`r_lerpmodels`, `CL_AliasLerp`): an alias model goes
  from its last frame to the new one in 0.1 s (frame groups, which animate by
  themselves, stay as they were): the monsters, other players and the player
  of the chase camera, the weapon in the hand.  The software rasterizer puts
  every vertex and its light between the two poses (`r_alias.c`; the box that
  decides about clipping is the one of both frames); the tracers and the GPU
  rasterizer draw such a model from a mesh of its entity's own, dynamic like
  the particles' and rebuilt every frame while the model blends
  (`rt/rt_scene.c`).  The Metal backend refits that mesh's acceleration
  structure from frame to frame instead of building it (a build every 16th
  frame) and builds the dynamic meshes of a frame side by side, in scratch
  memory that Metal does not track: built every frame in the one scratch
  buffer they cost the GPU tracer 9 % in the timed demo below, 1 to 3 % now.
  The Direct3D 12 and Vulkan backends build them every frame.  On Windows
  (Radeon 8060S, the timed demo below, two runs each) that costs the CPU's
  scene 0.27 ms a frame (0.21 -> 0.48 ms) and the GPU's tracing nothing
  measurable (5.10-5.18 -> 5.14-5.26 ms); frames a second, off / on: Vulkan
  path tracing 125-126 / 124-128, Direct3D 12 118.4 / 118.6, the GPU
  rasterizers 1854 / 1877 (Vulkan) and 2458 / 2419 (Direct3D 12), the CPU
  tracer 8.7 / 8.9, the software rasterizer 873 / 885.  The pictures of a
  frame where the models blend were checked there too, in all of them, and the
  validation layer (`-vkdebug`) has nothing to say about the path tracer or the
  rasterizer.

Measured on the M5 Max (software rasterizer, 960x540, 250 frames a second; a
walking monster: the server moved it within 0.13 s before and after the
frame):

| frames of walking monsters                                   | `r_lerpmove 0`, `r_lerpmodels 0` | 1, 1  |
|--------------------------------------------------------------|----------|-------|
| a local game (`e1m3`, the zombies; 72 ticks a second): frames without movement | 96 % | 1 % |
| the same: the largest move of a frame / the mean speed (99th percentile) | 112 (28) | 4.9 (2.6) |
| `playdemo demo1` (11 messages a second): frames without movement | 96 % | 7 % |

In the local game a zombie moved 0.10 to 0.16 units in every frame, changing
its speed only where a step of another length began (QuakeC's `ai_run`
distances differ from frame to frame).  `timedemo demo1`, 1280x720, two runs
each, frames a second (the demo has 11 messages a second, so every frame of
the timed demo starts a new step and a new frame blend: the most work these
meshes can make):

| renderer                        | off           | on            |
|---------------------------------|---------------|---------------|
| software rasterizer             | 1576 / 1594   | 1587 / 1592   |
| Metal rasterizer (`rt_mode 3`)  | 5757 / 5772   | 5675 / 5740   |
| Metal ray tracing (`rt_mode 2`) | 175 / 168     | 173 / 164     |
| CPU tracer (`rt_mode 1`)        | 35.3 / 34.2   | 34.5 / 33.5   |

The pictures were checked in all four renderers at a frame of a demo where the
models blend (`host_framerate 0.004`: the same picture in repeated runs): the
meshes are whole, the poses between the two frames, and the refitted
structures give the picture of built ones to the pixel.

## Where the time of a frame goes (2026-11-14)

What the CPU does in a frame of each renderer, measured with the timings
above, `-rtlog` and a sampling profiler (mg3, the same map, 1280x720):

* GPU path tracer: 0.2 to 0.4 ms of the CPU a frame (the scene, the uploads,
  the command list); the rest is the GPU's (trace 15 ms, denoiser 2.5 ms in
  Direct3D 12).  The statistics counted the CPU's wait for the GPU in
  `begin_frame` as the scene's time (17 to 24 ms "scene"); it is "GPU wait"
  now (`rt_showstats`, `-rtlog`, `rt_scene.stats.wait_ms`), in both backends.
* GPU rasterizer: 0.5 to 0.6 ms a frame in Direct3D 12, 0.9 in Vulkan.
* CPU tracer: the tiles of a frame run on all threads (`rt_threads 0`: 32),
  so did the passes of the denoiser, but its a-trous filter was scalar on x64
  (only the ARM64 build had a vector one, NEON): 46 ms of a 130 ms frame of
  path tracing.  The selected kernels filter vectors of pixels now
  (`rt_kernels.c`, `atrous_span`: 4 with SSE4.1, 8 with AVX2, 16 with
  AVX-512, on planar copies of the buffers, the exponentials the NEON
  filter's polynomial; `rt_denoise.c` filters the bands along the left and
  right edge pixel by pixel): 9.5 ms with AVX-512, 13 with AVX2, 20 with
  SSE4.1, the picture the scalar filter's (mean difference 0.00 of 765).  A
  timed demo of path tracing with 8 bounces: 8.7 frames a second before, 12.8
  after; in play 8 became 11.  `rt_simd` picks the kernels of the denoiser as
  well.
* Software rasterizer: 85 % of its frame is `R_RenderView` on one thread
  (edge lists, spans, the surface cache: one global state, as in 1996), the
  rest the 8 to 32 bit palette pass and the blit.  The palette pass on the
  worker pool was tried: waking the sleeping workers cost the main thread as
  much as the pass took (7.5 % of the frame waiting for them), so it stayed
  on one thread; workers that spin 50 microseconds before they sleep did not
  change the denoiser either (9.72 against 9.83 ms) and were not kept.

A `config.cfg` that travels between machines
can carry `rt_simd` and `rt_threads` of another one: `rt_simd 1` set on an
ARM64 machine, where it does nothing, is SSE4.1 on x64 (the traversal 13 to 20 %
slower than AVX-512, the denoiser twice as slow), and `rt_threads 6` uses 6
of 32 threads.  `0` (auto) is right everywhere; the Video menu shows `rt_simd`
in the x64 builds only.

## The GPU's frame on a Ryzen AI MAX+ 395 (2026-11-16)

Radeon 8060S (40 compute units of RDNA 3.5 sharing LPDDR5X with 16 Zen 5 cores),
`timedemo demo1`, -rtlog, every build before and after in turns, two runs each.
A run starts from the same `config.cfg` (the game saves into it the cvars a
command line set: `rt_denoise 0` of one run was the next one's otherwise).
Pictures were compared with `RTQ_FIXED_SEED=n` in the environment (both GPU
backends then take n for the frame's random numbers, see `fill_constants`) in a
view `setpos` makes in `e1m3` with `host_framerate 0.02`: two runs of one build
are then the same picture but for 30 to 60 pixels one step apart.

The frame was (Direct3D 12, ray tracing, 1280x720): trace 5.9 ms (0.5 of it
the uploads and the acceleration structures), the denoiser 2.2, the composite
0.6, the CPU's scene 0.5 (beside the GPU's work).  What changed:

* **The denoiser** (`denoise.hlsl`): the variance prep is the end of the
  temporal pass, the copy of the last result the end of the last a-trous
  iteration, and the temporal result without a spatial filter the end of the
  temporal pass (three full screen passes fewer).  An a-trous iteration reads
  its 5x5 taps from group shared memory, a group filtering 8x8 pixels of the
  lattice of the step (2.25 reads of normal and depth, object id and color a
  pixel instead of 25); a tap's weight is the normal's 64th power by squaring
  and one `exp` of the sum of the depth's and the luminance's exponents; the
  moments are RG32F (they were RGBA32F with two channels unused).  The sums and
  their order are the old ones: the pictures are the same within the noise of
  two runs.  2.2 -> 1.8 ms.
* **No copies of the geometry**: the next traced frame's reprojection had the
  frame's normal and depth, object ids and world positions copied into images
  of the previous frame's at the end of every frame (72 bytes a pixel, the
  world positions of which no shader read).  Normal and depth and the object ids
  are two images each now, used by turns like the denoiser's history
  (`histIndex`).  The composite's time, which had the copies, 0.6 -> 0.2 ms.
* **Shadow rays of ray tracing**: a ray something blocks was traced again
  against the world alone, to tell a static shadow from a dynamic one
  (`shadow_ray`).  The first query knows the instance whose triangle ended it:
  when that is the world the shadow is static at once.  The CPU tracer's
  `shadow_ray` does the same.  The same pictures; the trace 0.35 to 0.4 ms
  shorter, the CPU tracer's ray tracing 6 % faster (640x360: 34.6 -> 36.7
  frames a second).

| `timedemo demo1`, frames a second | 1280x720 before | after | 1920x1080 before | after |
|-----------------------------------|-----------------|-------------|------------------|-------------|
| Direct3D 12, ray tracing          | 111 / 114       | 127 / 128   | 49 / 51          | 58 / 58     |
| Direct3D 12, path tracing         | 114 / 114       | 123 / 124   | 50 / 50          | 55 / 56     |
| Vulkan, ray tracing               | 130 / 131       | 151 / 153   | 58 / 58          | 70 / 70     |
| Vulkan, path tracing              | 121 / 122       | 132 / 134   | 52 / 53          | 59 / 60     |

At 1920x1080 the denoiser went from 5.1 to 5.7 ms to 3.8 to 4.2, the composite
from 1.3 to 0.6 or 0.7.

Measured and not kept:

* the wave size: `[WaveSize(64)]` on the Direct3D 12 compute variant of the
  tracer made it slower (5.8 -> 7.0 ms ray tracing, 6.0 -> 7.8 path tracing),
  the denoiser the same; Vulkan with a required subgroup size of 32 or 64 traces
  as fast as with the driver's choice;
* one pair of transitions around all of a frame's uploads into a buffer in
  Direct3D 12 instead of one around every range: no difference;
* normal and depth in half floats: 0.25 ms less, but 2.5 % of the pixels one to
  nine steps apart;
* the 3x3 variance of an a-trous iteration with steps 2, 4 and 8 reads pixels
  that are not on the group's lattice (0.28 ms of the denoiser); an exact way
  around it (a pass of its own for each step) would save 0.1 ms at most;
* the CPU tracer's threads and kernels: `rt_threads 0` (32 threads) and
  `rt_simd 0` (AVX-512) are the best (640x360, path tracing: 16 threads 28
  frames a second, 24 threads 38, 32 threads 45; AVX2 42).

The same HLSL traces about 25 % faster through the Vulkan driver than through
the Direct3D 12 one on this machine (ray tracing, the trace alone: 4.2 against
5.4 ms; the primary ray with its material 0.5 ms in both, the lighting without
shadow rays 1.5 against 2.0, the six shadow rays 2.3 against 3.0), whichever of
Direct3D 12's variants (`rt_dxr_inline`: the raytracing pipeline and the
compute shader take the same time).  The Vulkan driver here has no mailbox
presentation: with `vid_tearing 0` and `vid_vsync 0` it presents in FIFO
order, which is vertical sync.

## The GPU rasterizer at 3840x2160 (2026-11-17)

On an x64 laptop with an RTX 5090 Laptop GPU (driver 32.0.16.2101) and a
3840x2160 display at 60 Hz, `timedemo demo1` of `rt_mode 3` read 305 frames a
second in a fullscreen window of the display's size, 1135 at 1920x1080 and
2140 in a 1280x720 window: nine times the pixels took seven times as long,
about 0.38 ns a pixel, which is the bus's pace and not the GPU's.  Timestamps
around every pass of a 3840x2160 frame (Direct3D 12, `timedemo demo1`) said
where it went (the middle column is the build before without the two copies
below; with the copy of 2.3 ms in the frame the other passes measured shorter):

| pass (ms of the GPU a frame)                   | before | without the copies | after |
|------------------------------------------------|--------|--------------------|-------|
| what is seen (`raster_ps`) and the billboards  | 0.14   | 0.21               | 0.18  |
| the shading kernel                             | 0.35   | 0.43               | -     |
| the flames (`rt_flame`)                        | 0.19   | 0.22               | 0.01  |
| the 2D layer's upload                          | 0.05   | -                  | 0.004 |
| the composite                                  | 0.09   | 0.14               | -     |
| shading, flames and composite in one pass      | -      | -                  | 0.42  |
| the copy into the back buffer                  | 0.04   | 0.05               | 0.04  |
| the copy into the screenshot buffer            | 2.34   | -                  | -     |

What changed, in the order of what it brought:

* **The screenshot buffer.**  Every frame copied the final image into the
  readback buffer, in the memory of the processor, in case a screenshot
  (`rt_screenshot`, `rt_autoshot`) wanted it: 33 MB a frame at 3840x2160 over
  the bus, longer than all the rest of the frame.  The backends now remember
  which image was presented last (the final image, or with `rt_fg_debug 1` a
  generated one) and `DXR_ReadbackPresent` copies it when a screenshot is
  taken, in a command list of its own: nothing draws into it before the next
  frame.  305 -> 716 frames a second at 3840x2160.
* **The 2D layer by rows.**  The view of the 8-bit buffer was filled with the
  see-through index and the whole buffer uploaded every frame: 8 MB each for
  the processor and the bus.  What draws into `vid.buffer` marks its rows now
  (`VID_MarkRows`, vid.h: every function of draw.c, the software renderer's
  view, the fill), `fill_overlay` fills again only the rows of the view that
  were drawn into since its last fill, and the backends upload only the rows
  marked since their last upload, a copy for every run of them (the overlay
  image is uploaded whole when it is new, and in Direct3D 12 after a command
  list with an upload in it was thrown away).  In play that is the crosshair,
  some lines of text and the status bar when it changes.  716 -> 900.
* **The flames within their rectangle.**  The flames' images were cleared,
  resolved and copied back at the size of the view.  `RT_FlameScreenRect`
  (rt_flame.c) projects their bounding spheres as `raster_vs` projects (a
  sphere lies in a box of the view's space whose corners have the extremes of
  the projection) and the backends clear, draw, resolve and copy within that
  rectangle alone; with no flame in front of the camera there is nothing to
  do.  The rasterizer's `flame_ps` reads the view's depth from the depth
  buffer (near plane / depth, typeless in Direct3D 12, sampled in Vulkan), so a
  lean frame with flames no longer writes the G-buffer's normal and depth (16
  bytes a pixel).  Where a silhouette is in front of a flame the depth is the
  rasterizer's own at the middle of the pixel rather than the shading kernel's
  point on the triangle, which moves a few pixels of the fire by a step.
* **The billboards' tiles.**  The shading kernel read the three layer images,
  24 bytes a pixel, at every pixel; with particles in the view (most frames of
  the demo) that was a third of its time at 3840x2160.  `billboard_ps` marks
  the tile of 8x8 pixels it draws into with the frame's mark
  (`FrameConstants.misc3`, x the mark, w the tiles' heap slot; a mark per frame
  instead of a clear) and the kernel reads the layers in marked tiles alone.
  In Vulkan this needs `fragmentStoresAndAtomics`.
* **The opaque draws without a `discard`.**  `raster_ps` tested the alpha of
  every pixel when a range was alpha tested, so the shader had a `discard` and
  the depth test went after it for every triangle.  The alpha tested ranges
  have `raster_alpha_ps` and a pipeline of their own, the opaque shader is
  `[earlydepthstencil]`, and so is `billboard_ps`.
* **Lean while frame generation is idle.**  With `rt_fg` on (`rt_fg 3`, for
  example) no frame was lean, and every frame wrote the six images of the
  G-buffer, 60 bytes a pixel, for generated frames that a renderer faster than
  two refresh periods never gets.  A frame is lean now unless frame generation
  is active (`fg.active`, decided in `DXR_Present` from the frames' pace); the
  frame on which it becomes active is still lean and is presented without a
  generated picture, the next one has its G-buffer.  At 3840x2160 with `rt_fg
  3`: 849 -> 1177 frames a second before the next change, 1366 after it.
  Frame generation still starts when frames are slow (`host_maxfps 20`: 100
  generated frames in a run where the build before made 101).
* **The lean frame in one pass.**  The shading kernel wrote the lit color
  (half floats, 8 bytes a pixel), `flame_resolve` read it and wrote its result
  into `tmp0`, which was copied back, and the composite read it again.  Where
  the composite only puts a view of the render size under the 2D layer (no
  upscaler, network, generated frames, underwater warp or debug view)
  `pathtrace.hlsl` compiled with `RT_RASTER_FINAL` does all three for every
  pixel of the window in `DXR_Present`: the 2D layer, or under it the view's
  pixel shaded, the flames' light added (`flame_light`, flame_common.hlsli,
  shared with `flame_resolve`: the heat haze shades the pixel it moves to
  instead of reading it), tone mapped and tinted.  `DXR_RenderDrawnFrame`
  draws what is seen and the flames' volumes and nothing else.  The lit color
  is rounded to half floats where the image it went into had them, so the
  picture is the three passes' to the pixel in Direct3D 12; in Vulkan the
  rounding of `f32tof16` differs from that of a store into a half float image,
  and 2 % of the pixels differ from the three passes' by one step.

`timedemo demo1`, the build before and this one in turns, three runs each,
frames a second (`rt_fg 0`, `vid_vsync 0`, `host_maxfps 0`):

| view                                   | before          | after              |
|----------------------------------------|-----------------|--------------------|
| 3840x2160 fullscreen, Direct3D 12      | 305 / 304 / 302 | 1367 / 1364 / 1363 |
| 3840x2160 fullscreen, Direct3D 12, `rt_fg 3` | 289 / 290 / 290 | 1367 / 1376 / 1355 |
| 3840x2160 fullscreen, Vulkan           | 280 / 279 / 279 | 1132 / 1131 / 1130 |
| 2560x1440 window, Direct3D 12          | 676 / 675 / 674 | 2620 / 2592 / 2580 |
| 1920x1080 fullscreen, Direct3D 12      | 1130 / 1141 / 1139 | 2894 / 2859 / 2825 |
| 1920x1080 fullscreen, Vulkan           | 986 / 991 / 990 | 2712 / 2764 / 2788 |
| 1280x720 window, Direct3D 12           | 2159 / 2165 / 2178 | 2988 / 2942 / 3007 |

At 3840x2160 the GPU is busy for about 0.66 ms of a 0.73 ms frame; at 1920x1080
and below the processor sets the pace.  Of the one pass's 0.42 ms, reading what
is seen and the 2D layer and writing the final image is 0.12 ms, the triangle,
its material and texture 0.2 ms, the lightmaps and the dynamic lights 0.12 ms.

The pictures were compared in Direct3D 12 and Vulkan with the build before, in
views `setpos` makes in `e1m3` (`host_framerate 0.02`, the screenshot after a
fixed number of frames: `wait`s and then `rt_autoshot 1`) with flames and with
particles a point file puts in front of the camera, at 1280x720, 1000x700
(rows that are no multiple of 256 bytes) and 3840x2160, with `viewsize` 90, 100
and 120, the menu, the console and its notify lines, `rt_dxr_scale 0.7`, the
tracer (`rt_mode 2`), `rt_fg 3`, and frames of the demo: the same pictures but
for the console's lines with times in them, a few dozen pixels of the fire by
up to 9 of 765 (the depth above), and in Vulkan the rounding above.  Neither
the debug layer (`-dxrdebug`) nor the validation layer (`-vkdebug` with
`VK_LAYER_PATH` at the SDK's `Bin`) reports anything the build before did not
(three warnings about buffers created in the unordered access state, there
before), switching `rt_mode` 3, 2, 0, 3, `viewsize`, `rt_dxr_scale` and `rt_fg`
while the game runs.

Two things to know when pictures with particles are compared: a particle's
size comes from its address (`add_particles`, rt_scene.c), which differs from
run to run, so the same frame of two runs of one build can differ wherever
particles are; and an environment variable more or less moves those addresses.
A view without particles is the same in every run.

Measured and not kept: reading two texels of a row of a lightmap with one
wider load (three words for the six bytes of two RGB texels instead of a load
or two for each) gave the same pictures and no time; the flames' code in its
own pass over their rectangle, so that the one pass needs fewer registers,
would save 0.02 ms.

## macOS (Apple silicon): Metal and frame generation

`rtquake-mac` is the same engine built with Apple clang for Apple silicon.  The
CPU tracer runs on the NEON kernels of the ARM64 build, and where the Windows
builds have the Direct3D 12 backend this one has a **Metal** backend
(`mtl/mtl_backend.mm`, shaders in `mtl/shaders`) behind the same functions:
Metal ray tracing, the denoiser, the composite, MetalFX in the place of FSR,
and frame generation.  Built and measured on a MacBook Pro with an M5 Max (18 cores,
40 GPU cores, 128 GB, the built-in 120 Hz display), macOS 27.2, Xcode 27.1,
on 2026-11-12.

### Building and running

Requirements: Xcode with its Metal toolchain (`xcrun metal`; since Xcode 26 a
component of its own: `xcodebuild -downloadComponent MetalToolchain`), CMake
3.20+, Ninja.

```
cd Quake/WinQuake
./build_mac.sh                        (configures build-mac/ with Ninja and builds the game)
./build_mac.sh -DRTQUAKE_NATIVE=ON    (-mcpu=native instead of the baseline of Apple silicon)
```

The game is written to the workspace root as `rtquake-mac`, next to the Windows
executables.  The Metal shaders are
compiled at build time (`xcrun metal`, `metallib`) and embedded, like the DXIL
of the Windows builds.

```
./rtquake-mac -game mg3 +map start    (from the workspace root, where the game directories are)
```

The command line, the cvars and `config.cfg` are those of the Windows builds;
a game directory can be shared between them.  What is particular to the Mac:

* `-window -width W -height H` opens a window of W x H points whose image is
  W x H pixels.  The display here runs at its native 3024x1964 with a scale
  of 1, so a point is a pixel; in a scaled (Retina) mode the image is
  magnified by the display's scale, pixel for pixel, and `-hidpi` makes the
  window W x H physical pixels instead.  `-fullscreen` is a borderless window
  over the display, below the camera housing: without `-width` at the
  display's own pixel size (3024x1900 here), with it the image is stretched.
  `-exclusive` makes the display the game's alone and runs it in the mode of
  the game's size: see "Fullscreen on a Mac" below.
* the video mode can be changed while the game runs.  `vid_fullscreen` (0 a
  window, 1 the fullscreen window, 2 the exclusive display), `vid_width` and
  `vid_height` (0: the display's own size), `vid_refresh` (the refresh rate of
  the exclusive mode, 0 the highest; `-refresh` says it for one run) and
  `vid_hidpi` (`-hidpi` for one run) are archived, `vid_restart` makes the
  window again with them, and the Display page of the Video menu sets them
  and runs it ("Apply video mode").  The window, the Metal backend and the
  buffers of the software rasterizer are made again in the size asked for; the
  map and the game stay.  A
  start without `-window`, `-fullscreen`, `-exclusive`, `-width` and `-height`
  takes the mode that was saved (`config.cfg` is read for it before the window
  is made); the switches go first, for that run, and leave what is saved
  alone.  The Windows builds take their mode from the command line only, and
  have no `vid_restart`.  Checked 2026-11-12: `vid_restart` from a script in
  `rt_mode` 2, 3, 0 and 1 (960x540, 1600x900, 800x600,
  640x480, back to 1280x720), after which the view differs from that of a
  fresh start by the noise of the soft shadows alone (1.5 of 255 on average);
  a start from a saved exclusive mode without switches, and with them.
* `rt_mode 3` is rasterization on the GPU: the Metal backend draws the scene
  and lights it with the map's lightmaps, without a ray
  (see "The rasterizer of the Metal backend" below).  The Windows builds
  take 3 for 2.
* `rt_mode 2` is Metal ray tracing; `rt_dxr_scale` is its render scale (the
  cvar names stay).  `rt_dxr_inline`, `vid_tearing` and `rt_simd` have no
  effect: there is one tracer (the compute kernel), one presentation, one
  kernel set.
* the pointer is the game's only while it plays and its window is in front:
  in the console, in a menu, during a demo and with the game paused it is
  released.  A fullscreen window keeps it then, and whatever `_windowed_mouse`
  says: that setting is the window's, as in the Windows builds.  A pointer
  that stands outside the game's window when the game takes it (on the other
  display) is brought into the window first, so that a click does not go to
  another application.  `-nomouse` leaves the pointer alone.  Command-Q quits.
* `-stdout` echoes the console to the standard output.  A crash writes
  `rtquake_crash.txt` (signal and backtrace) into the working directory.
* sound is Core Audio (the default output unit, the mixer's 11025 Hz 16 bit
  stereo; `-sndspeed N` for another rate).  It keeps playing while the window
  is not in front.  There is no music, as on Windows.

### What the port changed

* `cmake/macos.cmake`, included by `CMakeLists.txt` on a Mac: Apple clang with
  `-fno-strict-aliasing -fwrapv -fcommon` (the engine is 1996 C), a 16 MB
  stack, link time optimization, `-ffast-math` for the files that have
  `/fp:fast`.  The warnings the MSVC builds switch off are off; a call of an
  undeclared function stays an error, because on Apple silicon a variadic
  function called without its prototype gets its arguments in the wrong place.
  The sources needed none of that fixed: the ARM64EC port had already declared
  what was undeclared.
* the platform code is `mac/sys_mac.m` (start, files, time, errors, the crash
  handler), `mac/vid_mac.m` (a Cocoa window with a Metal layer; the keyboard
  and the mouse, taken from the event queue once a frame) and `mac/snd_mac.c`
  (Core Audio: the device takes its samples from the mixer's ring buffer).
  `vid_rt.c` is the video driver here too, with its Win32 parts behind
  `_WIN32`.  `net_udp.c` and `net_bsd.c` stand in for the Winsock driver.
* the worker pool of the CPU tracer (`rt/rt_threads.c`) has a POSIX threads
  twin, the processor's features come from `sysctl`, the directory listing of
  `rt_prep` from `opendir`.
* `struct qsockaddr` has the BSD layout of `struct sockaddr` on a Mac (a
  length byte before the family), and `UDP_Init` no longer follows a null
  pointer when the machine's own name does not resolve.
* `config.cfg` stays what it was.  The game writes it with the line ends the
  file had (CR LF where it came from a Windows build; `Host_WriteConfiguration`),
  `IN_Init` is called where Win32 calls it (the archived cvars are written in
  the order of their registration), and the cvars of this build are registered
  by the others as well, which leave them alone.  A run on the Mac adds the
  eight lines of those cvars
  (six of neural rendering and of frame generation, `vid_refresh`, `vid_hidpi`) to
  a `config.cfg` from Windows and changes nothing else about it.
  Since 2026-11-16 this build registers the Windows builds' cvars too (`rt_api`
  in `rt/rt_gpu.c`; `rt_nr_ngx`, `rt_nr_amd`, `rt_nr_async`, `host_maxfps`,
  `r_softthreads` and `r_softavx512` are in the code both compile).
* the Metal backend presents *every* frame of the build: the software
  rasterizer's own image and the CPU tracer's are composited by it as well
  (there is no GDI to fall back to), and it lives as long as the window does.
  With `rt_nr` or `rt_fg` on, `rt_mode 0` hands the rasterizer's view to the
  backend as with `rt_fsr`, without needing the upscaler.

### Fullscreen on a Mac (`-fullscreen`, `-exclusive`)

`-fullscreen` is a window without a title bar that covers its display, above
the menu bar and the Dock, which are hidden.  The display stays what it is:
the desktop's mode and refresh rate, the image stretched to it.

`-exclusive` makes the display the game's alone.  The
display is captured (`CGDisplayCapture`: nothing else is drawn on it, and no
other application is told what happens to it) and put into the mode that has
exactly the game's size in pixels (`-width`, `-height`), a point a pixel, at
the highest refresh rate that mode comes with; `-refresh <Hz>` takes the rate
nearest to that instead.  The image is then the display's own picture, pixel
for pixel, and a display that refreshes faster at a lower resolution does so,
which is what frame generation lives on.  A display without a mode of that
size keeps its own, and the image is stretched to it as in `-fullscreen`; the
console says which of the two happened (`Video: the display runs in its
1920x1080 mode at 120 Hz while it is the game's`).  The built-in display of
the MacBook Pro has 16:10 modes only (1920x1200, 2560x1600, 3024x1890 among
them, all at 120 Hz), a television 16:9 ones.  Only the game's
display is captured: the others stay as they are and can be used.  The
Windows builds take `-exclusive` for `-fullscreen`.

The display goes back to the desktop when the game ends, before an error is
shown, and while another application is in front (Command-Tab): the game then
waits as a minimized one does, and takes the display again when it is in
front again.  Going back is the mode and the place of every display among the
others.  The system lays the displays out anew for the game's mode, and
setting the desktop's mode again does not undo that as long as the game
lives: a display arranged above the built-in one lay beside it from then on,
until the game ended.  So the mode and the origins the displays had go back
in one configuration (`CGConfigureDisplayOrigin`).  The windows of the other
applications are where they were afterwards.

What the display's own mode is worth, on a television
(3840x2160 at 60 Hz as a desktop, 120 Hz in its 1920x1080 mode): `timedemo
demo1`, 1920x1080, ray tracing with `rt_nr 1` at `rt_nr_scale 0.5` and `rt_fg 3`,
`-fgprobe`, two runs of each in turns, 2026-11-12:

|                                        | frames a second | images on the screen a second |
|----------------------------------------|-----------------|-------------------------------|
| `-fullscreen` (the desktop's 60 Hz)    | 34.2 / 33.8     | 34.2 / 33.7                   |
| `-exclusive` (1920x1080 at 120 Hz)     | 35.6 / 35.3     | 101.2 / 102.8                 |

At 60 Hz a frame every 1.7 refresh periods leaves no room for a generated
one, and frame generation stays idle; at 120 Hz every frame is shown as three
images.  (Measured again on 2026-11-13, when every frame of a timed demo went
through the network and the tracer ran with `rt_falloff 1`: `-fullscreen`
28.1 / 27.9 frames and 48.8 / 46.5 images a second, `-exclusive` 27.8 / 28.0
and 110.5 / 109.2.  A frame every 2.1 refresh periods of 60 Hz has room for
one generated frame.)  On the built-in display `-exclusive -width 1920
-height 1200` runs the panel in its 1920x1200 mode at 120 Hz (path tracing,
`timedemo demo1`: 90.2 frames a second).

Three things about the fullscreen window were wrong in the first build of
the port, all of one root: a window without a title bar is not an ordinary
window to AppKit.

* The mouse did nothing in fullscreen.  AppKit does not make such a window
  the key window (`canBecomeKeyWindow` is NO for it), and the game takes the
  pointer only while its window is the key window.  The window is now of a
  class that says YES.
* A fatal error looked like a hang.  The fullscreen window lay above the
  alert of `Sys_Error` (window level 25 over level 8), so the game stood on
  its last image and waited for a click on an alert nobody could see.  The
  window now leaves the screen before the alert is shown, an exclusive display
  goes back to the desktop, and the message goes into the console log too.
* The window stayed above every other application after Command-Tab, and
  Command-Q did nothing in fullscreen (`performClose:` is not for a window
  without a close button).  The window now comes down to the level of
  ordinary windows while another application is in front, and Command-Q is
  the game's own action.

The error that brought the second one to light: `timedemo demo1` entered in
the console while the demo loop runs ended, like every demo of the loop
itself, in `Sys_Error: R_RenderView: called without enough stack`.  When a
demo of the loop ends, `CL_ParseServerMessage` -> `Host_EndGame` ->
`CL_NextDemo` draws the loading plaque, the 3D view with it, and
`R_RenderView` refuses to run more than 10000 bytes away from where `R_Init`
stood on the stack.  With whole program optimization clang inlines
`CL_ParseServerInfo` into `CL_ParseServerMessage`, and its two tables of
precache names (2048 names of 64 bytes each, a quarter of a megabyte with the
raised limits) became locals of the function that handles every message: a
frame of 262208 bytes.  The tables are static now (the frame is 368 bytes),
and on a Mac the check allows half of the 16 MB the executable is linked
with (`RTQUAKE_STACK_SIZE`, `r_main.c`) instead of 10000 bytes, so that the
next inlining decision of the compiler is not a fatal error.  A timedemo
started from the command line never took that path: it stops the demo loop.

At its exit the game asks the daemon it started to end and waits two seconds
for that; a daemon that has not gone by then is killed.  (It waited without a
limit before, its window still up.)

### The Metal backend

The scene representation, the uploads and the passes are those of the
Direct3D backend; what follows is where Metal made it different.

* **The tracer** is one compute kernel (`pathtrace.metal`), the counterpart of
  the Direct3D backend's compute variant: every ray is an
  `intersection_query` against the instance acceleration structure.  A mesh
  is a primitive acceleration structure with an opaque geometry, which the
  hardware accepts by itself, and one for the alpha tested triangles, at
  whose hits the query stops and the kernel reads the texture; the sky and
  liquid triangles are a structure of their own behind a mask bit, static
  structures are compacted, the particle mesh is rebuilt every frame into one
  of two structures, the instance structure is rebuilt every frame (user ids
  carry the instance record and the "special" bit).  The file is
  `rt_common.hlsli` and `pathtrace.hlsl` in the Metal Shading Language, their
  functions members of a structure that holds the frame constants and the
  scene.
* **The scene is bindless**: an argument buffer holds the addresses of the
  scene's buffers, the acceleration structure and the sky's textures, and a
  table the handles of the material textures (Metal 3 writes both as plain
  64-bit values).  What a kernel reaches that way is named to Metal once per
  pass (`useResources`).
* **Uploads** go through a ring of shared memory per frame slot.  The scene's
  buffers are private and are written by blit commands on the GPU's
  timeline, so a frame in flight never sees a later frame's data; what only
  the frame's own kernels read is read from the ring where it lies: the
  constants, the palettes, the instance records, the motion table, and the
  8-bit 2D layer and the rasterizer's view, which the composite reads as
  bytes (no texture upload a frame).
* **Commands**: a frame is three command buffers of one queue (uploads, builds
  and the trace; the denoiser; the composite), committed as they are complete,
  so the GPU traces while the engine draws the 2D layer.  The copy into a
  drawable is the frame's own with vertical sync, the presenter's with frame
  generation and the display thread's otherwise (see "Frames that do not wait
  for the display").  The GPU times of `rt_showstats` are each buffer's
  `GPUEndTime - GPUStartTime`.
* **The composite** is two kernels: `composite` (the view, or a picture of it,
  under the 2D layer, with the warp and the palette shift) and `view_picture`
  (the 3D view alone as it is displayed, at any size: what the network is
  given and what frame generation keeps of a frame).  A frame without a 3D
  view of the backend's takes the palette the engine has shifted itself.

On the `start` map of mg3 in a 1280x720 window (viewport 1280x672, `rt_bounces 8`)
the path tracer takes 4.1 ms of GPU time a frame and the denoiser 1.3 ms.

### The rasterizer of the Metal backend (`rt_mode 3`)

`rt_mode 0` is Quake's software rasterizer: the CPU draws the view, and the
Metal backend only shows it (and sends it through the network and frame
generation when those are on).  `rt_mode 3` is rasterization on the GPU: the
backend draws the scene itself, with a render pipeline instead of rays, and
lights it the way the software renderer does.  Nothing is traced, no
acceleration structure is built, and the denoiser has nothing to do.

```
./rtquake-mac -game mg3 +rt_mode 3 +map start
```

What is drawn is not a color.  The triangles are the tracer's, in the same
arenas; a draw call names an instance record and a range of arena triangles,
and the vertex function fetches its vertex from the arena by the vertex's
number, so there is no vertex or index buffer.  The fragment function writes
which triangle of which instance the pixel shows (the pixel's "visibility",
two words a pixel); the ranges of the textures that have holes have one of
their own, with the alpha test, and pipelines of their own (a discard in a
pipeline keeps the GPU's hidden surface removal from all of its triangles).
Depth is reversed, with the far plane infinitely far.  A kernel
(`raster_shade` in `pathtrace.metal`) then does for every pixel what the
tracer does with the hit of its primary ray: where on the triangle the pixel
lies is worked out from the pixel's own ray (the GPU's interpolation is
coarser than a texel on a wall that fills the screen), and the material, the
normal and the position come from the tracer's functions.  It writes the
tracer's G-buffer, so the composite, neural rendering, frame generation and
the upscaler work on a drawn view as they do on a traced one.

The light:

* world surfaces and brush models have the map's lightmaps, with their light
  styles and with the colors of a `.lit` file (looked up where the surface
  lies in its model, so a door that has moved keeps its light);
* an entity without lightmaps (alias models, the weapon, the boxes of
  ammunition and health) has what the software renderer gives it:
  `R_LightPoint` under its origin, a little at least for the weapon, limited
  as `R_DrawEntitiesOnList` limits it, all of it on every side and as much
  again on the side that faces the light;
* dynamic lights are added for every pixel, without shadows, as the software
  renderer adds them to its lightmaps;
* liquids are opaque, unlit and turbulent as in `D_DrawTurbulent8Span`; lava
  and teleporters emit as their materials say; the sky is the tracer's
  (skybox, or the two scrolling layers);
* fullbright texels emit, as in the tracer.

Sprites and particles are drawn after everything else, against its depth,
into three images of their own with blending that adds up what the tracer's
`apply_translucent` adds up along its ray (emission and coverage, the lit
part, and the product of what the layers let through).  An explosion looks
the same in both.  What is not emissive of them is lit by the surface behind
it.

The static entities (the flames of the torches) are part of a drawn frame.
The software renderer comes across them while it walks the world
(`R_StoreEfrags`), which no tracer does.  For the rasterizer the leaves that
`R_MarkLeaves` found visible are asked for theirs (`RT_SceneBuildFrame`).
Since 2026-11-16 the tracers have them too, all of the map's (reflections and
indirect paths see what is out of view): a flame's skin (`progs/flame.mdl`,
`flame2.mdl`, MG3's `flame3.mdl`) casts no shadow (`RT_MF_NOSHADOW`: a flame around the light of
its torch would shadow that light; the GPU tracers put such triangles in their
special structures, which shadow rays skip) and its fire texels (palette
96-111) are emissive; the fire lights (`light_torch_small_walltorch`,
`light_flame_large_yellow`, `light_flame_small_yellow`) are warm (1, 0.55,
0.2) where the map gives no `_color`, and 2 units large.  In `timedemo demo1`
(Windows, Vulkan path tracing, 1280x720) that is 44 instances more (27 -> 71)
and 0.3 ms more of about 5 ms of tracing, 4 % of the frame rate; without the
36 flames farther than 800 units from the eye it would be half of that.

`flame.mdl`, `flame2.mdl` and MG3's `flame3.mdl` get an interpolated geometry
pose every rendered frame, including the transition from the last pose to
the first. Each static flame keeps its own phase and reusable dynamic mesh.
Animated fire skins follow their model intervals as well.

In path tracing, a map fire light within 32 units of a flame instance is
replaced by a two-sided mesh emitter. Each lighting sample selects a triangle
and a point on its current animated surface. Radiance comes from that point's
emissive texture; the estimator includes world-space area, both geometric
cosines, inverse-square distance and the sampling PDF. This is surface
emission, not a volumetric combustion simulation. Existing light lists and
map light styles remain in use. RT retains the original map light, and an
unmatched fire light falls back to it. The default fire material emission is
32; `rt/materials.txt` can override it (for example `flame2.mdl:* emissive 16`).
The visible flame and its sampled emission use the same material.  All this is
`rt_flame 0` now: by default the GPU views draw the fire as a volume of light
("Fire as a volume of light" below).  On Windows `rt_flame 0` is not cheap: every
static flame's mesh is made again every frame, and the Direct3D 12 and Vulkan
backends build an acceleration structure for each of them (the Metal backend
refits its own); with the 44 flames of `timedemo demo1` that is 2.9 ms a frame
of Vulkan path tracing and 3.4 ms of Direct3D 12's (the table below).  On the
GPU the light of such a fire is evaluated by a function of its own,
`eval_flame_light`: see "Fire as a volume of light on Windows".

Checked against the tracer: with the tracer's sub-pixel jitter off
(`rt_softshadows 0`) the debug views of the albedo and of the normals
(`rt_debug 1`, `2`) of a drawn frame and of a traced one are the same image,
pixel for pixel, in a 1280x672 view of the start map (no pixel differs by
more than 8 of 255), and the depth (`rt_debug 6`) differs in 0.07 % of the
pixels, along edges.

What it costs, `timedemo demo1`, 2026-11-13 (the earlier numbers and what
was wrong about them: "Frames that do not wait for the display"):

* by itself: 4025 to 4202 frames a second at 1920x1080 (a window, the
  fullscreen window, the exclusive display), 5968 to 6505 in a 1280x720
  window, 1050 at 3840x2160.  A frame of 1920x1032 takes the GPU 0.2 ms;
* `-exclusive` 1920x1080 at 120 Hz with `rt_nr 1`, `rt_nr_scale 0.5` and
  `rt_fg 3`, two runs of each in turns:

|                         | frames a second | images on the screen a second |
|-------------------------|-----------------|-------------------------------|
| `rt_mode 3`             | 46.2 / 46.7     | 95.7 / 93.9                   |
| `rt_mode 2`, ray tracing | 27.8 / 28.0    | 110.5 / 109.2                 |

  The display shows about as many images either way; with the rasterizer
  more of them are rendered (one generated frame between two instead of
  three).  The tracer's numbers are with `rt_falloff 1`:
  ray tracing by itself reads 171 frames a second in a 1280x720 window
  with it and 256 without.

What it does not do: shadows of anything that moves (there are the
lightmaps' and no others), reflections and see-through liquids, anti-aliasing
(`rt_fsr 1`, MetalFX's temporal scaler, is one), texture mip maps (the
tracers have none either).  `rt_debug` 1, 2, 4, 6 and 7 show what they show
in the tracer, 5 the light the rasterizer gives the pixel.

### Fire as a volume of light (`rt_flame`, 2026-11-16)

Quake's flames (`flame.mdl`, `flame2.mdl`, MG3's `flame3.mdl`) are a few dozen
triangles with a palette texture; lit as emitters they looked like white
crystals.  With `rt_flame` above 0 (900 by default) the views of the GPU
backends (`rt_mode 2` and `3`: Metal, and since 2026-11-16 Direct3D 12 and Vulkan)
draw the fire as a volume that gives off light (`rt/rt_flame.c`, the end of
`mtl/shaders/pathtrace.metal`, `dxr/shaders/flame.hlsl`):

* the shape: a closed surface of `rt_flame` triangles (300, 900 or 2000 in the
  Video menu, Light: "Flames"), round below and ragged above, whose tongues
  run up it while it sways, leans and breathes (sums of sines that do not
  repeat; eight shapes move every frame, each with a phase of its own, and
  every flame is one of them, turned and sized where Quake's model had its
  fire).  Two or three smaller tongues lick up around a flame, each rising and
  falling in its own time;
* the light: what a ray gets from the volume is the integral of its emission
  over the stretch inside, by the height in the flame (orange yellow at the
  base, brightest a third of the way up, then orange, red at the tips) and by
  the distance from its axis (the core is the hottest), so the edges, where a
  ray crosses little fire, are dim and let through what lies behind.  The
  surface is drawn after the view is shaded, into an image of its own, with
  blending that adds up: every face adds the integral from a point of
  reference to where the ray crosses it, positive where the ray leaves the
  volume and negative where it enters, so the sum is the integral inside
  whatever order the faces come in.  A crossing behind the opaque surface
  counts as one on it, and the point of reference lies there too, so a flame
  behind a wall adds exactly nothing.  The emission is a polynomial along a
  ray and its integral exact.  A noise that rises through the world, sampled
  along the stretch (its nearest entry and farthest exit are kept in a second
  image), makes the light uneven inside the fire (`flame_resolve`);
* the heat haze (`rt_flame_haze`, "Heat haze"): what is seen through a flame
  is shifted by a wave that runs up it, the more the thicker the fire (up to
  2.5 pixels of a 1080 line view);
* the light inside: the map's light of the torch sits in the middle of the
  volume, follows its sway, flickers with it (by up to 15 %) and has its size
  (soft shadows).  In path tracing it stays that light: the mesh emitter of
  Quake's models (above) needs their emissive texture;
* what a model has besides its fire, the handle of a wall torch and its
  charred head, stays as it is: a triangle is fire when a quarter of its skin
  is fullbright (`RT_FlameFireTri`; the handle has no fullbright texel, the
  fire a third or more).

The volumes are not in the acceleration structures: no ray meets them (they
are not reflected and cast no shadow), and they need no structure built every
frame.  `rt_flame_bright` ("Flame brightness") scales their light.  The
software rasterizer and the CPU tracer keep Quake's models; `rt_flame 0` brings
them back in the GPU views.

`timedemo demo1` (the torches of `e1m3`), 1280x720, two runs, frames a second:

| renderer                        | Quake's model | 300 triangles | 900 triangles | 2000 triangles |
|---------------------------------|---------------|---------------|---------------|----------------|
| Metal rasterizer (`rt_mode 3`)  | 4160 / 4100   | 3552 / 3594   | 3178 / 3185   | 2612 / 2731    |
| Metal ray tracing (`rt_mode 2`) | 176 / 171     | 188 / 180     | 184 / 180     | 180 / 179      |

The rasterizer pays 0.04, 0.07 and 0.13 ms a frame for them; the tracer gets
faster, as Quake's flames were dynamic meshes whose structures were built
again every frame.  The three counts differ at the edges of the tongues: with
300 triangles they are polygons when the fire is close.

#### Fire as a volume of light on Windows (2026-11-16)

The Direct3D 12 and Vulkan backends draw the volumes with one HLSL port of the
Metal shaders, `dxr/shaders/flame.hlsl` (DXIL and SPIR-V): `flame_vs` and
`flame_ps` into two half float images of the render size, with the blending of
the Metal pipeline (the sums add up; the stretch through fire: the minimum in
red, the maximum in alpha), and `flame_resolve` into tmp0, which is copied over
the emissive image (a lean frame's lit color).  `record_flames` runs after the
view is shaded and denoised, before the upscaler, the network and frame
generation read it.  Where it differs from the Metal backend:

* the opaque surface of a pixel is the G-buffer's view depth (`normalDepth.w`)
  in both views; the rasterizer's lean frame, which writes the lit color alone,
  writes that depth too when it has flames (`misc3.z` bit 4).  The Metal
  rasterizer reads its depth buffer instead;
* a draw takes eight root constants (32 bytes of push constants in Vulkan): the
  instance, its first triangle, the strength and the bounding sphere; the root
  signature and the pipeline layout have room for eight now (the other passes
  use four).  The resolve gets the heap slots of the two images that way;
* the meshes of the volumes get no acceleration structure, so the scene's
  leaves them out (`upload_scene`), and the rasterizer does not draw them as
  surfaces.  `rt_gpu_flames` is set by the backend that made the pipelines and
  cleared when it shuts down.

The light of `rt_flame 0`'s fires in path tracing (the mesh emitter,
`GLIGHT_FLAME`) is not a branch of `eval_light` on the GPU: it is
`eval_flame_light`, called only where path tracing picks its lights.  As a branch
of `eval_light` it went into the loop of the
deterministic lighting as well, where `direct_lighting` keeps eight lights in
registers, and the Direct3D 12 driver's tracer got slower whether or not a scene
had such a light: `timedemo demo1` 114 -> 76 frames a second in path tracing
and 112 -> 49 in ray tracing (`rt_pathtrace 0`; that with the compute variant,
`rt_dxr_inline 1`), the volumes on (Vulkan: 127 -> 120).  With `eval_light` as it was and the new function both run as fast as
before.  The math is the Metal shader's; the point is found in the mesh's space and moved into
the world with the two edges that give the normal and the area.

`timedemo demo1`, 1280x720, Radeon 8060S (Ryzen AI MAX+ 395), two runs, frames
a second; "before" is the build before this change, with Quake's
models:

| renderer (Windows)       | before           | Quake's model | 300 triangles | 900 triangles | 2000 triangles |
|--------------------------|------------------|---------------|---------------|---------------|----------------|
| Vulkan path tracing      | 126.4 / 124.5    | 92.4 / 91.3   | 122.0 / 121.6 | 121.5 / 121.6 | 120.9 / 120.9  |
| Direct3D 12 path tracing | 114.2 / 114.2    | 82.5 / 82.2   |               | 112.7 / 112.9 |                |
| Vulkan rasterizer        | 1752 / 1722      | 1573 / 1547   | 1391 / 1462   | 1445 / 1403   | 1368 / 1449    |
| Direct3D 12 rasterizer   | 1999 / 2023      | 1972 / 1902   |               | 1663 / 1636   |                |

With the volumes the frame costs 0.26 ms more in Vulkan path tracing, 0.11 ms in
Direct3D 12's, 0.13 ms and 0.11 ms in the rasterizers: the pass itself (0.1 to
0.2 ms of the GPU, timed with `-rtlog`), the shapes the CPU makes every frame,
and the fire lights uploaded again every frame.  In ray tracing without path
tracing (`rt_pathtrace 0`) a torch's light lights the wall right behind it into
a white blot that hides the flame; that blot was there before (the builds before
the Mac's torches draw it too).  Pictures checked in path tracing, ray tracing
and the rasterizer of both backends, with the volumes and with Quake's models, close up (`setpos` in
`e1m3`) and in the timed demo, through the upscaler (`rt_fsr`) and with frame
generation; the Vulkan validation layer (`-vkdebug`) has nothing to say.

### Frames that do not wait for the display

Until 2026-11-13 a timed demo of the rasterizer read about 300 frames a
second whatever the size of the image: 298 to 328 in a 1920x1080 window, 226
to 232 in the fullscreen window, 322 to 325 on the exclusive display, 330 at
3840x2160, while the GPU needed a fraction of a millisecond for a frame.  A
sampling profile of the main thread had 73 % of it in `-[CAMetalLayer
nextDrawable]`.  Core Animation hands a layer's drawables out no faster than
the window server gives them back, about 300 a second here in any of the
three kinds of window (and one a refresh period for a window that is not in
front), and a frame that asks for its drawable itself waits for it.

Without vertical sync and without frame generation no frame waits now
(`DisplayFeed` in `mtl_backend.mm`).  A frame is rendered whole into one of
three window sized images and handed over as the newest one.  A thread of its
own asks the layer for a drawable, takes the newest image there is, or the
next to come, waits until the GPU has finished that frame, copies the image
in a command queue of its own and presents it.  A newer frame takes the place
of one that has not been shown: the display shows the newest image it was
given, so the frames that are passed over would not have been seen.  Three
images are enough, because the one the next frame draws is neither the one
that waits to be shown nor the one being copied.  The last frame before the
game stops rendering (a level that loads, a question on the screen) is always
shown: with a pause of 0.4 s behind frames 400, 700 and 900 of a demo, the
frame shown last was that one each time.  The copy has a queue of its own
because it can be held up as well (for a window behind another one: until the
next refresh), and in the frames' queue everything behind it waited with it:
single runs of 130 to 470 frames a second among the others.  With `vid_vsync
1` and with frame generation a frame waits for the display as before; that is
what they are for.

A timed demo prints how many of its frames the display took when that is far
fewer than it rendered ("969 frames 0.2 seconds 4085.7 fps", "16 of them
shown 67.5 a second (the display took no more)"), and the backend says at
shutdown how many frames a newer one replaced.  A game that is played renders
`host_maxfps` frames a second at most (250; until 2026-11-14 72, as the
original did, see "Game logic and rendering on their own clocks"); the
numbers here are a timed demo's.

With that wait gone, what else a frame of the rasterizer cost came out, in
this order:

* the console.  It covers the screen while a demo loads and leaves at
  `scr_conspeed`, 300 lines a second however many the screen has: 3.6 seconds
  at 1080 lines, and the engine draws it over every frame meanwhile, on the
  CPU.  A timed demo of the rasterizer was over before the console was, with
  78 % of the main thread in `Con_DrawConsole`.  In a timed demo the console
  leaves at once now (`SCR_SetUpToDrawConsole`, in every build);
* the composite read the view's images four times a pixel, for a bilinear
  filter that has nothing to filter when the view is neither scaled nor
  warped.  It reads them once then (`View::display`), which every traced
  frame gains from as well;
* the G-buffer.  A drawn frame wrote six images, 60 bytes a pixel, for the
  network, the generated frames and the upscaler to work on, and the
  composite read three or four of them.  With none of those three on, the
  shading kernel puts the picture together as the composite would and writes
  that alone (`GVIEW_LIT`: 8 bytes a pixel), and a frame without sprites and
  particles has no layer images in its render pass.  It is the same picture:
  the start map differs in no pixel by more than 8 of 255 from the frame of
  the build before, with the map's fog and without, with `rt_debug 1`, and at
  `rt_dxr_scale 0.5`; frames of the demos differ by what their particles do
  from run to run;
* `setjmp`, which saves the signal mask on macOS: two system calls a frame, a
  sixth of the main thread at 4500 frames a second.  `Host_Frame` uses
  `_setjmp` there.

`timedemo demo1` of `rt_mode 3`, three runs each, 2026-11-13 ("before": the
build before this change):

|                         | before     | after        |
|-------------------------|------------|--------------|
| 1920x1080 window        | 298 to 328 | 4025 to 4093 |
| 1920x1080 `-fullscreen` | 226 to 232 | 4070 to 4124 |
| 1920x1080 `-exclusive`  | 322 to 325 | 4169 to 4202 |
| 1280x720 window         | 259 to 276 | 5968 to 6505 |
| 3840x2160 `-exclusive`  | 330        | 1050 to 1052 |

The software rasterizer (`rt_mode 0`) reads 577 to 582 at 1920x1080 and 1108
to 1113 in a 1280x720 window (340 to 347 before), ray tracing 171 in a
1280x720 window (163 before).  In a row of timed demos the rasterizer settles
at 4570 at 1920x1080, which is the GPU's 0.2 ms a frame.  What is left of the
main thread's time there is a sixth for filling the view's part of the 8-bit
buffer and uploading that buffer every frame, whether the engine drew
anything over the view or not.

A daemon the game starts for `rt_nr` takes about a second to load, and with
the wait gone a whole demo fits into that second.  A timed demo now waits for
the daemon the game has just started (once, twenty seconds at most), so every
frame goes through the network.

### The upscaler: MetalFX (`rt_fsr`)

`rt_fsr 1` is MetalFX's temporal scaler on a Mac: the lit image at render
resolution, a depth buffer and motion vectors in, the image at viewport
resolution out, in place of the composite's bilinear filter (`upscale_prep`
and `motion_vectors` in `prep.metal` make the inputs).  The motion vectors
carry the camera's motion and, unlike `fsr_prep.hlsl`, the rigid motion of
every entity (the motion table of frame generation); the view is not
jittered.  With `rt_mode 0` the rasterizer's view goes through it as an
anti-aliasing pass.

### Frame generation on a Mac (`rt_fg`)

The pictures are the Direct3D backend's ("Frame generation" above;
`fg.metal` is `fg.hlsl`): a frame keeps its picture and its geometry, and a
generated picture is put together from the two frames' and composited under
the 2D layer.  The presentation is this backend's own.

All images of a frame are finished at the end of the frame's work on the GPU.
They are handed to a presenter thread, which copies each into a drawable of
the layer and presents it with `presentDrawable:afterMinimumDuration:`: "after
the image before it was on the screen for at least" its share of the frame
time.  Core Animation does the timing, to the display's refresh, as the swap
chain's sync interval does on Windows.  The layer has three drawables; the
thread waits for one where the game's thread would otherwise have to, and the
renderer goes on with the next frame.  A frame waits until the images of the
frame before it are handed over, so at most one frame's images wait, and the
finished images alternate between two sets of textures, so a frame never
writes what the thread still copies.

The copies have a command queue of their own.  In the frame's queue the copy
of an image that had to wait for its drawable stands behind the next frame's
trace and comes on the screen when that is done, which shows as soon as the
tracer keeps the GPU busy: with path tracing at 2560x1440 (53 frames a second,
a trace takes most of two refresh periods) `rt_fg 3` showed 74 and 83 images
a second from one queue, generated frames 1.26 and 1.28 refresh periods
apart, and 99 and 96 from two, 1.01 and 1.02 periods apart (two runs each,
taken in turns; a copy is done 0.9 ms after its commit while the trace runs,
0.8 ms of that on the GPU).  With the network in the frame the game's own
queue is empty most of the time and the two are the same (29.3 to 29.7
frames a second rendered either way).  The GPU works on the two queues side
by side.  Between two queues nothing is in order by itself, so the thread
waits: for the frame's last command buffer before it copies an image, and for
the copy before the image counts as handed over.

The display here refreshes 120 times a second, so there is room for a
generated frame as soon as the renderer is slower than 60 frames a second,
and `rt_fg 3` shows four images a frame at 30: a new image every refresh.
`-fgprobe` asks Core Animation when every drawable came on the screen and
prints at shutdown how long the images stayed, how long the presenter waited
for the GPU, for its copies and for drawables, and how long the frames waited
for it (`-rtlog`: each image).  `rt_fg_probe 1` starts the same probe while
the game runs (the Diagnostics page of the Video menu), `rt_fg_probe 0` prints
what it has seen:

```
+rt_mode 2 +rt_pathtrace 1 +rt_nr 1 +rt_fg 3 -fgprobe, timedemo demo1, 1280x720 window
969 frames  33.4 seconds  29.0 fps
3719 images shown 111.3 a second (frame generation)
Metal: frame generation: 919 frames with 2753 generated frames before them, 7 frames without one
Metal: present probe: 3723 images handed over, 3721 came on the screen in 33.5 s (111.2 a second), 2 never did
Metal: present probe: an image stayed 1 refresh period 3441 times, 2: 271, 3: 3, 4: 3, 5: 1, 6: 1, longer: 0, less than half: 0
Metal: present probe: a generated frame stayed 1.00 periods on average (2749), a frame after generated ones 1.29 (917)
```

Every generated frame is on the screen for one refresh period; the frame
itself stays a period or two, because the renderer's 34 ms are a little more
than four periods.  At `rt_nr_scale 0.5` (58.5 frames a second, one generated
frame each) 113.9 images a second are shown, the generated ones 1.01 periods
and the frames 1.09.

How many images a frame is shown as follows the frame time, as on Windows, and
two things had to be kept out of that time here.

What a frame waits for the display is not the renderer's time.  A frame
whose images have no room in the frame time waits for the display to take
those of the frame before it; a frame time that counted the wait would stay
what the display made of it, and a renderer that has become faster would
keep its three generated frames at 30 frames a second for good.  So the
backend measures how long the presenter stood waiting for a drawable while
the frame waited for the presenter, and takes that off.  What a frame waits
for the GPU to finish the frame before it stays in: that is the renderer's
pace (with path tracing at 2560x1440 a frame waits 19 ms on average for the
images before it and 0.2 ms of that for the display).

And a display does not always take the images at its full rate (the panel
is free to run slower, and runs slower when the system decides so).  The
images of a frame then wait for their drawables and the next frame for them,
which would make frame generation cost rendered frames.  When six frames in
a row have waited for the display for more than 15 % of a frame time that
had room for their images, a frame gets one generated frame less (none in
the end).  Two seconds later it gets one more again; an attempt that fails
at once is repeated after 4, then 8, then 16 seconds.  Tried by keeping
every image two periods on the screen from the 10th to the 22nd second of
`demo1` (path tracing with `rt_nr 1` and `rt_fg 3`): the frames went from three
generated frames to one within seven frames, the attempts at two after 2 and
after 4 seconds failed within ten frames, the one after 8 seconds found the
display back, and two seconds later the frames had three again; 29.7 frames
a second were rendered instead of 30.6.  The shutdown line says how often
frames got fewer.

`rt_fg_dlss 1` takes the generated pictures from a frame generation network
of the neural rendering provider instead, where its daemon has one: the
frame's picture goes to the daemon, the pictures between it and the previous
one come back, and the composite puts them under the 2D layer like the
game's own.  Such a network works from the two pictures alone, without the
geometry and the cameras, so it also follows what the game's generator
blends (particles, sprites, animation, light); it costs the round trip and
its own time on the GPU.

### Measured on a MacBook Pro (M5 Max)

`timedemo demo1` of mg3 (969 frames), in a 1280x720 window (viewport
1280x672) where nothing else is said, on mains, 2026-11-12, one run each:

| renderer                                                        | frames a second | images shown a second |
|-----------------------------------------------------------------|-----------------|-----------------------|
| software rasterizer (`rt_mode 0`)                               | 443.7           |                       |
| CPU ray tracing (`rt_mode 1`, 640x336, 18 threads)              | 63.5            |                       |
| CPU path tracing                                                | 46.8            |                       |
| Metal ray tracing (`rt_mode 2`)                                 | 223.6           |                       |
| Metal path tracing                                              | 207.9           |                       |
| ... `rt_dxr_scale 0.67` (856x450), without / with MetalFX       | 347.2 / 317.7   |                       |
| ... `rt_dxr_scale 0.5` (640x336), without / with MetalFX        | 446.3 / 420.9   |                       |
| software rasterizer through MetalFX (`rt_fsr 1`)                | 345.6           |                       |
| path tracing in a 2560x1440 window                              | 52.7            |                       |
| ... `rt_fg 3`                                                   | 50.0            | 96.1                  |
| path tracing, `-fullscreen` (3024x1900)                         | 32.5            |                       |
| ... `rt_fg 3`                                                   | 27.4            | 93.3                  |

The bounces and the CPU tracer's scale are `rt_bounces 8` and
`rt_scale 0.5`.  With frame generation the first number
is what the renderer makes and the second what the display shows.

How far to trust them.  Between two series the rows
repeat to within three percent, those that are over in two or three seconds
(above 300 frames a second) to within ten.  On battery the machine was as
fast (path tracing 199 to 205).

In a fullscreen window the display takes the images of frame generation a
little slower than in a window: in the 3024x1900 run the frames got fewer
generated frames for some seconds at four moments of the demo.

A window that something covers is shown at the display's rate at most, also
with `vid_vsync 0`.  During one series every renderer that is faster than
the display read exactly 120.0 frames a second and the others a few percent
less than before (most likely the screen saver had come on over the window).
Those numbers are not used here.

The way from an event to the game was checked without hands: `-inputtest`
posts key and mouse events to the game's own event queue once a map runs and
logs what arrived (the console key opens and closes the console, a typed
`echo` command is executed, mouse movement of 40 by -10 counts turns the
view by the 4.40 and 1.10 degrees that `sensitivity`, `m_yaw` and `m_pitch`
say, a button goes down and up).  That test stands in for the game's own
decision to take the pointer, which is why it passed in fullscreen while the
mouse did nothing there; it now also says whether the game's window is the
key window.

The whole way was also checked with events of the HID system
(`CGEventPost` at the HID tap, what a real mouse produces) sent to a game
that records a demo of a map; the demo holds the view angles.  40 movements
of 10 counts turn the view by 44.1 degrees in a window, in `-fullscreen` and
in `-exclusive` (44.0 by `sensitivity 5` and `m_yaw`), and a click arrives as
MOUSE1.  The build before the fix: the same in a window, no turn and no
button in `-fullscreen`.  Command-Tab and Command-Q were sent the same way.

Not tested: a keyboard and a mouse in somebody's hands (every run was a demo
or a script), network play (the UDP driver initializes, nothing was
connected) and `-rtprep`.

### Changes to the shared code on a Mac (2026-11-16)

What the work on the Windows builds from 2026-11-13 to 2026-11-16 brought to
the macOS build, and what was different on a Mac:

* **The game logic and the frames on their own clocks** (`host_maxfps`, see
  "Game logic and rendering on their own clocks").  The main loop sleeps until
  the next frame is due, and it did so with `usleep`.  macOS gives `usleep`,
  `nanosleep` and `mach_wait_until` a leeway that grows with the time asked
  for: on this machine every such sleep lasted half as long again (1 ms:
  1.5 ms, 3.5 ms: 5.3 ms; `NSActivityLatencyCritical`, which the game has, and
  the user interactive QoS make no difference), so `host_maxfps 250` rendered
  234 frames a second and `host_maxfps 120` 105, with 53 ticks of the game
  logic instead of 60, and unevenly.  `Sys_WaitFor` (`mac/sys_mac.m`) sleeps on
  a kqueue timer marked critical (`NOTE_CRITICAL`), which wakes 16 to 38
  microseconds after its time (the median; 80 at most in 1200 tries), and the
  loop spins through the last tenth of a millisecond: `host_maxfps` 250, 120
  and 144 now render exactly 250, 120 and 144 frames a second, with 63, 60 and
  72 ticks (the start map in `rt_mode 3`, `host_speeds 1`).  The mouse turns
  the view in every frame (`IN_Move` is called by `CL_AccumulateCmd` there):
  `-inputtest` turns it by the 4.40 and 1.10 degrees expected.
* **The parallel software rasterizer** (`d_soft.c`, `r_softthreads`; see
  `docs/software-renderer-performance.md`).  It runs on the worker pool of the
  CPU tracer, which has had its POSIX twin since the port.  Apple silicon has no
  AVX-512, and the depth spans needed no NEON kernel of their own: clang
  vectorizes the scalar one (`D_SoftZScalar`) by itself, 32 pixels an iteration
  with `addhn`.  `r_softavx512` is registered and does nothing here.  The
  queue was finished before every miss of the surface cache, which cut a
  frame's spans into about 16 small batches: 15 % of the main thread at
  1920x1080 went into those flushes, a third of it waking and waiting for the
  workers, most of the rest drawing batches too small to be shared out.  It is
  now finished only when the cache entry drawn again, or the memory `D_SCAlloc`
  takes for a new one, holds texels a queued job still reads (`D_SoftPending`,
  `D_SCAllocRange`): about two batches a frame, one for each time
  `R_ScanEdges` fills its spans.  That is shared code: on Windows (Ryzen AI
  MAX+ 395, 1280x720, `timedemo demo1`, `r_softthreads 1`) the software
  rasterizer went from 694-714 to 821-869 frames a second, and `r_softverify 1`
  passes there as well (1300 batches, 1219 of them parallel).  `r_softverify 1` now also takes a checksum of the
  texels every queued job reads and compares it when the job is drawn; demo1,
  demo2 and demo3 at 1920x1080, and demo3 with a small surface cache
  (`-surfcachesize 300`), pass with every batch equal to the serial drawers'.
  "Parallel spans" on the Software rasterizer page of the Video menu switches
  it.
* **"GPU wait"** (`rt_showstats`, `-rtlog`): the Metal backend reports the time
  the CPU waited for the GPU in `begin_frame` (for the frame before last) apart
  from the scene's, as the Direct3D 12 and Vulkan backends do since 2026-11-14.
  Path tracing in a 1280x720 window: "scene 0.1ms ... GPU wait 4.4ms", where
  the scene was 4.5 ms before.
* **The mesh table** is uploaded only when an entry changed (animation changes
  vertices, not where a mesh lies in the arenas), as in the other two
  backends since 2026-11-16.
* **Frame generation that has nothing to do says so**, as the Direct3D 12 and
  Vulkan backends do since 2026-11-13: after two seconds of frames too fast for
  a generated one between them the console has "frame generation: idle while
  frames come faster than 57 a second (249 now): a generated frame needs two
  refresh periods of this 120 Hz display between two frames", and `rt_info`
  and `rt_showstats` "on, idle: 250 frames a second rendered, it starts below
  57".  (Frames slow enough for generated ones that are held back because the
  display did not take the images in time, see "Frame generation on a Mac",
  are reported as that.)
* **`config.cfg`**: `rt_api` is registered here and left alone (`rt/rt_gpu.c`),
  so the line a Windows machine wrote stays; `rt_nr_ngx`, `rt_nr_amd` and
  `rt_nr_async` are registered by the shared code and have no effect here (they
  choose among the providers of the Windows builds).
* **The daemon** (`rt_nr`): a socket path longer than a Unix domain socket can
  have (103 characters; `NR_LAYER_SOCKET`) is now said once in the console.
  Before, the daemon refused it and ended, the game started it again at every
  look for it, and in a test with such a path 520 daemons were started in four
  minutes, each of them loading 300 MB of weights.  A daemon that ends by
  itself within 15 s of its start is started again after 4, 8, 16, 32, then
  every 64 s, and the console says when; one that served (or was killed)
  is started again at once, as before.  The
  Windows builds do the same since 2026-11-16 (`NR_ChildGone` in
  `rt/rt_nr.c`, the daemon's code both of their backends share): an
  `rtquake-nr.cmd` that ends at once was started four times in 44 s (again
  after 4, 8 and 16 s, the next after 32), where it had been started every two
  seconds.
* Not on a Mac: the Vulkan backend (`vk/`; Metal is this build's) is a Windows
  matter, and `cmake/macos.cmake` does not build it.

Measured 2026-11-16 on the M5 Max, `timedemo demo1` of mg3 in a window, the
build before these changes and this one taken in turns (the settings of every run
given on the command line and in a cfg: `rt_falloff 1`, `rt_bounces 8`,
`rt_scale 0.5`, `rt_softshadows 1`):

| renderer, `timedemo demo1` (1280x720 window where not said)   | before                    | this build                |
|-----------------------------------------------------------------|---------------------------|---------------------------|
| software rasterizer (`rt_mode 0`)                               | 1131.6 / 1136.4 / 1136.1  | 1698.8 / 1699.0 / 1698.0  |
| ... 1920x1080                                                   | 590.4 / 588.2 / 589.1     | 1032.4 / 1034.1 / 1030.6  |
| ... 2560x1440                                                   | 356.9 / 356.6             | 683.6 / 683.1             |
| CPU path tracing (`rt_mode 1`, 640x336)                         | 41.4 / 40.5 / 40.6        | 40.9 / 40.4 / 40.4        |
| Metal path tracing (`rt_mode 2`)                                | 222.8 / 239.0 / 238.2     | 234.0 / 231.7 / 231.3     |
| the GPU rasterizer (`rt_mode 3`)                                | 5046.9 / 4917.8 / 4907.7  | 4937.9 / 5115.1 / 4877.9  |
| in play, `host_maxfps 250` / `120` (the start map, `rt_mode 3`) | 234 / 105                 | 250 / 120                 |

What these changes did not touch reads what it read before: the path
tracer and the GPU rasterizer.  The CPU tracer's
single runs vary with what ran before them more than with the build (46 frames
a second for the first CPU run after GPU runs, then 43, then 40 as the machine
warms); the row above is three runs of each in turns.  Pictures of the start map
(`rt_softshadows 0`, `host_framerate 0.015`) of the two builds are the same in
`rt_mode` 1, 2 (ray and path tracing) and 3; in `rt_mode` 0 0.14 % of the
pixels differ, all of them in the sky: the client's clock is put between the
last two ticks now (`CL_LerpPoint`), and the classic sky scrolls with it.
Checked as well: `vid_restart` between 1280x720 and 960x540 windows in
`rt_mode` 3, 0 and 2 with `rt_nr 1`, frame generation with it (`rt_fg 3`:
29.5 frames a second rendered, 118 images shown), and a `config.cfg` written by
an older Windows build, which got two lines on the Mac (`r_softavx512`,
`r_softthreads`) and lost none.

### Changes to the shared code on a Mac (2026-11-17)

What the work on the Windows builds of 2026-11-16 and 17 brought to the
macOS build, as it works here:

* **The menus save their settings** in `config.cfg` when Options, Video
  Options or Customize Controls are left (`Host_WriteConfiguration`), and the
  variables of the Video menu's pages are archived (`fov`, the third person
  camera, the bob, the software rasterizer's, the diagnostics, `rt_nr`,
  `rt_log`, `rt_fg_probe`, `rt_fg_debug`, `rt_debug`).  Checked: `fov 101` and
  `chase_back 123`, then `menu_options` and `menu_main`, and `config.cfg` has
  both while the game still runs.
* **`con_debuglog` and `con_stdout`** are variables (the Video menu's "Console
  log file" and "Console to terminal"); `-condebug` and `-stdout` still switch
  them on for a run, after `config.cfg`.  `mac/sys_mac.m` takes `con_stdout`
  for its echo (`Sys_StdoutEcho`).  Checked: set by a cfg, the one writes
  `qconsole.log` and the other echoes the console without `-stdout`;
  `-condebug` still empties the log as the game starts.
* **The saved fog density** (`rt_fog_override`, Video menu, Effects; -1 keeps
  the map's): the Metal views take it (0.4: the view in fog; -1: the picture
  of the build before).
* **The 2D layer by rows**: what draws into `vid.buffer` marks its rows
  (`VID_MarkRows`, vid.h), and `fill_overlay` makes only the rows of the view
  drawn into since its last fill see-through again.  The Metal backend still
  uploads the whole buffer every update (measured below).
* **The CPU tracer's shadow rays** in ray tracing: a ray the world blocks is
  static at once (`shadow_ray`, rt_integrator.c).  `timedemo demo1`,
  `rt_mode 1`, `rt_pathtrace 0`, `rt_scale 0.5`: 50.1 -> 53.4 frames a second
  (the table below), the same pictures.
* **The denoiser keeps shadows** (`rt_denoise.c`, `denoise.metal`): the
  spatial filter gets the variance of the temporal mean, the moments' variance
  divided by the history's length, so shadow edges that have converged stay
  sharp.  `tests/denoise_shadow_test.c` passes here (`clang -O2 -fcommon -I.
  -Irt tests/denoise_shadow_test.c -lm`; the error at the shadow 0.166 ->
  0.016).  Pictures of Metal path tracing with the denoiser differ from the
  build before in 10 % of the pixels, by 22 steps of 255 at most; without the
  denoiser, and in ray tracing with `rt_softshadows 0` (no noise), they are
  the same.

What the Windows backends changed for their speed and the Metal backend now
does as well (pictures of the start map of mg3 and of `playdemo demo1` with
`host_framerate 0.015`, the build before and this one: the same, except as
said):

* **The denoiser's passes** (`denoise.metal`): the temporal pass also writes
  the a-trous input or, without the spatial filter, the result, and the last
  a-trous iteration writes the result into the view: `denoise_prep` and
  `denoise_out` are gone.  A tap's weight is one `exp` of the sum of the
  depth's and the luminance's exponents; the moments have two channels (RG32F,
  they had four).  68 pixels of a 1280x720 frame differ by a step (the
  rounding of the one `exp`).
* **No copies of the geometry**: a traced frame copied its normal and depth,
  object ids and world positions (which nothing read) into images of the
  previous frame's, 72 bytes a pixel; the images now change roles when the
  frame is kept (`traced_frame_kept`), as the histories do.  With these two
  changes path tracing without the spatial filter (`rt_denoise 0`) went 321 ->
  332 frames a second, with it 241.5 -> 246.3.
* **The flames within their rectangle** (`RT_FlameScreenRect`): the scene has
  all of a map's static flames, so every frame of a map with torches had the
  flame pass at the size of the view, a torch in front of the camera or not.
  A frame without one has no flame pass now (and the rasterizer does not keep
  its depth); one with one draws with a scissor rectangle and resolves and
  copies within the rectangle.  `rt_mode 3`: 3483 -> 3564 frames a second at
  1280x720, 1170 -> 1325 in a 3200x1800 window.
* **The opaque ranges without a discard**: `raster_fragment` tested the alpha
  when a range was alpha tested, so the pipeline had a `discard_fragment`,
  which keeps the GPU's hidden surface removal from all of its triangles; the
  alpha tested ranges have `raster_alpha_fragment` and pipelines of their own
  (the draws keep their order).  `rt_mode 3`: 3586 -> 3603 at 1280x720, 1327 ->
  1370 at 3200x1800.

Measured here and not kept:

* the shadow rays of ray tracing as the other tracers have them now (the
  instance of the first query's hit) in `pathtrace.metal`: path tracing 232 ->
  212 frames a second, ray tracing no faster (281 / 276); with a query
  function of its own for it 243 -> 171, and ray tracing 269 -> 256.  More code
  around the queries of the one tracing kernel costs it more than the second
  query of a blocked ray saves;
* the a-trous taps from threadgroup memory (the 12x12 tile of the step's
  lattice of `denoise.hlsl`): with it and the two passes less, path tracing
  stayed where it was (241.4 / 241.1); with the taps read from the images, which
  the texture cache serves, it gained (241.5 -> 246.3);
* the 2D layer by rows, into a buffer kept from update to update, by blits
  (3200x1800: 1177 -> 1204, 1280x720: 3466 -> 3411) or written by the processor
  into a buffer of each frame slot (1196 -> 1179, 3474 -> 3448): the copy of
  the whole layer (8 MB at 3840x2160) is the processor's, beside the GPU's
  work, and costs a Mac no frame rate;
* the flames drawn into a render target of their rectangle's size
  (`renderTargetWidth`, `renderTargetHeight`), so that only its tiles are
  cleared and stored: 1329 -> 1336 at 3200x1800;
* the tiles the billboards are drawn into marked, and the layer images read in
  marked tiles alone (as `billboard_ps` and the Windows shading kernel do):
  1367 -> 1377 at 3200x1800.

The last two saved the Windows backends memory traffic; on Apple's GPUs,
which presumably keep such images compressed, what was only cleared costs little
to store and to read.  Not ported: the lean frame while frame generation is idle,
and the lean frame in one pass (`RT_RASTER_FINAL`: the shading, the flames
and the composite in one kernel).  Not needed: the copy into the screenshot
buffer at every frame, which the Windows backends dropped, the Metal backend
never made (`DXR_ReadbackPresent` copies the presented image when a screenshot
is taken).

`timedemo demo1` (id1), the build before these changes and this one in turns (A B,
B A, A B), frames a second.  (The numbers of the single changes above were
taken while a `metal` compiler that had hung in a build kept one core busy;
the comparisons in turns hold, the rates were a few per cent lower.  The table
is of an idle machine.)

| renderer                                        | before                | this build            |
|-------------------------------------------------|-----------------------|-----------------------|
| the GPU rasterizer (`rt_mode 3`), 1280x720      | 3419 / 3466 / 3438    | 3581 / 3571 / 3562    |
| ... in a 3200x1800 window                       | 1088 / 1188 / 1195    | 1368 / 1374 / 1341    |
| Metal path tracing (`rt_mode 2`)                | 257.3 / 252.9 / 246.8 | 261.1 / 260.7 / 251.8 |
| ... in a 3200x1800 window                       | 35.7 / 35.3           | 36.1 / 36.0           |
| Metal ray tracing (`rt_pathtrace 0`)            | 283.8 / 285.6 / 284.2 | 290.9 / 290.7 / 288.5 |
| the software rasterizer (`rt_mode 0`)           | 1666 / 1666 / 1678    | 1672 / 1671 / 1666    |
| CPU ray tracing (`rt_mode 1`, `rt_scale 0.5`)   | 52.7 / 49.6 / 47.9    | 54.4 / 54.3 / 51.6    |

Checked as well under Metal's API validation (`MTL_DEBUG_LAYER=1`,
asserting): `rt_mode` 2, 3, 0 and 1 switched while the game runs, `rt_fsr 1`
(MetalFX), `rt_fg 3` with `rt_fg_debug 8`, `rt_dxr_scale 0.7`, `vid_restart`
to 960x540: no message, no command buffer failed.  Frame generation makes its
frames as before (411 generated in a run where the build before made 396).

## Processing a game directory (`-rtprep`)

```
rtquake.exe -game mg3 -rtprep
```

loads every map of the game directory (here `mg3`) and writes into its `rt\`
directory:

* `materials.txt` — one line per texture with the derived material
  (roughness, metalness, emissive scale, alpha, flags). Fullbright palette
  texels (224..255) are emissive automatically; ericw-tools `_surface` light
  templates make whole textures emissive with the mapper's intensity and color.
  The engine reloads this file with every map, so it can be edited.
* `maps\<map>.txt` — per-map report: format, lights (point/spot/styled),
  emissive triangles, sun/sky dome keys, skybox, fog, light list statistics,
  warnings and recommended cvars.
* `report.txt` — summary of all maps.
* `rtquake.cfg` — defaults exec'd at startup (ray tracing settings plus key
  bindings, since the re-release data has no `default.cfg`). A game directory
  without this file (for example the re-release `id1` when run without `-game`)
  gets the same defaults built into the engine, so the keys work without
  running `rt_prep`.

## Measured on the development machine

AMD Ryzen AI MAX+ 395 (16 cores, AVX-512) with Radeon 8060S (RDNA 3.5, DXR 1.1),
mg3 `start` map, 1280x720 window (viewport 1280x672):

| renderer                        | resolution | per frame                         |
|---------------------------------|------------|-----------------------------------|
| DXR ray tracing mode            | 1280x672   | ~10 ms GPU                        |
| DXR path tracing (2 bounces)    | 1280x672   | ~16 ms trace + 3.4 ms denoise GPU |
| CPU ray tracing mode (AVX-512)  | 640x336    | ~25 ms on 32 threads              |
| CPU path tracing (AVX-512)      | 640x336    | ~35 ms trace + 18 ms denoise      |

Scene build (BVH, lights, light lists) takes 0.1-0.7 s per map; the largest
mg3 maps have 234K triangles and up to 10K lights.

### Timedemos

The original `demo1`, `demo2` and `demo3` from `id1` play back (the client
parses vanilla protocol 15 demos as well as the local protocol), so the
classic benchmark works in every renderer:

```
rtquake.exe -game mg3 +timedemo demo1
rtquake.exe -game mg3 -timedemoquit -condebug +rt_mode 1 +timedemo demo1
```

`-timedemoquit` exits right after the result line (`969 frames ... fps`),
which `-condebug` also writes to `mg3\qconsole.log`. Results for `demo1`
(969 frames, 1280x720 window, same machine as above):

| renderer                      | fps   |
|-------------------------------|-------|
| DXR ray tracing (1280x672)    | 165   |
| DXR path tracing (1280x672)   | 72    |
| CPU ray tracing (640x336)     | 26    |
| CPU path tracing (640x336)    | 15    |
| classic software rasterizer   | 214   |

### Measured on a Snapdragon X2 Elite

Snapdragon X2 Elite X2E-88-100 (18 cores: 12 prime + 6 performance, NEON,
SVE2 with 128-bit vectors) with the Adreno X2-90 GPU (DXR tier 1.1, SM 6.7,
wave64, driver 32.0.172.2), Windows 11 ARM64, mg3 `start` map, 1280x720
window, 2 bounces, `rt_softshadows 0`. The x64 executable runs under the
Prism emulator and still carries the old shaders; its DXR times show the GPU
with the old shaders, not an emulation effect. (These are the measurements of
2026-11-09. The x64 build of 2026-11-10 has the new shaders and runs DXR at
the speed of the ARM64 build; see the table in "ARM64EC", which also has the
third executable, `rtquake-arm64ec.exe`.)

| renderer                 | resolution | rtquake.exe (x64, emulated)              | rtquake-arm64.exe                          |
|--------------------------|------------|------------------------------------------|--------------------------------------------|
| DXR path tracing         | 1280x672   | 108 ms trace + 9.7 ms denoise            | 38 ms trace + 7.8 ms denoise (compute variant) |
| DXR ray tracing          | 1280x672   | 93 ms                                    | 60 ms                                      |
| CPU path tracing         | 640x336    | 97 ms trace + 38 ms denoise (AVX2, 18 threads) | 54 ms trace + 8.8 ms denoise (NEON, 18 threads) |
| CPU ray tracing          | 640x336    | 92 ms                                    | 59 ms                                      |

Twelve threads saturate the CPU tracer on this processor: the frame times are
the same from 12 to 18 threads (the six performance cores add nothing once
the package power limit is reached), and pinning the workers to individual
cores with CPU sets made things slower, so the scheduler is left alone.

`timedemo demo1` (969 frames, 1280x720 window) on the same machine:

| renderer                      | x64 (emulated) | ARM64     |
|-------------------------------|----------------|-----------|
| DXR path tracing (1280x672)   | 12.4 fps       | 30.5 fps  |
| DXR ray tracing (1280x672)    | 16.1 fps       | 25.4 fps  |
| CPU path tracing (640x336)    | 8.9 fps        | 19.2 fps  |
| CPU ray tracing (640x336)     | 16.0 fps       | 28.1 fps  |
| classic software rasterizer   | 209 fps        | 268 fps   |

### Scripted effect tests

`runcfg.ps1` runs a config headless with a fixed camera and collects the
screenshots it writes (the config must end with `rt_autoshot`); `runtest.ps1`
and `runcfg.ps1` take `-Exe` to test another executable, for example
`rtquake-arm64.exe`:

```
runcfg.ps1 -Cfg explo.cfg -Extra "+rt_mode 2 +rt_pathtrace 1" -Tag dxr_pt
runtest.ps1 -Exe .\rtquake-arm64.exe -Extra "+rt_mode 1" -Png cpu.png
```

The configs are the tester's own, in the game directory (the scripts use
`mg3`), and are not part of the repository.  Of the ones used here,
`explo.cfg` fires a rocket at the player's feet and screenshots the
explosion at three moments, `explo3.cfg` fires it straight ahead,
`water.cfg` (run with `-Map e1m1`) teleports into the pool of e1m1 with
`setpos` and screenshots the view under water, up at the surface and down onto
it from above.  The
scripts wait 30 frames before `give`/`impulse` (commands sent before the player
has spawned are wiped by the spawn), fix the frame time with `host_framerate`
and disable pitch drift with `v_centerspeed 0`; the runner passes `-nomouse`,
otherwise the captured mouse turns the view a little every frame.

## What the engine port changed

* CMake/Ninja x64 build; MGL/DirectDraw video replaced by `vid_rt.c` (GDI
  presentation of the 8-bit buffer, PNG screenshots, RT compositing hooks).
* BSP2 maps, `.lit` colored lightmaps, 64-bit safe progs strings
  (`PR_GetString`/`PR_SetEngineString`), builtin `#99 checkextension`.
* Limits raised (edicts 8192, models/sounds 2048 with 16-bit indices in the
  local protocol, 64 KB messages, leafs, surfaces, efrags, particles, model
  registry, surface cache).
* Crash handler with symbolized stack traces (`rtquake_crash.txt`).
* Software rasterizer: edge `u` coordinates use 64-bit 12.20 fixed point and
  the span buffer covers `MAXWIDTH`; the 32-bit original overflowed at 2048
  pixels, so views wider than 2047 pixels crashed in `R_ScanEdges`.
* Particles are aged, moved and freed by `R_UpdateParticles` in ray tracing
  mode; only the rasterizer's `R_DrawParticles` used to do this, so smoke and
  explosion particles never expired (and kept glowing) under the ray tracers.
* Under water the rasterizer's warp path used to call `R_ViewChanged` with the
  320x200 warp buffer rectangle, so the ray traced view shrank into a corner
  and the rest of the screen kept the background tile.  In ray tracing mode
  `r_dowarp` stays off and the presentation applies its own classic sine warp
  (`D_WarpScreen` amplitude and speed, scaled to the viewport) plus the palette
  color shift of `V_UpdatePalette` (water/slime/lava tint, damage, bonus and
  powerup flashes) to the final image: the CPU path in `output_row`, the DXR
  path in `composite.hlsl` (`warp`, `blend_scale`, `blend_add` constants).
* `Sys_PageIn` reads one byte per page of the hunk.  The original read every
  word four times and added each to a `volatile` checksum, which with the 1 GB
  hunk took 6.5 seconds at every start of the ARM64 build and 14 seconds of
  the ARM64EC build (about 1.5 s for the emulated x64 build).  On the
  Snapdragon both ARM builds now start with the software rasterizer, load
  `start`, draw five frames and exit again within half a second.
* Path tracing through water/liquids: after a liquid or mirror hit on the
  primary ray the pixel albedo is 1, so the surfaces reached behind it now
  carry their own albedo; they used to be added as bare irradiance and the
  water looked white from both sides.
* The 2021 re-release progs (id1 and mg3) write `svc_achievement` (52,
  `[string] id`) themselves on secrets, episode ends and so on; the client used
  to stop with "Illegible server message" on every secret.  The message is
  parsed (and printed with `developer 1`); an unknown message now reports its
  number.  `setpos` is accepted by the server's client command whitelist.
* Dynamic lights carry a color and a brightness (`CL_DlightColor`): rocket and
  grenade explosions flash orange at 2.5x, the tarbaby explosion purple, rocket
  exhaust orange, muzzle flashes warm white, the quad/pentagram glow of the
  local player blue/red.  The rasterizer ignores both fields.
* Sound: `host.c` starts it (`S_Init`) after the video.  WinQuake's `vid_win.c`
  did that from the middle of `VID_Init` and `host.c` only for GLQuake, so with
  `vid_rt.c` the sound was never started at all: no DirectSound device, no
  `volume` cvar (the menu sliders printed `Cvar_Set: variable volume not
  found`), every build silent.  Output is WinQuake's DirectSound path
  (11025 Hz, 16-bit stereo; `-wavonly` selects waveOut, `-nosound` none), and
  DirectSound mutes it while the game window is not in the foreground.  Music
  is not played: `cd_null.c` stands in for the CD player and the re-release's
  `music\trackNN.ogg` files are not read.
* The mixer follows the frame time (`snd_mixahead_auto`, default 1, not
  archived).  WinQuake mixes `_snd_mixahead` (0.1 s) ahead once a frame; when a
  frame takes longer, the device plays on into what its ring buffer still holds
  from 1.5 seconds before.  Measured on the Snapdragon with the CPU path tracer
  (demo1, 100 frames): at 102 ms a frame the classic mixer was behind the
  device in 50 frames (1.05 s of stale sound), at 190 ms a frame in all 100
  (9.2 s).  Following the second longest time between its last eight calls,
  plus half, it is behind once or twice when the level starts and mixes 204 and
  335 ms ahead; at 72 frames a second it mixes 100 ms ahead as before.
  `soundinfo` prints the mix-ahead and how often the device got ahead of the
  mixer, `developer 1` reports each time.
* Frame generation (`rt_fg`): the Direct3D 12 backend shows up to three
  generated frames before every rendered one while the frames are slow, see
  "Frame generation".  The swap chain has five buffers instead of three for
  it (eight, and a frame latency waitable object, with `rt_fg 2` and `3`), and
  every present of the backend goes through one function (`present_now`) that
  can be probed (`-fgprobe`).  `timedemo` prints the images shown as well.
* The Video menu (`vid_menu.c`, see "The Video menu") in the place of a page
  that said how to change the mode on the command line.  For it `-rtlog` and
  `-fgprobe` became the variables `rt_log` and `rt_fg_probe`, which the
  switches set (the Direct3D 12 backend reads `rt_log` where it read the
  switch; its probe is still the switch's).
* A demo that ends when no demo is listed to go on to ("No demos listed with
  startdemos") is disconnected like any other (`Host_EndGame`).  It was left
  playing, and the next frame read on behind its end: in a pak that is the
  next file, whose bytes were taken for a message.  A length below zero
  passed the check against `MAX_MSGLEN` and made `fread` fill the 64 KB
  message buffer with the megabytes that follow, over what the hunk holds
  behind it, the commands registered after it among that: the game crashed in
  `Cmd_ExecuteString`.  `CL_GetMessage` stops the demo at such a length now.
  Found with a script that ran `timedemo` before `quake.rc` had got to its
  `startdemos`; a `+timedemo` on the command line and the demo loop never
  went that way.
* In a timed demo the console leaves the screen at once instead of sliding
  off it, and the result says how many of the frames the display took when
  the renderer was much faster (see "Frames that do not wait for the
  display").
* `SCR_CalcRefdef` works out the vertical field of view from the view's
  rectangle as the change leaves it.  It used the rectangle from before the
  change, so the camera of the tracers and of the Metal rasterizer, which is
  made from that angle, was one change behind: after `viewsize` (and after a
  change of the video mode) the view was stretched by the old rectangle's
  shape until the next map was loaded.  The software rasterizer never read
  the angle.

## Renderer architecture

```
rt/rt_scene.c      world/brush/alias/sprite/particle meshes, instances, transforms
rt/rt_bvh.c        binned-SAH BVH -> 8-wide SoA nodes + 8-triangle packs; TLAS
rt/rt_kernels.c    SIMD traversal/intersection (x64: compiled 3x: SSE4.1, AVX2, AVX-512; ARM64: NEON)
rt/rt_lights.c     entity lights (ericw falloff, spots, styles), sun/sky keys,
                   emissive triangle lights, PVS light lists per leaf/surface
rt/rt_material.c   8-bit textures -> RGBA8 (alpha: opaque/emissive/hole), overrides
rt/rt_integrator.c camera, shading, NEE + RIS, RT and PT integrators, tonemap
rt/rt_denoise.c    temporal reprojection, variance, a-trous filter
rt/rt_threads.c    worker pool
rt/rt_prep.c       game directory processing
dxr/dxr_backend.cpp  D3D12/DXR host: arenas, BLAS (opaque / alpha-tested /
                   special geometry, compaction), per-frame TLAS, RTPSO + shader
                   table, bindless heap, denoise/composite compute, timestamps
dxr/shaders/       rt_shared.hlsli (C++/HLSL structs), rt_common.hlsli,
                   pathtrace.hlsl (raygen/hit/miss; also compiled as a compute
                   shader with inline ray queries), denoise.hlsl, composite.hlsl,
                   fsr_prep.hlsl (color / depth / motion vectors for the upscaler)
dxr/ffx/           FFX API headers of the AMD FSR SDK (rt_fsr; the DLLs are loaded
                   at run time)
mtl/mtl_backend.mm   Metal host of the macOS build, behind the functions of the D3D12
                   one: primitive and instance acceleration structures, an
                   argument buffer for the bindless scene, the upload ring, MetalFX,
                   the neural rendering client, frame generation and its presenter
mtl/shaders/       rt_shared.h (C++/MSL structs), rt_common.h, pathtrace.metal (a
                   compute kernel with intersection queries), denoise.metal,
                   composite.metal, prep.metal (motion vectors, upscaler inputs),
                   fg.metal
mac/               the macOS platform: sys_mac.m, vid_mac.m (window, keyboard,
                   mouse), snd_mac.c (Core Audio), nr_protocol.h (what the game
                   and a neural rendering daemon say to each other)
```

Lighting model: lights use the map compiler's falloff formulas so that the
traced direct light matches the baked lightmaps; in ray tracing mode the
lightmap minus the statically visible direct light supplies indirect light,
which keeps the artist's look while adding real shadows from dynamic objects
and light style animation. In path tracing mode direct light comes from
resampled importance sampling over the per-surface light lists plus the sun,
indirect light from cosine sampled bounces with Russian roulette; sky light
uses the `_sunlight2/_sunlight3` dome values, the skybox is what primary rays
see.

Particles and sprites form a translucent layer.  Primary rays skip the
billboard instance; after the opaque hit every billboard in front of it is
collected (one inline ray query on the GPU, closest hits with an advancing
`tmin` on the CPU) and composited order independent: coverage attenuates what
lies behind (the albedo buffer is scaled, so the denoiser is unaffected),
emission is weighted by coverage and normalized so that a stack of particles
never exceeds one fully covering layer, and the non emissive part (smoke,
blood, dust) is lit once per pixel at its mean position from the lightmap
below, the dynamic lights, the sun (one shadow ray) and the ambient term.
Particles are soft discs ((1-r^2)^2 falloff, random size jitter) whose palette
color decides what they are: the explosion/fire ramp (96..111) and the
fullbright colors emit (brighter towards yellow), everything else is lit.
Sprites keep their alpha test; the explosion sprite `s_explod.spr` is additive
(alpha 0, emissive 1.5, overridable in `rt/materials.txt` as
`s_explod.spr#*`).  In ray tracing mode dynamic lights now take part in the
shadowed set of lights, so an explosion casts shadows of nearby monsters.  The
per-quad data (coverage, emissive fraction, kind, glow) is packed into the
triangle's surface field with bit 31 set, the particle color travels in the
vertex normals.

SIMD optimizations: 8-wide node and triangle tests with FMA, AVX-512 mask
registers and 16-wide leaf tests, sorted near-first traversal, SoA packs
aligned to cache lines, per-ISA compilation with runtime dispatch, tile based
work stealing over all cores, PCG per pixel random numbers, light lists capped
to the strongest lights, instance transforms without renormalization.

DXR optimizations: inline ray queries for shadow rays (no shader invocations),
opaque geometry flags so any-hit runs only for alpha-tested triangles,
sky/liquid/non-shadowing surfaces in separate BLAS instances selected by
instance masks, BLAS compaction for static geometry, per-pose cached alias
BLAS (no per-frame builds for animation), PREFER_FAST_BUILD for the per-frame
particle mesh, incremental buffer uploads, SM 6.6 bindless resources, GPU
timestamp queries, 2 frames in flight, flip-model swap chain (immediate flips
only on adapters whose display driver handles them, see `vid_tearing`).
