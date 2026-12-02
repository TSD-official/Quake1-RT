# RTQuake

Ray tracing and path tracing for the original Quake.

RTQuake adds ray traced renderers to id Software's GPL Quake source
(`Quake/WinQuake`), ported to a modern 64-bit build:

* a **CPU ray/path tracer** with SIMD BVH traversal (SSE4.1 / AVX2 / AVX-512 on
  x64, NEON on ARM64) on all cores,
* a **DirectX Raytracing** backend on Direct3D 12 and a **Vulkan** backend on
  Windows,
* a **Metal** backend on Macs with Apple silicon,
* upscaling (AMD FSR, MetalFX) and frame generation.

It builds for Windows on x64 and on Arm, and for macOS on Apple silicon.  The
classic software rasterizer is still there, and the console, menus and HUD are
drawn over whichever renderer is on.

Everything else is in **[Quake/WinQuake/RTQUAKE.md](Quake/WinQuake/RTQUAKE.md)**:
requirements, building on each platform, every `rt_*` cvar, how the renderers
work and what was measured.

## Building

```
cd Quake\WinQuake
build.bat                 Windows x64 (MSVC, CMake, Ninja)
build_arm64.bat           Windows on Arm
./build_mac.sh            macOS, Apple silicon
```

The executables are written to the root of the repository.

## What is not in this repository

**Quake's game data.**  The code is GPL; the data is not.  Put the `id1`
directory of your own copy of Quake (`pak0.pak`, `pak1.pak`) in the root of
the repository, next to the executables, and likewise any other game
directory you run (`-game`).

## License

RTQuake is free software under the **GNU General Public License, version 2 or
(at your option) any later version**; see [LICENSE](LICENSE).

* Quake: Copyright (C) 1996-1997 Id Software, Inc.
* RTQuake's additions: Copyright (C) 2026 HoneyBadger.

Some files in the tree are other people's, under their own terms:

| Files | Whose | Terms |
|---|---|---|
| `Quake/WinQuake/dxr/ffx/` | AMD (FidelityFX SDK API headers) | MIT, at the top of each header |
| `dxsdk/`, `scitech/`, `kit/`, `data/`, `cwsdpmi.exe` under `Quake/WinQuake` and `Quake/QW` | Microsoft, SciTech, 3Dfx, id Software and others | as they came with id Software's source release; not GPL |

RTQuake is not affiliated with, endorsed by or supported by id Software,
NVIDIA, AMD, Apple or Microsoft.  Quake is a trademark of id Software.
