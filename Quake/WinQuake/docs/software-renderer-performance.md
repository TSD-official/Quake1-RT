# Parallel classic software renderer and AVX-512

The classic renderer (`rt_mode 0`) now batches ordinary textured surface
spans into immutable jobs. Each job owns disjoint visible pixels and carries
its own projection, texture and depth parameters. The existing persistent
worker pool draws texture and depth together. Jobs contain up to 64 spans
or approximately 4096 pixels; batches below 65536 pixels or four jobs run
on the calling thread to avoid worker wake-up overhead.

The end of each span batch drains the jobs synchronously, and so does a
surface-cache rebuild or eviction that touches texels a queued job still
reads (see "Deferred flushes" below). No worker keeps a pointer into reused
cache or span storage. BSP traversal, visibility, cache lighting, sky/water color drawing,
alias models, particles and HUD drawing retain their existing serial paths.
Builds without the RT worker pool, and `-nothreads`, retain serial rendering.

Depth spans have an isolated AVX-512 implementation processing 16 pixels at
a time, with scalar tails and unaligned stores. It uses exact integer
arithmetic, not approximate reciprocals. Exceptional/negative depth spans
retain the legacy packed-pair behavior, including its sign extension.
Texture interpolation is unchanged; the original drawer remains available
as the serial reference implementation.

## Controls

| Console variable | Default | Meaning |
| --- | --- | --- |
| `r_softthreads` | `1` | Enable batched workers; `0` uses the original serial surface drawer. This is an enable switch, not a worker count. |
| `r_softavx512` | `-1` | Auto-select after CPU/OS detection and a startup depth-kernel benchmark. `0` disables; `1` forces selection only when supported. |
| `r_softverify` | `0` | Debug-only comparison of queued color and depth pixels with the original scalar drawers on the same frame inputs, and of the surface-cache texels every queued job reads (a checksum when it is queued, compared when it is drawn). Expensive; do not benchmark with it enabled. |

Auto-selection requires AVX2, AVX-512 F/DQ/BW/VL, OSXSAVE and the XCR0 state
bits needed for AVX-512. The AVX-512 translation unit alone uses
`/arch:AVX512`. Startup measures the best of three interleaved warmed runs
over 32-, 128- and 512-pixel depth spans; auto-selection requires at least
a 5% advantage. This is a kernel-level heuristic, not a guarantee of a
whole-game speedup on every CPU. Other CPUs/OS configurations retain the
baseline implementation. ARM64 and macOS builds do not compile this ISA path.

## Measurements

2026-11-16, AMD Ryzen AI Max+ 395, 16 cores / 32 logical processors, Windows,
MSVC x64 Release. `id1` / `timedemo demo1`, 969 frames, software renderer,
GDI presentation, sound off, NR/FSR/frame generation/VSync off. Baseline is
the executable built before these software-renderer changes.
Values are medians of three runs with the same settings and map content;
they include engine and presentation overhead, not just rasterization.

| Resolution | Before | After: workers + automatic AVX-512 | Improvement |
| --- | ---: | ---: | ---: |
| 640x360 | 678.8 FPS | 746.4 FPS | 10.0% |
| 1280x720 | 233.2 FPS | 325.7 FPS | 39.7% |
| 1920x1080 | 114.7 FPS | 183.8 FPS | 60.2% |

Raw baseline / final runs, FPS:

- 640x360: 680.3, 678.8, 660.2 / 738.3, 759.8, 746.4.
- 1280x720: 230.7, 235.1, 233.2 / 319.2, 325.7, 329.0.
- 1920x1080: 114.0, 115.7, 114.7 / 182.7, 184.2, 183.8.

An initial single-run isolation at 1280x720 measured 219.9 FPS for the new
build with both features disabled, 255.9 with AVX-512 alone, 306.4 with
workers alone, and 317.1 with both. These exploratory numbers are noisier
than the final medians above and precede the exceptional-depth fallback.
Results on other machines, maps and presentation backends will differ.

Example benchmark (run each setting several times; these console variables
are saved in the normal game configuration):

```powershell
.\rtquake.exe -nosound -window -width 1280 -height 720 -timedemoquit +rt_mode 0 +rt_api 0 +rt_nr 0 +rt_fsr 0 +rt_fg 0 +vid_vsync 0 +r_softthreads 1 +r_softavx512 -1 +timedemo demo1
```

## Correctness checks

- MSVC x64 Release build passed.
- `r_softverify 1` completed `demo1` and `demo2`, comparing every queued
  pixel's color and depth against the original scalar drawers on identical
  inputs. Logs confirmed at least 16200 / 11000 matching batches, including
  1912 / 1613 genuinely parallel batches, respectively; no mismatches.
- A deliberately small surface cache (`-surfcachesize 64`) completed
  `demo1` with verification and AVX-512 disabled, covering at least 59300
  matching batches while stressing cache reuse/eviction.
- Standalone tests cover short/tail spans, 32 destination alignments,
  positive/negative steps, overflow, untouched guard regions, and legacy
  negative-depth packed pairs. Both AVX-512 and an executable compiled
  without any AVX-512 support pass.
- Separate demo screenshots were inspected, but are not used as an exact
  oracle: particle effects differ between runs. The same-frame verifier
  avoids this source of nondeterminism.
- ARM64/macOS builds were wired up but not built or executed here (the macOS
  build was built and run on 2026-11-16: see "Apple silicon" below).

Build and run the standalone tests on Windows:

```powershell
Quake\WinQuake\build.bat -DRTQUAKE_SOFT_TESTS=ON
ctest --test-dir Quake/WinQuake/build --output-on-failure
```

## Deferred flushes (2026-11-16)

`D_CacheSurface` used to drain the queue before every surface-cache miss, in
case a queued job read the entry it was about to draw again or to evict. A
frame's spans fell apart into about 16 small batches that way (demo1 at
1280x720: 16000 batches, 1912 of them parallel), and on the Mac 15 % of the
main thread at 1920x1080 went into those flushes: a third of it waking the
workers and waiting for them, most of the rest drawing batches below the
parallel thresholds on the main thread.

The queue now records, for every surface it holds, the texels its jobs read:
`s` and `t` are clamped to the surface's extents and stepped between clamped
ends (`D_SoftTexture`, as in `D_DrawSpans8`), so that is exactly the entry's
width x height texels. `D_CacheSurface` drains the queue only when they
overlap what it is about to change (`D_SoftPending`): the texels of an entry
it draws again in place, or for a new entry the memory `D_SCAlloc` will take,
worked out beforehand without taking it (`D_SCAllocRange`: the entry at the
rover, or at the start where it wraps, and those after it that are freed until
the new one fits; the new header and a fragment's header lie inside). The
range has no margin: the next cache entry starts right after the texels, and
it is often the one `D_SCAlloc` takes next (with a margin of two rows demo1
at 1920x1080 still had 8900 batches, nine a frame, and a third of the gain).
What remains is about two batches a frame,
one for each time `R_ScanEdges` fills its span storage (demo1 at 1920x1080:
2000 batches, 1916 parallel).

`r_softverify 1` also checks the invariant this rests on: a checksum of every
queued surface's texels is taken when it is queued and compared when the
jobs are drawn (the color and depth comparison alone could not see it: the
reference drawers read the same cache memory at the same moment).

## Apple silicon (macOS)

The macOS build compiles `d_soft.c`, `d_soft_texture.c` and `d_soft_z.c` and
runs the jobs on the POSIX twin of the worker pool (`rt/rt_threads.c`). There
is no AVX-512 and no separate NEON depth kernel: clang vectorizes
`D_SoftZScalar` by itself (32 pixels an iteration, with `addhn` taking the
high halves), and `r_softavx512` is registered and does nothing.
`tests/soft_depth_test.c` passes there (343680 cases, the scalar fallback):

```sh
cc -O2 -I. -o soft_depth_test tests/soft_depth_test.c d_soft_z.c && ./soft_depth_test
```

2026-11-16, MacBook Pro M5 Max (18 cores: 6 + 12), macOS 27.2, the Metal
backend presenting; mg3, `timedemo demo1`, a window, `r_softverify 0`; the
build before the parallel renderer and this one taken in turns:

| Resolution | Before | Parallel spans | ... and deferred flushes | Improvement |
| --- | ---: | ---: | ---: | ---: |
| 1280x720 | 1131.6 / 1136.4 / 1136.1 FPS | 1470-1520 FPS | 1698.8 / 1699.0 / 1698.0 FPS | 50% |
| 1920x1080 | 590.4 / 588.2 / 589.1 FPS | 914 FPS | 1032.4 / 1034.1 / 1030.6 FPS | 75% |
| 2560x1440 | 356.9 / 356.6 FPS | 640 FPS | 683.6 / 683.1 FPS | 92% |

(the middle column is the parallel spans without the deferred flushes, measured
earlier the same day). Checked: `r_softverify 1` over demo1, demo2 and demo3 at 1920x1080 and
demo3 with `-surfcachesize 300`, every batch equal to the serial drawers' and
every checksum unchanged. What is left on the main thread at 1920x1080
(demo1 played without a frame limit): the edge lists and spans, the alias
models (a quarter of it in this demo), the particles, and the copy of the
8-bit buffer for the Metal backend (4 %).
