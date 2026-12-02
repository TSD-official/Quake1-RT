# D3D12 upload optimization

The per-frame upload ring now maps each resource once and reuses that pointer.
Growing the ring invalidates the pointer; the old resource remains on the
frame's garbage list until its fence completes. Frame reuse still waits on
the existing fence. This uses D3D12's supported persistent mapping:
https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12resource-map

Texture uploads use one contiguous copy when the row size already satisfies
D3D12's 256-byte pitch alignment. Other widths retain the row-by-row copy.
Pixel formats, resolution, shaders and image quality are unchanged.

A neural rendering provider that runs in the frame (`rt_nr` through a
library) no longer makes the backend allocate the readback and CPU answer
buffers that only a daemon needs. These are allocated lazily if a daemon is
selected, including a provider change at the same resolution. Readback
capacity is reused across smaller resolutions.

## Validation (2026-11-16)

- MSVC x64 Release build passed.
- Radeon 8060S, D3D12 debug layer, map `start`, 240 autoshot updates:
  DXR at 1280x360 and raster/upscaler at 1000x360 (padded upload rows)
  exited successfully and wrote screenshots.
  Actual 3D frames were confirmed in the logs (137 and 117 respectively).
- DXR test reported no D3D12 validation errors. The upscaler test reported
  a `COPY_DEST` versus `COPY_SOURCE` error in a resource of a third-party
  mod that hooks the upscaler on that machine, not in the game's; the
  original source reproduced the same error, and with the mod installed
  that case is not a clean FSR-only benchmark.
- These short runs are functional checks, not evidence of an FPS
  improvement.
- Switching between neural rendering providers was not exercised on this
  machine.

## Follow-up: Vulkan and redundant scene uploads

- Vulkan compares the current 768-byte palette with its last uploaded value.
  Unchanged frames skip conversion to 256 float4 entries and the 4096-byte
  GPU upload. Changes to gamma and palette shifts still trigger an upload.
  The cache belongs to the device state and resets with it. Discarded Vulkan
  frames are submitted by the existing discard path, preserving cache validity.
- Vulkan and D3D12 skip mesh-table uploads when animation changes only
  vertices. All mesh offsets and primitive counts are compared; a missing
  buffer or changed table size forces an upload. Geometry uploads and
  acceleration-structure updates are unchanged.
- In Vulkan, too, a neural rendering provider that runs in the frame no
  longer makes the backend allocate the daemon's readback buffer or CPU
  answer array: 16 bytes per network input pixel (about 3.05 MiB at
  640x312). Daemon fallback allocates these lazily, with capacity reused for
  smaller images.

MSVC Release build passed. With validation enabled, Vulkan RT presented
140 3D frames and software rendering through Vulkan with gamma 0.8
presented 151 frames. No validation errors were reported in these runs.
No controlled before/after FPS improvement is claimed.

A D3D12 test initially fell back to CPU after switching from the saved
Vulkan mode during startup. A fresh start with D3D12 selected in the saved
configuration exercised DXR successfully: 236 rendered/presented frames,
no validation errors (resource initial-state warnings were present).
Provider switching and in-game palette transitions have not been
separately exercised.
