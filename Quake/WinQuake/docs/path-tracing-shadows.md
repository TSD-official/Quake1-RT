# Preserving path-traced shadows during denoising

The path integrators already trace visibility rays for direct illumination
and geometry intersections for indirect bounces. Ordinary PT surfaces do
not receive the unoccluded ambient or baked-lightmap terms of the hybrid
RT mode. Adding more ambient occlusion or reducing exposure globally would
not fix a visibility error.

One concrete loss of shadow contrast occurred in the SVGF-style denoiser.
Its moments track the noisy input lighting, while the spatial filter reads
temporally accumulated lighting. The filter previously used the full
single-input variance even when up to 32 frames had accumulated. Thus its
luminance rejection remained broad and mixed lit and shadowed pixels on
the same flat surface (where normal/depth rejection cannot distinguish them).
The first spatial pass also feeds the history, so this mixing can persist.

For established histories (length >= 4), spatial preparation now divides
the variance estimate by history length. This is a conservative practical
approximation for the uncertainty of accumulated lighting, not an exact
independence model for reprojected and spatially filtered samples. Newly
exposed pixels retain the previous short-history fallback. More fine noise
may remain where the filter now preserves real lighting boundaries.

The CPU preparation path, shared D3D12/Vulkan shader, and Metal shader use
the same rule. Exposure, light strengths, ray visibility, bounce counts and
the illumination integrator are unchanged. The general filtering approach
is described in [Schied et al., SVGF](https://research.nvidia.com/labs/rtr/publication/schied2017spatiotemporal/);
the history-length adjustment here is a change to this implementation.

## Validation

- Release build passed, including DXIL and Vulkan SPIR-V shader compilation.
- A production-filter regression models an eight-pixel shadow on a flat
  surface with converged mean lighting and noisy input moments. The same
  four filtering passes give mean absolute error in the shadow of 0.165937
  using the previous variance, versus 0.015870 with the correction (about
  90% less error in this controlled test, not a whole-image quality score).
- Constant illumination remains constant (error 0.00000004). The test also
  checks the original fallback after history reset.
- Map `start` rendered and saved screenshots with D3D12 PT at 640x360,
  Vulkan PT at 320x240 and CPU PT at 320x240. Vulkan validation reported
  no errors. The before/after D3D12 view was inspected; this dark staircase
  shows a subtle difference, not evidence that every reported scene is fixed.
- Metal source was updated for parity but not compiled or run on Windows.

Build the regression with `build.bat -DRTQUAKE_DENOISE_TESTS=ON`, then run
`ctest --test-dir Quake/WinQuake/build --output-on-failure` from the repository root.

Raising `rt_emissive` or `rt_skylight` adds bright indirect illumination,
which can genuinely fill shadows; those settings are artistic choices and
were left alone. `rt_lightmap_indirect` does not
control ordinary PT surfaces. Neural rendering can further alter the final
appearance; the validation above used `rt_nr 0` and `rt_fsr 0` to isolate
the engine's rendering and denoising.
