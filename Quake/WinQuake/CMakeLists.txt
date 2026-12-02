cmake_minimum_required(VERSION 3.20)
project(rtquake C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# macOS (Apple silicon): the same engine with the Metal backend in place of the
# Direct3D 12 one; everything below is the Windows build.
if(APPLE)
  include(cmake/macos.cmake)
  return()
endif()

if(NOT MSVC)
  message(FATAL_ERROR "RTQuake targets MSVC on Windows (D3D12/DXR backend) and Apple clang on macOS (Metal backend).")
endif()

option(RTQUAKE_RT  "Build the CPU ray/path tracer" ON)
option(RTQUAKE_DXR "Build the DirectX Raytracing backend" ON)
option(RTQUAKE_VULKAN "Build the Vulkan backend (rt_api 1; needs the Vulkan SDK)" ON)

# ---------------------------------------------------------------------------
# Target architecture: x64 (SSE4.1 / AVX2 / AVX-512 kernels, selected at run
# time) or ARM64 (NEON kernels).  The ARM64 executable is called rtquake-arm64
# so that both builds can live next to each other.
#
# ARM64EC is the ARM64 build with the x64 calling convention (cl /arm64EC, the
# flag has to be in CMAKE_C_FLAGS / CMAKE_CXX_FLAGS when the build tree is
# configured, see build_arm64ec.bat): the same NEON code, in a process that
# Windows treats as x64, so it can load x64 DLLs.  That is what rt_fsr needs on
# Windows on Arm: the FSR SDK and the mods that hook it exist as x64 binaries
# only.  The executable is called rtquake-arm64ec.
# ---------------------------------------------------------------------------
set(RTQUAKE_ARM64 OFF)
set(RTQUAKE_ARM64EC OFF)
if(CMAKE_C_COMPILER_ARCHITECTURE_ID MATCHES "^ARM64")
  set(RTQUAKE_ARM64 ON)
  if(CMAKE_C_COMPILER_ARCHITECTURE_ID STREQUAL "ARM64EC")
    set(RTQUAKE_ARM64EC ON)
  endif()
endif()

set(ARCH_OPTIONS)
if(RTQUAKE_ARM64)
  if(RTQUAKE_ARM64EC)
    set(RTQUAKE_OUTPUT_NAME rtquake-arm64ec)
  else()
    set(RTQUAKE_OUTPUT_NAME rtquake-arm64)
  endif()
  # /arch: level the code generator may assume (MSVC: armv8.0 ... armv9.4).
  #   baseline = armv8.2, runs on every Windows 11 ARM64 processor
  #   native   = the level of the build machine's processor
  set(RTQUAKE_ARM_ARCH "baseline" CACHE STRING "ARM64 architecture level: baseline, native or armv8.0 ... armv9.4")
  set(RTQUAKE_ARM_ARCH_LEVEL "${RTQUAKE_ARM_ARCH}")
  if(RTQUAKE_ARM_ARCH STREQUAL "baseline")
    set(RTQUAKE_ARM_ARCH_LEVEL "armv8.2")
  elseif(RTQUAKE_ARM_ARCH STREQUAL "native")
    set(RTQUAKE_ARM_ARCH_LEVEL "armv8.2")
    if(CMAKE_CROSSCOMPILING OR NOT CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "ARM64")
      message(WARNING "RTQUAKE_ARM_ARCH=native needs an ARM64 build machine; using ${RTQUAKE_ARM_ARCH_LEVEL}")
    else()
      # asks Windows which instruction set extensions the processor has (probe
      # rebuilt on every configure, statically linked so that it runs without
      # the CRT redistributable)
      unset(ARM64_HOST_RUN CACHE)
      unset(ARM64_HOST_COMPILED CACHE)
      set(CMAKE_TRY_COMPILE_CONFIGURATION Release)
      try_run(ARM64_HOST_RUN ARM64_HOST_COMPILED
        ${CMAKE_CURRENT_BINARY_DIR}/arm64_host_arch
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/arm64_host_arch.c
        CMAKE_FLAGS -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded
        RUN_OUTPUT_VARIABLE ARM64_HOST_OUTPUT)
      unset(CMAKE_TRY_COMPILE_CONFIGURATION)
      if(ARM64_HOST_COMPILED AND ARM64_HOST_RUN EQUAL 0 AND ARM64_HOST_OUTPUT MATCHES "(armv[89]\\.[0-9]) *\\(([^)]*)\\)")
        set(RTQUAKE_ARM_ARCH_LEVEL "${CMAKE_MATCH_1}")
        message(STATUS "ARM64 build machine: ${CMAKE_MATCH_1} (${CMAKE_MATCH_2})")
      else()
        message(WARNING "could not detect the processor of the build machine; using ${RTQUAKE_ARM_ARCH_LEVEL}")
      endif()
    endif()
  endif()
  if(NOT RTQUAKE_ARM_ARCH_LEVEL MATCHES "^armv[89]\\.[0-9]$")
    message(FATAL_ERROR "RTQUAKE_ARM_ARCH must be baseline, native or armv8.0 ... armv9.4 (got '${RTQUAKE_ARM_ARCH}')")
  endif()
  if(RTQUAKE_ARM64EC)
    message(STATUS "ARM64EC target (loads x64 DLLs): /arch:${RTQUAKE_ARM_ARCH_LEVEL}, NEON kernels")
  else()
    message(STATUS "ARM64 target: /arch:${RTQUAKE_ARM_ARCH_LEVEL}, NEON kernels")
  endif()
  set(ARCH_OPTIONS /arch:${RTQUAKE_ARM_ARCH_LEVEL})
else()
  set(RTQUAKE_OUTPUT_NAME rtquake)
endif()

# ---------------------------------------------------------------------------
# Engine (WinQuake software renderer core, ported to x64)
# ---------------------------------------------------------------------------
set(ENGINE_SOURCES
  chase.c cl_demo.c cl_input.c cl_main.c cl_parse.c cl_tent.c cmd.c common.c conproc.c
  console.c crc.c cvar.c
  d_edge.c d_fill.c d_init.c d_modech.c d_part.c d_polyse.c d_scan.c d_sky.c d_sprite.c
  d_surf.c d_vars.c d_zpoint.c d_soft.c d_soft_texture.c d_soft_z.c draw.c
  host.c host_cmd.c in_win.c keys.c mathlib.c menu.c model.c
  net_dgrm.c net_loop.c net_main.c net_vcr.c net_win.c net_wins.c
  nonintel.c pr_cmds.c pr_edict.c pr_exec.c
  r_aclip.c r_alias.c r_bsp.c r_draw.c r_edge.c r_efrag.c r_light.c r_main.c r_misc.c
  r_part.c r_sky.c r_sprite.c r_surf.c r_vars.c
  sbar.c screen.c snd_dma.c snd_mem.c snd_mix.c snd_win.c
  sv_main.c sv_move.c sv_phys.c sv_user.c sys_win.c vid_menu.c vid_rt.c view.c wad.c world.c zone.c
  cd_null.c
)

set(ALL_SOURCES ${ENGINE_SOURCES} winquake.rc)
set(EXTRA_DEFS)

# ---------------------------------------------------------------------------
# Ray tracing / path tracing subsystem (CPU, SIMD)
# ---------------------------------------------------------------------------
if(RTQUAKE_RT)
  set(RT_SOURCES
    rt/rt_main.c
    rt/rt_scene.c
    rt/rt_flame.c
    rt/rt_bvh.c
    rt/rt_lights.c
    rt/rt_material.c
    rt/rt_image.c
    rt/rt_threads.c
    rt/rt_integrator.c
    rt/rt_denoise.c
    rt/rt_prep.c
    rt/rt_gpu.c
    rt/rt_nr.c
  )
  if(RTQUAKE_ARM64)
    # ARM64: one kernel set, NEON with fused multiply-add is part of the baseline.
    set(RT_KERNEL_NEON rt/gen_rt_kernels_neon.c)
    file(WRITE ${CMAKE_CURRENT_SOURCE_DIR}/${RT_KERNEL_NEON} "#define RT_ISA_NEON 1\n#include \"rt_kernels.c\"\n")
    set_source_files_properties(${RT_KERNEL_NEON} PROPERTIES COMPILE_OPTIONS "/fp:fast")
    set(RT_KERNELS ${RT_KERNEL_NEON})
  else()
    # The traversal/intersection kernels are compiled three times with different ISA flags.
    set(RT_KERNEL_SSE4   rt/gen_rt_kernels_sse4.c)
    set(RT_KERNEL_AVX2   rt/gen_rt_kernels_avx2.c)
    set(RT_KERNEL_AVX512 rt/gen_rt_kernels_avx512.c)
    foreach(pair "SSE4;${RT_KERNEL_SSE4}" "AVX2;${RT_KERNEL_AVX2}" "AVX512;${RT_KERNEL_AVX512}")
      list(GET pair 0 isa)
      list(GET pair 1 out)
      file(WRITE ${CMAKE_CURRENT_SOURCE_DIR}/${out} "#define RT_ISA_${isa} 1\n#include \"rt_kernels.c\"\n")
    endforeach()
    set_source_files_properties(${RT_KERNEL_SSE4}   PROPERTIES COMPILE_OPTIONS "/fp:fast")
    set_source_files_properties(${RT_KERNEL_AVX2}   PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:fast")
    set_source_files_properties(${RT_KERNEL_AVX512} PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:fast")
    set(RT_KERNELS ${RT_KERNEL_SSE4} ${RT_KERNEL_AVX2} ${RT_KERNEL_AVX512})
  endif()
  set_source_files_properties(rt/rt_integrator.c rt/rt_denoise.c rt/rt_bvh.c rt/rt_scene.c PROPERTIES COMPILE_OPTIONS "/fp:fast")
  list(APPEND ALL_SOURCES ${RT_SOURCES} ${RT_KERNELS})
  list(APPEND EXTRA_DEFS RTQUAKE_HAS_RT)
endif()

# ---------------------------------------------------------------------------
# DirectX Raytracing backend
# ---------------------------------------------------------------------------
set(SHADER_HEADERS)
if(RTQUAKE_DXR)
  set(DXR_SOURCES dxr/dxr_backend.cpp)

  # Shaders: compiled with the Windows SDK dxc (signed DXIL), embedded as byte arrays.
  # The SDK ships a dxc per host architecture; use the one that runs natively on the build machine.
  if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "ARM64")
    set(DXC_HOST_ARCH arm64)
  else()
    set(DXC_HOST_ARCH x64)
  endif()
  set(DXC_SEARCH
    "$ENV{ProgramFiles\(x86\)}/Windows Kits/10/bin/10.0.26100.0/${DXC_HOST_ARCH}"
    "$ENV{ProgramFiles\(x86\)}/Windows Kits/10/bin/10.0.28000.0/${DXC_HOST_ARCH}"
    "$ENV{ProgramFiles\(x86\)}/Windows Kits/10/bin/10.0.22621.0/${DXC_HOST_ARCH}")
  if(DEFINED ENV{WindowsSdkVerBinPath})
    # SDK of the active toolchain environment (also covers SDKs outside Program Files)
    file(TO_CMAKE_PATH "$ENV{WindowsSdkVerBinPath}" DXC_SDK_BIN)
    list(APPEND DXC_SEARCH "${DXC_SDK_BIN}/${DXC_HOST_ARCH}")
  endif()
  find_program(DXC_EXE dxc.exe PATHS ${DXC_SEARCH} NO_DEFAULT_PATH)
  if(NOT DXC_EXE)
    find_program(DXC_EXE dxc.exe)
  endif()
  message(STATUS "dxc: ${DXC_EXE}")

  set(SHADER_OUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/shaders)
  file(MAKE_DIRECTORY ${SHADER_OUT_DIR})
  # extra arguments (for example -D defines) follow varname
  function(add_dxil_shader name src profile entry varname)
    set(out ${SHADER_OUT_DIR}/${name}.h)
    if(entry STREQUAL "")
      set(entry_arg)
    else()
      set(entry_arg -E ${entry})
    endif()
    add_custom_command(
      OUTPUT ${out}
      COMMAND "${DXC_EXE}" -T ${profile} ${entry_arg} -Fh ${out} -Vn ${varname}
              -O3 -HV 2021 -Zpr -I ${CMAKE_CURRENT_SOURCE_DIR}/dxr/shaders ${ARGN}
              ${CMAKE_CURRENT_SOURCE_DIR}/${src}
      DEPENDS ${src} dxr/shaders/rt_shared.hlsli dxr/shaders/rt_common.hlsli dxr/shaders/view.hlsli dxr/shaders/flame_common.hlsli
      COMMENT "DXC ${src} (${profile}${ARGN})"
      VERBATIM)
    set(SHADER_HEADERS ${SHADER_HEADERS} ${out} PARENT_SCOPE)
  endfunction()
  add_dxil_shader(pathtrace_lib  dxr/shaders/pathtrace.hlsl lib_6_6 ""   g_pathtrace_dxil)
  # the same path tracer as a compute shader with inline ray queries only (see pathtrace.hlsl)
  add_dxil_shader(pathtrace_cs   dxr/shaders/pathtrace.hlsl cs_6_6  main g_pathtrace_cs_dxil -D RT_INLINE=1)
  add_dxil_shader(denoise_cs     dxr/shaders/denoise.hlsl   cs_6_6  main g_denoise_dxil)
  add_dxil_shader(composite_cs   dxr/shaders/composite.hlsl cs_6_6  main g_composite_dxil)
  # inputs of the upscaler (rt_fsr): color, depth and motion vectors
  add_dxil_shader(fsr_prep_cs    dxr/shaders/fsr_prep.hlsl  cs_6_6  main g_fsr_prep_dxil)
  # frame generation (rt_fg): the geometry of a frame and the picture between two frames
  add_dxil_shader(fg_cs          dxr/shaders/fg.hlsl        cs_6_6  main g_fg_dxil)
  # a picture of the 3D view at any size (rt_nr_scale), with the network's change
  add_dxil_shader(picture_cs     dxr/shaders/picture.hlsl   cs_6_6  main g_picture_dxil)
  # the rasterizer (rt_mode 3): the standard graphics pipeline draws what is seen and the
  # sprites (raster.hlsl), one compute thread per pixel shades it (pathtrace.hlsl, RT_RASTER)
  add_dxil_shader(raster_vs      dxr/shaders/raster.hlsl    vs_6_6  raster_vs    g_raster_vs_dxil)
  add_dxil_shader(raster_ps      dxr/shaders/raster.hlsl    ps_6_6  raster_ps    g_raster_ps_dxil)
  add_dxil_shader(raster_alpha_ps dxr/shaders/raster.hlsl   ps_6_6  raster_alpha_ps g_raster_alpha_ps_dxil)
  add_dxil_shader(billboard_ps   dxr/shaders/raster.hlsl    ps_6_6  billboard_ps g_billboard_ps_dxil)
  add_dxil_shader(raster_shade_cs dxr/shaders/pathtrace.hlsl cs_6_6 main g_raster_shade_dxil -D RT_INLINE=1 -D RT_RASTER=1)
  # ... and its lean frame in one pass: shaded, the flames added, composited (RT_RASTER_FINAL)
  add_dxil_shader(raster_final_cs dxr/shaders/pathtrace.hlsl cs_6_6 main g_raster_final_dxil -D RT_INLINE=1 -D RT_RASTER=1 -D RT_RASTER_FINAL=1)
  # the flames as volumes of light (rt_flame): drawn after the view is shaded, then added to it
  add_dxil_shader(flame_vs       dxr/shaders/flame.hlsl     vs_6_6  flame_vs     g_flame_vs_dxil)
  add_dxil_shader(flame_ps       dxr/shaders/flame.hlsl     ps_6_6  flame_ps     g_flame_ps_dxil)
  add_dxil_shader(flame_resolve_cs dxr/shaders/flame.hlsl   cs_6_6  main         g_flame_resolve_dxil -D FLAME_RESOLVE=1)
  list(APPEND ALL_SOURCES ${DXR_SOURCES} ${SHADER_HEADERS})
  list(APPEND EXTRA_DEFS RTQUAKE_HAS_DXR)
endif()

# ---------------------------------------------------------------------------
# Vulkan backend (rt_api 1): the same shaders, compiled to SPIR-V with the Vulkan
# SDK's dxc.  ResourceDescriptorHeap becomes one array of mutable descriptors (set 1);
# b0, t0, s0 and s1 are bindings 0, 2, 4 and 5 of set 0; b1 are push constants.
# The loader (vulkan-1.dll) is loaded late, so a machine without Vulkan still runs
# the game (with Direct3D 12).
# ---------------------------------------------------------------------------
set(SPIRV_HEADERS)
set(RTQUAKE_HAS_VULKAN OFF)
if(RTQUAKE_DXR AND RTQUAKE_VULKAN)
  find_package(Vulkan QUIET)
  find_program(DXC_SPIRV_EXE dxc.exe PATHS "$ENV{VULKAN_SDK}/Bin" NO_DEFAULT_PATH)
  if(Vulkan_FOUND AND DXC_SPIRV_EXE)
    set(RTQUAKE_HAS_VULKAN ON)
    message(STATUS "Vulkan backend: ${Vulkan_LIBRARY}, dxc (SPIR-V): ${DXC_SPIRV_EXE}")
    function(add_spirv_shader name src profile entry varname)
      set(out ${SHADER_OUT_DIR}/${name}.h)
      add_custom_command(
        OUTPUT ${out}
        COMMAND "${DXC_SPIRV_EXE}" -spirv -fspv-target-env=vulkan1.3 -T ${profile} -E ${entry} -Fh ${out} -Vn ${varname}
                -O3 -HV 2021 -Zpr -fvk-use-dx-layout -fspv-use-unknown-image-format
                -fvk-bind-resource-heap 0 1 -fvk-b-shift 0 0 -fvk-t-shift 2 0 -fvk-s-shift 4 0
                -I ${CMAKE_CURRENT_SOURCE_DIR}/dxr/shaders ${ARGN}
                ${CMAKE_CURRENT_SOURCE_DIR}/${src}
        DEPENDS ${src} dxr/shaders/rt_shared.hlsli dxr/shaders/rt_common.hlsli dxr/shaders/view.hlsli dxr/shaders/flame_common.hlsli
        COMMENT "DXC SPIR-V ${src} (${profile} ${entry}${ARGN})"
        VERBATIM)
      set(SPIRV_HEADERS ${SPIRV_HEADERS} ${out} PARENT_SCOPE)
    endfunction()
    add_spirv_shader(vk_pathtrace_spv    dxr/shaders/pathtrace.hlsl cs_6_6 main         g_vk_pathtrace -D RT_INLINE=1)
    add_spirv_shader(vk_raster_shade_spv dxr/shaders/pathtrace.hlsl cs_6_6 main         g_vk_raster_shade -D RT_INLINE=1 -D RT_RASTER=1)
    add_spirv_shader(vk_raster_final_spv dxr/shaders/pathtrace.hlsl cs_6_6 main         g_vk_raster_final -D RT_INLINE=1 -D RT_RASTER=1 -D RT_RASTER_FINAL=1)
    add_spirv_shader(vk_denoise_spv      dxr/shaders/denoise.hlsl   cs_6_6 main         g_vk_denoise)
    add_spirv_shader(vk_composite_spv    dxr/shaders/composite.hlsl cs_6_6 main         g_vk_composite)
    add_spirv_shader(vk_picture_spv      dxr/shaders/picture.hlsl   cs_6_6 main         g_vk_picture)
    add_spirv_shader(vk_fg_spv           dxr/shaders/fg.hlsl        cs_6_6 main         g_vk_fg)
    add_spirv_shader(vk_raster_vs_spv    dxr/shaders/raster.hlsl    vs_6_6 raster_vs    g_vk_raster_vs -fvk-invert-y)
    add_spirv_shader(vk_raster_ps_spv    dxr/shaders/raster.hlsl    ps_6_6 raster_ps    g_vk_raster_ps)
    add_spirv_shader(vk_raster_alpha_ps_spv dxr/shaders/raster.hlsl ps_6_6 raster_alpha_ps g_vk_raster_alpha_ps)
    add_spirv_shader(vk_billboard_ps_spv dxr/shaders/raster.hlsl    ps_6_6 billboard_ps g_vk_billboard_ps)
    add_spirv_shader(vk_flame_vs_spv     dxr/shaders/flame.hlsl     vs_6_6 flame_vs     g_vk_flame_vs -fvk-invert-y)
    add_spirv_shader(vk_flame_ps_spv     dxr/shaders/flame.hlsl     ps_6_6 flame_ps     g_vk_flame_ps)
    add_spirv_shader(vk_flame_resolve_spv dxr/shaders/flame.hlsl    cs_6_6 main         g_vk_flame_resolve -D FLAME_RESOLVE=1)
    list(APPEND ALL_SOURCES vk/vk_backend.cpp ${SPIRV_HEADERS})
    list(APPEND EXTRA_DEFS RTQUAKE_HAS_VULKAN)
  else()
    message(WARNING "no Vulkan SDK (VULKAN_SDK with its dxc): the Vulkan backend is not built")
  endif()
endif()

# ---------------------------------------------------------------------------
if(NOT RTQUAKE_ARM64)
  list(APPEND ALL_SOURCES d_soft_avx512.c)
  list(APPEND EXTRA_DEFS RTQUAKE_SOFT_AVX512)
  set_source_files_properties(d_soft_avx512.c PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
endif()

add_executable(rtquake WIN32 ${ALL_SOURCES})

option(RTQUAKE_SOFT_TESTS "Build classic rasterizer depth-kernel checks" OFF)
if(RTQUAKE_SOFT_TESTS)
  enable_testing()
  add_executable(soft_depth_test tests/soft_depth_test.c d_soft_z.c)
  target_include_directories(soft_depth_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  if(NOT RTQUAKE_ARM64)
    target_sources(soft_depth_test PRIVATE d_soft_avx512.c)
    target_compile_definitions(soft_depth_test PRIVATE RTQUAKE_SOFT_AVX512)
  endif()
  add_test(NAME soft_depth_exact COMMAND soft_depth_test)
  add_executable(soft_depth_scalar_test tests/soft_depth_test.c d_soft_z.c)
  target_include_directories(soft_depth_scalar_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME soft_depth_scalar_fallback COMMAND soft_depth_scalar_test)
endif()

target_include_directories(rtquake PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
option(RTQUAKE_DENOISE_TESTS "Build denoiser shadow-preservation regression" OFF)
if(RTQUAKE_DENOISE_TESTS)
  enable_testing()
  add_executable(denoise_shadow_test tests/denoise_shadow_test.c)
  target_include_directories(denoise_shadow_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_definitions(denoise_shadow_test PRIVATE _CRT_SECURE_NO_WARNINGS)
  add_test(NAME denoise_shadow_preservation COMMAND denoise_shadow_test)
endif()
if(RTQUAKE_DXR)
  target_include_directories(rtquake PRIVATE ${SHADER_OUT_DIR})
endif()
target_compile_definitions(rtquake PRIVATE
  WIN32 _WINDOWS RTQUAKE _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_WARNINGS
  _WINSOCK_DEPRECATED_NO_WARNINGS NOMINMAX ${EXTRA_DEFS})
target_compile_options(rtquake PRIVATE
  /W3 /wd4996 /wd4244 /wd4305 /wd4018 /wd4101 /wd4133 /wd4311 /wd4312 /wd4047 /wd4024
  /wd4267 /wd4002 /wd4090 /wd4013 /wd4716 /wd4700 /wd4113 /wd4142 /wd4068 /wd4098 /wd4273
  /wd4473 /wd4477 /wd4474 /wd4245 /wd4146 /wd4334 /wd4293 /wd4553 /wd4554 /wd4129 /wd4020
  /wd4056 /wd4756 /wd4029 /wd4028 /wd4005 /wd4076 /wd4255 /wd4701 /wd4703 /wd4310 /wd4022
  /Zi /Oi /Gy ${ARCH_OPTIONS}
  $<$<CONFIG:Release>:/O2>)
target_link_options(rtquake PRIVATE /DEBUG /SUBSYSTEM:WINDOWS /STACK:16777216)
target_link_libraries(rtquake PRIVATE winmm user32 gdi32 ws2_32 dxguid dsound dinput8
  comctl32 advapi32 shell32 ole32 synchronization dbghelp)
if(RTQUAKE_DXR)
  target_link_libraries(rtquake PRIVATE d3d12 dxgi)
endif()
if(RTQUAKE_HAS_VULKAN)
  target_include_directories(rtquake PRIVATE ${Vulkan_INCLUDE_DIRS})
  target_link_libraries(rtquake PRIVATE ${Vulkan_LIBRARY} delayimp)
  target_link_options(rtquake PRIVATE /DELAYLOAD:vulkan-1.dll)
endif()

if(RTQUAKE_ARM64)
  # whole program optimization (/GL + /LTCG): inlines the small math helpers
  # across files; measured 2.5% faster CPU tracing on a Snapdragon X2 Elite
  set_property(TARGET rtquake PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
endif()

set_target_properties(rtquake PROPERTIES
  OUTPUT_NAME ${RTQUAKE_OUTPUT_NAME}
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../..
  RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_SOURCE_DIR}/../..
  RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_SOURCE_DIR}/../..)

# ---------------------------------------------------------------------------
# Optional libraries that are kept outside this repository (the neural rendering
# providers of rt_nr): where their files are laid over the tree, cmake/extras.cmake
# adds their targets.  Without it the build is complete as it is.
# ---------------------------------------------------------------------------
include(cmake/extras.cmake OPTIONAL)
