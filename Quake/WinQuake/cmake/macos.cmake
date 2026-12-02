# RTQuake on macOS (Apple silicon): the engine, the CPU tracer with the NEON
# kernels, and the Metal backend in place of the Direct3D 12 one.  Included by
# CMakeLists.txt when the build machine is a Mac; build_mac.sh runs it.
#
#   rtquake-mac     the game, written next to the Windows executables (../..)

enable_language(OBJC OBJCXX)

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  message(FATAL_ERROR "The macOS build of RTQuake is for Apple silicon (NEON kernels, Metal ray tracing); this is ${CMAKE_SYSTEM_PROCESSOR}.")
endif()

option(RTQUAKE_RT    "Build the CPU ray/path tracer" ON)
option(RTQUAKE_METAL "Build the Metal backend (required: it presents every frame of the macOS build)" ON)
# -mcpu=native: the instruction set of the build machine's processor instead of
# the baseline of Apple silicon (apple-m1)
option(RTQUAKE_NATIVE "Tune for the processor of the build machine" OFF)

set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Oldest macOS the executable runs on")

# ---------------------------------------------------------------------------
# Engine (WinQuake software renderer core) with the macOS platform code
# ---------------------------------------------------------------------------
set(ENGINE_SOURCES
  chase.c cl_demo.c cl_input.c cl_main.c cl_parse.c cl_tent.c cmd.c common.c
  console.c crc.c cvar.c
  d_edge.c d_fill.c d_init.c d_modech.c d_part.c d_polyse.c d_scan.c d_sky.c d_sprite.c
  d_surf.c d_vars.c d_zpoint.c d_soft.c d_soft_texture.c d_soft_z.c draw.c
  host.c host_cmd.c keys.c mathlib.c menu.c model.c
  net_dgrm.c net_loop.c net_main.c net_vcr.c net_bsd.c net_udp.c
  nonintel.c pr_cmds.c pr_edict.c pr_exec.c
  r_aclip.c r_alias.c r_bsp.c r_draw.c r_edge.c r_efrag.c r_light.c r_main.c r_misc.c
  r_part.c r_sky.c r_sprite.c r_surf.c r_vars.c
  sbar.c screen.c snd_dma.c snd_mem.c snd_mix.c
  sv_main.c sv_move.c sv_phys.c sv_user.c vid_menu.c vid_rt.c view.c wad.c world.c zone.c
  cd_null.c
  mac/sys_mac.m mac/vid_mac.m mac/snd_mac.c
)

set(ALL_SOURCES ${ENGINE_SOURCES})
set(EXTRA_DEFS)

# ---------------------------------------------------------------------------
# Ray tracing / path tracing subsystem (CPU, NEON)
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
  )
  # one kernel set: NEON with fused multiply-add is part of the ARM64 baseline
  set(RT_KERNEL_NEON rt/gen_rt_kernels_neon.c)
  file(WRITE ${CMAKE_CURRENT_SOURCE_DIR}/${RT_KERNEL_NEON} "#define RT_ISA_NEON 1\n#include \"rt_kernels.c\"\n")
  # what /fp:fast is to the MSVC builds
  set_source_files_properties(${RT_KERNEL_NEON} rt/rt_integrator.c rt/rt_denoise.c rt/rt_bvh.c rt/rt_scene.c
    PROPERTIES COMPILE_OPTIONS "-ffast-math;-fno-finite-math-only")
  list(APPEND ALL_SOURCES ${RT_SOURCES} ${RT_KERNEL_NEON})
  list(APPEND EXTRA_DEFS RTQUAKE_HAS_RT)
endif()

# ---------------------------------------------------------------------------
# Metal backend (ray tracing, denoiser, composite, neural rendering, frame
# generation, presentation).  It implements the interface of the Direct3D 12
# backend (the DXR_ functions of rt/rt_local.h), so RTQUAKE_HAS_DXR is defined.
# ---------------------------------------------------------------------------
set(SHADER_OUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/shaders)
if(RTQUAKE_METAL)
  file(MAKE_DIRECTORY ${SHADER_OUT_DIR})
  set(MTL_SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/mtl/shaders)
  set(MTL_SHADER_HEADERS ${MTL_SHADER_DIR}/rt_shared.h ${MTL_SHADER_DIR}/rt_common.h)
  set(MTL_AIRS)
  # the shaders are compiled with the Metal toolchain of Xcode and embedded as one library
  foreach(name pathtrace denoise composite prep fg)
    set(air ${SHADER_OUT_DIR}/${name}.air)
    add_custom_command(
      OUTPUT ${air}
      COMMAND xcrun -sdk macosx metal -c -O2 -ffast-math -Wno-unused-variable -I ${MTL_SHADER_DIR}
              -o ${air} ${MTL_SHADER_DIR}/${name}.metal
      DEPENDS ${MTL_SHADER_DIR}/${name}.metal ${MTL_SHADER_HEADERS}
      COMMENT "Metal ${name}.metal"
      VERBATIM)
    list(APPEND MTL_AIRS ${air})
  endforeach()
  set(MTL_LIB ${SHADER_OUT_DIR}/rtquake.metallib)
  set(MTL_LIB_HEADER ${SHADER_OUT_DIR}/rtquake_metallib.h)
  add_custom_command(
    OUTPUT ${MTL_LIB}
    COMMAND xcrun -sdk macosx metallib -o ${MTL_LIB} ${MTL_AIRS}
    DEPENDS ${MTL_AIRS}
    COMMENT "Metal library rtquake.metallib"
    VERBATIM)
  add_custom_command(
    OUTPUT ${MTL_LIB_HEADER}
    COMMAND xxd -i -n g_rtquake_metallib ${MTL_LIB} ${MTL_LIB_HEADER}
    DEPENDS ${MTL_LIB}
    COMMENT "Embedding rtquake.metallib"
    VERBATIM)
  list(APPEND ALL_SOURCES mtl/mtl_backend.mm ${MTL_LIB_HEADER})
  list(APPEND EXTRA_DEFS RTQUAKE_HAS_DXR RTQUAKE_METAL)
endif()

# ---------------------------------------------------------------------------
add_executable(rtquake ${ALL_SOURCES})

target_include_directories(rtquake PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/mac)
if(RTQUAKE_METAL)
  target_include_directories(rtquake PRIVATE ${SHADER_OUT_DIR})
endif()
target_compile_definitions(rtquake PRIVATE RTQUAKE ${EXTRA_DEFS})

# The engine is 1996 C: type punning everywhere, signed overflow in the fixed
# point code, pointers compared and converted freely.  The warnings the MSVC
# builds switch off are off here too; a call of an undeclared function stays an
# error, because on Apple silicon a variadic function called without its
# prototype gets its arguments in the wrong place.
set(RTQUAKE_C_WARNINGS
  -Wno-pointer-sign -Wno-dangling-else -Wno-parentheses -Wno-switch -Wno-unused-value
  -Wno-missing-braces -Wno-format -Wno-format-security -Wno-shift-negative-value -Wno-shift-overflow
  -Wno-deprecated-non-prototype -Wno-strict-prototypes -Wno-comment -Wno-unused-but-set-variable
  -Wno-constant-conversion -Wno-logical-op-parentheses -Wno-bitwise-op-parentheses
  -Wno-pointer-to-int-cast -Wno-int-to-pointer-cast -Wno-void-pointer-to-int-cast
  -Wno-tautological-constant-out-of-range-compare -Wno-tautological-pointer-compare
  -Wno-implicit-const-int-float-conversion -Wno-absolute-value -Wno-deprecated-declarations
  -Wno-empty-body -Wno-unused-variable -Wno-unused-function -Wno-sometimes-uninitialized
  -Wno-incompatible-pointer-types-discards-qualifiers -Wno-self-assign -Wno-string-plus-int
  -Wno-return-type -Wno-extra-tokens -Wno-newline-eof -Wno-main-return-type -Wno-trigraphs
  -Wno-error=incompatible-pointer-types -Wno-error=int-conversion
  -Wno-error=incompatible-function-pointer-types -Wno-error=return-mismatch)
target_compile_options(rtquake PRIVATE
  -g -fno-strict-aliasing -fwrapv -fcommon
  $<$<COMPILE_LANGUAGE:C,OBJC>:${RTQUAKE_C_WARNINGS}>
  $<$<COMPILE_LANGUAGE:CXX,OBJCXX>:-Wno-deprecated-declarations>
  $<$<COMPILE_LANGUAGE:OBJC,OBJCXX>:-fobjc-arc>
  $<$<CONFIG:Release>:-O2>)
if(RTQUAKE_NATIVE)
  target_compile_options(rtquake PRIVATE -mcpu=native)
endif()

target_link_libraries(rtquake PRIVATE
  "-framework Cocoa" "-framework QuartzCore" "-framework Metal" "-framework MetalFX" "-framework IOSurface"
  "-framework AudioToolbox" "-framework CoreAudio" "-framework Carbon" "-framework CoreGraphics")
# the original code keeps a megabyte and more of locals in a few frames
set(RTQUAKE_STACK_SIZE 0x1000000)
target_link_options(rtquake PRIVATE -Wl,-stack_size,${RTQUAKE_STACK_SIZE})
# (R_RenderView's stack check allows what this stack has room for, see r_main.c)
target_compile_definitions(rtquake PRIVATE RTQUAKE_STACK_SIZE=${RTQUAKE_STACK_SIZE})

# whole program optimization, as in the ARM64 builds for Windows
include(CheckIPOSupported)
check_ipo_supported(RESULT RTQUAKE_IPO OUTPUT RTQUAKE_IPO_ERROR LANGUAGES C)
if(RTQUAKE_IPO)
  set_property(TARGET rtquake PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
endif()

set_target_properties(rtquake PROPERTIES
  OUTPUT_NAME rtquake-mac
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../..
  RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_SOURCE_DIR}/../..
  RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_SOURCE_DIR}/../..)
