@echo off
rem RTQuake ARM64EC build script: configures (Ninja, MSVC ARM64 with /arm64EC) and builds into
rem .\build-arm64ec, output in ..\.. (the workspace root): rtquake-arm64ec.exe.
rem
rem ARM64EC is ARM64 code (the NEON kernels of the ARM64 build) with the x64 calling convention, in a
rem process that Windows treats as x64.  Unlike rtquake-arm64.exe it can load x64 DLLs, which is what
rem rt_fsr needs on Windows on Arm: the FSR SDK's DLLs and the mods that hook them are x64 only.
rem
rem   build_arm64ec.bat                            takes the same switches as build_arm64.bat
rem
rem Needs the same toolchain as build_arm64.bat (the ARM64 libraries of MSVC and the Windows SDK
rem contain the ARM64EC objects as well).
setlocal
set "RTQUAKE_ARM64_VARIANT=ec"
call "%~dp0build_arm64.bat" %*
exit /b %errorlevel%
