@echo off
rem RTQuake ARM64 build script: configures (Ninja, MSVC ARM64) and builds into .\build-arm64,
rem output in ..\.. (the workspace root): rtquake-arm64.exe, next to the x64 rtquake.exe.
rem
rem   build_arm64.bat                              NEON build for every Windows 11 ARM64 processor
rem   build_arm64.bat -DRTQUAKE_ARM_ARCH=native    additionally tuned for the processor of this machine
rem   build_arm64.bat -DRTQUAKE_ARM_ARCH=armv8.7   explicit architecture level (armv8.0 ... armv9.4)
rem   build_arm64.bat -DRTQUAKE_DXR=OFF            CPU tracer only, no D3D12 dependency
rem
rem build_arm64ec.bat calls this script with RTQUAKE_ARM64_VARIANT=ec: the same compiler with /arm64EC,
rem build tree .\build-arm64ec, output rtquake-arm64ec.exe (ARM64 code that can load x64 DLLs).
rem
rem The MSVC ARM64 environment is taken from the first of:
rem   1. the current shell, if it already is an ARM64 developer prompt
rem   2. %RTQUAKE_ARM64_ENV%, a script that sets up cl, link and the Windows SDK for ARM64
rem   3. a portable MSVC in %LOCALAPPDATA%\Programs\MSVC (devenv-arm64.cmd)
rem   4. Visual Studio 2022 with the ARM64 build tools (vcvarsall.bat; native on an
rem      ARM64 machine, the x64 hosted cross compiler elsewhere)
setlocal
cd /d "%~dp0"

if /i not "%VSCMD_ARG_TGT_ARCH%"=="arm64" goto find_env
where cl >nul 2>nul
if not errorlevel 1 goto have_env

:find_env
if not defined RTQUAKE_ARM64_ENV goto try_portable
if not exist "%RTQUAKE_ARM64_ENV%" goto try_portable
call "%RTQUAKE_ARM64_ENV%" >nul
goto check_env

:try_portable
if not exist "%LOCALAPPDATA%\Programs\MSVC\devenv-arm64.cmd" goto try_vs
call "%LOCALAPPDATA%\Programs\MSVC\devenv-arm64.cmd" >nul
goto check_env

:try_vs
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSINSTALL="
if not exist "%VSWHERE%" goto no_env
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.ARM64 -property installationPath`) do set "VSINSTALL=%%i"
if not defined VSINSTALL goto no_env
set "VCVARS_ARCH=x64_arm64"
if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" set "VCVARS_ARCH=arm64"
call "%VSINSTALL%\VC\Auxiliary\Build\vcvarsall.bat" %VCVARS_ARCH% >nul
goto check_env

:no_env
echo build_arm64: no MSVC ARM64 toolchain found.
echo   Install the Visual Studio 2022 Build Tools with "MSVC ARM64/ARM64EC build tools" and a
echo   Windows 11 SDK, or point RTQUAKE_ARM64_ENV at a script that sets up the environment.
exit /b 1

:check_env
where cl >nul 2>nul
if errorlevel 1 goto no_env

:have_env
where cmake >nul 2>nul
if errorlevel 1 echo build_arm64: cmake not found on PATH (CMake 3.20 or newer is required)& exit /b 1
where ninja >nul 2>nul
if errorlevel 1 echo build_arm64: ninja not found on PATH& exit /b 1

set "BUILD_DIR=build-arm64"
set "OUT_NAME=rtquake-arm64.exe"
if /i not "%RTQUAKE_ARM64_VARIANT%"=="ec" goto configure
set "BUILD_DIR=build-arm64ec"
set "OUT_NAME=rtquake-arm64ec.exe"
rem CMake takes its initial compiler flags from CFLAGS / CXXFLAGS and recognizes the target (ARM64EC,
rem link /machine:arm64ec) from them; they only count when the build tree is configured for the first time
set "CFLAGS=/arm64EC %CFLAGS%"
set "CXXFLAGS=/arm64EC %CXXFLAGS%"

:configure
cmake -S . -B %BUILD_DIR% -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl %*
if errorlevel 1 exit /b 1
cmake --build %BUILD_DIR%
if errorlevel 1 exit /b 1
for %%i in ("%~dp0..\..\%OUT_NAME%") do echo built %%~fi
exit /b 0
