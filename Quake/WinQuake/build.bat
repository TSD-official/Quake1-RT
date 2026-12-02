@echo off
rem RTQuake build script: configures (Ninja, MSVC x64) and builds into .\build, output in ..\.. (the workspace root)
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d %~dp0
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release %*
if errorlevel 1 exit /b 1
ninja -C build
exit /b %errorlevel%
