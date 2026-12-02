FFX API headers of the AMD FSR SDK
==================================

Source:  https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK, tag v2.3.0
         (FSR SDK 2.3.0), directory Kits/FidelityFX, copied unmodified with the
         SDK's directory layout so that their relative includes keep working:

           api/include/ffx_api.h
           api/include/ffx_api_types.h
           api/include/dx12/ffx_api_dx12.h
           upscalers/include/ffx_upscale.h

License: MIT (the text is at the top of every header).

Used by: dxr/dxr_backend.cpp, the "upscaler" section (cvar rt_fsr).  Nothing of
the SDK is linked in.  At run time the engine loads, from the directory of the
executable,

           amd_fidelityfx_loader_dx12.dll      (2.3.0.2740)
           amd_fidelityfx_upscaler_dx12.dll    (4.1.1.2740, loaded by the loader)

which are the signed binaries from Kits/FidelityFX/signedbin of the same tag
(amd_fidelityfx_dx12.dll of the FSR 3.1 SDK is accepted as well).  Without them
rt_fsr has no effect.  See RTQUAKE.md, "FSR upscaler".

The DLLs are x64 binaries.  On Windows on Arm they load into
rtquake-arm64ec.exe (build_arm64ec.bat) and into the emulated rtquake.exe, not
into the native rtquake-arm64.exe.
