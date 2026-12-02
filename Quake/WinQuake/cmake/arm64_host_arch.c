/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// arm64_host_arch.c -- configure-time probe for RTQUAKE_ARM_ARCH=native.
//
// Prints the highest ARM architecture level that the instruction set
// extensions Windows reports for the processor of the build machine prove,
// followed by the SIMD extensions in parentheses, for example
// "armv9.2 (NEON dotprod SVE2 SME)".  CMakeLists.txt passes the level to the
// compiler as /arch:<level>.  Only extensions that cannot exist below a level
// count, so the result may be lower than the real level, never higher.

#include <windows.h>
#include <stdio.h>
#include <string.h>

// processor features newer than some SDK headers
#ifndef PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE	43
#endif
#ifndef PF_ARM_V83_JSCVT_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V83_JSCVT_INSTRUCTIONS_AVAILABLE	44
#endif
#ifndef PF_ARM_V83_LRCPC_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V83_LRCPC_INSTRUCTIONS_AVAILABLE	45
#endif
#ifndef PF_ARM_SVE_INSTRUCTIONS_AVAILABLE
#define PF_ARM_SVE_INSTRUCTIONS_AVAILABLE		46
#endif
#ifndef PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE
#define PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE		47
#endif
#ifndef PF_ARM_LSE2_AVAILABLE
#define PF_ARM_LSE2_AVAILABLE					62
#endif
#ifndef PF_ARM_SME_INSTRUCTIONS_AVAILABLE
#define PF_ARM_SME_INSTRUCTIONS_AVAILABLE		70
#endif

static int has (DWORD feature)
{
	return IsProcessorFeaturePresent (feature) != 0;
}

int main (void)
{
	const char	*level = "armv8.0";
	char		simd[64] = "NEON";
	int			lse = has (PF_ARM_V81_ATOMIC_INSTRUCTIONS_AVAILABLE);
	int			dotprod = has (PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE);
	int			v83 = has (PF_ARM_V83_JSCVT_INSTRUCTIONS_AVAILABLE) && has (PF_ARM_V83_LRCPC_INSTRUCTIONS_AVAILABLE);
	int			lse2 = has (PF_ARM_LSE2_AVAILABLE);
	int			sve = has (PF_ARM_SVE_INSTRUCTIONS_AVAILABLE);
	int			sve2 = has (PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE);
	int			sme = has (PF_ARM_SME_INSTRUCTIONS_AVAILABLE);

	// every level includes the previous one, so stop at the first gap
	if (lse)
	{
		level = "armv8.1";
		if (dotprod)
		{
			level = "armv8.2";
			if (v83)
			{
				level = "armv8.3";
				if (lse2)
				{
					level = "armv8.4";
					// SVE2 came with ARMv9.0, SME only exists from ARMv9.2 on
					if (sve2)
						level = sme ? "armv9.2" : "armv9.0";
				}
			}
		}
	}

	if (dotprod) strcat (simd, " dotprod");
	if (sve2) strcat (simd, " SVE2");
	else if (sve) strcat (simd, " SVE");
	if (sme) strcat (simd, " SME");
	printf ("%s (%s)\n", level, simd);
	return 0;
}
