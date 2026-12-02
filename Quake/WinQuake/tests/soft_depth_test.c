/* GPL-2.0-or-later. Exactness and write-boundary checks for depth SIMD. */
#include "d_soft_z.h"
#include <stdio.h>
#include <string.h>

int main (void)
{
    short actual[4096 + 64], expected[4096 + 64];
    static const uint32_t starts[] = {0, 0xffffffffu, 0x80000000u, 0x7fffffffu, 0x12345678u};
    static const uint32_t steps[] = {0, 1, 0xffffffffu, 65536, 0xffff0000u, 0x76543210u};
    int count, offset, a, b, i, simd;
    int have = D_SoftHasAVX512 ();
    unsigned cases = 0;
    for (simd = -1; simd <= have; ++simd)
    for (count = 0; count <= 4096; count = count < 70 ? count + 1 : count + 37)
    for (offset = 0; offset < 32; ++offset)
    for (a = 0; a < 5; ++a)
    for (b = 0; b < 6; ++b)
    {
        d_soft_zfill_fn fn = D_SoftZScalar;
        if (simd < 0) fn = D_SoftZLegacy;
#ifdef RTQUAKE_SOFT_AVX512
        if (simd > 0) fn = D_SoftZAVX512;
#endif
        memset (actual, 0x5a, sizeof(actual));
        memset (expected, 0x5a, sizeof(expected));
        /* Independent per-pixel formula, including modulo-2^32 overflow. */
        for (i = 0; i < count; ++i)
        {
            expected[offset+i] = (short)((starts[a] + (uint32_t)i * steps[b]) >> 16);
            /* Original D_DrawZSpans packed pairs sign-extend the first
             * pixel into the second when that first depth is negative. */
            if (simd < 0)
            {
                int first = ((uintptr_t)(actual + offset) & 2) ? 1 : 0;
                if (i > first && ((i - first) & 1)
                    && ((starts[a] + (uint32_t)(i - 1) * steps[b]) & 0x80000000u))
                    expected[offset+i] = (short)0xffff;
            }
        }
        fn (actual + offset, count, starts[a], steps[b]);
        if (memcmp (actual, expected, sizeof(actual)))
        {
            printf ("FAIL simd=%d count=%d offset=%d start=%u step=%u\n", simd, count, offset, starts[a], steps[b]);
            return 1;
        }
        ++cases;
    }
    printf ("PASS %u depth cases; AVX-512 %s\n", cases, have ? "tested" : "unavailable (scalar fallback tested)");
    return 0;
}
