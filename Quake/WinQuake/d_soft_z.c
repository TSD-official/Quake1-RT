/* GPL-2.0-or-later. Baseline ISA only: safe before runtime CPU detection. */
#include "d_soft_z.h"
#ifdef RTQUAKE_SOFT_AVX512
#include <intrin.h>
#endif
d_soft_zfill_fn d_soft_zfill = D_SoftZScalar;
void D_SoftZScalar (short *dst, int count, uint32_t z, uint32_t step)
{
    int i;
    for (i = 0; i < count; ++i, z += step)
        dst[i] = (short)(z >> 16);
}
/* Preserve even the original packed-pair behavior for negative/sentinel
 * depths: the first signed shift sign-extends into the second pixel. */
void D_SoftZLegacy (short *dst, int count, uint32_t z, uint32_t step)
{
    if (count > 0 && ((uintptr_t)dst & 2))
    {
        *dst++ = (short)(z >> 16); z += step; --count;
    }
    while (count >= 2)
    {
        uint32_t pair = (uint32_t)((int32_t)z >> 16);
        z += step;
        pair |= z & 0xffff0000u;
        z += step;
        dst[0] = (short)pair; dst[1] = (short)(pair >> 16);
        dst += 2; count -= 2;
    }
    if (count) *dst = (short)(z >> 16);
}
int D_SoftHasAVX512 (void)
{
#ifdef RTQUAKE_SOFT_AVX512
    int info[4];
    __cpuid (info, 0);
    if (info[0] < 7) return 0;
    __cpuid (info, 1);
    if ((info[2] & ((1 << 27) | (1 << 28))) != ((1 << 27) | (1 << 28))) return 0;
    if ((_xgetbv (0) & 0xe6) != 0xe6) return 0;
    __cpuidex (info, 7, 0);
    /* Require the full MSVC /arch:AVX512 feature set, including AVX2. */
    return (info[1] & ((1u << 5) | (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31)))
        == ((1u << 5) | (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31));
#else
    return 0;
#endif
}
