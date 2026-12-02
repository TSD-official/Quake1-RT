/* GPL-2.0-or-later. Isolated ISA: entered only after CPUID and XGETBV. */
#include "d_soft_z.h"
#include <immintrin.h>
void D_SoftZAVX512 (short *dst, int count, uint32_t z, uint32_t step)
{
    if (count >= 16)
    {
        const __m512i lane = _mm512_setr_epi32 (0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
        __m512i value = _mm512_add_epi32 (_mm512_set1_epi32 ((int)z),
            _mm512_mullo_epi32 (lane, _mm512_set1_epi32 ((int)step)));
        const __m512i advance = _mm512_set1_epi32 ((int)(step * 16u));
        do {
            _mm256_storeu_si256 ((__m256i *)dst, _mm512_cvtepi32_epi16 (_mm512_srli_epi32 (value, 16)));
            value = _mm512_add_epi32 (value, advance);
            dst += 16; count -= 16; z += step * 16u;
        } while (count >= 16);
    }
    while (count-- > 0) { *dst++ = (short)(z >> 16); z += step; }
}
