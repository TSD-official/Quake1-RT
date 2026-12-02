/* GPL-2.0-or-later. Exact fixed-point depth span kernels. */
#ifndef D_SOFT_Z_H
#define D_SOFT_Z_H
#include <stdint.h>
typedef void (*d_soft_zfill_fn)(short *, int, uint32_t, uint32_t);
void D_SoftZScalar (short *dst, int count, uint32_t z, uint32_t step);
void D_SoftZLegacy (short *dst, int count, uint32_t z, uint32_t step);
int D_SoftHasAVX512 (void);
#ifdef RTQUAKE_SOFT_AVX512
void D_SoftZAVX512 (short *dst, int count, uint32_t z, uint32_t step);
#endif
extern d_soft_zfill_fn d_soft_zfill;
#endif
