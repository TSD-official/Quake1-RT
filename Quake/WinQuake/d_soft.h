/* GPL-2.0-or-later. Private software rasterizer jobs; include after d_local.h. */
#ifndef D_SOFT_H
#define D_SOFT_H
#include "d_soft_z.h"
typedef struct {
    pixel_t *cacheblock, *d_viewbuffer;
    int cachewidth, screenwidth;
    float d_sdivzstepu, d_tdivzstepu, d_zistepu;
    float d_sdivzstepv, d_tdivzstepv, d_zistepv;
    float d_sdivzorigin, d_tdivzorigin, d_ziorigin;
    fixed16_t sadjust, tadjust, bbextents, bbextentt;
    short *zbuffer;
    unsigned zwidth;
} d_softstate_t;
void D_SoftInit (void);
void D_SoftSetup (void);
void D_SoftFlush (void);
void D_SoftDepth (espan_t *spans);
qboolean D_SoftQueue (espan_t *spans);
void D_SoftTexture (const d_softstate_t *state, espan_t *spans);
/* RTQuake: whether a queued job reads memory in [lo, hi) (a surface cache entry that is
 * about to be rebuilt or evicted, D_CacheSurface); only then do the jobs have to be
 * finished first. */
qboolean D_SoftPending (const void *lo, const void *hi);
/* d_surf.c: the memory D_SCAlloc (size) would take, worked out without taking it */
void D_SCAllocRange (int size, byte **lo, byte **hi);
#endif
