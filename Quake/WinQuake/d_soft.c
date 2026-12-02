/* GPL-2.0-or-later. Batched, immutable jobs for the classic software renderer. */
#include "quakedef.h"
#include "d_local.h"
#include "d_soft.h"
#ifdef RTQUAKE_HAS_RT
/* Reuse the persistent pool; calls are synchronous and never nested. */
extern void RT_ParallelFor (int count, void (*fn)(int, int, void *), void *user);
extern int RT_ThreadCount (void);
#endif

static cvar_t r_softthreads = {"r_softthreads", "1", true};
static cvar_t r_softavx512 = {"r_softavx512", "-1", true};
static cvar_t r_softverify = {"r_softverify", "0", false};
typedef struct { d_softstate_t state; espan_t *spans; } softjob_t;
static softjob_t jobs[MAXSPANS];
static espan_t spans[MAXSPANS];
static int numjobs, numspans, pixels;
static int detected, have_avx512, auto_avx512;

/* RTQuake: the surface cache memory the queued jobs read, one range a surface (consecutive
 * jobs of a surface share it).  D_CacheSurface used to finish the queue before every cache
 * miss, which cut a frame's spans into many small batches: on the Mac (M5 Max, 1920x1080)
 * 15 % of the main thread went into those flushes, a third of it waking and waiting for the
 * workers, and most of the rest drawing batches too small to share out.  Now it finishes
 * the queue only when the entry it rebuilds, or the memory D_SCAlloc takes for a new one,
 * holds texels a queued job still reads (D_SoftPending).  With r_softverify a checksum of
 * every range is taken when it is queued and compared when the jobs run. */
typedef struct { const byte *lo, *hi; unsigned sum; } softrange_t;
static softrange_t ranges[MAXSPANS];
static int numranges;

static unsigned range_sum (const byte *lo, const byte *hi)
{
    unsigned h = 2166136261u;
    for (; lo < hi; ++lo)
        h = (h ^ *lo) * 16777619u;
    return h;
}

/* the texels a job of this state reads: s and t are clamped to the extents of the surface
 * and stepped between clamped ends (D_SoftTexture, as in D_DrawSpans8), so the last one is
 * (bbextentt >> 16) rows and (bbextents >> 16) columns in: the entry's width x height
 * texels and nothing after them.  (No margin: the next entry of the cache starts right
 * after them, and is often the one D_SCAlloc takes next.) */
static void add_range (const d_softstate_t *s)
{
    const byte *lo = (const byte *)s->cacheblock;
    const byte *hi = lo + (size_t)(s->bbextentt >> 16) * s->cachewidth + (s->bbextents >> 16) + 1;
    if (numranges && ranges[numranges - 1].lo == lo && ranges[numranges - 1].hi == hi)
        return;
    ranges[numranges].lo = lo;
    ranges[numranges].hi = hi;
    ranges[numranges].sum = r_softverify.value > 0 ? range_sum (lo, hi) : 0;
    ++numranges;
}

qboolean D_SoftPending (const void *lo, const void *hi)
{
    int i;
    for (i = 0; i < numranges; ++i)
        if ((const byte *)lo < ranges[i].hi && ranges[i].lo < (const byte *)hi)
            return true;
    return false;
}

static void snapshot (d_softstate_t *s)
{
    s->cacheblock = cacheblock; s->cachewidth = cachewidth;
    s->d_viewbuffer = d_viewbuffer; s->screenwidth = screenwidth;
    s->d_sdivzstepu = d_sdivzstepu; s->d_tdivzstepu = d_tdivzstepu; s->d_zistepu = d_zistepu;
    s->d_sdivzstepv = d_sdivzstepv; s->d_tdivzstepv = d_tdivzstepv; s->d_zistepv = d_zistepv;
    s->d_sdivzorigin = d_sdivzorigin; s->d_tdivzorigin = d_tdivzorigin; s->d_ziorigin = d_ziorigin;
    s->sadjust = sadjust; s->tadjust = tadjust; s->bbextents = bbextents; s->bbextentt = bbextentt;
    s->zbuffer = d_pzbuffer; s->zwidth = d_zwidth;
}

static void depth (const d_softstate_t *s, espan_t *span)
{
    int step = (int)(s->d_zistepu * 0x8000 * 0x10000);
    for (; span; span = span->pnext)
    {
        float du = (float)span->u, dv = (float)span->v;
        double zi = s->d_ziorigin + dv*s->d_zistepv + du*s->d_zistepu;
        int z = (int)(zi * 0x8000 * 0x10000);
        int64_t last = (int64_t)z + (int64_t)step * (span->count - 1);
        d_soft_zfill_fn fill = (z >= 0 && last >= 0 && last <= INT32_MAX) ? d_soft_zfill : D_SoftZLegacy;
        fill (s->zbuffer + s->zwidth * span->v + span->u, span->count, (uint32_t)z, (uint32_t)step);
    }
}

void D_SoftDepth (espan_t *span)
{
    d_softstate_t s;
    snapshot (&s);
    depth (&s, span);
}

static void draw_job (int index, int thread, void *user)
{
    softjob_t *j = &jobs[index];
    D_SoftTexture (&j->state, j->spans);
    depth (&j->state, j->spans);
}

/* Debug oracle: the unmodified legacy drawers render the same jobs into
 * separate buffers on the main thread. Compare only pixels these jobs own. */
static void restore (const d_softstate_t *s)
{
    cacheblock = s->cacheblock; cachewidth = s->cachewidth;
    d_viewbuffer = s->d_viewbuffer; screenwidth = s->screenwidth;
    d_sdivzstepu = s->d_sdivzstepu; d_tdivzstepu = s->d_tdivzstepu; d_zistepu = s->d_zistepu;
    d_sdivzstepv = s->d_sdivzstepv; d_tdivzstepv = s->d_tdivzstepv; d_zistepv = s->d_zistepv;
    d_sdivzorigin = s->d_sdivzorigin; d_tdivzorigin = s->d_tdivzorigin; d_ziorigin = s->d_ziorigin;
    sadjust = s->sadjust; tadjust = s->tadjust; bbextents = s->bbextents; bbextentt = s->bbextentt;
    d_pzbuffer = s->zbuffer; d_zwidth = s->zwidth;
}

static void reference (byte *color, short *z)
{
    d_softstate_t saved;
    d_soft_zfill_fn fill = d_soft_zfill;
    int i;
    snapshot (&saved);
    d_soft_zfill = D_SoftZScalar; /* D_DrawZSpans takes its original scalar path. */
    for (i = 0; i < numjobs; ++i)
    {
        restore (&jobs[i].state);
        d_viewbuffer = color; d_pzbuffer = z;
        D_DrawSpans8 (jobs[i].spans);
        D_DrawZSpans (jobs[i].spans);
    }
    restore (&saved);
    d_soft_zfill = fill;
}

void D_SoftFlush (void)
{
    int i;
    int parallel = 0;
    byte *referenceColor = NULL;
    short *referenceZ = NULL;
    if (!numjobs) return;
    if (r_softverify.value > 0)
    {
        /* the texels the jobs read are what they were when the jobs were queued */
        for (i = 0; i < numranges; ++i)
            if (range_sum (ranges[i].lo, ranges[i].hi) != ranges[i].sum)
                Sys_Error ("software verification: a queued job's surface cache entry changed before it was drawn (%p, %d bytes)",
                    (void *)ranges[i].lo, (int)(ranges[i].hi - ranges[i].lo));
        referenceColor = (byte *)malloc ((size_t)screenwidth * vid.height);
        referenceZ = (short *)malloc ((size_t)d_zwidth * vid.height * sizeof(short));
        if (!referenceColor || !referenceZ) Sys_Error ("software verification: out of memory");
        reference (referenceColor, referenceZ);
    }
#ifdef RTQUAKE_HAS_RT
    /* Small batches cost less to draw than to wake the workers. */
    if (r_softthreads.value > 0 && numjobs >= 4 && pixels >= 65536 && RT_ThreadCount () > 1)
    {
        parallel = 1;
        RT_ParallelFor (numjobs, draw_job, NULL);
    }
    else
#endif
        for (i = 0; i < numjobs; ++i) draw_job (i, 0, NULL);
    if (referenceColor)
    {
        static unsigned verified;
        static unsigned verifiedParallel;
        for (i = 0; i < numjobs; ++i)
        {
            const d_softstate_t *s = &jobs[i].state;
            espan_t *p;
            for (p = jobs[i].spans; p; p = p->pnext)
            {
                size_t c = (size_t)p->v * s->screenwidth + p->u;
                size_t z = (size_t)p->v * s->zwidth + p->u;
                if (memcmp (referenceColor + c, s->d_viewbuffer + c, p->count)
                    || memcmp (referenceZ + z, s->zbuffer + z, p->count * sizeof(short)))
                    Sys_Error ("software verification mismatch at span %d,%d (%d pixels)", p->u, p->v, p->count);
            }
        }
        free (referenceColor); free (referenceZ);
        verifiedParallel += parallel;
        if ((++verified % 100) == 0 || verified == 1)
            Con_Printf ("Software verify: %u batches (%u parallel) match legacy color and depth exactly\n", verified, verifiedParallel);
    }
    numjobs = numspans = pixels = numranges = 0;
}

qboolean D_SoftQueue (espan_t *span)
{
    d_softstate_t state;
    softjob_t *job = NULL;
    espan_t *prev = NULL;
    int chunkpixels = 0, chunkspans = 0;
#ifdef RTQUAKE_HAS_RT
    if (r_softthreads.value <= 0 || RT_ThreadCount () <= 1) return false;
#else
    return false;
#endif
    snapshot (&state);
    for (; span; span = span->pnext)
    {
        if (numspans == MAXSPANS || numjobs == MAXSPANS)
        {
            D_SoftFlush ();
            job = NULL;
        }
        if (!job || chunkpixels >= 4096 || chunkspans >= 64)
        {
            job = &jobs[numjobs++];
            job->state = state; job->spans = &spans[numspans];
            chunkpixels = chunkspans = 0; prev = NULL;
            add_range (&state);
        }
        spans[numspans] = *span;
        spans[numspans].pnext = NULL;
        if (prev) prev->pnext = &spans[numspans];
        prev = &spans[numspans++];
        chunkpixels += span->count; pixels += span->count; ++chunkspans;
    }
    return true;
}

#ifdef RTQUAKE_SOFT_AVX512
static double measure (d_soft_zfill_fn fn)
{
    short buffer[512];
    int i;
    double start = Sys_FloatTime ();
    for (i = 0; i < 8192; ++i)
    {
        fn (buffer, 32, (uint32_t)i, 876543u);
        fn (buffer, 128, (uint32_t)i, 876543u);
        fn (buffer, 512, (uint32_t)i, 876543u);
    }
    return Sys_FloatTime () - start;
}
#endif

void D_SoftSetup (void)
{
    if (!detected)
    {
        detected = 1;
        have_avx512 = D_SoftHasAVX512 ();
#ifdef RTQUAKE_SOFT_AVX512
        if (have_avx512)
        {
            int i;
            double scalar = 1e10, vector = 1e10;
            /* Best of interleaved runs limits scheduling noise at startup. */
            measure (D_SoftZScalar); measure (D_SoftZAVX512);
            for (i = 0; i < 3; ++i)
            {
                double a = measure (D_SoftZScalar), b = measure (D_SoftZAVX512);
                if (a < scalar) scalar = a;
                if (b < vector) vector = b;
            }
            auto_avx512 = vector < scalar * 0.95;
            Con_Printf ("Software depth: scalar %.3f ms, AVX-512 %.3f ms; auto selects %s\n",
                scalar * 1000, vector * 1000, auto_avx512 ? "AVX-512" : "scalar");
        }
#endif
    }
    d_soft_zfill = D_SoftZScalar;
#ifdef RTQUAKE_SOFT_AVX512
    if (have_avx512 && (r_softavx512.value > 0 || (r_softavx512.value < 0 && auto_avx512)))
        d_soft_zfill = D_SoftZAVX512;
#endif
}

void D_SoftInit (void)
{
    Cvar_RegisterVariable (&r_softthreads);
    Cvar_RegisterVariable (&r_softavx512);
    Cvar_RegisterVariable (&r_softverify);
}
