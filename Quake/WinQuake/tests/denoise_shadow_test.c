/* GPL-2.0-or-later. A shadow on one flat surface must survive denoising.
 * Exercise the production preparation and spatial filtering directly. */
#include "../rt/rt_denoise.c"
#include <stdio.h>
const rt_kernels_t *rt_kern = NULL;
void RT_ParallelFor (int count, rt_job_fn fn, void *user)
{
    int i;
    for (i=0; i<count; ++i) fn (i, 0, user);
}

static float shadow_error (int old_variance, int uniform)
{
    rt_gbuffer_t g;
    prep_job_t prep;
    atrous_job_t a;
    int x,y,k,it;
    float error = 0;
    RT_GBufferAlloc (&g, 96, 32);
    for (y=0; y<g.h; ++y) for (x=0; x<g.w; ++x)
    {
        int i=y*g.w+x;
        float c=uniform ? 0.4f : (x>=44 && x<52 ? 0.05f : 1.0f);
        for (k=0;k<3;++k) g.history[i*4+k]=c;
        g.history[i*4+3]=32;
        g.moments[i*2]=c; g.moments[i*2+1]=c*c+0.5f;
        g.depth[i]=100; g.normal[i*3+2]=1; g.objid[i]=1;
    }
    prep.g=&g; prep.temporal=1; prep.planar=0;
    for (y=0;y<g.h;++y) prep_row (y,0,&prep);
    if (fabsf(g.tmp0[3] - 0.5f/32) > 1e-6f) { puts("FAIL temporal variance"); exit(1); }
    if (old_variance) for (x=0;x<g.w*g.h;++x) g.tmp0[x*4+3]=0.5f;
    a.g=&g; a.feedback=0;
    for (it=0;it<4;++it)
    {
        a.in=(it&1)?g.tmp1:g.tmp0; a.out=(it&1)?g.tmp0:g.tmp1; a.step=1<<it;
        for (y=0;y<g.h;++y) atrous_row(y,0,&a);
    }
    for (y=0;y<g.h;++y) for (x=44;x<52;++x)
        error += fabsf(g.tmp0[(y*g.w+x)*4] - (uniform?0.4f:0.05f));
    error /= g.h*8;
    /* Newly exposed pixels still get the existing spatial fallback. */
    g.history[3]=1; prep_row(0,0,&prep);
    if (fabsf(g.tmp0[3] - (1.0f+0.25f*(g.moments[0]*g.moments[0]+0.05f))) > 1e-5f)
        { puts("FAIL fresh history fallback"); exit(1); }
    RT_GBufferFree (&g);
    return error;
}
int main (void)
{
    float before=shadow_error(1,0), after=shadow_error(0,0), uniform=shadow_error(0,1);
    printf("Shadow mean absolute error: old %.6f, new %.6f; uniform error %.8f\n",before,after,uniform);
    if (!(after < before*0.6f && uniform < 1e-5f)) return 1;
    puts("PASS shadow preservation, constant illumination, temporal reset");
    return 0;
}
