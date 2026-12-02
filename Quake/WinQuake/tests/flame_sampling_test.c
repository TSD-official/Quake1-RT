/* GPL-2.0-or-later. Compare the production emitter estimator to independent
 * quadrature; exercise unequal tessellation, world transforms and both sides.
 * From WinQuake on macOS:
 * clang -O2 -ffunction-sections -fdata-sections -fcommon -I. -Irt \
 *   tests/flame_sampling_test.c rt/rt_scene.c rt/rt_material.c \
 *   rt/rt_lights.c rt/rt_image.c -Wl,-dead_strip -lm -o /tmp/flame_sampling_test
 */
#include "../rt/rt_integrator.c"

cvar_t rt_emissive = {.value = 1}, rt_texfilter = {.value = 0};
cvar_t rt_softshadows = {.value = 1}, rt_lightscale = {.value = 1};
cvar_t rt_falloff = {.value = 0};

static double reference (double extent, double height)
{
    double sum = 0, step = 2 * extent / 400;
    int x, y;
    for (y=0; y<400; y++) for (x=0; x<400; x++)
    {
        double px = -extent + (x + .5) * step;
        double py = -extent + (y + .5) * step;
        double r2 = px*px + py*py + height*height;
        sum += height*height / (3.141592653589793 * r2*r2) * step*step;
    }
    return sum;
}

static double estimate (rt_light_t *light, shade_t *sh)
{
    rt_rng_t rng = {12345678, 12345};
    double sum = 0;
    int i;
    for (i=0; i<300000; i++)
    {
        float rad[3], dir[3], dist;
        if (eval_light (light, sh, &rng, 1, rad, dir, &dist)) sum += rad[0];
    }
    return sum / 300000;
}

int main (void)
{
    rt_vertex_t vertices[5] = {0};
    rt_tri_t triangles[4] = {0};
    rt_mesh_t mesh = {0};
    rt_light_t light = {0};
    shade_t sh = {0};
    unsigned texel = 0xfeffffffu;
    const float corners[5][2] = {{-1,-1},{1,-1},{1,1},{-1,1},{.8f,.7f}};
    int i, mode;
    RT_MaterialsInit ();
    mesh.verts = vertices; mesh.tris = triangles; mesh.numtris = 2;
    rt_scene.meshes[0] = &mesh;
    rt_scene.insts[0].mesh = 0;
    rt_scene.insts[0].skin = 0;
    rt_scene.mats[0].rgba = &texel;
    rt_scene.mats[0].width = rt_scene.mats[0].height = 1;
    rt_scene.mats[0].emissive_scale = 1;
    for (i=0; i<3; i++) rt_scene.mats[0].emissive_color[i] = 1;
    light.type = RT_LIGHT_FLAME; light.tri = 0;
    for (i=0; i<5; i++) { vertices[i].pos[0] = corners[i][0]; vertices[i].pos[1] = corners[i][1]; }
    for (mode=0; mode<4; mode++)
    {
        double expected, actual;
        float scale = mode == 2 ? 2 : 1;
        float side = mode == 3 ? -1 : 1;
        for (i=0; i<3; i++) rt_scene.insts[0].xform[i][i] = scale;
        rt_scene.insts[0].xform[0][3] = sh.pos[0] = 37;
        rt_scene.insts[0].xform[1][3] = sh.pos[1] = -11;
        rt_scene.insts[0].xform[2][3] = 8;
        sh.pos[2] = 8 + side * 10; sh.n[2] = -side;
        if (mode == 0)
        {
            triangles[0].v[0]=0; triangles[0].v[1]=1; triangles[0].v[2]=2;
            triangles[1].v[0]=0; triangles[1].v[1]=2; triangles[1].v[2]=3;
        }
        else
        {
            mesh.numtris = 4;
            for (i=0; i<4; i++) { triangles[i].v[0]=i; triangles[i].v[1]=(i+1)%4; triangles[i].v[2]=4; }
        }
        expected = reference (scale, 10);
        actual = estimate (&light, &sh);
        if (fabs(actual / expected - 1) > .012)
        {
            printf ("FAIL mode %d: %.8f vs quadrature %.8f\n", mode, actual, expected);
            return 1;
        }
    }
    light.style = 1; rt_scene.lightstyle[1] = .25f;
    if (fabs(estimate (&light, &sh) / reference (1, 10) - .25) > .004) return 2;
    texel = 0xffffffffu;
    if (estimate (&light, &sh) != 0) return 3;
    texel = 0xfeffffffu;
    for (i=0; i<5; i++) memset(vertices[i].pos, 0, sizeof(vertices[i].pos));
    if (estimate (&light, &sh) != 0) return 4;
    puts ("PASS: area/PDF, unequal tessellation, transforms, two-sided emission, styles, dark texels, degenerate poses");
    return 0;
}
