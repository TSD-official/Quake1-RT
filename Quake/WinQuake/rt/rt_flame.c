/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_flame.c -- the fire of the torches and braziers as an animated volume (rt_flame)
//
// Quake's flames (progs/flame.mdl, flame2.mdl, MG3's flame3.mdl) are a few dozen
// triangles with a palette texture.  With rt_flame above 0 a backend that can draw
// it (the Metal, Direct3D 12 and Vulkan backends: GPU tracing and the GPU rasterizer,
// rt_gpu_flames) gets a volume instead: a closed surface of rt_flame triangles shaped
// like a flame, round below and with tongues above, that moves as fire does.  The GPU
// adds up the light the fire gives off along every ray through it
// (mtl/shaders/pathtrace.metal, flame_fragment; dxr/shaders/flame.hlsl, flame_ps):
// little at the thin edges, most through the hot core, yellow white at the base,
// orange, red at the tips.  What lies behind a flame wavers with its heat
// (rt_flame_haze, flame_resolve).  The map's light of the torch sits inside the volume,
// follows its sway and flickers with it.
//
// The surfaces are not one per flame: FLAME_SHAPES shapes of a unit flame (radius 1 at
// the widest, height 1) move every frame, each with a phase of its own, and every flame
// is one of them, turned and sized where Quake's model has its fire.

#include "rt_local.h"
#include "r_local.h"

cvar_t	rt_flame = {"rt_flame", "900", true};			// 0: Quake's model; else the triangles of the volume (300, 900, 2000)
cvar_t	rt_flame_haze = {"rt_flame_haze", "1", true};	// what lies behind a flame wavers
cvar_t	rt_flame_bright = {"rt_flame_bright", "1", true};	// the fire's light, a factor

int		rt_gpu_flames;			// the backend draws the volumes (a GPU backend sets it when it made their pipelines)

#define FLAME_SHAPES	8
#define FLAME_MAX		256			// flames placed in a frame whose light is moved with them

static rt_mesh_t	*shape_mesh[FLAME_SHAPES];
static int			shape_index[FLAME_SHAPES];
static int			shape_segs, shape_rings;
static double		shape_time = -1;

// the fire of a model's frame: the box of the triangles whose skin is fire, over all
// the poses of the frame
typedef struct
{
	model_t		*mod;
	int			frame;
	float		mins[3], maxs[3];
	qboolean	valid;
} fire_box_t;

#define FIRE_BOXES	64
static fire_box_t	fire_boxes[FIRE_BOXES];
static int			num_fire_boxes;

// a flame placed this frame, for its light
typedef struct
{
	float		base[3];		// the middle of its base
	float		height, radius;
	int			shape;
	float		phase;
} placed_t;

static placed_t	placed[FLAME_MAX];
static int		num_placed;

// the map's lights of the fire as the map has them: what the flames move and flicker
static float	(*light_base)[5];	// origin, intensity, size
static int		light_base_count;
static int		light_base_map = -1;
static qboolean	lights_moved;

//============================================================================
// smooth noise: sums of sines with frequencies that do not repeat each other
//============================================================================
static float noise1 (float x, float seed)
{
	return 0.50f * sinf (x * 1.000f + seed * 1.7f)
		+ 0.30f * sinf (x * 2.313f + seed * 4.1f + 1.3f)
		+ 0.20f * sinf (x * 4.471f + seed * 2.9f + 4.1f);
}

static float smoothstep (float a, float b, float x)
{
	float t = (x - a) / (b - a);
	if (t < 0) t = 0;
	if (t > 1) t = 1;
	return t * t * (3 - 2 * t);
}

//============================================================================
// the shapes
//============================================================================
// segments around and rings up for a count of triangles: 2 * segs * rings
static void shape_layout (int tris, int *segs, int *rings)
{
	int s, r;
	if (tris <= 300) { *segs = 10; *rings = 15; return; }		// 300
	if (tris <= 900) { *segs = 18; *rings = 25; return; }		// 900
	if (tris <= 2000) { *segs = 25; *rings = 40; return; }		// 2000
	s = (int)sqrtf (tris / 3.2f);
	if (s > 64) s = 64;
	r = tris / (2 * s);
	if (r > 160) r = 160;
	*segs = s;
	*rings = r;
}

// the radius of the calm flame at height v (0 base, 1 tip), 1 at the widest
static float profile (float v)
{
	float a = v * 1.45f;
	if (a > 1) a = 1;
	return powf (sinf ((float)M_PI * a * 0.5f), 0.55f) * powf (1.0f - v, 0.85f) * (1.0f / 0.577f);
}

static void shape_build (rt_mesh_t *mesh, int segs, int rings, float time, float seed)
{
	int		i, j, k, nv = 0, nt = 0;
	int		numverts = segs * rings + 2, numtris = 2 * segs * rings;
	float	height = 1.0f + 0.10f * noise1 (time * 2.1f, seed + 7.0f);
	float	b[3] = { 1e30f, 1e30f, 1e30f }, B[3] = { -1e30f, -1e30f, -1e30f };
	float	ct[64], st[64], c3[64], s3[64], c4[64], s4[64], c7[64], s7[64];
	qboolean newtris = false;

	if (segs > 64)
		segs = 64;
	if (mesh->numverts != numverts || mesh->numtris != numtris || !mesh->verts)
	{
		mesh->numverts = numverts;
		mesh->numtris = numtris;
		mesh->verts = (rt_vertex_t *)realloc (mesh->verts, numverts * sizeof(rt_vertex_t));
		mesh->tris = (rt_tri_t *)realloc (mesh->tris, numtris * sizeof(rt_tri_t));
		newtris = true;
	}
	// the angles around, and the tongues' waves around (sin (m th + phase) is put together
	// from these and the phase of the ring)
	for (j=0 ; j<segs ; j++)
	{
		float th = j * (2.0f * (float)M_PI / segs);
		ct[j] = cosf (th); st[j] = sinf (th);
		c3[j] = cosf (3 * th); s3[j] = sinf (3 * th);
		c4[j] = cosf (4 * th); s4[j] = sinf (4 * th);
		c7[j] = cosf (7 * th); s7[j] = sinf (7 * th);
	}

	// the base, then the rings, then the tip
	for (i=-1 ; i<=rings ; i++)
	{
		float	v = (i < 0) ? 0.0f : (i == rings ? 1.0f : (i + 1) / (float)(rings + 1));
		float	r0 = (i < 0 || i == rings) ? 0.0f : profile (v);
		// the flame leans and sways more the higher up
		float	cx = 0.20f * v * v * noise1 (time * 1.3f + v * 1.6f, seed);
		float	cy = 0.20f * v * v * noise1 (time * 1.1f + v * 1.4f, seed + 3.0f);
		// tongues: waves around the flame that run up it, deeper the higher up
		float	deep = 0.12f + 0.80f * smoothstep (0.22f, 0.90f, v);
		// bulges that rise up the flame, and its breath
		float	breathe = (1.0f + 0.05f * sinf (time * 5.3f + v * 3.0f + seed)) * (1.0f + 0.16f * v * sinf (v * 9.0f - time * 7.0f + seed * 2.0f));
		float	up = v * 2.7f - time * 2.4f;
		float	p1 = up * 1.00f + seed * 1.1f, p2 = -up * 1.35f + seed * 2.3f + 1.0f, p3 = up * 1.90f + seed * 0.7f + 2.0f;
		float	cp1 = cosf (p1), sp1 = sinf (p1), cp2 = cosf (p2), sp2 = sinf (p2), cp3 = cosf (p3), sp3 = sinf (p3);

		if (i < 0 || i == rings)
		{	// a pole: the base, or the tip above the highest tongue
			rt_vertex_t *vt = &mesh->verts[nv++];
			vt->pos[0] = cx;
			vt->pos[1] = cy;
			vt->pos[2] = (i < 0) ? 0.0f : (B[2] > height ? B[2] : height) + 0.02f;
			vt->nrm[0] = vt->nrm[1] = 0;
			vt->nrm[2] = (i < 0) ? -1.0f : 1.0f;
			vt->uv[0] = 0;
			vt->uv[1] = v;
			for (k=0 ; k<3 ; k++)
			{
				if (vt->pos[k] < b[k]) b[k] = vt->pos[k];
				if (vt->pos[k] > B[k]) B[k] = vt->pos[k];
			}
			continue;
		}
		for (j=0 ; j<segs ; j++)
		{
			rt_vertex_t *vt = &mesh->verts[nv++];
			float	tongue = 0.50f * (s3[j] * cp1 + c3[j] * sp1)
				+ 0.30f * (s4[j] * cp2 + c4[j] * sp2)
				+ 0.20f * (s7[j] * cp3 + c7[j] * sp3);
			float	r = r0 * breathe * (1.0f + deep * tongue);
			// the tongues reach up where they bulge out: the crown of the flame is ragged
			float	z = v * height + 0.50f * deep * tongue * v * v;
			if (r < 0.03f * r0)
				r = 0.03f * r0;
			vt->pos[0] = cx + r * ct[j];
			vt->pos[1] = cy + r * st[j];
			vt->pos[2] = z;
			vt->nrm[0] = ct[j];
			vt->nrm[1] = st[j];
			vt->nrm[2] = 0;
			vt->uv[0] = j / (float)segs;
			vt->uv[1] = v;
			for (k=0 ; k<3 ; k++)
			{
				if (vt->pos[k] < b[k]) b[k] = vt->pos[k];
				if (vt->pos[k] > B[k]) B[k] = vt->pos[k];
			}
		}
	}

	// triangles wound so that their normals point out (flame_vertex tells the side a ray
	// crosses by them): the base fan, the bands between the rings, the tip fan; made when
	// the count changes
	if (newtris)
	{
		int mat = RT_MaterialParticle ();
#define RING(i, j)	(1 + (i) * segs + ((j) % segs))
		for (j=0 ; j<segs ; j++)
		{
			rt_tri_t *t = &mesh->tris[nt++];
			t->v[0] = 0; t->v[1] = RING (0, j + 1); t->v[2] = RING (0, j);
		}
		for (i=0 ; i<rings-1 ; i++)
			for (j=0 ; j<segs ; j++)
			{
				rt_tri_t *t = &mesh->tris[nt++];
				t->v[0] = RING (i, j); t->v[1] = RING (i, j + 1); t->v[2] = RING (i + 1, j);
				t = &mesh->tris[nt++];
				t->v[0] = RING (i, j + 1); t->v[1] = RING (i + 1, j + 1); t->v[2] = RING (i + 1, j);
			}
		for (j=0 ; j<segs ; j++)
		{
			rt_tri_t *t = &mesh->tris[nt++];
			t->v[0] = numverts - 1; t->v[1] = RING (rings - 1, j); t->v[2] = RING (rings - 1, j + 1);
		}
#undef RING
		for (i=0 ; i<nt ; i++)
		{
			mesh->tris[i].mat = (uint16_t)mat;
			mesh->tris[i].flags = 0;
			mesh->tris[i].surf = 0xffffffffu;
		}
	}
	for (i=0 ; i<3 ; i++)
	{
		mesh->bmin[i] = b[i];
		mesh->bmax[i] = B[i];
	}
	// (no CPU BVH: only a backend that draws the volumes gets them)
	mesh->gpu_version++;
}

//============================================================================
// where Quake's model has its fire
//============================================================================
// Which triangles of a flame model are fire: those whose skin is fullbright in a quarter
// at least (Quake draws fire with the palette's last rows, which light does not dim, and
// the orange ramp below them).  The handle
// of a wall torch and its charred head are not: they stay Quake's model.  A model without
// fullbright fire (MG3's flame3) is fire all over.
typedef struct
{
	model_t		*mod;
	byte		*fire;			// per triangle
	int			numtris, numfire;
} fire_tris_t;

#define FIRE_MODELS	16
static fire_tris_t	fire_models[FIRE_MODELS];
static int			num_fire_models;

static fire_tris_t *fire_tris (model_t *mod)
{
	aliashdr_t			*hdr = (aliashdr_t *)Mod_Extradata (mod);
	mdl_t				*pmdl = (mdl_t *)((byte *)hdr + hdr->model);
	maliasskindesc_t	*sd = (maliasskindesc_t *)((byte *)hdr + hdr->skindesc);
	stvert_t			*st = (stvert_t *)((byte *)hdr + hdr->stverts);
	mtriangle_t			*tri = (mtriangle_t *)((byte *)hdr + hdr->triangles);
	const byte			*skin;
	fire_tris_t			*ft;
	int					i, a, b, k, sw = pmdl->skinwidth, sh = pmdl->skinheight;

	for (i=0 ; i<num_fire_models ; i++)
		if (fire_models[i].mod == mod)
			return &fire_models[i];
	if (num_fire_models == FIRE_MODELS)
	{
		for (i=0 ; i<num_fire_models ; i++)
			free (fire_models[i].fire);
		num_fire_models = 0;
	}
	ft = &fire_models[num_fire_models++];
	ft->mod = mod;
	ft->numtris = pmdl->numtris;
	ft->numfire = 0;
	ft->fire = (byte *)calloc (pmdl->numtris ? pmdl->numtris : 1, 1);
	if (sd->type == ALIAS_SKIN_GROUP)
		sd = &((maliasskingroup_t *)((byte *)hdr + sd->skin))->skindescs[0];
	skin = (const byte *)hdr + sd->skin;
	for (i=0 ; i<pmdl->numtris ; i++)
	{
		float	s[3], t[3];
		int		bright = 0, all = 0;
		for (k=0 ; k<3 ; k++)
		{
			int vi = tri[i].vertindex[k];
			s[k] = (float)(st[vi].s >> 16);
			t[k] = (float)(st[vi].t >> 16);
			if (!tri[i].facesfront && st[vi].onseam)
				s[k] += sw / 2;
		}
		// texels over the triangle in its skin
		for (a=0 ; a<=10 ; a++)
			for (b=0 ; b<=10-a ; b++)
			{
				float u = a * 0.1f, v = b * 0.1f, w = 1 - u - v;
				int x = (int)(s[0] * w + s[1] * u + s[2] * v), y = (int)(t[0] * w + t[1] * u + t[2] * v);
				if (x < 0) x = 0; if (x >= sw) x = sw - 1;
				if (y < 0) y = 0; if (y >= sh) y = sh - 1;
				bright += skin[y * sw + x] >= 224;
				all++;
			}
		if (bright * 4 >= all)		// (a quarter: fire is fullbright and the ramp below it, wood none of them)
		{
			ft->fire[i] = 1;
			ft->numfire++;
		}
	}
	if (!ft->numfire)
	{
		memset (ft->fire, 1, pmdl->numtris);
		ft->numfire = pmdl->numtris;
	}
	return ft;
}

// whether a triangle of a flame model is its fire (rt_scene.c leaves those out of what
// it keeps of the model when the fire is a volume)
qboolean RT_FlameFireTri (model_t *mod, int tri)
{
	fire_tris_t *ft = fire_tris (mod);
	return tri >= 0 && tri < ft->numtris && ft->fire[tri];
}

static void pose_box (aliashdr_t *hdr, mdl_t *pmdl, const trivertx_t *verts, const fire_tris_t *ft, fire_box_t *fb)
{
	mtriangle_t	*tri = (mtriangle_t *)((byte *)hdr + hdr->triangles);
	int			i, k, a;

	for (i=0 ; i<pmdl->numtris ; i++)
	{
		if (!ft->fire[i])
			continue;
		for (k=0 ; k<3 ; k++)
		{
			const trivertx_t *v = &verts[tri[i].vertindex[k]];
			for (a=0 ; a<3 ; a++)
			{
				float p = v->v[a] * pmdl->scale[a] + pmdl->scale_origin[a];
				if (p < fb->mins[a]) fb->mins[a] = p;
				if (p > fb->maxs[a]) fb->maxs[a] = p;
			}
		}
		fb->valid = true;
	}
}

static fire_box_t *fire_box (model_t *mod, int frame)
{
	aliashdr_t			*hdr = (aliashdr_t *)Mod_Extradata (mod);
	mdl_t				*pmdl = (mdl_t *)((byte *)hdr + hdr->model);
	fire_tris_t			*ft = fire_tris (mod);
	fire_box_t			*fb;
	int					i;

	for (i=0 ; i<num_fire_boxes ; i++)
		if (fire_boxes[i].mod == mod && fire_boxes[i].frame == frame)
			return &fire_boxes[i];
	if (num_fire_boxes == FIRE_BOXES)
		num_fire_boxes = 0;		// (more than ever in a map: start over)
	fb = &fire_boxes[num_fire_boxes++];
	memset (fb, 0, sizeof(*fb));
	fb->mod = mod;
	fb->frame = frame;
	for (i=0 ; i<3 ; i++)
	{
		fb->mins[i] = 1e30f;
		fb->maxs[i] = -1e30f;
	}
	if (hdr->frames[frame].type == ALIAS_SINGLE)
		pose_box (hdr, pmdl, (const trivertx_t *)((byte *)hdr + hdr->frames[frame].frame), ft, fb);
	else
	{
		maliasgroup_t *grp = (maliasgroup_t *)((byte *)hdr + hdr->frames[frame].frame);
		for (i=0 ; i<grp->numframes ; i++)
			pose_box (hdr, pmdl, (const trivertx_t *)((byte *)hdr + grp->frames[i].frame), ft, fb);
	}
	if (!fb->valid)
	{	// (no triangle at all) the box of the frame
		for (i=0 ; i<3 ; i++)
		{
			fb->mins[i] = hdr->frames[frame].bboxmin.v[i] * pmdl->scale[i] + pmdl->scale_origin[i];
			fb->maxs[i] = hdr->frames[frame].bboxmax.v[i] * pmdl->scale[i] + pmdl->scale_origin[i];
		}
		fb->valid = true;
	}
	return fb;
}

//============================================================================
// the frame
//============================================================================
// whether the volumes replace Quake's models this frame
qboolean RT_FlamesOn (void)
{
	return rt_scene.flames;
}

static unsigned hash3 (const float *p)
{
	unsigned h = (unsigned)(int)floorf (p[0]) * 73856093u ^ (unsigned)(int)floorf (p[1]) * 19349663u ^ (unsigned)(int)floorf (p[2]) * 83492791u;
	h ^= h >> 13;
	h *= 0x5bd1e995u;
	return h ^ (h >> 15);
}

void RT_FlameBeginFrame (void)
{
	int		i, segs, rings;
	double	t = cl.time;

	num_placed = 0;
	if (light_base_map != rt_scene.map_version)
	{
		free (light_base);
		light_base = NULL;
		light_base_count = 0;
		light_base_map = rt_scene.map_version;
		lights_moved = false;
		num_fire_boxes = 0;
	}
	if (!rt_scene.flames)
		return;
	shape_layout ((int)rt_flame.value, &segs, &rings);
	if (segs == shape_segs && rings == shape_rings && t == shape_time && shape_mesh[0] && rt_scene.meshes[shape_index[0]] == shape_mesh[0])
		return;		// (the same frame of the game: paused, or a second view)
	for (i=0 ; i<FLAME_SHAPES ; i++)
	{
		if (!shape_mesh[i] || shape_index[i] >= rt_scene.nummeshes || rt_scene.meshes[shape_index[i]] != shape_mesh[i])
		{
			shape_mesh[i] = RT_AllocMesh ();
			shape_mesh[i]->flags = RT_MESH_FLAME;
			shape_mesh[i]->dynamic = 1;
			for (shape_index[i]=0 ; shape_index[i]<rt_scene.nummeshes ; shape_index[i]++)
				if (rt_scene.meshes[shape_index[i]] == shape_mesh[i])
					break;
		}
		shape_build (shape_mesh[i], segs, rings, (float)(t + i * 1.37), i * 3.1f + 0.5f);
	}
	shape_segs = segs;
	shape_rings = rings;
	shape_time = t;
}

// the scene is gone (a new map, the renderer shut down): the shapes with it
void RT_FlameSceneReset (void)
{
	int i;
	for (i=0 ; i<FLAME_SHAPES ; i++)
		shape_mesh[i] = NULL;
	shape_time = -1;
	num_fire_boxes = 0;
	for (i=0 ; i<num_fire_models ; i++)
		free (fire_models[i].fire);
	num_fire_models = 0;
}

/*
=================
RT_FlameEntity

The volumes for an entity with one of Quake's flames: the main flame where Quake's
model has its fire, and smaller tongues that lick up around it, each a shape (a mesh
index), the transform from the unit flame to the world and the strength of its light.
Returns how many (0: the entity keeps its model).
=================
*/
int RT_FlameEntity (entity_t *ent, rt_flame_part_t *parts, int maxparts)
{
	model_t		*mod = ent->model;
	aliashdr_t	*hdr;
	mdl_t		*pmdl;
	fire_box_t	*fb;
	placed_t	*pl;
	float		base[3], off[3], height, radius, yaw, s, c, ent_s, ent_c, seed, t = (float)cl.time;
	unsigned	h;
	int			frame, shape, k, tongues, n = 0;

	if (!rt_scene.flames || !mod || mod->type != mod_alias || !RT_IsFlameModel (mod) || maxparts < 1)
		return 0;
	hdr = (aliashdr_t *)Mod_Extradata (mod);
	pmdl = (mdl_t *)((byte *)hdr + hdr->model);
	frame = ent->frame;
	if (frame < 0 || frame >= pmdl->numframes)
		frame = 0;
	fb = fire_box (mod, frame);

	// the volume's fire: as tall as the model's fire and a little narrower (the tongues around
	// it widen it), its round base down in the bowl or the torch's head
	height = (fb->maxs[2] - fb->mins[2]) * 0.92f;
	radius = 0.5f * ((fb->maxs[0] - fb->mins[0]) > (fb->maxs[1] - fb->mins[1]) ? (fb->maxs[0] - fb->mins[0]) : (fb->maxs[1] - fb->mins[1])) * 0.9f;
	if (radius < height * 0.12f)
		radius = height * 0.12f;
	off[0] = 0.5f * (fb->mins[0] + fb->maxs[0]);
	off[1] = 0.5f * (fb->mins[1] + fb->maxs[1]);
	off[2] = fb->mins[2] - 0.04f * height;

	// a flame of its own: shape, turn and size by where it stands
	h = hash3 (ent->origin);
	shape = (int)(h % FLAME_SHAPES);
	yaw = (h >> 8 & 1023) * (2.0f * (float)M_PI / 1024.0f);
	s = 1.0f + ((int)(h >> 20 & 255) - 128) * (0.08f / 128.0f);
	height *= s;
	radius *= s;
	seed = (h >> 4 & 255) * 0.1f;
	ent_s = sinf (ent->angles[1] * (float)(M_PI / 180));
	ent_c = cosf (ent->angles[1] * (float)(M_PI / 180));
	base[0] = ent->origin[0] + off[0] * ent_c - off[1] * ent_s;
	base[1] = ent->origin[1] + off[0] * ent_s + off[1] * ent_c;
	base[2] = ent->origin[2] + off[2];

	// the main flame
	{
		rt_flame_part_t *p = &parts[n++];
		s = sinf (yaw);
		c = cosf (yaw);
		p->m[0][0] = radius * c; p->m[0][1] = -radius * s; p->m[0][2] = 0;      p->m[0][3] = base[0];
		p->m[1][0] = radius * s; p->m[1][1] = radius * c;  p->m[1][2] = 0;      p->m[1][3] = base[1];
		p->m[2][0] = 0;          p->m[2][1] = 0;           p->m[2][2] = height; p->m[2][3] = base[2];
		p->mesh = shape_index[shape];
		// the same light through every size of flame: the brightness of its core is the
		// integral across it (pathtrace.metal), which grows with its width
		p->strength = rt_flame_bright.value * 1.15f / radius;
	}

	// tongues: smaller flames around the main one that lean out a little and rise and
	// fall, each in its own time (more of them in a broad fire)
	tongues = radius > 5.0f ? 3 : 2;
	for (k=0 ; k<tongues && n<maxparts ; k++)
	{
		rt_flame_part_t *p = &parts[n++];
		int		ts = (shape + 1 + k * 3) % FLAME_SHAPES;
		float	ks = seed + k * 3.7f;
		float	ang = yaw + k * (2.0f * (float)M_PI / tongues) + 0.5f * sinf (k * 2.4f + seed) + 0.7f * noise1 (t * 0.45f + k * 1.9f, ks);
		float	lick = 0.5f + 0.5f * noise1 (t * (1.6f + 0.35f * k) + k * 2.3f, ks + 5.0f);
		float	tr = radius * (0.40f + 0.12f * (0.5f + 0.5f * sinf (ks * 1.3f))), th = height * (0.30f + 0.50f * lick);
		float	dist = radius * (0.40f + 0.15f * (0.5f + 0.5f * sinf (ks * 2.1f + 1.0f)));
		float	ox = cosf (ang) * dist, oy = sinf (ang) * dist;
		float	lean = 0.12f + 0.14f * (0.5f + 0.5f * sinf (ks * 0.7f + 2.0f));
		float	ty = yaw + k * 2.1f + 1.0f;
		s = sinf (ty);
		c = cosf (ty);
		p->m[0][0] = tr * c; p->m[0][1] = -tr * s; p->m[0][2] = cosf (ang) * lean * th; p->m[0][3] = base[0] + ox;
		p->m[1][0] = tr * s; p->m[1][1] = tr * c;  p->m[1][2] = sinf (ang) * lean * th; p->m[1][3] = base[1] + oy;
		p->m[2][0] = 0;      p->m[2][1] = 0;       p->m[2][2] = th;                     p->m[2][3] = base[2] + height * (0.10f + 0.06f * k);
		p->mesh = shape_index[ts];
		p->strength = rt_flame_bright.value * 0.8f / tr;
	}

	if (num_placed < FLAME_MAX)
	{
		pl = &placed[num_placed++];
		VectorCopy (base, pl->base);
		pl->height = height;
		pl->radius = radius;
		pl->shape = shape;
		pl->phase = shape * 1.37f;
	}
	for (k=0 ; k<n ; k++)
		if (parts[k].mesh < 0 || parts[k].mesh >= rt_scene.nummeshes || !rt_scene.meshes[parts[k].mesh] || !rt_scene.meshes[parts[k].mesh]->numtris)
			return 0;
	return n;
}

/*
=================
RT_FlameEndFrame

The map's light of every flame that was placed: in the middle of the volume, with its
sway, flickering as the fire does.  A light that is not near a flame (or with the
volumes off) is where and as strong as the map has it.
=================
*/
void RT_FlameEndFrame (void)
{
	int		i, j;
	float	t = (float)cl.time;

	if (!light_base && rt_scene.numstaticlights > 0)
	{
		light_base_count = rt_scene.numstaticlights;
		light_base = (float (*)[5])malloc (light_base_count * sizeof(*light_base));
		for (i=0 ; i<light_base_count ; i++)
		{
			const rt_light_t *l = &rt_scene.lights[i];
			light_base[i][0] = l->origin[0];
			light_base[i][1] = l->origin[1];
			light_base[i][2] = l->origin[2];
			light_base[i][3] = l->intensity;
			light_base[i][4] = l->size;
		}
	}
	if (!light_base)
		return;
	// as the map has them
	if (lights_moved)
	{
		for (i=0 ; i<light_base_count && i<rt_scene.numstaticlights ; i++)
		{
			rt_light_t *l = &rt_scene.lights[i];
			if (!l->flame)
				continue;
			l->origin[0] = light_base[i][0];
			l->origin[1] = light_base[i][1];
			l->origin[2] = light_base[i][2];
			l->intensity = light_base[i][3];
			l->size = light_base[i][4];
		}
		lights_moved = false;
	}
	if (!rt_scene.flames)
		return;
	for (i=0 ; i<num_placed ; i++)
	{
		const placed_t *pl = &placed[i];
		int		best = -1;
		float	bestd = 48.0f * 48.0f, v = 0.35f, tt = t + pl->phase, flick;
		for (j=0 ; j<light_base_count && j<rt_scene.numstaticlights ; j++)
		{
			float d[3], dd;
			if (!rt_scene.lights[j].flame || rt_scene.lights[j].type != RT_LIGHT_POINT)
				continue;
			d[0] = light_base[j][0] - pl->base[0];
			d[1] = light_base[j][1] - pl->base[1];
			d[2] = light_base[j][2] - (pl->base[2] + pl->height * 0.4f);
			dd = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
			if (dd < bestd)
			{
				bestd = dd;
				best = j;
			}
		}
		if (best < 0)
			continue;
		{
			rt_light_t *l = &rt_scene.lights[best];
			// (the shape's sway at that height, shape_build's)
			float seed = pl->shape * 3.1f + 0.5f;
			l->origin[0] = pl->base[0] + pl->radius * 0.20f * v * v * noise1 (tt * 1.3f + v * 1.6f, seed);
			l->origin[1] = pl->base[1] + pl->radius * 0.20f * v * v * noise1 (tt * 1.1f + v * 1.4f, seed + 3.0f);
			l->origin[2] = pl->base[2] + pl->height * v;
			flick = 1.0f + 0.10f * noise1 (tt * 7.3f, seed) + 0.05f * noise1 (tt * 13.1f, seed + 11.0f);
			l->intensity = light_base[best][3] * flick;
			l->size = pl->radius * 0.6f;
			lights_moved = true;
		}
	}
}

/*
=================
RT_FlameScreenRect

The rectangle of the render image (rw x rh pixels) that the flames' volumes can cover in this
frame: x0, y0 (the first pixel) and x1, y1 (the pixel after the last).  The bounding spheres
the backends' flame pass gives flame_ps, projected as raster_vs and flame_vs project: each
sphere lies in a box of the view's space, and the box's corners have the extremes of the
projection.  The flame pass draws, resolves and copies within the rectangle alone: at
3840x2160 the whole view was 0.2 ms of the GPU a frame for a few torches.  False when no
flame is in front of the camera.
=================
*/
qboolean RT_FlameScreenRect (int rw, int rh, int *rect)
{
	const rt_camera_t	*c = &rt_scene.cam;
	float	x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
	qboolean	any = false, all = false;
	int		i, k;

	for (i=0 ; i<rt_scene.numinsts && !all ; i++)
	{
		const rt_instance_t *in = &rt_scene.insts[i];
		float	ctr[3], ext[3], p[3], r, vx, vy, vz, zn, zf, ax0, ax1, ay0, ay1;

		if (!(in->mask & RT_MASK_FLAME))
			continue;
		for (k=0 ; k<3 ; k++)
		{
			ctr[k] = 0.5f * (in->bmin[k] + in->bmax[k]);
			ext[k] = in->bmax[k] - in->bmin[k];
			p[k] = ctr[k] - c->org[k];
		}
		// (the radius of the backends' FlameArgs.sphere)
		r = 0.5f * sqrtf (RT_Dot (ext, ext)) + 1.0f;
		vz = RT_Dot (p, c->forward);
		if (vz + r <= 0)
			continue;			// behind the camera
		any = true;
		zn = vz - r;
		if (zn <= 0.5f * c->znear || c->tanx <= 0 || c->tany <= 0)
		{
			all = true;			// the camera is in it or next to it
			break;
		}
		zf = vz + r;
		vx = RT_Dot (p, c->right);
		vy = RT_Dot (p, c->up);
		ax0 = (vx - r) / zn < (vx - r) / zf ? (vx - r) / zn : (vx - r) / zf;
		ax1 = (vx + r) / zn > (vx + r) / zf ? (vx + r) / zn : (vx + r) / zf;
		ay0 = (vy - r) / zn < (vy - r) / zf ? (vy - r) / zn : (vy - r) / zf;
		ay1 = (vy + r) / zn > (vy + r) / zf ? (vy + r) / zn : (vy + r) / zf;
		// (normalized device x = view x / (z tanx), y up; the pixels' y down)
		ax0 = (ax0 / c->tanx * 0.5f + 0.5f) * rw;
		ax1 = (ax1 / c->tanx * 0.5f + 0.5f) * rw;
		ay0 = (0.5f - 0.5f * ay0 / c->tany) * rh;
		ay1 = (0.5f - 0.5f * ay1 / c->tany) * rh;
		if (ax0 < x0) x0 = ax0;
		if (ax1 > x1) x1 = ax1;
		if (ay1 < y0) y0 = ay1;
		if (ay0 > y1) y1 = ay0;
	}
	if (!any)
		return false;
	if (all)
	{
		rect[0] = rect[1] = 0;
		rect[2] = rw;
		rect[3] = rh;
		return true;
	}
	// (two pixels more on every side: the rasterizer's rounding)
	x0 = floorf (x0) - 2;
	y0 = floorf (y0) - 2;
	x1 = ceilf (x1) + 2;
	y1 = ceilf (y1) + 2;
	rect[0] = x0 < 0 ? 0 : (x0 > rw ? rw : (int)x0);
	rect[1] = y0 < 0 ? 0 : (y0 > rh ? rh : (int)y0);
	rect[2] = x1 < 0 ? 0 : (x1 > rw ? rw : (int)x1);
	rect[3] = y1 < 0 ? 0 : (y1 > rh ? rh : (int)y1);
	return rect[2] > rect[0] && rect[3] > rect[1];
}

void RT_FlameInit (void)
{
	Cvar_RegisterVariable (&rt_flame);
	Cvar_RegisterVariable (&rt_flame_haze);
	Cvar_RegisterVariable (&rt_flame_bright);
}
