/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_material.c -- materials: 8-bit Quake textures become RGBA8 albedo maps whose
// alpha channel marks opaque, emissive (fullbright palette) or hole texels.
// Surface properties come from name heuristics and <gamedir>/rt/materials.txt.

#include "rt_local.h"

#define FULLBRIGHT_START	224		// palette indices 224..255 are fullbright

typedef struct override_s
{
	char	pattern[32];		// texture name, '*' suffix wildcard allowed
	int		has_rough, has_metal, has_emissive, has_tint, has_alpha, has_flags;
	float	roughness, metalness, emissive, tint[3], alpha;
	int		flags_set, flags_clear;
} override_t;

static override_t	*overrides;
static int			numoverrides, maxoverrides;

/*
=================
RT_MaterialsInit
=================
*/
void RT_MaterialsInit (void)
{
	int		i;
	for (i=0 ; i<256 ; i++)
		rt_srgb_lut[i] = RT_SrgbToLinear (i / 255.0f);
}

static void free_material (rt_material_t *m)
{
	if (m->rgba)
		free (m->rgba);
	memset (m, 0, sizeof(*m));
	m->gpu_id = -1;
}

static rt_material_t *new_material (const char *name)
{
	rt_material_t *m;
	if (rt_scene.nummats >= RT_MAX_MATERIALS)
		Sys_Error ("RT: too many materials");
	m = &rt_scene.mats[rt_scene.nummats++];
	memset (m, 0, sizeof(*m));
	strncpy (m->name, name, sizeof(m->name)-1);
	m->roughness = 0.75f;
	m->metalness = 0;
	m->emissive_scale = 1.0f;
	m->emissive_color[0] = m->emissive_color[1] = m->emissive_color[2] = 1.0f;
	m->alpha = 1.0f;
	m->ior = 1.33f;
	m->tint[0] = m->tint[1] = m->tint[2] = 1.0f;
	m->anim_next = -1;
	m->alt_anims = -1;
	m->gpu_id = -1;
	return m;
}

static void material_stats (rt_material_t *m)
{
	int		i, n = m->width * m->height, ne = 0;
	double	sum[3] = {0,0,0};
	for (i=0 ; i<n ; i++)
	{
		unsigned c = m->rgba[i];
		if ((c >> 24) == RT_ALPHA_EMISSIVE || (m->flags & RT_MF_FULLBRIGHT))
		{
			sum[0] += rt_srgb_lut[c & 255];
			sum[1] += rt_srgb_lut[(c>>8) & 255];
			sum[2] += rt_srgb_lut[(c>>16) & 255];
			ne++;
		}
	}
	if (n)
	{
		m->emissive_avg[0] = (float)(sum[0] / n) * m->emissive_scale * m->emissive_color[0];
		m->emissive_avg[1] = (float)(sum[1] / n) * m->emissive_scale * m->emissive_color[1];
		m->emissive_avg[2] = (float)(sum[2] / n) * m->emissive_scale * m->emissive_color[2];
		m->emissive_frac = (float)ne / n;
	}
	if (ne)
		m->flags |= RT_MF_EMISSIVE;
}

/*
=================
RT_MaterialsNewMap
=================
*/
void RT_MaterialsNewMap (void)
{
	int		i;
	rt_material_t *m;

	for (i=0 ; i<rt_scene.nummats ; i++)
		free_material (&rt_scene.mats[i]);
	rt_scene.nummats = 0;

	// material 0: checkerboard "no texture"
	m = new_material ("notexture");
	m->width = m->height = 16;
	m->rgba = (unsigned *)malloc (16*16*sizeof(unsigned));
	for (i=0 ; i<256 ; i++)
	{
		int x = i & 15, y = i >> 4;
		unsigned v = ((x>>3) ^ (y>>3)) ? 0x606060u : 0x303030u;
		m->rgba[i] = v | 0xff000000u;
	}
	rt_scene.mat_notexture = 0;
	RT_LoadMaterialOverrides ();
}

/*
=================
overrides: <gamedir>/rt/materials.txt
=================
*/
static void add_override (const override_t *o)
{
	if (numoverrides >= maxoverrides)
	{
		maxoverrides = maxoverrides ? maxoverrides * 2 : 256;
		overrides = (override_t *)realloc (overrides, maxoverrides * sizeof(override_t));
	}
	overrides[numoverrides++] = *o;
}

void RT_LoadMaterialOverrides (void)
{
	char	*data, *p;
	int		mark;

	numoverrides = 0;
	mark = Hunk_LowMark ();
	data = (char *)COM_LoadHunkFile ("rt/materials.txt");
	if (!data)
		return;
	p = data;
	for (;;)
	{
		override_t o;
		char *line, *eol;
		// take a line
		while (*p == '\n' || *p == '\r' || *p == ' ' || *p == '\t') p++;
		if (!*p) break;
		line = p;
		eol = strpbrk (p, "\r\n");
		if (eol) { *eol = 0; p = eol + 1; } else p = line + strlen (line);
		if (line[0] == '/' || line[0] == '#' || line[0] == ';')
			continue;
		memset (&o, 0, sizeof(o));
		{
			char *tok = strtok (line, " \t");
			if (!tok) continue;
			strncpy (o.pattern, tok, sizeof(o.pattern)-1);
			while ((tok = strtok (NULL, " \t")) != NULL)
			{
				if (!strcmp (tok, "roughness") || !strcmp (tok, "rough"))
				{ tok = strtok (NULL, " \t"); if (!tok) break; o.roughness = (float)atof (tok); o.has_rough = 1; }
				else if (!strcmp (tok, "metal") || !strcmp (tok, "metalness"))
				{ tok = strtok (NULL, " \t"); if (!tok) break; o.metalness = (float)atof (tok); o.has_metal = 1; }
				else if (!strcmp (tok, "emissive") || !strcmp (tok, "glow"))
				{ tok = strtok (NULL, " \t"); if (!tok) break; o.emissive = (float)atof (tok); o.has_emissive = 1; }
				else if (!strcmp (tok, "alpha"))
				{ tok = strtok (NULL, " \t"); if (!tok) break; o.alpha = (float)atof (tok); o.has_alpha = 1; }
				else if (!strcmp (tok, "tint"))
				{
					char *a = strtok (NULL, " \t"), *b = strtok (NULL, " \t"), *c = strtok (NULL, " \t");
					if (!a || !b || !c) break;
					o.tint[0] = (float)atof (a); o.tint[1] = (float)atof (b); o.tint[2] = (float)atof (c); o.has_tint = 1;
				}
				else if (!strcmp (tok, "fullbright")) { o.flags_set |= RT_MF_FULLBRIGHT; o.has_flags = 1; }
				else if (!strcmp (tok, "nofullbright")) { o.flags_clear |= RT_MF_FULLBRIGHT|RT_MF_EMISSIVE; o.has_flags = 1; }
				else if (!strcmp (tok, "noshadow")) { o.flags_set |= RT_MF_NOSHADOW; o.has_flags = 1; }
				else if (!strcmp (tok, "mirror")) { o.flags_set |= RT_MF_MIRROR; o.has_flags = 1; }
				else if (!strcmp (tok, "sky")) { o.flags_set |= RT_MF_SKY; o.has_flags = 1; }
				else if (!strcmp (tok, "liquid")) { o.flags_set |= RT_MF_LIQUID; o.has_flags = 1; }
				else if (!strcmp (tok, "metallic")) { o.flags_set |= RT_MF_METAL; o.has_flags = 1; }
			}
		}
		add_override (&o);
	}
	Hunk_FreeToLowMark (mark);
	Con_DPrintf ("RT: %i material overrides\n", numoverrides);
}

static int pattern_match (const char *pat, const char *name)
{
	size_t l = strlen (pat);
	if (l && pat[l-1] == '*')
		return !Q_strncasecmp ((char *)pat, (char *)name, (int)l-1);
	return !Q_strcasecmp ((char *)pat, (char *)name);
}

void RT_ApplyMaterialOverride (rt_material_t *m)
{
	int		i;
	for (i=0 ; i<numoverrides ; i++)
	{
		const override_t *o = &overrides[i];
		if (!pattern_match (o->pattern, m->name))
			continue;
		if (o->has_rough) m->roughness = o->roughness;
		if (o->has_metal) m->metalness = o->metalness;
		if (o->has_emissive) m->emissive_scale = o->emissive;
		if (o->has_alpha) m->alpha = o->alpha;
		if (o->has_tint) { m->tint[0] = o->tint[0]; m->tint[1] = o->tint[1]; m->tint[2] = o->tint[2]; }
		if (o->has_flags) { m->flags |= o->flags_set; m->flags &= ~o->flags_clear; }
	}
}

/*
=================
name heuristics for world textures
=================
*/
static void classify_texture (rt_material_t *m)
{
	const char *n = m->name;
	char lower[32];
	int i;

	for (i=0 ; i<31 && n[i] ; i++)
		lower[i] = (n[i] >= 'A' && n[i] <= 'Z') ? n[i] + 32 : n[i];
	lower[i] = 0;

	if (!strncmp (lower, "sky", 3))
	{
		m->flags |= RT_MF_SKY;
		return;
	}
	if (lower[0] == '*')
	{
		m->flags |= RT_MF_LIQUID;
		m->roughness = 0.08f;
		m->alpha = 0.6f;
		if (strstr (lower, "lava"))
		{
			m->flags |= RT_MF_LAVA | RT_MF_FULLBRIGHT;
			m->emissive_scale = 1.5f;
			m->alpha = 1.0f;
			m->roughness = 0.6f;
		}
		else if (strstr (lower, "slime"))
		{
			m->flags |= RT_MF_SLIME;
			m->alpha = 0.7f;
		}
		else if (strstr (lower, "tele"))
		{
			m->flags |= RT_MF_TELEPORT | RT_MF_FULLBRIGHT;
			m->emissive_scale = 0.8f;
			m->alpha = 1.0f;
		}
		else
		{
			m->flags |= RT_MF_WATER;
			m->ior = 1.33f;
		}
		return;
	}
	if (lower[0] == '{')
		m->flags |= RT_MF_ALPHATEST;

	// surface finish guesses
	if (strstr (lower, "metal") || strstr (lower, "steel") || strstr (lower, "iron") || strstr (lower, "pipe") || strstr (lower, "grate"))
	{
		m->roughness = 0.45f;
		m->metalness = 0.35f;
	}
	else if (strstr (lower, "rust"))
	{
		m->roughness = 0.7f;
		m->metalness = 0.15f;
	}
	else if (strstr (lower, "tech") || strstr (lower, "comp") || strstr (lower, "mach"))
	{
		m->roughness = 0.5f;
		m->metalness = 0.2f;
	}
	else if (strstr (lower, "light") || strstr (lower, "lite") || strstr (lower, "lamp"))
	{
		m->emissive_scale = 1.5f;
	}
	else if (strstr (lower, "wood") || strstr (lower, "crate"))
		m->roughness = 0.8f;
	else if (strstr (lower, "marble") || strstr (lower, "tile") || strstr (lower, "floor"))
		m->roughness = 0.55f;
	else if (strstr (lower, "water") || strstr (lower, "wiz") || strstr (lower, "stone") || strstr (lower, "rock") || strstr (lower, "brick") || strstr (lower, "wall") || strstr (lower, "cliff"))
		m->roughness = 0.85f;
}

static void convert_indexed (rt_material_t *m, const byte *pixels, int w, int h, int hole_index, int fullbright_emissive)
{
	int		i, n = w * h;
	const byte *pal = rt_scene.palette;

	m->width = w;
	m->height = h;
	m->rgba = (unsigned *)malloc (n * sizeof(unsigned));
	for (i=0 ; i<n ; i++)
	{
		int idx = pixels[i];
		unsigned a;
		if (idx == hole_index)
			a = RT_ALPHA_HOLE;
		else if (fullbright_emissive && idx >= FULLBRIGHT_START && !(m->flags & RT_MF_SKY))
			a = RT_ALPHA_EMISSIVE;
		else
			a = RT_ALPHA_OPAQUE;
		m->rgba[i] = (unsigned)pal[idx*3] | ((unsigned)pal[idx*3+1] << 8) | ((unsigned)pal[idx*3+2] << 16) | (a << 24);
	}
}

/*
=================
RT_MaterialForTexture

World texture -> material (cached by texture pointer).
=================
*/
int RT_MaterialForTexture (texture_t *tx)
{
	int		i, mat;
	rt_material_t *m;
	const byte *pixels;

	if (!tx)
		return rt_scene.mat_notexture;
	for (i=0 ; i<rt_scene.nummats ; i++)
		if (rt_scene.mats[i].texture == tx)
			return i;

	mat = rt_scene.nummats;
	m = new_material (tx->name);
	m->texture = tx;
	classify_texture (m);
	// map compiler surface lights ("_surface" light templates): the whole texture emits
	{
		float light, color[3];
		int spot;
		if (RT_SurfaceLightForTexture (m->name, &light, color, &spot))
		{
			m->flags |= RT_MF_FULLBRIGHT;
			m->emissive_scale = light / 128.0f * 1.5f;
			m->emissive_color[0] = color[0]; m->emissive_color[1] = color[1]; m->emissive_color[2] = color[2];
		}
	}
	pixels = (const byte *)tx + tx->offsets[0];
	convert_indexed (m, pixels, tx->width, tx->height, (m->flags & RT_MF_ALPHATEST) ? 255 : -1, 1);
	RT_ApplyMaterialOverride (m);
	material_stats (m);

	// classic sky layers: left half = alpha (front) layer, right half = solid background
	if ((m->flags & RT_MF_SKY) && tx->width == 256 && tx->height == 128 && !rt_scene.sky.has_classic)
	{
		int x, y;
		for (y=0 ; y<128 ; y++)
			for (x=0 ; x<128 ; x++)
			{
				rt_scene.sky.sky_alpha[y*128 + x] = pixels[y*256 + x];
				rt_scene.sky.sky_solid[y*128 + x] = pixels[y*256 + x + 128];
			}
		rt_scene.sky.has_classic = 1;
	}

	// texture animation chain (+0.., +a..) - resolved after all frames exist
	if (tx->anim_next)
	{
		texture_t *t2 = tx->anim_next;
		m->anim_total = tx->anim_total;
		m->anim_min = tx->anim_min;
		m->anim_max = tx->anim_max;
		m->anim_next = RT_MaterialForTexture (t2);
		m = &rt_scene.mats[mat];		// table may have grown (pointer stays valid, array is static)
	}
	if (tx->alternate_anims)
	{
		int alt = RT_MaterialForTexture (tx->alternate_anims);
		rt_scene.mats[mat].alt_anims = alt;
	}
	return mat;
}

/*
=================
RT_MaterialAnimated

Follows the animation chain like R_TextureAnimation.
=================
*/
int RT_MaterialAnimated (int mat, int alternate, double time)
{
	rt_material_t *m = &rt_scene.mats[mat];
	int		reletive, count;

	if (alternate && m->alt_anims >= 0)
	{
		mat = m->alt_anims;
		m = &rt_scene.mats[mat];
	}
	if (m->anim_total <= 0)
		return mat;
	reletive = (int)(time * 10) % m->anim_total;
	count = 0;
	while (m->anim_min > reletive || m->anim_max <= reletive)
	{
		if (m->anim_next < 0)
			break;
		mat = m->anim_next;
		m = &rt_scene.mats[mat];
		if (++count > 100)
			break;
	}
	return mat;
}

/*
=================
RT_MaterialForAliasSkin
=================
*/
int RT_IsFlameModel (const model_t *mod)
{
	return !strcmp (mod->name, "progs/flame.mdl") ||
		!strcmp (mod->name, "progs/flame2.mdl") || !strcmp (mod->name, "progs/flame3.mdl");
}

int RT_MaterialForAliasSkin (model_t *mod, int skinnum, const byte *pixels, int w, int h)
{
	int		i, mat;
	rt_material_t *m;
	char	name[32];

	sprintf (name, "%.20s:%i", COM_SkipPath (mod->name), skinnum);
	for (i=0 ; i<rt_scene.nummats ; i++)
		if ((rt_scene.mats[i].flags & RT_MF_ALIAS) && !strcmp (rt_scene.mats[i].name, name))
			return i;
	mat = rt_scene.nummats;
	m = new_material (name);
	m->flags |= RT_MF_ALIAS;
	m->roughness = 0.6f;
	convert_indexed (m, pixels, w, h, -1, 1);
	// Keep the original animated flame silhouette and palette detail. The flame
	// must not occlude emission from other parts of the fire on shadow rays.
	if (RT_IsFlameModel (mod))
	{
		m->flags |= RT_MF_NOSHADOW | RT_MF_FLAME;
		m->roughness = 1.0f;
		m->emissive_scale = 32.0f;
		// The brown-to-yellow fire ramp is not fullbright in the Quake palette.
		// Mark only fire texels, preserving any non-fire parts of replacement skins.
		for (i=0 ; i<w*h ; i++)
			if (pixels[i] >= 96 && pixels[i] <= 111)
				m->rgba[i] = (m->rgba[i] & 0x00ffffffu) | ((unsigned)RT_ALPHA_EMISSIVE << 24);
	}
	RT_ApplyMaterialOverride (m);
	material_stats (m);
	return mat;
}

/*
=================
RT_MaterialForSprite
=================
*/
int RT_MaterialForSprite (model_t *mod, int framenum, const byte *pixels, int w, int h)
{
	int		i, mat;
	rt_material_t *m;
	char	name[32];

	sprintf (name, "%.20s#%i", COM_SkipPath (mod->name), framenum);
	for (i=0 ; i<rt_scene.nummats ; i++)
		if ((rt_scene.mats[i].flags & RT_MF_SPRITE) && !strcmp (rt_scene.mats[i].name, name))
			return i;
	mat = rt_scene.nummats;
	m = new_material (name);
	m->flags |= RT_MF_SPRITE | RT_MF_FULLBRIGHT | RT_MF_ALPHATEST | RT_MF_NOSHADOW;
	m->emissive_scale = 1.0f;
	// explosion sprites: bright additive glow that does not hide what is behind it
	// (rt/materials.txt can override: "s_explod.spr#* emissive 1.5 alpha 0")
	if (!Q_strncasecmp (name, (char *)"s_explod", 8) || !Q_strncasecmp (name, (char *)"s_exp", 5))
	{
		m->alpha = 0.0f;
		m->emissive_scale = 1.5f;
	}
	convert_indexed (m, pixels, w, h, 255, 0);
	RT_ApplyMaterialOverride (m);
	material_stats (m);
	return mat;
}

/*
=================
RT_MaterialParticle

One 1x1 fullbright material per palette color, created on demand.
=================
*/
static int particle_mats[256];
static int particle_mats_map;

int RT_MaterialParticleColor (int color)
{
	rt_material_t *m;
	int		mat;

	color &= 255;
	if (particle_mats_map != rt_scene.map_version)
	{
		int i;
		for (i=0 ; i<256 ; i++) particle_mats[i] = -1;
		particle_mats_map = rt_scene.map_version;
	}
	if (particle_mats[color] >= 0)
		return particle_mats[color];
	mat = rt_scene.nummats;
	m = new_material (va ("particle%i", color));
	m->flags |= RT_MF_SPRITE | RT_MF_FULLBRIGHT | RT_MF_NOSHADOW;
	m->emissive_scale = 1.0f;
	{
		byte px = (byte)color;
		convert_indexed (m, &px, 1, 1, -1, 0);
	}
	material_stats (m);
	particle_mats[color] = mat;
	return mat;
}

int RT_MaterialParticle (void)
{
	return RT_MaterialParticleColor (254);
}

/*
=================
RT_SampleMaterial

s,t in texels.  Writes linear albedo, emissive radiance and alpha (0 = hole).
=================
*/
void RT_SampleMaterial (const rt_material_t *m, float s, float t, float *albedo, float *emissive, int *alpha)
{
	unsigned	c;
	int			a;
	float		r, g, b;

	if (rt_texfilter.value > 0 && m->width > 1)
	{
		// bilinear on sRGB values (good enough for albedo)
		float fx = s - 0.5f, fy = t - 0.5f;
		int x0 = (int)floorf (fx), y0 = (int)floorf (fy);
		float wx = fx - x0, wy = fy - y0;
		unsigned c00 = RT_SampleTexel (m, x0, y0), c10 = RT_SampleTexel (m, x0+1, y0);
		unsigned c01 = RT_SampleTexel (m, x0, y0+1), c11 = RT_SampleTexel (m, x0+1, y0+1);
		float w00 = (1-wx)*(1-wy), w10 = wx*(1-wy), w01 = (1-wx)*wy, w11 = wx*wy;
		r = rt_srgb_lut[c00&255]*w00 + rt_srgb_lut[c10&255]*w10 + rt_srgb_lut[c01&255]*w01 + rt_srgb_lut[c11&255]*w11;
		g = rt_srgb_lut[(c00>>8)&255]*w00 + rt_srgb_lut[(c10>>8)&255]*w10 + rt_srgb_lut[(c01>>8)&255]*w01 + rt_srgb_lut[(c11>>8)&255]*w11;
		b = rt_srgb_lut[(c00>>16)&255]*w00 + rt_srgb_lut[(c10>>16)&255]*w10 + rt_srgb_lut[(c01>>16)&255]*w01 + rt_srgb_lut[(c11>>16)&255]*w11;
		c = (wx < 0.5f) ? ((wy < 0.5f) ? c00 : c01) : ((wy < 0.5f) ? c10 : c11);
		a = (int)(c >> 24);
	}
	else
	{
		c = RT_SampleTexel (m, (int)floorf (s), (int)floorf (t));
		a = (int)(c >> 24);
		r = rt_srgb_lut[c & 255];
		g = rt_srgb_lut[(c>>8) & 255];
		b = rt_srgb_lut[(c>>16) & 255];
	}
	*alpha = (a != RT_ALPHA_HOLE);
	if (a == RT_ALPHA_EMISSIVE || (m->flags & RT_MF_FULLBRIGHT))
	{
		float k = m->emissive_scale * rt_emissive.value;
		emissive[0] = r * k * m->emissive_color[0]; emissive[1] = g * k * m->emissive_color[1]; emissive[2] = b * k * m->emissive_color[2];
		// emissive texels still reflect a little
		albedo[0] = r * m->tint[0] * 0.5f; albedo[1] = g * m->tint[1] * 0.5f; albedo[2] = b * m->tint[2] * 0.5f;
	}
	else
	{
		emissive[0] = emissive[1] = emissive[2] = 0;
		albedo[0] = r * m->tint[0]; albedo[1] = g * m->tint[1]; albedo[2] = b * m->tint[2];
	}
}

/*
=================
RT_AlphaTest

Called by the traversal kernels for RT_TF_ALPHATEST triangles.
=================
*/
int RT_AlphaTest (const rt_mesh_t *mesh, int prim, float u, float v)
{
	const rt_tri_t *t = &mesh->tris[prim];
	const rt_vertex_t *v0 = &mesh->verts[t->v[0]], *v1 = &mesh->verts[t->v[1]], *v2 = &mesh->verts[t->v[2]];
	const rt_material_t *m = &rt_scene.mats[t->mat];
	float	w = 1.0f - u - v;
	float	s = v0->uv[0]*w + v1->uv[0]*u + v2->uv[0]*v;
	float	tt = v0->uv[1]*w + v1->uv[1]*u + v2->uv[1]*v;
	unsigned c = RT_SampleTexel (m, (int)floorf (s), (int)floorf (tt));
	return (c >> 24) != RT_ALPHA_HOLE;
}
