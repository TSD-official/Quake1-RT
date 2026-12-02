/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_lights.c -- light sources for the ray tracer
//
// Lights come from the map's entity lump (the same "light" entities the map
// compiler baked into the lightmaps, including ericw-tools falloff formulas,
// colors, spotlights, styles and sun/sky keys in worldspawn), from emissive
// (fullbright) world surfaces, and from the engine's dynamic lights.  For
// next-event estimation every BSP leaf and every world surface gets a list of
// the lights that can reach it (sphere of influence intersected with the PVS).

#include "rt_local.h"

#define DEFAULT_LIGHT		300.0f
#define LF_SCALE			128.0f
#define LIGHT_CUTOFF		1.0f		// map light units below which a light is ignored
#define MAX_LIGHT_RADIUS	4096.0f

typedef struct
{
	int		*ids;
	int		count, max;
} idlist_t;

static idlist_t	*leaf_lists;
static int		*surf_marker;

static void idlist_add (idlist_t *l, int id)
{
	if (l->count >= l->max)
	{
		l->max = l->max ? l->max * 2 : 8;
		l->ids = (int *)realloc (l->ids, l->max * sizeof(int));
	}
	l->ids[l->count++] = id;
}

static void idlist_free (idlist_t *l)
{
	if (l->ids) free (l->ids);
	l->ids = NULL; l->count = l->max = 0;
}

// keeps the RT_MAX_LIST_LIGHTS strongest lights (estimated at a reference point)
static void cap_light_list (int *ids, int *count, const float *refpoint)
{
	int		i, j, n = *count;
	float	score[4096];
	if (n <= RT_MAX_LIST_LIGHTS)
		return;
	if (n > 4096) n = 4096;
	for (i=0 ; i<n ; i++)
	{
		const rt_light_t *l = &rt_scene.lights[ids[i]];
		float dx = l->origin[0] - refpoint[0], dy = l->origin[1] - refpoint[1], dz = l->origin[2] - refpoint[2];
		float d2 = dx*dx + dy*dy + dz*dz + 64.0f;
		float p = l->power;
		if (l->type == RT_LIGHT_TRI) p *= 0.5f;
		score[i] = (l->falloff == RT_FALLOFF_INFINITE) ? 1e20f : p / d2;
	}
	// partial selection sort of the strongest RT_MAX_LIST_LIGHTS
	for (i=0 ; i<RT_MAX_LIST_LIGHTS ; i++)
	{
		int best = i;
		for (j=i+1 ; j<n ; j++)
			if (score[j] > score[best]) best = j;
		if (best != i)
		{
			int t = ids[i]; ids[i] = ids[best]; ids[best] = t;
			float ts = score[i]; score[i] = score[best]; score[best] = ts;
		}
	}
	*count = RT_MAX_LIST_LIGHTS;
}

static rt_light_t *alloc_light (void)
{
	if (rt_scene.numlights >= rt_scene.maxlights)
	{
		rt_scene.maxlights = rt_scene.maxlights ? rt_scene.maxlights * 2 : 1024;
		rt_scene.lights = (rt_light_t *)realloc (rt_scene.lights, rt_scene.maxlights * sizeof(rt_light_t));
		if (!rt_scene.lights)
			Sys_Error ("RT: out of memory (lights)");
	}
	memset (&rt_scene.lights[rt_scene.numlights], 0, sizeof(rt_light_t));
	return &rt_scene.lights[rt_scene.numlights++];
}

void RT_LightsFree (void)
{
	int		i;
	if (rt_scene.lights) free (rt_scene.lights);
	rt_scene.lights = NULL;
	rt_scene.numlights = rt_scene.maxlights = rt_scene.numstaticlights = 0;
	if (leaf_lists)
	{
		for (i=0 ; i<rt_scene.numleafs ; i++)
			idlist_free (&leaf_lists[i]);
		free (leaf_lists);
		leaf_lists = NULL;
	}
	if (rt_scene.lightlist_data) free (rt_scene.lightlist_data);
	rt_scene.lightlist_data = NULL;
	rt_scene.lightlist_size = 0;
	if (rt_scene.leaf_lightlist) free (rt_scene.leaf_lightlist);
	rt_scene.leaf_lightlist = NULL;
}

/*
=================
RT_LightFalloff

Map compiler light formulas (tyrutils/ericw-tools "delay" key), in light units.
=================
*/
float RT_LightFalloff (const rt_light_t *l, float dist)
{
	float	light = l->intensity, atten = l->atten > 0 ? l->atten : 1.0f;
	float	r;

	if (rt_falloff.value > 0)
	{
		// physical: match the compiler's linear light at a reference distance
		float ref = light / atten * 0.5f;
		if (ref < 32) ref = 32;
		r = light * 0.5f * (ref*ref) / (dist*dist + 1.0f);
		return r;
	}
	switch (l->falloff)
	{
	default:
	case RT_FALLOFF_LINEAR:
		r = light - dist * atten;
		break;
	case RT_FALLOFF_INVERSE:
		r = light / (dist / LF_SCALE * atten);
		break;
	case RT_FALLOFF_INVERSE2:
		r = light / ((dist / LF_SCALE) * (dist / LF_SCALE) * atten);
		break;
	case RT_FALLOFF_INFINITE:
		r = light;
		break;
	case RT_FALLOFF_LOCALMIN:
		r = light;
		break;
	case RT_FALLOFF_INVERSE2A:
		{
			float d = dist / LF_SCALE + 1.0f;
			r = light / (d * d * atten);
		}
		break;
	}
	if (r > light) r = light;		// compilers clamp to the light value
	return r > 0 ? r : 0;
}

static float light_cutoff_radius (const rt_light_t *l)
{
	float	light = fabsf (l->intensity), atten = l->atten > 0 ? l->atten : 1.0f, r;
	if (rt_falloff.value > 0)
	{
		float ref = light / atten * 0.5f;
		if (ref < 32) ref = 32;
		r = ref * sqrtf (light * 0.5f / LIGHT_CUTOFF);
	}
	else
	{
		switch (l->falloff)
		{
		default:
		case RT_FALLOFF_LINEAR:		r = (light - LIGHT_CUTOFF) / atten; break;
		case RT_FALLOFF_INVERSE:	r = LF_SCALE * light / (atten * LIGHT_CUTOFF); break;
		case RT_FALLOFF_INVERSE2:	r = LF_SCALE * sqrtf (light / (atten * LIGHT_CUTOFF)); break;
		case RT_FALLOFF_INFINITE:
		case RT_FALLOFF_LOCALMIN:	r = MAX_LIGHT_RADIUS; break;
		case RT_FALLOFF_INVERSE2A:	r = LF_SCALE * (sqrtf (light / (atten * LIGHT_CUTOFF)) - 1.0f); break;
		}
	}
	if (r > MAX_LIGHT_RADIUS) r = MAX_LIGHT_RADIUS;
	if (r < 0) r = 0;
	return r;
}

/*
=================
entity parsing helpers
=================
*/
#define MAX_EPAIRS	64
typedef struct
{
	char	key[64];
	char	value[256];
} epair_t;

typedef struct
{
	int		numpairs;
	epair_t	pairs[MAX_EPAIRS];
} entdef_t;

static const char *parse_entity (const char *data, entdef_t *ent)
{
	ent->numpairs = 0;
	data = COM_Parse ((char *)data);
	if (!data)
		return NULL;
	if (com_token[0] != '{')
		return NULL;
	for (;;)
	{
		data = COM_Parse ((char *)data);
		if (!data)
			return NULL;
		if (com_token[0] == '}')
			break;
		if (ent->numpairs < MAX_EPAIRS)
		{
			strncpy (ent->pairs[ent->numpairs].key, com_token, 63);
			ent->pairs[ent->numpairs].key[63] = 0;
		}
		data = COM_Parse ((char *)data);
		if (!data)
			return NULL;
		if (ent->numpairs < MAX_EPAIRS)
		{
			strncpy (ent->pairs[ent->numpairs].value, com_token, 255);
			ent->pairs[ent->numpairs].value[255] = 0;
			ent->numpairs++;
		}
	}
	return data;
}

static const char *ent_value (const entdef_t *ent, const char *key)
{
	int		i;
	for (i=0 ; i<ent->numpairs ; i++)
		if (!strcmp (ent->pairs[i].key, key))
			return ent->pairs[i].value;
	return NULL;
}

static float ent_float (const entdef_t *ent, const char *key, float def)
{
	const char *v = ent_value (ent, key);
	return v ? (float)atof (v) : def;
}

static int ent_vector (const entdef_t *ent, const char *key, float *out)
{
	const char *v = ent_value (ent, key);
	if (!v) return 0;
	out[0] = out[1] = out[2] = 0;
	return sscanf (v, "%f %f %f", &out[0], &out[1], &out[2]) >= 1;
}

static void parse_color (const entdef_t *ent, const char *key, float *color)
{
	float	c[3], mx;
	color[0] = color[1] = color[2] = 1.0f;
	if (!ent_vector (ent, key, c))
		return;
	if (sscanf (ent_value (ent, key), "%f %f %f", &c[0], &c[1], &c[2]) < 3)
		return;
	mx = c[0];
	if (c[1] > mx) mx = c[1];
	if (c[2] > mx) mx = c[2];
	if (mx <= 0)
		return;
	// map colors are relative (0-255 or 0-1); normalize so that the brightest channel is 1
	color[0] = c[0] / mx;
	color[1] = c[1] / mx;
	color[2] = c[2] / mx;
}

static void vec_from_mangle (const float *mangle, float *out)
{
	float	yaw = mangle[0] * (RT_PI / 180.0f), pitch = mangle[1] * (RT_PI / 180.0f);
	out[0] = cosf (yaw) * cosf (pitch);
	out[1] = sinf (yaw) * cosf (pitch);
	out[2] = sinf (pitch);
}

/*
=================
RT_ParseWorldspawn

Sun, sky dome, skybox and fog keys.
=================
*/
void RT_ParseWorldspawn (const char *entities)
{
	entdef_t	ent;
	rt_sun_t	*sun = &rt_scene.sun;
	float		mangle[3], v[3];
	const char	*s;

	memset (sun, 0, sizeof(*sun));
	rt_scene.map_fog_density = rt_scene.fog[0] = 0;
	if (!entities || !parse_entity (entities, &ent))
		return;

	sun->intensity = ent_float (&ent, "_sunlight", 0);
	if (sun->intensity > 0)
	{
		sun->present = 1;
		parse_color (&ent, "_sunlight_color", sun->color);
		mangle[0] = 0; mangle[1] = -90; mangle[2] = 0;
		if (!ent_vector (&ent, "_sun_mangle", mangle))
			ent_vector (&ent, "_sunlight_mangle", mangle);
		vec_from_mangle (mangle, v);
		// the mangle is the direction the light travels; we store the direction to the sun
		sun->dir[0] = -v[0]; sun->dir[1] = -v[1]; sun->dir[2] = -v[2];
		RT_Normalize (sun->dir);
		sun->deviance = ent_float (&ent, "_sunlight_penumbra", ent_float (&ent, "_sun_deviance", 0));
	}
	sun->sky_intensity = ent_float (&ent, "_sunlight2", 0);
	parse_color (&ent, "_sunlight2_color", sun->sky_color);
	sun->ground_intensity = ent_float (&ent, "_sunlight3", 0);
	parse_color (&ent, "_sunlight3_color", sun->ground_color);

	s = ent_value (&ent, "_sky");
	if (!s) s = ent_value (&ent, "sky");
	if (!s) s = ent_value (&ent, "skyname");
	if (s && s[0])
		RT_LoadSkybox (s);

	s = ent_value (&ent, "fog");
	if (s)
		sscanf (s, "%f %f %f %f", &rt_scene.fog[0], &rt_scene.fog[1], &rt_scene.fog[2], &rt_scene.fog[3]);
	rt_scene.map_fog_density = rt_scene.fog[0];

	rt_scene.ambient[0] = rt_scene.ambient[1] = rt_scene.ambient[2] = 0;
	if (ent_vector (&ent, "_minlight_color", v))
	{
		float mn = ent_float (&ent, "light", 0) / 128.0f;
		parse_color (&ent, "_minlight_color", v);
		rt_scene.ambient[0] = v[0] * mn; rt_scene.ambient[1] = v[1] * mn; rt_scene.ambient[2] = v[2] * mn;
	}

	Con_DPrintf ("RT: sun %s (%.0f, mangle %.0f %.0f), sky dome %.0f, skybox %s\n",
		sun->present ? "yes" : "no", sun->intensity, mangle[0], mangle[1], sun->sky_intensity, rt_scene.sky.has_box ? rt_scene.sky.name : "none");
}

/*
=================
surface light templates (ericw-tools "_surface" key on light entities)
=================
*/
typedef struct
{
	char	texture[32];
	float	light;
	float	color[3];
	int		spotlight;
} surflight_t;

static surflight_t	surflights[256];
static int			numsurflights;

void RT_ParseSurfaceLights (const char *entities)
{
	entdef_t	ent;
	const char	*data = entities;

	numsurflights = 0;
	if (!entities)
		return;
	while ((data = parse_entity (data, &ent)) != NULL)
	{
		const char *cn = ent_value (&ent, "classname");
		const char *tex = ent_value (&ent, "_surface");
		surflight_t *sl;
		int i;
		if (!cn || strncmp (cn, "light", 5) || !tex || !tex[0])
			continue;
		for (i=0 ; i<numsurflights ; i++)
			if (!Q_strcasecmp (surflights[i].texture, (char *)tex))
				break;
		if (i == numsurflights)
		{
			if (numsurflights >= 256)
				break;
			numsurflights++;
		}
		sl = &surflights[i];
		strncpy (sl->texture, tex, sizeof(sl->texture)-1);
		sl->texture[sizeof(sl->texture)-1] = 0;
		sl->light = ent_float (&ent, "light", DEFAULT_LIGHT);
		parse_color (&ent, "_color", sl->color);
		sl->spotlight = (int)ent_float (&ent, "_surface_spotlight", 0);
	}
	Con_DPrintf ("RT: %i surface light templates\n", numsurflights);
}

int RT_SurfaceLightForTexture (const char *name, float *light, float *color, int *spotlight)
{
	int		i;
	for (i=0 ; i<numsurflights ; i++)
	{
		if (!Q_strcasecmp (surflights[i].texture, (char *)name))
		{
			*light = surflights[i].light;
			color[0] = surflights[i].color[0]; color[1] = surflights[i].color[1]; color[2] = surflights[i].color[2];
			*spotlight = surflights[i].spotlight;
			return 1;
		}
	}
	return 0;
}

/*
=================
parse_lights

Every entity whose classname starts with "light".
=================
*/
static void find_target_origin (const char *entities, const char *target, float *out)
{
	entdef_t	ent;
	const char	*data = entities;
	while ((data = parse_entity (data, &ent)) != NULL)
	{
		const char *tn = ent_value (&ent, "targetname");
		if (tn && !strcmp (tn, target))
		{
			if (ent_vector (&ent, "origin", out))
				return;
		}
	}
}

static void parse_lights (const char *entities)
{
	entdef_t	ent;
	const char	*data = entities;
	int			count = 0;

	while ((data = parse_entity (data, &ent)) != NULL)
	{
		const char *cn = ent_value (&ent, "classname");
		rt_light_t *l;
		float		mangle[3], target[3];
		const char	*tgt;

		if (!cn || strncmp (cn, "light", 5))
			continue;
		if (ent_value (&ent, "_surface"))
			continue;			// surface light template, not a point light
		l = alloc_light ();
		l->type = RT_LIGHT_POINT;
		if (!ent_vector (&ent, "origin", l->origin))
			l->origin[0] = l->origin[1] = l->origin[2] = 0;
		l->intensity = ent_float (&ent, "light", DEFAULT_LIGHT);
		if (l->intensity <= 0)
		{
			rt_scene.numlights--;		// negative (anti) lights are not supported
			continue;
		}
		parse_color (&ent, "_color", l->color);
		// Warm, finite-sized fire sources; explicit map settings take precedence.
		if (!strcmp (cn, "light_torch_small_walltorch") ||
			!strcmp (cn, "light_flame_large_yellow") || !strcmp (cn, "light_flame_small_yellow"))
		{
			if (!ent_value (&ent, "_color"))
			{
				l->color[0] = 1.0f; l->color[1] = 0.55f; l->color[2] = 0.20f;
			}
			l->size = 2.0f;
			l->flame = 1;
		}
		l->atten = ent_float (&ent, "wait", 1.0f);
		if (l->atten <= 0) l->atten = 1.0f;
		l->falloff = (int)ent_float (&ent, "delay", 0);
		l->style = (int)ent_float (&ent, "style", 0);
		if (l->style < 0 || l->style >= RT_MAX_LIGHTSTYLES) l->style = 0;
		l->size = ent_float (&ent, "_deviance", l->size);
		l->intensity *= rt_lightscale.value > 0 ? 1.0f : 1.0f;

		// spotlights: "mangle" or "target"
		tgt = ent_value (&ent, "target");
		if (ent_vector (&ent, "mangle", mangle))
		{
			vec_from_mangle (mangle, l->dir);
			l->type = RT_LIGHT_SPOT;
		}
		else if (tgt && tgt[0])
		{
			target[0] = l->origin[0]; target[1] = l->origin[1]; target[2] = l->origin[2] - 64;
			find_target_origin (entities, tgt, target);
			l->dir[0] = target[0] - l->origin[0];
			l->dir[1] = target[1] - l->origin[1];
			l->dir[2] = target[2] - l->origin[2];
			RT_Normalize (l->dir);
			l->type = RT_LIGHT_SPOT;
		}
		if (l->type == RT_LIGHT_SPOT)
		{
			float angle = ent_float (&ent, "angle", 40.0f);
			float soft = ent_float (&ent, "_softangle", 0);
			if (angle <= 0) angle = 40.0f;
			if (soft <= 0 || soft > angle) soft = angle * 0.8f;
			l->cos_outer = cosf (angle * 0.5f * RT_PI / 180.0f);
			l->cos_inner = cosf (soft * 0.5f * RT_PI / 180.0f);
		}
		l->radius = light_cutoff_radius (l);
		l->power = l->intensity * (0.2126f*l->color[0] + 0.7152f*l->color[1] + 0.0722f*l->color[2]);
		l->leaf = RT_PointLeaf (l->origin);
		count++;
	}
	Con_DPrintf ("RT: %i light entities\n", count);
}

/*
=================
RT_AddEmissiveLights

World triangles with emissive materials become area lights.
=================
*/
void RT_AddEmissiveLights (void)
{
	rt_mesh_t	*mesh;
	int			i, count = 0;

	if (rt_scene.world_mesh < 0)
		return;
	mesh = rt_scene.meshes[rt_scene.world_mesh];
	for (i=0 ; i<mesh->numtris ; i++)
	{
		const rt_tri_t *t = &mesh->tris[i];
		const rt_material_t *m = &rt_scene.mats[t->mat];
		float	e[3], lum, area, c[3], n[3];
		const float *v0, *v1, *v2;
		rt_light_t *l;
		float	e1[3], e2[3];

		if (!(m->flags & (RT_MF_EMISSIVE | RT_MF_FULLBRIGHT)) || (m->flags & RT_MF_SKY))
			continue;
		e[0] = m->emissive_avg[0] * rt_emissive.value;
		e[1] = m->emissive_avg[1] * rt_emissive.value;
		e[2] = m->emissive_avg[2] * rt_emissive.value;
		lum = RT_Luminance (e);
		if (lum < 0.002f)
			continue;
		v0 = mesh->verts[t->v[0]].pos; v1 = mesh->verts[t->v[1]].pos; v2 = mesh->verts[t->v[2]].pos;
		e1[0] = v1[0]-v0[0]; e1[1] = v1[1]-v0[1]; e1[2] = v1[2]-v0[2];
		e2[0] = v2[0]-v0[0]; e2[1] = v2[1]-v0[1]; e2[2] = v2[2]-v0[2];
		RT_Cross (e1, e2, n);
		area = 0.5f * RT_Normalize (n);
		if (area < 1.0f)
			continue;
		if (rt_scene.numlights >= RT_MAX_LIGHTS)
			break;
		l = alloc_light ();
		l->type = RT_LIGHT_TRI;
		l->tri = i;
		l->area = area;
		c[0] = (v0[0]+v1[0]+v2[0]) / 3; c[1] = (v0[1]+v1[1]+v2[1]) / 3; c[2] = (v0[2]+v1[2]+v2[2]) / 3;
		l->origin[0] = c[0]; l->origin[1] = c[1]; l->origin[2] = c[2];
		// surface normal from the plane (triangles are two sided; use the surface's orientation)
		if (t->surf != 0xffffffffu)
		{
			const rt_surf_t *s = &rt_scene.surfs[t->surf];
			l->dir[0] = s->normal[0]; l->dir[1] = s->normal[1]; l->dir[2] = s->normal[2];
		}
		else
		{
			l->dir[0] = n[0]; l->dir[1] = n[1]; l->dir[2] = n[2];
		}
		l->color[0] = e[0]; l->color[1] = e[1]; l->color[2] = e[2];
		l->intensity = lum * area;				// power
		l->power = l->intensity;
		// cutoff where irradiance equivalent drops below ~0.5/128
		l->radius = sqrtf (lum * area / (RT_PI * 0.004f));
		if (l->radius > MAX_LIGHT_RADIUS) l->radius = MAX_LIGHT_RADIUS;
		if (l->radius < 64) l->radius = 64;
		l->style = 0;
		l->leaf = RT_PointLeaf (l->origin);
		count++;
	}
	Con_DPrintf ("RT: %i emissive triangle lights\n", count);
}

/*
=================
RT_BuildLightLists

For every leaf: lights whose sphere of influence touches the leaf and whose
origin leaf can see it (PVS).  For every world surface: union over its leaves.
=================
*/
static int sphere_touches_box (const float *c, float r, const float *bmin, const float *bmax)
{
	float	d = 0, v;
	int		i;
	for (i=0 ; i<3 ; i++)
	{
		if (c[i] < bmin[i]) { v = bmin[i] - c[i]; d += v*v; }
		else if (c[i] > bmax[i]) { v = c[i] - bmax[i]; d += v*v; }
	}
	return d <= r*r;
}

void RT_BuildLightLists (void)
{
	model_t		*world = cl.worldmodel;
	int			numleafs = world->numleafs + 1;		// leaf 0 is the solid leaf
	int			i, j, total, pos;
	byte		*pvs;
	idlist_t	*surf_lists;
	int			*surf_leafcount;

	rt_scene.numleafs = numleafs;
	leaf_lists = (idlist_t *)calloc (numleafs, sizeof(idlist_t));
	pvs = (byte *)malloc ((numleafs + 7) / 8 + 8);

	for (i=0 ; i<rt_scene.numstaticlights ; i++)
	{
		const rt_light_t *l = &rt_scene.lights[i];
		mleaf_t	*leaf = &world->leafs[l->leaf];
		byte	*lpvs;
		int		allvis;

		lpvs = Mod_LeafPVS (leaf, world);
		memcpy (pvs, lpvs, (world->numleafs + 7) / 8);
		allvis = (l->leaf == 0);		// in solid: PVS unknown, use distance only
		for (j=1 ; j<numleafs ; j++)
		{
			const mleaf_t *lf = &world->leafs[j];
			if (!allvis && !(pvs[(j-1) >> 3] & (1 << ((j-1) & 7))))
				continue;
			if (!sphere_touches_box (l->origin, l->radius, lf->minmaxs, lf->minmaxs + 3))
				continue;
			idlist_add (&leaf_lists[j], i);
		}
	}

	// surfaces: union of the lists of all leaves that reference them
	surf_lists = (idlist_t *)calloc (rt_scene.numsurfs, sizeof(idlist_t));
	surf_marker = (int *)malloc (rt_scene.numsurfs * sizeof(int));
	surf_leafcount = (int *)calloc (rt_scene.numsurfs, sizeof(int));
	for (i=0 ; i<rt_scene.numsurfs ; i++)
		surf_marker[i] = -1;
	{
		// per surface we need a "last light added" marker; process light-major to dedupe cheaply
		int *last = (int *)malloc (rt_scene.numsurfs * sizeof(int));
		for (i=0 ; i<rt_scene.numsurfs ; i++) last[i] = -1;
		for (j=1 ; j<numleafs ; j++)
		{
			const mleaf_t *lf = &world->leafs[j];
			int k, m;
			for (m=0 ; m<lf->nummarksurfaces ; m++)
			{
				int si = (int)(lf->firstmarksurface[m] - world->surfaces);
				if (si < 0 || si >= rt_scene.numsurfs)
					continue;
				surf_leafcount[si]++;
				if (rt_scene.surfs[si].leaf < 0)
					rt_scene.surfs[si].leaf = j;
				for (k=0 ; k<leaf_lists[j].count ; k++)
				{
					int li = leaf_lists[j].ids[k];
					// dedupe: a light is appended at most once per surface (lists are sorted by light id within a leaf,
					// but across leaves the same light can appear; check the current list tail / marker)
					if (last[si] == li)
						continue;
					{
						// linear check against existing entries (lists are short)
						int q, found = 0;
						idlist_t *sl = &surf_lists[si];
						for (q=sl->count-1 ; q>=0 && q>sl->count-64 ; q--)
							if (sl->ids[q] == li) { found = 1; break; }
						if (found) continue;
					}
					idlist_add (&surf_lists[si], li);
					last[si] = li;
				}
			}
		}
		free (last);
	}

	// cap the lists to the strongest lights (bounded shading cost on maps with thousands of lights)
	for (i=0 ; i<rt_scene.numsurfs ; i++)
	{
		if (surf_lists[i].count > RT_MAX_LIST_LIGHTS)
		{
			float ref[3];
			int lf = rt_scene.surfs[i].leaf;
			if (lf > 0)
			{
				float bmin[3], bmax[3];
				RT_LeafBounds (lf, bmin, bmax);
				ref[0] = 0.5f*(bmin[0]+bmax[0]); ref[1] = 0.5f*(bmin[1]+bmax[1]); ref[2] = 0.5f*(bmin[2]+bmax[2]);
			}
			else
			{
				ref[0] = rt_scene.surfs[i].normal[0] * rt_scene.surfs[i].dist;
				ref[1] = rt_scene.surfs[i].normal[1] * rt_scene.surfs[i].dist;
				ref[2] = rt_scene.surfs[i].normal[2] * rt_scene.surfs[i].dist;
			}
			cap_light_list (surf_lists[i].ids, &surf_lists[i].count, ref);
		}
	}
	for (j=0 ; j<numleafs ; j++)
	{
		if (leaf_lists[j].count > RT_MAX_LIST_LIGHTS)
		{
			float bmin[3], bmax[3], ref[3];
			RT_LeafBounds (j, bmin, bmax);
			ref[0] = 0.5f*(bmin[0]+bmax[0]); ref[1] = 0.5f*(bmin[1]+bmax[1]); ref[2] = 0.5f*(bmin[2]+bmax[2]);
			cap_light_list (leaf_lists[j].ids, &leaf_lists[j].count, ref);
		}
	}

	// flatten: [count, ids...] per surface, then per leaf
	total = 0;
	for (i=0 ; i<rt_scene.numsurfs ; i++)
		total += 1 + surf_lists[i].count;
	for (j=0 ; j<numleafs ; j++)
		total += 1 + leaf_lists[j].count;
	rt_scene.lightlist_data = (int *)malloc ((total + 1 + RT_FRAME_LIGHTLIST) * sizeof(int));
	rt_scene.lightlist_size = total;
	rt_scene.lightlist_capacity = total + RT_FRAME_LIGHTLIST;
	rt_scene.frame_lightlist_pos = total;
	pos = 0;
	for (i=0 ; i<rt_scene.numsurfs ; i++)
	{
		rt_scene.surfs[i].lightlist = pos;
		rt_scene.lightlist_data[pos++] = surf_lists[i].count;
		memcpy (&rt_scene.lightlist_data[pos], surf_lists[i].ids, surf_lists[i].count * sizeof(int));
		pos += surf_lists[i].count;
		idlist_free (&surf_lists[i]);
	}
	rt_scene.leaf_lightlist = (int *)malloc (numleafs * sizeof(int));
	for (j=0 ; j<numleafs ; j++)
	{
		rt_scene.leaf_lightlist[j] = pos;
		rt_scene.lightlist_data[pos++] = leaf_lists[j].count;
		memcpy (&rt_scene.lightlist_data[pos], leaf_lists[j].ids, leaf_lists[j].count * sizeof(int));
		pos += leaf_lists[j].count;
		idlist_free (&leaf_lists[j]);
	}
	free (leaf_lists);
	leaf_lists = NULL;
	free (surf_lists);
	free (surf_marker);
	surf_marker = NULL;
	free (surf_leafcount);
	free (pvs);
	Con_DPrintf ("RT: light lists: %i entries (%.1f per surface)\n", total, rt_scene.numsurfs ? (float)total / rt_scene.numsurfs : 0.0f);
}

/*
=================
RT_InstanceLightList

Builds a per-frame light list for a dynamic object from its world bounds:
lights whose sphere of influence touches the box and that are potentially
visible from the object's leaf.  Returns an offset into lightlist_data.
=================
*/
int RT_InstanceLightList (const float *bmin, const float *bmax)
{
	model_t	*world = cl.worldmodel;
	float	c[3], probe[3];
	int		leaf, i, k, start, count = 0;
	byte	*pvs = NULL;
	int		allvis = 1;
	static const float probes[7][3] = { {0,0,0}, {0,0,1}, {0,0,-1}, {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0} };

	if (!rt_scene.lightlist_data || !world)
		return -1;
	if (rt_scene.frame_lightlist_pos + 1 + rt_scene.numstaticlights > rt_scene.lightlist_capacity)
		return -1;

	c[0] = 0.5f*(bmin[0]+bmax[0]); c[1] = 0.5f*(bmin[1]+bmax[1]); c[2] = 0.5f*(bmin[2]+bmax[2]);
	// find a non-solid leaf near the object (brush models are solid inside)
	for (k=0 ; k<7 ; k++)
	{
		float ext = 0.5f*(bmax[k==0?0:(k<3?2:(k<5?0:1))] - bmin[k==0?0:(k<3?2:(k<5?0:1))]) + 8.0f;
		probe[0] = c[0] + probes[k][0]*ext;
		probe[1] = c[1] + probes[k][1]*ext;
		probe[2] = c[2] + probes[k][2]*ext;
		leaf = RT_PointLeaf (probe);
		if (leaf > 0)
		{
			pvs = Mod_LeafPVS (&world->leafs[leaf], world);
			allvis = 0;
			break;
		}
	}

	start = rt_scene.frame_lightlist_pos;
	for (i=0 ; i<rt_scene.numstaticlights ; i++)
	{
		const rt_light_t *l = &rt_scene.lights[i];
		if (!allvis && l->leaf > 0 && !(pvs[(l->leaf-1) >> 3] & (1 << ((l->leaf-1) & 7))))
			continue;
		if (!sphere_touches_box (l->origin, l->radius, bmin, bmax))
			continue;
		rt_scene.lightlist_data[start + 1 + count++] = i;
	}
	if (count > RT_MAX_LIST_LIGHTS)
		cap_light_list (&rt_scene.lightlist_data[start + 1], &count, c);
	rt_scene.lightlist_data[start] = count;
	rt_scene.frame_lightlist_pos = start + 1 + count;
	return start;
}

/*
=================
RT_LightsNewMap
=================
*/
void RT_LightsNewMap (void)
{
	RT_LightsFree ();
	RT_ParseWorldspawn (cl.worldmodel->entities);
	parse_lights (cl.worldmodel->entities);
	RT_AddEmissiveLights ();
	rt_scene.numstaticlights = rt_scene.numlights;
	RT_BuildLightLists ();
}

/*
=================
RT_LightsFrame

Light styles and dynamic lights for the current frame.
=================
*/
void RT_LightsFrame (void)
{
	int		i, j, k;

	rt_scene.fog[0] = rt_fog_override.value < 0 ? rt_scene.map_fog_density : RT_Clamp (rt_fog_override.value, 0, 1);

	// animated light styles (same table as R_AnimateLight)
	i = (int)(cl.time * 10);
	for (j=0 ; j<RT_MAX_LIGHTSTYLES ; j++)
	{
		if (!cl_lightstyle[j].length || rt_lightstyles.value <= 0)
		{
			rt_scene.lightstyle[j] = 1.0f;
			continue;
		}
		k = i % cl_lightstyle[j].length;
		k = cl_lightstyle[j].map[k] - 'a';
		rt_scene.lightstyle[j] = k * 22 / 256.0f;
	}
	rt_scene.lightstyle[0] = 1.0f;

	for (i=0 ; i<rt_scene.numstaticlights ; i++)
		if (rt_scene.lights[i].type == RT_LIGHT_FLAME)
			rt_scene.lights[i].type = RT_LIGHT_POINT;

	// dynamic lights are appended after the static ones every frame
	rt_scene.numlights = rt_scene.numstaticlights;
	rt_scene.dlight_list = rt_scene.numstaticlights;
	if (rt_dlights.value > 0)
	{
		for (i=0 ; i<MAX_DLIGHTS ; i++)
		{
			const dlight_t *dl = &cl_dlights[i];
			rt_light_t *l;
			float scale;
			if (dl->die < cl.time || dl->radius <= 0)
				continue;
			l = alloc_light ();
			l->type = RT_LIGHT_DLIGHT;
			l->origin[0] = dl->origin[0]; l->origin[1] = dl->origin[1]; l->origin[2] = dl->origin[2];
			if (dl->color[0] > 0 || dl->color[1] > 0 || dl->color[2] > 0)
			{
				l->color[0] = dl->color[0]; l->color[1] = dl->color[1]; l->color[2] = dl->color[2];
			}
			else
				l->color[0] = l->color[1] = l->color[2] = 1.0f;
			// classic dlight falloff: linear to zero at the radius; the per-light
			// brightness (explosion flash) scales the slope so the edge stays at zero
			scale = rt_dlights.value * (dl->brightness > 0 ? dl->brightness : 1.0f);
			l->intensity = dl->radius * scale;
			l->atten = scale;
			l->falloff = RT_FALLOFF_LINEAR;
			l->radius = dl->radius;
			l->size = dl->brightness > 1.0f ? 16.0f : 8.0f;
			l->style = 0;
			l->power = l->intensity;
		}
	}
}

// Bind map fire lights to the actual animated instance after scene construction.
// Keep their existing PVS/importance lists, replacing (not adding to) the point
// source only in PT. Unmatched sources retain the original map lighting.
void RT_FlameLightsFrame (void)
{
	int i, j, count = 0;
	// (with the fire as volumes, rt_flame.c, its light stays a point inside them)
	if (rt_pathtrace.value <= 0 || rt_scene.statics || rt_scene.flames) return;
	for (i=0 ; i<rt_scene.numinsts ; i++)
	{
		const rt_instance_t *in = &rt_scene.insts[i];
		const rt_mesh_t *mesh = rt_scene.meshes[in->mesh];
		int best = -1;
		float bestdist = 32.0f * 32.0f;
		if (!(mesh->flags & RT_MESH_ALIAS) || !mesh->numtris ||
			!(rt_scene.mats[in->skin].flags & RT_MF_FLAME)) continue;
		for (j=0 ; j<rt_scene.numstaticlights ; j++)
		{
			const rt_light_t *l = &rt_scene.lights[j];
			float d[3], dist;
			if (!l->flame || l->type != RT_LIGHT_POINT) continue;
			d[0] = l->origin[0] - in->xform[0][3];
			d[1] = l->origin[1] - in->xform[1][3];
			d[2] = l->origin[2] - in->xform[2][3];
			dist = RT_Dot (d, d);
			if (dist < bestdist) { bestdist = dist; best = j; }
		}
		if (best >= 0)
		{
			rt_scene.lights[best].type = RT_LIGHT_FLAME;
			rt_scene.lights[best].tri = i;
			count++;
		}
	}
	if (rt_scene.framecount == 0)
		Con_DPrintf ("RT: %i animated flame mesh lights\n", count);
}
