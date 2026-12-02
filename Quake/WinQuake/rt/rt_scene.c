/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_scene.c -- builds the ray tracing scene from Quake's models and entities
//
// World and brush submodels become static meshes at map load.  Alias models
// get one mesh per (model, frame) built lazily and cached, so animation costs
// nothing per frame beyond a top-level rebuild.  A model between two frames
// (r_lerpmodels) is drawn from a mesh of its entity's own, rebuilt every frame
// while it blends.  Sprites and particles are camera facing quads regenerated
// every frame.

#include "rt_local.h"
#include "r_local.h"

rt_scene_t	rt_scene;

extern cvar_t		r_drawviewmodel;
extern particle_t	*active_particles;

int RT_CountParticles (void)
{
	const particle_t *p;
	int		n = 0;
	for (p=active_particles ; p ; p=p->next)
		n++;
	return n;
}

#ifndef NUMVERTEXNORMALS
#define NUMVERTEXNORMALS	162
#endif

static float	rt_anorms[NUMVERTEXNORMALS][3] = {
#include "anorms.h"
};

//============================================================================
// mesh management
//============================================================================
rt_mesh_t *RT_AllocMesh (void)
{
	rt_mesh_t	*m;
	int			i;

	for (i=0 ; i<rt_scene.nummeshes ; i++)
		if (!rt_scene.meshes[i])
			break;
	if (i == rt_scene.nummeshes)
	{
		if (rt_scene.nummeshes >= RT_MAX_MESHES)
			Sys_Error ("RT: too many meshes");
		rt_scene.nummeshes++;
	}
	m = (rt_mesh_t *)calloc (1, sizeof(rt_mesh_t));
	m->gpu_id = -1;
	rt_scene.meshes[i] = m;
	return m;
}

static int mesh_index (const rt_mesh_t *m)
{
	int		i;
	for (i=0 ; i<rt_scene.nummeshes ; i++)
		if (rt_scene.meshes[i] == m)
			return i;
	return -1;
}

void RT_FreeMesh (rt_mesh_t *mesh)
{
	int		i = mesh_index (mesh);
	RT_FreeMeshBVH (mesh);
	if (mesh->verts) free (mesh->verts);
	if (mesh->tris) free (mesh->tris);
	free (mesh);
	if (i >= 0)
		rt_scene.meshes[i] = NULL;
}

static void mesh_bounds (rt_mesh_t *mesh)
{
	int		i;
	mesh->bmin[0] = mesh->bmin[1] = mesh->bmin[2] = 1e30f;
	mesh->bmax[0] = mesh->bmax[1] = mesh->bmax[2] = -1e30f;
	for (i=0 ; i<mesh->numverts ; i++)
	{
		const float *p = mesh->verts[i].pos;
		if (p[0] < mesh->bmin[0]) mesh->bmin[0] = p[0];
		if (p[1] < mesh->bmin[1]) mesh->bmin[1] = p[1];
		if (p[2] < mesh->bmin[2]) mesh->bmin[2] = p[2];
		if (p[0] > mesh->bmax[0]) mesh->bmax[0] = p[0];
		if (p[1] > mesh->bmax[1]) mesh->bmax[1] = p[1];
		if (p[2] > mesh->bmax[2]) mesh->bmax[2] = p[2];
	}
}

void RT_MeshFinish (rt_mesh_t *mesh)
{
	if (rt_scene.cpu_bvh)
		RT_BuildMeshBVH (mesh);		// also computes the bounds
	else
	{
		RT_FreeMeshBVH (mesh);		// the GPU builds its own acceleration structures
		mesh_bounds (mesh);
	}
	mesh->gpu_version++;
}

void RT_BuildMissingBVHs (void)
{
	int		i;
	for (i=0 ; i<rt_scene.nummeshes ; i++)
	{
		rt_mesh_t *m = rt_scene.meshes[i];
		if (m && m->numtris > 0 && !m->nodes)
			RT_BuildMeshBVH (m);
	}
}

static void free_all_meshes (void)
{
	int		i;
	for (i=0 ; i<rt_scene.nummeshes ; i++)
		if (rt_scene.meshes[i])
			RT_FreeMesh (rt_scene.meshes[i]);
	rt_scene.nummeshes = 0;
	rt_scene.world_mesh = -1;
	if (rt_scene.bmodel_mesh) free (rt_scene.bmodel_mesh);
	rt_scene.bmodel_mesh = NULL;
	rt_scene.numbmodels = 0;
}

//============================================================================
// transforms
//============================================================================
void RT_TransformPoint (const float m[3][4], const float *p, float *out)
{
	out[0] = m[0][0]*p[0] + m[0][1]*p[1] + m[0][2]*p[2] + m[0][3];
	out[1] = m[1][0]*p[0] + m[1][1]*p[1] + m[1][2]*p[2] + m[1][3];
	out[2] = m[2][0]*p[0] + m[2][1]*p[1] + m[2][2]*p[2] + m[2][3];
}

void RT_TransformDir (const float m[3][4], const float *d, float *out)
{
	out[0] = m[0][0]*d[0] + m[0][1]*d[1] + m[0][2]*d[2];
	out[1] = m[1][0]*d[0] + m[1][1]*d[1] + m[1][2]*d[2];
	out[2] = m[2][0]*d[0] + m[2][1]*d[1] + m[2][2]*d[2];
}

// general 3x4 inverse (handles non-orthonormal matrices)
void RT_ComputeInverse (const float m[3][4], float inv[3][4])
{
	float	a = m[0][0], b = m[0][1], c = m[0][2];
	float	d = m[1][0], e = m[1][1], f = m[1][2];
	float	g = m[2][0], h = m[2][1], i = m[2][2];
	float	det = a*(e*i - f*h) - b*(d*i - f*g) + c*(d*h - e*g);
	float	id = (fabsf (det) > 1e-20f) ? 1.0f / det : 0;
	float	t[3];
	inv[0][0] = (e*i - f*h) * id; inv[0][1] = (c*h - b*i) * id; inv[0][2] = (b*f - c*e) * id;
	inv[1][0] = (f*g - d*i) * id; inv[1][1] = (a*i - c*g) * id; inv[1][2] = (c*d - a*f) * id;
	inv[2][0] = (d*h - e*g) * id; inv[2][1] = (b*g - a*h) * id; inv[2][2] = (a*e - b*d) * id;
	t[0] = m[0][3]; t[1] = m[1][3]; t[2] = m[2][3];
	inv[0][3] = -(inv[0][0]*t[0] + inv[0][1]*t[1] + inv[0][2]*t[2]);
	inv[1][3] = -(inv[1][0]*t[0] + inv[1][1]*t[1] + inv[1][2]*t[2]);
	inv[2][3] = -(inv[2][0]*t[0] + inv[2][1]*t[1] + inv[2][2]*t[2]);
}

static void entity_matrix (const entity_t *ent, float m[3][4])
{
	vec3_t	angles, f, r, u;
	int		i;

	angles[ROLL] = ent->angles[ROLL];
	angles[PITCH] = -ent->angles[PITCH];
	angles[YAW] = ent->angles[YAW];
	AngleVectors (angles, f, r, u);
	for (i=0 ; i<3 ; i++)
	{
		m[i][0] = f[i];
		m[i][1] = -r[i];
		m[i][2] = u[i];
		m[i][3] = ent->origin[i];
	}
}

static void identity_matrix (float m[3][4])
{
	memset (m, 0, sizeof(float)*12);
	m[0][0] = m[1][1] = m[2][2] = 1.0f;
}

//============================================================================
// BSP helpers
//============================================================================
int RT_PointLeaf (const float *p)
{
	mleaf_t	*leaf;
	if (!cl.worldmodel)
		return 0;
	leaf = Mod_PointInLeaf ((float *)p, cl.worldmodel);
	return (int)(leaf - cl.worldmodel->leafs);
}

void RT_LeafBounds (int leaf, float *bmin, float *bmax)
{
	const mleaf_t *lf = &cl.worldmodel->leafs[leaf];
	bmin[0] = lf->minmaxs[0]; bmin[1] = lf->minmaxs[1]; bmin[2] = lf->minmaxs[2];
	bmax[0] = lf->minmaxs[3]; bmax[1] = lf->minmaxs[4]; bmax[2] = lf->minmaxs[5];
}

//============================================================================
// world / brush models
//============================================================================
static int tri_flags_for_material (const rt_material_t *m)
{
	int		f = 0;
	if (m->flags & RT_MF_SKY) f |= RT_TF_SKY | RT_TF_NOSHADOW;
	if (m->flags & RT_MF_LIQUID) f |= RT_TF_LIQUID | RT_TF_NOSHADOW | RT_TF_TWOSIDED;
	if (m->flags & RT_MF_LAVA) f |= RT_TF_LAVA;
	if (m->flags & RT_MF_ALPHATEST) f |= RT_TF_ALPHATEST | RT_TF_TWOSIDED;
	if (m->flags & (RT_MF_EMISSIVE | RT_MF_FULLBRIGHT)) f |= RT_TF_EMISSIVE;
	if (m->flags & RT_MF_NOSHADOW) f |= RT_TF_NOSHADOW;
	if (m->flags & RT_MF_MIRROR) f |= RT_TF_MIRROR;
	return f;
}

static void build_brush_mesh (model_t *mod, int firstsurf, int numsurfs, rt_mesh_t *mesh)
{
	int			i, j, maxverts = 0, maxtris = 0, nv = 0, nt = 0;
	model_t		*world = cl.worldmodel;

	for (i=0 ; i<numsurfs ; i++)
	{
		const msurface_t *s = &world->surfaces[firstsurf + i];
		if (s->numedges < 3)
			continue;
		maxverts += s->numedges;
		maxtris += s->numedges - 2;
	}
	mesh->verts = (rt_vertex_t *)malloc ((maxverts + 1) * sizeof(rt_vertex_t));
	mesh->tris = (rt_tri_t *)malloc ((maxtris + 1) * sizeof(rt_tri_t));

	for (i=0 ; i<numsurfs ; i++)
	{
		int			si = firstsurf + i;
		const msurface_t *s = &world->surfaces[si];
		const mtexinfo_t *ti = s->texinfo;
		int			mat, flags, base;
		float		n[3];

		if (s->numedges < 3)
			continue;
		mat = RT_MaterialForTexture (ti->texture);
		flags = tri_flags_for_material (&rt_scene.mats[mat]);
		if (s->flags & SURF_PLANEBACK)
		{
			n[0] = -s->plane->normal[0]; n[1] = -s->plane->normal[1]; n[2] = -s->plane->normal[2];
		}
		else
		{
			n[0] = s->plane->normal[0]; n[1] = s->plane->normal[1]; n[2] = s->plane->normal[2];
		}
		base = nv;
		for (j=0 ; j<s->numedges ; j++)
		{
			int		lindex = world->surfedges[s->firstedge + j];
			const float *pos;
			rt_vertex_t *v = &mesh->verts[nv++];
			if (lindex >= 0)
				pos = world->vertexes[world->edges[lindex].v[0]].position;
			else
				pos = world->vertexes[world->edges[-lindex].v[1]].position;
			v->pos[0] = pos[0]; v->pos[1] = pos[1]; v->pos[2] = pos[2];
			v->uv[0] = RT_Dot (pos, ti->vecs[0]) + ti->vecs[0][3];
			v->uv[1] = RT_Dot (pos, ti->vecs[1]) + ti->vecs[1][3];
			v->nrm[0] = n[0]; v->nrm[1] = n[1]; v->nrm[2] = n[2];
		}
		for (j=1 ; j<s->numedges-1 ; j++)
		{
			rt_tri_t *t = &mesh->tris[nt++];
			t->v[0] = base;
			t->v[1] = base + j;
			t->v[2] = base + j + 1;
			t->mat = (uint16_t)mat;
			t->flags = (uint16_t)flags;
			t->surf = (uint32_t)si;
		}
		// surface record
		{
			rt_surf_t *rs = &rt_scene.surfs[si];
			memcpy (rs->vecs, ti->vecs, sizeof(rs->vecs));
			rs->texturemins[0] = s->texturemins[0]; rs->texturemins[1] = s->texturemins[1];
			rs->extents[0] = s->extents[0]; rs->extents[1] = s->extents[1];
			rs->lightofs = s->samples ? s->lightofs : -1;
			memcpy (rs->styles, s->styles, 4);
			rs->normal[0] = n[0]; rs->normal[1] = n[1]; rs->normal[2] = n[2];
			rs->dist = RT_Dot (n, mesh->verts[base].pos);
			rs->flags = flags;
		}
	}
	mesh->numverts = nv;
	mesh->numtris = nt;
	mesh->model = mod;
	RT_MeshFinish (mesh);
}

static void build_world (void)
{
	model_t	*world = cl.worldmodel;
	int		i;

	rt_scene.numsurfs = world->numsurfaces;
	rt_scene.surfs = (rt_surf_t *)calloc (rt_scene.numsurfs + 1, sizeof(rt_surf_t));
	for (i=0 ; i<rt_scene.numsurfs ; i++)
	{
		rt_scene.surfs[i].lightofs = -1;
		rt_scene.surfs[i].leaf = -1;
	}
	rt_scene.lightdata = world->lightdata;
	rt_scene.lightdata_rgb = world->lightdata_rgb;

	rt_scene.numbmodels = world->numsubmodels;
	rt_scene.bmodel_mesh = (int *)malloc ((rt_scene.numbmodels + 1) * sizeof(int));
	for (i=0 ; i<world->numsubmodels ; i++)
	{
		const dmodel_t *bm = &world->submodels[i];
		rt_mesh_t *mesh = RT_AllocMesh ();
		mesh->flags = i == 0 ? RT_MESH_WORLD : RT_MESH_BMODEL;
		build_brush_mesh (world, bm->firstface, bm->numfaces, mesh);
		rt_scene.bmodel_mesh[i] = mesh_index (mesh);
	}
	rt_scene.world_mesh = rt_scene.bmodel_mesh[0];
	Con_DPrintf ("RT: world %i tris, %i submodels, %i materials\n", rt_scene.meshes[rt_scene.world_mesh]->numtris, world->numsubmodels, rt_scene.nummats);
}

//============================================================================
// alias models
//============================================================================
#define MAX_ALIAS_SUB	32

typedef struct alias_rec_s
{
	model_t		*mod;
	int			numframes;
	int			*mesh_of;		// [frame*MAX_ALIAS_SUB + sub] -> mesh index or -1
	int			*skinmat;		// [skin] material
	int			numskins;
	struct alias_rec_s *next;
} alias_rec_t;

static alias_rec_t	*alias_recs;

static void free_alias_recs (void)
{
	while (alias_recs)
	{
		alias_rec_t *r = alias_recs;
		alias_recs = r->next;
		free (r->mesh_of);
		free (r->skinmat);
		free (r);
	}
}

static alias_rec_t *alias_record (model_t *mod)
{
	alias_rec_t	*r;
	aliashdr_t	*hdr;
	mdl_t		*pmdl;
	int			i;

	for (r=alias_recs ; r ; r=r->next)
		if (r->mod == mod)
			return r;
	hdr = (aliashdr_t *)Mod_Extradata (mod);
	pmdl = (mdl_t *)((byte *)hdr + hdr->model);
	r = (alias_rec_t *)calloc (1, sizeof(alias_rec_t));
	r->mod = mod;
	r->numframes = pmdl->numframes;
	r->mesh_of = (int *)malloc (r->numframes * MAX_ALIAS_SUB * sizeof(int));
	for (i=0 ; i<r->numframes * MAX_ALIAS_SUB ; i++)
		r->mesh_of[i] = -1;
	r->numskins = pmdl->numskins;
	r->skinmat = (int *)malloc ((r->numskins + 1) * sizeof(int));
	for (i=0 ; i<=r->numskins ; i++)
		r->skinmat[i] = -1;
	r->next = alias_recs;
	alias_recs = r;
	return r;
}

static int alias_skin_material (entity_t *ent, model_t *mod, alias_rec_t *r, int skinnum)
{
	aliashdr_t			*hdr = (aliashdr_t *)Mod_Extradata (mod);
	mdl_t				*pmdl = (mdl_t *)((byte *)hdr + hdr->model);
	maliasskindesc_t	*pskindesc;
	const byte			*pixels;

	if (skinnum < 0 || skinnum >= r->numskins)
		skinnum = 0;
	pskindesc = ((maliasskindesc_t *)((byte *)hdr + hdr->skindesc)) + skinnum;
	// MG3's flame3 has animated skins as well as animated geometry. Each
	// texture pose gets a cached material, shared by visible and sampled fire.
	if (pskindesc->type == ALIAS_SKIN_GROUP && RT_IsFlameModel (mod))
	{
		maliasskingroup_t *grp = (maliasskingroup_t *)((byte *)hdr + pskindesc->skin);
		const float *intervals = (const float *)((byte *)hdr + grp->intervals);
		float period = intervals[grp->numskins-1];
		float phase = period > 0 ? fmodf ((float)cl.time + ent->syncbase, period) : 0;
		int pose;
		if (phase < 0) phase += period;
		for (pose=0 ; pose<grp->numskins-1 && phase >= intervals[pose] ; pose++) {}
		pixels = (const byte *)hdr + grp->skindescs[pose].skin;
		return RT_MaterialForAliasSkin (mod, skinnum + pose * r->numskins, pixels, pmdl->skinwidth, pmdl->skinheight);
	}
	if (r->skinmat[skinnum] >= 0)
		return r->skinmat[skinnum];
	if (pskindesc->type == ALIAS_SKIN_GROUP)
	{
		maliasskingroup_t *grp = (maliasskingroup_t *)((byte *)hdr + pskindesc->skin);
		pskindesc = &grp->skindescs[0];
	}
	pixels = (const byte *)hdr + pskindesc->skin;
	r->skinmat[skinnum] = RT_MaterialForAliasSkin (mod, skinnum, pixels, pmdl->skinwidth, pmdl->skinheight);
	return r->skinmat[skinnum];
}

// the mesh of a pose, or of the way from pverts to pverts2 (blend 0 to 1: r_lerpmodels)
static void fill_alias_mesh (rt_mesh_t *mesh, model_t *mod, aliashdr_t *hdr, const trivertx_t *pverts, const trivertx_t *pverts2, float blend, int mat)
{
	mdl_t		*pmdl = (mdl_t *)((byte *)hdr + hdr->model);
	stvert_t	*pstverts = (stvert_t *)((byte *)hdr + hdr->stverts);
	mtriangle_t	*ptris = (mtriangle_t *)((byte *)hdr + hdr->triangles);
	int			i, k, nv = 0;
	int			flags = RT_TF_ALIAS;

	if (rt_scene.mats[mat].flags & (RT_MF_EMISSIVE | RT_MF_FULLBRIGHT))
		flags |= RT_TF_EMISSIVE;
	if (rt_scene.mats[mat].flags & RT_MF_NOSHADOW)
		flags |= RT_TF_NOSHADOW;
	mesh->flags = RT_MESH_ALIAS;
	mesh->model = mod;
	if (mesh->numtris != pmdl->numtris || !mesh->verts)
	{
		mesh->numtris = pmdl->numtris;
		mesh->numverts = pmdl->numtris * 3;
		mesh->verts = (rt_vertex_t *)realloc (mesh->verts, mesh->numverts * sizeof(rt_vertex_t));
		mesh->tris = (rt_tri_t *)realloc (mesh->tris, mesh->numtris * sizeof(rt_tri_t));
	}
	for (i=0 ; i<pmdl->numtris ; i++)
	{
		rt_tri_t *t = &mesh->tris[i];
		for (k=0 ; k<3 ; k++)
		{
			int			vi = ptris[i].vertindex[k];
			const trivertx_t *tv = &pverts[vi];
			rt_vertex_t *v = &mesh->verts[nv];
			float		s, tt, p[3];
			p[0] = tv->v[0];
			p[1] = tv->v[1];
			p[2] = tv->v[2];
			if (pverts2)
			{
				p[0] += (pverts2[vi].v[0] - tv->v[0]) * blend;
				p[1] += (pverts2[vi].v[1] - tv->v[1]) * blend;
				p[2] += (pverts2[vi].v[2] - tv->v[2]) * blend;
			}
			v->pos[0] = p[0] * pmdl->scale[0] + pmdl->scale_origin[0];
			v->pos[1] = p[1] * pmdl->scale[1] + pmdl->scale_origin[1];
			v->pos[2] = p[2] * pmdl->scale[2] + pmdl->scale_origin[2];
			// the software model loader keeps skin coordinates as 16.16 fixed point
			s = (float)(pstverts[vi].s >> 16);
			tt = (float)(pstverts[vi].t >> 16);
			if (!ptris[i].facesfront && pstverts[vi].onseam)
				s += pmdl->skinwidth * 0.5f;
			v->uv[0] = s + 0.5f;
			v->uv[1] = tt + 0.5f;
			{
				int ni = tv->lightnormalindex;
				if (ni < 0 || ni >= NUMVERTEXNORMALS) ni = 0;
				v->nrm[0] = rt_anorms[ni][0]; v->nrm[1] = rt_anorms[ni][1]; v->nrm[2] = rt_anorms[ni][2];
				if (pverts2)
				{	// between the two normals, of unit length
					int		n2 = pverts2[vi].lightnormalindex;
					float	len;
					if (n2 < 0 || n2 >= NUMVERTEXNORMALS) n2 = 0;
					v->nrm[0] += (rt_anorms[n2][0] - v->nrm[0]) * blend;
					v->nrm[1] += (rt_anorms[n2][1] - v->nrm[1]) * blend;
					v->nrm[2] += (rt_anorms[n2][2] - v->nrm[2]) * blend;
					len = sqrtf (v->nrm[0]*v->nrm[0] + v->nrm[1]*v->nrm[1] + v->nrm[2]*v->nrm[2]);
					if (len > 1e-4f)
					{
						v->nrm[0] /= len; v->nrm[1] /= len; v->nrm[2] /= len;
					}
					else
					{
						v->nrm[0] = rt_anorms[n2][0]; v->nrm[1] = rt_anorms[n2][1]; v->nrm[2] = rt_anorms[n2][2];
					}
				}
			}
			t->v[k] = nv++;
		}
		t->mat = (uint16_t)mat;
		t->flags = (uint16_t)flags;
		t->surf = 0xffffffffu;
	}
	RT_MeshFinish (mesh);
}

static rt_mesh_t *build_alias_mesh (model_t *mod, aliashdr_t *hdr, const trivertx_t *pverts, int mat)
{
	rt_mesh_t	*mesh = RT_AllocMesh ();
	fill_alias_mesh (mesh, mod, hdr, pverts, NULL, 0, mat);
	rt_scene.stats.meshes_built++;
	return mesh;
}

//
// RTQuake: alias models between two animation frames (r_lerpmodels, CL_AliasLerp).  Every
// entity (including static flame groups and the view model) has a mesh of its own, dynamic like the
// billboards' (rebuilt every frame: the GPU backends keep room for it in their arenas and
// build its acceleration structure fast; the Metal backend refits it, its triangles being
// the same from frame to frame); it is made when the entity first blends and kept for the
// map.  A frame that blends the same as the last one does not rebuild it.
//
#define LERP_SLOTS		(MAX_EDICTS + MAX_STATIC_ENTITIES + 1)	// the last one: the view model

typedef struct
{
	int			mesh;			// index + 1 (0: none yet)
	model_t		*mod;
	int			frame1, frame2, mat;
	float		blend;
} lerp_slot_t;

static lerp_slot_t	lerp_slots[LERP_SLOTS];

static int lerp_alias_mesh (entity_t *ent, model_t *mod, aliashdr_t *hdr, const trivertx_t *pose1, const trivertx_t *pose2, float blend, int mat)
{
	lerp_slot_t	*ls;
	rt_mesh_t	*mesh;
	int			slot, index;
	int frame1 = (int)((const byte *)pose1 - (const byte *)hdr);
	int frame2 = (int)((const byte *)pose2 - (const byte *)hdr);

	if (ent == &cl.viewent)
		slot = LERP_SLOTS - 1;
	else if ((uintptr_t)ent >= (uintptr_t)cl_entities && (uintptr_t)ent < (uintptr_t)(cl_entities + MAX_EDICTS))
		slot = (int)(ent - cl_entities);
	else if ((uintptr_t)ent >= (uintptr_t)cl_static_entities && (uintptr_t)ent < (uintptr_t)(cl_static_entities + MAX_STATIC_ENTITIES))
		slot = MAX_EDICTS + (int)(ent - cl_static_entities);
	else
		return -1;
	ls = &lerp_slots[slot];
	index = ls->mesh - 1;
	if (index < 0 || index >= rt_scene.nummeshes || !rt_scene.meshes[index])
	{
		mesh = RT_AllocMesh ();
		mesh->dynamic = 1;
		index = mesh_index (mesh);
		ls->mesh = index + 1;
		ls->mod = NULL;
	}
	else if (ls->mod == mod && ls->frame1 == frame1 && ls->frame2 == frame2 && ls->mat == mat && ls->blend == blend)
		return index;
	mesh = rt_scene.meshes[index];
	fill_alias_mesh (mesh, mod, hdr, pose1, pose2, blend, mat);
	mesh->frame = ent->frame;
	mesh->pose = 0;
	ls->mod = mod;
	ls->frame1 = frame1;
	ls->frame2 = frame2;
	ls->mat = mat;
	ls->blend = blend;
	return index;
}

/*
=================
RT_FlameRestMesh

What a flame model has besides its fire (the handle of a wall torch and its charred
head) when its fire is a volume (rt_flame.c): a mesh of those triangles of the frame's
first pose, made once and kept for the map; -1 when the model is fire all over.
=================
*/
typedef struct
{
	model_t		*mod;
	int			frame, skinnum;
	rt_mesh_t	*mesh;			// NULL: nothing but fire
} rest_rec_t;

#define REST_RECS	32
static rest_rec_t	rest_recs[REST_RECS];
static int			num_rest_recs;

int RT_FlameRestMesh (entity_t *ent, int *skinmat)
{
	model_t		*mod = ent->model;
	alias_rec_t	*r = alias_record (mod);
	aliashdr_t	*hdr = (aliashdr_t *)Mod_Extradata (mod);
	mdl_t		*pmdl = (mdl_t *)((byte *)hdr + hdr->model);
	rest_rec_t	*rr;
	const trivertx_t *pose;
	rt_mesh_t	*mesh;
	int			i, n, frame = ent->frame, mat;

	if (frame < 0 || frame >= pmdl->numframes)
		frame = 0;
	mat = alias_skin_material (ent, mod, r, ent->skinnum);
	*skinmat = mat;
	for (i=0 ; i<num_rest_recs ; i++)
	{
		rr = &rest_recs[i];
		if (rr->mod == mod && rr->frame == frame && rr->skinnum == ent->skinnum)
			return rr->mesh ? mesh_index (rr->mesh) : -1;
	}
	if (num_rest_recs == REST_RECS)
		num_rest_recs = 0;		// (the meshes stay in the scene until the map ends)
	rr = &rest_recs[num_rest_recs++];
	rr->mod = mod;
	rr->frame = frame;
	rr->skinnum = ent->skinnum;
	rr->mesh = NULL;
	for (i=0, n=0 ; i<pmdl->numtris ; i++)
		n += !RT_FlameFireTri (mod, i);
	if (!n)
		return -1;
	if (hdr->frames[frame].type == ALIAS_SINGLE)
		pose = (const trivertx_t *)((byte *)hdr + hdr->frames[frame].frame);
	else
		pose = (const trivertx_t *)((byte *)hdr + ((maliasgroup_t *)((byte *)hdr + hdr->frames[frame].frame))->frames[0].frame);
	mesh = RT_AllocMesh ();
	fill_alias_mesh (mesh, mod, hdr, pose, NULL, 0, mat);
	// the triangles that are not fire (their vertices stay where they are)
	for (i=0, n=0 ; i<pmdl->numtris ; i++)
		if (!RT_FlameFireTri (mod, i))
			mesh->tris[n++] = mesh->tris[i];
	mesh->numtris = n;
	RT_MeshFinish (mesh);
	rr->mesh = mesh;
	return mesh_index (mesh);
}

/*
=================
RT_AliasMesh

Returns the mesh for the entity's current frame (built on first use).
=================
*/
int RT_AliasMesh (entity_t *ent, int *skinmat)
{
	model_t		*mod = ent->model;
	alias_rec_t	*r = alias_record (mod);
	aliashdr_t	*hdr = (aliashdr_t *)Mod_Extradata (mod);
	mdl_t		*pmdl = (mdl_t *)((byte *)hdr + hdr->model);
	int			frame = ent->frame, sub = 0, mat, key;
	const trivertx_t *pverts;

	if (frame < 0 || frame >= pmdl->numframes)
		frame = 0;
	mat = alias_skin_material (ent, mod, r, ent->skinnum);
	*skinmat = mat;

	// RTQuake: from the last frame to this one (r_lerpmodels); both single poses
	{
		int		frame1, frame2;
		float	blend = CL_AliasLerp (ent, &frame1, &frame2);
		if (blend < 1 && frame2 == frame && frame1 >= 0 && frame1 < pmdl->numframes
			&& hdr->frames[frame].type == ALIAS_SINGLE && hdr->frames[frame1].type == ALIAS_SINGLE)
		{
			int lerped = lerp_alias_mesh (ent, mod, hdr,
				(const trivertx_t *)((byte *)hdr + hdr->frames[frame1].frame),
				(const trivertx_t *)((byte *)hdr + hdr->frames[frame].frame), blend, mat);
			if (lerped >= 0)
				return lerped;
		}
	}

	if (hdr->frames[frame].type == ALIAS_SINGLE)
		pverts = (const trivertx_t *)((byte *)hdr + hdr->frames[frame].frame);
	else
	{
		maliasgroup_t *grp = (maliasgroup_t *)((byte *)hdr + hdr->frames[frame].frame);
		float *intervals = (float *)((byte *)hdr + grp->intervals);
		int numframes = grp->numframes, i;
		float fullinterval = intervals[numframes-1];
		float time = (float)cl.time + ent->syncbase;
		float targettime = time - ((int)(time / fullinterval)) * fullinterval;
		for (i=0 ; i<numframes-1 ; i++)
			if (intervals[i] > targettime)
				break;
		// Generate an in-between pose on every rendered frame, including the
		// last -> first transition. Static torches have independent sync phases.
		if ((rt_scene.mats[mat].flags & RT_MF_FLAME) && numframes > 1)
		{
			int next = (i + 1) % numframes;
			float start = i ? intervals[i-1] : 0;
			float duration = intervals[i] - start;
			float blend = duration > 0 ? RT_Clamp ((targettime - start) / duration, 0, 1) : 0;
			int lerped;
			// Ease through each key pose without discontinuous vertex velocity.
			blend = blend * blend * (3.0f - 2.0f * blend);
			lerped = lerp_alias_mesh (ent, mod, hdr,
				(const trivertx_t *)((byte *)hdr + grp->frames[i].frame),
				(const trivertx_t *)((byte *)hdr + grp->frames[next].frame), blend, mat);
			if (lerped >= 0) return lerped;
		}
		sub = i;
		if (sub >= MAX_ALIAS_SUB) sub = MAX_ALIAS_SUB-1;
		pverts = (const trivertx_t *)((byte *)hdr + grp->frames[sub].frame);
	}
	key = frame * MAX_ALIAS_SUB + sub;
	if (r->mesh_of[key] < 0 || !rt_scene.meshes[r->mesh_of[key]])
	{
		rt_mesh_t *mesh = build_alias_mesh (mod, hdr, pverts, mat);
		mesh->frame = frame;
		mesh->pose = sub;
		r->mesh_of[key] = mesh_index (mesh);
	}
	return r->mesh_of[key];
}

//============================================================================
// sprites and particles (per-frame billboard mesh)
//============================================================================
static rt_mesh_t	*billboard_mesh;
static int			billboard_index = -1;
static int			bb_maxquads;
static int			bb_numquads;

static void billboard_begin (int maxquads)
{
	if (!billboard_mesh)
	{
		billboard_mesh = RT_AllocMesh ();
		billboard_mesh->flags = RT_MESH_PARTICLES;
		billboard_mesh->dynamic = 1;
		billboard_index = mesh_index (billboard_mesh);
	}
	if (maxquads > bb_maxquads)
	{
		bb_maxquads = maxquads;
		billboard_mesh->verts = (rt_vertex_t *)realloc (billboard_mesh->verts, bb_maxquads * 4 * sizeof(rt_vertex_t));
		billboard_mesh->tris = (rt_tri_t *)realloc (billboard_mesh->tris, bb_maxquads * 2 * sizeof(rt_tri_t));
	}
	bb_numquads = 0;
}

// color: particle color stored in the vertex normals (NULL: face normal)
// packed: RT_BB_PACK shading data, stored in the triangle surface field
static void billboard_add (const float *center, const float *right, const float *up, float l, float r, float d, float u, int mat, int flags, float s0, float t0, float s1, float t1, const float *color, uint32_t packed)
{
	rt_mesh_t	*m = billboard_mesh;
	rt_vertex_t	*v;
	rt_tri_t	*t;
	int			base = bb_numquads * 4, i;
	float		n[3];

	if (bb_numquads >= bb_maxquads)
		return;
	v = &m->verts[base];
	RT_Cross (right, up, n);
	RT_Normalize (n);
	if (color)
	{
		n[0] = color[0]; n[1] = color[1]; n[2] = color[2];
	}
	// corners: (l,d) (r,d) (r,u) (l,u)
	for (i=0 ; i<4 ; i++)
	{
		float x = (i == 1 || i == 2) ? r : l;
		float y = (i >= 2) ? u : d;
		v[i].pos[0] = center[0] + right[0]*x + up[0]*y;
		v[i].pos[1] = center[1] + right[1]*x + up[1]*y;
		v[i].pos[2] = center[2] + right[2]*x + up[2]*y;
		v[i].uv[0] = (i == 1 || i == 2) ? s1 : s0;
		v[i].uv[1] = (i >= 2) ? t0 : t1;
		v[i].nrm[0] = n[0]; v[i].nrm[1] = n[1]; v[i].nrm[2] = n[2];
	}
	t = &m->tris[bb_numquads * 2];
	t[0].v[0] = base; t[0].v[1] = base+1; t[0].v[2] = base+2;
	t[1].v[0] = base; t[1].v[1] = base+2; t[1].v[2] = base+3;
	t[0].mat = t[1].mat = (uint16_t)mat;
	t[0].flags = t[1].flags = (uint16_t)(flags | RT_TF_SPRITE | RT_TF_NOSHADOW | RT_TF_TWOSIDED);
	t[0].surf = t[1].surf = packed;
	bb_numquads++;
}

static void add_sprite (entity_t *ent)
{
	msprite_t		*psprite = (msprite_t *)ent->model->cache.data;	// sprites live on the hunk, not in the cache
	mspriteframe_t	*frame;
	int				framenum = ent->frame, mat;
	float			right[3], up[3];

	if (framenum < 0 || framenum >= psprite->numframes)
		framenum = 0;
	if (psprite->frames[framenum].type == SPR_SINGLE)
		frame = psprite->frames[framenum].frameptr;
	else
	{
		mspritegroup_t *grp = (mspritegroup_t *)psprite->frames[framenum].frameptr;
		float *intervals = grp->intervals;
		int numframes = grp->numframes, i;
		float fullinterval = intervals[numframes-1];
		float time = (float)cl.time + ent->syncbase;
		float targettime = time - ((int)(time / fullinterval)) * fullinterval;
		for (i=0 ; i<numframes-1 ; i++)
			if (intervals[i] > targettime)
				break;
		frame = grp->frames[i];
	}
	mat = RT_MaterialForSprite (ent->model, framenum, frame->pixels, frame->width, frame->height);
	if (psprite->type == SPR_VP_PARALLEL_UPRIGHT || psprite->type == SPR_FACING_UPRIGHT)
	{
		up[0] = 0; up[1] = 0; up[2] = 1;
		RT_Cross (rt_scene.cam.forward, up, right);
		RT_Normalize (right);
	}
	else
	{
		right[0] = rt_scene.cam.right[0]; right[1] = rt_scene.cam.right[1]; right[2] = rt_scene.cam.right[2];
		up[0] = rt_scene.cam.up[0]; up[1] = rt_scene.cam.up[1]; up[2] = rt_scene.cam.up[2];
	}
	{
		// coverage from the material: 1 = opaque sprite, 0 = additive (explosions)
		int alpha = (int)(RT_Clamp (rt_scene.mats[mat].alpha, 0, 1) * 255.0f + 0.5f);
		billboard_add (ent->origin, right, up, frame->left, frame->right, frame->down, frame->up, mat, RT_TF_ALPHATEST,
			0, 0, (float)frame->width, (float)frame->height, NULL, RT_BB_PACK (alpha, 255, RT_BB_SPRITE, 16));
	}
}

// how much a particle of this palette color glows: the explosion / fire ramp
// (96..111, dark brown to bright yellow) and the fullbright colors emit, all
// other colors (smoke, blood, dust) are lit like surfaces
static float particle_emit (int idx)
{
	float	t;
	if (idx >= 224)
		return 1.0f;
	if (idx >= 96 && idx <= 111)
	{
		t = (idx - 96) / 15.0f;
		return t * t * (3.0f - 2.0f * t);
	}
	return 0.0f;
}

static void add_particles (void)
{
	particle_t	*p;
	float		right[3], up[3];
	int		count = 0, mat;
	float		size, alpha;

	if (rt_particles.value <= 0)
		return;
	right[0] = rt_scene.cam.right[0]; right[1] = rt_scene.cam.right[1]; right[2] = rt_scene.cam.right[2];
	up[0] = rt_scene.cam.up[0]; up[1] = rt_scene.cam.up[1]; up[2] = rt_scene.cam.up[2];
	size = rt_particles.value;		// half size in world units
	alpha = RT_Clamp (rt_particle_alpha.value, 0, 1);
	mat = RT_MaterialParticle ();
	for (p=active_particles ; p ; p=p->next)
	{
		int		idx = (int)p->color & 255, a, glow;
		float	emit = particle_emit (idx), s, jitter;
		if (count >= bb_maxquads - 1)
			break;
		// per-particle size variation (stable: derived from the particle slot)
		jitter = 0.7f + 0.6f * (float)(((((uintptr_t)p) >> 5) * 2654435761u) & 255) / 255.0f;
		// hot particles are larger, brighter and more additive; smoke covers more
		s = size * jitter * (1.0f + 0.5f * emit);
		a = (int)(alpha * (1.0f - 0.5f * emit) * 255.0f + 0.5f);
		glow = (int)((1.5f + 2.5f * emit) * 16.0f + 0.5f);	// emission = palette color * glow * emit * rt_emissive
		billboard_add (p->org, right, up, -s, s, -s, s, mat, 0, 0, 0, 1, 1, rt_scene.palette_linear[idx],
			RT_BB_PACK (a, (int)(emit * 255.0f + 0.5f), RT_BB_PARTICLE, glow));
		count++;
	}
}

//============================================================================
// per-frame instance list
//============================================================================
static void instance_bounds (rt_instance_t *in, const rt_mesh_t *mesh)
{
	int		i;
	in->bmin[0] = in->bmin[1] = in->bmin[2] = 1e30f;
	in->bmax[0] = in->bmax[1] = in->bmax[2] = -1e30f;
	for (i=0 ; i<8 ; i++)
	{
		float c[3], w[3];
		c[0] = (i & 1) ? mesh->bmax[0] : mesh->bmin[0];
		c[1] = (i & 2) ? mesh->bmax[1] : mesh->bmin[1];
		c[2] = (i & 4) ? mesh->bmax[2] : mesh->bmin[2];
		RT_TransformPoint (in->xform, c, w);
		if (w[0] < in->bmin[0]) in->bmin[0] = w[0];
		if (w[1] < in->bmin[1]) in->bmin[1] = w[1];
		if (w[2] < in->bmin[2]) in->bmin[2] = w[2];
		if (w[0] > in->bmax[0]) in->bmax[0] = w[0];
		if (w[1] > in->bmax[1]) in->bmax[1] = w[1];
		if (w[2] > in->bmax[2]) in->bmax[2] = w[2];
	}
}

static rt_instance_t *add_instance (int mesh, const float m[3][4], uint32_t mask, int entity)
{
	rt_instance_t *in;
	if (rt_scene.numinsts >= RT_MAX_INSTANCES || mesh < 0 || !rt_scene.meshes[mesh] || rt_scene.meshes[mesh]->numtris == 0)
		return NULL;
	in = &rt_scene.insts[rt_scene.numinsts++];
	memset (in, 0, sizeof(*in));
	in->mesh = mesh;
	memcpy (in->xform, m, sizeof(float)*12);
	RT_ComputeInverse (m, in->inv);
	in->mask = mask;
	in->entity = entity;
	in->lightlist = -1;
	in->alpha = 1.0f;
	instance_bounds (in, rt_scene.meshes[mesh]);
	return in;
}

static int entity_lightlist (const float *origin)
{
	int		leaf = RT_PointLeaf (origin);
	if (!rt_scene.leaf_lightlist || leaf < 0 || leaf >= rt_scene.numleafs)
		return -1;
	return rt_scene.leaf_lightlist[leaf];
}

#define RT_INST_ALTANIM		1

void RT_SceneBuildFrame (void)
{
	int		i, numsprites = 0;
	float	m[3][4];
	rt_instance_t *in;
	extern cvar_t chase_active;

	rt_scene.numinsts = 0;
	rt_scene.frame_lightlist_pos = rt_scene.lightlist_size;

	// world
	identity_matrix (m);
	add_instance (rt_scene.world_mesh, m, RT_MASK_WORLD, 0);

	// Rasterization uses the visible leaf entities. Tracing also needs static
	// models outside the camera PVS for reflections and indirect paths.
	if (!rt_scene.statics)
	{
		for (i=0 ; i<cl.num_statics ; i++)
		{
			entity_t *ent = &cl_static_entities[i];
			int skinmat, mesh, j;
			if (!ent->model || ent->model->type != mod_alias)
				continue;
			// A preceding software view may already have collected this entity.
			for (j=0 ; j<cl_numvisedicts ; j++)
				if (cl_visedicts[j] == ent) break;
			if (j < cl_numvisedicts) continue;
			{	// a flame's volumes instead of Quake's model (rt_flame.c)
				rt_flame_part_t parts[RT_FLAME_PARTS];
				int k, nparts = RT_FlameEntity (ent, parts, RT_FLAME_PARTS);
				for (k=0 ; k<nparts ; k++)
					if ((in = add_instance (parts[k].mesh, parts[k].m, RT_MASK_FLAME, 0)))
						in->alpha = parts[k].strength;
				if (nparts)
				{	// and what the model has besides its fire
					if ((mesh = RT_FlameRestMesh (ent, &skinmat)) >= 0)
					{
						entity_matrix (ent, m);
						if ((in = add_instance (mesh, m, RT_MASK_ALIAS, 0)))
						{
							in->skin = skinmat;
							in->lightlist = entity_lightlist (ent->origin);
						}
					}
					continue;
				}
			}
			mesh = RT_AliasMesh (ent, &skinmat);
			entity_matrix (ent, m);
			in = add_instance (mesh, m, RT_MASK_ALIAS, 0);
			if (in)
			{
				in->skin = skinmat;
				in->lightlist = entity_lightlist (ent->origin);
			}
		}
	}
	if (rt_scene.statics && cl.worldmodel)
	{
		mleaf_t *leaf = cl.worldmodel->leafs + 1;
		for (i=0 ; i<cl.worldmodel->numleafs ; i++, leaf++)
			if (leaf->visframe == r_visframecount && leaf->efrags)
				R_StoreEfrags (&leaf->efrags);
	}

	// visible entities
	for (i=0 ; i<cl_numvisedicts ; i++)
	{
		entity_t *ent = cl_visedicts[i];
		// what an instance is known by from frame to frame: the entity's number (a static
		// entity is none of those; it stands still, as the world does: 0)
		int entnum = (ent >= cl_entities && ent < cl_entities + MAX_EDICTS) ? (int)(ent - cl_entities) : 0;
		if (!ent->model)
			continue;
		if (ent == &cl_entities[cl.viewentity] && !chase_active.value)
			continue;
		switch (ent->model->type)
		{
		case mod_brush:
			{
				int sub = -1, k;
				// submodel index from the model name "*N"
				if (ent->model->name[0] == '*')
					sub = atoi (ent->model->name + 1);
				else
				{
					// external brush models (ammo boxes): build on demand like a world model
					for (k=0 ; k<rt_scene.nummeshes ; k++)
						if (rt_scene.meshes[k] && rt_scene.meshes[k]->model == ent->model && (rt_scene.meshes[k]->flags & RT_MESH_BMODEL))
							break;
					if (k == rt_scene.nummeshes)
					{
						// not yet built: its surfaces live in its own model
						model_t *bmod = ent->model;
						rt_mesh_t *mesh;
						model_t *saved;
						if (!bmod->surfaces || bmod->numsurfaces == 0)
							break;
						mesh = RT_AllocMesh ();
						mesh->flags = RT_MESH_BMODEL;
						// build_brush_mesh reads from cl.worldmodel; temporarily point at this model
						saved = cl.worldmodel;
						cl.worldmodel = bmod;
						{
							int oldnum = rt_scene.numsurfs;
							rt_surf_t *oldsurfs = rt_scene.surfs;
							rt_scene.surfs = (rt_surf_t *)calloc (bmod->numsurfaces + 1, sizeof(rt_surf_t));
							rt_scene.numsurfs = bmod->numsurfaces;
							build_brush_mesh (bmod, bmod->firstmodelsurface, bmod->nummodelsurfaces, mesh);
							free (rt_scene.surfs);
							rt_scene.surfs = oldsurfs;
							rt_scene.numsurfs = oldnum;
						}
						cl.worldmodel = saved;
						// surfaces of external models have no lightmap/light list
						for (k=0 ; k<mesh->numtris ; k++)
							mesh->tris[k].surf = 0xffffffffu;
						k = mesh_index (mesh);
					}
					sub = -2;
					entity_matrix (ent, m);
					in = add_instance (k, m, RT_MASK_BMODEL, entnum);
					if (in)
						in->lightlist = RT_InstanceLightList (in->bmin, in->bmax);
					break;
				}
				if (sub < 0 || sub >= rt_scene.numbmodels)
					break;
				entity_matrix (ent, m);
				in = add_instance (rt_scene.bmodel_mesh[sub], m, RT_MASK_BMODEL, entnum);
				if (in)
				{
					in->lightlist = RT_InstanceLightList (in->bmin, in->bmax);
					if (ent->frame)
						in->flags |= RT_INST_ALTANIM;
				}
			}
			break;
		case mod_alias:
			{
				int skinmat, mesh, k, nparts;
				rt_flame_part_t parts[RT_FLAME_PARTS];
				if ((nparts = RT_FlameEntity (ent, parts, RT_FLAME_PARTS)) > 0)
				{	// a flame's volumes instead of Quake's model's fire (rt_flame.c)
					for (k=0 ; k<nparts ; k++)
						if ((in = add_instance (parts[k].mesh, parts[k].m, RT_MASK_FLAME, entnum)))
							in->alpha = parts[k].strength;
					if ((mesh = RT_FlameRestMesh (ent, &skinmat)) >= 0)
					{
						entity_matrix (ent, m);
						if ((in = add_instance (mesh, m, RT_MASK_ALIAS, entnum)))
						{
							in->lightlist = RT_PointLeaf (ent->origin) > 0 ? entity_lightlist (ent->origin) : RT_InstanceLightList (in->bmin, in->bmax);
							in->skin = skinmat;
						}
					}
					break;
				}
				mesh = RT_AliasMesh (ent, &skinmat);
				entity_matrix (ent, m);
				in = add_instance (mesh, m, RT_MASK_ALIAS, entnum);
				if (in)
				{
					in->lightlist = RT_PointLeaf (ent->origin) > 0 ? entity_lightlist (ent->origin) : RT_InstanceLightList (in->bmin, in->bmax);
					in->skin = skinmat;
				}
			}
			break;
		case mod_sprite:
			numsprites++;
			break;
		}
	}

	// view model
	if (rt_viewmodel.value > 0 && r_drawviewmodel.value && !chase_active.value && cl.viewent.model
		&& !(cl.items & IT_INVISIBILITY) && cl.stats[STAT_HEALTH] > 0 && cl.viewent.model->type == mod_alias)
	{
		int skinmat, mesh = RT_AliasMesh (&cl.viewent, &skinmat);
		entity_matrix (&cl.viewent, m);
		in = add_instance (mesh, m, RT_MASK_VIEWMODEL, -1);
		if (in)
		{
			in->lightlist = entity_lightlist (cl.viewent.origin);
			in->skin = skinmat;
			in->flags |= 2;		// viewmodel
		}
	}

	// sprites + particles
	{
		int maxquads = numsprites + 4;
		particle_t *p;
		if (rt_particles.value > 0)
			for (p=active_particles ; p && maxquads < 32768 ; p=p->next)
				maxquads++;
		billboard_begin (maxquads);
		for (i=0 ; i<cl_numvisedicts ; i++)
		{
			entity_t *ent = cl_visedicts[i];
			if (ent->model && ent->model->type == mod_sprite)
				add_sprite (ent);
		}
		add_particles ();
		billboard_mesh->numverts = bb_numquads * 4;
		billboard_mesh->numtris = bb_numquads * 2;
		if (bb_numquads)
		{
			RT_MeshFinish (billboard_mesh);
			identity_matrix (m);
			add_instance (billboard_index, m, RT_MASK_PARTICLES | RT_MASK_SPRITE, -2);
		}
	}

	RT_BuildTLAS ();
	rt_scene.stats.instances = rt_scene.numinsts;
}

//============================================================================
// init / map
//============================================================================
void RT_SceneInit (void)
{
	int		version = rt_scene.map_version, cpu_bvh = rt_scene.cpu_bvh;
	memset (&rt_scene, 0, sizeof(rt_scene));
	rt_scene.map_version = version;
	rt_scene.cpu_bvh = cpu_bvh;
	rt_scene.world_mesh = -1;
	billboard_mesh = NULL;
	billboard_index = -1;
	bb_maxquads = 0;
	memset (lerp_slots, 0, sizeof(lerp_slots));
	num_rest_recs = 0;
	RT_FlameSceneReset ();
}

void RT_SceneShutdown (void)
{
	free_all_meshes ();
	free_alias_recs ();
	RT_LightsFree ();
	RT_FreeSky ();
	if (rt_scene.surfs) free (rt_scene.surfs);
	rt_scene.surfs = NULL;
	RT_FreeTLAS ();
	billboard_mesh = NULL;
	billboard_index = -1;
	bb_maxquads = 0;
	memset (lerp_slots, 0, sizeof(lerp_slots));
	num_rest_recs = 0;
	RT_FlameSceneReset ();
	rt_scene.loaded = false;
}

void RT_SceneNewMap (void)
{
	int		i;

	free_all_meshes ();
	free_alias_recs ();
	RT_LightsFree ();
	RT_FreeSky ();
	rt_scene.sky.has_classic = 0;
	if (rt_scene.surfs) free (rt_scene.surfs);
	rt_scene.surfs = NULL;
	billboard_mesh = NULL;
	billboard_index = -1;
	bb_maxquads = 0;
	memset (lerp_slots, 0, sizeof(lerp_slots));
	num_rest_recs = 0;
	RT_FlameSceneReset ();
	rt_scene.map_version++;
	rt_scene.loaded = false;

	memcpy (rt_scene.palette, host_basepal, 768);
	for (i=0 ; i<256 ; i++)
	{
		rt_scene.palette_linear[i][0] = rt_srgb_lut[host_basepal[i*3]];
		rt_scene.palette_linear[i][1] = rt_srgb_lut[host_basepal[i*3+1]];
		rt_scene.palette_linear[i][2] = rt_srgb_lut[host_basepal[i*3+2]];
	}

	RT_MaterialsNewMap ();
	RT_ParseSurfaceLights (cl.worldmodel->entities);
	build_world ();
	RT_LightsNewMap ();
	rt_scene.loaded = true;
}
