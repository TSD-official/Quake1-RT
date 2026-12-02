/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_bvh.c -- bounding volume hierarchies
//
// Meshes get a binned-SAH binary BVH that is collapsed into 8-wide nodes with
// SoA child bounds (one AVX2 register per axis/min-max), and leaves made of
// 8-triangle SoA packs for SIMD Moller-Trumbore tests.  Instances get a small
// binary top-level BVH rebuilt every frame.

#include "rt_local.h"

//============================================================================
// build-time binary BVH
//============================================================================
typedef struct
{
	float	bmin[3], bmax[3];
	int		left, right;		// children (inner) or -1
	int		first, count;		// leaf: range in index array
	int		firstpack, numpacks;	// leaf: packs
} bnode_t;

typedef struct
{
	float	bmin[3], bmax[3];
	float	centroid[3];
} tribounds_t;

typedef struct
{
	bnode_t		*nodes;
	int			numnodes, maxnodes;
	int			*idx;
	tribounds_t	*tb;
	rt_mesh_t	*mesh;
	rt_tripack_t *packs;
	int			numpacks, maxpacks;
} builder_t;

#define NUM_BINS	16
#define MAX_LEAF_TRIS	32

static int	build_fast;		// dynamic meshes: midpoint splits instead of binned SAH

static void *rt_aligned_alloc (size_t size, size_t align)
{
#ifdef _MSC_VER
	return _aligned_malloc (size, align);
#else
	void *p = NULL;
	return posix_memalign (&p, align, size) ? NULL : p;
#endif
}

static void rt_aligned_free (void *p)
{
#ifdef _MSC_VER
	_aligned_free (p);
#else
	free (p);
#endif
}

static int alloc_node (builder_t *b)
{
	if (b->numnodes >= b->maxnodes)
	{
		b->maxnodes = b->maxnodes ? b->maxnodes * 2 : 1024;
		b->nodes = (bnode_t *)realloc (b->nodes, b->maxnodes * sizeof(bnode_t));
		if (!b->nodes)
			Sys_Error ("RT_BuildMeshBVH: out of memory");
	}
	memset (&b->nodes[b->numnodes], 0, sizeof(bnode_t));
	return b->numnodes++;
}

static float surface_area (const float *bmin, const float *bmax)
{
	float dx = bmax[0] - bmin[0], dy = bmax[1] - bmin[1], dz = bmax[2] - bmin[2];
	if (dx < 0 || dy < 0 || dz < 0)
		return 0;
	return 2.0f * (dx*dy + dy*dz + dz*dx);
}

static void bounds_reset (float *bmin, float *bmax)
{
	bmin[0] = bmin[1] = bmin[2] = 1e30f;
	bmax[0] = bmax[1] = bmax[2] = -1e30f;
}

static void bounds_add (float *bmin, float *bmax, const float *amin, const float *amax)
{
	int i;
	for (i=0 ; i<3 ; i++)
	{
		if (amin[i] < bmin[i]) bmin[i] = amin[i];
		if (amax[i] > bmax[i]) bmax[i] = amax[i];
	}
}

static void bounds_add_point (float *bmin, float *bmax, const float *p)
{
	int i;
	for (i=0 ; i<3 ; i++)
	{
		if (p[i] < bmin[i]) bmin[i] = p[i];
		if (p[i] > bmax[i]) bmax[i] = p[i];
	}
}

/*
=================
make_leaf

Packs the triangles of a leaf into 8-wide SoA packs.
=================
*/
static void make_leaf (builder_t *b, int nodei, int first, int count)
{
	bnode_t	*n = &b->nodes[nodei];
	int		i, lane, p;
	const rt_mesh_t *mesh = b->mesh;

	n->left = n->right = -1;
	n->first = first;
	n->count = count;
	n->numpacks = (count + 7) / 8;
	if (b->numpacks + n->numpacks > b->maxpacks)
	{
		rt_tripack_t *np;
		int newmax = b->maxpacks ? b->maxpacks * 2 : 1024;
		while (newmax < b->numpacks + n->numpacks)
			newmax *= 2;
		np = (rt_tripack_t *)rt_aligned_alloc (newmax * sizeof(rt_tripack_t), 64);
		if (!np)
			Sys_Error ("RT_BuildMeshBVH: out of memory (packs)");
		if (b->packs)
		{
			memcpy (np, b->packs, b->numpacks * sizeof(rt_tripack_t));
			rt_aligned_free (b->packs);
		}
		b->packs = np;
		b->maxpacks = newmax;
	}
	n->firstpack = b->numpacks;
	for (p=0 ; p<n->numpacks ; p++)
	{
		rt_tripack_t *pk = &b->packs[b->numpacks + p];
		for (lane=0 ; lane<8 ; lane++)
		{
			i = p*8 + lane;
			if (i < count)
			{
				int tri = b->idx[first + i];
				const rt_tri_t *t = &mesh->tris[tri];
				const float *v0 = mesh->verts[t->v[0]].pos;
				const float *v1 = mesh->verts[t->v[1]].pos;
				const float *v2 = mesh->verts[t->v[2]].pos;
				pk->v0x[lane] = v0[0]; pk->v0y[lane] = v0[1]; pk->v0z[lane] = v0[2];
				pk->e1x[lane] = v1[0] - v0[0]; pk->e1y[lane] = v1[1] - v0[1]; pk->e1z[lane] = v1[2] - v0[2];
				pk->e2x[lane] = v2[0] - v0[0]; pk->e2y[lane] = v2[1] - v0[1]; pk->e2z[lane] = v2[2] - v0[2];
				pk->prim[lane] = (uint32_t)tri;
				pk->flags[lane] = t->flags;
			}
			else
			{
				pk->v0x[lane] = pk->v0y[lane] = pk->v0z[lane] = 0;
				pk->e1x[lane] = pk->e1y[lane] = pk->e1z[lane] = 0;
				pk->e2x[lane] = pk->e2y[lane] = pk->e2z[lane] = 0;
				pk->prim[lane] = 0xffffffffu;
				pk->flags[lane] = 0xffffffffu;
			}
		}
	}
	b->numpacks += n->numpacks;
}

/*
=================
build_recursive

Binned SAH split.
=================
*/
static int build_recursive (builder_t *b, int first, int count, int depth)
{
	int		nodei = alloc_node (b);
	bnode_t	*n;
	float	bmin[3], bmax[3], cmin[3], cmax[3];
	int		i, axis, bin, bestaxis = -1, bestbin = -1;
	float	bestcost;
	float	leafcost;
	int		binc[3][NUM_BINS];
	float	binmin[3][NUM_BINS][3], binmax[3][NUM_BINS][3];
	float	scale[3];

	bounds_reset (bmin, bmax);
	bounds_reset (cmin, cmax);
	for (i=0 ; i<count ; i++)
	{
		const tribounds_t *tb = &b->tb[b->idx[first+i]];
		bounds_add (bmin, bmax, tb->bmin, tb->bmax);
		bounds_add_point (cmin, cmax, tb->centroid);
	}
	n = &b->nodes[nodei];
	memcpy (n->bmin, bmin, sizeof(bmin));
	memcpy (n->bmax, bmax, sizeof(bmax));

	if (count <= 8 || depth > 60)
	{
		make_leaf (b, nodei, first, count);
		return nodei;
	}

	if (build_fast)
	{
		// per-frame geometry: split the largest centroid axis at its midpoint
		int		lo = first, hi = first + count - 1, l, r;
		float	mid;
		if (count <= 16)
		{
			make_leaf (b, nodei, first, count);
			return nodei;
		}
		axis = 0;
		if (cmax[1]-cmin[1] > cmax[axis]-cmin[axis]) axis = 1;
		if (cmax[2]-cmin[2] > cmax[axis]-cmin[axis]) axis = 2;
		mid = 0.5f * (cmin[axis] + cmax[axis]);
		while (lo <= hi)
		{
			if (b->tb[b->idx[lo]].centroid[axis] <= mid)
				lo++;
			else
			{
				int t = b->idx[lo]; b->idx[lo] = b->idx[hi]; b->idx[hi] = t;
				hi--;
			}
		}
		if (lo == first || lo == first + count)
			lo = first + count/2;
		l = build_recursive (b, first, lo - first, depth+1);
		r = build_recursive (b, lo, first + count - lo, depth+1);
		n = &b->nodes[nodei];
		n->left = l;
		n->right = r;
		return nodei;
	}

	// bin the centroids on all three axes
	for (axis=0 ; axis<3 ; axis++)
	{
		float ext = cmax[axis] - cmin[axis];
		scale[axis] = ext > 1e-12f ? NUM_BINS / ext : 0;
		for (bin=0 ; bin<NUM_BINS ; bin++)
		{
			binc[axis][bin] = 0;
			bounds_reset (binmin[axis][bin], binmax[axis][bin]);
		}
	}
	for (i=0 ; i<count ; i++)
	{
		const tribounds_t *tb = &b->tb[b->idx[first+i]];
		for (axis=0 ; axis<3 ; axis++)
		{
			bin = (int)((tb->centroid[axis] - cmin[axis]) * scale[axis]);
			if (bin >= NUM_BINS) bin = NUM_BINS-1;
			if (bin < 0) bin = 0;
			binc[axis][bin]++;
			bounds_add (binmin[axis][bin], binmax[axis][bin], tb->bmin, tb->bmax);
		}
	}

	// evaluate SAH for every split plane (cost in units of triangle tests, 8 per pack)
	bestcost = 1e30f;
	{
		float rootsa = surface_area (bmin, bmax);
		if (rootsa <= 0) rootsa = 1e-30f;
		for (axis=0 ; axis<3 ; axis++)
		{
			float	rmin[NUM_BINS][3], rmax[NUM_BINS][3];
			int		rcount[NUM_BINS];
			float	lmin[3], lmax[3];
			int		lcount;
			if (scale[axis] == 0)
				continue;
			// sweep from the right
			bounds_reset (rmin[NUM_BINS-1], rmax[NUM_BINS-1]);
			rcount[NUM_BINS-1] = 0;
			for (bin=NUM_BINS-1 ; bin>0 ; bin--)
			{
				memcpy (rmin[bin-1], rmin[bin], sizeof(float)*3);
				memcpy (rmax[bin-1], rmax[bin], sizeof(float)*3);
				bounds_add (rmin[bin-1], rmax[bin-1], binmin[axis][bin], binmax[axis][bin]);
				rcount[bin-1] = rcount[bin] + binc[axis][bin];
			}
			// sweep from the left
			bounds_reset (lmin, lmax);
			lcount = 0;
			for (bin=0 ; bin<NUM_BINS-1 ; bin++)
			{
				float cost;
				bounds_add (lmin, lmax, binmin[axis][bin], binmax[axis][bin]);
				lcount += binc[axis][bin];
				if (lcount == 0 || rcount[bin] == 0)
					continue;
				cost = 1.0f + (surface_area (lmin, lmax) * ((lcount + 7) / 8) + surface_area (rmin[bin], rmax[bin]) * ((rcount[bin] + 7) / 8)) / rootsa;
				if (cost < bestcost)
				{
					bestcost = cost;
					bestaxis = axis;
					bestbin = bin;
				}
			}
		}
	}

	leafcost = (float)((count + 7) / 8);
	if (bestaxis < 0 || (bestcost >= leafcost && count <= MAX_LEAF_TRIS))
	{
		if (bestaxis < 0 && count > MAX_LEAF_TRIS)
		{
			// all centroids coincide: split in the middle
			int mid = first + count/2;
			int l = build_recursive (b, first, mid - first, depth+1);
			int r = build_recursive (b, mid, first + count - mid, depth+1);
			n = &b->nodes[nodei];		// the node array may have been reallocated
			n->left = l;
			n->right = r;
			return nodei;
		}
		make_leaf (b, nodei, first, count);
		return nodei;
	}

	// partition
	{
		int lo = first, hi = first + count - 1;
		float split = cmin[bestaxis] + (bestbin + 1) / scale[bestaxis];
		while (lo <= hi)
		{
			const tribounds_t *tb = &b->tb[b->idx[lo]];
			int bb = (int)((tb->centroid[bestaxis] - cmin[bestaxis]) * scale[bestaxis]);
			if (bb >= NUM_BINS) bb = NUM_BINS-1;
			if (bb <= bestbin)
				lo++;
			else
			{
				int t = b->idx[lo]; b->idx[lo] = b->idx[hi]; b->idx[hi] = t;
				hi--;
			}
		}
		(void)split;
		if (lo == first || lo == first + count)
			lo = first + count/2;		// degenerate; median split
		{
			int l = build_recursive (b, first, lo - first, depth+1);
			int r = build_recursive (b, lo, first + count - lo, depth+1);
			n = &b->nodes[nodei];		// the node array may have been reallocated
			n->left = l;
			n->right = r;
		}
	}
	return nodei;
}

/*
=================
collapse

Converts the binary tree into 8-wide nodes.
=================
*/
typedef struct
{
	rt_bvh8_node_t	*nodes;
	int				numnodes, maxnodes;
} collapser_t;

static int alloc_node8 (collapser_t *c)
{
	if (c->numnodes >= c->maxnodes)
	{
		rt_bvh8_node_t *nn;
		int newmax = c->maxnodes ? c->maxnodes * 2 : 256;
		nn = (rt_bvh8_node_t *)rt_aligned_alloc (newmax * sizeof(rt_bvh8_node_t), 64);
		if (!nn)
			Sys_Error ("RT_BuildMeshBVH: out of memory (nodes)");
		if (c->nodes)
		{
			memcpy (nn, c->nodes, c->numnodes * sizeof(rt_bvh8_node_t));
			rt_aligned_free (c->nodes);
		}
		c->nodes = nn;
		c->maxnodes = newmax;
	}
	memset (&c->nodes[c->numnodes], 0, sizeof(rt_bvh8_node_t));
	return c->numnodes++;
}

static int collapse (builder_t *b, collapser_t *c, int bi)
{
	int		children[8], numchildren, i, ni;
	bnode_t	*bn = &b->nodes[bi];

	if (bn->left < 0)
	{
		// a leaf at this level: wrap it in a node with a single child
		ni = alloc_node8 (c);
		for (i=0 ; i<8 ; i++)
		{
			int a;
			for (a=0 ; a<3 ; a++)
			{
				c->nodes[ni].bmin[a][i] = 1e30f;
				c->nodes[ni].bmax[a][i] = -1e30f;
			}
		}
		for (i=0 ; i<3 ; i++)
		{
			c->nodes[ni].bmin[i][0] = bn->bmin[i];
			c->nodes[ni].bmax[i][0] = bn->bmax[i];
		}
		c->nodes[ni].child[0] = RT_MAKE_LEAF (bn->firstpack, bn->numpacks);
		return ni;
	}

	children[0] = bn->left;
	children[1] = bn->right;
	numchildren = 2;
	while (numchildren < 8)
	{
		int best = -1;
		float bestsa = -1;
		for (i=0 ; i<numchildren ; i++)
		{
			const bnode_t *cn = &b->nodes[children[i]];
			if (cn->left >= 0)
			{
				float sa = surface_area (cn->bmin, cn->bmax);
				if (sa > bestsa)
				{
					bestsa = sa;
					best = i;
				}
			}
		}
		if (best < 0)
			break;
		{
			const bnode_t *cn = &b->nodes[children[best]];
			int l = cn->left, r = cn->right;
			children[best] = l;
			children[numchildren++] = r;
		}
	}

	ni = alloc_node8 (c);
	for (i=0 ; i<8 ; i++)
	{
		int a;
		for (a=0 ; a<3 ; a++)
		{
			c->nodes[ni].bmin[a][i] = 1e30f;
			c->nodes[ni].bmax[a][i] = -1e30f;
		}
		c->nodes[ni].child[i] = 0;
	}
	for (i=0 ; i<numchildren ; i++)
	{
		const bnode_t *cn = &b->nodes[children[i]];
		int a;
		uint32_t ref;
		for (a=0 ; a<3 ; a++)
		{
			c->nodes[ni].bmin[a][i] = cn->bmin[a];
			c->nodes[ni].bmax[a][i] = cn->bmax[a];
		}
		if (cn->left < 0)
			ref = RT_MAKE_LEAF (cn->firstpack, cn->numpacks);
		else
		{
			int sub = collapse (b, c, children[i]);
			ref = (uint32_t)sub;
		}
		c->nodes[ni].child[i] = ref;
	}
	return ni;
}

/*
=================
RT_BuildMeshBVH
=================
*/
void RT_BuildMeshBVH (rt_mesh_t *mesh)
{
	builder_t	b;
	collapser_t	c;
	int			i, root;

	RT_FreeMeshBVH (mesh);
	if (mesh->numtris <= 0)
		return;
	build_fast = mesh->dynamic;

	memset (&b, 0, sizeof(b));
	memset (&c, 0, sizeof(c));
	b.mesh = mesh;
	b.idx = (int *)malloc (mesh->numtris * sizeof(int));
	b.tb = (tribounds_t *)malloc (mesh->numtris * sizeof(tribounds_t));
	bounds_reset (mesh->bmin, mesh->bmax);
	for (i=0 ; i<mesh->numtris ; i++)
	{
		const rt_tri_t *t = &mesh->tris[i];
		tribounds_t *tb = &b.tb[i];
		int k;
		b.idx[i] = i;
		bounds_reset (tb->bmin, tb->bmax);
		for (k=0 ; k<3 ; k++)
			bounds_add_point (tb->bmin, tb->bmax, mesh->verts[t->v[k]].pos);
		for (k=0 ; k<3 ; k++)
			tb->centroid[k] = 0.5f * (tb->bmin[k] + tb->bmax[k]);
		bounds_add (mesh->bmin, mesh->bmax, tb->bmin, tb->bmax);
	}

	root = build_recursive (&b, 0, mesh->numtris, 0);
	collapse (&b, &c, root);

	mesh->nodes = c.nodes;
	mesh->numnodes = c.numnodes;
	mesh->packs = b.packs;
	mesh->numpacks = b.numpacks;

	free (b.idx);
	free (b.tb);
	free (b.nodes);
}

void RT_FreeMeshBVH (rt_mesh_t *mesh)
{
	if (mesh->nodes)
		rt_aligned_free (mesh->nodes);
	if (mesh->packs)
		rt_aligned_free (mesh->packs);
	mesh->nodes = NULL;
	mesh->packs = NULL;
	mesh->numnodes = mesh->numpacks = 0;
}

//============================================================================
// top-level BVH over instances
//============================================================================
static int		tlas_max;

static int tlas_alloc (void)
{
	if (rt_scene.numtlas >= tlas_max)
	{
		tlas_max = tlas_max ? tlas_max * 2 : 1024;
		rt_scene.tlas = (rt_tlas_node_t *)realloc (rt_scene.tlas, tlas_max * sizeof(rt_tlas_node_t));
		if (!rt_scene.tlas)
			Sys_Error ("RT_BuildTLAS: out of memory");
	}
	memset (&rt_scene.tlas[rt_scene.numtlas], 0, sizeof(rt_tlas_node_t));
	return rt_scene.numtlas++;
}

static int tlas_build (int first, int count, int depth)
{
	int		ni = tlas_alloc ();
	float	bmin[3], bmax[3], cmin[3], cmax[3];
	int		i, axis, lo, hi;
	float	mid;

	bounds_reset (bmin, bmax);
	bounds_reset (cmin, cmax);
	for (i=0 ; i<count ; i++)
	{
		const rt_instance_t *in = &rt_scene.insts[rt_scene.tlas_order[first+i]];
		float c[3];
		bounds_add (bmin, bmax, in->bmin, in->bmax);
		c[0] = 0.5f*(in->bmin[0]+in->bmax[0]);
		c[1] = 0.5f*(in->bmin[1]+in->bmax[1]);
		c[2] = 0.5f*(in->bmin[2]+in->bmax[2]);
		bounds_add_point (cmin, cmax, c);
	}
	memcpy (rt_scene.tlas[ni].bmin, bmin, sizeof(bmin));
	memcpy (rt_scene.tlas[ni].bmax, bmax, sizeof(bmax));

	if (count <= 2 || depth > 40)
	{
		rt_scene.tlas[ni].left = -1;
		rt_scene.tlas[ni].right = first;
		rt_scene.tlas[ni].count = count;
		return ni;
	}

	axis = 0;
	if (cmax[1]-cmin[1] > cmax[axis]-cmin[axis]) axis = 1;
	if (cmax[2]-cmin[2] > cmax[axis]-cmin[axis]) axis = 2;
	mid = 0.5f * (cmin[axis] + cmax[axis]);
	lo = first; hi = first + count - 1;
	while (lo <= hi)
	{
		const rt_instance_t *in = &rt_scene.insts[rt_scene.tlas_order[lo]];
		if (0.5f*(in->bmin[axis]+in->bmax[axis]) <= mid)
			lo++;
		else
		{
			int t = rt_scene.tlas_order[lo];
			rt_scene.tlas_order[lo] = rt_scene.tlas_order[hi];
			rt_scene.tlas_order[hi] = t;
			hi--;
		}
	}
	if (lo == first || lo == first + count)
		lo = first + count/2;
	{
		int l = tlas_build (first, lo - first, depth+1);
		int r = tlas_build (lo, first + count - lo, depth+1);
		rt_scene.tlas[ni].left = l;
		rt_scene.tlas[ni].right = r;
		rt_scene.tlas[ni].count = 0;
	}
	return ni;
}

void RT_FreeTLAS (void)
{
	if (rt_scene.tlas) free (rt_scene.tlas);
	rt_scene.tlas = NULL;
	rt_scene.numtlas = 0;
	tlas_max = 0;
}

void RT_BuildTLAS (void)
{
	int		i;

	rt_scene.numtlas = 0;
	for (i=0 ; i<rt_scene.numinsts ; i++)
		rt_scene.tlas_order[i] = i;
	if (rt_scene.numinsts == 0)
		return;
	tlas_build (0, rt_scene.numinsts, 0);
}
