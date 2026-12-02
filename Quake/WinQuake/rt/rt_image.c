/*
RTQuake - ray tracing / path tracing for Quake
Copyright (C) 2026 HoneyBadger

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.
*/
// rt_image.c -- TGA loading, skybox cubemaps and the classic Quake sky

#include "rt_local.h"

float	rt_srgb_lut[256];

/*
=================
RT_LoadTGA

Loads an uncompressed or RLE 24/32 bit TGA through the Quake filesystem.
Returns a malloc'd RGBA8 (R in the low byte) top-down image.
=================
*/
unsigned *RT_LoadTGA (const char *name, int *width, int *height)
{
	byte		*data, *p, *end;
	int			mark, idlen, cmaptype, imgtype, bpp, descriptor, w, h, x, y, topdown;
	unsigned	*out;

	mark = Hunk_LowMark ();
	data = (byte *)COM_LoadHunkFile ((char *)name);
	if (!data)
		return NULL;
	if (com_filesize < 18)
	{
		Hunk_FreeToLowMark (mark);
		return NULL;
	}
	idlen = data[0];
	cmaptype = data[1];
	imgtype = data[2];
	w = data[12] | (data[13] << 8);
	h = data[14] | (data[15] << 8);
	bpp = data[16];
	descriptor = data[17];
	topdown = (descriptor & 0x20) != 0;
	if (cmaptype != 0 || (imgtype != 2 && imgtype != 10) || (bpp != 24 && bpp != 32) || w <= 0 || h <= 0 || w > 8192 || h > 8192)
	{
		Con_Printf ("RT_LoadTGA: unsupported TGA %s (type %i, %i bpp)\n", name, imgtype, bpp);
		Hunk_FreeToLowMark (mark);
		return NULL;
	}
	out = (unsigned *)malloc (w * h * sizeof(unsigned));
	p = data + 18 + idlen;
	end = data + com_filesize;
	x = 0;
	y = 0;
	{
		int		pixels = w * h, i = 0, bytes = bpp / 8;
		while (i < pixels && p < end)
		{
			int run = 1, raw = 1;
			if (imgtype == 10)
			{
				int packet = *p++;
				run = (packet & 0x7f) + 1;
				raw = !(packet & 0x80);
			}
			{
				unsigned c = 0;
				int k;
				for (k=0 ; k<run && i<pixels ; k++)
				{
					if (raw || k == 0)
					{
						if (p + bytes > end)
							break;
						c = (unsigned)p[2] | ((unsigned)p[1] << 8) | ((unsigned)p[0] << 16) | ((bytes == 4 ? (unsigned)p[3] : 255u) << 24);
						p += bytes;
					}
					x = i % w;
					y = i / w;
					if (!topdown)
						y = h - 1 - y;
					out[y * w + x] = c;
					i++;
				}
			}
		}
	}
	Hunk_FreeToLowMark (mark);
	*width = w;
	*height = h;
	return out;
}

/*
=================
Skybox
=================
*/
static const char *sky_suf[6] = {"rt", "bk", "lf", "ft", "up", "dn"};
static const int vec_to_st[6][3] = { {-2,3,1}, {2,3,-1}, {1,3,2}, {-1,3,-2}, {-2,-1,3}, {-2,1,-3} };

void RT_FreeSky (void)
{
	int		i;
	for (i=0 ; i<6 ; i++)
	{
		if (rt_scene.sky.faces[i])
			free (rt_scene.sky.faces[i]);
		rt_scene.sky.faces[i] = NULL;
	}
	rt_scene.sky.has_box = 0;
	rt_scene.sky.size = 0;
}

void RT_LoadSkybox (const char *name)
{
	int		i, w, h, size = 0;
	char	path[MAX_QPATH];
	double	sum[3] = {0,0,0};
	int		count = 0;

	RT_FreeSky ();
	if (!name || !name[0])
		return;
	for (i=0 ; i<6 ; i++)
	{
		sprintf (path, "gfx/env/%s%s.tga", name, sky_suf[i]);
		rt_scene.sky.faces[i] = RT_LoadTGA (path, &w, &h);
		if (!rt_scene.sky.faces[i] || w != h || (size && w != size))
		{
			Con_Printf ("RT: skybox %s incomplete (%s)\n", name, path);
			RT_FreeSky ();
			return;
		}
		size = w;
	}
	rt_scene.sky.size = size;
	rt_scene.sky.has_box = 1;
	strncpy (rt_scene.sky.name, name, sizeof(rt_scene.sky.name)-1);
	// average radiance (for ambient when the map has no sunlight2)
	for (i=0 ; i<6 ; i++)
	{
		int n = size*size, k, step = (n > 65536) ? n / 65536 : 1;
		for (k=0 ; k<n ; k+=step)
		{
			unsigned c = rt_scene.sky.faces[i][k];
			sum[0] += rt_srgb_lut[c & 255];
			sum[1] += rt_srgb_lut[(c>>8) & 255];
			sum[2] += rt_srgb_lut[(c>>16) & 255];
			count++;
		}
	}
	if (count)
	{
		rt_scene.sky.avg[0] = (float)(sum[0] / count);
		rt_scene.sky.avg[1] = (float)(sum[1] / count);
		rt_scene.sky.avg[2] = (float)(sum[2] / count);
	}
	Con_Printf ("RT: loaded skybox %s (%ix%i)\n", name, size, size);
}

static void sample_box (const float *dir, float *rgb)
{
	float	av[3], s, t, dv;
	int		axis, j;
	const rt_sky_t *sky = &rt_scene.sky;
	unsigned c;
	int		x, y;

	av[0] = fabsf (dir[0]); av[1] = fabsf (dir[1]); av[2] = fabsf (dir[2]);
	if (av[0] > av[1] && av[0] > av[2])
		axis = (dir[0] < 0) ? 1 : 0;
	else if (av[1] > av[2] && av[1] > av[0])
		axis = (dir[1] < 0) ? 3 : 2;
	else
		axis = (dir[2] < 0) ? 5 : 4;

	j = vec_to_st[axis][2];
	dv = (j > 0) ? dir[j-1] : -dir[-j-1];
	if (dv < 1e-6f) dv = 1e-6f;
	j = vec_to_st[axis][0];
	s = (j < 0) ? -dir[-j-1] / dv : dir[j-1] / dv;
	j = vec_to_st[axis][1];
	t = (j < 0) ? -dir[-j-1] / dv : dir[j-1] / dv;
	s = (s + 1) * 0.5f;
	t = 1.0f - (t + 1) * 0.5f;
	x = (int)(s * sky->size);
	y = (int)(t * sky->size);
	if (x < 0) x = 0; if (x >= sky->size) x = sky->size - 1;
	if (y < 0) y = 0; if (y >= sky->size) y = sky->size - 1;
	c = sky->faces[axis][y * sky->size + x];
	rgb[0] = rt_srgb_lut[c & 255];
	rgb[1] = rt_srgb_lut[(c>>8) & 255];
	rgb[2] = rt_srgb_lut[(c>>16) & 255];
}

static void sample_classic (const float *dir, float *rgb)
{
	float	d[3], len, s, t;
	int		x, y;
	byte	idx;
	const rt_sky_t *sky = &rt_scene.sky;
	float	speed = (float)(cl.time * 8.0), speed2 = (float)(cl.time * 16.0);

	d[0] = dir[0]; d[1] = dir[1]; d[2] = dir[2] * 3;		// flatten the sphere
	len = sqrtf (d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
	if (len < 1e-6f) len = 1e-6f;
	len = 6*63 / len;
	d[0] *= len; d[1] *= len;

	// front (alpha) layer
	s = (speed2 + d[0]) * (1.0f/128); t = (speed2 + d[1]) * (1.0f/128);
	x = ((int)floorf (s * 128)) & 127; y = ((int)floorf (t * 128)) & 127;
	idx = sky->sky_alpha[y*128 + x];
	if (!idx)
	{
		s = (speed + d[0]) * (1.0f/128); t = (speed + d[1]) * (1.0f/128);
		x = ((int)floorf (s * 128)) & 127; y = ((int)floorf (t * 128)) & 127;
		idx = sky->sky_solid[y*128 + x];
	}
	rgb[0] = rt_scene.palette_linear[idx][0];
	rgb[1] = rt_scene.palette_linear[idx][1];
	rgb[2] = rt_scene.palette_linear[idx][2];
}

/*
=================
RT_SampleSky

Radiance seen by a ray that leaves the world through a sky surface.
=================
*/
void RT_SampleSky (const float *dir, float *rgb)
{
	float	scale = rt_sky.value;
	if (rt_scene.sky.has_box)
		sample_box (dir, rgb);
	else if (rt_scene.sky.has_classic)
		sample_classic (dir, rgb);
	else
	{
		rgb[0] = 0.3f; rgb[1] = 0.4f; rgb[2] = 0.6f;
	}
	rgb[0] *= scale; rgb[1] *= scale; rgb[2] *= scale;
}

/*
=================
RT_SkyLightRadiance

Radiance used when the sky illuminates surfaces (bounce rays / sky NEE).
Uses the map compiler's sunlight2/sunlight3 dome lights when present.
=================
*/
void RT_SkyLightRadiance (const float *dir, float *rgb)
{
	const rt_sun_t *sun = &rt_scene.sun;
	float	scale = rt_skylight.value;

	if (sun->sky_intensity > 0 || sun->ground_intensity > 0)
	{
		if (dir[2] >= 0 || sun->ground_intensity <= 0)
		{
			float k = sun->sky_intensity / 128.0f * scale;
			rgb[0] = sun->sky_color[0] * k; rgb[1] = sun->sky_color[1] * k; rgb[2] = sun->sky_color[2] * k;
		}
		else
		{
			float k = sun->ground_intensity / 128.0f * scale;
			rgb[0] = sun->ground_color[0] * k; rgb[1] = sun->ground_color[1] * k; rgb[2] = sun->ground_color[2] * k;
		}
		return;
	}
	if (rt_scene.sky.has_box)
	{
		rgb[0] = rt_scene.sky.avg[0] * scale;
		rgb[1] = rt_scene.sky.avg[1] * scale;
		rgb[2] = rt_scene.sky.avg[2] * scale;
		return;
	}
	// classic sky: a dim bluish ambient
	rgb[0] = 0.25f * scale; rgb[1] = 0.3f * scale; rgb[2] = 0.4f * scale;
}
