// RTQuake - what the Metal backend hands to those who work on the 3D view after
// it was rendered: motion vectors (the neural rendering daemon, rt_nr, and the
// upscaler) and the upscaler's color and depth (rt_fsr: MetalFX).  The Metal
// counterpart of dxr/shaders/fsr_prep.hlsl.
//
// Two sources: the G-buffer of the tracer (view depth, world positions, object
// ids), or the view of the classic software rasterizer (its 16-bit 1/z buffer
// as z codes, see RT_RasterView), read from the frame's upload memory.

#include "rt_common.h"

// the geometry of a render pixel: view depth (0: nothing was hit, the sky), the world
// position, the object id (0 = the weapon model, which moves with the camera; 1 = the
// world; above that entity number + 1)
struct PixelGeo
{
	float	z;
	float3	wp;
	uint	obj;
	bool	attached;
};

static inline float3 pixel_ray (constant FrameConstants &g, uint2 px)
{
	float sx = ((px.x + 0.5f) / g.res.x) * 2.0f - 1.0f;
	float sy = 1.0f - ((px.y + 0.5f) / g.res.y) * 2.0f;
	return g.cam_forward.xyz + g.cam_right.xyz * (sx * g.cam_forward.w) + g.cam_up.xyz * (sy * g.cam_right.w);
}

static inline PixelGeo raster_geo (constant FrameConstants &g, const device ushort *zcodes, uint2 px)
{
	// z code of RT_RasterView: bit 15 = weapon model, low bits = 1/z * 0x8000
	// (0 = the background / sky at infinity)
	PixelGeo o;
	uint code = zcodes[px.y * g.res.x + px.x];
	uint zi = code & 0x7fffu;
	o.attached = (code & 0x8000u) != 0;
	o.z = zi > 0 ? 32768.0f / (float)zi : 0;
	if (o.attached)
		o.z *= 3.0f;		// the rasterizer draws the weapon with 1/z scaled by 3
	o.wp = g.cam_org.xyz + pixel_ray (g, px) * o.z;
	o.obj = o.attached ? 0u : 1u;
	return o;
}

//============================================================================
// motion vectors, render sized: where the point of a pixel was in the previous
// frame minus where it is now, in render pixels.  The camera's motion, and for
// an entity the motion table knows (frame generation's, by object id) its own.
// The weapon model moves with the camera: no motion.  The sky lies at infinity,
// its motion is the camera's rotation alone.  The view is not jittered.
//============================================================================
kernel void motion_vectors (constant FrameConstants &g [[buffer(0)]],
	const device ushort *zcodes [[buffer(1)]],
	const device GpuFgMotion *table [[buffer(2)]],
	texture2d<float, access::read> normalDepth [[texture(0)]],
	texture2d<float, access::read> wpos [[texture(1)]],
	texture2d<uint, access::read> objid [[texture(2)]],
	texture2d<float, access::write> outMotion [[texture(3)]],
	uint2 px [[thread_position_in_grid]])
{
	uint w = g.res.x, h = g.res.y;
	if (px.x >= w || px.y >= h)
		return;

	PixelGeo p;
	if (g.fg.y != 0)
		p = raster_geo (g, zcodes, px);
	else
	{
		p.z = normalDepth.read (px).w;
		p.wp = wpos.read (px).xyz;
		uint oid = objid.read (px).r;
		// the weapon model is the only hit without an entity (object id 0)
		p.attached = p.z > 0 && oid == 0;
		p.obj = oid < GFG_MAX_OBJECTS ? oid : 1u;
	}

	float3 was = p.wp;
	if (p.z <= 0)
	{
		// sky: a point far along the view ray
		p.wp = g.cam_org.xyz + pixel_ray (g, px) * g.proj.y;
		was = p.wp;
	}
	else if (!p.attached)
		was = moved_point (table, g.misc3.y, p.wp, p.obj, true);

	float2 mv = 0;
	if (!p.attached)
	{
		float2 cur, prev;
		float zc, zp;
		if (project_camera (p.wp, g.cam_org.xyz, g.cam_forward, g.cam_right, g.cam_up.xyz, float2 (w, h), cur, zc)
			&& project_camera (was, g.prev_org.xyz, g.prev_forward, g.prev_right, g.prev_up.xyz, float2 (w, h), prev, zp))
			mv = prev - cur;
	}
	outMotion.write (float4 (mv, 0, 0), px);
}

//============================================================================
// the upscaler's color and depth, render sized: the lit color of the view
// (the tracer: radiance before exposure, with the composite's fog; the
// rasterizer: its palette colors, linear) and a device depth buffer of a
// standard projection (0 at the near plane, 1 at the far plane)
//============================================================================
kernel void upscale_prep (constant FrameConstants &g [[buffer(0)]],
	const device float4 *palette [[buffer(1)]],
	const device uchar *raster [[buffer(2)]],
	const device ushort *zcodes [[buffer(3)]],
	texture2d<float, access::read> color [[texture(0)]],
	texture2d<float, access::read> albedo [[texture(1)]],
	texture2d<float, access::read> emissive [[texture(2)]],
	texture2d<float, access::read> normalDepth [[texture(3)]],
	texture2d<float, access::write> outColor [[texture(4)]],
	texture2d<float, access::write> outDepth [[texture(5)]],
	uint2 px [[thread_position_in_grid]])
{
	uint w = g.res.x, h = g.res.y;
	if (px.x >= w || px.y >= h)
		return;

	float znear = g.proj.x, zfar = g.proj.y;
	float3 c;
	float z;
	if (g.fg.y != 0)
	{
		c = palette[raster[px.y * w + px.x]].rgb;
		z = raster_geo (g, zcodes, px).z;
	}
	else
	{
		c = color.read (px).rgb * albedo.read (px).rgb + emissive.read (px).rgb;
		z = normalDepth.read (px).w;
		if (g.fog.x > 0)
		{
			// the same fog as the composite applies without the upscaler
			float d = g.fog.x * (1.0f / 64.0f) * (z > 0 ? z : 1024.0f);
			float f = saturate (exp (-d * d));
			c = c * f + g.fog.yzw * (1 - f);
		}
	}
	if (z <= 0)
		z = zfar;
	z = clamp (z, znear, zfar);

	outColor.write (float4 (max (c, 0.0f), 1), px);
	outDepth.write (float4 ((zfar / (zfar - znear)) * (1.0f - znear / z), 0, 0, 0), px);
}
