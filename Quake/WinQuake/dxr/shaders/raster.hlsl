// RTQuake - the rasterizer (rt_mode 3): the scene drawn by the GPU instead of traced
// (the Vulkan backend; the port of the Metal backend's raster_vertex,
// raster_fragment and billboard_fragment).
//
// The triangles are those of the tracer, in the same buffers.  A draw call names
// an instance record and a range of arena triangles (DrawArgs, push constants); the
// vertex shader fetches its vertex from the arena by the number of the vertex
// (three for every triangle), so there is no vertex or index buffer to bind.  What
// is drawn is not a color but what the tracer's primary ray would have brought
// back: the triangle and the instance the pixel shows (its "visibility").  The
// shading kernel (pathtrace.hlsl with RT_RASTER) then makes the same G-buffer of
// it, with the map's lightmaps for light, and everything after it (the composite,
// neural rendering, frame generation) does not know the difference.
//
// Sprites and particles are drawn afterwards, against the depth of the rest and
// into three images of their own, with blending that adds up what
// apply_translucent adds up along a ray: emission and coverage, the lit part,
// and the product of what the layers let through.
//
// Depth is reversed and the far plane is infinitely far: z / w is the near plane
// over the distance, 1 at the near plane and 0 at infinity.  (The SPIR-V of the
// vertex shader is compiled with -fvk-invert-y: Vulkan's y points down.)

#include "rt_common.hlsli"

struct DrawArgs
{
	uint	inst;		// the instance's record
	uint	triBase;	// first triangle of the range, in the arena
	uint	flags;		// 1 = the range is alpha tested
	uint	pad;
};
RT_PASS_CONSTANTS ConstantBuffer<DrawArgs> da : register(b1);

struct DrawVary
{
	float4	pos : SV_Position;
	float3	bary : BARY;			// weights of the triangle's three vertices (the billboards')
	float2	uv : UV;				// (the alpha test's)
	nointerpolation uint tri : TRI;
};

DrawVary raster_vs(uint vid : SV_VertexID)
{
	DrawVary o;
	uint ti = da.triBase + vid / 3u, corner = vid % 3u;
	GpuTri t = Tris()[ti];
	GpuVertex v = Vertices()[corner == 0 ? t.v0 : (corner == 1 ? t.v1 : t.v2)];
	GpuInstance inst = Instances()[da.inst];
	float3 w = transform_point(inst.xf0, inst.xf1, inst.xf2, float3(v.px, v.py, v.pz));
	float3 r = w - g.cam_org.xyz;
	// (the camera of the tracer's rays: forward.w and right.w are the tangents of half the
	// field of view; fsr_proj.x is the near plane)
	o.pos = float4(dot(r, g.cam_right.xyz) / g.cam_forward.w, dot(r, g.cam_up.xyz) / g.cam_right.w, g.fsr_proj.x, dot(r, g.cam_forward.xyz));
	o.bary = float3(corner == 0 ? 1.0f : 0.0f, corner == 1 ? 1.0f : 0.0f, corner == 2 ? 1.0f : 0.0f);
	o.uv = float2(v.u, v.v);
	o.tri = ti;
	return o;
}

// what is seen at the pixel: the triangle, and the instance record + 1 (0: nothing was
// drawn there).  The opaque ranges have a shader without a discard, which the depth test can
// go before (a discard in the shader, even one that is never taken, moves the test after it
// for every pixel of every triangle); the alpha tested ranges have raster_alpha_ps.
[earlydepthstencil]
uint2 raster_ps(DrawVary i) : SV_Target0
{
	return uint2(i.tri, da.inst + 1u);
}

uint2 raster_alpha_ps(DrawVary i) : SV_Target0
{
	if (!alpha_test(Tris()[i.tri].matflags & 0xffff, i.uv))
		discard;
	return uint2(i.tri, da.inst + 1u);
}

struct BillboardOut
{
	float4	a : SV_Target0;		// rgb: emission of the covering layers * coverage, a: coverage; both add up
	float4	b : SV_Target1;		// rgb: albedo of what is lit * its weight (adds up), a: coverage (what is there is multiplied by 1 - a)
	float4	c : SV_Target2;		// rgb: emission of layers that cover nothing (adds up)
};

// (the depth test before the shader: the layers do not write depth, and the tiles below are
// marked only where a billboard is seen)
[earlydepthstencil]
BillboardOut billboard_ps(DrawVary i)
{
	float3 e, alb;
	float cov, emit;
	if (!billboard_sample(i.tri, i.bary.yz, e, alb, cov, emit))
		discard;
	// the tile of 8x8 pixels has a billboard in this frame: the shading kernel reads the layer
	// images there alone (misc3.w: heap slot of the tiles, misc3.x: the frame's mark)
	if (g.misc3.w != 0)
	{
		RWTexture2D<uint> tiles = ResourceDescriptorHeap[g.misc3.w];
		tiles[uint2(i.pos.xy) >> 3] = g.misc3.x;
	}
	BillboardOut o;
	o.a = cov > 0 ? float4(e * cov, cov) : float4(0, 0, 0, 0);
	o.b = float4(alb * (cov * (1 - emit)), cov);
	o.c = cov > 0 ? float4(0, 0, 0, 0) : float4(e, 0);
	return o;
}
