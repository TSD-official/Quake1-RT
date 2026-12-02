// RTQuake - inputs of the upscaler (AMD FSR through the FFX API): the lit color
// of the 3D view, a device depth buffer and motion vectors, all at render
// resolution.  Two sources, selected by a root constant:
//   mode 0: the G-buffer of the DXR tracer (color * albedo + emissive, view
//           depth, world positions),
//   mode 1: the view of the classic software rasterizer (palette indices and
//           the 16-bit 1/z buffer, see RT_RasterView).
// The upscaler (and whatever hooks its dispatch, such as DLSS-NR on AMD) reads
// exactly these three textures.

#include "rt_common.hlsli"

struct PrepConstants
{
	uint	mode;		// 0 DXR G-buffer, 1 software rasterizer
	uint	pad0, pad1, pad2;
};
RT_PASS_CONSTANTS ConstantBuffer<PrepConstants> pc : register(b1);

// pixel position (render resolution, y down) of a world position for a camera
// given as origin, forward (w = tan of half the horizontal fov), right (w = tan
// of half the vertical fov) and up
bool project(float3 wpos, float3 org, float4 fwd, float4 right, float3 up, out float2 pxy)
{
	float3 v = wpos - org;
	float z = dot(v, fwd.xyz);
	pxy = 0;
	if (z <= 1e-3f)
		return false;
	float x = dot(v, right.xyz) / (z * fwd.w);
	float y = dot(v, up) / (z * right.w);
	pxy = float2((x * 0.5f + 0.5f) * g.res.x, (0.5f - y * 0.5f) * g.res.y);
	return true;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	uint2 px = id.xy;
	uint w = g.res.x, h = g.res.y;
	if (px.x >= w || px.y >= h)
		return;

	RWTexture2D<float4> outColor = ResourceDescriptorHeap[g.heap9.x];
	RWTexture2D<float> outDepth = ResourceDescriptorHeap[g.heap9.y];
	RWTexture2D<float2> outMotion = ResourceDescriptorHeap[g.heap9.z];

	float znear = g.fsr_proj.x, zfar = g.fsr_proj.y;

	// view ray through the pixel center, forward component 1
	float sx = ((px.x + 0.5f) / w) * 2.0f - 1.0f;
	float sy = 1.0f - ((px.y + 0.5f) / h) * 2.0f;
	float3 ray = g.cam_forward.xyz + g.cam_right.xyz * (sx * g.cam_forward.w) + g.cam_up.xyz * (sy * g.cam_right.w);

	float3 c, wp;
	float z;				// view depth, <= 0: nothing was hit (sky)
	bool attached = false;	// moves with the camera (the weapon model): no motion

	if (pc.mode == 0)
	{
		RWTexture2D<float4> color = ResourceDescriptorHeap[g.heap5.x];
		RWTexture2D<float4> albedo = ResourceDescriptorHeap[g.heap5.y];
		RWTexture2D<float4> emissive = ResourceDescriptorHeap[g.heap5.z];
		RWTexture2D<float4> normalDepth = ResourceDescriptorHeap[g.heap5.w];
		RWTexture2D<float4> wpos = ResourceDescriptorHeap[g.heap6.x];
		RWTexture2D<uint> objid = ResourceDescriptorHeap[g.heap6.y];

		c = color[px].rgb * albedo[px].rgb + emissive[px].rgb;
		z = normalDepth[px].w;
		if (g.fog.x > 0)
		{
			// the same fog as the composite applies without the upscaler
			float d = g.fog.x * (1.0f / 64.0f) * (z > 0 ? z : 1024.0f);
			float f = saturate(exp(-d * d));
			c = c * f + g.fog.yzw * (1 - f);
		}
		wp = wpos[px].xyz;
		// the weapon model is the only hit without an entity (object id 0)
		attached = z > 0 && objid[px] == 0;
	}
	else
	{
		Texture2D<uint> rcolor = ResourceDescriptorHeap[g.heap10.x];
		Texture2D<uint> rdepth = ResourceDescriptorHeap[g.heap10.y];

		c = Palette()[rcolor.Load(int3(px, 0)) & 255].rgb;
		// z code of RT_RasterView: bit 15 = weapon model, low bits = 1/z * 0x8000
		// (0 = the background / sky at infinity)
		uint code = rdepth.Load(int3(px, 0));
		uint zi = code & 0x7fffu;
		attached = (code & 0x8000u) != 0;
		z = zi > 0 ? 32768.0f / (float)zi : 0;
		if (attached)
			z *= 3.0f;		// the rasterizer draws the weapon with 1/z scaled by 3
		wp = g.cam_org.xyz + ray * z;
	}

	if (z <= 0)
	{
		// sky: a point far along the view ray, so that its motion is the camera rotation
		z = zfar;
		wp = g.cam_org.xyz + ray * zfar;
	}
	z = clamp(z, znear, zfar);

	// motion vector: where the point was in the previous frame minus where it is
	// now, in render pixels
	float2 mv = 0;
	if (!attached)
	{
		float2 cur, prev;
		if (project(wp, g.cam_org.xyz, g.cam_forward, g.cam_right, g.cam_up.xyz, cur)
			&& project(wp, g.prev_org.xyz, g.prev_forward, g.prev_right, g.prev_up.xyz, prev))
			mv = prev - cur;
	}

	outColor[px] = float4(max(c, 0), 1);
	// device depth of a standard projection: 0 at the near plane, 1 at the far plane
	outDepth[px] = (zfar / (zfar - znear)) * (1.0f - znear / z);
	outMotion[px] = mv;
}
