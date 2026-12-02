// RTQuake - a picture of the 3D view (view_picture): the view alone as it is
// displayed (tone mapped, sRGB), at any size, without the 2D layer, the warp and the
// palette shift.  It is what the neural rendering network is given (rt_nr), at the
// size rt_nr_scale says, and what frame generation keeps of a frame (rt_fg).
//
//   * a picture smaller than the view is the mean of what its pixel covers (up to
//     4 x 4 places of the view);
//   * with the network's input and answer bound (pic.z), what the network changed
//     about its picture is added to the view at full size: the answer minus the
//     input, both enlarged to the picture's size;
//   * pic.z 2: the view is a picture of it an earlier pass made at this size, the
//     storage image pic2.w names (the Vulkan backend's network a frame behind,
//     rt_nr_async: the answer goes on the view of the frame it was for);
//   * with a motion vector image bound (pic2.z), the motion of every pixel of the
//     picture is written too, in its pixels: where its point was in the previous
//     frame minus where it is now (the camera's motion, and an entity's own where
//     the motion table of frame generation knows it); NaN where the point was not
//     in the previous view.  That is what the network's daemon follows its history
//     with (dlss-nr-on-intel: the 'NRN2' frames).  With pic2.w set there is no NaN:
//     NVIDIA's own runtime (rt_nr through rtquake_nvngx.dll) takes the motion as it
//     is, also off the previous view, and 0 where a point cannot be followed.

#include "view.hlsli"

static const float PIC_FAR = 65536.0f;		// where the sky is: its motion is the camera's rotation

// where a camera given as origin, forward (w = tan of half the horizontal fov), right (w
// = tan of half the vertical fov) and up sees a world position: uv (0..1, y down)
bool project_uv(float3 wpos, float3 org, float4 fwd, float4 right, float3 up, out float2 uv)
{
	float3 v = wpos - org;
	float z = dot(v, fwd.xyz);
	uv = 0;
	if (z <= 1e-3f)
		return false;
	uv = float2(dot(v, right.xyz) / (z * fwd.w) * 0.5f + 0.5f, 0.5f - dot(v, up) / (z * right.w) * 0.5f);
	return true;
}

// where a point that belongs to an entity was in the previous frame (the motion table
// of frame generation, by object id)
float3 moved_back(float3 w, uint obj)
{
	if (obj < 2 || obj >= g.misc3.y || g.fg2.y == 0)
		return w;
	StructuredBuffer<GpuFgMotion> table = ResourceDescriptorHeap[g.fg2.y];
	GpuFgMotion m = table[obj];
	return transform_point(m.ba0, m.ba1, m.ba2, w);
}

// bilinear lookup of a picture at uv, the borders clamped
float3 sample_picture(Texture2D<float4> pic, float2 uv)
{
	uint w, h;
	pic.GetDimensions(w, h);
	float rx = uv.x * w - 0.5f, ry = uv.y * h - 0.5f;
	int x0 = (int)floor(rx), y0 = (int)floor(ry);
	float fx = rx - x0, fy = ry - y0;
	if (x0 < 0) { x0 = 0; fx = 0; }
	if (y0 < 0) { y0 = 0; fy = 0; }
	int x1 = min(x0 + 1, (int)w - 1), y1 = min(y0 + 1, (int)h - 1);
	x0 = min(x0, (int)w - 1); y0 = min(y0, (int)h - 1);
	float3 p00 = pic.Load(int3(x0, y0, 0)).rgb, p10 = pic.Load(int3(x1, y0, 0)).rgb;
	float3 p01 = pic.Load(int3(x0, y1, 0)).rgb, p11 = pic.Load(int3(x1, y1, 0)).rgb;
	return lerp(lerp(p00, p10, fx), lerp(p01, p11, fx), fy);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	uint2 px = id.xy;
	uint pw = g.pic.x, ph = g.pic.y;
	if (px.x >= pw || px.y >= ph)
		return;
	RWTexture2D<float4> outPic = ResourceDescriptorHeap[g.pic.w];
	uint vw = g.res2.x, vh = g.res2.y;

	// A picture smaller than the view is the mean of what its pixel covers: up to 4 x 4
	// places of the view a pixel.
	float3 c = 0;
	if (g.pic.z == 2)
	{
		RWTexture2D<float4> kept = ResourceDescriptorHeap[g.pic2.w];
		c = kept[px].rgb;
	}
	else
	{
		float kx = (float)vw / pw, ky = (float)vh / ph;
		int nx = clamp((int)ceil(kx - 0.01f), 1, 4), ny = clamp((int)ceil(ky - 0.01f), 1, 4);
		[loop]
		for (int j = 0; j < ny; j++)
			[loop]
			for (int i = 0; i < nx; i++)
				c += view_display((px.x + (i + 0.5f) / nx) * kx - 0.5f, (px.y + (j + 0.5f) / ny) * ky - 0.5f);
		c /= (float)(nx * ny);
	}

	float2 uv = (float2(px) + 0.5f) / float2(pw, ph);
	if (g.pic.z != 0)
	{
		// neural rendering: what the network changed about the picture it was given
		Texture2D<float4> nrIn = ResourceDescriptorHeap[g.pic2.x];
		Texture2D<float4> nrOut = ResourceDescriptorHeap[g.pic2.y];
		c += sample_picture(nrOut, uv) - sample_picture(nrIn, uv);
	}
	outPic[px] = float4(saturate(c), 1);

	if (g.pic2.z != 0)
	{
		// --- the motion of the pixel, in pixels of the picture ---
		RWTexture2D<float2> outMotion = ResourceDescriptorHeap[g.pic2.z];
		uint rw = g.res.x, rh = g.res.y;
		int2 rp = clamp(int2(uv * float2(rw, rh)), int2(0, 0), int2(rw, rh) - 1);
		float3 ray = g.cam_forward.xyz + g.cam_right.xyz * ((uv.x * 2.0f - 1.0f) * g.cam_forward.w) + g.cam_up.xyz * ((1.0f - uv.y * 2.0f) * g.cam_right.w);
		float z;
		float3 wp;
		uint obj = 1;
		bool attached = false;
		// (the software rasterizer's view: the Vulkan backend's GVIEW_RASTER, or the
		// Direct3D 12 backend's view through the upscaler, which is display referred)
		if (view_kind() == GVIEW_RASTER || (g.fsr.x != 0 && g.fsr.y != 0))
		{
			// the software rasterizer's z codes (RT_RasterView): bit 15 = weapon model,
			// low bits = 1/z * 0x8000, 0 = the background at infinity
			Texture2D<uint> zcodes = ResourceDescriptorHeap[g.heap10.y];
			uint code = zcodes.Load(int3(rp, 0));
			uint zi = code & 0x7fffu;
			attached = (code & 0x8000u) != 0;
			z = zi > 0 ? 32768.0f / (float)zi : 0;
			if (attached)
				z *= 3.0f;
			wp = g.cam_org.xyz + ray * z;
		}
		else
		{
			RWTexture2D<float4> normalDepth = ResourceDescriptorHeap[g.heap5.w];
			RWTexture2D<float4> wpos = ResourceDescriptorHeap[g.heap6.x];
			RWTexture2D<uint> objid = ResourceDescriptorHeap[g.heap6.y];
			z = normalDepth[rp].w;
			wp = wpos[rp].xyz;
			uint oid = objid[rp];
			attached = z > 0 && oid == 0;		// the weapon model is the only hit without an entity
			obj = oid;
		}
		float2 mv = 0;
		if (!attached)
		{
			float3 was;
			if (z <= 0)
			{
				wp = g.cam_org.xyz + ray * PIC_FAR;		// the sky: a point far along the view ray
				was = wp;
			}
			else
				was = moved_back(wp, obj);
			float2 now, before;
			bool seen = project_uv(wp, g.cam_org.xyz, g.cam_forward, g.cam_right, g.cam_up.xyz, now)
				&& project_uv(was, g.prev_org.xyz, g.prev_forward, g.prev_right, g.prev_up.xyz, before);
			if (seen && all(before >= 0.0f) && all(before <= 1.0f))
				mv = (before - now) * float2(pw, ph);
			else if (g.pic2.w != 0)
				mv = seen ? (before - now) * float2(pw, ph) : 0;	// (NVIDIA's runtime: plain numbers, it finds what was not in view itself)
			else
				mv = asfloat(0x7fc00000u).xx;		// not in the previous view
		}
		outMotion[px] = mv;
	}
}
