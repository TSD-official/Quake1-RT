// RTQuake - frame generation (rt_fg): a picture of the 3D view between the
// previous frame and this one, shown before this frame so that the display gets
// two pictures for every frame that was rendered.
//
// Each of the two frames gives its picture (the 3D view as it is displayed,
// viewport sized) and its geometry (view depth and object id of every render
// pixel, written by mode 0 from the tracer's G-buffer or the rasterizer's
// z-buffer).  The camera of the generated frame lies between the two cameras;
// for every pixel of it the shader looks for the surface that is there:
//
//   * in this frame, by following the surface back in time: a point seen at p
//     now was somewhere else in the generated frame (the camera moved, and so
//     did the entity the point belongs to), and the p whose point lands on the
//     pixel is found by fixed point iteration;
//   * in the previous frame the same way, forward in time.
//
// A surface both searches find gets both frames' colors.  Where they find two
// different surfaces the nearer one is in front.  What only one frame shows
// (it was hidden in the other, or outside its view) comes from that frame
// alone.  The weapon model moves with the camera and is taken from this frame
// as it is.  The 2D layer is not part of the pictures: the composite puts it
// over the generated picture as over any other.

#include "rt_common.hlsli"

struct FgPass
{
	uint	mode;		// 0 the geometry of this frame, 1 the generated picture
	uint	source;		// mode 0: 0 = the tracer's G-buffer, 1 = the software rasterizer's z codes
	uint	pad0, pad1;
};
RT_PASS_CONSTANTS ConstantBuffer<FgPass> pc : register(b1);

static const float FG_FAR = 65536.0f;		// where the sky is: its motion is the camera's rotation
static const int FG_STEPS = 3;				// rounds of a search (two evaluations each)

struct Cam
{
	float3	org, f, r, u;
	float	tx, ty;			// tangents of half the horizontal and the vertical field of view
};

Cam cam_this()
{
	Cam c;
	c.org = g.cam_org.xyz; c.f = g.cam_forward.xyz; c.r = g.cam_right.xyz; c.u = g.cam_up.xyz;
	c.tx = g.cam_forward.w; c.ty = g.cam_right.w;
	return c;
}

Cam cam_prev()
{
	Cam c;
	c.org = g.prev_org.xyz; c.f = g.prev_forward.xyz; c.r = g.prev_right.xyz; c.u = g.prev_up.xyz;
	c.tx = g.prev_forward.w; c.ty = g.prev_right.w;
	return c;
}

Cam cam_between(Cam a, Cam b, float t)
{
	Cam c;
	c.org = lerp(a.org, b.org, t);
	c.f = normalize(lerp(a.f, b.f, t));
	float3 r = lerp(a.r, b.r, t);
	c.r = normalize(r - c.f * dot(c.f, r));
	float3 u = lerp(a.u, b.u, t);
	u -= c.f * dot(c.f, u);
	c.u = normalize(u - c.r * dot(c.r, u));
	c.tx = lerp(a.tx, b.tx, t);
	c.ty = lerp(a.ty, b.ty, t);
	return c;
}

// where a camera sees a world position: uv in the view (0..1, y down) and view depth
bool cam_project(Cam c, float3 w, out float2 uv, out float z)
{
	float3 v = w - c.org;
	z = dot(v, c.f);
	uv = 0;
	if (z <= 1e-3f)
		return false;
	uv = float2(dot(v, c.r) / (z * c.tx) * 0.5f + 0.5f, 0.5f - dot(v, c.u) / (z * c.ty) * 0.5f);
	return true;
}

// view ray through uv, forward component 1: world position = origin + ray * view depth
float3 cam_ray(Cam c, float2 uv)
{
	return c.f + c.r * ((uv.x * 2.0f - 1.0f) * c.tx) + c.u * ((1.0f - uv.y * 2.0f) * c.ty);
}

struct Geo
{
	float3	w;			// world position
	float	z;			// view depth
	uint	obj;		// object id: 1 the world, above that entity number + 1
	bool	sky;
	bool	attached;	// the weapon model: moves with the camera
};

Geo geo_at(Texture2D<float2> tex, Cam c, float2 uv)
{
	Geo o;
	int2 size = int2(g.res.xy);
	int2 p = clamp(int2(uv * float2(size)), int2(0, 0), size - 1);
	float2 d = tex.Load(int3(p, 0));
	o.obj = (uint)d.y;
	o.sky = d.x <= 0;
	o.attached = !o.sky && o.obj == 0;
	o.z = o.sky ? FG_FAR : d.x;
	o.w = c.org + cam_ray(c, uv) * o.z;
	return o;
}

// where a point that belongs to an object is in the other frame
float3 moved(float3 w, uint obj, bool toPrev)
{
	if (obj < 2 || obj >= g.fg2.z)
		return w;			// the world, or an object nothing is known about
	StructuredBuffer<GpuFgMotion> table = ResourceDescriptorHeap[g.fg2.y];
	GpuFgMotion m = table[obj];
	float4 p = float4(w, 1);
	if (toPrev)
		return float3(dot(m.ba0, p), dot(m.ba1, p), dot(m.ba2, p));
	return float3(dot(m.ab0, p), dot(m.ab1, p), dot(m.ab2, p));
}

struct Hit
{
	bool	ok;			// the surface found lands on the pixel
	bool	near;		// not quite, but close: better than nothing
	float2	uv;			// where the frame shows the surface
	float3	wother;		// where the surface point is in the other frame
	float	zmid;		// its view depth in the generated frame
	uint	obj;
	bool	sky;
};

// The surface a frame shows at uv: where the generated frame shows that surface (uvm,
// depth zm), what it is, and where its point is in the other frame.  False: the weapon
// is there (it hides what the world shows), or the point is behind the generated camera.
bool follow(Texture2D<float2> tex, Cam cframe, Cam cmid, float2 uv, float t, bool fromThis,
	out float2 uvm, out float zm, out Geo ge, out float3 wo)
{
	uvm = uv;
	zm = 0;
	wo = 0;
	ge = geo_at(tex, cframe, uv);
	if (ge.attached)
		return false;
	wo = moved(ge.w, ge.obj, fromThis);
	float3 wm = fromThis ? lerp(wo, ge.w, t) : lerp(ge.w, wo, t);
	return cam_project(cmid, wm, uvm, zm);
}

// Looks in one frame for the surface the generated frame shows at uvq.  fromThis:
// the frame is this one (its points are followed back in time) or the previous one.
//
// The place p is where follow(p) lands on uvq.  Stepping by what is missing (p += uvq -
// follow(p)) gets there only while the motion changes slowly across the picture; on a
// near wall that the camera runs along it changes by more than a pixel a pixel, and the
// steps overshoot further each time.  So every second step is a secant step: two
// evaluations tell how much of a step was lost, per axis, and the next one makes up
// for it.
Hit search(Texture2D<float2> tex, Cam cframe, Cam cmid, float2 uvq, float t, bool fromThis)
{
	Hit h;
	h.ok = false; h.near = false; h.uv = uvq; h.wother = 0; h.zmid = 0; h.obj = 0; h.sky = false;

	float2 size = float2(g.res2.xy);
	float2 p = uvq, uvm;
	float zm;
	Geo ge;
	float3 wo;
	for (int i = 0; i < FG_STEPS; i++)
	{
		if (!follow(tex, cframe, cmid, p, t, fromThis, uvm, zm, ge, wo))
			return h;
		float2 r0 = uvq - uvm;
		if (dot(r0 * size, r0 * size) < 0.25f * 0.25f)
			break;			// there
		float2 p1 = saturate(p + r0);
		if (!follow(tex, cframe, cmid, p1, t, fromThis, uvm, zm, ge, wo))
			return h;
		float2 r1 = uvq - uvm;
		float2 lost = r0 - r1;		// what the step from p to p1 changed about what is missing
		float2 k = float2(abs(lost.x) > 1e-7f ? r0.x / lost.x : 1.0f, abs(lost.y) > 1e-7f ? r0.y / lost.y : 1.0f);
		// (a negative k: the step led away from the place, which is behind p)
		p = saturate(p + sign(k) * clamp(abs(k), 0.25f, 8.0f) * r0);
	}
	if (!follow(tex, cframe, cmid, p, t, fromThis, uvm, zm, ge, wo))
		return h;
	// The surface found has to land on the pixel.  At an edge between a near and a far
	// surface the search jumps between the two, and neither is what is seen here.
	float2 err = (uvq - uvm) * size;
	float e2 = dot(err, err);
	if (e2 > 6.0f * 6.0f)
		return h;
	h.ok = e2 <= 1.5f * 1.5f;
	h.near = !h.ok;
	h.uv = p;
	h.wother = wo;
	h.zmid = zm;
	h.obj = ge.obj;
	h.sky = ge.sky;
	return h;
}

// whether a frame shows the surface point w of an object at the place it projects to
bool shown_in(Texture2D<float2> tex, Cam c, float3 w, uint obj, bool sky, out float2 uv)
{
	float z;
	if (!cam_project(c, w, uv, z))
		return false;
	if (any(uv < 0) || any(uv > 1))
		return false;
	Geo ge = geo_at(tex, c, uv);
	if (ge.attached)
		return false;
	if (sky || ge.sky)
		return sky && ge.sky;
	return ge.obj == obj && abs(ge.z - z) < 0.08f * z + 2.0f;
}

float3 picture_tap(Texture2D<float4> tex, float2 uv, float2 size)
{
	// (the sampler wraps: the taps stay inside the picture)
	return tex.SampleLevel(g_linearWrap, clamp(uv, 0.5f / size, 1.0f - 0.5f / size), 0).rgb;
}

// A picture at a place between its pixels, with a Catmull-Rom filter (nine bilinear
// taps).  Plain bilinear filtering blurs the fine detail of Quake's textures, and a
// soft generated frame between two sharp rendered ones shows as a flicker of that detail.
float3 picture(Texture2D<float4> tex, float2 uv)
{
	float2 size = float2(g.res2.xy);
	float2 pos = uv * size;
	float2 c1 = floor(pos - 0.5f) + 0.5f;		// center of the texel at or before the position
	float2 f = pos - c1;
	float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
	float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
	float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
	float2 w3 = f * f * (-0.5f + 0.5f * f);
	float2 w12 = w1 + w2;
	float2 t0 = (c1 - 1.0f) / size;
	float2 t12 = (c1 + w2 / w12) / size;		// the two middle texels in one bilinear tap
	float2 t3 = (c1 + 2.0f) / size;
	float3 r =
		picture_tap(tex, float2(t0.x, t0.y), size) * (w0.x * w0.y) +
		picture_tap(tex, float2(t12.x, t0.y), size) * (w12.x * w0.y) +
		picture_tap(tex, float2(t3.x, t0.y), size) * (w3.x * w0.y) +
		picture_tap(tex, float2(t0.x, t12.y), size) * (w0.x * w12.y) +
		picture_tap(tex, float2(t12.x, t12.y), size) * (w12.x * w12.y) +
		picture_tap(tex, float2(t3.x, t12.y), size) * (w3.x * w12.y) +
		picture_tap(tex, float2(t0.x, t3.y), size) * (w0.x * w3.y) +
		picture_tap(tex, float2(t12.x, t3.y), size) * (w12.x * w3.y) +
		picture_tap(tex, float2(t3.x, t3.y), size) * (w3.x * w3.y);
	return saturate(r);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	uint2 px = id.xy;

	if (pc.mode == 0)
	{
		// --- the geometry of this frame, render sized: view depth (0 = sky) and object id ---
		if (px.x >= g.res.x || px.y >= g.res.y)
			return;
		RWTexture2D<float2> outGeo = ResourceDescriptorHeap[g.fg.x];
		float z;
		uint obj;
		if (pc.source == 0)
		{
			RWTexture2D<float4> normalDepth = ResourceDescriptorHeap[g.heap5.w];
			RWTexture2D<uint> objid = ResourceDescriptorHeap[g.heap6.y];
			z = normalDepth[px].w;
			uint oid = objid[px];
			// 0 with a depth is the weapon model; ids the motion table has no room for
			// (static and temporary entities) are the world's
			obj = oid == 0 ? 0u : (oid < GFG_MAX_OBJECTS ? oid : 1u);
		}
		else
		{
			// z code of RT_RasterView: bit 15 = weapon model, low bits = 1/z * 0x8000 (0 = sky)
			Texture2D<uint> rdepth = ResourceDescriptorHeap[g.heap10.y];
			uint code = rdepth.Load(int3(px, 0));
			uint zi = code & 0x7fffu;
			bool weapon = (code & 0x8000u) != 0;
			z = zi > 0 ? 32768.0f / (float)zi : 0;
			if (weapon)
				z *= 3.0f;		// the rasterizer draws the weapon with 1/z scaled by 3
			obj = weapon ? 0u : 1u;
		}
		if (z <= 0)
		{
			z = 0;
			obj = 0;
		}
		outGeo[px] = float2(z, (float)obj);
		return;
	}

	// --- the generated picture, viewport sized ---
	if (px.x >= g.res2.x || px.y >= g.res2.y)
		return;
	Texture2D<float2> geoB = ResourceDescriptorHeap[g.fg.x];
	Texture2D<float2> geoA = ResourceDescriptorHeap[g.fg.y];
	Texture2D<float4> picB = ResourceDescriptorHeap[g.fg.z];
	Texture2D<float4> picA = ResourceDescriptorHeap[g.fg.w];
	RWTexture2D<float4> outPic = ResourceDescriptorHeap[g.fg2.x];

	float2 uvq = (float2(px) + 0.5f) / float2(g.res2.xy);
	float t = g.fg3.x;
	Cam cA = cam_prev(), cB = cam_this();
	Cam cM = cam_between(cA, cB, t);

	float3 c;
	uint how;		// debug view: where the pixel came from
	if (geo_at(geoB, cB, uvq).attached)
	{
		c = picture(picB, uvq);
		how = 0;
	}
	else
	{
		Hit hb = search(geoB, cB, cM, uvq, t, true);
		Hit ha = search(geoA, cA, cM, uvq, t, false);
		float3 cb = 0, ca = 0;
		float2 uvo;
		if (hb.ok)
		{
			cb = picture(picB, hb.uv);
			if (shown_in(geoA, cA, hb.wother, hb.obj, hb.sky, uvo))
				cb = lerp(picture(picA, uvo), cb, t);
		}
		if (ha.ok)
		{
			ca = picture(picA, ha.uv);
			if (shown_in(geoB, cB, ha.wother, ha.obj, ha.sky, uvo))
				ca = lerp(ca, picture(picB, uvo), t);
		}
		if (hb.ok && ha.ok)
		{
			if (abs(hb.zmid - ha.zmid) < 0.08f * min(hb.zmid, ha.zmid) + 2.0f)
				c = 0.5f * (ca + cb);
			else
				c = hb.zmid < ha.zmid ? cb : ca;
			how = 1;
		}
		else if (hb.ok)
		{
			c = cb;
			how = 2;
		}
		else if (ha.ok)
		{
			c = ca;
			how = 3;
		}
		else if (hb.near || ha.near)
		{
			// neither search got to the pixel, but one came close (the rim of an object
			// in front of something far): what it found, a little out of place
			if (hb.near && (!ha.near || hb.zmid <= ha.zmid))
				c = picture(picB, hb.uv);
			else
				c = picture(picA, ha.uv);
			how = 4;
		}
		else
		{
			// neither frame shows what belongs here: the two pictures as they are
			c = lerp(picture(picA, uvq), picture(picB, uvq), t);
			how = 5;
		}
	}
	if (g.fg2.w == 1)
	{
		// found in both frames: as it is; only in this one: green; only in the previous
		// one: blue; a near miss: yellow; in neither: red
		if (how == 2) c = lerp(c, float3(0, 1, 0), 0.5f);
		else if (how == 3) c = lerp(c, float3(0, 0, 1), 0.5f);
		else if (how == 4) c = lerp(c, float3(1, 1, 0), 0.6f);
		else if (how == 5) c = lerp(c, float3(1, 0, 0), 0.6f);
	}
	outPic[px] = float4(saturate(c), 1);
}
