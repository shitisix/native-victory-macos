//! The host's estimate of the indirect light the title traces rays for ([`Pass::Ambient`]).
//!
//! Without the result of its rays the title's resolve of the screen probes' diffuse light
//! (`CS_ScreenProbes_TemporalResolve_*`) leaves the sky's light outdoors, nothing indoors, and in
//! blocks of the picture what the probes' memory held: interiors and the shadowed side of a face
//! are black. Right after that program these kernels raise the light to an estimate made from the
//! frame, and bound what the program left by a multiple of it.
//!
//! The method and its constants are those of the Windows forks that show the reference picture,
//! ported to Metal from their D3D12 passes (all GPL-3.0-or-later, like this tree):
//! - beloooo (VIctory-Belobug-AMD, commits 06031237, 4f45ab88, cd9f78ce): that a stand-in can be
//!   written into that program's output, a constant there, and the shade in creases from depth;
//! - codec_d / avatarmanz (cool_fox, on VIctory-7900XTX, `crates/victory-gpu/src/ambient.rs`): the
//!   estimate from the frame (the light visible surfaces send out, `CS_CacheScreenSpaceRadiance`,
//!   averaged in 64x36 cells with a slow mean, spread as first-order directional values to 160x90
//!   points and taken between them by depth), the bound on the program's own output, and the
//!   bound on what the air scatters (`VICTORY_AMBIENT_AIR`);
//! - VIctory-7900XTX (`ambient.rs`): magenta probes of stale memory read as nothing.
//!
//! What it assumes: what is off screen sends out what is on it; no occlusion but the creases'.
//! The switches are read by victory-gpu (`native::ambient`) and arrive as [`AmbientSettings`].

use crate::metal::Metal;
use crate::resources::*;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::sync::OnceLock;
use victory_platform::shared::{Atom, Shared};
use std::ptr::NonNull;

/// Cells the radiance is averaged in, and points the estimate is spread to.
const CELLS: [usize; 2] = [64, 36];
const POINTS: [usize; 2] = [160, 90];
const CELL_COUNT: usize = CELLS[0] * CELLS[1];
/// The cells' buffer: radiance per cell, the slow mean, where each cell is, then the title's
/// ambient map's mean colour (alpha 1 once it has been read).
const CELL_BYTES: usize = (2 * CELL_COUNT + 2) * 16;
/// Three float4 a point (red, green, blue: directional part and mean).
const POINT_BYTES: usize = POINTS[0] * POINTS[1] * 3 * 16;

/// The camera the depth is read with (reversed, infinite: `z = near / depth`) and the slow mean's
/// step a frame and the bound on the program's own light, as the forks have them.
const NEAR: f32 = 0.1;
const TAN_Y: f32 = 0.45;
const FOLLOW: f32 = 0.04;
const MOST: f32 = 4.0;

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant uint GX = 64;
constant uint GY = 36;
constant uint NC = GX * GY;
constant uint PX = 160;
constant uint PY = 90;
constant float3 LUMA = float3(0.2126, 0.7152, 0.0722);

struct Knobs {
    float level; float fixed_level; float strength; float radius;
    float near_z; float tan_y; uint width; uint height;
    float follow; float most; float air; uint cube_hue; float reflect_most;
};
constant uint HUE = 2 * NC + 1;

// The title's ambient map's mean colour over its texels that hold light (a paraboloid map leaves
// its corners empty), followed slowly as the scene mean is.
kernel void ambient_cube(texture2d<float, access::read> cube [[texture(0)]],
                         device float4 *cells [[buffer(1)]], constant Knobs &k [[buffer(0)]],
                         uint i [[thread_index_in_threadgroup]]) {
    threadgroup float4 part[256];
    uint w = cube.get_width(), h = cube.get_height();
    float4 sum = 0.0f;
    for (uint t = i; t < w * h; t += 256) {
        float3 c = max(cube.read(uint2(t % w, t / w)).rgb, 0.0f);
        if (any(isnan(c)) || any(isinf(c)) || dot(c, LUMA) <= 0.0f) continue;
        sum += float4(c, 1.0f);
    }
    part[i] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (i < s) part[i] += part[i + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i == 0 && part[0].w > 0.0f) {
        float3 now = part[0].rgb / part[0].w;
        float4 was = cells[HUE];
        cells[HUE] = float4(was.a > 0.0f ? mix(was.rgb, now, k.follow) : now, 1.0f);
    }
}

// The estimate's light with the hue of the title's ambient map, its own luminance kept.
static inline float3 hued(float3 c, device const float4 *cells, constant Knobs &k) {
    float4 hue = cells[HUE];
    float l = dot(hue.rgb, LUMA);
    if (k.cube_hue == 0u || hue.a <= 0.0f || l <= 1e-6f) return c;
    return hue.rgb * (dot(c, LUMA) / l);
}

static inline float depth_of(depth2d<float, access::read> d, uint2 p) { return d.read(p); }
static inline float depth_of(texture2d<float, access::read> d, uint2 p) { return d.read(p).x; }

// The point seen at texel p, in metres from the eye (x right, y up, z away).
template <typename D>
static float3 eye_point(D d, int2 p, constant Knobs &k) {
    int2 c = clamp(p, int2(0), int2(int(k.width), int(k.height)) - 1);
    float z = min(k.near_z / max(depth_of(d, uint2(c)), 1e-7f), 1000.0f);
    float2 size = float2(k.width, k.height);
    float2 ndc = (float2(p) + 0.5f) / size * 2.0f - 1.0f;
    return float3(ndc.x * k.tan_y * (size.x / size.y) * z, -ndc.y * k.tan_y * z, z);
}

static inline float3 from_rgb9e5(uint v) {
    float scale = exp2(float(v >> 27) - 24.0f);
    return float3(float(v & 511u), float((v >> 9) & 511u), float((v >> 18) & 511u)) * scale;
}

static inline uint to_rgb9e5(float3 c) {
    c = clamp(c, 0.0f, 65408.0f);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-30f)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (floor(top * scale + 0.5f) > 511.0f && e < 31) { e += 1; scale *= 0.5f; }
    uint3 m = min(uint3(c * scale + 0.5f), uint3(511u));
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}

// One cell: the mean of 5x5 texels spread over it, without NaN or infinity, a bright texel
// counting for no more than a luminance of 20.
kernel void ambient_cells(texture2d<float, access::read> radiance [[texture(0)]],
                          device float4 *cells [[buffer(1)]],
                          uint2 id [[thread_position_in_grid]]) {
    if (id.x >= GX || id.y >= GY) return;
    float2 size = float2(radiance.get_width(), radiance.get_height());
    float3 sum = 0.0f;
    for (uint j = 0; j < 5; j++) {
        for (uint i = 0; i < 5; i++) {
            float2 at = (float2(id) + (float2(i, j) + 0.5f) / 5.0f) * size / float2(GX, GY);
            float3 c = max(radiance.read(uint2(min(at, size - 1.0f))).rgb, 0.0f);
            if (any(isnan(c)) || any(isinf(c))) c = 0.0f;
            sum += c / max(1.0f, dot(c, LUMA) / 20.0f);
        }
    }
    cells[id.y * GX + id.x] = float4(sum / 25.0f, 1.0f);
}

// The scene's mean, followed slowly (a dark corner is not black at once).
kernel void ambient_mean(device float4 *cells [[buffer(1)]], constant Knobs &k [[buffer(0)]],
                         uint id [[thread_position_in_grid]]) {
    if (id != 0) return;
    float3 sum = 0.0f;
    for (uint i = 0; i < NC; i++) sum += cells[i].rgb;
    float3 now = sum / float(NC);
    float4 was = cells[NC];
    cells[NC] = float4(was.a > 0.0f ? mix(was.rgb, now, k.follow) : now, 1.0f);
}

// Where each cell is, and how much of the view it stands for (its depth squared).
template <typename D>
static void place(D depth, device float4 *cells, constant Knobs &k, uint2 id) {
    if (id.x >= GX || id.y >= GY) return;
    float2 at = (float2(id) + 0.5f) * float2(k.width, k.height) / float2(GX, GY);
    float3 p = eye_point(depth, int2(at), k);
    cells[NC + 1 + id.y * GX + id.x] = float4(p, p.z * p.z);
}
kernel void ambient_place_d(depth2d<float, access::read> depth [[texture(1)]], device float4 *cells [[buffer(1)]],
                            constant Knobs &k [[buffer(0)]], uint2 id [[thread_position_in_grid]]) { place(depth, cells, k, id); }
kernel void ambient_place_c(texture2d<float, access::read> depth [[texture(1)]], device float4 *cells [[buffer(1)]],
                            constant Knobs &k [[buffer(0)]], uint2 id [[thread_position_in_grid]]) { place(depth, cells, k, id); }

// Each point: the cells' light weighted by the share of its surroundings they cover, as a mean
// and a first-order direction per colour.
template <typename D>
static void gather(D depth, device const float4 *cells, device float4 *points, constant Knobs &k, uint2 id) {
    if (id.x >= PX || id.y >= PY) return;
    float2 at = (float2(id) + 0.5f) * float2(k.width, k.height) / float2(PX, PY);
    float3 p = eye_point(depth, int2(at), k);
    float soft = 0.25f + 0.0025f * p.z * p.z;
    float total = 0.0f;
    float3 dir_sum = 0.0f, light = 0.0f, red = 0.0f, green = 0.0f, blue = 0.0f;
    for (uint i = 0; i < NC; i++) {
        float4 c = cells[NC + 1 + i];
        float3 l = cells[i].rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + soft);
        float3 dir = d * rsqrt(dd + 0.25f * soft);
        total += w;
        dir_sum += w * dir;
        light += w * l;
        red += w * l.r * dir;
        green += w * l.g * dir;
        blue += w * l.b * dir;
    }
    total = max(total, 1e-6f);
    light /= total;
    dir_sum /= total;
    uint o = (id.y * PX + id.x) * 3;
    points[o] = float4(red / total - light.r * dir_sum, light.r);
    points[o + 1] = float4(green / total - light.g * dir_sum, light.g);
    points[o + 2] = float4(blue / total - light.b * dir_sum, light.b);
}
kernel void ambient_gather_d(depth2d<float, access::read> depth [[texture(1)]], device const float4 *cells [[buffer(1)]],
                             device float4 *points [[buffer(2)]], constant Knobs &k [[buffer(0)]],
                             uint2 id [[thread_position_in_grid]]) { gather(depth, cells, points, k, id); }
kernel void ambient_gather_c(texture2d<float, access::read> depth [[texture(1)]], device const float4 *cells [[buffer(1)]],
                             device float4 *points [[buffer(2)]], constant Knobs &k [[buffer(0)]],
                             uint2 id [[thread_position_in_grid]]) { gather(depth, cells, points, k, id); }

// Each texel of the program's light: the estimate (or the constant), shaded in creases; what the
// program left counts up to `most` times the estimate (the sky's light outdoors, not stale
// blocks), and magenta texels of stale probe memory count for nothing.
template <typename D>
static void raise_light(D depth, texture2d<uint, access::read_write> light, device const float4 *cells,
                        device const float4 *points, constant Knobs &k, uint2 id) {
    if (id.x >= k.width || id.y >= k.height) return;
    int2 p = int2(id);
    float2 size = float2(k.width, k.height);
    float3 c = eye_point(depth, p, k);
    float3 l = eye_point(depth, p + int2(-1, 0), k), r = eye_point(depth, p + int2(1, 0), k);
    float3 u = eye_point(depth, p + int2(0, -1), k), b = eye_point(depth, p + int2(0, 1), k);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(b.z - c.z) ? c - u : b - c;
    float3 n = normalize(cross(dy, dx) + float3(0.0f, 0.0f, -1e-9f));
    if (dot(n, c) > 0.0f) n = -n;
    float open = 1.0f;
    float reach = min(k.radius * size.y / (2.0f * k.tan_y * c.z), 128.0f);
    float noise = fract(52.9829189f * fract(dot(float2(p), float2(0.06711056f, 0.00583715f))));
    if (k.strength > 0.0f && reach >= 1.5f && c.z < 400.0f) {
        float sum = 0.0f;
        const int N = 12;
        for (int i = 0; i < N; i++) {
            float a = float(i) * 2.399963f + noise * 6.2831853f;
            float2 o = float2(cos(a), sin(a)) * (sqrt((float(i) + 0.5f) / float(N)) * reach);
            float3 v = eye_point(depth, p + int2(round(o)), k) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004f * c.z - 0.005f;
            sum += max(over, 0.0f) * rsqrt(vv + 1e-6f) * saturate(1.0f - vv / (k.radius * k.radius));
        }
        open = saturate(1.0f - k.strength * 2.0f * sum / float(N));
    }
    if (k.fixed_level > 0.0f) {
        light.write(uint4(to_rgb9e5(float3(1.0f, 0.98f, 0.94f) * k.fixed_level * open), 0u, 0u, 0u), id);
        return;
    }
    float2 g = (float2(p) + 0.5f) / size * float2(PX, PY) - 0.5f + (noise - 0.5f) * 0.5f;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0.0f, sg = 0.0f, sb = 0.0f;
    float weights = 0.0f;
    for (int q = 0; q < 4; q++) {
        int2 at = clamp(g0 + int2(q & 1, q >> 1), int2(0), int2(PX, PY) - 1);
        float z = eye_point(depth, int2((float2(at) + 0.5f) * size / float2(PX, PY)), k).z;
        float2 bi = float2((q & 1) ? f.x : 1.0f - f.x, (q >> 1) ? f.y : 1.0f - f.y);
        float w = (bi.x * bi.y + 1e-3f) / (0.02f + abs(z - c.z) / c.z);
        uint o = (uint(at.y) * PX + uint(at.x)) * 3;
        sr += w * points[o];
        sg += w * points[o + 1];
        sb += w * points[o + 2];
        weights += w;
    }
    float3 mean = float3(sr.w, sg.w, sb.w) / weights;
    float3 found = mean + 1.2f * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / weights;
    found = clamp(found, 0.2f * mean, 2.5f * mean);
    found = hued(mix(found, cells[NC].rgb, 0.2f) * k.level * open, cells, k);
    float3 was = from_rgb9e5(light.read(id).x);
    if (was.g < 0.5f * min(was.r, was.b) && max(was.r, was.b) > 0.02f) was = 0.0f;
    float top = max(dot(found, LUMA) * k.most, 1e-6f);
    was *= min(1.0f, top / max(dot(was, LUMA), 1e-6f));
    light.write(uint4(to_rgb9e5(max(was, found)), 0u, 0u, 0u), id);
}
kernel void ambient_raise_d(depth2d<float, access::read> depth [[texture(1)]],
                            texture2d<uint, access::read_write> light [[texture(0)]],
                            device const float4 *cells [[buffer(1)]], device const float4 *points [[buffer(2)]],
                            constant Knobs &k [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
    raise_light(depth, light, cells, points, k, id);
}
kernel void ambient_raise_c(texture2d<float, access::read> depth [[texture(1)]],
                            texture2d<uint, access::read_write> light [[texture(0)]],
                            device const float4 *cells [[buffer(1)]], device const float4 *points [[buffer(2)]],
                            constant Knobs &k [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
    raise_light(depth, light, cells, points, k, id);
}

// What the air scatters, no more than `air` times the light around: of the room as the last
// seconds showed it near the eye, of the surface seen in that direction far away.
kernel void ambient_air(texture3d<float, access::read> before [[texture(1)]],
                        texture3d<float, access::write> air [[texture(0)]],
                        device const float4 *cells [[buffer(1)]], device const float4 *points [[buffer(2)]],
                        constant Knobs &k [[buffer(0)]], uint3 id [[thread_position_in_grid]]) {
    uint w = air.get_width(), h = air.get_height(), d = air.get_depth();
    if (id.x >= w || id.y >= h || id.z >= d) return;
    uint2 q = min(uint2((float2(id.xy) + 0.5f) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint o = (q.y * PX + q.x) * 3;
    float3 there = float3(points[o].w, points[o + 1].w, points[o + 2].w);
    float far_part = float(id.z) / float(d);
    float cap = k.air * mix(dot(cells[NC].rgb, LUMA), dot(there, LUMA), far_part);
    float4 c = before.read(id);
    float has = dot(c.rgb, LUMA);
    if (has > cap) c.rgb *= cap / has;
    air.write(c, id);
}

// The reflections' history (R9G9B9E5 in 32-bit integers): no brighter than `reflect_most` times
// the room's light, and a colour more than twice as strong in one channel as its grey pulled
// towards that grey (nothing lit by the scene does that; a miss's sky or stale history does).
kernel void ambient_reflect(texture2d<uint, access::read_write> kept [[texture(0)]],
                            device const float4 *cells [[buffer(1)]],
                            constant Knobs &k [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
    if (id.x >= kept.get_width() || id.y >= kept.get_height()) return;
    float3 c = from_rgb9e5(kept.read(id).x);
    float y = dot(c, LUMA);
    float peak = max(c.r, max(c.g, c.b));
    c = mix(c, float3(y), saturate((peak / max(y, 1e-6f) - 2.0f) * 0.5f));
    float cap = k.reflect_most * max(dot(cells[NC].rgb, LUMA), 0.05f);
    if (y > cap) c *= cap / y;
    kept.write(uint4(to_rgb9e5(c), 0u, 0u, 0u), id);
}
"#;

const KERNELS: [&str; 11] = [
    "ambient_cells",
    "ambient_mean",
    "ambient_place_d",
    "ambient_place_c",
    "ambient_gather_d",
    "ambient_gather_c",
    "ambient_raise_d",
    "ambient_raise_c",
    "ambient_air",
    "ambient_cube",
    "ambient_reflect",
];
const CELLS_K: usize = 0;
const MEAN_K: usize = 1;
const PLACE_K: usize = 2;
const GATHER_K: usize = 4;
const RAISE_K: usize = 6;
const AIR_K: usize = 8;
const CUBE_K: usize = 9;
const REFLECT_K: usize = 10;

type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;
type Tex = Retained<ProtocolObject<dyn MTLTexture>>;

/// The kernels' `Knobs`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Knobs {
    level: f32,
    fixed_level: f32,
    strength: f32,
    radius: f32,
    near: f32,
    tan_y: f32,
    width: u32,
    height: u32,
    follow: f32,
    most: f32,
    air: f32,
    cube_hue: u32,
    reflect_most: f32,
}

/// The estimate's kernels, buffers and state (one per `Metal`).
#[derive(Default)]
pub(crate) struct Ambient {
    kernels: OnceLock<Result<Vec<Pso>, String>>,
    /// The cells' and the points' buffers.
    buffers: OnceLock<Option<(Buf, Buf)>>,
    /// Whether a frame's radiance has been kept: the estimate has something to begin with.
    kept: victory_platform::shared::Flag,
    /// A copy of the air's volume to read while it is bounded, by size and format.
    scratch: Shared<Option<Tex>>,
    /// The same for the particles' light volume (another size: one copy each, no churn).
    scratch_alpha: Shared<Option<Tex>>,
    /// Passes encoded, by role (resolve, radiance, air, ambient map, alpha, reflect).
    encoded: Atom<[u64; 6]>,
}

impl Metal {
    fn ambient_kernels(&self) -> Result<&[Pso], String> {
        self.ambient
            .kernels
            .get_or_init(|| {
                let lib = self
                    .dev
                    .newLibraryWithSource_options_error(&objc2_foundation::NSString::from_str(SOURCE), None)
                    .map_err(|e| e.localizedDescription().to_string())?;
                KERNELS
                    .iter()
                    .map(|name| {
                        let f = lib
                            .newFunctionWithName(&objc2_foundation::NSString::from_str(name))
                            .ok_or_else(|| format!("no {name} function"))?;
                        self.dev
                            .newComputePipelineStateWithFunction_error(&f)
                            .map_err(|e| e.localizedDescription().to_string())
                    })
                    .collect()
            })
            .as_deref()
            .map_err(Clone::clone)
    }

    fn ambient_buffers(&self) -> Result<&(Buf, Buf), String> {
        self.ambient
            .buffers
            .get_or_init(|| {
                let make = |len: usize| {
                    let b = self.dev.newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)?;
                    // SAFETY: `len` fresh bytes of shared memory.
                    unsafe { std::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, len) };
                    Some(b)
                };
                Some((make(CELL_BYTES)?, make(POINT_BYTES)?))
            })
            .as_ref()
            .ok_or_else(|| "no buffers for the indirect light's estimate".to_string())
    }

    /// Ambient passes encoded so far: resolve, radiance, air, ambient map, alpha, reflect.
    pub fn ambient_encoded(&self) -> [u64; 6] {
        self.ambient.encoded.get()
    }

    /// Encodes `passes` in one command buffer of their own and waits for it (tests).
    #[doc(hidden)]
    pub fn ambient_run(&self, passes: &[AmbientPass<'_, Metal>]) -> Result<(), String> {
        let queue = self.dev.newCommandQueue().ok_or("no queue")?;
        let cb = queue.commandBuffer().ok_or("no command buffer")?;
        for p in passes {
            self.encode_ambient(&cb, p, None)?;
        }
        cb.commit();
        cb.waitUntilCompleted();
        match cb.error() {
            Some(e) => Err(e.localizedDescription().to_string()),
            None => Ok(()),
        }
    }

    /// Forgets the kept radiance and the slow mean (for tests: the next resolve waits for a
    /// radiance pass again).
    #[doc(hidden)]
    pub fn ambient_reset(&self) {
        self.ambient.kept.set(false);
        if let Some(Some((cells, _))) = self.ambient.buffers.get() {
            // SAFETY: shared memory of the buffer's length; no command buffer is running in tests.
            unsafe { std::ptr::write_bytes(cells.contents().as_ptr().cast::<u8>(), 0, CELL_BYTES) };
        }
    }

    /// [`Pass::Ambient`]: the kernels of its role into a compute encoder of their own, ordered
    /// after the program that wrote `image` (Metal tracks the textures; `order` orders the queue).
    pub(crate) fn encode_ambient(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        pass: &AmbientPass<'_, Metal>,
        order: Option<(&ProtocolObject<dyn MTLFence>, &victory_platform::shared::Flag)>,
    ) -> Result<(), String> {
        let s = pass.settings;
        if s.level <= 0.0 && s.constant <= 0.0 {
            return Ok(());
        }
        let fixed = s.constant > 0.0;
        match pass.role {
            AmbientRole::Resolve if !fixed && !self.ambient.kept.get() => return Ok(()),
            AmbientRole::Air if fixed || s.air <= 0.0 || !self.ambient.kept.get() => return Ok(()),
            AmbientRole::Alpha if fixed || s.alpha <= 0.0 || !self.ambient.kept.get() => return Ok(()),
            AmbientRole::Reflect if fixed || s.reflect <= 0.0 || !self.ambient.kept.get() => return Ok(()),
            AmbientRole::Radiance | AmbientRole::Cube if fixed => return Ok(()),
            _ => {}
        }
        let image = &pass.image.tex;
        let usage = image.usage();
        // Which variant reads the depth: a depth texture's, or a colour twin's.
        let depth_kind = match pass.depth {
            Some(d) => match d.tex.pixelFormat() {
                MTLPixelFormat::Depth32Float | MTLPixelFormat::Depth32Float_Stencil8 => Some(0usize),
                MTLPixelFormat::R32Float => Some(1),
                other => return Err(format!("the indirect light's estimate reads no {other:?} depth")),
            },
            None => None,
        };
        let check = match pass.role {
            AmbientRole::Resolve => {
                image.pixelFormat() == MTLPixelFormat::R32Uint
                    && usage.contains(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite)
                    && depth_kind.is_some()
            }
            AmbientRole::Radiance => usage.contains(MTLTextureUsage::ShaderRead) && image.textureType() == MTLTextureType::Type2D,
            AmbientRole::Air | AmbientRole::Alpha => {
                usage.contains(MTLTextureUsage::ShaderWrite) && image.textureType() == MTLTextureType::Type3D
            }
            AmbientRole::Reflect => {
                image.pixelFormat() == MTLPixelFormat::R32Uint
                    && image.textureType() == MTLTextureType::Type2D
                    && usage.contains(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite)
            }
            AmbientRole::Cube => usage.contains(MTLTextureUsage::ShaderRead) && image.textureType() == MTLTextureType::Type2D,
        };
        if !check {
            return Err(format!(
                "the indirect light's estimate after {:?}: a {:?} {:?} image it does not take",
                pass.role,
                image.pixelFormat(),
                image.textureType()
            ));
        }
        let kernels = self.ambient_kernels()?;
        let (cells, points) = self.ambient_buffers()?;
        let (width, height) = (image.width(), image.height());
        let knobs = Knobs {
            level: s.level,
            fixed_level: s.constant,
            strength: s.shade[0],
            radius: s.shade[1],
            near: NEAR,
            tan_y: TAN_Y,
            width: width as u32,
            height: height as u32,
            follow: FOLLOW,
            most: MOST,
            air: if pass.role == AmbientRole::Alpha { s.alpha } else { s.air },
            cube_hue: u32::from(s.cube_hue),
            reflect_most: s.reflect,
        };
        // The air is read from a copy while its volume is written.
        let scratch = if matches!(pass.role, AmbientRole::Air | AmbientRole::Alpha) {
            let mut kept = if pass.role == AmbientRole::Alpha { self.ambient.scratch_alpha.borrow_mut() } else { self.ambient.scratch.borrow_mut() };
            let fits = kept.as_ref().is_some_and(|t| {
                t.width() == width && t.height() == height && t.depth() == image.depth() && t.pixelFormat() == image.pixelFormat()
            });
            if !fits {
                let d = MTLTextureDescriptor::new();
                d.setTextureType(MTLTextureType::Type3D);
                d.setPixelFormat(image.pixelFormat());
                // SAFETY: plain sizes of an existing texture.
                unsafe {
                    d.setWidth(width);
                    d.setHeight(height);
                    d.setDepth(image.depth());
                }
                d.setStorageMode(MTLStorageMode::Private);
                d.setUsage(MTLTextureUsage::ShaderRead);
                *kept = Some(self.dev.newTextureWithDescriptor(&d).ok_or("no copy of the air's volume")?);
            }
            let copy = kept.clone().expect("made above");
            let blit = cb.blitCommandEncoder().ok_or("no blit encoder")?;
            if let Some((f, started)) = order
                && started.get()
            {
                blit.waitForFence(f);
            }
            // SAFETY: two live 3D textures of the same size and format.
            unsafe { blit.copyFromTexture_toTexture(image, &copy) };
            blit.endEncoding();
            Some(copy)
        } else {
            None
        };
        let e = cb.computeCommandEncoder().ok_or("no compute encoder")?;
        if let Some((f, started)) = order
            && started.get()
        {
            e.waitForFence(f);
        }
        // SAFETY: live textures and buffers bound for this encoder; the knobs are copied before
        // the call returns.
        unsafe {
            e.setBytes_length_atIndex(
                NonNull::new((&knobs as *const Knobs).cast_mut().cast()).unwrap(),
                std::mem::size_of::<Knobs>(),
                0,
            );
            e.setBuffer_offset_atIndex(Some(cells), 0, 1);
            e.setBuffer_offset_atIndex(Some(points), 0, 2);
            e.setTexture_atIndex(Some(image), 0);
            if let Some(d) = pass.depth {
                e.setTexture_atIndex(Some(&d.tex), 1);
            }
            if let Some(c) = &scratch {
                e.setTexture_atIndex(Some(c), 1);
            }
        }
        let run = |k: usize, grid: [usize; 3], group: [usize; 3]| {
            e.setComputePipelineState(&kernels[k]);
            e.dispatchThreads_threadsPerThreadgroup(
                MTLSize { width: grid[0], height: grid[1], depth: grid[2] },
                MTLSize { width: group[0], height: group[1], depth: group[2] },
            );
            e.memoryBarrierWithScope(MTLBarrierScope::Buffers | MTLBarrierScope::Textures);
        };
        let mut encoded = self.ambient.encoded.get();
        match pass.role {
            AmbientRole::Radiance => {
                run(CELLS_K, [CELLS[0], CELLS[1], 1], [8, 4, 1]);
                run(MEAN_K, [1, 1, 1], [1, 1, 1]);
                self.ambient.kept.set(true);
                encoded[1] += 1;
            }
            AmbientRole::Resolve => {
                let v = depth_kind.expect("checked");
                if !fixed {
                    run(PLACE_K + v, [CELLS[0], CELLS[1], 1], [8, 4, 1]);
                    run(GATHER_K + v, [POINTS[0], POINTS[1], 1], [8, 2, 1]);
                }
                run(RAISE_K + v, [width, height, 1], [8, 8, 1]);
                encoded[0] += 1;
            }
            AmbientRole::Air => {
                run(AIR_K, [width, height, image.depth()], [8, 8, 2]);
                encoded[2] += 1;
            }
            AmbientRole::Cube => {
                run(CUBE_K, [256, 1, 1], [256, 1, 1]);
                encoded[3] += 1;
            }
            AmbientRole::Alpha => {
                run(AIR_K, [width, height, image.depth()], [8, 8, 2]);
                encoded[4] += 1;
            }
            AmbientRole::Reflect => {
                run(REFLECT_K, [width, height, 1], [8, 8, 1]);
                encoded[5] += 1;
            }
        }
        self.ambient.encoded.set(encoded);
        if let Some((f, started)) = order {
            e.updateFence(f);
            started.set(true);
        }
        e.endEncoding();
        Ok(())
    }
}

/// R9G9B9E5 as the kernels pack it, for tests: the same rounding.
#[doc(hidden)]
pub fn rgb9e5(c: [f32; 3]) -> u32 {
    let c = c.map(|v| v.clamp(0.0, 65408.0));
    let top = c[0].max(c[1]).max(c[2]);
    let mut e = ((top.max(1e-30).log2().floor() as i32) + 16).clamp(0, 31);
    let mut scale = 2f32.powi(24 - e);
    if (top * scale + 0.5).floor() > 511.0 && e < 31 {
        e += 1;
        scale *= 0.5;
    }
    let m = c.map(|v| ((v * scale + 0.5) as u32).min(511));
    m[0] | m[1] << 9 | m[2] << 18 | (e as u32) << 27
}

/// The colour an R9G9B9E5 word holds.
#[doc(hidden)]
pub fn from_rgb9e5(v: u32) -> [f32; 3] {
    let scale = 2f32.powi((v >> 27) as i32 - 24);
    [v & 511, (v >> 9) & 511, (v >> 18) & 511].map(|m| m as f32 * scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb9e5_round_trips() {
        for c in [[0.0, 0.0, 0.0], [1.0, 0.5, 0.25], [0.003, 0.002, 0.001], [300.0, 2.0, 0.0], [0.8, 0.784, 0.752]] {
            let back = from_rgb9e5(rgb9e5(c));
            let top = c[0].max(c[1]).max(c[2]);
            for k in 0..3 {
                assert!((back[k] - c[k]).abs() <= top / 256.0 + 1e-9, "{c:?} -> {back:?}");
            }
        }
        assert_eq!(rgb9e5([1.0, 1.0, 1.0]), 256 | 256 << 9 | 256 << 18 | 16 << 27);
    }

    fn settings() -> AmbientSettings {
        AmbientSettings { level: 0.8, constant: 0.0, shade: [1.0, 0.6], air: 1.5, cube_hue: false, alpha: 4.0, reflect: 0.5 }
    }

    fn texel(m: &Metal, t: &crate::gfx::Texture, at: usize) -> [f32; 3] {
        let mut out = vec![0u8; 4 * 4 * 4];
        m.read_texture(t, 0, 0, &mut out, 16, 0);
        from_rgb9e5(u32::from_le_bytes(out[at * 4..at * 4 + 4].try_into().unwrap()))
    }

    /// The reflections' guard caps a reflection at `reflect` times the light around (here the
    /// floor of 0.05, no radiance kept yet) and leaves a dimmer one alone; off (0) it does nothing.
    #[test]
    fn the_reflection_guard_caps_bright_texels_only() {
        let Ok(m) = Metal::new() else { return };
        let mut d = TextureDesc::d2(Format::R32Uint, 4, 4);
        d.unordered_access = true;
        let t = m.create_texture(&d).unwrap();
        let mut words = vec![rgb9e5([0.002, 0.002, 0.002]); 16];
        words[0] = rgb9e5([1.0, 1.0, 1.0]);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        m.upload_texture(&t, 0, 0, &bytes, 16, 0);
        m.ambient.kept.set(true);
        let pass = |s| AmbientPass { role: AmbientRole::Reflect, image: &t, depth: None, settings: s };
        m.ambient_run(&[pass(AmbientSettings { reflect: 0.0, ..settings() })]).unwrap();
        assert!(texel(&m, &t, 0)[0] > 0.9, "off: untouched");
        assert_eq!(m.ambient_encoded()[5], 0);
        m.ambient_run(&[pass(settings())]).unwrap();
        let (bright, dim) = (texel(&m, &t, 0), texel(&m, &t, 1));
        for v in bright {
            assert!((v - 0.025).abs() < 0.002, "capped at 0.5 x 0.05: {bright:?}");
        }
        assert!((dim[0] - 0.002).abs() < 0.0001, "{dim:?}");
        assert_eq!(m.ambient_encoded()[5], 1);
    }

    /// The particles' volume is bounded like the air, by its own multiple, with a copy of its own.
    #[test]
    fn the_particles_volume_is_capped_by_the_alpha_multiple() {
        let Ok(m) = Metal::new() else { return };
        let mut d = TextureDesc::d2(Format::Rg11b10Float, 4, 4);
        d.dim = TexDim::D3;
        d.depth_or_layers = 4;
        d.unordered_access = true;
        let t = m.create_texture(&d).unwrap();
        m.ambient.kept.set(true);
        let pass = |s| AmbientPass { role: AmbientRole::Alpha, image: &t, depth: None, settings: s };
        m.ambient_run(&[pass(AmbientSettings { alpha: 0.0, ..settings() })]).unwrap();
        assert_eq!(m.ambient_encoded()[4], 0, "off: not encoded");
        m.ambient_run(&[pass(settings())]).unwrap();
        assert_eq!(m.ambient_encoded()[4], 1);
        assert_eq!(m.ambient_encoded()[2], 0, "the air's counter is its own");
    }
}
