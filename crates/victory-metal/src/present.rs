//! Present: the title's back buffer into the next drawable of a `CAMetalLayer` the app owns.
//!
//! The app creates the layer (a window's view layer, or [`Metal::create_layer`] for one that is
//! shown by something else, or by nothing, in tests) and hands it over by its address
//! ([`Metal::create_surface`]); the backend draws the title's texture over the drawable with a
//! full-screen triangle, so that any size and channel order (the title's RGBA, the layer's BGRA) works,
//! and presents it after the work already submitted to the queue.

use crate::metal::{Metal, Queue};
use crate::gfx::Texture;
use crate::resources::{HudText, LoadingFrame, PresentBackend};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::msg_send;
use objc2_foundation::NSSize as CGSize;
use objc2_foundation::NSString;
use objc2_metal::*;
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

/// Draws a texture over the whole target. Compiled by Metal's own compiler at run time (this is
/// the one shader of the backend that is not converted DXIL).
const SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Out { float4 position [[position]]; float2 uv; };
vertex Out present_vertex(uint i [[vertex_id]]) {
    float2 p = float2((i << 1) & 2, i & 2);
    Out o;
    o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = float2(p.x, 1.0 - p.y);
    return o;
}
fragment float4 present_fragment(Out in [[stage_in]], texture2d<float> source [[texture(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    return source.sample(s, in.uv);
}
// The loading picture: a quad (its corners in clip space, in bytes) sampled with linear filtering.
vertex Out image_vertex(uint v [[vertex_id]], constant float4& box [[buffer(0)]]) {
    uint k = (v < 3) ? v : (v == 3 ? 2 : (v == 4 ? 1 : 3));
    Out o;
    o.position = float4((k & 1) ? box.z : box.x, (k & 2) ? box.w : box.y, 0.0, 1.0);
    o.uv = float2((k & 1) ? 1.0 : 0.0, (k & 2) ? 1.0 : 0.0);
    return o;
}
fragment float4 image_fragment(Out in [[stage_in]], texture2d<float> source [[texture(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    return float4(source.sample(s, in.uv).rgb, 1.0);
}
// The overlays (`overlay`): one instance a rectangle, its corners in clip space, blended over.
struct Rect { float4 box; float4 colour; };
struct RectOut { float4 position [[position]]; float4 colour; };
constant uint CORNERS[6] = { 0, 1, 2, 2, 1, 3 };
vertex RectOut overlay_vertex(uint v [[vertex_id]], uint i [[instance_id]], const device Rect* rects [[buffer(0)]]) {
    Rect r = rects[i];
    uint k = CORNERS[v];
    RectOut o;
    o.position = float4((k & 1) ? r.box.z : r.box.x, (k & 2) ? r.box.w : r.box.y, 0.0, 1.0);
    o.colour = r.colour;
    return o;
}
fragment float4 overlay_fragment(RectOut in [[stage_in]]) {
    return in.colour;
}
"#;

type Pipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;

// CAMetalLayer supports drawable acquisition on a background rendering thread. Only the
// worker calls nextDrawable; ownership of each retained drawable crosses the channel once.
struct AcquisitionLayer(Retained<CAMetalLayer>);
// SAFETY: the retained layer is used only for thread-safe drawable acquisition on the worker.
unsafe impl Send for AcquisitionLayer {}
struct Drawable(Retained<ProtocolObject<dyn CAMetalDrawable>>);
// SAFETY: Metal drawables may cross rendering threads; the channel transfers ownership.
unsafe impl Send for Drawable {}

impl AcquisitionLayer {
    fn next(&self) -> Option<Drawable> {
        let _w = victory_platform::frame::Span::wait(victory_platform::frame::Col::Drawable, 0);
        self.0.nextDrawable().map(Drawable)
    }
}

/// A `CAMetalLayer` presented to.
pub struct Surface {
    acquisition: std::sync::mpsc::Sender<()>,
    drawables: std::sync::mpsc::Receiver<Option<Drawable>>,
    acquiring: std::cell::Cell<bool>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// The copy pipeline for each drawable format seen.
    pipelines: RefCell<HashMap<usize, Pipeline>>,
    /// The texture of the last drawable presented, readable when the layer is not frame-buffer
    /// only (the tests read their pixels from it).
    last: RefCell<Option<Retained<ProtocolObject<dyn MTLTexture>>>>,
    /// Frames presented.
    frames: std::cell::Cell<u64>,
    /// `VICTORY_COUNT_GREEN` state: pixel probes of frames the GPU has not finished, and pacing.
    green: RefCell<GreenCount>,
    /// The loading indicator drawn over the next frames, if any (`PresentBackend::set_loading`).
    loading: std::cell::Cell<Option<LoadingFrame>>,
    /// The statistics overlay (`PresentBackend::set_hud`).
    hud: RefCell<Hud>,
    /// The loading picture's texture: not looked for until a frame shows the indicator, then
    /// kept (`Some(None)`: none to draw).
    loading_image: RefCell<Option<Option<LoadingImage>>>,
}

/// The loading picture on the GPU, and its size.
struct LoadingImage {
    tex: Retained<ProtocolObject<dyn MTLTexture>>,
    width: usize,
    height: usize,
}

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

/// The statistics overlay's text, and its rectangles laid out for one drawable size, kept until
/// the text or the size changes (a new text comes once a second; frames in between draw the same
/// buffer).
#[derive(Default)]
struct Hud {
    text: Option<Arc<HudText>>,
    /// (version, width, height) laid out, the buffer and its rectangles.
    drawn: Option<((u64, usize, usize), Buffer, usize)>,
}

/// `VICTORY_COUNT_GREEN=1`: each presented frame has nine pixels (a 3 by 3 grid at a quarter, a
/// half and three quarters of its size) copied out after it is drawn, and is counted green when
/// most are pure green (what a YCbCr-to-RGB pass makes of zero planes: a movie frame sampled
/// blank). Once a second stderr gets a `present pacing` line: presents, the longest gap between
/// two, and the green frames in that second and so far. Costs one small blit per frame.
fn counting_green() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COUNT_GREEN").is_some())
}

type Probe = (Retained<ProtocolObject<dyn MTLCommandBuffer>>, Retained<ProtocolObject<dyn MTLBuffer>>, bool);

#[derive(Default)]
struct GreenCount {
    probes: std::collections::VecDeque<Probe>,
    start: Option<std::time::Instant>,
    second: u64,
    last: Option<std::time::Instant>,
    presents: u32,
    longest: std::time::Duration,
    green: u32,
    partly: u32,
    total: u64,
}

/// Whether nine probed pixels (`r, g, b, a` or `b, g, r, a`) are a green frame (five or more pure
/// green), and how many of them are.
pub(crate) fn green_pixels(px: &[u8], bgra: bool) -> (bool, usize) {
    let n = px
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| {
            let (r, g, b) = if bgra { (p[2], p[1], p[0]) } else { (p[0], p[1], p[2]) };
            g >= 64 && r < 32 && b < 32
        })
        .count();
    (n >= 5, n)
}

impl GreenCount {
    /// A frame was presented: pacing, and the probes the GPU finished.
    fn presented(&mut self) {
        let now = std::time::Instant::now();
        let start = *self.start.get_or_insert(now);
        if let Some(last) = self.last.replace(now) {
            self.longest = self.longest.max(now - last);
        }
        self.presents += 1;
        while let Some((cb, _, _)) = self.probes.front() {
            let status = cb.status();
            if status != MTLCommandBufferStatus::Completed && status != MTLCommandBufferStatus::Error {
                break;
            }
            let Some((_, buf, bgra)) = self.probes.pop_front() else { break };
            if status == MTLCommandBufferStatus::Completed {
                // SAFETY: the buffer holds the 36 bytes the finished blit wrote.
                let px = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(), 36) };
                match green_pixels(px, bgra) {
                    (true, _) => self.green += 1,
                    (false, n) if n > 0 => self.partly += 1,
                    _ => {}
                }
            }
        }
        let second = (now - start).as_secs();
        if second != self.second {
            self.total += u64::from(self.green);
            eprintln!(
                "present pacing t={} presents={} longest_ms={:.1} green={} partly_green={} green_total={}",
                self.second, self.presents, self.longest.as_secs_f64() * 1e3, self.green, self.partly, self.total
            );
            *self = GreenCount { probes: std::mem::take(&mut self.probes), start: self.start, second, last: self.last, total: self.total, ..Default::default() };
        }
    }
}

impl Surface {
    pub fn frames(&self) -> u64 {
        self.frames.get()
    }

    /// The pixels of the last presented drawable (width, height, BGRA rows), read back from its
    /// texture: complete once the GPU has drawn the frame (a fence signalled after the present).
    pub fn read_last(&self) -> Option<(usize, usize, Vec<u8>)> {
        let t = self.last.borrow().clone()?;
        let (w, h) = (t.width(), t.height());
        let mut out = vec![0u8; w * h * 4];
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: w,
                height: h,
                depth: 1,
            },
        };
        // SAFETY: `out` holds `h` rows of `w * 4` bytes, the region's size.
        unsafe {
            t.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                std::ptr::NonNull::new(out.as_mut_ptr().cast())?,
                w * 4,
                region,
                0,
            )
        };
        Some((w, h, out))
    }

    /// The last presented drawable's texture, with its size.
    pub fn last_texture(&self) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
        self.last.borrow().clone()
    }
}

/// A layer made by [`Metal::create_layer`]: its address is what [`Metal::create_surface`] takes,
/// and what an app puts into a view (`NSView.layer`).
pub struct Layer(pub Retained<CAMetalLayer>);

impl Layer {
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        Retained::as_ptr(&self.0).cast_mut().cast()
    }
}

impl Metal {
    /// A layer drawing to this device: `width` by `height` drawables in BGRA, readable (not
    /// frame-buffer only), vsync off.
    pub fn create_layer(&self, width: usize, height: usize) -> Layer {
        let layer = CAMetalLayer::new();
        layer.setDevice(Some(&self.dev));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        layer.setFramebufferOnly(false);
        layer.setDrawableSize(CGSize {
            width: width as f64,
            height: height as f64,
        });
        // SAFETY: a plain BOOL property of CAMetalLayer.
        let _: () = unsafe { msg_send![&*layer, setDisplaySyncEnabled: false] };
        Layer(layer)
    }
}

/// What a present pipeline draws.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// The title's image.
    Title,
    /// The overlays' rectangles.
    Rects,
    /// The loading picture.
    Picture,
}

/// The pipeline that draws into drawables of `format`: the title's image, the overlays'
/// rectangles or the loading picture.
fn pipeline(
    m: &Metal,
    surface: &Surface,
    format: MTLPixelFormat,
    kind: Kind,
) -> Result<Pipeline, String> {
    let overlay = kind == Kind::Rects;
    let key = format.0 << 2 | kind as usize;
    if let Some(p) = surface.pipelines.borrow().get(&key) {
        return Ok(p.clone());
    }
    let d = MTLRenderPipelineDescriptor::new();
    let name = |s: &str| NSString::from_str(s);
    let (vertex, fragment) = match kind {
        Kind::Rects => ("overlay_vertex", "overlay_fragment"),
        Kind::Picture => ("image_vertex", "image_fragment"),
        Kind::Title => ("present_vertex", "present_fragment"),
    };
    d.setVertexFunction(surface.library.newFunctionWithName(&name(vertex)).as_deref());
    d.setFragmentFunction(surface.library.newFunctionWithName(&name(fragment)).as_deref());
    // SAFETY: colour attachment 0 always exists.
    let a = unsafe { d.colorAttachments().objectAtIndexedSubscript(0) };
    a.setPixelFormat(format);
    if overlay {
        // Source over: the statistics overlay's backing is translucent; opaque rectangles (all of
        // the loading indicator's) replace what is under them as before.
        a.setBlendingEnabled(true);
        a.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
        a.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        a.setSourceAlphaBlendFactor(MTLBlendFactor::One);
        a.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    }
    let p = m
        .dev
        .newRenderPipelineStateWithDescriptor_error(&d)
        .map_err(|e| e.localizedDescription().to_string())?;
    surface.pipelines.borrow_mut().insert(key, p.clone());
    Ok(p)
}

impl PresentBackend for Metal {
    type Surface = Surface;

    fn create_surface(&self, layer: *mut std::ffi::c_void) -> Result<Surface, String> {
        // SAFETY: the caller passes a live CAMetalLayer (retained here).
        let layer = unsafe { Retained::retain(layer.cast::<CAMetalLayer>()) }
            .ok_or("a null CAMetalLayer")?;
        if layer.device().is_none() {
            layer.setDevice(Some(&self.dev));
        }
        // Drawn into, so the layer cannot be frame-buffer only for reading back; presenting
        // works either way.
        let library = self
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(SHADER), None)
            .map_err(|e| e.localizedDescription().to_string())?;
        let (acquisition, requests) = std::sync::mpsc::channel();
        let (results, drawables) = std::sync::mpsc::sync_channel(1);
        let layer = AcquisitionLayer(layer);
        std::thread::Builder::new().name("victory drawables".into()).spawn(move || {
            while requests.recv().is_ok() {
                let drawable = objc2::rc::autoreleasepool(|_| layer.next());
                if results.send(drawable).is_err() {
                    break;
                }
            }
        }).map_err(|e| e.to_string())?;
        Ok(Surface {
            acquisition,
            drawables,
            acquiring: std::cell::Cell::new(false),
            library,
            pipelines: RefCell::default(),
            last: RefCell::default(),
            frames: Default::default(),
            green: Default::default(),
            loading: Default::default(),
            hud: Default::default(),
            loading_image: Default::default(),
        })
    }

    fn set_loading(&self, surface: &Surface, frame: Option<LoadingFrame>) {
        surface.loading.set(frame);
    }

    fn set_hud(&self, surface: &Surface, hud: Option<Arc<HudText>>) {
        surface.hud.borrow_mut().text = hud;
    }

    fn present(
        &self,
        queue: &Queue,
        surface: &Surface,
        source: &Texture,
    ) -> Result<(), String> {
        // Standalone backend callers may block, but an unavailable drawable must not keep
        // them here forever. The title pump uses try_present instead and never sleeps.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            if self.try_present(queue, surface, source)? {
                return Ok(());
            }
            if std::time::Instant::now() >= deadline {
                return Err("timed out waiting for a drawable".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn try_present(&self, queue: &Queue, surface: &Surface, source: &Texture) -> Result<bool, String> {
        if !surface.acquiring.replace(true) {
            surface.acquisition.send(()).map_err(|_| "drawable worker stopped")?;
        }
        let drawable = match surface.drawables.try_recv() {
            Ok(drawable) => {
                surface.acquiring.set(false);
                drawable.ok_or("no drawable")?.0
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => return Ok(false),
            Err(_) => return Err("drawable worker stopped".into()),
        };
        objc2::rc::autoreleasepool(|_| {
            let target = drawable.texture();
            // An sRGB source is shown as the bytes it holds when the layer is not sRGB (the title's
            // swap chain holds display values).
            let src = source.view_without_srgb(self);
            let pass = MTLRenderPassDescriptor::new();
            // SAFETY: colour attachment 0 always exists.
            let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            a.setTexture(Some(&target));
            a.setLoadAction(MTLLoadAction::DontCare);
            a.setStoreAction(MTLStoreAction::Store);
            let cb = queue.0.commandBuffer().ok_or("no command buffer")?;
            let e = cb
                .renderCommandEncoderWithDescriptor(&pass)
                .ok_or("no render encoder")?;
            let state = pipeline(self, surface, target.pixelFormat(), Kind::Title)?;
            e.setRenderPipelineState(&state);
            // SAFETY: slot 0 of the fragment stage takes the source texture.
            unsafe { e.setFragmentTexture_atIndex(Some(&src), 0) };
            // SAFETY: three vertices, no buffers.
            unsafe {
                e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3)
            };
            if let Some(frame) = surface.loading.get() {
                draw_loading(self, surface, &e, &target, &frame)?;
            }
            if surface.hud.borrow().text.is_some() {
                draw_hud(self, surface, &e, &target)?;
            }
            crate::stats::presented((src.width(), src.height()), (target.width(), target.height()));
            e.endEncoding();
            let probe = if counting_green() { probe_pixels(self, &cb, &src) } else { None };
            cb.presentDrawable(ProtocolObject::from_ref(&*drawable));
            cb.commit();
            if counting_green() {
                let mut g = surface.green.borrow_mut();
                if let Some((buf, bgra)) = probe {
                    g.probes.push_back((cb.clone(), buf, bgra));
                }
                g.presented();
            }
            *surface.last.borrow_mut() = Some(target);
            surface.frames.set(surface.frames.get() + 1);
            Ok(true)
        })
    }
}

/// The loading indicator's rectangles over the drawable `target`, after the title's image in
/// the same pass (`overlay`). Out of line: the present runs in `PresentX`'s call chain, whose
/// stack frame must stay small.
#[inline(never)]
fn draw_loading(
    m: &Metal,
    surface: &Surface,
    e: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    target: &ProtocolObject<dyn MTLTexture>,
    frame: &LoadingFrame,
) -> Result<(), String> {
    let (w, h) = (target.width() as f32, target.height() as f32);
    ensure_loading_image(m, surface, None);
    let image = surface.loading_image.borrow();
    let Some(Some(image)) = image.as_ref() else {
        let Some(buf) = rect_buffer(m, w, h, &crate::overlay::layout(w, h, frame))? else { return Ok(()) };
        return draw_rects(m, surface, e, target, &buf.0, buf.1);
    };
    // The picture over black, fitted and centred; the bar and the text near the bottom over it.
    let black = crate::overlay::Rect { x0: 0.0, y0: 0.0, x1: w, y1: h, colour: [0.0, 0.0, 0.0, 1.0] };
    if let Some(buf) = rect_buffer(m, w, h, &[black])? {
        draw_rects(m, surface, e, target, &buf.0, buf.1)?;
    }
    let (x0, y0, x1, y1) = crate::loading_image::fit(w, h, image.width as f32, image.height as f32);
    let corners = [x0 / w * 2.0 - 1.0, 1.0 - y0 / h * 2.0, x1 / w * 2.0 - 1.0, 1.0 - y1 / h * 2.0];
    let state = pipeline(m, surface, target.pixelFormat(), Kind::Picture)?;
    e.setRenderPipelineState(&state);
    // SAFETY: setVertexBytes copies the 16 bytes (a float4) before returning; slot 0 of the
    // fragment stage takes the picture; six vertices, no other buffers.
    unsafe {
        e.setVertexBytes_length_atIndex(std::ptr::NonNull::from(&corners).cast(), 16, 0);
        e.setFragmentTexture_atIndex(Some(&image.tex), 0);
        e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 6);
    }
    let rects = crate::overlay::layout_at(w, h, frame, crate::overlay::OVER_IMAGE);
    let Some(buf) = rect_buffer(m, w, h, &rects)? else { return Ok(()) };
    draw_rects(m, surface, e, target, &buf.0, buf.1)
}

/// Makes the loading picture's texture, once per surface: from `path`, or from
/// `loading_image::path()` (`VICTORY_LOADING_IMAGE`) when `None`. Nothing is read before the
/// first frame that shows the indicator, so the off path never gets here.
fn ensure_loading_image(m: &Metal, surface: &Surface, path: Option<&std::path::Path>) {
    if surface.loading_image.borrow().is_some() {
        return;
    }
    let image = path
        .map(std::path::Path::to_path_buf)
        .or_else(crate::loading_image::path)
        .and_then(|p| crate::loading_image::load(&p))
        .and_then(|d| {
            let td = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    MTLPixelFormat::RGBA8Unorm,
                    d.width,
                    d.height,
                    false,
                )
            };
            td.setUsage(MTLTextureUsage::ShaderRead);
            let tex = m.dev.newTextureWithDescriptor(&td)?;
            let region = MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize { width: d.width, height: d.height, depth: 1 },
            };
            // SAFETY: `rgba` is `width * 4 * height` bytes, the region at that pitch.
            unsafe {
                tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                    region,
                    0,
                    std::ptr::NonNull::new(d.rgba.as_ptr().cast_mut().cast())?,
                    d.width * 4,
                )
            };
            Some(LoadingImage { tex, width: d.width, height: d.height })
        });
    *surface.loading_image.borrow_mut() = Some(image);
}

/// Overlay rectangles in drawable pixels of a `w` by `h` drawable, in clip space in a new shared
/// buffer, with their number; `None` for none.
fn rect_buffer(m: &Metal, w: f32, h: f32, rects: &[crate::overlay::Rect]) -> Result<Option<(Buffer, usize)>, String> {
    let rects: Vec<[f32; 8]> = rects
        .iter()
        .map(|r| {
            let (x0, x1) = (r.x0 / w * 2.0 - 1.0, r.x1 / w * 2.0 - 1.0);
            let (y0, y1) = (1.0 - r.y0 / h * 2.0, 1.0 - r.y1 / h * 2.0);
            let [cr, cg, cb, ca] = r.colour;
            [x0, y0, x1, y1, cr, cg, cb, ca]
        })
        .collect();
    if rects.is_empty() {
        return Ok(None);
    }
    let bytes = std::mem::size_of_val(rects.as_slice());
    let buf = m
        .dev
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        .ok_or("no buffer for an overlay")?;
    // SAFETY: the new shared buffer holds `bytes` bytes, the size of `rects`.
    unsafe { std::ptr::copy_nonoverlapping(rects.as_ptr().cast::<u8>(), buf.contents().as_ptr().cast::<u8>(), bytes) };
    Ok(Some((buf, rects.len())))
}

/// `count` rectangles of `buf` over the drawable, blended.
fn draw_rects(
    m: &Metal,
    surface: &Surface,
    e: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    target: &ProtocolObject<dyn MTLTexture>,
    buf: &ProtocolObject<dyn MTLBuffer>,
    count: usize,
) -> Result<(), String> {
    let state = pipeline(m, surface, target.pixelFormat(), Kind::Rects)?;
    e.setRenderPipelineState(&state);
    // SAFETY: slot 0 of the vertex stage takes the rectangles, 32 bytes each; six vertices an
    // instance, one instance a rectangle.
    unsafe {
        e.setVertexBuffer_offset_atIndex(Some(buf), 0, 0);
        e.drawPrimitives_vertexStart_vertexCount_instanceCount(MTLPrimitiveType::Triangle, 0, 6, count);
    }
    Ok(())
}

/// The statistics overlay over the drawable `target`: its rectangles are laid out once per text
/// and drawable size, then the same buffer is drawn each frame. Out of line, as `draw_loading`.
#[inline(never)]
fn draw_hud(
    m: &Metal,
    surface: &Surface,
    e: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    target: &ProtocolObject<dyn MTLTexture>,
) -> Result<(), String> {
    let mut hud = surface.hud.borrow_mut();
    let Some(text) = hud.text.clone() else { return Ok(()) };
    let key = (text.version, target.width(), target.height());
    if hud.drawn.as_ref().is_none_or(|d| d.0 != key) {
        let (w, h) = (key.1 as f32, key.2 as f32);
        hud.drawn = rect_buffer(m, w, h, &crate::overlay::hud(w, h, &text.lines))?.map(|(b, n)| (key, b, n));
    }
    let Some((_, buf, count)) = &hud.drawn else { return Ok(()) };
    draw_rects(m, surface, e, target, buf, *count)
}

/// Copies the nine probe pixels of `src` (8-bit RGBA or BGRA) into a new shared buffer, in `cb`.
fn probe_pixels(
    m: &Metal,
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    src: &ProtocolObject<dyn MTLTexture>,
) -> Option<(Retained<ProtocolObject<dyn MTLBuffer>>, bool)> {
    let bgra = match src.pixelFormat() {
        MTLPixelFormat::RGBA8Unorm | MTLPixelFormat::RGBA8Unorm_sRGB => false,
        MTLPixelFormat::BGRA8Unorm | MTLPixelFormat::BGRA8Unorm_sRGB => true,
        _ => return None,
    };
    let buf = m.dev.newBufferWithLength_options(36, MTLResourceOptions::StorageModeShared)?;
    let blit = cb.blitCommandEncoder()?;
    let (w, h) = (src.width(), src.height());
    for (i, (fy, fx)) in [1, 2, 3].iter().flat_map(|y| [1, 2, 3].map(|x| (*y, x))).enumerate() {
        // SAFETY: a 1 by 1 region inside the texture into 4 bytes inside the 36-byte buffer.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                src, 0, 0,
                MTLOrigin { x: w * fx / 4, y: h * fy / 4, z: 0 },
                MTLSize { width: 1, height: 1, depth: 1 },
                &buf, i * 4, 4, 4,
            )
        };
    }
    blit.endEncoding();
    Some((buf, bgra))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ComputeBackend;
    use crate::resources::{Format, ResourceBackend, TextureDesc};

    #[test]
    fn zero_planes_through_ycbcr_count_as_green() {
        let green = [10u8, 135, 0, 255];
        let grey = [90u8, 90, 90, 255];
        let frame = |n: usize| -> Vec<u8> { (0..9).flat_map(|i| if i < n { green } else { grey }).collect() };
        assert_eq!(green_pixels(&frame(9), false), (true, 9));
        assert_eq!(green_pixels(&frame(4), false), (false, 4));
        assert_eq!(green_pixels(&frame(0), false), (false, 0));
        // BGRA order.
        let bgra: Vec<u8> = (0..9).flat_map(|_| [0u8, 135, 10, 255]).collect();
        assert_eq!(green_pixels(&bgra, true), (true, 9));
    }

    /// Presents `source` to `surface` and waits until the GPU has drawn it.
    fn present_and_wait(metal: &Metal, queue: &Queue, surface: &Surface, source: &Texture) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !metal.try_present(queue, surface, source).unwrap() {
            assert!(std::time::Instant::now() < deadline, "no drawable");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let cb = queue.0.commandBuffer().unwrap();
        cb.commit();
        cb.waitUntilCompleted();
    }

    /// A PNG of `w` by `h` RGB pixels (stored deflate blocks: no compressor needed).
    fn write_png(path: &std::path::Path, w: usize, h: usize, rgb: &[u8]) {
        fn crc(data: &[u8]) -> u32 {
            let mut c = !0u32;
            for &b in data {
                c ^= b as u32;
                for _ in 0..8 {
                    c = if c & 1 != 0 { c >> 1 ^ 0xedb8_8320 } else { c >> 1 };
                }
            }
            !c
        }
        fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
            out.extend((data.len() as u32).to_be_bytes());
            let body: Vec<u8> = kind.iter().chain(data).copied().collect();
            out.extend(&body);
            out.extend(crc(&body).to_be_bytes());
        }
        let mut raw = Vec::new();
        for row in rgb.chunks(w * 3) {
            raw.push(0);
            raw.extend(row);
        }
        assert_eq!(raw.len(), (w * 3 + 1) * h);
        let (mut a, mut b) = (1u32, 0u32);
        for &x in &raw {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        let mut z = vec![0x78, 0x01];
        let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
        for (i, blk) in blocks.iter().enumerate() {
            z.push(u8::from(i + 1 == blocks.len()));
            z.extend((blk.len() as u16).to_le_bytes());
            z.extend((!(blk.len() as u16)).to_le_bytes());
            z.extend(*blk);
        }
        z.extend((b << 16 | a).to_be_bytes());
        let mut ihdr = Vec::new();
        ihdr.extend((w as u32).to_be_bytes());
        ihdr.extend((h as u32).to_be_bytes());
        ihdr.extend([8, 2, 0, 0, 0]);
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        chunk(&mut out, b"IHDR", &ihdr);
        chunk(&mut out, b"IDAT", &z);
        chunk(&mut out, b"IEND", &[]);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn the_loading_picture_is_fitted_over_black_with_the_bar_over_it() {
        let Ok(metal) = Metal::new() else { return };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/loading-image-test");
        std::fs::create_dir_all(&dir).unwrap();
        // 2 by 2: red, green / blue, yellow.
        let png = dir.join("quadrants.png");
        write_png(&png, 2, 2, &[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0]);
        let (w, h) = (320usize, 180usize);
        let layer = metal.create_layer(w, h);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
        metal.upload_texture(&source, 0, 0, &[200u8, 200, 200, 255].repeat(w * h), w * 4, 0);
        let frame = LoadingFrame { progress: Some(0.5), seconds: 0.0, files: 0, shaders: (0, 0) };
        ensure_loading_image(&metal, &surface, Some(&png));
        metal.set_loading(&surface, Some(frame));
        present_and_wait(&metal, &queue, &surface, &source);
        let (_, _, bgra) = surface.read_last().unwrap();
        let at = |x: usize, y: usize| {
            let i = (y * w + x) * 4;
            [bgra[i + 2], bgra[i + 1], bgra[i]]
        };
        let near = |p: [u8; 3], want: [u8; 3]| p.iter().zip(want).all(|(&a, b)| a.abs_diff(b) <= 3);
        // The picture is a 180 by 180 square, x from 70 to 250; a quadrant is 90 pixels.
        assert!(near(at(115, 45), [255, 0, 0]), "{:?}", at(115, 45));
        assert!(near(at(205, 45), [0, 255, 0]), "{:?}", at(205, 45));
        assert!(near(at(115, 135), [0, 0, 255]), "{:?}", at(115, 135));
        assert!(near(at(205, 135), [255, 255, 0]), "{:?}", at(205, 135));
        // Bars of black each side: the title's grey is gone.
        assert_eq!(at(10, 90), [0, 0, 0]);
        assert_eq!(at(310, 90), [0, 0, 0]);
        // The filled half of the bar is lit, near the bottom.
        let rects = crate::overlay::layout_at(w as f32, h as f32, &frame, crate::overlay::OVER_IMAGE);
        let fill = rects[1];
        assert!(fill.y0 > h as f32 * 0.8);
        let lit = at(((fill.x0 + fill.x1) / 2.0) as usize, ((fill.y0 + fill.y1) / 2.0) as usize);
        assert!(lit.iter().all(|&c| c > 180), "{lit:?}");
        // A picture that is not there: the indicator as before, over the title's image.
        let bare = metal.create_surface(layer.as_ptr()).unwrap();
        ensure_loading_image(&metal, &bare, Some(&dir.join("absent.png")));
        metal.set_loading(&bare, Some(frame));
        present_and_wait(&metal, &queue, &bare, &source);
        let (_, _, bgra) = bare.read_last().unwrap();
        let i = (10 * w + 10) * 4;
        assert_eq!([bgra[i + 2], bgra[i + 1], bgra[i]], [200, 200, 200]);
    }

    #[test]
    fn the_loading_indicator_draws_over_the_title_image_and_nowhere_else() {
        let Ok(metal) = Metal::new() else { return };
        let (w, h) = (320usize, 180usize);
        let layer = metal.create_layer(w, h);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        // A title frame that holds nothing: near black, so an untouched pixel is told apart.
        let title = [8u8, 16, 24, 255];
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
        metal.upload_texture(&source, 0, 0, &title.repeat(w * h), w * 4, 0);
        let frame = LoadingFrame { progress: Some(0.5), seconds: 0.0, files: 1_234, shaders: (480, 21_600) };
        // No picture, whatever file the machine has at the default path.
        ensure_loading_image(&metal, &surface, Some(std::path::Path::new("/nonexistent/loading.png")));
        metal.set_loading(&surface, Some(frame));
        present_and_wait(&metal, &queue, &surface, &source);
        let (rw, rh, bgra) = surface.read_last().unwrap();
        assert_eq!((rw, rh), (w, h));
        let at = |x: f32, y: f32| {
            let i = (y as usize * w + x as usize) * 4;
            [bgra[i + 2], bgra[i + 1], bgra[i], bgra[i + 3]]
        };
        let rects = crate::overlay::layout(w as f32, h as f32, &frame);
        let (track, fill) = (rects[0], rects[1]);
        // The filled half of the bar is lit, the rest of the track is dark grey.
        let lit = at((fill.x0 + fill.x1) / 2.0, (fill.y0 + fill.y1) / 2.0);
        assert!(lit[..3].iter().all(|&c| c > 180), "{lit:?}");
        let rest = at((fill.x1 + track.x1) / 2.0, (track.y0 + track.y1) / 2.0);
        assert!(rest[..3].iter().all(|&c| (30..60).contains(&c)), "{rest:?}");
        // Text was drawn: some pixel above the bar is lit.
        let text = rects.iter().skip(2).filter(|r| r.y1 <= track.y0).count();
        assert!(text > 0);
        // Every pixel away from the indicator's rectangles is the title's, unchanged.
        let near = |x: f32, y: f32| rects.iter().any(|r| x >= r.x0 - 1.0 && x < r.x1 + 1.0 && y >= r.y0 - 1.0 && y < r.y1 + 1.0);
        let mut checked = 0;
        for y in 0..h {
            for x in 0..w {
                let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
                if near(cx, cy) {
                    continue;
                }
                assert_eq!(at(x as f32, y as f32), title, "pixel {x},{y}");
                checked += 1;
            }
        }
        assert!(checked > w * h * 9 / 10, "{checked}");
        // Turned off: the title's image alone, everywhere.
        metal.set_loading(&surface, None);
        present_and_wait(&metal, &queue, &surface, &source);
        let (_, _, bgra) = surface.read_last().unwrap();
        assert!(bgra.as_chunks::<4>().0.iter().all(|p| *p == [24, 16, 8, 255]));
        assert_eq!(surface.frames(), 2);
    }

    #[test]
    fn the_statistics_overlay_lights_its_text_darkens_its_backing_and_leaves_the_rest() {
        let Ok(metal) = Metal::new() else { return };
        let (w, h) = (1280usize, 720usize);
        let layer = metal.create_layer(w, h);
        let surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        // A synthetic picture: every pixel its own mid-range colour.
        let px = |x: usize, y: usize| [(60 + x % 120) as u8, (60 + y % 120) as u8, 128u8, 255u8];
        let image: Vec<u8> = (0..h).flat_map(|y| (0..w).flat_map(move |x| px(x, y))).collect();
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, w, h)).unwrap();
        metal.upload_texture(&source, 0, 0, &image, w * 4, 0);
        let read = |surface: &Surface| {
            let (_, _, bgra) = surface.read_last().unwrap();
            move |x: usize, y: usize| {
                let i = (y * w + x) * 4;
                [bgra[i + 2], bgra[i + 1], bgra[i], bgra[i + 3]]
            }
        };
        // Off by default: the picture alone.
        present_and_wait(&metal, &queue, &surface, &source);
        let at = read(&surface);
        assert!((0..h).all(|y| (0..w).all(|x| at(x, y) == px(x, y))));
        let lines: Vec<String> = ["FPS 29.8  33.6 MS  SLOWEST 48.1 MS  FRAME 12,345", "CPU 4.1 CORES (TITLE 2.9 HOST 1.2)  87 THREADS", "MEM 9.1 GIB FOOTPRINT  8.7 GIB RESIDENT"].map(String::from).to_vec();
        let started = std::time::Instant::now();
        let rects = crate::overlay::hud(w as f32, h as f32, &lines);
        let laid_out = started.elapsed();
        metal.set_hud(&surface, Some(Arc::new(HudText { version: 1, lines: lines.clone() })));
        present_and_wait(&metal, &queue, &surface, &source);
        let at = read(&surface);
        let back = rects[0];
        let inside = |x: usize, y: usize, r: &crate::overlay::Rect| {
            let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
            cx >= r.x0 && cx < r.x1 && cy >= r.y0 && cy < r.y1
        };
        let (mut lit, mut dark) = (0, 0);
        for y in 0..h {
            for x in 0..w {
                let (got, was) = (at(x, y), px(x, y));
                if !inside(x, y, &back) {
                    assert_eq!(got, was, "pixel {x},{y} outside the overlay");
                } else if rects[1..].iter().any(|r| inside(x, y, r)) {
                    assert!(got[..3].iter().all(|&c| c > 200), "text pixel {x},{y}: {got:?}");
                    lit += 1;
                } else {
                    // The backing: the picture at about 38% of its value.
                    for c in 0..3 {
                        let want = f32::from(was[c]) * 0.38;
                        assert!((f32::from(got[c]) - want).abs() <= 2.0, "backing pixel {x},{y}: {got:?} over {was:?}");
                    }
                    dark += 1;
                }
            }
        }
        assert!(lit > 1000 && dark > lit, "{lit} lit, {dark} dark");
        // Its cost on the present path: frames with the overlay against frames without, the
        // layout (once a text and size) apart.
        let time = |n: u32| {
            let started = std::time::Instant::now();
            for _ in 0..n {
                present_and_wait(&metal, &queue, &surface, &source);
            }
            started.elapsed() / n
        };
        let with = time(30);
        metal.set_hud(&surface, None);
        let without = time(30);
        eprintln!("statistics overlay: layout {laid_out:?} ({} rectangles); a present and wait {with:?} with it, {without:?} without", rects.len());
        assert!(laid_out < std::time::Duration::from_millis(5), "{laid_out:?}");
        let at = read(&surface);
        assert!((0..h).all(|y| (0..w).all(|x| at(x, y) == px(x, y))), "turned off");
    }

    #[test]
    fn blocking_present_times_out_when_acquisition_never_returns() {
        let Ok(metal) = Metal::new() else { return };
        let layer = metal.create_layer(4, 4);
        let mut surface = metal.create_surface(layer.as_ptr()).unwrap();
        let queue = metal.create_queue().unwrap();
        let source = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        // A connected acquisition worker that never produces a drawable. Disconnect after
        // four seconds as a test watchdog, so removing the deadline fails rather than hangs.
        let (requests, _requests_rx) = std::sync::mpsc::channel();
        let (results, drawables) = std::sync::mpsc::channel();
        surface.acquisition = requests;
        surface.drawables = drawables;
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(4));
            drop(results);
        });
        let started = std::time::Instant::now();
        assert_eq!(metal.present(&queue, &surface, &source).unwrap_err(), "timed out waiting for a drawable");
        assert!(started.elapsed() >= std::time::Duration::from_secs(2));
        assert_eq!(surface.frames(), 0);
    }
}
