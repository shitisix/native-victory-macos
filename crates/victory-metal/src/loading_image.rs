//! The picture the loading indicator may draw as its background (`VICTORY_LOADING_IMAGE`).
//!
//! The file is the user's own: never in the repo or the binary. It is read and decoded at run
//! time, by ImageIO (so any format it knows, PNG included), the first time a frame shows the
//! indicator; a missing or undecodable file is one log line and the indicator is drawn as
//! without a picture. `present` makes the Metal texture once.

use std::ffi::c_void;
use std::path::{Path, PathBuf};

/// A decoded picture: opaque RGBA, rows top first.
pub(crate) struct Decoded {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

/// Where the picture is: `VICTORY_LOADING_IMAGE` when set and not empty, else
/// `$HOME/native-victory/assets/loading.png`.
pub(crate) fn path() -> Option<PathBuf> {
    match std::env::var_os("VICTORY_LOADING_IMAGE") {
        Some(p) if !p.is_empty() => Some(PathBuf::from(p)),
        _ => std::env::var_os("HOME")
            .map(|h| Path::new(&h).join("native-victory/assets/loading.png")),
    }
}

/// The picture at `path`, or `None` after one log line (missing, or not a picture).
pub(crate) fn load(path: &Path) -> Option<Decoded> {
    match decode(path) {
        Ok(d) => {
            tracing::info!("loading image: {} ({}x{})", path.display(), d.width, d.height);
            Some(d)
        }
        Err(e) => {
            tracing::info!("loading image: none ({}: {e})", path.display());
            None
        }
    }
}

/// The largest rectangle of the picture's aspect ratio that fits a `w` by `h` drawable, centred:
/// (x0, y0, x1, y1) in drawable pixels, origin top left.
pub(crate) fn fit(w: f32, h: f32, iw: f32, ih: f32) -> (f32, f32, f32, f32) {
    if w <= 0.0 || h <= 0.0 || iw <= 0.0 || ih <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let scale = (w / iw).min(h / ih);
    let (fw, fh) = (iw * scale, ih * scale);
    let (x0, y0) = ((w - fw) / 2.0, (h - fh) / 2.0);
    (x0, y0, x0 + fw, y0 + fh)
}

#[repr(C)]
struct CGRect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[link(name = "CoreFoundation", kind = "framework")]
#[link(name = "CoreGraphics", kind = "framework")]
#[link(name = "ImageIO", kind = "framework")]
unsafe extern "C" {
    fn CFURLCreateFromFileSystemRepresentation(alloc: *const c_void, buf: *const u8, len: isize, dir: u8) -> *const c_void;
    fn CFRelease(o: *const c_void);
    fn CGImageSourceCreateWithURL(url: *const c_void, options: *const c_void) -> *const c_void;
    fn CGImageSourceCreateImageAtIndex(src: *const c_void, index: usize, options: *const c_void) -> *const c_void;
    fn CGImageGetWidth(img: *const c_void) -> usize;
    fn CGImageGetHeight(img: *const c_void) -> usize;
    fn CGImageRelease(img: *const c_void);
    fn CGColorSpaceCreateDeviceRGB() -> *const c_void;
    fn CGColorSpaceRelease(space: *const c_void);
    fn CGBitmapContextCreate(data: *mut c_void, w: usize, h: usize, bpc: usize, bpr: usize, space: *const c_void, info: u32) -> *const c_void;
    fn CGContextDrawImage(ctx: *const c_void, rect: CGRect, img: *const c_void);
    fn CGContextRelease(ctx: *const c_void);
}

/// `kCGImageAlphaNoneSkipLast`: the bytes are R, G, B, unused; the picture is composited over
/// black.
const NONE_SKIP_LAST: u32 = 5;
/// The most either side may be: a texture the GPU makes, and a guard against a wrong file.
const MAX_SIDE: usize = 16_384;

fn decode(path: &Path) -> Result<Decoded, String> {
    use std::os::unix::ffi::OsStrExt;
    if !path.is_file() {
        return Err("no such file".into());
    }
    let bytes = path.as_os_str().as_bytes();
    // SAFETY: plain CoreFoundation / ImageIO / CoreGraphics calls on objects created here and
    // released before returning; the bitmap is `w * 4 * h` bytes, the size the context is told.
    unsafe {
        let url = CFURLCreateFromFileSystemRepresentation(std::ptr::null(), bytes.as_ptr(), bytes.len() as isize, 0);
        if url.is_null() {
            return Err("bad path".into());
        }
        let source = CGImageSourceCreateWithURL(url, std::ptr::null());
        CFRelease(url);
        if source.is_null() {
            return Err("not an image".into());
        }
        let image = CGImageSourceCreateImageAtIndex(source, 0, std::ptr::null());
        CFRelease(source);
        if image.is_null() {
            return Err("cannot decode".into());
        }
        let (w, h) = (CGImageGetWidth(image), CGImageGetHeight(image));
        let result = if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
            Err(format!("size {w}x{h} refused"))
        } else {
            let mut rgba = vec![0u8; w * h * 4];
            let space = CGColorSpaceCreateDeviceRGB();
            let ctx = CGBitmapContextCreate(rgba.as_mut_ptr().cast(), w, h, 8, w * 4, space, NONE_SKIP_LAST);
            CGColorSpaceRelease(space);
            if ctx.is_null() {
                Err("no bitmap context".to_string())
            } else {
                CGContextDrawImage(ctx, CGRect { x: 0.0, y: 0.0, w: w as f64, h: h as f64 }, image);
                CGContextRelease(ctx);
                rgba.chunks_exact_mut(4).for_each(|p| p[3] = 255);
                Ok(Decoded { width: w, height: h, rgba })
            }
        };
        CGImageRelease(image);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fit_keeps_the_aspect_and_centres() {
        // A wider window than the picture: bars left and right.
        let (x0, y0, x1, y1) = fit(1920.0, 1080.0, 1024.0, 768.0);
        assert_eq!((y0, y1), (0.0, 1080.0));
        assert_eq!((x0, x1), (240.0, 1680.0));
        // A taller window: bars above and below.
        let (x0, y0, x1, y1) = fit(768.0, 1024.0, 1024.0, 768.0);
        assert_eq!((x0, x1), (0.0, 768.0));
        assert_eq!((y0, y1), (224.0, 800.0));
        // The same aspect fills it; a bigger window scales up, a smaller one down.
        assert_eq!(fit(2048.0, 1536.0, 1024.0, 768.0), (0.0, 0.0, 2048.0, 1536.0));
        assert_eq!(fit(512.0, 384.0, 1024.0, 768.0), (0.0, 0.0, 512.0, 384.0));
        assert_eq!(fit(0.0, 10.0, 4.0, 4.0), (0.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn a_missing_or_undecodable_file_falls_back() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/loading-image-test");
        std::fs::create_dir_all(&dir).unwrap();
        assert!(load(&dir.join("does-not-exist.png")).is_none());
        let junk = dir.join("junk.png");
        std::fs::write(&junk, b"not a png at all").unwrap();
        assert!(load(&junk).is_none());
        assert!(load(&dir).is_none());
    }
}
