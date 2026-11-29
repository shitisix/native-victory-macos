//! The host's overlays, as rectangles over the drawable, in a 5 by 7 bitmap font defined here
//! (capitals, digits and common punctuation; lower case is drawn as capitals). Sizes follow the
//! drawable's height. Drawn by `present` after the title's image, on the drawable only.
//!
//! * The loading indicator: "LOADING", a thin bar and one status line (`victory_gpu::loading`
//!   says when).
//! * The statistics overlay: lines of text top left on a semi-transparent dark backing
//!   (`victory_gpu::stats` writes them).

use victory_backend::resources::LoadingFrame;

/// A filled rectangle in drawable pixels (origin top left, `x1`/`y1` exclusive), RGBA 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rect {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub colour: [f32; 4],
}

const TEXT: [f32; 4] = [0.82, 0.82, 0.84, 1.0];
const STATUS: [f32; 4] = [0.50, 0.50, 0.53, 1.0];
const TRACK: [f32; 4] = [0.16, 0.16, 0.17, 1.0];
const FILL: [f32; 4] = [0.82, 0.82, 0.84, 1.0];
/// Seconds the indeterminate segment takes to cross the bar.
const PERIOD: f32 = 1.6;

/// The statistics overlay's text and backing.
const HUD_TEXT: [f32; 4] = [0.93, 0.93, 0.93, 1.0];
const HUD_BACKING: [f32; 4] = [0.0, 0.0, 0.0, 0.62];

/// The rows of a glyph, top first, the leftmost column in bit 4. Unknown characters are blank.
fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' => [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'B' => [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e],
        'C' => [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
        'D' => [0x1e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1e],
        'E' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
        'F' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
        'G' => [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f],
        'H' => [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'I' => [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0c],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f],
        'M' => [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'P' => [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
        'Q' => [0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d],
        'R' => [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
        'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        'T' => [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0a],
        'X' => [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x11, 0x0a, 0x04, 0x04, 0x04],
        'Z' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f],
        '0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        '1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        '2' => [0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f],
        '3' => [0x1f, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0e],
        '4' => [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
        '5' => [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
        '6' => [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
        '7' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
        '9' => [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
        '/' => [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x0c, 0x04, 0x08],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
        ':' => [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00],
        ';' => [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x04, 0x08],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '-' => [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1f, 0x04, 0x04, 0x00],
        '=' => [0x00, 0x00, 0x1f, 0x00, 0x1f, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0e, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0e],
        ']' => [0x0e, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0e],
        '{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02],
        '}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '#' => [0x0a, 0x0a, 0x1f, 0x0a, 0x1f, 0x0a, 0x0a],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f],
        '*' => [0x00, 0x04, 0x15, 0x0e, 0x15, 0x04, 0x00],
        '?' => [0x0e, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        '`' => [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00],
        '"' => [0x0a, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '&' => [0x0c, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0d],
        '@' => [0x0e, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0e],
        '\\' => [0x00, 0x10, 0x08, 0x04, 0x02, 0x01, 0x00],
        _ => [0; 7],
    }
}

/// Width of `text` in font pixels: 5 a glyph and 1 between two.
fn text_width(text: &str) -> usize {
    (text.chars().count() * 6).saturating_sub(1)
}

/// `text` with its top left corner at (`x`, `y`), each font pixel `unit` drawable pixels; a run
/// of lit pixels in a glyph row is one rectangle.
fn text(out: &mut Vec<Rect>, text: &str, x: f32, y: f32, unit: f32, colour: [f32; 4]) {
    for (i, c) in text.chars().enumerate() {
        let left = x + (i * 6) as f32 * unit;
        for (row, bits) in glyph(c).iter().enumerate() {
            let mut col = 0;
            while col < 5 {
                if bits >> (4 - col) & 1 == 0 {
                    col += 1;
                    continue;
                }
                let start = col;
                while col < 5 && bits >> (4 - col) & 1 == 1 {
                    col += 1;
                }
                let top = y + row as f32 * unit;
                out.push(Rect {
                    x0: left + start as f32 * unit,
                    y0: top,
                    x1: left + col as f32 * unit,
                    y1: top + unit,
                    colour,
                });
            }
        }
    }
}

/// `n` with commas between thousands.
fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, d) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(d);
    }
    out
}

/// The status line: files read, shaders translated of those registered (each once it started).
pub(crate) fn status(f: &LoadingFrame) -> String {
    let mut parts = Vec::new();
    if f.files > 0 {
        parts.push(format!("FILES {}", thousands(f.files)));
    }
    if f.shaders.1 > 0 {
        parts.push(format!("SHADERS {} / {}", thousands(f.shaders.0), thousands(f.shaders.1)));
    }
    parts.join("   ")
}

/// The bar's track in a `w` by `h` drawable.
pub(crate) fn track(w: f32, h: f32) -> Rect {
    track_at(w, h, 0.5)
}

/// Where the bar sits over a picture: its centre this far down the drawable.
pub(crate) const OVER_IMAGE: f32 = 0.9;

/// The bar's track in a `w` by `h` drawable, its centre `at` (0 to 1) of the way down.
pub(crate) fn track_at(w: f32, h: f32, at: f32) -> Rect {
    let bw = (w * 0.32).round().max(8.0);
    let bh = (h / 270.0).floor().max(2.0);
    let x0 = ((w - bw) / 2.0).round();
    let y0 = (h * at - bh / 2.0).round();
    Rect { x0, y0, x1: x0 + bw, y1: y0 + bh, colour: TRACK }
}

/// Everything the indicator draws in a `w` by `h` drawable, back to front.
pub(crate) fn layout(w: f32, h: f32, f: &LoadingFrame) -> Vec<Rect> {
    layout_at(w, h, f, 0.5)
}

/// [`layout`] with the bar's centre `at` of the way down (over a picture, near the bottom).
pub(crate) fn layout_at(w: f32, h: f32, f: &LoadingFrame, at: f32) -> Vec<Rect> {
    let unit = (h / 360.0).floor().max(1.0);
    let small = (h / 540.0).floor().max(1.0);
    let t = track_at(w, h, at);
    let mut out = vec![t];
    let bw = t.x1 - t.x0;
    let (a, b) = match f.progress {
        Some(p) => (t.x0, t.x0 + (bw * p.clamp(0.0, 1.0)).round()),
        None => {
            let seg = (bw * 0.25).round();
            let at = (f.seconds / PERIOD).fract().max(0.0);
            let start = (t.x0 - seg + at * (bw + seg)).round();
            (start.max(t.x0), (start + seg).min(t.x1))
        }
    };
    if b > a {
        out.push(Rect { x0: a, x1: b, colour: FILL, ..t });
    }
    let title = "LOADING";
    let tw = text_width(title) as f32 * unit;
    text(&mut out, title, ((w - tw) / 2.0).round(), t.y0 - 5.0 * unit - 7.0 * unit, unit, TEXT);
    let line = status(f);
    if !line.is_empty() {
        let lw = text_width(&line) as f32 * small;
        text(&mut out, &line, ((w - lw) / 2.0).round(), t.y1 + 6.0 * small, small, STATUS);
    }
    out
}

/// The font pixel size of the statistics overlay in a drawable `h` pixels high: 2 up to 1080,
/// then one more each 540 rows (glyphs 10 by 14 pixels at 720 and 1080 rows).
pub(crate) fn hud_unit(h: f32) -> f32 {
    (h / 540.0).ceil().max(2.0)
}

/// The statistics overlay in a `w` by `h` drawable, back to front: its backing, then the text of
/// `lines` from the top left. Lines that do not fit are left out; long ones are cut.
pub(crate) fn hud(w: f32, h: f32, lines: &[String]) -> Vec<Rect> {
    let unit = hud_unit(h);
    let (margin, pad, step) = (4.0 * unit, 3.0 * unit, 9.0 * unit);
    let room_chars = (((w - 2.0 * margin - 2.0 * pad) / unit + 1.0) / 6.0).floor().max(0.0) as usize;
    let room_lines = (((h - 2.0 * margin - 2.0 * pad) + 2.0 * unit) / step).floor().max(0.0) as usize;
    let shown: Vec<&str> = lines
        .iter()
        .take(room_lines)
        .map(|l| match l.char_indices().nth(room_chars) {
            Some((at, _)) => &l[..at],
            None => l.as_str(),
        })
        .collect();
    let widest = shown.iter().map(|l| text_width(l)).max().unwrap_or(0);
    if shown.is_empty() || widest == 0 {
        return Vec::new();
    }
    let mut out = vec![Rect {
        x0: margin,
        y0: margin,
        x1: margin + 2.0 * pad + widest as f32 * unit,
        y1: margin + 2.0 * pad + shown.len() as f32 * step - 2.0 * unit,
        colour: HUD_BACKING,
    }];
    for (i, line) in shown.iter().enumerate() {
        text(&mut out, line, margin + pad, margin + pad + i as f32 * step, unit, HUD_TEXT);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_statistics_text_has_glyphs_and_fits_the_drawable() {
        for c in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ.:%-()/,+=#_<>[]*?!'\"|&@".chars() {
            assert_ne!(glyph(c), [0; 7], "{c}");
        }
        assert_eq!(glyph('a'), glyph('A'));
        assert_eq!((hud_unit(720.0), hud_unit(1080.0), hud_unit(1440.0), hud_unit(2160.0)), (2.0, 2.0, 3.0, 4.0));
        let lines: Vec<String> = (0..40).map(|i| format!("LINE {i} {}", "X".repeat(i * 5))).collect();
        for (w, h) in [(1280.0, 720.0), (1920.0, 1080.0), (320.0, 180.0)] {
            let rects = hud(w, h, &lines);
            let back = rects[0];
            assert_eq!(back.colour, HUD_BACKING);
            assert!(back.x1 <= w && back.y1 <= h, "{back:?} in {w}x{h}");
            for r in &rects[1..] {
                assert!(r.x0 >= back.x0 && r.x1 <= back.x1 && r.y0 >= back.y0 && r.y1 <= back.y1, "{r:?} outside {back:?}");
            }
        }
        // A short page sits top left, its backing just around the text.
        let rects = hud(1920.0, 1080.0, &["FPS 30.0".to_string(), "CPU 1.0 CORES".to_string()]);
        let back = rects[0];
        assert_eq!((back.x0, back.y0), (8.0, 8.0));
        assert_eq!(back.x1, 8.0 + 12.0 + text_width("CPU 1.0 CORES") as f32 * 2.0);
        assert_eq!(back.y1, 8.0 + 12.0 + 2.0 * 18.0 - 4.0);
        assert!(hud(1920.0, 1080.0, &[]).is_empty());
    }

    #[test]
    fn numbers_have_thousands_separators() {
        assert_eq!(thousands(0), "0");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(1_000), "1,000");
        assert_eq!(thousands(21_600), "21,600");
        assert_eq!(thousands(1_234_567), "1,234,567");
    }

    #[test]
    fn every_status_character_has_a_glyph() {
        let f = LoadingFrame { progress: None, seconds: 0.0, files: 1_234_567_890, shaders: (12_480, 21_600) };
        let line = status(&f);
        assert_eq!(line, "FILES 1,234,567,890   SHADERS 12,480 / 21,600");
        for c in line.chars().chain("LOADING".chars()).filter(|&c| c != ' ') {
            assert_ne!(glyph(c), [0; 7], "{c}");
        }
        assert_eq!(status(&LoadingFrame::default()), "");
    }

    #[test]
    fn the_bar_fills_with_progress_and_stays_inside_the_track() {
        let (w, h) = (1920.0, 1080.0);
        let t = track(w, h);
        let fill = |f: &LoadingFrame| layout(w, h, f)[1];
        let half = fill(&LoadingFrame { progress: Some(0.5), ..Default::default() });
        assert_eq!(half.x0, t.x0);
        assert!(((half.x1 - t.x0) / (t.x1 - t.x0) - 0.5).abs() < 0.01);
        // Indeterminate: a segment inside the track, moving.
        let a = fill(&LoadingFrame { progress: None, seconds: 0.4, ..Default::default() });
        let b = fill(&LoadingFrame { progress: None, seconds: 0.8, ..Default::default() });
        assert!(a.x0 >= t.x0 && a.x1 <= t.x1 && b.x0 >= t.x0 && b.x1 <= t.x1);
        assert!(b.x0 > a.x0);
        // Everything is inside the drawable, and scales with it.
        for (w, h) in [(320.0, 180.0), (1920.0, 1080.0), (3840.0, 2160.0)] {
            let f = LoadingFrame { progress: Some(0.3), files: 10, shaders: (5, 9), ..Default::default() };
            for r in layout(w, h, &f) {
                assert!(r.x0 >= 0.0 && r.y0 >= 0.0 && r.x1 <= w && r.y1 <= h, "{r:?} in {w}x{h}");
            }
        }
        assert!(track(3840.0, 2160.0).y1 - track(3840.0, 2160.0).y0 > t.y1 - t.y0);
    }
}
