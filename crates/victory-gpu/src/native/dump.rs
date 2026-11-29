//! Debug pictures (`VICTORY_DUMP_TARGETS`, `VICTORY_DUMP_TITLE`, `VICTORY_DUMP_UAVS`,
//! `VICTORY_TRACE_CONTENT`, `VICTORY_FRAME_DUMP`) are built as binary PPM and written as PNG: a
//! picture is a few times smaller and lossless. `VICTORY_DUMP_FORMAT=ppm` writes the raw PPM.

use std::path::Path;

/// Writes the P6 picture `ppm` to `path`: as PNG (the extension becomes `.png`) unless
/// `VICTORY_DUMP_FORMAT=ppm`.
pub fn write_image(path: &Path, ppm: Vec<u8>) {
    let raw = std::env::var("VICTORY_DUMP_FORMAT").is_ok_and(|v| v.eq_ignore_ascii_case("ppm"));
    if raw {
        let _ = std::fs::write(path, ppm);
    } else if let Some(png) = ppm_to_png(&ppm) {
        let _ = std::fs::write(path.with_extension("png"), png);
    } else {
        let _ = std::fs::write(path, ppm);
    }
}

/// The path `write_image` writes for `path`.
pub fn image_path(path: &Path) -> std::path::PathBuf {
    if std::env::var("VICTORY_DUMP_FORMAT").is_ok_and(|v| v.eq_ignore_ascii_case("ppm")) {
        path.to_owned()
    } else {
        path.with_extension("png")
    }
}

fn ppm_to_png(ppm: &[u8]) -> Option<Vec<u8>> {
    let mut at = 0;
    let mut fields = [0usize; 3];
    let mut magic = false;
    for f in 0..4 {
        while ppm.get(at)?.is_ascii_whitespace() {
            at += 1;
        }
        let start = at;
        while !ppm.get(at)?.is_ascii_whitespace() {
            at += 1;
        }
        let word = std::str::from_utf8(&ppm[start..at]).ok()?;
        if f == 0 {
            magic = word == "P6";
        } else {
            fields[f - 1] = word.parse().ok()?;
        }
    }
    at += 1;
    let (w, h, max) = (fields[0], fields[1], fields[2]);
    let px = ppm.get(at..at + w * h * 3)?;
    if !magic || max != 255 || w == 0 || h == 0 {
        return None;
    }
    // Filter 1 (Sub) on every row.
    let stride = w * 3;
    let mut data = Vec::with_capacity((stride + 1) * h);
    for row in px.chunks_exact(stride) {
        data.push(1);
        data.extend((0..stride).map(|i| row[i].wrapping_sub(if i >= 3 { row[i - 3] } else { 0 })));
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend((w as u32).to_be_bytes());
    header.extend((h as u32).to_be_bytes());
    header.extend([8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &header);
    chunk(&mut out, b"IDAT", &miniz_oxide::deflate::compress_to_vec_zlib(&data, 6));
    chunk(&mut out, b"IEND", &[]);
    Some(out)
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend((body.len() as u32).to_be_bytes());
    let from = out.len();
    out.extend(kind);
    out.extend(body);
    let mut crc = !0u32;
    for &b in &out[from..] {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    out.extend((!crc).to_be_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_round_trips_through_png() {
        let (w, h) = (5usize, 3usize);
        let px: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
        let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
        ppm.extend(&px);
        let png = ppm_to_png(&ppm).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        // IHDR: length 13, width, height.
        assert_eq!(u32::from_be_bytes(png[16..20].try_into().unwrap()) as usize, w);
        assert_eq!(u32::from_be_bytes(png[20..24].try_into().unwrap()) as usize, h);
        let idat = 8 + 25 + 8;
        let len = u32::from_be_bytes(png[idat - 8..idat - 4].try_into().unwrap()) as usize;
        let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&png[idat..idat + len]).unwrap();
        let mut back = Vec::new();
        for row in raw.chunks_exact(w * 3 + 1) {
            assert_eq!(row[0], 1);
            for i in 0..w * 3 {
                let left = if i >= 3 { back[back.len() - 3] } else { 0 };
                back.push(row[1 + i].wrapping_add(left));
            }
        }
        assert_eq!(back, px);
    }

    #[test]
    fn crc_of_iend_is_the_known_one() {
        let mut out = Vec::new();
        chunk(&mut out, b"IEND", &[]);
        assert_eq!(out, [0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82]);
    }
}
