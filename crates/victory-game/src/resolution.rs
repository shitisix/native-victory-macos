//! The title's output size, its own upscaler's render scale and the upscaler it picks
//! (`VICTORY_OUTPUT`, `VICTORY_RENDER_SCALE`, `VICTORY_UPSCALER`): places in its code that are
//! replaced at load, each only where the bytes found there are the ones listed.
//!
//! Ported from avatarmanz/VIctory-7900XTX and Belobug-AMD (`crates/victory-loader/src/resolution.rs`,
//! commits e151e71, 45cad4c and 4d7185e) through pragyaangaur/VIctory-macOS (85fe19e0), which run
//! the title under Wine. Their notes on build 1.0.2.1 (image offsets):
//!
//! - **Output size.** The title's settings (`settings.xml`, `video/resolutionFullscreen`, which a
//!   Series X wrote as 3840x2160) are read into the live settings at +0x204/+0x208 and applied by
//!   +0x22434a0: from +0x224352b it hands them to +0x2478130, the one writer of the screen size
//!   (+0xa9438cc/+0xa9438d0), and calls +0xd8c3a0 when the height changed. The back buffers take
//!   that size. The modes it matches against are its own (1280x720, 1664x936, 1920x1080,
//!   2560x1440, 3840x2160; table +0x615c0c0), not the display's. The block becomes: write the size
//!   asked for into the settings, then the title's own else-path. After the back buffers are made
//!   in their pool (64 MB on Series X, 82 MB on Series S) +0x247af25 stops the title (`int3`) unless
//!   less than 2 MB of the pool is left, which holds only at 3840x2160; for any other size that
//!   check is jumped over.
//! - **Render scale.** The title's own upscaler (kind 6) renders at its output size times the
//!   float at +0x90 of the upscaler object, set to 2/3 at +0x28f1e78. FidelityFX (kind 7, Series S)
//!   has its own scale, which is not changed here: the forks saw a divide by zero at 0.5.
//! - **Upscaler.** +0x7e93f0 returns the kind: 6 (the title's own) except on Series S with a flag
//!   bit set, 7 (AMD FidelityFX).

/// A place in the title's code: its image offset and the bytes expected there.
#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub rva: u32,
    pub original: &'static [u8],
}

/// Where a build's output size, render scale and upscaler are set, and the title functions and
/// globals the output code refers to (image offsets).
#[derive(Debug, Clone, Copy)]
pub struct ResolutionSites {
    /// The block that hands the settings' size to the screen size setter.
    pub output: Site,
    /// The back buffer pool's left-over check (`cmp rax, 1FFFFFh; jbe +1; int3`).
    pub pool_check: Site,
    /// `mov dword [rcx+90h], <scale>` in the title's own upscaler.
    pub own_scale: Site,
    /// The upscaler picker, up to its first `ret`.
    pub picker: Site,
    /// The screen size setter (`ecx` width, `edx` height).
    pub set_screen_size: u32,
    /// The screen height global the setter writes.
    pub screen_height: u32,
    /// What the title calls (`cl` = 1) when the height changed.
    pub height_changed: u32,
}

/// The display modes the title has: the only sizes `VICTORY_OUTPUT` takes.
pub const MODES: [(u32, u32); 5] = [(1280, 720), (1664, 936), (1920, 1080), (2560, 1440), (3840, 2160)];

/// The size the pool check is made for: the only one that keeps it.
pub const POOL_SIZE: (u32, u32) = (3840, 2160);

/// What a switch asks for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Asked<T> {
    /// Not set (or `0`/`none` for the output size): nothing is changed.
    Nothing,
    Value(T),
    /// Set to a value that is refused; the message says why.
    Refused(&'static str),
}

/// `VICTORY_OUTPUT=<w>x<h>`: one of [`MODES`]; `0` or `none` leave the title's own size.
pub fn parse_output(spec: Option<&str>) -> Asked<(u32, u32)> {
    let Some(spec) = spec.map(str::trim) else { return Asked::Nothing };
    if spec.is_empty() || spec == "0" || spec.eq_ignore_ascii_case("none") {
        return Asked::Nothing;
    }
    let size = spec.split_once(['x', 'X']).and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?)));
    match size {
        Some(s) if MODES.contains(&s) => Asked::Value(s),
        _ => Asked::Refused("expected one of the title's modes: 1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160"),
    }
}

/// `VICTORY_RENDER_SCALE=<s>`: 0.5 to 1.0 (the title's own is 2/3).
pub fn parse_render_scale(spec: Option<&str>) -> Asked<f32> {
    let Some(spec) = spec.map(str::trim).filter(|s| !s.is_empty()) else { return Asked::Nothing };
    match spec.parse::<f32>() {
        Ok(s) if (0.5..=1.0).contains(&s) => Asked::Value(s),
        _ => Asked::Refused("expected a number from 0.5 to 1.0"),
    }
}

/// `VICTORY_UPSCALER=<kind>`: 6 (the title's own) or 7 (AMD FidelityFX).
pub fn parse_upscaler(spec: Option<&str>) -> Asked<u32> {
    let Some(spec) = spec.map(str::trim).filter(|s| !s.is_empty()) else { return Asked::Nothing };
    match spec.parse::<u32>() {
        Ok(k @ (6 | 7)) => Asked::Value(k),
        _ => Asked::Refused("expected 6 (the title's own upscaler) or 7 (AMD FidelityFX)"),
    }
}

/// `rel32` from the end of an instruction ending at image offset `next` to `to`.
fn rel(to: u32, next: usize) -> [u8; 4] {
    ((i64::from(to) - next as i64) as i32).to_le_bytes()
}

impl ResolutionSites {
    /// The patches that set the output size to `width` x `height`, to be written all or none: the
    /// output block and, for any size but [`POOL_SIZE`], the pool check jumped over (a smaller size
    /// with the check left in stops the title).
    pub fn output_patches(&self, width: u32, height: u32) -> Vec<(u32, &'static [u8], Vec<u8>)> {
        let mut all = vec![(self.output.rva, self.output.original, self.output_code(width, height))];
        if (width, height) != POOL_SIZE {
            all.push((self.pool_check.rva, self.pool_check.original, self.pool_check_code()));
        }
        all
    }

    /// What goes over [`Self::output`] for `width` x `height`, as long as the original: the size
    /// written into the settings, then the title's else-path (set the screen size, and call
    /// [`Self::height_changed`] if the height changed). Calls and loads are relative to where the
    /// bytes land.
    pub fn output_code(&self, width: u32, height: u32) -> Vec<u8> {
        let at = self.output.rva as usize;
        let end = self.output.original.len();
        let mut c = Vec::with_capacity(end);
        c.push(0xb8); // mov eax, width
        c.extend(width.to_le_bytes());
        c.extend([0x89, 0x86, 0x04, 0x02, 0x00, 0x00]); // mov [rsi+204h], eax
        c.push(0xbf); // mov edi, height
        c.extend(height.to_le_bytes());
        c.extend([0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]); // mov [rsi+208h], edi
        c.extend([0x8b, 0x2d]); // mov ebp, [screen height]
        c.extend(rel(self.screen_height, at + c.len() + 4));
        c.extend([0x89, 0xc1, 0x89, 0xfa]); // mov ecx, eax ; mov edx, edi
        c.push(0xe8); // call the setter
        c.extend(rel(self.set_screen_size, at + c.len() + 4));
        c.extend([0x39, 0xfd, 0x74, (end - (c.len() + 4)) as u8]); // cmp ebp, edi ; je end
        c.extend([0xb1, 0x01, 0xe8]); // mov cl, 1 ; call
        c.extend(rel(self.height_changed, at + c.len() + 4));
        c.extend([0xeb, (end - (c.len() + 2)) as u8]); // jmp end
        c.resize(end, 0xcc);
        c
    }

    /// What goes over [`Self::pool_check`]: `jmp +1` in place of `jbe +1`.
    pub fn pool_check_code(&self) -> Vec<u8> {
        let mut c = self.pool_check.original.to_vec();
        c[6] = 0xeb;
        c
    }

    /// What goes over [`Self::own_scale`]: the same store of `scale`.
    pub fn own_scale_code(&self, scale: f32) -> Vec<u8> {
        let mut c = self.own_scale.original.to_vec();
        c[6..10].copy_from_slice(&scale.to_le_bytes());
        c
    }

    /// What goes over [`Self::picker`]: `mov eax, kind ; ret`, the rest left as it was (never
    /// reached).
    pub fn picker_code(&self, kind: u32) -> Vec<u8> {
        let mut c = self.picker.original.to_vec();
        c[0] = 0xb8;
        c[1..5].copy_from_slice(&kind.to_le_bytes());
        c[5] = 0xc3;
        c
    }
}

/// Build 1.0.2.1's sites, as the forks list them.
pub const SITES_1_0_2_1: ResolutionSites = ResolutionSites {
    output: Site {
        rva: 0x224352b,
        original: &[
            0x8b, 0x0d, 0x9b, 0x03, 0x70, 0x08, // mov ecx, [+0xa9438cc]
            0x8b, 0x86, 0x04, 0x02, 0x00, 0x00, // mov eax, [rsi+204h]
            0x39, 0xc1, 0x75, 0x0d, // cmp ecx, eax ; jne
            0x8b, 0x96, 0x08, 0x02, 0x00, 0x00, // mov edx, [rsi+208h]
            0xe8, 0xea, 0x4b, 0x23, 0x00, 0xeb, 0x20, // call +0x2478130 ; jmp end
            0x8b, 0xbe, 0x08, 0x02, 0x00, 0x00, // mov edi, [rsi+208h]
            0x8b, 0x2d, 0x7c, 0x03, 0x70, 0x08, // mov ebp, [+0xa9438d0]
            0x89, 0xc1, 0x89, 0xfa, // mov ecx, eax ; mov edx, edi
            0xe8, 0xd3, 0x4b, 0x23, 0x00, // call +0x2478130
            0x39, 0xfd, 0x74, 0x07, 0xb1, 0x01, // cmp ebp, edi ; je end ; mov cl, 1
            0xe8, 0x38, 0x8e, 0xb4, 0xfe, // call +0xd8c3a0
        ],
    },
    pool_check: Site {
        rva: 0x247af25,
        original: &[0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc], // cmp rax, 1FFFFFh ; jbe +1 ; int3
    },
    own_scale: Site {
        rva: 0x28f1e78,
        original: &[0xc7, 0x81, 0x90, 0x00, 0x00, 0x00, 0xab, 0xaa, 0x2a, 0x3f], // mov dword [rcx+90h], 2/3
    },
    picker: Site {
        rva: 0x7e93f0,
        original: &[
            0x48, 0x83, 0xec, 0x28, 0x80, 0x3d, 0x6d, 0xf0, 0x3a, 0x07, 0x00, 0x75, 0x09, 0x83, 0x3d, 0x68, 0xf0, 0x3a,
            0x07, 0x00, 0x74, 0x28, 0xe8, 0x35, 0xbd, 0x88, 0xff, 0x8a, 0x0d, 0x5b, 0xf0, 0x3a, 0x07, 0x80, 0xe1, 0x40,
            0x80, 0xf9, 0x01, 0xb9, 0x07, 0x00, 0x00, 0x00, 0x83, 0xd9, 0x00, 0x84, 0xc0, 0xb8, 0x06, 0x00, 0x00, 0x00,
            0x0f, 0x45, 0xc1, 0x48, 0x83, 0xc4, 0x28, 0xc3,
        ],
    },
    set_screen_size: 0x2478130,
    screen_height: 0xa9438d0,
    height_changed: 0xd8c3a0,
};

#[cfg(test)]
mod tests {
    use super::*;

    const S: ResolutionSites = SITES_1_0_2_1;

    /// The image offset a `rel32` ending at `end` of `code` (placed at `at`) refers to.
    fn target(code: &[u8], at: u32, end: usize) -> i64 {
        i64::from(at) + end as i64 + i64::from(i32::from_le_bytes(code[end - 4..end].try_into().unwrap()))
    }

    /// The calls and loads in the bytes compared are the ones the replacement keeps.
    #[test]
    fn the_output_block_is_the_titles() {
        let b = S.output.original;
        assert_eq!(b.len(), 61);
        assert_eq!(target(b, S.output.rva, 27), i64::from(S.set_screen_size));
        assert_eq!(target(b, S.output.rva, 50), i64::from(S.set_screen_size));
        assert_eq!(target(b, S.output.rva, 61), i64::from(S.height_changed));
        assert_eq!(target(b, S.output.rva, 41), i64::from(S.screen_height));
        assert_eq!(target(b, S.output.rva, 6), i64::from(S.screen_height - 4), "the width before it");
        // jne to the else-path at 29; jmp +0x20 and je +7 both land at the end.
        assert_eq!((b[14], 16 + b[15] as usize), (0x75, 29));
        assert_eq!((b[27], 29 + b[28] as usize), (0xeb, 61));
        assert_eq!((b[52], 54 + b[53] as usize), (0x74, 61));
    }

    /// For every mode: as long as the original, the size in the two stores, the calls and the
    /// load relative to where the bytes land, both jumps at the end, the rest `int3`.
    #[test]
    fn the_output_code_for_every_mode() {
        for (w, h) in MODES {
            let c = S.output_code(w, h);
            assert_eq!(c.len(), S.output.original.len(), "{w}x{h}");
            assert_eq!(c[0], 0xb8);
            assert_eq!(c[1..5], w.to_le_bytes());
            assert_eq!(c[5..11], [0x89, 0x86, 0x04, 0x02, 0x00, 0x00]);
            assert_eq!(c[11], 0xbf);
            assert_eq!(c[12..16], h.to_le_bytes());
            assert_eq!(c[16..22], [0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]);
            assert_eq!(c[22..24], [0x8b, 0x2d]);
            assert_eq!(target(&c, S.output.rva, 28), i64::from(S.screen_height));
            assert_eq!(c[28..32], [0x89, 0xc1, 0x89, 0xfa]);
            assert_eq!(c[32], 0xe8);
            assert_eq!(target(&c, S.output.rva, 37), i64::from(S.set_screen_size));
            assert_eq!(c[37..40], [0x39, 0xfd, 0x74]);
            assert_eq!(41 + c[40] as usize, 61, "je lands at the end");
            assert_eq!(c[41..44], [0xb1, 0x01, 0xe8]);
            assert_eq!(target(&c, S.output.rva, 48), i64::from(S.height_changed));
            assert_eq!(c[48], 0xeb);
            assert_eq!(50 + c[49] as usize, 61, "jmp lands at the end");
            assert!(c[50..].iter().all(|&x| x == 0xcc));
        }
    }

    /// The displacements are recomputed for the site: the same code placed elsewhere still calls
    /// the same functions.
    #[test]
    fn the_displacements_follow_the_site() {
        let moved = ResolutionSites { output: Site { rva: S.output.rva + 0x1000, ..S.output }, ..S };
        let c = moved.output_code(1280, 720);
        assert_eq!(target(&c, moved.output.rva, 37), i64::from(S.set_screen_size));
        assert_ne!(c[33..37], S.output_code(1280, 720)[33..37]);
    }

    /// The pool check is jumped over for every size but the one it is made for.
    #[test]
    fn the_pool_check_goes_with_a_smaller_output() {
        assert_eq!(S.pool_check_code(), [0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0xeb, 0x01, 0xcc]);
        for (w, h) in MODES {
            let p = S.output_patches(w, h);
            let rvas: Vec<u32> = p.iter().map(|(rva, _, _)| *rva).collect();
            if (w, h) == POOL_SIZE {
                assert_eq!(rvas, [S.output.rva]);
            } else {
                assert_eq!(rvas, [S.output.rva, S.pool_check.rva]);
            }
            assert!(p.iter().all(|(_, o, r)| o.len() == r.len()));
        }
    }

    #[test]
    fn the_scale_and_picker_codes() {
        assert_eq!(S.own_scale.original[6..], (2.0f32 / 3.0).to_le_bytes());
        let own = S.own_scale_code(0.5);
        assert_eq!(own[..6], S.own_scale.original[..6]);
        assert_eq!(own[6..], 0.5f32.to_le_bytes());
        assert_eq!(S.picker.original.len(), 62);
        assert_eq!(*S.picker.original.last().unwrap(), 0xc3, "up to its first ret");
        let p = S.picker_code(7);
        assert_eq!(p.len(), S.picker.original.len());
        assert_eq!(p[..6], [0xb8, 7, 0, 0, 0, 0xc3]);
        assert_eq!(p[6..], S.picker.original[6..]);
    }

    #[test]
    fn switches_parse() {
        assert_eq!(parse_output(None), Asked::Nothing);
        assert_eq!(parse_output(Some("0")), Asked::Nothing);
        assert_eq!(parse_output(Some(" None ")), Asked::Nothing);
        for (w, h) in MODES {
            assert_eq!(parse_output(Some(&format!("{w}x{h}"))), Asked::Value((w, h)));
        }
        assert_eq!(parse_output(Some(" 2560X1440 ")), Asked::Value((2560, 1440)));
        for bad in ["1600x900", "1080p", "1280x", "x720", "-1280x720"] {
            assert!(matches!(parse_output(Some(bad)), Asked::Refused(why) if why.contains("1280x720")), "{bad}");
        }
        assert_eq!(parse_render_scale(None), Asked::Nothing);
        assert_eq!(parse_render_scale(Some("0.5")), Asked::Value(0.5));
        assert_eq!(parse_render_scale(Some("1")), Asked::Value(1.0));
        assert_eq!(parse_render_scale(Some(" 0.75 ")), Asked::Value(0.75));
        for bad in ["0.4", "1.5", "NaN", "2/3", "fast"] {
            assert!(matches!(parse_render_scale(Some(bad)), Asked::Refused(_)), "{bad}");
        }
        assert_eq!(parse_upscaler(None), Asked::Nothing);
        assert_eq!(parse_upscaler(Some("6")), Asked::Value(6));
        assert_eq!(parse_upscaler(Some(" 7")), Asked::Value(7));
        for bad in ["5", "8", "fsr", "-7"] {
            assert!(matches!(parse_upscaler(Some(bad)), Asked::Refused(_)), "{bad}");
        }
    }
}
