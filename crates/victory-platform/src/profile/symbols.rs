//! Names of the host's own functions by address, for the profiler's report: the main
//! executable's symbol table (local symbols included: `dladdr` sees exported ones only), read
//! from its `__LINKEDIT` in memory once, and Rust's symbol manglings (v0, `_R...`, what the
//! pinned toolchain emits, and the legacy `_ZN...E`) turned back into paths.

/// The demangled name of the function at `address` of the main executable (the nearest symbol at
/// or below it), if the symbol table has one.
pub fn name_of(address: usize) -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        let table = macho::table();
        let i = table.partition_point(|(a, _)| *a <= address).checked_sub(1)?;
        let (_, raw) = table[i];
        Some(demangle(raw).unwrap_or_else(|| String::from_utf8_lossy(raw).into_owned()))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = address;
        None
    }
}

/// A host path without the `victory_` prefix of our crates: `gpu::list::draw_indexed`.
pub fn short(path: &str) -> &str {
    path.strip_prefix("victory_").unwrap_or(path)
}

#[cfg(target_os = "macos")]
mod macho {
    use std::sync::OnceLock;

    unsafe extern "C" {
        fn _dyld_get_image_header(index: u32) -> *const u8;
        fn _dyld_get_image_vmaddr_slide(index: u32) -> isize;
    }

    const MH_MAGIC_64: u32 = 0xfeed_facf;
    const LC_SEGMENT_64: u32 = 0x19;
    const LC_SYMTAB: u32 = 0x2;
    const N_STAB: u8 = 0xe0;
    const N_TYPE: u8 = 0x0e;
    const N_SECT: u8 = 0x0e;

    fn u32_at(p: *const u8, off: usize) -> u32 {
        // SAFETY: callers stay inside the mapped header and load commands.
        unsafe { p.add(off).cast::<u32>().read_unaligned() }
    }

    fn u64_at(p: *const u8, off: usize) -> u64 {
        // SAFETY: as above.
        unsafe { p.add(off).cast::<u64>().read_unaligned() }
    }

    /// The main executable's function symbols, by address, with their raw names (without the
    /// leading underscore macOS adds).
    pub(super) fn table() -> &'static [(usize, &'static [u8])] {
        static TABLE: OnceLock<Vec<(usize, &'static [u8])>> = OnceLock::new();
        TABLE.get_or_init(|| read().unwrap_or_default())
    }

    fn read() -> Option<Vec<(usize, &'static [u8])>> {
        // SAFETY: image 0 is the main executable, mapped for the life of the process.
        let (header, slide) = unsafe { (_dyld_get_image_header(0), _dyld_get_image_vmaddr_slide(0)) };
        if header.is_null() || u32_at(header, 0) != MH_MAGIC_64 {
            return None;
        }
        let ncmds = u32_at(header, 16) as usize;
        let mut at = 32;
        let (mut linkedit, mut symtab) = (None, None);
        for _ in 0..ncmds {
            let (cmd, size) = (u32_at(header, at), u32_at(header, at + 4) as usize);
            if cmd == LC_SEGMENT_64 {
                // SAFETY: segname is 16 bytes at offset 8 of the command.
                let name = unsafe { std::slice::from_raw_parts(header.add(at + 8), 16) };
                if name.starts_with(b"__LINKEDIT\0") {
                    linkedit = Some((u64_at(header, at + 24), u64_at(header, at + 40)));
                }
            } else if cmd == LC_SYMTAB {
                symtab = Some((u32_at(header, at + 8), u32_at(header, at + 12), u32_at(header, at + 16), u32_at(header, at + 20)));
            }
            at += size;
        }
        let ((vmaddr, fileoff), (symoff, nsyms, stroff, strsize)) = (linkedit?, symtab?);
        let base = (vmaddr as isize + slide) as usize - fileoff as usize;
        let syms = (base + symoff as usize) as *const u8;
        let strs = (base + stroff as usize) as *const u8;
        let mut out = Vec::with_capacity(nsyms as usize);
        for i in 0..nsyms as usize {
            let e = i * 16;
            let strx = u32_at(syms, e) as usize;
            // SAFETY: inside the symbol table.
            let kind = unsafe { *syms.add(e + 4) };
            if kind & N_STAB != 0 || kind & N_TYPE != N_SECT || strx >= strsize as usize {
                continue;
            }
            let value = u64_at(syms, e + 8);
            // SAFETY: names are NUL-terminated inside the string table, mapped for good.
            let name = unsafe { std::ffi::CStr::from_ptr(strs.add(strx).cast()) }.to_bytes();
            let name = name.strip_prefix(b"_").unwrap_or(name);
            out.push(((value as isize + slide) as usize, name));
        }
        out.sort_unstable_by_key(|e| e.0);
        Some(out)
    }
}

/// A Rust symbol turned back into its path (`victory_gpu::list::draw_indexed`, generic
/// arguments shown as `::<...>`), or `None` if it is not one.
pub fn demangle(raw: &[u8]) -> Option<String> {
    if let Some(v0) = raw.strip_prefix(b"_R") {
        let mut p = V0 { s: v0, i: 0, depth: 0 };
        if p.peek()?.is_ascii_digit() {
            p.decimal()?;
        }
        return p.path();
    }
    let legacy = raw.strip_prefix(b"_ZN")?;
    let mut parts = Vec::new();
    let mut i = 0;
    while i < legacy.len() && legacy[i] != b'E' {
        let start = i;
        while i < legacy.len() && legacy[i].is_ascii_digit() {
            i += 1;
        }
        let n: usize = std::str::from_utf8(&legacy[start..i]).ok()?.parse().ok()?;
        let part = std::str::from_utf8(legacy.get(i..i + n)?).ok()?;
        i += n;
        // The trailing hash.
        if !(part.len() == 17 && part.starts_with('h') && part[1..].bytes().all(|b| b.is_ascii_hexdigit())) {
            parts.push(part.replace("$LT$", "<").replace("$GT$", ">").replace("$u20$", " ").replace("..", "::"));
        }
    }
    Some(parts.join("::"))
}

/// The v0 grammar (rustc's `symbol-mangling-version=v0`), enough to print paths: crate roots,
/// nested paths, impls, generic arguments and the types and constants inside them, back
/// references.
struct V0<'a> {
    s: &'a [u8],
    i: usize,
    depth: u32,
}

impl V0<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let c = self.peek()?;
        self.i += 1;
        Some(c)
    }

    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn decimal(&mut self) -> Option<usize> {
        let start = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        std::str::from_utf8(&self.s[start..self.i]).ok()?.parse().ok()
    }

    fn base62(&mut self) -> Option<u64> {
        if self.eat(b'_') {
            return Some(0);
        }
        let mut v: u64 = 0;
        loop {
            let c = self.next()?;
            let d = match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'z' => c - b'a' + 10,
                b'A'..=b'Z' => c - b'A' + 36,
                b'_' => return v.checked_add(1),
                _ => return None,
            };
            v = v.checked_mul(62)?.checked_add(u64::from(d))?;
        }
    }

    /// `s<base62>`, a disambiguator, skipped.
    fn disambiguator(&mut self) -> Option<()> {
        if self.eat(b's') {
            self.base62()?;
        }
        Some(())
    }

    fn ident(&mut self) -> Option<String> {
        self.disambiguator()?;
        let _punycode = self.eat(b'u');
        let n = self.decimal()?;
        self.eat(b'_');
        let bytes = self.s.get(self.i..self.i + n)?;
        self.i += n;
        Some(String::from_utf8_lossy(bytes).into_owned())
    }

    fn backref<T>(&mut self, f: impl FnOnce(&mut Self) -> Option<T>) -> Option<T> {
        let at = self.base62()? as usize;
        if at >= self.i {
            return None;
        }
        let back = std::mem::replace(&mut self.i, at);
        let r = f(self);
        self.i = back;
        r
    }

    fn deeper(&mut self) -> Option<()> {
        self.depth += 1;
        (self.depth < 300).then_some(())
    }

    fn path(&mut self) -> Option<String> {
        self.deeper()?;
        let out = match self.next()? {
            b'C' => self.ident()?,
            b'M' => {
                self.disambiguator()?;
                self.path()?;
                format!("<{}>", self.ty()?)
            }
            b'X' => {
                self.disambiguator()?;
                self.path()?;
                let t = self.ty()?;
                format!("<{t} as {}>", self.path()?)
            }
            b'Y' => {
                let t = self.ty()?;
                format!("<{t} as {}>", self.path()?)
            }
            b'N' => {
                let ns = self.next()?;
                let parent = self.path()?;
                let id = self.ident()?;
                match ns {
                    b'C' => format!("{parent}::{{closure}}"),
                    b'S' => format!("{parent}::{{shim}}"),
                    _ if id.is_empty() => parent,
                    _ => format!("{parent}::{id}"),
                }
            }
            b'I' => {
                let p = self.path()?;
                let mut args = Vec::new();
                while !self.eat(b'E') {
                    args.push(self.generic_arg()?);
                }
                format!("{p}::<{}>", args.join(", "))
            }
            b'B' => self.backref(|p| p.path())?,
            _ => return None,
        };
        self.depth -= 1;
        Some(out)
    }

    fn generic_arg(&mut self) -> Option<String> {
        if self.eat(b'L') {
            self.base62()?;
            Some("'_".into())
        } else if self.eat(b'K') {
            self.konst()
        } else {
            self.ty()
        }
    }

    fn konst(&mut self) -> Option<String> {
        if self.eat(b'p') {
            return Some("_".into());
        }
        if self.eat(b'B') {
            return self.backref(|p| p.konst());
        }
        let t = self.next()?;
        let negative = self.eat(b'n');
        let start = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_hexdigit()) {
            self.i += 1;
        }
        let hex = std::str::from_utf8(&self.s[start..self.i]).ok()?;
        if !self.eat(b'_') {
            return None;
        }
        let v = if hex.is_empty() { 0 } else { u128::from_str_radix(hex, 16).ok()? };
        Some(match t {
            b'b' => (v != 0).to_string(),
            b'c' => char::from_u32(v as u32).map_or_else(|| format!("{v:#x}"), |c| format!("{c:?}")),
            _ if negative => format!("-{v}"),
            _ => v.to_string(),
        })
    }

    fn ty(&mut self) -> Option<String> {
        self.deeper()?;
        let c = self.peek()?;
        let basic = match c {
            b'a' => "i8",
            b'b' => "bool",
            b'c' => "char",
            b'd' => "f64",
            b'e' => "str",
            b'f' => "f32",
            b'h' => "u8",
            b'i' => "isize",
            b'j' => "usize",
            b'l' => "i32",
            b'm' => "u32",
            b'n' => "i128",
            b'o' => "u128",
            b's' => "i16",
            b't' => "u16",
            b'u' => "()",
            b'v' => "...",
            b'x' => "i64",
            b'y' => "u64",
            b'z' => "!",
            b'p' => "_",
            _ => "",
        };
        let out = if !basic.is_empty() {
            self.i += 1;
            basic.to_string()
        } else {
            match c {
                b'A' => {
                    self.i += 1;
                    let t = self.ty()?;
                    format!("[{t}; {}]", self.konst()?)
                }
                b'S' => {
                    self.i += 1;
                    format!("[{}]", self.ty()?)
                }
                b'T' => {
                    self.i += 1;
                    let mut ts = Vec::new();
                    while !self.eat(b'E') {
                        ts.push(self.ty()?);
                    }
                    format!("({})", ts.join(", "))
                }
                b'R' | b'Q' => {
                    self.i += 1;
                    if self.eat(b'L') {
                        self.base62()?;
                    }
                    format!("&{}{}", if c == b'Q' { "mut " } else { "" }, self.ty()?)
                }
                b'P' | b'O' => {
                    self.i += 1;
                    format!("*{} {}", if c == b'O' { "mut" } else { "const" }, self.ty()?)
                }
                b'F' => {
                    self.i += 1;
                    if self.eat(b'G') {
                        self.base62()?;
                    }
                    self.eat(b'U');
                    if self.eat(b'K') && !self.eat(b'C') {
                        self.eat(b'u');
                        let n = self.decimal()?;
                        self.eat(b'_');
                        self.i += n;
                    }
                    let mut args = Vec::new();
                    while !self.eat(b'E') {
                        args.push(self.ty()?);
                    }
                    let ret = self.ty()?;
                    format!("fn({}) -> {ret}", args.join(", "))
                }
                b'D' => {
                    self.i += 1;
                    if self.eat(b'G') {
                        self.base62()?;
                    }
                    let mut traits = Vec::new();
                    while !self.eat(b'E') {
                        traits.push(self.path()?);
                        while self.eat(b'p') {
                            self.ident()?;
                            self.ty()?;
                        }
                    }
                    if !self.eat(b'L') {
                        return None;
                    }
                    self.base62()?;
                    format!("dyn {}", traits.join(" + "))
                }
                b'B' => {
                    self.i += 1;
                    self.backref(|p| p.ty())?
                }
                _ => self.path()?,
            }
        };
        self.depth -= 1;
        Some(out)
    }
}
