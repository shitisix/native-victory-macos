//! Replacing bytes of a mapped title image before its code runs.

/// Writes `replacement` at `base + rva` if `original` is what is there, and says whether it did.
/// The page keeps the protection it had. Meant for the time before any title code has run: the
/// bytes are not yet translated by Rosetta, and no thread is in them.
///
/// # Safety
/// `base + rva .. + original.len()` must lie in an image this process mapped.
pub unsafe fn patch_code(base: usize, rva: u32, original: &[u8], replacement: &[u8]) -> bool {
    unsafe extern "C" {
        fn mprotect(addr: *mut std::ffi::c_void, len: usize, prot: i32) -> i32;
    }
    if original.len() != replacement.len() || original.is_empty() {
        return false;
    }
    let at = base + rva as usize;
    // SAFETY: the caller's range is mapped and readable (image code).
    let there = unsafe { std::slice::from_raw_parts(at as *const u8, original.len()) };
    if there != original {
        return false;
    }
    // Whole 16 KiB pages (the kernel's on Apple Silicon), covering a patch that crosses one.
    const PAGE: usize = 0x4000;
    let start = at & !(PAGE - 1);
    let len = (at + original.len() - start).div_ceil(PAGE) * PAGE;
    const READ: i32 = 1;
    const WRITE: i32 = 2;
    const EXEC: i32 = 4;
    // SAFETY: the image's own pages; write access only while the bytes are replaced.
    unsafe {
        if mprotect(start as *mut _, len, READ | WRITE) != 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(replacement.as_ptr(), at as *mut u8, replacement.len());
        mprotect(start as *mut _, len, READ | EXEC) == 0
    }
}

/// Writes each `(rva, original, replacement)` of `patches`, all of them or none: every original is
/// compared before any is written. `Err` carries the RVA of the first site whose bytes are not the
/// original (or whose lengths differ), or of the one that could not be written; on a mismatch
/// nothing has been written.
///
/// # Safety
/// As [`patch_code`], for every site.
pub unsafe fn patch_all(base: usize, patches: &[(u32, &[u8], &[u8])]) -> Result<(), u32> {
    for &(rva, original, replacement) in patches {
        // SAFETY: the caller's range is mapped and readable (image code).
        let there = unsafe { std::slice::from_raw_parts((base + rva as usize) as *const u8, original.len()) };
        if original.is_empty() || original.len() != replacement.len() || there != original {
            return Err(rva);
        }
    }
    for &(rva, original, replacement) in patches {
        // SAFETY: the caller's promise.
        if !unsafe { patch_code(base, rva, original, replacement) } {
            return Err(rva);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn bytes_are_replaced_only_where_the_original_is_found() {
        unsafe extern "C" {
            fn mmap(a: *mut std::ffi::c_void, l: usize, p: i32, f: i32, fd: i32, o: i64) -> *mut std::ffi::c_void;
            fn munmap(a: *mut std::ffi::c_void, l: usize) -> i32;
        }
        const LEN: usize = 0x8000;
        // SAFETY: an anonymous private mapping of our own (MAP_PRIVATE | MAP_ANON), read and execute.
        let base = unsafe { mmap(std::ptr::null_mut(), LEN, 3, 0x1002, -1, 0) } as usize;
        assert_ne!(base, usize::MAX);
        // SAFETY: our mapping, still writable.
        unsafe { std::ptr::copy_nonoverlapping([0x74u8, 0x04].as_ptr(), (base + 0x3fff) as *mut u8, 2) };
        // SAFETY: within the mapping; the patch crosses a page boundary.
        unsafe {
            assert!(!super::patch_code(base, 0x3fff, &[0x73, 0x2e], &[0x66, 0x90]));
            assert_eq!(*((base + 0x3fff) as *const u8), 0x74);
            assert!(super::patch_code(base, 0x3fff, &[0x74, 0x04], &[0x66, 0x90]));
            assert_eq!(std::slice::from_raw_parts((base + 0x3fff) as *const u8, 2), &[0x66, 0x90]);
            assert!(!super::patch_code(base, 0x3fff, &[0x74], &[0x66, 0x90]));
            munmap(base as *mut _, LEN);
        }
    }

    #[test]
    fn a_group_is_written_only_where_every_original_is_found() {
        unsafe extern "C" {
            fn mmap(a: *mut std::ffi::c_void, l: usize, p: i32, f: i32, fd: i32, o: i64) -> *mut std::ffi::c_void;
            fn munmap(a: *mut std::ffi::c_void, l: usize) -> i32;
        }
        const LEN: usize = 0x8000;
        // SAFETY: an anonymous private mapping of our own, read and write.
        let base = unsafe { mmap(std::ptr::null_mut(), LEN, 3, 0x1002, -1, 0) } as usize;
        assert_ne!(base, usize::MAX);
        // SAFETY: inside our mapping, which stays readable.
        let read = |at: usize, n: usize| unsafe { std::slice::from_raw_parts((base + at) as *const u8, n).to_vec() };
        // SAFETY: our mapping, still writable; then within it.
        unsafe {
            std::ptr::copy_nonoverlapping([0x76u8, 0x01, 0xcc].as_ptr(), (base + 0x100) as *mut u8, 3);
            std::ptr::copy_nonoverlapping([0xab, 0xaa, 0x2a, 0x3f].as_ptr(), (base + 0x5000) as *mut u8, 4);
            // The second site holds other bytes: neither is written.
            let wrong: [(u32, &[u8], &[u8]); 2] =
                [(0x100, &[0x76, 0x01, 0xcc], &[0xeb, 0x01, 0xcc]), (0x5000, &[0xab, 0xaa, 0x2a, 0x40], &[0, 0, 0, 0x3f])];
            assert_eq!(super::patch_all(base, &wrong), Err(0x5000));
            assert_eq!(read(0x100, 3), [0x76, 0x01, 0xcc]);
            assert_eq!(read(0x5000, 4), [0xab, 0xaa, 0x2a, 0x3f]);
            // Lengths that differ are refused before anything is written.
            let short: [(u32, &[u8], &[u8]); 2] =
                [(0x100, &[0x76, 0x01, 0xcc], &[0xeb, 0x01, 0xcc]), (0x5000, &[0xab, 0xaa, 0x2a, 0x3f], &[0])];
            assert_eq!(super::patch_all(base, &short), Err(0x5000));
            assert_eq!(read(0x100, 3), [0x76, 0x01, 0xcc]);
            // Both as expected: both written.
            let right: [(u32, &[u8], &[u8]); 2] =
                [(0x100, &[0x76, 0x01, 0xcc], &[0xeb, 0x01, 0xcc]), (0x5000, &[0xab, 0xaa, 0x2a, 0x3f], &[0, 0, 0, 0x3f])];
            assert_eq!(super::patch_all(base, &right), Ok(()));
            assert_eq!(read(0x100, 3), [0xeb, 0x01, 0xcc]);
            assert_eq!(read(0x5000, 4), [0, 0, 0, 0x3f]);
            // Already written: the originals are gone, nothing is written again.
            assert_eq!(super::patch_all(base, &right), Err(0x100));
            munmap(base as *mut _, LEN);
        }
    }
}
