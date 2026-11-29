// The macOS host runs an x86-64 title under Rosetta. The default `__PAGEZERO`
// of an x86-64 executable is 4 GiB: the whole range below it is then
// unmappable, yet the title's 32-bit `XMemAlloc` / `XMemVirtualAlloc`
// addresses (and anything it keeps in a `u32`) must come from there. Shrink
// it to one page so the low 4 GiB can be reserved. Null still faults.
fn main() {
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if os == "macos" && arch == "x86_64" {
        println!("cargo:rustc-link-arg-bins=-Wl,-pagezero_size,0x1000");
    }
    commit();
}

/// `VICTORY_COMMIT`: the short hash of the commit being built, for the statistics overlay
/// (read at build time; nothing runs git when the host runs). Rebuilt when HEAD or its branch
/// moves. Absent outside a git checkout.
fn commit() {
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
    };
    let Some(hash) = git(&["rev-parse", "--short=8", "HEAD"]) else { return };
    println!("cargo:rustc-env=VICTORY_COMMIT={hash}");
    // HEAD itself (a worktree has its own), the branch it names, and packed refs.
    let mut watched = vec![git(&["rev-parse", "--git-path", "HEAD"])];
    if let Some(branch) = git(&["symbolic-ref", "-q", "HEAD"]) {
        watched.push(git(&["rev-parse", "--git-path", &branch]));
    }
    watched.push(git(&["rev-parse", "--git-path", "packed-refs"]));
    for path in watched.into_iter().flatten() {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
