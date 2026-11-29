//! Judges dispatches taken out of a replayed frame (`victory replay --oracle-extract`): the GFX10
//! reference interpreter against the translation in the default and 32-lane modes, each from the
//! frame's real inputs (`capture::snapshot`). Ignored by default:
//! `VICTORY_ORACLE_SNAPSHOTS=<folder of .snap> VICTORY_ORACLE_OUT=<tsv> cargo test --release -p
//! victory-gpu --lib oracle_snapshots -- --ignored --nocapture` (optionally
//! `VICTORY_ORACLE_LIST=<hash>,...`). The snapshots are game data: outside any repo.

use super::addr_tests::title;
use crate::native::capture::snapshot;

#[test]
#[ignore]
fn oracle_snapshots() {
    let Ok(dir) = std::env::var("VICTORY_ORACLE_SNAPSHOTS") else { return };
    // The judge's textures are its own, never a title's depth plane: no depth twins (whose lookup
    // reads the view's resource as a title object, and the judge's keys are not).
    // SAFETY: before any other thread of this test reads the environment.
    unsafe { std::env::set_var("VICTORY_DEPTH_TWINS", "0") };
    let out = std::env::var("VICTORY_ORACLE_OUT").expect("VICTORY_ORACLE_OUT");
    let only: Option<Vec<String>> = std::env::var("VICTORY_ORACLE_LIST").ok().map(|l| l.split(',').map(|h| h.trim().to_ascii_lowercase()).collect());
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "snap")).collect();
    names.sort();
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&out).unwrap();
    for path in names {
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        if only.as_ref().is_some_and(|o| !o.iter().any(|h| stem.starts_with(h))) {
            continue;
        }
        let snap = match snapshot::load(&path) {
            Ok(s) => s,
            Err(e) => {
                writeln!(f, "{stem}\t-\t-\tHARNESS\tunreadable: {e}").unwrap();
                continue;
            }
        };
        let Some(mut t) = title() else { return };
        let lines = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| snapshot::judge(&snap, &mut t)))
            .unwrap_or_else(|_| vec![format!("{}\t{}\t-\tHARNESS\tpanic", snap.hash, snap.nth)]);
        for l in lines {
            println!("{l}");
            writeln!(f, "{l}").unwrap();
        }
    }
}

/// The judge's plumbing on a snapshot made by hand around a corpus container
/// (`VICTORY_ORACLE_CONTAINER`, one with four buffer entries in table 0 as b22a16a178976e1b has:
/// three typed RGBA16F UAVs and a constant buffer), saved and loaded again. Prints the lines.
#[test]
#[ignore]
fn oracle_snapshot_by_hand() {
    use snapshot::{Entry, Snapshot};
    let Ok(path) = std::env::var("VICTORY_ORACLE_CONTAINER") else { return };
    let container = std::fs::read(path).unwrap();
    let base = 0x40_0000_0000u64;
    let size = 1u32 << 20;
    let typed = |k: u64, unordered| (k as u32, Entry::Buffer { addr: base + k * u64::from(size), size, stride: 8, typed: Some(victory_backend::resources::Format::Rgba16Float), unordered });
    let mut cb = vec![0u8; size as usize];
    for (k, w) in [0u32, 0, 0, 0, 1, 256, 16, 0].iter().enumerate() {
        cb[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
    }
    let data: Vec<u8> = (0..3 * size as usize).map(|i| if i % 2 == 1 { 0x3C } else { (i / 2 % 7) as u8 }).collect();
    let snap = Snapshot {
        hash: "byhand".into(),
        nth: 1,
        container: crate::native::capture::wire::Bytes(container),
        groups: [4, 1, 1],
        threads: [0; 3],
        constants: vec![],
        views: vec![],
        tables: vec![(0, false, vec![typed(0, true), typed(1, true), typed(2, true), (3, Entry::Buffer { addr: base + 3 * u64::from(size), size, stride: 4, typed: None, unordered: false })])],
        memory: vec![(base, crate::native::capture::wire::Bytes(data)), (base + 3 * u64::from(size), crate::native::capture::wire::Bytes(cb))],
        refused: false,
        note: String::new(),
    };
    let dir = std::env::var("VICTORY_ORACLE_OUT").expect("VICTORY_ORACLE_OUT a folder");
    let at = std::path::Path::new(&dir).join("byhand.snap");
    snapshot::save(&snap, &at).unwrap();
    let back = snapshot::load(&at).unwrap();
    assert_eq!(back, snap);
    let Some(mut t) = title() else { return };
    for l in snapshot::judge(&back, &mut t) {
        println!("{l}");
    }
}

/// The console program of a snapshot, disassembled (`VICTORY_ORACLE_SNAP=<file.snap>`), for
/// triage: one instruction a line, its offset first (the pcs the verdicts name).
#[test]
#[ignore]
fn oracle_snapshot_asm() {
    let Ok(path) = std::env::var("VICTORY_ORACLE_SNAP") else { return };
    let snap = snapshot::load(std::path::Path::new(&path)).unwrap();
    let c = victory_shader::Container::parse(&snap.container.0).unwrap();
    let part = c.part(victory_shader::FourCC::DXIL).or(c.part(victory_shader::FourCC::ACCC)).unwrap();
    for n in victory_shader::native::native_programs(part.data).unwrap() {
        println!("# {:?} wave64={} io={:?}", n.stage, n.wave64, n.io);
        for i in victory_shader::gfx10::decode(&n.patched_code()).unwrap() {
            println!("{:04x}: {}", i.offset, i.text(n.wave64));
        }
    }
}
