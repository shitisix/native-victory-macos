//! Opcode census of a corpus folder's programs of one stage: `census <folder> <prefix>` prints
//! `count \t programs \t opcode` sorted by programs. Game data: keep the output outside the repo.

use std::collections::{BTreeMap, BTreeSet};

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().expect("usage: census <folder> <prefix>");
    let prefix = args.next().unwrap_or_else(|| "compute_".into());
    let mut uses: BTreeMap<String, (usize, BTreeSet<usize>)> = BTreeMap::new();
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .expect("folder")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(&prefix) && n.ends_with(".bin"))
        .collect();
    names.sort();
    let mut failed = 0;
    for (i, n) in names.iter().enumerate() {
        let bytes = std::fs::read(format!("{dir}/{n}")).expect("readable");
        let Some(code) = victory_gfx10_interp::container_program(&bytes).ok() else {
            failed += 1;
            continue;
        };
        let Ok(list) = victory_shader::gfx10::decode(&code.code) else {
            failed += 1;
            continue;
        };
        for inst in list {
            let name = inst.name().map(str::to_string).unwrap_or_else(|| format!("?{:?}:{}", inst.encoding, inst.opcode));
            let e = uses.entry(name).or_default();
            e.0 += 1;
            e.1.insert(i);
        }
    }
    let mut rows: Vec<_> = uses.into_iter().collect();
    rows.sort_by_key(|(_, (_, p))| std::cmp::Reverse(p.len()));
    for (name, (count, programs)) in rows {
        println!("{count}\t{}\t{name}", programs.len());
    }
    eprintln!("{} programs, {failed} unreadable", names.len());
}
