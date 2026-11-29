//! Counts the distinct (hardware register field, value) pairs `s_setreg_imm32_b32`,
//! `s_setreg_b32`, `s_denorm_mode` and `s_round_mode` set in a corpus folder's programs:
//! `setreg <folder>`. Game data: keep the output outside the repo.

use std::collections::BTreeMap;
use victory_shader::gfx10::Fields;

fn main() {
    let dir = std::env::args().nth(1).expect("usage: setreg <folder>");
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut programs = 0;
    for e in std::fs::read_dir(&dir).unwrap().flatten() {
        let Ok(bytes) = std::fs::read(e.path()) else { continue };
        let Ok(p) = victory_gfx10_interp::container_program(&bytes) else { continue };
        let mode = victory_gfx10_interp::container_mode(&bytes).map(|m| format!("{:#x}", m.0)).unwrap_or("none".into());
        *seen.entry(format!("{:?} initial MODE {mode}", p.stage)).or_default() += 1;
        let Ok(list) = victory_shader::gfx10::decode(&p.code) else { continue };
        programs += 1;
        for i in list {
            let name = i.name().unwrap_or("");
            if !matches!(name, "s_setreg_imm32_b32" | "s_setreg_b32" | "s_denorm_mode" | "s_round_mode") {
                continue;
            }
            let key = match i.fields(p.wave64) {
                Fields::Sop { imm: Some(imm), src, .. } => {
                    let (id, off, size) = (imm & 0x3F, imm >> 6 & 0x1F, (imm >> 11 & 0x1F) + 1);
                    format!("{:?} {name} hwreg({id}, {off}, {size}) {:?}", p.stage, src.first())
                }
                Fields::Sopp { imm } => format!("{:?} {name} {imm:#x}", p.stage),
                f => format!("{name} {f:?}"),
            };
            *seen.entry(key).or_default() += 1;
        }
    }
    for (k, n) in seen {
        println!("{n}\t{k}");
    }
    eprintln!("{programs} programs");
}
