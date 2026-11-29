//! Prints a container's program: stage, wave size, dispatch settings, root layout, the
//! resources it reads, then its disassembly. `inspect <container>`. Game data: keep the
//! output outside the repo.

fn main() {
    let path = std::env::args().nth(1).expect("usage: inspect <container>");
    let bytes = std::fs::read(&path).expect("readable");
    let p = victory_gfx10_interp::container_program(&bytes).expect("a program");
    println!("stage {:?} wave64 {} vgprs {}", p.stage, p.wave64, p.vgprs);
    println!("io {:?}", p.io);
    for l in &p.layout {
        println!("layout {l:?}");
    }
    for u in &p.used {
        println!("used {u:?}");
    }
    for i in victory_shader::gfx10::decode(&p.code).expect("decodes") {
        println!("{:04x}: {}", i.offset, i.text(p.wave64));
    }
}
