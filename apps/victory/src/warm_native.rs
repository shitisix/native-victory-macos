//! The native host's warm-up (`translate --cache` on macOS): every distinct shader container
//! found under the paths goes through the translation cache a native run reads
//! (`<cache>/native-shaders`), by the same code and with the same options
//! (`victory_gpu::native::shaders::translate`), so a run finds it translated or refused.
//! It is run before the title, after a change to the translator: the run then has no
//! translation left to do while the title loads or in its first world frame.
//!
//! Each translated container is also converted to its Metal library through the library cache a
//! run reads (`<cache>/native-shaders/<build>/metal`), on the same threads
//! (`VICTORY_WARM_LIBRARIES=0`: translations only, as before): a cold world entry converted some
//! 2,000 libraries while it bound its pipelines. Pipeline states depend on a draw's state, so
//! they are not made from the containers alone: the list of pipelines runs made is, last
//! (`victory_gpu::native::pipeline_list`; the archive it fills is the GPU's own, so this part is
//! for the Mac that runs the title).

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;

use crate::shader::{MAX_FILE, sources};
use victory_gpu::native::shaders::LibraryWarmup;

pub fn warm(paths: Vec<PathBuf>, jobs: Option<usize>) -> Result<()> {
    let paths = crate::default_paths(paths)?;
    let dir = victory_core::Config::load()?.cache_subdir("native-shaders")?;
    victory_gpu::shader_cache::use_native_cache(dir.clone());
    let libraries = libraries()?;
    let threads =
        jobs.unwrap_or_else(|| victory_platform::cpu::parallelism().unwrap_or(4));
    let started = std::time::Instant::now();
    let seen = Mutex::new(HashSet::new());
    // Containers translated (or found in the cache), refused, and refused by the converter.
    let counts = [const { AtomicUsize::new(0) }; 3];
    // One container through the cache, unless an earlier one had the same bytes.
    let one = |bytes: &[u8]| {
        // As the title passes it: the container's own size (a raw source runs on to the end of
        // the file).
        let size = bytes
            .get(0x18..0x1c)
            .map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4")) as usize);
        let container = &bytes[..size.min(bytes.len())];
        let new = seen
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(blake3::hash(container));
        if new {
            let made = victory_gpu::native::shaders::translate(container);
            counts[usize::from(made.is_err())].fetch_add(1, Ordering::Relaxed);
            if let (Ok(shader), Some(l)) = (&made, &libraries)
                && l.warm(shader).is_err()
            {
                counts[2].fetch_add(1, Ordering::Relaxed);
            }
        }
    };
    let files: Vec<PathBuf> = paths
        .iter()
        .flat_map(|root| walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok))
        .filter(|e| e.file_type().is_file() && e.metadata().map_or(0, |m| m.len()) <= MAX_FILE)
        .map(|e| e.into_path())
        .collect();
    // Files of one container (a dumped corpus) across the threads, each read by the thread that
    // takes it: per file, as before, they ran one at a time. Files of several (packs, the
    // executable) are left for after, each with its containers across the threads.
    let packs = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.min(files.len()) {
            s.spawn(|| {
                while let Some(path) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Ok(data) = std::fs::read(path) else { continue };
                    let jobs = sources(&data);
                    match &jobs[..] {
                        [] => {}
                        [job] => {
                            if let Some(bytes) = job.bytes() {
                                one(&bytes);
                            }
                        }
                        _ => packs.lock().unwrap_or_else(|e| e.into_inner()).push(path.clone()),
                    }
                }
            });
        }
    });
    let mut packs = packs.into_inner().unwrap_or_else(|e| e.into_inner());
    packs.sort();
    for path in &packs {
        let Ok(data) = std::fs::read(path) else {
            continue;
        };
        let jobs = sources(&data);
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads.min(jobs.len()) {
                s.spawn(|| {
                    while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        if let Some(bytes) = job.bytes() {
                            one(&bytes);
                        }
                    }
                });
            }
        });
    }
    let (cached, translated) = victory_gpu::shader_cache::counts();
    println!(
        "native shader cache {}: {} containers ready, {} refused ({} were cached, {} translated now) in {:.1} s on {} threads",
        dir.display(),
        counts[0].load(Ordering::Relaxed),
        counts[1].load(Ordering::Relaxed),
        cached,
        translated,
        started.elapsed().as_secs_f32(),
        threads,
    );
    // The pipelines runs made (`pipeline_list`), from the same containers.
    match victory_gpu::native::pipeline_list::rebuild_from(&paths, threads) {
        Ok(Some((listed, r))) => println!(
            "pipeline list: {} of {listed} pipelines made, {} skipped (a shader not in the corpus or refused), {} failed, in {:.1} s on {threads} threads",
            r.made, r.skipped, r.failed, r.seconds
        ),
        Ok(None) => println!("pipeline list: none yet (a run writes it)"),
        Err(e) => println!("pipeline list: not made: {e}"),
    }
    if libraries.is_some() {
        let (cached, converted) = LibraryWarmup::counts();
        println!(
            "metal libraries: {converted} converted now, {cached} were cached, {} refused by the converter",
            counts[2].load(Ordering::Relaxed)
        );
    }
    Ok(())
}

/// The converter the libraries are made with; `None` with `VICTORY_WARM_LIBRARIES=0`.
fn libraries() -> Result<Option<LibraryWarmup>> {
    if std::env::var_os("VICTORY_WARM_LIBRARIES").is_some_and(|v| v == "0") {
        return Ok(None);
    }
    LibraryWarmup::quiet();
    Ok(Some(LibraryWarmup::open().map_err(anyhow::Error::msg)?))
}
