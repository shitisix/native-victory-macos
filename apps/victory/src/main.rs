//! `victory`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod census;
mod inspect;
#[cfg(target_os = "macos")]
mod native_arch;
#[cfg(target_os = "macos")]
mod native_run;
#[cfg(windows)]
mod prebuild;
mod run;
mod shader;
#[cfg(windows)]
mod translate;
#[cfg(target_os = "macos")]
mod warm_check;
#[cfg(target_os = "macos")]
mod warm_native;
#[cfg(target_os = "macos")]
mod window;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "victory",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// game and test-title directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout. Shader packs
    /// among the paths are listed last, their stages named from the
    /// containers found.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found (and per pack pipeline).
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
        /// Instead list the effects of shader databases: technique, pass,
        /// shaders (name, container hash, engine hash) and pass state.
        #[arg(long)]
        effects: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`VICTORY_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader. With
        /// `--cache`: then make every pipeline of the title's shader pack
        /// into the host pipeline library `run` reads (on this GPU and
        /// driver; a second time only what is not there yet).
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
        /// Only translate into the shader cache `run` reads (the warm-up):
        /// every container found, once, nothing else checked or listed
        /// (with `--pipelines`, then the shader pack's pipelines).
        #[arg(long, conflicts_with_all = ["validate", "list"])]
        cache: bool,
        /// With `--cache` on macOS: the pre-flight check before a game run. Every container is
        /// translated as a run would (the environment's `VICTORY_*` translation switches
        /// apply), each compute program is converted by Metal Shader Converter and built into
        /// a Metal pipeline, each pair of `--pairs` into a mesh pipeline; prints one table
        /// (refusals, converter and Metal failures by reason, slowest containers, wall time).
        #[arg(long, requires = "cache")]
        check: bool,
        /// With `--check`: mesh and pixel pairs to build, one `mesh <hash> pixel <hash>` a line
        /// (`tools/macos/mesh-pairs.sh <run log>` extracts them).
        #[arg(long, requires = "check")]
        pairs: Option<PathBuf>,
        /// With `--check`: a file `--save` wrote; exit non-zero when anything that translated
        /// or built there does not now.
        #[arg(long, requires = "check")]
        baseline: Option<PathBuf>,
        /// With `--check`: write each container's and pair's outcome here (a baseline).
        #[arg(long, requires = "check")]
        save: Option<PathBuf>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// macOS native host: load and bind, print every import as served
        /// or stubbed, and exit without running the entry point.
        #[arg(long, conflicts_with = "execute")]
        list_imports: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// macOS native host: no window; frames are presented to an offscreen layer.
        #[arg(long)]
        headless: bool,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the resolved configuration and check it.
    Config,
    /// macOS: run a frame captured with `VICTORY_CAPTURE_FRAME` again, with this build's
    /// translator and host, and write its targets and `result.tsv`.
    Replay {
        /// The capture's folder (`capture-<present>`), or a `result.tsv` with `--compare`.
        dir: PathBuf,
        /// Where the images and `result.tsv` go (default: `<dir>/replay`).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Instead compare this `result.tsv` (the new one) with `dir` (the baseline's).
        #[arg(long)]
        compare: Option<PathBuf>,
        /// Also apply what changed in memory while each execution ran in the capture (the
        /// capture's own GPU results: the frame's inputs exactly, masking the replay's own).
        #[arg(long)]
        apply_post: bool,
        /// Replays to run (the first makes the pipelines; the time of each is printed).
        #[arg(long, default_value_t = 1)]
        times: u32,
        /// Compare every GPU texture with the capture after each execution, and name the first
        /// that leaves it (`first_divergence`; slower).
        #[arg(long)]
        per_execution: bool,
        /// Before the frame runs, set every GPU texture it writes to 0xab bytes: a change that
        /// drops a writer then shows, instead of its readers reading the previous frame's values
        /// (which the capture restores). Use it for the baseline and the changed run alike.
        #[arg(long)]
        scrub_written: bool,
        /// Judge the `n`th dispatch of compute program `<hash>` (16 hex digits) with the GFX10
        /// reference interpreter on the frame's inputs at that point, in the default and 32-lane
        /// modes, and stop there: `<hash>[:<n>]` (`oracle.tsv` in the output folder).
        #[arg(long)]
        oracle: Option<String>,
        /// Take the inputs of the first dispatch of each compute program listed in this file (16
        /// hex digits a line) into `--oracle-out`, in one pass, and stop when all are taken: what
        /// `oracle_snapshots` (a victory-gpu test) judges without the frame.
        #[arg(long)]
        oracle_extract: Option<PathBuf>,
        #[arg(long)]
        oracle_out: Option<PathBuf>,
        /// Run the frame this many times, each after the last (2: what the frame reads from the
        /// frame before is the replay's own first pass, not the capture's).
        #[arg(long, default_value_t = 1)]
        passes: u32,
        /// With `--compare`: also print how far these targets moved (keys, comma separated),
        /// whatever the noise, and the presented frame's.
        #[arg(long)]
        watch: Option<String>,
        /// Instead measure how far each target moved between `dir` (a baseline's result.tsv) and
        /// this second replay of the same code, into `noise.tsv` beside `dir`: what `--compare`
        /// with that baseline then allows each target.
        #[arg(long)]
        noise: Option<PathBuf>,
        /// Instead list what execution N of the capture does (no GPU).
        #[arg(long)]
        list: Option<u32>,
        /// Instead list where the commands of programs whose hash starts with this run
        /// (`exec:list:cmd`, for `--cut`; no GPU).
        #[arg(long)]
        find: Option<String>,
        /// Write a pass snapshot of the commands `<from>..<to>` (each `exec:list:cmd` or
        /// `exec:cmd`) into `--out`: only the state those commands read, and what they wrote in
        /// this replay as the reference. Play it with `victory replay <snapshot> --play`.
        #[arg(long)]
        cut: Option<String>,
        /// `dir` is a snapshot (`--cut`): play its range alone and judge what it writes against
        /// its reference; with `--compare <earlier result.tsv>`, against that result too.
        #[arg(long)]
        play: bool,
        /// With `--play`: play it this many times (the second and later into `repeat-<n>` in the
        /// output folder) and keep how far each target moved between them in `noise.tsv` there.
        #[arg(long, default_value_t = 1)]
        repeat: u32,
        /// After the frame (or a snapshot's range) ran once, run its executions through the
        /// host this many more times and report the host's time (per draw, dispatch, mirrored
        /// entry, profile section; `bench.tsv`).
        #[arg(long)]
        bench: Option<u32>,
        /// With `--bench`: encode and drop the command buffers (the GPU does nothing).
        #[arg(long)]
        no_gpu: bool,
        /// With `--bench`: also measure these thread counts sharing the host behind one lock
        /// (comma separated, or `auto`: 1, 2, 4, ... up to the logical cores).
        #[arg(long)]
        bench_threads: Option<String>,
        /// With `--bench`: only the lists k, k+K, ... of each execution (`k/K`), for K processes
        /// side by side; `--bench-sync <dir>` makes them start together.
        #[arg(long)]
        bench_share: Option<String>,
        #[arg(long)]
        bench_sync: Option<PathBuf>,
        /// Run the replay (of a frame, or with `--play` of a pass snapshot) inside an Xcode GPU
        /// capture written to this `.gputrace` document (it must not exist). Needs
        /// `MTL_CAPTURE_ENABLED=1`; each list is a command buffer in a debug group.
        #[arg(long)]
        gputrace: Option<PathBuf>,
        /// With `--gputrace`: a TSV of program names (hash, stage, name), read at run time, to
        /// label the capture's passes.
        #[arg(long)]
        names: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

/// Diagnostics: the heap bytes Rust code holds, for the statistics.
#[cfg(all(windows, feature = "diagnostics"))]
#[global_allocator]
static ALLOC: victory_gpu::CountingAlloc = victory_gpu::CountingAlloc;

fn main() -> Result<()> {
    victory_core::logging::init("info");
    // Crash reports name the GPU memory and views over the addresses a faulting thread held.
    #[cfg(target_os = "macos")]
    let _ = victory_core::crash::DESCRIBE_ADDRESS.set(victory_gpu::native::describe);
    let _ = victory_core::crash::DESCRIBE_WRITERS.set(victory_gpu::native::describe_writers);
    // The audio recorder `run` starts for `VICTORY_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if victory_hle::modules::audio::capture::child() {
        return Ok(());
    }
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
            effects,
        } => shader::run(paths, verbose || disasm, disasm, effects),
        #[cfg(target_os = "macos")]
        Command::Translate {
            paths,
            jobs,
            cache: true,
            check: true,
            pairs,
            baseline,
            save,
            ..
        } => warm_check::check(paths, jobs, pairs, baseline, save),
        Command::Translate {
            paths,
            jobs,
            pipelines,
            cache: true,
            ..
        } => {
            #[cfg(windows)]
            {
                translate::warm(paths, jobs, pipelines)
            }
            // The native host's warm-up: translations only (`warm_native`).
            #[cfg(target_os = "macos")]
            {
                let _ = pipelines;
                warm_native::warm(paths, jobs)
            }
            #[cfg(not(any(windows, target_os = "macos")))]
            {
                let _ = (paths, jobs, pipelines);
                anyhow::bail!("translate needs a Windows host for now")
            }
        }
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            cache: false,
            ..
        } => {
            #[cfg(windows)]
            {
                translate::run(paths, validate, pipelines, list, jobs)
            }
            // Translation checks shaders with the Windows DXC host, which
            // other hosts do not have yet.
            #[cfg(not(windows))]
            {
                let _ = (paths, validate, pipelines, list, jobs);
                anyhow::bail!("translate needs a Windows host for now")
            }
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            list_imports,
            console,
            headless,
            title_args,
        } => {
            let code = run::run(
                &exe,
                unimplemented,
                strict,
                execute,
                list_imports,
                console,
                &title_args,
                headless,
            )?;
            if code != 0 {
                // Preserve all 32 bits of the Windows process status.
                std::process::exit(code as i32);
            }
            Ok(())
        }
        Command::Config => show_config(),
        Command::Replay { dir, out, compare, apply_post, times, list, per_execution, noise, scrub_written, passes, watch, oracle, oracle_extract, oracle_out, find, cut, play, repeat, bench, no_gpu, bench_threads, bench_share, bench_sync, gputrace, names } => {
            #[cfg(target_os = "macos")]
            if let Some(g) = gputrace {
                let _ = victory_gpu::native::capture::replay::GPUTRACE.set((g, names));
            }
            #[cfg(not(target_os = "macos"))]
            let _ = (gputrace, names);
            let share = match &bench_share {
                Some(s) => {
                    let (k, n) = s.split_once('/').ok_or_else(|| anyhow::anyhow!("--bench-share k/K"))?;
                    Some((k.parse::<u32>()?, n.parse::<u32>()?))
                }
                None => None,
            };
            let logical = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
            let threads: Vec<u32> = match bench_threads.as_deref() {
                None => vec![1],
                Some("auto") => std::iter::successors(Some(1u32), |k| Some(k * 2)).take_while(|k| *k <= logical).collect(),
                Some(list) => list.split(',').filter_map(|k| k.trim().parse().ok()).collect(),
            };
            let bench = bench.map(|n| victory_gpu::native::capture::bench::Bench { iterations: n, gpu: !no_gpu, share, threads, sync: bench_sync.map(|d| (d, share.map_or(1, |s| s.1))) });
            if let Some(h) = find {
                #[cfg(target_os = "macos")]
                print!("{}", victory_gpu::native::capture::replay::find(&dir, &h).map_err(anyhow::Error::msg)?);
                let _ = h;
                return Ok(());
            }
            if play && bench.is_none() {
                return play_snapshot(dir, out, compare, per_execution, scrub_written, repeat, watch);
            }
            replay(dir, out, compare, apply_post, times, list, per_execution, noise, scrub_written, passes, watch, oracle, oracle_extract, oracle_out, cut, bench)
        }
    }
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn replay(dir: PathBuf, out: Option<PathBuf>, compare: Option<PathBuf>, apply_post: bool, times: u32, list: Option<u32>, per_execution: bool, noise: Option<PathBuf>, scrub_written: bool, passes: u32, watch: Option<String>, oracle: Option<String>, oracle_extract: Option<PathBuf>, oracle_out: Option<PathBuf>, cut: Option<String>, bench: Option<victory_gpu::native::capture::bench::Bench>) -> Result<()> {
    use victory_gpu::native::capture::replay;
    if cut.is_some() && out.is_none() {
        anyhow::bail!("--cut needs --out <snapshot folder>");
    }
    if let Some(n) = list {
        print!("{}", replay::listing(&dir, n).map_err(anyhow::Error::msg)?);
        return Ok(());
    }
    if let Some(other) = noise {
        let at = dir.parent().unwrap_or(std::path::Path::new(".")).join("noise.tsv");
        // Kept with what earlier measurements found: the largest move of each target.
        let mut most: std::collections::BTreeMap<String, u32> = std::fs::read_to_string(&at)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| l.split_once('\t').and_then(|(k, v)| Some((k.to_owned(), v.parse().ok()?))))
            .collect();
        for l in replay::noise(&dir, &other).map_err(anyhow::Error::msg)? {
            if let Some((k, v)) = l.split_once('\t').and_then(|(k, v)| Some((k.to_owned(), v.parse::<u32>().ok()?))) {
                let e = most.entry(k).or_insert(0);
                *e = (*e).max(v);
            }
        }
        let lines: Vec<String> = most.iter().map(|(k, v)| format!("{k}\t{v}")).collect();
        std::fs::write(&at, lines.join("\n") + "\n")?;
        println!("{} targets measured; {} moved between the two replays: {}", lines.len(), lines.iter().filter(|l| !l.ends_with("\t0")).count(), at.display());
        return Ok(());
    }
    if let Some(new) = compare {
        let keys: Vec<String> = watch.as_deref().unwrap_or("").split(',').filter(|k| !k.is_empty()).map(str::to_owned).collect();
        for l in replay::watch(&dir, &new, &keys).map_err(anyhow::Error::msg)? {
            println!("{l}");
        }
        let changes = replay::compare(&dir, &new).map_err(anyhow::Error::msg)?;
        for c in &changes {
            println!("{c}");
        }
        println!("{} targets changed visibly (beyond what two replays of the same code differ by) or new or gone", changes.len());
        return Ok(());
    }
    // The translations, libraries and pipeline archive of earlier replays (and runs) on disk,
    // as a game run has them: without them every replay translates and compiles all again.
    let cfg = victory_core::Config::load()?;
    if let Some(dir) = victory_gpu::shader_cache::use_native_cache(cfg.cache_subdir("native-shaders")?) {
        eprintln!("replay: shader cache {}", dir.display());
    }
    let oracle = match oracle {
        Some(s) => Some(victory_gpu::native::capture::oracle::Target::parse(&s).ok_or_else(|| anyhow::anyhow!("--oracle <hash>[:<n>]"))?),
        None => None,
    };
    let extract = match oracle_extract {
        Some(list) => {
            let hashes: Vec<String> = std::fs::read_to_string(&list)?.lines().filter_map(|l| l.split_whitespace().next()).filter(|h| h.len() >= 16).map(|h| h[..16].to_ascii_lowercase()).collect();
            Some((hashes, oracle_out.clone().ok_or_else(|| anyhow::anyhow!("--oracle-extract needs --oracle-out"))?))
        }
        None => None,
    };
    let opts = replay::Options { out, apply_post, per_execution, scrub_written, passes, oracle, extract, cut, bench };
    let mut errors = 0;
    for n in 0..times.max(1) {
        let started = std::time::Instant::now();
        let o = replay::replay(&dir, &opts).map_err(anyhow::Error::msg)?;
        println!("replay {n}: {:.2} s: {}", started.elapsed().as_secs_f64(), o.summary);
        println!("results: {}", o.out.join("result.tsv").display());
        errors += o.gpu_errors;
    }
    if errors > 0 {
        std::process::exit(3);
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn replay(_: PathBuf, _: Option<PathBuf>, _: Option<PathBuf>, _: bool, _: u32, _: Option<u32>, _: bool, _: Option<PathBuf>, _: bool, _: u32, _: Option<String>, _: Option<String>, _: Option<PathBuf>, _: Option<PathBuf>, _: Option<String>, _: Option<()>) -> Result<()> {
    anyhow::bail!("replay needs a macOS host")
}

#[cfg(not(target_os = "macos"))]
fn play_snapshot(_: PathBuf, _: Option<PathBuf>, _: Option<PathBuf>, _: bool, _: bool, _: u32, _: Option<String>) -> Result<()> {
    anyhow::bail!("replay needs a macOS host")
}

/// `victory replay <snapshot> --play`: the range alone, `repeat` times; then its targets against
/// the snapshot's reference (with the noise the repeats measured) and against `compare`.
#[cfg(target_os = "macos")]
fn play_snapshot(dir: PathBuf, out: Option<PathBuf>, compare: Option<PathBuf>, per_execution: bool, scrub_written: bool, repeat: u32, watch: Option<String>) -> Result<()> {
    use victory_gpu::native::capture::replay;
    if !std::fs::read_to_string(dir.join("manifest.txt")).unwrap_or_default().lines().any(|l| l.starts_with("snapshot = ")) {
        anyhow::bail!("{}: not a snapshot (made by --cut)", dir.display());
    }
    let cfg = victory_core::Config::load()?;
    if let Some(d) = victory_gpu::shader_cache::use_native_cache(cfg.cache_subdir("native-shaders")?) {
        eprintln!("replay: shader cache {}", d.display());
    }
    let out = out.unwrap_or_else(|| dir.join("play"));
    let mut errors = 0;
    for n in 0..repeat.max(1) {
        let o_dir = if n == 0 { out.clone() } else { out.join(format!("repeat-{}", n + 1)) };
        let opts = replay::Options { out: Some(o_dir), per_execution, scrub_written, passes: 1, ..Default::default() };
        let started = std::time::Instant::now();
        let o = replay::replay(&dir, &opts).map_err(anyhow::Error::msg)?;
        println!("play {}: {:.2} s: {}", n + 1, started.elapsed().as_secs_f64(), o.summary);
        errors += o.gpu_errors;
    }
    let first = out.join("result.tsv");
    // The noise: how far each target moved between the repeats (the largest move).
    if repeat > 1 {
        let mut most: std::collections::BTreeMap<String, u32> = Default::default();
        for n in 2..=repeat {
            for l in replay::noise(&first, &out.join(format!("repeat-{n}")).join("result.tsv")).map_err(anyhow::Error::msg)? {
                if let Some((k, v)) = l.split_once('\t').and_then(|(k, v)| Some((k.to_owned(), v.parse::<u32>().ok()?))) {
                    let e = most.entry(k).or_insert(0);
                    *e = (*e).max(v);
                }
            }
        }
        let lines: Vec<String> = most.iter().map(|(k, v)| format!("{k}\t{v}")).collect();
        std::fs::write(out.join("noise.tsv"), lines.join("\n") + "\n")?;
        let moved = most.values().filter(|v| **v > 0).count();
        println!("noise: {} targets, {moved} moved between {repeat} plays, largest {}", most.len(), most.values().max().unwrap_or(&0));
        for (what, row) in replay::buffer_noise(&out, repeat).map_err(anyhow::Error::msg)? {
            println!("noise: {what} {row}");
        }
    }
    // Against the reference (the full replay's range), allowing this play's noise.
    let noise = out.join("noise.tsv");
    let reference = dir.join("reference.tsv");
    let vs = replay::compare_with(&reference, &first, noise.exists().then_some(noise.as_path())).map_err(anyhow::Error::msg)?;
    for c in &vs {
        println!("reference: {c}");
    }
    println!("reference: {} targets moved visibly from the full replay's range (beyond {} plus the noise)", vs.len(), replay::VISIBLE);
    for l in std::fs::read_to_string(&first)?.lines().filter(|l| l.starts_with("snapshot\treference_pages_differ") || l.starts_with("time\t") || l.starts_with("summary")) {
        println!("{}", l.replace('\t', " "));
    }
    if let Some(earlier) = compare {
        let keys: Vec<String> = watch.as_deref().unwrap_or("").split(',').filter(|k| !k.is_empty()).map(str::to_owned).collect();
        for l in replay::watch(&earlier, &first, &keys).map_err(anyhow::Error::msg)? {
            println!("{l}");
        }
        let changes = replay::compare_with(&earlier, &first, noise.exists().then_some(noise.as_path())).map_err(anyhow::Error::msg)?;
        for c in &changes {
            println!("{c}");
        }
        println!("{} targets changed visibly against {} (beyond what plays of the same code differ by) or new or gone", changes.len(), earlier.display());
    }
    println!("results: {}", first.display());
    if errors > 0 {
        std::process::exit(3);
    }
    Ok(())
}

fn show_config() -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    println!("fidelityfx  : {}", status(&cfg.fidelityfx_dir));
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = victory_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the configured game + test titles.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = victory_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see victory.example.toml)"
    );
    Ok(all)
}
