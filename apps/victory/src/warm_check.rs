//! The native host's pre-flight check (`translate --cache --check` on macOS): every distinct
//! shader container under the paths is translated as a run translates it
//! (`victory_gpu::native::shaders::translate`: the host's options, with the environment's
//! `VICTORY_WAVE_MODE`, `VICTORY_WAVE_FALLBACK_HASHES`, `VICTORY_MESH_FIT`...), through the cache
//! a run reads; every compute program is converted by Metal Shader Converter and built into a
//! Metal pipeline state as a dispatch builds it (`shaders::build_compute`), and every mesh and
//! pixel pair of `--pairs` into a render pipeline (`shaders::build_mesh`, with a stand-in target
//! state). One table at the end: what translated, what was refused, converter and Metal failures
//! by reason, the slowest containers and the wall time.
//!
//! `--save <file>` writes each container's (and pair's) outcome; `--baseline <file>` compares
//! with such a file and fails (non-zero exit) when something that translated or built there
//! does not now. A translator change is judged by one run against the baseline of the commit
//! before it. Nothing is written but the translation cache and that file.
//!
//! The pairs file: one `mesh <hash> pixel <hash>` per line (the names a run logs,
//! `tools/macos/mesh-pairs.sh` extracts them); lines that are not pairs are skipped.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use crate::shader::{MAX_FILE, sources};
use victory_gpu::native::shaders;

/// What became of one container or pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// Translated; not a compute program, so no pipeline of its own.
    Translated,
    /// Translated and its pipeline built.
    Built,
    Refused(String),
    /// The converter refused it (`IRError code ...`).
    Converter(String),
    /// Metal refused the converted function, or the host the shader.
    Pipeline(String),
}

impl Outcome {
    /// Whether it got as far as it can: translated (and built, for what is built).
    fn good(&self) -> bool {
        matches!(self, Outcome::Translated | Outcome::Built)
    }

    fn of_build(made: Result<(), String>) -> Outcome {
        match made {
            Ok(()) => Outcome::Built,
            Err(e) if e.starts_with("IRError code") => Outcome::Converter(e),
            Err(e) => Outcome::Pipeline(e),
        }
    }

    /// One line of a saved file: `<id>\t<word>[\t<reason>]`.
    fn line(&self, id: &str) -> String {
        match self {
            Outcome::Translated => format!("{id}\ttranslated"),
            Outcome::Built => format!("{id}\tbuilt"),
            Outcome::Refused(r) => format!("{id}\trefused\t{}", reason(r)),
            Outcome::Converter(r) => format!("{id}\tconverter\t{}", reason(r)),
            Outcome::Pipeline(r) => format!("{id}\tpipeline\t{}", reason(r)),
        }
    }
}

/// A reason as it groups: its first line, without the code offset of `GFX10 code at 0x...: ` and
/// with every number written `N`.
pub(crate) fn reason(why: &str) -> String {
    let line = why.lines().next().unwrap_or("");
    // `GFX10 code at 0x1fc: ...`
    let line = match line.split_once(" code at 0x") {
        Some((gfx, rest)) if gfx.starts_with("GFX") => rest.split_once(": ").map_or(rest, |(_, r)| r),
        _ => line,
    };
    let mut out = String::new();
    let mut digit = false;
    for c in line.chars().take(150) {
        let d = c.is_ascii_digit();
        if d && !digit {
            out.push('N');
        } else if !d {
            out.push(c);
        }
        digit = d;
    }
    out
}

/// The `(mesh, pixel)` hashes of a pairs file.
pub(crate) fn parse_pairs(text: &str) -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = text
        .lines()
        .filter_map(|l| {
            let w: Vec<&str> = l.split_whitespace().collect();
            match w[..] {
                ["mesh", m, "pixel", p] => Some((m.to_ascii_lowercase(), p.to_ascii_lowercase())),
                _ => None,
            }
        })
        .collect();
    pairs.sort();
    pairs.dedup();
    pairs
}

/// The lines of a saved file, by id.
pub(crate) fn parse_saved(text: &str) -> HashMap<String, String> {
    text.lines()
        .filter_map(|l| {
            let mut f = l.splitn(3, '\t');
            Some((f.next()?.to_owned(), f.next()?.to_owned()))
        })
        .collect()
}

/// The ids that were translated or built in `baseline` and are not now (`now`: id to its
/// outcome's word). Ids this run did not see are not counted.
pub(crate) fn regressions(baseline: &HashMap<String, String>, now: &HashMap<String, String>) -> Vec<String> {
    let mut lost: Vec<String> = baseline
        .iter()
        .filter(|(id, was)| {
            let good = |w: &str| w == "translated" || w == "built";
            good(was) && now.get(*id).is_some_and(|w| !good(w) || (*was == "built" && w != "built"))
        })
        .map(|(id, was)| format!("{id} ({was} -> {})", now[id]))
        .collect();
    lost.sort();
    lost
}

pub fn check(
    paths: Vec<PathBuf>,
    jobs: Option<usize>,
    pairs: Option<PathBuf>,
    baseline: Option<PathBuf>,
    save: Option<PathBuf>,
) -> Result<()> {
    let paths = crate::default_paths(paths)?;
    let dir = victory_core::Config::load()?.cache_subdir("native-shaders")?;
    victory_gpu::shader_cache::use_native_cache(dir.clone());
    let threads = jobs.unwrap_or_else(|| victory_platform::cpu::parallelism().unwrap_or(4));
    let pairs = match &pairs {
        Some(p) => parse_pairs(&std::fs::read_to_string(p).with_context(|| p.display().to_string())?),
        None => Vec::new(),
    };
    let baseline = match &baseline {
        Some(p) => Some(parse_saved(&std::fs::read_to_string(p).with_context(|| p.display().to_string())?)),
        None => None,
    };
    let started = Instant::now();
    // Only the containers of a pair are kept, until the pairs are built.
    let wanted: HashSet<&str> = pairs.iter().flat_map(|(m, p)| [m.as_str(), p.as_str()]).collect();
    let kept = Mutex::new(HashMap::<String, Vec<u8>>::new());
    let seen = Mutex::new(HashSet::new());
    let results = Mutex::new(BTreeMap::<String, (Outcome, Duration)>::new());
    let one = |bytes: &[u8]| {
        let size = bytes
            .get(0x18..0x1c)
            .map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4")) as usize);
        let container = &bytes[..size.min(bytes.len())];
        let id = shaders::hash_of(container);
        if !seen.lock().unwrap_or_else(|e| e.into_inner()).insert(id.clone()) {
            return;
        }
        if wanted.contains(id.as_str()) {
            kept.lock().unwrap_or_else(|e| e.into_inner()).insert(id.clone(), container.to_vec());
        }
        let t = Instant::now();
        let outcome = match shaders::translate(container) {
            Err(why) => Outcome::Refused(why),
            Ok(s) if s.stage == victory_shader::HwStage::Cs => Outcome::of_build(shaders::build_compute(&s)),
            Ok(_) => Outcome::Translated,
        };
        let stage = container_stage(container);
        results
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(format!("{stage} {id}"), (outcome, t.elapsed()));
    };
    let files: Vec<PathBuf> = paths
        .iter()
        .flat_map(|root| walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok))
        .filter(|e| e.file_type().is_file() && e.metadata().map_or(0, |m| m.len()) <= MAX_FILE)
        .map(|e| e.into_path())
        .collect();
    // Files across the threads; a file of several containers (a pack) is all one thread's.
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.min(files.len()).max(1) {
            s.spawn(|| {
                while let Some(path) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Ok(data) = std::fs::read(path) else { continue };
                    for job in sources(&data) {
                        if let Some(bytes) = job.bytes() {
                            one(&bytes);
                        }
                    }
                }
            });
        }
    });
    let kept = kept.into_inner().unwrap_or_else(|e| e.into_inner());
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.min(pairs.len()) {
            s.spawn(|| {
                while let Some((m, p)) = pairs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let t = Instant::now();
                    let outcome = match (kept.get(m), kept.get(p)) {
                        (Some(mc), Some(pc)) => match (shaders::translate(mc), shaders::translate(pc)) {
                            (Ok(ms), Ok(ps)) => Outcome::of_build(shaders::build_mesh(&ms, &ps)),
                            (Err(e), _) | (_, Err(e)) => Outcome::Refused(e),
                        },
                        _ => Outcome::Refused("a container of the pair is not under the paths".into()),
                    };
                    results
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(format!("mesh {m} pixel {p}"), (outcome, t.elapsed()));
                }
            });
        }
    });
    let results = results.into_inner().unwrap_or_else(|e| e.into_inner());
    report(&results, &dir, threads, started.elapsed());
    let now: HashMap<String, String> = results
        .iter()
        .map(|(id, (o, _))| {
            let line = o.line(id);
            (id.clone(), line.split('\t').nth(1).unwrap_or("").to_owned())
        })
        .collect();
    if let Some(p) = &save {
        let text: String = results.iter().map(|(id, (o, _))| o.line(id) + "\n").collect();
        std::fs::write(p, text).with_context(|| p.display().to_string())?;
        println!("outcomes saved to {}", p.display());
    }
    if let Some(b) = &baseline {
        let lost = regressions(b, &now);
        if !lost.is_empty() {
            for l in &lost {
                println!("regression: {l}");
            }
            bail!("{} containers or pairs that translated or built in the baseline do not now", lost.len());
        }
        println!("baseline: nothing that translated or built there fails now");
    }
    Ok(())
}

/// The stage word of a container's program (`compute`, `pixel`...), as the log names it.
fn container_stage(container: &[u8]) -> &'static str {
    use victory_shader::HwStage::*;
    let stage = victory_shader::Container::parse(container).ok().and_then(|c| {
        let d = c.part(victory_shader::FourCC::DXIL).or(c.part(victory_shader::FourCC::ACCC))?;
        let ps = victory_shader::native_programs(d.data).ok()?;
        ps.into_iter().map(|p| p.stage).find(|s| matches!(s, Vs | Ps | Cs | Ms))
    });
    match stage {
        Some(Cs) => "compute",
        Some(Ps) => "pixel",
        Some(Vs) => "vertex",
        Some(Ms) => "mesh",
        _ => "other",
    }
}

fn report(results: &BTreeMap<String, (Outcome, Duration)>, dir: &Path, threads: usize, wall: Duration) {
    let by = |pick: fn(&Outcome) -> Option<&String>| {
        let mut m = BTreeMap::<String, usize>::new();
        for (o, _) in results.values() {
            if let Some(r) = pick(o) {
                *m.entry(reason(r)).or_default() += 1;
            }
        }
        m
    };
    let refused = by(|o| if let Outcome::Refused(r) = o { Some(r) } else { None });
    let converter = by(|o| if let Outcome::Converter(r) = o { Some(r) } else { None });
    let pipeline = by(|o| if let Outcome::Pipeline(r) = o { Some(r) } else { None });
    let count = |f: fn(&Outcome) -> bool| results.values().filter(|(o, _)| f(o)).count();
    let pairs = results.keys().filter(|k| k.starts_with("mesh ") && k.contains(" pixel ")).count();
    println!("native shader check, cache {}", dir.display());
    println!("{:>7}  containers and pairs ({pairs} pairs)", results.len());
    println!("{:>7}  translated", count(Outcome::good) + count(|o| matches!(o, Outcome::Converter(_) | Outcome::Pipeline(_))));
    println!("{:>7}  pipelines built (compute programs and pairs)", count(|o| *o == Outcome::Built));
    for (title, m) in [("refused by the translator", &refused), ("refused by the converter", &converter), ("refused by Metal or the host", &pipeline)] {
        println!("{:>7}  {title}", m.values().sum::<usize>());
        for (why, n) in m {
            println!("{n:>13}  {why}");
        }
    }
    let mut slow: Vec<_> = results.iter().map(|(id, (_, t))| (*t, id)).collect();
    slow.sort_by(|a, b| b.0.cmp(&a.0));
    println!("  slowest:");
    for (t, id) in slow.iter().take(10) {
        println!("{:>11.2} s  {id}", t.as_secs_f64());
    }
    println!("  wall time {:.1} s on {threads} threads", wall.as_secs_f64());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasons_group_without_offsets_or_numbers() {
        assert_eq!(
            reason("GFX10 code at 0x1fc: a 16-bit wave reduction across the host's waves is not supported\nmore"),
            "a N-bit wave reduction across the host's waves is not supported"
        );
        assert_eq!(reason("IRError code 6: Wave size is not supported. Must be 32."), "IRError code N: Wave size is not supported. Must be N.");
    }

    #[test]
    fn pairs_are_read_from_log_lines_and_plain_lines() {
        let text = "mesh 093C64546C55554E pixel 1b76b94a7050f184\nnoise\nmesh 093c64546c55554e pixel 1b76b94a7050f184\nmesh a pixel b\n";
        assert_eq!(
            parse_pairs(text),
            [("093c64546c55554e".into(), "1b76b94a7050f184".into()), ("a".into(), "b".into())]
        );
    }

    #[test]
    fn a_regression_is_what_got_less_far_than_in_the_baseline() {
        let saved = |o: &[(&str, Outcome)]| {
            parse_saved(&o.iter().map(|(id, o)| o.line(id) + "\n").collect::<String>())
        };
        let base = saved(&[
            ("compute a", Outcome::Built),
            ("compute b", Outcome::Refused("x".into())),
            ("pixel c", Outcome::Translated),
            ("compute d", Outcome::Built),
            ("compute gone", Outcome::Built),
        ]);
        let now = saved(&[
            ("compute a", Outcome::Converter("IRError code 6: x".into())),
            ("compute b", Outcome::Built),
            ("pixel c", Outcome::Translated),
            ("compute d", Outcome::Built),
        ]);
        assert_eq!(regressions(&base, &now), ["compute a (built -> converter)"]);
        assert!(regressions(&now, &now).is_empty());
    }
}
