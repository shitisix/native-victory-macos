//! The pipelines runs made, kept in a list so the next run (or the warm-up) makes them again
//! before the world needs them. A pipeline state depends on the draw's state, so it cannot be
//! made from the shader corpus alone; Metal's binary archive keeps compiled states only while the
//! shaders' DXIL is the same, so after a translator change it is stale. The list is not: it names
//! each pipeline by its shaders' containers (their short hashes, [`crate::pipeline::Shader::hash`])
//! and its graphics state as the title described it ([`Graphics::record`]), the parts the host's
//! own pipeline cache is keyed by before translation.
//!
//! One line a pipeline in `pipelines.txt` beside the build folders
//! ([`list_file`]): `compute <hash>`, or
//! `render <stage>:<hash>,<stage>:<hash> <state>` (the stages in the title's order). Lines are
//! appended as a run makes pipelines of stream descriptions (`glue::described_pipe`); a run reads
//! the list at start-up and makes each pipeline on background threads once the title has
//! registered its shaders ([`rebuild_in_run`]), so the world's first frame finds them in the
//! archive and the library cache. `victory translate --cache` makes them too from the corpus
//! ([`rebuild_from`]). `VICTORY_PIPELINE_LIST=0` neither writes nor reads it. Console states
//! (made at a draw from its targets) and guessed ones are not kept.

use super::shaders::{RenderParts, unsupported};
use super::state::Graphics;
use std::collections::HashSet;
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use victory_metal::metal::PipelineBuilder;
use victory_shader::emit::HostShader;

/// One pipeline of the list.
#[derive(Clone, Debug, PartialEq)]
pub enum Record {
    Compute(String),
    /// The stages (their D3D12 names) with their containers' hashes, and the state.
    Render(Vec<(String, String)>, Box<Graphics>),
}

impl Record {
    pub fn line(&self) -> Option<String> {
        match self {
            Record::Compute(h) => Some(format!("compute {h}")),
            Record::Render(stages, g) => {
                let stages: Vec<String> = stages.iter().map(|(s, h)| format!("{s}:{h}")).collect();
                Some(format!("render {} {}", stages.join(","), g.record()?))
            }
        }
    }

    pub fn parse(line: &str) -> Option<Record> {
        let (kind, rest) = line.trim().split_once(' ')?;
        match kind {
            "compute" => {
                let h = rest.trim();
                is_hash(h).then(|| Record::Compute(h.into()))
            }
            "render" => {
                let (stages, state) = rest.split_once(' ')?;
                let stages: Option<Vec<(String, String)>> = stages
                    .split(',')
                    .map(|s| s.split_once(':').filter(|(_, h)| is_hash(h)).map(|(s, h)| (s.into(), h.into())))
                    .collect();
                Some(Record::Render(stages?, Box::new(Graphics::from_record(state)?)))
            }
            _ => None,
        }
    }

    /// The containers' hashes it needs.
    pub fn hashes(&self) -> Vec<&str> {
        match self {
            Record::Compute(h) => vec![h],
            Record::Render(stages, _) => stages.iter().map(|(_, h)| h.as_str()).collect(),
        }
    }
}

/// The list's file, beside the list of first binds (`shader_cache::first_binds_file`), if the
/// cache is on. (Not in `shader_cache.rs`: that file's text is part of the translation cache's key.)
pub fn list_file() -> Option<std::path::PathBuf> {
    Some(crate::shader_cache::first_binds_file()?.parent()?.join("pipelines.txt"))
}

fn is_hash(h: &str) -> bool {
    h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit())
}

/// `VICTORY_PIPELINE_LIST=0` turns the list off.
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_LIST").is_none_or(|v| v != "0"))
}

/// The lines in the list's file (read once) and those this run added.
static KNOWN: Mutex<Option<HashSet<String>>> = Mutex::new(None);

/// The records of the list in `text`, in order, each once; lines it cannot read are skipped.
pub fn parse_list(text: &str) -> Vec<Record> {
    let mut seen = HashSet::new();
    text.lines().filter(|l| seen.insert(l.trim().to_string())).filter_map(Record::parse).collect()
}

/// Notes a pipeline the host made of a stream description: appended to the list if it is new.
pub(crate) fn made(record: Record) {
    if !on() {
        return;
    }
    let (Some(file), Some(line)) = (list_file(), record.line()) else { return };
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let known = known.get_or_insert_with(|| {
        std::fs::read_to_string(&file).map(|t| t.lines().map(|l| l.trim().to_string()).collect()).unwrap_or_default()
    });
    if known.insert(line.clone())
        && let Err(e) = std::fs::OpenOptions::new().create(true).append(true).open(&file).and_then(|mut f| writeln!(f, "{line}"))
    {
        tracing::warn!(error = %e, "pipeline list: not written");
    }
}

/// Makes `record`'s pipeline with `b`, its shaders' translations from `shader` (by hash): `Ok(false)`
/// when a shader is missing or refused (nothing to make), the backend's error if it failed.
pub fn build(b: &PipelineBuilder, record: &Record, shader: &dyn Fn(&str) -> Option<Arc<HostShader>>) -> Result<bool, String> {
    match record {
        Record::Compute(h) => {
            let Some(cs) = shader(h) else { return Ok(false) };
            if unsupported(&cs, true).is_some() {
                return Ok(false);
            }
            b.compute(&cs.dxil, super::list::Binding::of(&cs).layout().as_ref())?;
        }
        Record::Render(stages, g) => {
            let mut hosts = Vec::new();
            for (stage, h) in stages {
                let Some(s) = shader(h) else { return Ok(false) };
                hosts.push((stage.as_str(), s));
            }
            let find = |stage: &str| hosts.iter().find(|h| h.0 == stage).map(|h| &*h.1);
            let names: Vec<&str> = stages.iter().map(|s| s.0.as_str()).collect();
            let Ok(super::paths::Plan::Render { first }) = super::paths::plan(&names) else { return Ok(false) };
            let (Some(vs), ps) = (find(first), find("pixel")) else { return Ok(false) };
            if [Some(vs), ps].into_iter().flatten().any(|s| unsupported(s, true).is_some()) {
                return Ok(false);
            }
            let Ok(parts) = RenderParts::of(vs, ps, g) else { return Ok(false) };
            b.render(&parts.desc(vs, ps, g))?;
        }
    }
    Ok(true)
}

/// What a rebuild did.
#[derive(Default, Debug)]
pub struct Rebuilt {
    pub made: usize,
    /// Records whose shaders were missing or refused, and those the backend failed.
    pub skipped: usize,
    pub failed: usize,
    pub seconds: f64,
}

/// Makes every record on `builders.len()` threads, each with its own builder.
pub fn build_all(builders: &[PipelineBuilder], records: &[Record], shader: &(dyn Fn(&str) -> Option<Arc<HostShader>> + Sync)) -> Rebuilt {
    let started = std::time::Instant::now();
    let next = AtomicUsize::new(0);
    let counts = [const { AtomicUsize::new(0) }; 3];
    std::thread::scope(|s| {
        for b in builders {
            s.spawn(|| {
                crate::prewarm::lower_priority();
                while let Some(r) = records.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let k = match victory_metal::metal::autoreleased(|| build(b, r, shader)) {
                        Ok(true) => 0,
                        Ok(false) => 1,
                        Err(_) => 2,
                    };
                    counts[k].fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    if let Some(b) = builders.first() {
        b.save();
    }
    let [made, skipped, failed] = counts.map(|c| c.into_inner());
    Rebuilt { made, skipped, failed, seconds: started.elapsed().as_secs_f64() }
}

/// The warm-up's rebuild: the list's pipelines from the containers of a dumped corpus (files
/// named `<stage>_<hash>.bin`, as `VICTORY_DUMP_ALL_SHADERS` writes them), translated through the
/// cache, made on `threads` threads with a Metal device of this process. `None` without a list.
pub fn rebuild_from(corpus: &[std::path::PathBuf], threads: usize) -> Result<Option<(usize, Rebuilt)>, String> {
    if !on() {
        return Ok(None);
    }
    let Some(file) = list_file() else { return Ok(None) };
    let Ok(text) = std::fs::read_to_string(&file) else { return Ok(None) };
    let records = parse_list(&text);
    let mut files = std::collections::HashMap::new();
    for root in corpus {
        index(root, &mut files);
    }
    let metal = victory_metal::metal::Metal::new()?;
    let builders = (0..threads.max(1)).map(|_| metal.pipeline_builder()).collect::<Result<Vec<_>, _>>()?;
    let translated: Mutex<std::collections::HashMap<String, Option<Arc<HostShader>>>> = Default::default();
    let shader = |h: &str| -> Option<Arc<HostShader>> {
        if let Some(s) = translated.lock().unwrap_or_else(|e| e.into_inner()).get(h) {
            return s.clone();
        }
        let s = files
            .get(h)
            .and_then(|p: &std::path::PathBuf| std::fs::read(p).ok())
            .and_then(|bytes| {
                let size = bytes.get(0x18..0x1c).map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4")) as usize);
                super::shaders::translate(&bytes[..size.min(bytes.len())]).ok()
            })
            .map(Arc::new);
        translated.lock().unwrap_or_else(|e| e.into_inner()).insert(h.into(), s.clone());
        s
    };
    let done = build_all(&builders, &records, &shader);
    Ok(Some((records.len(), done)))
}

fn index(dir: &Path, files: &mut std::collections::HashMap<String, std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            index(&p, files);
        } else if let Some(h) = p.file_stem().and_then(|s| s.to_str()).and_then(|s| s.rsplit_once('_')).map(|(_, h)| h)
            && is_hash(h)
        {
            files.insert(h.to_string(), p);
        }
    }
}

/// At a run's start: makes the list's pipelines on background threads once the title has
/// registered and translated their shaders, so the world finds them made (the archive and the
/// library cache hold them; the title's own make then takes milliseconds). `builders` are made
/// under the title's lock by the caller. Gives up on what is still missing after ten minutes.
pub(crate) fn rebuild_in_run(builders: Vec<PipelineBuilder>) {
    if !on() {
        return;
    }
    let Some(file) = list_file() else { return };
    let Ok(text) = std::fs::read_to_string(&file) else { return };
    let mut waiting = parse_list(&text);
    if waiting.is_empty() {
        return;
    }
    let total = waiting.len();
    let _ = std::thread::Builder::new().name("pipeline-list".into()).spawn(move || {
        crate::prewarm::lower_priority();
        tracing::info!(pipelines = total, threads = builders.len(), "pipeline list: making the pipelines earlier runs made");
        let started = std::time::Instant::now();
        let mut done = Rebuilt::default();
        let shader = |h: &str| crate::pipeline::registered(h).and_then(|s| s.native().ok().cloned());
        while !waiting.is_empty() && started.elapsed() < std::time::Duration::from_secs(600) {
            // Those whose shaders the title registered by now.
            let (ready, rest): (Vec<Record>, Vec<Record>) =
                waiting.into_iter().partition(|r| r.hashes().iter().all(|h| crate::pipeline::registered(h).is_some()));
            waiting = rest;
            if ready.is_empty() {
                std::thread::sleep(std::time::Duration::from_secs(1));
                continue;
            }
            let r = build_all(&builders, &ready, &shader);
            (done.made, done.skipped, done.failed) = (done.made + r.made, done.skipped + r.skipped, done.failed + r.failed);
        }
        tracing::info!(
            made = done.made,
            skipped = done.skipped,
            failed = done.failed,
            never_registered = waiting.len(),
            seconds = started.elapsed().as_secs_f64(),
            "pipeline list: done"
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn affine() -> Arc<HostShader> {
        let p = format!("{}/../victory-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}"));
        Arc::new(HostShader {
            stage: victory_shader::HwStage::Cs,
            dxil,
            user_data: vec![],
            samplers: vec![],
            static_samplers: vec![],
            root_cbvs: vec![],
            root_srvs: vec![],
            root_uavs: vec![],
            memory: false,
            memory_writes: false,
            view_addresses: false,
            heap: false,
            heap_writes: false,
            view_marks: false,
            splits: vec![],
            table_entries: vec![],
        })
    }

    /// A list's lines name pipelines by their containers' hashes and state, and read back; a
    /// line repeated is one record, and one that is not a record is skipped.
    #[test]
    fn records_round_trip_through_the_list() {
        let c = Record::Compute("0123456789abcdef".into());
        let r = Record::Render(
            vec![("vertex".into(), "00000000000000aa".into()), ("pixel".into(), "00000000000000bb".into())],
            Box::default(),
        );
        let text = [c.line().unwrap(), r.line().unwrap(), c.line().unwrap(), "compute nothex".into(), "junk".into()].join("\n");
        assert_eq!(parse_list(&text), [c, r.clone()]);
        assert_eq!(r.hashes(), ["00000000000000aa", "00000000000000bb"]);
    }

    /// The warm-up's build makes a compute pipeline from its translation, and skips a record whose
    /// shader it does not have; several threads share the records.
    #[test]
    fn listed_pipelines_are_made_and_missing_shaders_are_skipped() {
        if !std::path::Path::new(victory_metal::msc::DEFAULT_DYLIB).exists() && std::env::var_os("VICTORY_MSC_DYLIB").is_none() {
            eprintln!("skipped: Metal Shader Converter not installed");
            return;
        }
        let metal = victory_metal::metal::Metal::new().unwrap();
        let builders: Vec<_> = (0..2).map(|_| metal.pipeline_builder().unwrap()).collect();
        let cs = affine();
        let records = [Record::Compute("00000000000000aa".into()), Record::Compute("00000000000000bb".into())];
        let shader = |h: &str| (h == "00000000000000aa").then(|| cs.clone());
        let done = build_all(&builders, &records, &shader);
        assert_eq!((done.made, done.skipped, done.failed), (1, 1, 0));
    }
}
