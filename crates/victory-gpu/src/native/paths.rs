//! Title pipelines counted by the device method that made them and by their kind, and what the
//! host made of them: a host pipeline, or a refusal and its reason. Logged with the frame line
//! every 64 frames (`pipelines by path so far`) when `VICTORY_STREAM_PIPELINES=1` or
//! `VICTORY_TRACE_PIPELINE_PATHS=1` is set.
//!
//! Also what a pipeline the title described itself (a stream, device method 0x2b0, or a compute
//! description, 0x58 and 0x1f0) becomes on the host with `VICTORY_STREAM_PIPELINES=1`
//! ([`plan`]): its stages are D3D12's, so nothing about them is guessed.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The device method a title pipeline came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// A pipeline-state stream (0x2b0): stages as D3D12 subobjects, with their state.
    Stream,
    /// A compute description (0x58, and 0x1f0 with console extensions).
    Compute,
    /// The plain graphics description (0x50): stages, no state kept.
    Described,
    /// The console's pieces: 0x1c8 (graphics), 0x218 (compute) and 0x1b8 (state on a 0x1c8 one).
    Console,
}

impl Origin {
    const ALL: [Origin; 4] = [Origin::Stream, Origin::Compute, Origin::Described, Origin::Console];

    fn name(self) -> &'static str {
        match self {
            Origin::Stream => "stream",
            Origin::Compute => "compute",
            Origin::Described => "described",
            Origin::Console => "console",
        }
    }
}

/// What a pipeline's stages make it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Compute,
    /// A vertex stage (and a pixel stage, or none).
    Graphics,
    /// A mesh stage without an amplification stage.
    Mesh,
    /// An amplification stage (and a mesh stage).
    Amplification,
    /// Tessellation or geometry stages.
    Other,
    /// No shader the host could start from (none, or a pixel stage alone).
    Empty,
}

impl Kind {
    const ALL: [Kind; 6] = [Kind::Compute, Kind::Graphics, Kind::Mesh, Kind::Amplification, Kind::Other, Kind::Empty];

    /// The kind of a pipeline of these stages (names as `pipeline::subobject` gives them).
    pub fn of<'a>(stages: impl IntoIterator<Item = &'a str>) -> Kind {
        let has = |names: &[&str], all: &[&str]| all.iter().any(|s| names.contains(s));
        let all: Vec<&str> = stages.into_iter().collect();
        if has(&["amplification"], &all) {
            Kind::Amplification
        } else if has(&["mesh"], &all) {
            Kind::Mesh
        } else if has(&["hull", "domain", "geometry"], &all) {
            Kind::Other
        } else if has(&["vertex"], &all) {
            Kind::Graphics
        } else if has(&["compute"], &all) {
            Kind::Compute
        } else {
            Kind::Empty
        }
    }

    fn name(self) -> &'static str {
        match self {
            Kind::Compute => "compute",
            Kind::Graphics => "graphics",
            Kind::Mesh => "mesh",
            Kind::Amplification => "amplification",
            Kind::Other => "tessellation_or_geometry",
            Kind::Empty => "empty",
        }
    }
}

/// What the host makes of a described pipeline's stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// A compute pipeline of its one compute stage.
    Compute,
    /// A render pipeline whose first stage is `first` ("vertex" or "mesh"), with the pixel stage
    /// if there is one. A mesh first stage makes a Metal mesh pipeline (the converter's
    /// reflection says the stage, `victory_metal::gfx` `render`).
    Render { first: &'static str },
}

/// The host pipeline a described pipeline of `stages` gets, or why it gets none. As the Wine
/// route does (`pipeline/host.rs` there): compute alone, vertex or mesh with an optional pixel
/// stage; amplification, tessellation and geometry stages are refused.
pub fn plan(stages: &[&str]) -> Result<Plan, &'static str> {
    let has = |s: &str| stages.contains(&s);
    if has("compute") {
        return if stages.len() == 1 { Ok(Plan::Compute) } else { Err("a compute stage beside other stages") };
    }
    if has("amplification") {
        return Err("an amplification stage (no Metal object function is made yet)");
    }
    if stages.iter().any(|s| matches!(*s, "hull" | "domain" | "geometry")) {
        return Err("a tessellation or geometry stage");
    }
    match (has("vertex"), has("mesh")) {
        (true, true) => Err("both a vertex and a mesh stage"),
        (true, false) => Ok(Plan::Render { first: "vertex" }),
        (false, true) => Ok(Plan::Render { first: "mesh" }),
        (false, false) => Err("no vertex, mesh or compute stage"),
    }
}

const ORIGINS: usize = Origin::ALL.len();
const KINDS: usize = Kind::ALL.len();

/// Pipelines the title made, host pipelines made and refusals, by origin and kind.
struct Counts {
    created: [[AtomicU64; KINDS]; ORIGINS],
    made: [[AtomicU64; KINDS]; ORIGINS],
    refused: [[AtomicU64; KINDS]; ORIGINS],
}

static COUNTS: Counts = Counts {
    created: [const { [const { AtomicU64::new(0) }; KINDS] }; ORIGINS],
    made: [const { [const { AtomicU64::new(0) }; KINDS] }; ORIGINS],
    refused: [const { [const { AtomicU64::new(0) }; KINDS] }; ORIGINS],
};

/// Refusals by origin, kind and reason, with how often (at most [`MAX_REASONS`] distinct).
static REASONS: Mutex<Vec<(Origin, Kind, String, u64)>> = Mutex::new(Vec::new());
const MAX_REASONS: usize = 128;

/// The last reason the shader path gave for a refusal (`ShaderStats::refuse`), taken by
/// `glue::pipe` ([`take_reason`]): the title's pipelines are made one at a time, under the title's
/// lock.
static LAST_REASON: Mutex<Option<String>> = Mutex::new(None);

fn index(origin: Origin, kind: Kind) -> (usize, usize) {
    (Origin::ALL.iter().position(|&o| o == origin).expect("an origin"), Kind::ALL.iter().position(|&k| k == kind).expect("a kind"))
}

/// A title pipeline object was made.
pub fn created(origin: Origin, kind: Kind) {
    let (o, k) = index(origin, kind);
    COUNTS.created[o][k].fetch_add(1, Relaxed);
}

/// The shader path refused something, for `reason`.
pub fn note_reason(reason: &str) {
    *LAST_REASON.lock().unwrap_or_else(|e| e.into_inner()) = Some(reason.to_owned());
}

/// Takes the last reason [`note_reason`] kept (clear it before a pipeline is made).
pub fn take_reason() -> Option<String> {
    LAST_REASON.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// The host made a pipeline for a title pipeline (`refused` is `None`), or refused it for that
/// reason.
pub fn made(origin: Origin, kind: Kind, refused: Option<&str>) {
    let (o, k) = index(origin, kind);
    let Some(reason) = refused else {
        COUNTS.made[o][k].fetch_add(1, Relaxed);
        return;
    };
    COUNTS.refused[o][k].fetch_add(1, Relaxed);
    // Translation messages can be long; the cause comes first.
    let reason: String = reason.chars().take(120).collect();
    let mut reasons = REASONS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(r) = reasons.iter_mut().find(|r| r.0 == origin && r.1 == kind && r.2 == reason) {
        r.3 += 1;
    } else if reasons.len() < MAX_REASONS {
        reasons.push((origin, kind, reason, 1));
    }
}

/// Whether the counts are logged (`VICTORY_STREAM_PIPELINES=1` or `VICTORY_TRACE_PIPELINE_PATHS=1`).
pub fn logged() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::pipeline::stream_pipelines()
            || std::env::var_os("VICTORY_TRACE_PIPELINE_PATHS").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

/// `origin/kind=created/made/refused` for each pair with any, in a stable order.
pub(crate) fn summary() -> String {
    let mut parts = Vec::new();
    for (o, origin) in Origin::ALL.iter().enumerate() {
        for (k, kind) in Kind::ALL.iter().enumerate() {
            let [c, m, r] = [&COUNTS.created, &COUNTS.made, &COUNTS.refused].map(|a| a[o][k].load(Relaxed));
            if c + m + r > 0 {
                parts.push(format!("{}/{}={c}/{m}/{r}", origin.name(), kind.name()));
            }
        }
    }
    parts.join(" ")
}

/// The most frequent refusal reasons, at most `n`, as `origin/kind: reason` with how often.
#[cfg(target_os = "macos")]
pub(crate) fn top_reason_counts(n: usize) -> Vec<(String, u64)> {
    let mut reasons = REASONS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    reasons.sort_by_key(|r| std::cmp::Reverse(r.3));
    reasons.into_iter().take(n).map(|(o, k, why, count)| (format!("{}/{}: {why}", o.name(), k.name()), count)).collect()
}

/// The most frequent refusal reasons, at most `n`.
fn top_reasons(n: usize) -> Vec<String> {
    let mut reasons = REASONS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    reasons.sort_by_key(|r| std::cmp::Reverse(r.3));
    reasons.iter().take(n).map(|(o, k, why, count)| format!("{}/{} x{count}: {why}", o.name(), k.name())).collect()
}

/// The frame line's pipeline counts (see the module comment).
pub fn log(frame: u64) {
    if !logged() {
        return;
    }
    tracing::info!(frame, stream = crate::pipeline::stream_pipelines(), counts = %summary(), "pipelines by path so far (origin/kind=title pipelines/host pipelines/refused)");
    for (i, reason) in top_reasons(8).into_iter().enumerate() {
        tracing::info!(frame, rank = i + 1, %reason, "pipeline refusals by path");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pipelines_kind_is_its_most_specific_stage() {
        assert_eq!(Kind::of(["compute"]), Kind::Compute);
        assert_eq!(Kind::of(["vertex", "pixel"]), Kind::Graphics);
        assert_eq!(Kind::of(["vertex"]), Kind::Graphics);
        assert_eq!(Kind::of(["mesh", "pixel"]), Kind::Mesh);
        assert_eq!(Kind::of(["amplification", "mesh", "pixel"]), Kind::Amplification);
        assert_eq!(Kind::of(["vertex", "hull", "domain", "pixel"]), Kind::Other);
        assert_eq!(Kind::of(["pixel"]), Kind::Empty);
        assert_eq!(Kind::of([]), Kind::Empty);
    }

    #[test]
    fn described_pipelines_get_the_host_pipeline_of_their_stages() {
        assert_eq!(plan(&["compute"]), Ok(Plan::Compute));
        assert_eq!(plan(&["vertex", "pixel"]), Ok(Plan::Render { first: "vertex" }));
        assert_eq!(plan(&["vertex"]), Ok(Plan::Render { first: "vertex" }));
        assert_eq!(plan(&["pixel", "mesh"]), Ok(Plan::Render { first: "mesh" }));
        assert_eq!(plan(&["mesh"]), Ok(Plan::Render { first: "mesh" }));
    }

    #[test]
    fn described_pipelines_the_host_cannot_make_say_why() {
        assert_eq!(plan(&["amplification", "mesh", "pixel"]), Err("an amplification stage (no Metal object function is made yet)"));
        assert_eq!(plan(&["vertex", "geometry", "pixel"]), Err("a tessellation or geometry stage"));
        assert_eq!(plan(&["vertex", "hull", "domain", "pixel"]), Err("a tessellation or geometry stage"));
        assert_eq!(plan(&["vertex", "mesh"]), Err("both a vertex and a mesh stage"));
        assert_eq!(plan(&["compute", "pixel"]), Err("a compute stage beside other stages"));
        assert_eq!(plan(&["pixel"]), Err("no vertex, mesh or compute stage"));
        assert_eq!(plan(&[]), Err("no vertex, mesh or compute stage"));
    }

    #[test]
    fn refusals_are_counted_with_the_shader_paths_reason() {
        // Counts are process-wide: compare with what was there before.
        let refused = |o: Origin, k: Kind| {
            let (o, k) = index(o, k);
            COUNTS.refused[o][k].load(Relaxed)
        };
        let before = refused(Origin::Described, Kind::Other);
        made(Origin::Described, Kind::Other, Some("translation: a test reason"));
        made(Origin::Described, Kind::Other, Some("translation: a test reason"));
        made(Origin::Described, Kind::Other, Some("a second test reason"));
        assert_eq!(refused(Origin::Described, Kind::Other), before + 3);
        let reasons = REASONS.lock().unwrap().clone();
        let count = |why: &str| reasons.iter().find(|r| r.0 == Origin::Described && r.1 == Kind::Other && r.2 == why).map(|r| r.3);
        assert_eq!(count("translation: a test reason"), Some(2));
        assert_eq!(count("a second test reason"), Some(1));
        assert!(summary().contains("described/tessellation_or_geometry="));
    }
}
