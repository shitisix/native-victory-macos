//! Title shaders on the native host: the console container translated to DXIL for a 32-lane
//! host (`Options { wave32_host: true, .. }`: the console's wave64 compute programs run as two host
//! waves), DXIL to a Metal library through the converter (`create_compute_pipeline` and
//! `create_render_pipeline` on the backend: every library is its own file name, because Metal
//! keeps libraries by URL), pipelines cached by the content of their DXIL, and what the host
//! cannot run refused, logged and counted instead of failing the submission.
//!
//! Title memory at addresses the shader computes is found through the page table of
//! `victory_shader`'s "Title memory", which `super::addr` fills with views of the pools
//! themselves (the pool-offset contract). What a translated shader needs
//! from the host that this one does not give yet, and is refused for: buffer views read from the
//! heap by index, the write marks of the shadow-copy design, and the page table for graphics
//! pipelines outside the guessed path (unless `VICTORY_STREAM_PIPELINES=1`). View addresses
//! (descriptors read as numbers) come from each heap's view-address table
//! (`NativeHost::view_addresses`; `VICTORY_VIEW_MARKS=0` refuses them).
//! See docs/metal-backend.md.

use super::list::{Binding, ComputePso};
use super::state::{self, Graphics};
use super::title::{Pipe, Title};
use std::collections::HashMap;
use std::sync::Arc;
use victory_backend::resources::*;
use victory_shader::emit::{HostShader, Options, SlotMerge};

/// The translation settings of the native host.
pub fn options() -> Options {
    Options {
        wave32_host: true,
        zero_copy_memory: true,
        // `VICTORY_NO_MESH_REPACK=1`: mesh outputs in their signature's order, as before.
        mesh_repack: !env_set!("VICTORY_NO_MESH_REPACK"),
        // `VICTORY_MESH_FIT=1` (experiment): clip distances left out of mesh shaders still too big.
        mesh_fit: env_set!("VICTORY_MESH_FIT"),
        // `VICTORY_LDS_ORDER_RELAX=1` (untested in game): lockstep LDS atomics that return a value translate.
        lds_order_relax: env_set!("VICTORY_LDS_ORDER_RELAX"),
        ..Options::default()
    }
}

/// How the console's wave64 compute programs run on the 32-lane host (`VICTORY_WAVE_MODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveMode {
    /// Each console wave as two host waves that exchange through group-shared memory
    /// (`Options::wave32_host`): the default.
    Halves,
    /// `VICTORY_WAVE_MODE=d3dmetal`: every program as the D3D12 host translates it under Wine
    /// (`narrow_waves`, no `wave32_host`), declaring `WaveSize(32)` where it would declare 64
    /// (`Options::wave64_as_wave32`): a console wave is two host waves unaware of each other.
    D3dMetal,
    /// `VICTORY_WAVE_MODE=fallback`: [`Self::Halves`], and a compute program the halves refuse
    /// is translated again as [`Self::D3dMetal`] does. What translates today is unchanged.
    Fallback,
}

/// The wave mode `VICTORY_WAVE_MODE` sets (`d3dmetal`, `fallback`; anything else: halves).
pub fn wave_mode() -> WaveMode {
    static MODE: std::sync::OnceLock<WaveMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_WAVE_MODE").as_deref() {
            Ok("d3dmetal") => WaveMode::D3dMetal,
            Ok("fallback") => WaveMode::Fallback,
            _ => WaveMode::Halves,
        };
        if mode != WaveMode::Halves {
            tracing::warn!(?mode, "VICTORY_WAVE_MODE: wave64 compute as unaware 32-lane host waves");
        }
        mode
    })
}

/// `o` for [`WaveMode::D3dMetal`]: the console's waves as the host's 32-lane waves, everything
/// else as `o` says.
pub fn unaware_waves(o: Options) -> Options {
    Options { wave32_host: false, narrow_waves: true, wave64_as_wave32: true, ..o }
}

/// [`unaware_waves`] for `container`, with the LDS writes it merges between the two host waves
/// of a console wave (`Options::wave_slot_merges`) where it is one of [`SLOT_MERGES`].
pub fn unaware_for(container: &[u8], o: Options) -> Options {
    let o = unaware_waves(o);
    let h = hash_of(container);
    match SLOT_MERGES.iter().find(|m| m.0 == h) {
        Some(m) => Options { wave_slot_merges: m.1, ..o },
        None => o,
    }
}

/// Programs whose console waves publish a result per wave in LDS for thread 0 to combine after
/// the title's barrier, by the byte offsets of those writes (`Options::wave_slot_merges`).
/// `0c028454b58543f0` (world depth per pixel and a per-tile depth range): each console wave's
/// flags (any lane of a test; ORed) and the maximum of its chosen depths (non-negative; maxed),
/// the minimum beside it unread.
pub const SLOT_MERGES: &[(&str, &[(u32, [SlotMerge; 2])])] = &[(
    "0c028454b58543f0",
    &[(0x7f8, [SlotMerge::Or, SlotMerge::Store]), (0x808, [SlotMerge::Store, SlotMerge::MaxI32])],
)];

/// The warm-up's converter (`victory translate --cache`, which runs before the title): makes the
/// Metal library a run makes of each translated shader, through the library cache a run reads
/// (`victory_metal::disk`, the `metal` folder beside the translations).
#[cfg(target_os = "macos")]
pub struct LibraryWarmup(victory_metal::msc::Msc);

#[cfg(target_os = "macos")]
impl LibraryWarmup {
    /// The installed converter (`VICTORY_MSC_DYLIB` overrides).
    pub fn open() -> Result<LibraryWarmup, String> {
        victory_metal::msc::Msc::try_open_default().map(LibraryWarmup)
    }

    /// Stops the log line of each slow conversion (the warm-up makes thousands).
    pub fn quiet() {
        victory_metal::msc::quiet_conversions();
    }

    /// `shader`'s library with the argument layout the host binds it by ([`Binding::layout`]),
    /// and for a mesh shader its group size too. The forms a draw's state picks (a pixel shader
    /// for integer targets or a second blend source) are made from the pipeline list instead.
    pub fn warm(&self, shader: &HostShader) -> Result<(), String> {
        let layout = Binding::of(shader).layout();
        let (stage, _) = self.0.convert_with(&shader.dxil, None, layout.as_ref(), false, 0).map_err(|e| e.to_string())?;
        if stage == victory_metal::msc::STAGE_MESH {
            self.0.mesh_threads(&shader.dxil, layout.as_ref()).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Library lookups that found their entry, and those that did not, since the start.
    pub fn counts() -> (u64, u64) {
        victory_metal::disk::counts()
    }
}

/// A console shader container as DXIL for the native host.
pub fn translate(container: &[u8]) -> Result<HostShader, String> {
    translate_cached(container, options())
}

/// [`victory_shader::emit::translate_with`] through the on-disk cache (`shader_cache::native_shader`),
/// in the [`wave_mode`]: the options are part of the key.
fn translate_cached(container: &[u8], o: Options) -> Result<HostShader, String> {
    translate_in(container, o, mode_for(container, wave_mode(), fallback_hashes()))
}

/// The wave mode of `container`: `mode`, except that without `VICTORY_WAVE_MODE` a program in
/// `list` ([`fallback_hashes`]) is [`WaveMode::Fallback`].
pub fn mode_for(container: &[u8], mode: WaveMode, list: Option<&[String]>) -> WaveMode {
    match (mode, list) {
        (WaveMode::Halves, Some(list)) if listed(container, list) => WaveMode::Fallback,
        (mode, _) => mode,
    }
}

/// `VICTORY_WAVE_FALLBACK_HASHES=<hash>[,<hash>...]` without `VICTORY_WAVE_MODE`: the programs
/// [`WaveMode::Fallback`] applies to, by the 16 hex digits the log names a shader by
/// (`compute <hash>`: [`hash_of`]); every other program stays in the halves. No cache key needs
/// the list: a translation is keyed by the options it was made with, and each mode's are its own.
pub fn fallback_hashes() -> Option<&'static [String]> {
    static LIST: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        let v = std::env::var("VICTORY_WAVE_FALLBACK_HASHES").ok()?;
        let list: Vec<String> =
            v.split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect();
        tracing::warn!(?list, "VICTORY_WAVE_FALLBACK_HASHES: these programs fall back to unaware 32-lane waves");
        Some(list)
    })
    .as_deref()
}

/// The name the log gives a shader container (`pipeline::Shader::hash`): the first 16 hex digits
/// of its BLAKE3 hash.
pub fn hash_of(container: &[u8]) -> String {
    blake3::hash(container).to_hex()[..16].to_owned()
}

/// Whether `container` is one of `list` ([`hash_of`]).
pub fn listed(container: &[u8], list: &[String]) -> bool {
    let h = hash_of(container);
    list.iter().any(|l| *l == h)
}

/// [`translate_cached`] in `mode`.
pub fn translate_in(container: &[u8], o: Options, mode: WaveMode) -> Result<HostShader, String> {
    // `VICTORY_FORM_LOG=<file>`: a line `hash<TAB>form` for each translation made (not for a cache hit).
    let once_as = |o: Options, form: Option<&'static str>| {
        crate::shader_cache::native_shader(container, &format!("{o:?}"), |c| {
            let made = victory_shader::emit::translate_with(c, o).map_err(|e| e.to_string());
            if let (Ok(s), Some(path)) = (&made, std::env::var_os("VICTORY_FORM_LOG")) {
                if form.is_none() || s.stage == victory_shader::HwStage::Cs {
                    use std::io::Write;
                    let form = form.unwrap_or_else(victory_shader::emit::last_form);
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                        let _ = writeln!(f, "{}\t{form}", hash_of(container));
                    }
                }
            }
            made
        })
    };
    let once = |o: Options| once_as(o, None);
    match mode {
        WaveMode::Halves => once(o),
        WaveMode::D3dMetal => once_as(unaware_for(container, o), Some("d3dmetal32")),
        WaveMode::Fallback => once(o).or_else(|why| match once_as(unaware_for(container, o), Some("fallback32")) {
            // Only compute programs: the options change nothing else.
            Ok(s) if s.stage == victory_shader::HwStage::Cs => {
                tracing::debug!(%why, "refused in halves; translated as unaware 32-lane waves");
                Ok(s)
            }
            _ => Err(why),
        }),
    }
}

/// A compute shader's container translated for dispatches of thread counts
/// (`Options::thread_counts`).
pub fn translate_threads(container: &[u8]) -> Result<HostShader, String> {
    translate_cached(container, Options { thread_counts: true, ..options() })
}

/// A guessed vertex shader's container translated to draw rectangle lists (`Options::rect_list`).
pub fn translate_rect(container: &[u8]) -> Result<HostShader, String> {
    translate_cached(container, Options { rect_list: true, ..options() })
}

/// A guessed vertex shader's container translated for rectangle lists or not, writing the
/// `TEXCOORD` parameters in `extra` (bit n) too: those its pixel shader reads and it does not write.
pub fn translate_extra(container: &[u8], rect: bool, extra: u32, copy_params: [u8; 32]) -> Result<HostShader, String> {
    translate_cached(container, Options { rect_list: rect, extra_params: extra, copy_params, ..options() })
}

/// Whether [`translate_extra`]'s translation is in the disk cache already.
pub fn extra_cached(container: &[u8], rect: bool, extra: u32, copy_params: [u8; 32]) -> bool {
    let o = Options { rect_list: rect, extra_params: extra, copy_params, ..options() };
    crate::shader_cache::native_present(container, &format!("{o:?}"))
}

thread_local! {
    /// The device of [`build_compute`] and [`build_mesh`], one a thread.
    static CHECK_METAL: Option<victory_metal::metal::Metal> = victory_metal::metal::Metal::new().ok();
}

/// Builds the compute pipeline state of a translated compute `shader` as a dispatch does
/// (`Title::make_compute`: the converter with the dispatch's root layout, then Metal), without a
/// title: for checks outside a run (`translate --cache --check`). The reason is the converter's
/// (`IRError code ...`) or Metal's.
pub fn build_compute(shader: &HostShader) -> Result<(), String> {
    use victory_backend::backend::ComputeBackend;
    if let Some(why) = unsupported(shader, true) {
        return Err(why.into());
    }
    threads_of(&shader.dxil).ok_or("no thread group size")?;
    let layout = Binding::of(shader).layout();
    CHECK_METAL.with(|m| {
        let m = m.as_ref().ok_or("no Metal device")?;
        let wait = std::time::Duration::from_secs(600);
        match m.create_compute_pipeline_within(&shader.dxil, layout.as_ref(), wait)? {
            Some(_) => Ok(()),
            None => Err("not compiled within 600 s".into()),
        }
    })
}

/// Builds the render pipeline state of a translated mesh shader `ms` and pixel shader `ps` with
/// the layouts a draw binds them by (`Title::make_render`), for checks outside a run. The state is
/// not a draw's: one RGBA8 target, no depth, no blending; what the check catches is what the
/// converter and Metal refuse of the two functions (the mesh size above all).
pub fn build_mesh(ms: &HostShader, ps: &HostShader) -> Result<(), String> {
    if let Some(why) = refusal(ms, Some(ps), true) {
        return Err(why.into());
    }
    let (ms_layout, ps_layout) = (Binding::of(ms).layout(), Binding::of(ps).layout());
    let (color, color_state) = ([Format::Rgba8Unorm], [ColorState::default()]);
    let desc = RenderPipelineDesc {
        vs: &ms.dxil,
        ps: Some(&ps.dxil),
        vs_layout: ms_layout.as_ref(),
        ps_layout: ps_layout.as_ref(),
        attributes: &[],
        streams: &[],
        color: &color,
        depth: None,
        depth_test: None,
        cull: Cull::None,
        color_state: &color_state,
        dual_source: false,
        stencil: None,
        raster: Raster::default(),
    };
    CHECK_METAL.with(|m| {
        let m = m.as_ref().ok_or("no Metal device")?;
        match m.create_render_pipeline_within(&desc, std::time::Duration::from_secs(600))? {
            Some(_) => Ok(()),
            None => Err("not compiled within 600 s".into()),
        }
    })
}

/// What the host cannot give a translated shader (the reason is the refusal's); `memory`: it can
/// give the page table (compute and guessed graphics shaders, and every graphics shader with
/// `VICTORY_STREAM_PIPELINES=1`). A shader that indexes the resource
/// heap itself is not refused here: the bound heaps are at the converter's heap slots for every
/// stage (`bind_root_render`, `bind_root` in `victory-metal`).
pub fn unsupported(shader: &HostShader, memory: bool) -> Option<&'static str> {
    if shader.memory_writes {
        return Some("marks the pages it writes (translated without zero_copy_memory)");
    }
    if shader.memory && !memory {
        return Some("reads title memory through the page table in a graphics pipeline");
    }
    // The host has no write marks (with `zero_copy_memory` every view is of the title's own
    // memory, so nothing needs marking, and `options` never asks for them).
    if shader.view_marks || (shader.view_addresses && !view_addresses()) {
        return Some("needs view addresses or write marks");
    }
    None
}

/// Whether shaders that read descriptors' dwords as numbers get the heap's view-address table
/// (`NativeHost::view_addresses`); `VICTORY_VIEW_MARKS=0` refuses them again, as before the table.
pub fn view_addresses() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_MARKS").is_none_or(|v| v != "0"))
}

/// Why a vertex shader and pixel shader cannot be a pipeline of the host, if they cannot.
fn refusal(vs: &HostShader, ps: Option<&HostShader>, memory: bool) -> Option<&'static str> {
    for s in [Some(vs), ps].into_iter().flatten() {
        if let Some(why) = unsupported(s, memory) {
            return Some(why);
        }
    }
    None
}

/// The thread-group size a compute container declares (`PSV0`'s runtime info).
pub fn threads_of(dxil: &[u8]) -> Option<[usize; 3]> {
    use victory_shader::{Container, FourCC};
    let container = Container::parse(dxil).ok()?;
    let part = container.part(FourCC::PSV0)?;
    // The runtime info is 48 bytes from version 2 on; the group size is its last three words.
    if u32::from_le_bytes(part.data.get(..4)?.try_into().ok()?) < 48 {
        return None;
    }
    let d = part.data.get(40..52)?;
    let n = |k: usize| u32::from_le_bytes(d[k * 4..k * 4 + 4].try_into().unwrap()) as usize;
    Some([n(0), n(1), n(2)]).filter(|t| t.iter().all(|&n| n > 0))
}

/// Counts of what the shader path did, and why it refused what it did.
#[derive(Default, Debug, Clone)]
pub struct ShaderStats {
    /// Pipelines made.
    pub pipelines: u64,
    /// Pipelines served from the library cache.
    pub cached: u64,
    /// Times a pipeline was not compiled within `Title::compile_wait`: its work is dropped that
    /// time and nothing is cached, so a later use picks the pipeline up.
    pub put_off: u64,
    /// Refusals, by reason, with how often.
    pub refused: Vec<(String, u64)>,
}

impl ShaderStats {
    /// All refusals.
    pub fn refusals(&self) -> u64 {
        self.refused.iter().map(|r| r.1).sum()
    }

    /// A pipeline refused for `reason` before any of its shaders was translated.
    pub fn refuse_pipeline(&mut self, what: &str, reason: &str) {
        self.refuse(what, reason.into());
    }

    fn refuse(&mut self, what: &str, reason: String) {
        super::paths::note_reason(&reason);
        let key = format!("{what}: {reason}");
        match self.refused.iter_mut().find(|r| r.0 == key) {
            Some(r) => r.1 += 1,
            None => {
                tracing::warn!(shader = what, %reason, "title shader refused; its work is dropped");
                if self.refused.len() < 256 {
                    self.refused.push((key, 1));
                }
            }
        }
    }
}

/// The pipelines made, by the content of their DXIL (and, for graphics, their state).
pub struct Libraries<B: GraphicsBackend> {
    compute: HashMap<[u8; 32], Pipe<B>>,
    render: HashMap<[u8; 32], Pipe<B>>,
}

impl<B: GraphicsBackend> Default for Libraries<B> {
    fn default() -> Self {
        Libraries {
            compute: HashMap::new(),
            render: HashMap::new(),
        }
    }
}

impl<B: PresentBackend> Title<B> {
    /// The compute pipeline of a translated shader: from the cache when its DXIL was converted
    /// before, else converted now. [`Pipe::Refused`] (counted) when the host cannot run it.
    pub fn compute_pipe(&mut self, shader: &HostShader, name: &str) -> Pipe<B> {
        // Shaders indexing the heap themselves run: the heaps are bound for compute as for render
        // (`heap_tests::a_compute_shader_loads_a_texture_by_heap_index`).
        if let Some(why) = unsupported(shader, true) {
            self.shaders.refuse(name, why.into());
            return Pipe::Refused;
        }
        let key = *blake3::hash(&shader.dxil).as_bytes();
        if let Some(p) = self.libraries.compute.get(&key) {
            self.shaders.cached += 1;
            return p.clone();
        }
        let put_off = self.shaders.put_off;
        let made = self.make_compute(shader, name);
        if self.shaders.put_off == put_off {
            self.libraries.compute.insert(key, made.clone());
        }
        made
    }

    fn make_compute(&mut self, shader: &HostShader, name: &str) -> Pipe<B> {
        let Some(threads) = threads_of(&shader.dxil) else {
            self.shaders.refuse(name, "no thread group size".into());
            return Pipe::Refused;
        };
        // Translator output carries no root signature: the argument buffer is laid out by the
        // binding the host fills it by.
        let binding = Binding { name: name.into(), ..Binding::of(shader) };
        let made = self.host.backend.create_compute_pipeline_within(&shader.dxil, binding.layout().as_ref(), self.compile_wait);
        match made {
            Ok(None) => self.put_off(),
            Ok(Some(pso)) => {
                self.shaders.pipelines += 1;
                self.host.backend.name_pipeline(&pso, name);
                Pipe::Compute(Arc::new(ComputePso {
                    pso,
                    threads,
                    binding: Some(binding),
                    ambient: Default::default(),
                }))
            }
            Err(e) => {
                self.shaders.refuse(name, format!("conversion: {e}"));
                Pipe::Refused
            }
        }
    }

    /// The render pipeline of a translated vertex shader, pixel shader and graphics state.
    pub fn render_pipe(
        &mut self,
        vs: &HostShader,
        ps: Option<&HostShader>,
        graphics: &Graphics,
        name: &str,
    ) -> Pipe<B> {
        // The page table is the last root parameter of either stage's layout (`Binding::layout`),
        // and every draw with a binding that reads memory is given it (`NativeHost::memory_args`),
        // guessed or not. Described pipelines are given it with `VICTORY_STREAM_PIPELINES=1`.
        let memory = graphics.is_guessed() || crate::pipeline::stream_pipelines();
        if let Some(why) = refusal(vs, ps, memory) {
            self.shaders.refuse(name, why.into());
            return Pipe::Refused;
        }
        let mut h = blake3::Hasher::new();
        h.update(&vs.dxil);
        h.update(ps.map_or(&[][..], |p| &p.dxil));
        h.update(format!("{graphics:?}").as_bytes());
        // The arguments are part of the pipeline's binding.
        h.update(format!("{:?}{:?}", vs.user_data, ps.map(|p| &p.user_data)).as_bytes());
        let key = *h.finalize().as_bytes();
        if let Some(p) = self.libraries.render.get(&key) {
            self.shaders.cached += 1;
            return p.clone();
        }
        let put_off = self.shaders.put_off;
        let made = self.make_render(vs, ps, graphics, name);
        if self.shaders.put_off == put_off {
            self.libraries.render.insert(key, made.clone());
        }
        made
    }

    /// A pipeline Metal is still compiling: no pipeline this time, and the caller caches nothing.
    fn put_off(&mut self) -> Pipe<B> {
        self.shaders.put_off += 1;
        if self.shaders.put_off.is_power_of_two() {
            tracing::info!(put_off = self.shaders.put_off, "pipelines put off for their compiles so far");
        }
        Pipe::Refused
    }

    fn make_render(
        &mut self,
        vs: &HostShader,
        ps: Option<&HostShader>,
        g: &Graphics,
        name: &str,
    ) -> Pipe<B> {
        let parts = match RenderParts::of(vs, ps, g) {
            Ok(p) => p,
            Err(why) => {
                self.shaders.refuse(name, why);
                return Pipe::Refused;
            }
        };
        if g.raster().conservative {
            tracing::info!(name, color = ?parts.color, depth = ?parts.depth, "pipeline asks for conservative rasterization");
        }
        if env_set!("VICTORY_TRACE_PIPES") {
            tracing::info!(name, stencil = ?g.stencil(), depth = ?g.depth_test(), color_state = ?parts.color_state, "guessed pipeline state");
        }
        let vs_binding = Binding { name: name.into(), ..Binding::of(vs) };
        let ps_binding = ps
            .map(|ps| Binding { name: name.into(), ..Binding::of(ps) })
            .filter(|b| b.memory || b.view_addresses || b.dwords > 0 || !b.views.is_empty());
        match self.host.backend.create_render_pipeline_within(&parts.desc(vs, ps, g), self.compile_wait) {
            Ok(None) => self.put_off(),
            Ok(Some(p)) => {
                self.shaders.pipelines += 1;
                Pipe::Render(Arc::new(p), Some(Arc::new(Binding {
                    ps: ps_binding.map(Arc::new),
                    ..vs_binding
                })))
            }
            Err(e) => {
                self.shaders.refuse(name, format!("conversion: {e}"));
                Pipe::Refused
            }
        }
    }

    /// A translation that failed, counted.
    pub fn refused_translation(&mut self, name: &str, reason: String) {
        self.shaders.refuse(name, format!("translation: {reason}"));
    }
}

/// What a render pipeline of translated shaders and a graphics state is described by, apart from
/// the shaders' DXIL: the parts of [`RenderPipelineDesc`] the host derives (the vertex layout, the
/// target formats and blend states, the argument layouts). Made on the title's thread for a
/// draw, and off it for the pipeline list (`super::pipeline_list`).
pub struct RenderParts {
    attributes: Vec<VertexAttr>,
    streams: Vec<VertexStream>,
    color: Vec<Format>,
    depth: Option<Format>,
    color_state: Vec<ColorState>,
    dual_source: bool,
    vs_layout: Option<victory_backend::backend::RootLayout>,
    ps_layout: Option<victory_backend::backend::RootLayout>,
}

impl RenderParts {
    /// The parts for `vs`, `ps` and `g`, or why the host refuses the pipeline.
    pub fn of(vs: &HostShader, ps: Option<&HostShader>, g: &Graphics) -> Result<RenderParts, String> {
        let reads = state::vertex_inputs(&vs.dxil).ok_or("no input signature")?;
        let (mut attributes, streams) =
            g.vertex_layout(&reads).ok_or("the vertex shader reads an input the layout lacks")?;
        // A system value ahead of the attributes takes an attribute number: described as the
        // attribute after it, which the converter's function ignores.
        for at in state::system_gaps(&vs.dxil) {
            if let Some(next) = attributes.get(at).copied() {
                attributes.insert(at, next);
            }
        }
        // Resolve colour and depth formats, reporting unknown formats as refusals.
        let color = g.color_formats().map_err(|dxgi| format!("unknown target format {dxgi}"))?;
        let depth = g.depth_format().map_err(|dxgi| format!("unknown depth format {dxgi}"))?;
        if g.samples > 1 {
            return Err("multisampled targets".into());
        }
        let color_state = g.color_state();
        // A pixel shader with one output more than there are targets feeds target 0's second
        // blend source; the converter must be told, or Metal refuses the pipeline.
        let targets = ps.map_or_else(Vec::new, |p| state::pixel_targets(&p.dxil));
        let dual_source = state::dual_source(color.len(), &targets, &color_state);
        // As for compute: without the host's layout the converter makes the user-data block a
        // root CBV (a pointer), while the host writes its dwords inline, so the shader reads its
        // user data (descriptor table offsets, root constants) from address 0.
        Ok(RenderParts {
            attributes,
            streams,
            color,
            depth,
            color_state,
            dual_source,
            vs_layout: Binding::of(vs).layout(),
            ps_layout: ps.map(Binding::of).and_then(|b| b.layout()),
        })
    }

    /// The backend's description of the pipeline.
    pub fn desc<'a>(&'a self, vs: &'a HostShader, ps: Option<&'a HostShader>, g: &Graphics) -> RenderPipelineDesc<'a> {
        let depth = self.depth;
        RenderPipelineDesc {
            vs: &vs.dxil,
            ps: ps.map(|p| &p.dxil[..]),
            vs_layout: self.vs_layout.as_ref(),
            ps_layout: self.ps_layout.as_ref(),
            attributes: &self.attributes,
            streams: &self.streams,
            color: &self.color,
            depth,
            depth_test: depth.and(g.depth_test()),
            cull: g.cull(),
            color_state: &self.color_state,
            dual_source: self.dual_source,
            stencil: depth.and(g.stencil()),
            raster: g.raster(),
        }
    }
}
