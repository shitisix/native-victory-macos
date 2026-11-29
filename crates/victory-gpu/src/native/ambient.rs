//! An estimate of the indirect light the title traces rays for, written over its own result.
//!
//! The title's diffuse indirect light comes from its screen probes, whose rays walk a BVH in
//! compute. On this host the traced passes run, yet the resolve of the probes
//! (`CS_ScreenProbes_TemporalResolve_*`) leaves the sky's light outdoors, zero indoors, and blocks
//! of stale probe memory: walls and the shadowed side of a face are black. Measured on a captured
//! frame of the cell scene (2560x1440, 51 % of texels zero, the walls' mean luminance 0.003 against
//! 0.06 through the window).
//!
//! Right after that program, and after the two it reads from, the backend runs the estimate
//! ([`victory_backend::resources::Pass::Ambient`], `victory_metal::ambient`). The idea and the method
//! are those of the Windows forks that show the reference picture: beloooo
//! (VIctory-Belobug-AMD, 06031237, 4f45ab88, cd9f78ce), codec_d / avatarmanz (cool_fox, on
//! VIctory-7900XTX: `crates/victory-gpu/src/ambient.rs`, hooked after the dispatch in `draw.rs`),
//! and VIctory-7900XTX's scrub of magenta probes; GPL-3.0-or-later, like this tree.
//!
//! The programs are found by their names in the container, the images by the root table entry
//! the program has them at (the same places in every variant of each program), and checked by
//! format and size before anything runs.
//!
//! guess: the forks' constants (the camera's near plane 0.1 and vertical half-angle tangent 0.45,
//! a slow mean of 4 % a frame, the program's own light bounded at 4 times the estimate) are
//! taken as they are; they were tuned against the reference on Windows.
//!
//! Switches (read once):
//! - `VICTORY_AMBIENT=<share>`: the share of the estimate, default 0.8 (the forks' launchers);
//!   `0` or `off`: the title's own output, untouched. `constant:<level>`: beloooo's constant.
//! - `VICTORY_AMBIENT_AIR=<multiple>`: the most the air of a room scatters, as a multiple of the
//!   light around, default 1.5 (cool_fox: it clears a milky veil indoors); `0`: as the title has it.
//! - `VICTORY_AMBIENT_SHADE=<strength>,<radius in metres>`: the shade in creases, default 1,0.6.
//! - `VICTORY_AMBIENT_HUE=frame`: the estimate keeps the colour it finds in the frame, as the forks
//!   have it. By default it takes the hue of the title's own ambient map
//!   (`CS_AmbientCubeIBR_Paraboloid`, fb9c7f430da14c4c, once it runs) and keeps only its own
//!   luminance: the frame's colour turned the walls grey-blue where the title's light is warm.

use victory_backend::resources::{AmbientRole, AmbientSettings};

/// The program's part, by its name in the container (compute containers only).
pub fn role(container: &[u8]) -> Option<AmbientRole> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(AmbientRole::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(AmbientRole::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(AmbientRole::Air)
    } else if has(b"CS_AmbientCubeIBR_Paraboloid") {
        Some(AmbientRole::Cube)
    } else if has(b"CS_SpatialFilterAlpha") {
        Some(AmbientRole::Alpha)
    } else if has(b"CS_UpdateHistory") {
        Some(AmbientRole::Reflect)
    } else {
        None
    }
}

/// Root parameter and dword offset in its table of the image each role works on, and of the
/// resolve's depth.
pub const LIGHT: (usize, usize) = (1, 176);
pub const DEPTH: (usize, usize) = (0, 464);
pub const RADIANCE: (usize, usize) = (1, 16);
pub const AIR: (usize, usize) = (1, 32);
/// Where `CS_SpatialFilterAlpha` writes the light of transparent surfaces and particles (a
/// volume of R11G11B10) and where `CS_UpdateHistory` keeps the reflections (R32_UINT of
/// R9G9B9E5), as El1xr / mandy measured them on the same programs (their AIR and RADIANCE
/// slots equal ours).
pub const ALPHA: (usize, usize) = (1, 24);
pub const REFLECTIONS: (usize, usize) = (1, 40);

/// Where the image of `role` is (`None`: the ambient map, found by its size, [`CUBE_SIZE`]).
pub fn image_slot(role: AmbientRole) -> Option<(usize, usize)> {
    match role {
        AmbientRole::Resolve => Some(LIGHT),
        AmbientRole::Radiance => Some(RADIANCE),
        AmbientRole::Air => Some(AIR),
        AmbientRole::Alpha => Some(ALPHA),
        AmbientRole::Reflect => Some(REFLECTIONS),
        AmbientRole::Cube => None,
    }
}

/// The size of the ambient map `CS_AmbientCubeIBR_Paraboloid` writes (fb9c7f430da14c4c: one
/// 128x128 RGBA16F unordered-access view among its tables' first entries).
pub const CUBE_SIZE: u32 = 128;

const DEFAULT_LEVEL: f32 = 0.8;
const DEFAULT_AIR: f32 = 1.5;
const DEFAULT_SHADE: [f32; 2] = [1.0, 0.6];

fn number(text: &str) -> Option<f32> {
    text.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0)
}

/// The settings `VICTORY_AMBIENT`, `VICTORY_AMBIENT_AIR` and `VICTORY_AMBIENT_SHADE` give
/// (`None`: unset); `None` back when the estimate is off.
pub fn parse(level: Option<&str>, air: Option<&str>, shade: Option<&str>) -> Option<AmbientSettings> {
    parse_all(level, air, shade, None)
}

/// [`parse`] with `VICTORY_AMBIENT_HUE` (`frame`: the forks' neutral colour from the frame;
/// anything else or unset: the title's ambient map's hue).
pub fn parse_all(level: Option<&str>, air: Option<&str>, shade: Option<&str>, hue: Option<&str>) -> Option<AmbientSettings> {
    let level = level.map(str::trim).filter(|s| !s.is_empty());
    let (level, constant) = match level {
        None => (DEFAULT_LEVEL, 0.0),
        Some("off") => return None,
        Some(s) => match s.strip_prefix("constant:") {
            Some(c) => (0.0, number(c)?),
            None => (number(s)?, 0.0),
        },
    };
    if level <= 0.0 && constant <= 0.0 {
        return None;
    }
    let air = air.map(str::trim).filter(|s| !s.is_empty()).map_or(Some(DEFAULT_AIR), number).unwrap_or(DEFAULT_AIR);
    let mut s = DEFAULT_SHADE;
    for (to, v) in s.iter_mut().zip(shade.unwrap_or("").split(',')) {
        if let Some(v) = number(v) {
            *to = v;
        }
    }
    let cube_hue = hue.map(str::trim) != Some("frame");
    Some(AmbientSettings { level, constant, shade: s, air, cube_hue, alpha: 0.0, reflect: 0.0 })
}

thread_local! {
    /// Settings a test puts in place of the environment's.
    static TEST: std::cell::Cell<Option<Option<AmbientSettings>>> = const { std::cell::Cell::new(None) };
}

/// The settings in effect (`None`: off).
pub fn settings() -> Option<AmbientSettings> {
    if let Some(s) = TEST.with(std::cell::Cell::get) {
        return s;
    }
    static SET: std::sync::OnceLock<Option<AmbientSettings>> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        let var = |n: &str| std::env::var(n).ok();
        let mut s = parse_all(
            var("VICTORY_AMBIENT").as_deref(),
            var("VICTORY_AMBIENT_AIR").as_deref(),
            var("VICTORY_AMBIENT_SHADE").as_deref(),
            var("VICTORY_AMBIENT_HUE").as_deref(),
        );
        if let Some(s) = s.as_mut() {
            (s.alpha, s.reflect) = bounds(var("VICTORY_AMBIENT_ALPHA").as_deref(), var("VICTORY_REFLECT_MOST").as_deref());
        }
        tracing::info!(settings = ?s, "an estimate of the indirect light over the title's (VICTORY_AMBIENT, VICTORY_AMBIENT_AIR, VICTORY_AMBIENT_SHADE)");
        s
    })
}

/// `VICTORY_AMBIENT_ALPHA=<multiple>` (the light of particles and transparent surfaces) and
/// `VICTORY_REFLECT_MOST=<multiple>` (reflections), both off (0) unless set to a number above 0;
/// `1` or `on` is read as the values the forks use (4 and 0.5).
pub fn bounds(alpha: Option<&str>, reflect: Option<&str>) -> (f32, f32) {
    let one = |v: Option<&str>, on: f32| match v.map(str::trim) {
        None | Some("") | Some("0") | Some("off") => 0.0,
        Some("on") => on,
        Some(s) => number(s).unwrap_or(0.0),
    };
    (one(alpha, 4.0), one(reflect, 0.5))
}

/// Puts `s` in place of the environment's settings on this thread (tests).
#[doc(hidden)]
pub fn set_for_tests(s: Option<AmbientSettings>) {
    TEST.with(|t| t.set(Some(s)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches() {
        let on = |l, a, s| parse(l, a, s);
        let d = on(None, None, None).unwrap();
        assert_eq!((d.level, d.constant, d.air, d.shade), (0.8, 0.0, 1.5, [1.0, 0.6]));
        assert_eq!(on(Some("0"), None, None), None);
        assert_eq!(on(Some("off"), None, None), None);
        assert_eq!(on(Some("nonsense"), None, None), None);
        assert_eq!(on(Some("1.2"), Some("0"), None).map(|s| (s.level, s.air)), Some((1.2, 0.0)));
        let c = on(Some("constant:0.3"), None, Some("0.5,1")).unwrap();
        assert_eq!((c.level, c.constant, c.shade), (0.0, 0.3, [0.5, 1.0]));
        assert_eq!(on(Some("constant:nan"), None, None), None);
        assert!(d.cube_hue);
        assert!(!parse_all(None, None, None, Some("frame")).unwrap().cube_hue);
    }

    #[test]
    fn bounds_are_off_unless_asked() {
        assert_eq!(bounds(None, None), (0.0, 0.0));
        assert_eq!(bounds(Some("0"), Some("")), (0.0, 0.0));
        assert_eq!(bounds(Some("on"), Some("on")), (4.0, 0.5));
        assert_eq!(bounds(Some("2"), Some("0.25")), (2.0, 0.25));
        assert_eq!(bounds(Some("nan"), Some("x")), (0.0, 0.0));
        assert_eq!((parse(None, None, None).unwrap().alpha, parse(None, None, None).unwrap().reflect), (0.0, 0.0));
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."), Some(AmbientRole::Resolve));
        assert_eq!(role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."), Some(AmbientRole::Radiance));
        assert_eq!(role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"), Some(AmbientRole::Air));
        assert_eq!(role(b"CS_AmbientCubeIBR_Paraboloid_3004dd1a_Wrapped"), Some(AmbientRole::Cube));
        assert_eq!(role(b"..indirect_light_probes:CS_SpatialFilterAlpha_08e7839f_Wrapped.."), Some(AmbientRole::Alpha));
        assert_eq!(role(b"..CS_VarianceFilterAlpha_b92710bc_Wrapped.."), None);
        assert_eq!(role(b"CS_UpdateHistory_1234"), Some(AmbientRole::Reflect));
        assert_eq!(role(b"CS_TemporalResolve"), None);
    }
}
