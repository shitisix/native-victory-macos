//! A pixel shader that reads its barycentric VGPRs as data (not through `v_interp_*`), as title
//! pixel shader 5067d502a1b4ffb4 does on a path: the translator loads them as `SV_Barycentrics`
//! (Metal's `[[barycentric_coord]]` after the Metal Shader Converter), the console's (i, j) being
//! the weights of the second and third vertex. Hand-assembled GFX10 (llvm-mc -triple=amdgcn
//! -mcpu=gfx1030), our own vertices.

use super::described_rect_tests::{CLEAR, CORNERS, Rects, SIDE, centre, vertex_container};
use victory_backend::resources::Topology;

/// mrt0 = (i, j, attr0.x, 1) from v0 and v1 (PerspectiveCenter), which also interpolate attr0.x
/// (so that the guessed input address enables the pair, as the title's metadata does).
const BARYCENTRICS: [u32; 7] = [
    0xBEFC_0300, // s_mov_b32 m0, s0
    0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
    0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
    0x7E08_02F2, // v_mov_b32 v4, 1.0
    0xF800_180F, 0x0402_0100, // exp mrt0 v0, v1, v2, v4 done vm
    0xBF81_0000, // s_endpgm
];

/// The weights of [`CORNERS`] 1 and 2 at clip-space point `p` (w is 1: perspective and linear
/// barycentrics agree).
fn weights(p: [f32; 2]) -> [f32; 2] {
    let [a, b, c] = CORNERS;
    let det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    let (dx, dy) = (p[0] - a[0], p[1] - a[1]);
    let i = (dx * (c[1] - a[1]) - (c[0] - a[0]) * dy) / det;
    let j = ((b[0] - a[0]) * dy - dx * (b[1] - a[1])) / det;
    [i, j]
}

/// Pixels by each corner and by the centroid hold that point's (i, j); a pixel off the triangle
/// is not drawn.
#[test]
fn a_pixel_shader_reads_its_barycentrics_as_data() {
    let Some(mut r) = Rects::with_pixel(&BARYCENTRICS) else { return };
    let made = r.pipeline(&vertex_container(false, 0), false, false);
    let pixels = r.draw(&made, Topology::Triangles, |l| l.draw_instanced(3, 1, 0, 0).unwrap());
    // By corner 0 (top left), corner 1 (bottom left, the right angle), corner 2 (bottom right),
    // and the centroid.
    for (x, y) in [(4, 5), (4, 11), (10, 11), (6, 9)] {
        let (got, want) = (pixels[y * SIDE + x], weights(centre(x, y)));
        assert!(
            (got[0] - want[0]).abs() < 1e-3 && (got[1] - want[1]).abs() < 1e-3,
            "pixel ({x}, {y}): {got:?}, want {want:?}"
        );
    }
    assert_eq!(pixels[4 * SIDE + 11], [CLEAR; 2], "off the triangle");
}
