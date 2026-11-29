//! Vertex and instance ids of translated vertex shaders on Metal, for draws whose first vertex,
//! base vertex or first instance is not 0: the console's (D3D's `SV_VertexID` and
//! `SV_InstanceID`, GFX10's v0 and v3) start at 0 for a draw from any first vertex and instance,
//! and are the index values, without the base vertex, for an indexed draw. The converted shader
//! makes them from the draw arguments the host binds at buffer 4 (`IRRuntimeDrawParams`, or the
//! indirect record itself). A stream pipeline's vertex shader puts a triangle on the target only
//! for the ids it expects. Hand-assembled GFX10 (llvm-mc -triple=amdgcn -mcpu=gfx1030).

use super::described_rect_tests::{CLEAR, Made, Rects, SIDE, centre, words};
use victory_backend::resources::Topology;
use victory_shader::emit::graphics::{StreamElement, stream_vertex_container};

/// No inputs: vertex ids `base`, `base + 1` and `base + 2` of instance `instance` are the corners
/// (-0.5, 0.5), (-0.5, -0.5) and (0.5, -0.5), exported as the position and as param0; another
/// vertex id is the second corner, and another instance is moved 4 to the right, off the target.
fn ids(base: u32, instance: u32) -> Vec<u8> {
    assert!(base + 2 <= 64 && instance <= 64, "inline constants");
    let code = [
        0x7E14_02F1, // v_mov_b32 v10, -0.5
        0x7E16_02F0, // v_mov_b32 v11, 0.5
        0x7E18_02F6, // v_mov_b32 v12, 4.0
        0x7E1C_0280, // v_mov_b32 v14, 0
        0x7D84_0680 + instance, // v_cmp_eq_u32 vcc, instance, v3
        0x021A_1D0C, // v_cndmask_b32 v13, v12, v14, vcc
        0x7D84_0080 + base + 2, // v_cmp_eq_u32 vcc, base + 2, v0
        0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
        0x0604_1B02, // v_add_f32 v2, v2, v13
        0x7D84_0080 + base, // v_cmp_eq_u32 vcc, base, v0
        0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0C_02F2, // v_mov_b32 v6, 1.0
        0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
        0xF800_020F, 0x0604_0302, // exp param0 v2, v3, v4, v6
        0xBF81_0000, // s_endpgm
    ];
    let param = [StreamElement { name: "TEXCOORD", index: 0, channels: 4, reg: 0 }];
    stream_vertex_container(&words(&code), &[], &param)
}

const RECORD: usize = 4096;
const INDICES: usize = 8192;

/// Whether the triangle of [`ids`] was drawn: the pixel by its right angle holds its centre, the
/// one past its long side nothing.
fn drawn(pixels: &[[f32; 2]]) -> bool {
    let (inside, want) = (pixels[11 * SIDE + 4], centre(4, 11));
    let hit = (inside[0] - want[0]).abs() < 1e-4 && (inside[1] - want[1]).abs() < 1e-4;
    hit && pixels[4 * SIDE + 11] == [CLEAR; 2]
}

struct Ids {
    r: Rects,
}

impl Ids {
    fn new() -> Option<Ids> {
        let r = Rects::new()?;
        // 16-bit indices 4, 5, 6 (the vertex ids of an indexed draw, whatever its base vertex).
        r.pool.write(INDICES, &[4u16, 5, 6, 0]);
        Some(Ids { r })
    }

    fn pipeline(&mut self, base: u32, instance: u32) -> Made {
        self.r.pipeline(&ids(base, instance), false, false)
    }

    /// Whether the shader of `base` and `instance` draws its triangle in what `draw` records.
    fn draws(&mut self, base: u32, instance: u32, draw: impl FnOnce(&mut super::NativeList<victory_metal::metal::Metal>, u64)) -> bool {
        let made = self.pipeline(base, instance);
        let pool = &self.r.pool;
        let indices = pool.va(INDICES);
        let record = pool.va(RECORD);
        drawn(&self.r.draw(&made, Topology::Triangles, |l| {
            l.set_index_buffer_view(indices, 8, false);
            draw(l, record)
        }))
    }
}

/// A direct draw from vertex 5: the ids are 0 to 2, not 5 to 7.
#[test]
fn a_draw_from_a_later_first_vertex_reads_vertex_ids_from_0() {
    let Some(mut t) = Ids::new() else { return };
    assert!(t.draws(0, 0, |l, _| l.draw_instanced(3, 1, 5, 0).unwrap()), "ids 0 to 2");
    assert!(!t.draws(5, 0, |l, _| l.draw_instanced(3, 1, 5, 0).unwrap()), "ids 5 to 7");
}

/// An indexed draw of indices 4, 5, 6 with base vertex 7: the ids are the indices, not 11 to 13.
#[test]
fn an_indexed_draw_with_a_base_vertex_reads_the_index_values() {
    let Some(mut t) = Ids::new() else { return };
    assert!(t.draws(4, 0, |l, _| l.draw_indexed_instanced(3, 1, 0, 7, 0).unwrap()), "ids 4 to 6");
    assert!(!t.draws(11, 0, |l, _| l.draw_indexed_instanced(3, 1, 0, 7, 0).unwrap()), "ids 11 to 13");
}

/// Two instances from instance 4: their ids are 0 and 1, not 4 and 5.
#[test]
fn an_instanced_draw_from_a_later_first_instance_reads_instance_ids_from_0() {
    let Some(mut t) = Ids::new() else { return };
    assert!(t.draws(0, 1, |l, _| l.draw_instanced(3, 2, 0, 4).unwrap()), "instance 1");
    assert!(!t.draws(0, 5, |l, _| l.draw_instanced(3, 2, 0, 4).unwrap()), "instance 5");
}

/// The same through `ExecuteIndirect` records, read on the GPU: from vertex 5, from instance 4,
/// and indexed with base vertex 7.
#[test]
fn indirect_draws_read_the_same_vertex_and_instance_ids() {
    let Some(mut t) = Ids::new() else { return };
    let mut indirect = |base: u32, instance: u32, record: &[u32], indexed: bool| {
        t.r.pool.write(RECORD, record);
        t.draws(base, instance, |l, at| l.draw_indirect(at, indexed).unwrap())
    };
    assert!(indirect(0, 0, &[3, 1, 5, 0], false), "ids 0 to 2 from vertex 5");
    assert!(!indirect(5, 0, &[3, 1, 5, 0], false), "ids 5 to 7");
    assert!(indirect(0, 1, &[3, 2, 0, 4], false), "instance 1 from instance 4");
    assert!(!indirect(0, 5, &[3, 2, 0, 4], false), "instance 5");
    assert!(indirect(4, 0, &[3, 1, 0, 7, 0], true), "indices 4 to 6 with base vertex 7");
    assert!(!indirect(11, 0, &[3, 1, 0, 7, 0], true), "ids 11 to 13");
}
