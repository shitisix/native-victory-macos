//! `VICTORY_WAVE_MODE=d3dmetal` (`shaders::WaveMode::D3dMetal`, `Options::wave64_as_wave32`) on the
//! GPU: a console wave of 64 lanes runs as two 32-lane host waves that know nothing of each
//! other, as the D3D12 host's programs run under D3DMetal. Synthetic GFX10 programs (as in
//! `split_wave_tests`), one group of one console wave, each run in both modes: what a lane reads
//! of its own console wave through a wave operation is the console's in halves, and its host
//! wave's here (by design); what lanes pass through LDS is the console's in both. Skipped
//! without the Metal Shader Converter.

use super::addr_tests::{CANARY, Fixture, VA_A, dispatch, halves, title, translate_io};
use crate::native::shaders;
use victory_shader::emit::Options;

const S_ENDPGM: u32 = 0xBF81_0000;
const V_LSHLREV_V1_2_V0: u32 = 0x3402_0082;
const GLOBAL_STORE_V2_AT_V1: [u32; 2] = [0xDC70_8000, 0x0002_0201];
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F;
/// Pool offset of `dst`, at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;

/// What the 64 lanes of one group store at `dst`, translated with `o` (LDS when `lds`).
fn run(words: &[u32], lds: bool, o: Options) -> Vec<u32> {
    let Some(mut t) = title() else { return Vec::new() };
    let f = Fixture::new(&t);
    let cs = translate_io(words, 5, u32::from(lds) << 15, 64, o);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(DST, 65);
    assert_eq!(got[64], CANARY, "past the group");
    got[..64].to_vec()
}

/// The two modes' results: halves (the console's), then unaware host waves.
fn both(words: &[u32], lds: bool) -> Option<(Vec<u32>, Vec<u32>)> {
    let console = run(words, lds, shaders::options());
    if console.is_empty() {
        return None;
    }
    Some((console, run(words, lds, shaders::unaware_waves(shaders::options()))))
}

/// `body` then `v2` stored at `dst[lane]`.
fn storing_v2(body: &[u32]) -> Vec<u32> {
    let mut w = body.to_vec();
    w.push(V_LSHLREV_V1_2_V0);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    w
}

#[test]
fn wave_mode_a_ballot_counts_the_host_waves_lanes() {
    // Each lane stores the count of lanes above 5 in its wave: 58 of the console's 64; 26 of the
    // first host wave's lanes (6..31), all 32 of the second's.
    let w = storing_v2(&[
        0x7D82_0085, // v_cmp_lt_u32 vcc, 5, v0
        0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
        0x7E04_0206, // v_mov_b32 v2, s6
    ]);
    let Some((console, unaware)) = both(&w, false) else { return };
    assert_eq!(console, [58; 64]);
    assert_eq!(unaware[..32], [26; 32]);
    assert_eq!(unaware[32..], [32; 32]);
}

#[test]
fn wave_mode_a_first_lane_read_is_the_host_waves_first_lane() {
    let w = storing_v2(&[
        0x7E0C_0500, // v_readfirstlane_b32 s6, v0
        0x7E04_0206, // v_mov_b32 v2, s6
    ]);
    let Some((console, unaware)) = both(&w, false) else { return };
    assert_eq!(console, [0; 64]);
    assert_eq!(unaware[..32], [0; 32]);
    assert_eq!(unaware[32..], [32; 32]);
}

#[test]
fn wave_mode_the_lane_index_is_the_host_waves() {
    let w = storing_v2(&[
        0xD765_0002, 0x0201_00C1, // v_mbcnt_lo_u32_b32 v2, -1, 0
        0xD766_0002, 0x0202_04C1, // v_mbcnt_hi_u32_b32 v2, -1, v2
    ]);
    let Some((console, unaware)) = both(&w, false) else { return };
    assert_eq!(console, (0..64).collect::<Vec<u32>>());
    assert_eq!(unaware, (0..64).map(|i| i % 32).collect::<Vec<u32>>());
}

#[test]
fn wave_mode_lds_passes_across_the_host_waves_as_on_the_console() {
    // Each lane writes its index to LDS and reads lane 63 - i's with no barrier (the console's
    // lockstep): the group barrier `narrow_waves` adds orders the two host waves.
    let w = storing_v2(&[
        V_LSHLREV_V1_2_V0,
        0xD834_0000, 0x0000_0001, // ds_write_b32 v1, v0
        0x4C06_00BF, // v_sub_nc_u32 v3, 63, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3
        S_WAITCNT_LGKM,
        0xD8D8_0000, 0x0200_0003, // ds_read_b32 v2, v3
        S_WAITCNT_LGKM,
    ]);
    let Some((console, unaware)) = both(&w, true) else { return };
    let want: Vec<u32> = (0..64).rev().collect();
    assert_eq!(console, want);
    assert_eq!(unaware, want);
}

#[test]
fn wave_mode_the_fallback_list_takes_only_the_listed_programs() {
    use shaders::WaveMode::*;
    // The list names programs as the log does: `pipeline::Shader`'s 16 hex digits of BLAKE3.
    let (a, b) = (b"container a".as_slice(), b"container b".as_slice());
    let list = vec![blake3::hash(a).to_hex()[..16].to_owned()];
    assert_eq!(shaders::mode_for(a, Halves, Some(&list)), Fallback);
    assert_eq!(shaders::mode_for(b, Halves, Some(&list)), Halves);
    assert_eq!(shaders::mode_for(a, Halves, None), Halves);
    // `VICTORY_WAVE_MODE` wins over the list.
    assert_eq!(shaders::mode_for(b, D3dMetal, Some(&list)), D3dMetal);
    assert_eq!(shaders::mode_for(a, D3dMetal, Some(&list)), D3dMetal);
}

/// What the 256 lanes of one group (four console waves) store at `dst`, translated with `o`.
fn run_group(words: &[u32], o: Options) -> Vec<u32> {
    let Some(mut t) = title() else { return Vec::new() };
    let f = Fixture::new(&t);
    let cs = translate_io(words, 5, 1 << 15, 256, o);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, 256)
}

/// Four console waves each publish in LDS slot `w` (their index) the OR of two flags (lanes 0..7
/// test one, in the lower host wave; lanes 40..43 the other, in the upper) and the maximum of
/// their lane ids over the lanes of either test (a whole-wave maximum, as 0c028454b58543f0's
/// per-tile depth range), the minimum word beside it unread; after the barrier every lane reads
/// its wave's slot. The console: flags 3 and maximum `64w + 43`. As unaware host waves each half
/// publishes its own half (flag 1 or 2, maximum `64w + 7` or `64w + 43`, whichever lands last);
/// with the slot writes merged (`Options::wave_slot_merges`), the console's.
#[test]
fn wave_mode_merged_wave_slots_hold_the_console_waves_result() {
    use victory_shader::emit::SlotMerge;
    #[rustfmt::skip]
    let w = [
        0x2C02_0086, // 0x000: v_lshrrev_b32_e32 v1, 6, v0
        0x3606_00BF, // 0x004: v_and_b32_e32 v3, 63, v0
        0xD4C4_0008, 0x0202_0688, // 0x008: v_cmp_gt_u32_e64 s[8:9], 8, v3
        0x4E08_06A8, // 0x010: v_subrev_nc_u32_e32 v4, 40, v3
        0xD4C4_000A, 0x0202_0884, // 0x014: v_cmp_gt_u32_e64 s[10:11], 4, v4
        0x888C_0A08, // 0x01c: s_or_b64 s[12:13], s[8:9], s[10:11]
        0xD501_0008, 0x0032_0080, // 0x020: v_cndmask_b32_e64 v8, 0, v0, s[12:13]
        0xBE80_25C1, // 0x028: s_or_saveexec_b64 s[0:1], -1
        0x7E04_0280, // 0x02c: v_mov_b32_e32 v2, 0
        0xD501_0002, 0x0002_1102, // 0x030: v_cndmask_b32_e64 v2, v2, v8, s[0:1]
        0x2804_04E9, 0xDE54_C102, // 0x038: v_max_u32_dpp v2, v2, v2 dpp8:[1,0,3,2,5,4,7,6]
        0x2804_04E9, 0x9360_1202, // 0x040: v_max_u32_dpp v2, v2, v2 dpp8:[2,2,0,0,6,6,4,4]
        0x2804_04E9, 0x0009_2402, // 0x048: v_max_u32_dpp v2, v2, v2 dpp8:[4,4,4,4,0,0,0,0]
        0x2804_04FA, 0xFF09_4002, // 0x050: v_max_u32_dpp v2, v2, v2 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
        0xD778_0003, 0x0201_0102, // 0x058: v_permlanex16_b32 v3, v2, 0, 0
        0x2804_0503, // 0x060: v_max_u32_e32 v2, v3, v2
        0xD760_0010, 0x0201_4102, // 0x064: v_readlane_b32 s16, v2, 32
        0x2804_0410, // 0x06c: v_max_u32_e32 v2, s16, v2
        0xD760_0010, 0x0201_0102, // 0x070: v_readlane_b32 s16, v2, 0
        0xBEFE_0400, // 0x078: s_mov_b64 exec, s[0:1]
        0x878E_7E08, // 0x07c: s_and_b64 s[14:15], s[8:9], exec
        0xBE8E_100E, // 0x080: s_bcnt1_i32_b64 s14, s[14:15]
        0x8506_8081, // 0x084: s_cselect_b32 s6, 1, 0
        0x878E_7E0A, // 0x088: s_and_b64 s[14:15], s[10:11], exec
        0xBE8E_100E, // 0x08c: s_bcnt1_i32_b64 s14, s[14:15]
        0x8507_8082, // 0x090: s_cselect_b32 s7, 2, 0
        0x8806_0706, // 0x094: s_or_b32 s6, s6, s7
        0x7E0E_0206, // 0x098: v_mov_b32_e32 v7, s6
        0x7E1A_0210, // 0x09c: v_mov_b32_e32 v13, s16
        0x7E18_0280, // 0x0a0: v_mov_b32_e32 v12, 0
        0xD765_0009, 0x0201_00C1, // 0x0a4: v_mbcnt_lo_u32_b32 v9, -1, 0
        0xD766_0009, 0x0202_12C1, // 0x0ac: v_mbcnt_hi_u32_b32 v9, -1, v9
        0xBE87_147E, // 0x0b4: s_ff1_i32_b64 s7, exec
        0xBE80_047E, // 0x0b8: s_mov_b64 s[0:1], exec
        0x3414_0282, // 0x0bc: v_lshlrev_b32_e32 v10, 2, v1
        0x7D24_1207, // 0x0c0: v_cmpx_eq_i32_e32 s7, v9
        0xD834_0000, 0x0000_070A, // 0x0c4: ds_write_b32 v10, v7
        0xBEFE_0400, // 0x0cc: s_mov_b64 exec, s[0:1]
        0x3416_0283, // 0x0d0: v_lshlrev_b32_e32 v11, 3, v1
        0xD838_0504, 0x000D_0C0B, // 0x0d4: ds_write2_b32 v11, v12, v13 offset0:4 offset1:5
        0xBF8C_C07F, // 0x0dc: s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // 0x0e0: s_barrier
        0xD8D8_0000, 0x0500_000A, // 0x0e4: ds_read_b32 v5, v10
        0xD8D8_0014, 0x0600_000B, // 0x0ec: ds_read_b32 v6, v11 offset:20
        0xBF8C_C07F, // 0x0f4: s_waitcnt lgkmcnt(0)
        0x340C_0C84, // 0x0f8: v_lshlrev_b32_e32 v6, 4, v6
        0x380A_0D05, // 0x0fc: v_or_b32_e32 v5, v5, v6
        0x3402_0082, // 0x100: v_lshlrev_b32_e32 v1, 2, v0
        0xDC70_8000, 0x0002_0501, // 0x104: global_store_dword v1, v5, s[2:3]
        0xBF81_0000, // 0x10c: s_endpgm
    ];
    let console = run_group(&w, shaders::options());
    if console.is_empty() {
        return;
    }
    static MERGES: &[(u32, [SlotMerge; 2])] =
        &[(0xc4, [SlotMerge::Or, SlotMerge::Store]), (0xd4, [SlotMerge::Store, SlotMerge::MaxI32])];
    let merged = run_group(&w, Options { wave_slot_merges: MERGES, ..shaders::unaware_waves(shaders::options()) });
    let unaware = run_group(&w, shaders::unaware_waves(shaders::options()));
    let want: Vec<u32> = (0..256).map(|i| 3 | (64 * (i / 64) + 43) << 4).collect();
    let per_wave = |v: &[u32]| (0..8).map(|h| v[32 * h]).collect::<Vec<_>>();
    let summary = format!(
        "halves {:x?} merged {:x?} unaware {:x?}",
        per_wave(&console),
        per_wave(&merged),
        per_wave(&unaware)
    );
    assert_eq!(console, want, "halves: {summary}");
    assert_eq!(merged, want, "unaware, merged: {summary}");
    // Not merged: each slot holds one half's (the reason for the merge).
    assert!(unaware.iter().all(|&x| x & 3 != 3), "{summary}");
}
