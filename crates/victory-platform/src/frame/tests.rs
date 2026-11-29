use super::writer::{critical, gpu_in, header};
use super::*;

#[test]
fn sections_map_to_columns() {
    assert_eq!(col_of_section("section submit.encode.render.draw"), Some(Col::Encode));
    assert_eq!(col_of_section("section submit.commit"), Some(Col::Encode));
    assert_eq!(col_of_section("section submit.prep.descriptors.mirror"), Some(Col::Prep));
    assert_eq!(col_of_section("section mirror.entry"), Some(Col::Prep));
    assert_eq!(col_of_section("section submit.texture.probe_blank"), Some(Col::TexProbe));
    assert_eq!(col_of_section("section submit.texture.detile"), Some(Col::TexDetile));
    assert_eq!(col_of_section("section submit.texture.upload"), Some(Col::Textures));
    assert_eq!(col_of_section("section mirror.queued"), Some(Col::DeviceMirror));
    assert_eq!(col_of_section("section submit.other"), Some(Col::SubmitHost));
    assert_eq!(col_of_section("section pipeline.make"), Some(Col::Pipeline));
    assert_eq!(col_of_section("section fence.wait"), Some(Col::GpuWait));
    assert_eq!(col_of_section("section wait.semaphore"), Some(Col::TitleWait));
    assert_eq!(col_of_section("section pipeline.lookup"), None);
}

#[test]
fn nested_spans_count_self_time_once() {
    set_enabled_quiet(true);
    let (outer, inner) = std::thread::spawn(|| {
        let a = enter(Col::SubmitHost);
        std::thread::sleep(std::time::Duration::from_millis(20));
        let b = enter(Col::Encode);
        std::thread::sleep(std::time::Duration::from_millis(30));
        exit(b);
        exit(a);
        local(|l| (l.table.cols[Col::SubmitHost as usize].load(Relaxed), l.table.cols[Col::Encode as usize].load(Relaxed))).unwrap()
    })
    .join()
    .unwrap();
    assert!((18_000_000..45_000_000).contains(&outer), "outer self {outer}");
    assert!((28_000_000..60_000_000).contains(&inner), "inner {inner}");
}

#[test]
fn a_lock_wait_counts_under_its_name() {
    set_enabled_quiet(true);
    let i = lock_index("test lock");
    assert_eq!(lock_index("test lock"), i);
    let ns = std::thread::spawn(move || {
        {
            let _w = Span::lock_wait(i);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        local(|l| l.table.locks[i].load(Relaxed)).unwrap()
    })
    .join()
    .unwrap();
    assert!(ns >= 4_000_000, "{ns}");
}

#[test]
fn gpu_time_is_the_union_inside_the_frame() {
    let ms = 1_000_000;
    let iv = [(0, 10 * ms), (5 * ms, 15 * ms), (20 * ms, 40 * ms), (95 * ms, 120 * ms)];
    let g = gpu_in(&iv, 0, 100 * ms);
    assert_eq!(g[0], 40.0);
    assert_eq!(g[3], 3.0);
    assert_eq!(g[2], 20.0);
}

#[test]
fn the_critical_lane_is_the_busiest_or_the_render_threads_wait() {
    let head = header();
    let mut row = vec![0.0; head.len()];
    let set = |row: &mut Vec<f64>, n: &str, v: f64| {
        let i = head.iter().position(|h| h == n).unwrap();
        row[i] = v;
    };
    set(&mut row, "frame_ms", 300.0);
    set(&mut row, "cpu_render_ms", 120.0);
    set(&mut row, "gpu_busy_ms", 200.0);
    assert_eq!(critical(&head, &row, "-"), "gpu_busy");
    set(&mut row, "gpu_busy_ms", 60.0);
    assert_eq!(critical(&head, &row, "title_gpu_wait=150.00,lock:TITLE=20.00"), "render_waits:title_gpu_wait");
}

#[test]
fn the_summary_has_medians_and_lanes() {
    let head: Vec<String> = ["frame", "t_s", "frame_ms"].map(String::from).to_vec();
    let rows: Vec<Vec<f64>> = (0..100).map(|i| vec![i as f64, 0.0, i as f64]).collect();
    let lanes: Vec<String> = (0..100).map(|i| if i < 70 { "gpu_busy" } else { "cpu_submit" }.to_string()).collect();
    let s = summarize(&head, &rows, &lanes);
    assert_eq!(s.columns[0].0, "frame_ms");
    assert_eq!(s.columns[0].1, 50.0);
    assert_eq!(s.columns[0].2, 94.0);
    assert_eq!(s.critical[0], ("gpu_busy".to_string(), 70));
}

#[cfg(target_os = "macos")]
#[test]
fn gpu_memory_reads() {
    let m = gpu_mem::read();
    assert!(m.sys_wired > 0);
}

#[test]
fn the_chain_follows_each_longest_wait_to_its_signaller() {
    let mut f = chain::Frame::default();
    f.waits.insert((1, Col::TitleWait as u8, 0xe1), 100_000_000);
    f.waits.insert((1, Col::LockWait as u8, chain::LOCK_OBJ), 5_000_000);
    f.signals.entry(0xe1).or_default().insert(2, 3);
    f.waits.insert((2, Col::LockWait as u8, chain::LOCK_OBJ | 1), 50_000_000);
    f.signals.entry(chain::LOCK_OBJ | 1).or_default().insert(3, 1);
    f.waits.insert((3, Col::TitleWait as u8, 0xe9), 1_000_000);
    let cpu: std::collections::HashMap<u64, f64> = [(1, 5.0), (2, 40.0), (3, 300.0)].into_iter().collect();
    let links = chain::follow(&f, 1, &cpu, &Default::default(), 10.0);
    assert_eq!(links.len(), 3);
    assert_eq!(links[0].wait, Some((Col::TitleWait, 0xe1, 100.0, 2)));
    assert_eq!(links[1].wait, Some((Col::LockWait, chain::LOCK_OBJ | 1, 50.0, 3)));
    assert_eq!(links[2], chain::Link { tid: 3, cpu_ms: 300.0, wait: None });
}
