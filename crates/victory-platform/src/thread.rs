//! Threads: start with a chosen stack size, join for an exit code, identify.

#[cfg(windows)]
#[path = "win32/thread.rs"]
mod imp;
#[cfg(target_os = "macos")]
#[path = "macos/thread.rs"]
mod imp;

pub use imp::*;

/// Labels some threads carry besides their OS name, by OS thread id (`current_id`): the title's
/// threads all have one name, and the label tells them apart (the stats overlay shows it).
static LABELS: std::sync::Mutex<Vec<(u32, String)>> = std::sync::Mutex::new(Vec::new());

fn labels() -> std::sync::MutexGuard<'static, Vec<(u32, String)>> {
    LABELS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Labels the calling thread (replacing an earlier label).
pub fn set_label(label: String) {
    let id = current_id();
    let mut labels = labels();
    labels.retain(|(i, _)| *i != id);
    labels.push((id, label));
}

/// Removes the calling thread's label (it is ending).
pub fn clear_label() {
    let id = current_id();
    labels().retain(|(i, _)| *i != id);
}

/// Every label, with its thread's OS id.
pub fn all_labels() -> Vec<(u32, String)> {
    labels().clone()
}

#[cfg(test)]
mod label_tests {
    use super::*;

    #[test]
    fn a_label_is_found_by_the_thread_id_until_cleared() {
        let (id, found) = std::thread::spawn(|| {
            set_label("worker +0x10".into());
            set_label("worker +0x20".into());
            let id = current_id();
            let found = all_labels().into_iter().filter(|(i, _)| *i == id).collect::<Vec<_>>();
            clear_label();
            (id, found)
        })
        .join()
        .unwrap();
        assert_eq!(found, vec![(id, "worker +0x20".to_string())]);
        assert!(all_labels().iter().all(|(i, _)| *i != id));
    }
}
