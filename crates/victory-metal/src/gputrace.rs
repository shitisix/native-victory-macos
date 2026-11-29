//! Xcode GPU frame capture of a replay (`victory replay ... --gputrace <file.gputrace>`).
//!
//! A capture with destination `MTLCaptureDestinationGPUTraceDocument` needs `MTL_CAPTURE_ENABLED=1`
//! in the environment (or the Info.plist key `MetalCaptureEnabled`). While it is on, every command
//! buffer and encoder the host makes carries the replay's context (execution, list, pass names)
//! as its label, and every command buffer is wrapped in a debug group of the same text.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);
static CONTEXT: Mutex<String> = Mutex::new(String::new());
static NAMES: Mutex<Option<HashMap<String, String>>> = Mutex::new(None);

/// Whether command buffers and encoders are being labelled for a capture.
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

pub fn enable(yes: bool) {
    ON.store(yes, Ordering::Relaxed);
}

/// The text the next command buffers and encoders carry (the title's execution and list).
pub fn set_context(s: &str) {
    *CONTEXT.lock().unwrap_or_else(|e| e.into_inner()) = s.to_owned();
}

pub fn context() -> String {
    CONTEXT.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Loads program names: lines of `<16 hex digits>\t<stage>\t<name>...` (the first line may be a
/// header). Read at run time, never kept in a repository.
pub fn load_names(text: &str) -> usize {
    let mut map = HashMap::new();
    for l in text.lines() {
        let mut f = l.split('\t');
        let (Some(h), Some(_stage), Some(name)) = (f.next(), f.next(), f.next()) else { continue };
        if h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()) {
            map.insert(h.to_ascii_lowercase(), name.to_owned());
        }
    }
    let n = map.len();
    *NAMES.lock().unwrap_or_else(|e| e.into_inner()) = Some(map);
    n
}

/// The name of the program with this hash (16 hex digits or longer), if the map has it.
pub fn name_of(hash: &str) -> Option<String> {
    let key = hash.get(..16)?.to_ascii_lowercase();
    NAMES.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&key).cloned()
}

/// `s` with each 16-digit hash in it followed by its name, where the map knows it.
pub fn decorate(s: &str) -> String {
    let guard = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_ref() else { return s.to_owned() };
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |c: u8| c.is_ascii_hexdigit();
        if hex(b[i]) && (i == 0 || !hex(b[i - 1])) {
            let mut j = i;
            while j < b.len() && hex(b[j]) {
                j += 1;
            }
            out.push_str(&s[i..j]);
            if j - i == 16
                && let Some(n) = map.get(&s[i..j].to_ascii_lowercase())
            {
                out.push('(');
                out.push_str(n);
                out.push(')');
            }
            i = j;
        } else {
            let ch = s[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}
