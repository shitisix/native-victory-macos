//! The CPU budget: `VICTORY_CPU_BUDGET=<n>` caps every host thread pool and
//! the processor count the title sees. Unset (or not a positive number):
//! no cap.

use std::sync::OnceLock;

/// The budget from `VICTORY_CPU_BUDGET`, if set to a positive number.
pub fn budget() -> Option<usize> {
    static B: OnceLock<Option<usize>> = OnceLock::new();
    *B.get_or_init(|| parse_budget(std::env::var("VICTORY_CPU_BUDGET").ok().as_deref()))
}

fn parse_budget(v: Option<&str>) -> Option<usize> {
    v.and_then(|s| s.trim().parse::<usize>().ok()).filter(|n| *n > 0)
}

/// `min(available, budget)`, never below 1.
pub fn cap(available: usize, budget: Option<usize>) -> usize {
    budget.map_or(available, |b| available.min(b)).max(1)
}

/// `std::thread::available_parallelism()` capped by the budget. Every pool
/// sized from the core count must use this.
pub fn parallelism() -> Option<usize> {
    std::thread::available_parallelism().ok().map(|n| cap(n.get(), budget()))
}

/// Caps an already-known core count (for example the performance cores).
pub fn capped(n: usize) -> usize {
    cap(n, budget())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_budget() {
        assert_eq!(parse_budget(None), None);
        assert_eq!(parse_budget(Some("")), None);
        assert_eq!(parse_budget(Some("abc")), None);
        assert_eq!(parse_budget(Some("0")), None);
        assert_eq!(parse_budget(Some(" 10 ")), Some(10));
    }

    #[test]
    fn caps_to_minimum() {
        assert_eq!(cap(16, None), 16);
        assert_eq!(cap(16, Some(10)), 10);
        assert_eq!(cap(8, Some(10)), 8);
        assert_eq!(cap(0, None), 1);
        assert_eq!(cap(16, Some(1)), 1);
    }
}
