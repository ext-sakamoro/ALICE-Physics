//! Counts the arithmetic of one fluid step and takes its time, part by part. Only on this branch.
//!
//! `--cfg work_tally` counts, `--cfg work_clock` takes the time; without either every function here is empty.
#![allow(
    missing_docs,
    clippy::all,
    clippy::pedantic,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]

pub const PARTS: [&str; 14] = [
    "grid_cells",
    "grid_places",
    "query",
    "pairs",
    "floor_map",
    "lambda",
    "corrections",
    "apply",
    "contacts",
    "viscosity",
    "cohesion",
    "rest_of_step",
    "hand",
    "outside",
];
pub const WORK: [&str; 10] = [
    "mul",
    "div",
    "sqrt",
    "div_prepared",
    "div_word",
    "add",
    "candidates",
    "pairs",
    "entered",
    "cells",
];
pub const GRID_CELLS: usize = 0;
pub const GRID_PLACES: usize = 1;
pub const QUERY: usize = 2;
pub const PAIRS: usize = 3;
pub const FLOOR_MAP: usize = 4;
pub const LAMBDA: usize = 5;
pub const CORRECTIONS: usize = 6;
pub const APPLY: usize = 7;
pub const CONTACTS: usize = 8;
pub const VISCOSITY: usize = 9;
pub const COHESION: usize = 10;
pub const REST: usize = 11;
pub const HAND: usize = 12;
pub const OUTSIDE: usize = 13;

/// 0 the step as it is, 1 the same bits with less work, 2 the pairs in doubles
pub static WAY: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

pub type Counts = [[u64; WORK.len()]; PARTS.len()];

#[cfg(any(work_tally, work_clock))]
std::thread_local! {
    static PART: core::cell::Cell<usize> = const { core::cell::Cell::new(OUTSIDE) };
    static COUNTS: core::cell::RefCell<Counts> = const { core::cell::RefCell::new([[0; WORK.len()]; PARTS.len()]) };
    static SPENT: core::cell::RefCell<[u64; PARTS.len()]> = const { core::cell::RefCell::new([0; PARTS.len()]) };
    static CLOCK: core::cell::Cell<Option<std::time::Instant>> = const { core::cell::Cell::new(None) };
}

/// what follows belongs to `part`; gives back the part before
#[inline(always)]
pub fn enter(part: usize) -> usize {
    #[cfg(any(work_tally, work_clock))]
    {
        let before = PART.with(|p| p.replace(part));
        #[cfg(work_clock)]
        {
            let now = std::time::Instant::now();
            if let Some(then) = CLOCK.with(|c| c.replace(Some(now))) {
                SPENT.with(|s| s.borrow_mut()[before] += (now - then).as_nanos() as u64);
            }
        }
        note(8, 1);
        return before;
    }
    #[cfg(not(any(work_tally, work_clock)))]
    part
}

/// `n` more of `work` in the part that runs
#[inline(always)]
pub fn note(work: usize, n: usize) {
    #[cfg(work_tally)]
    {
        let part = PART.with(core::cell::Cell::get);
        COUNTS.with(|c| c.borrow_mut()[part][work] += n as u64);
    }
    let _ = (work, n);
}

/// what was counted and the nanoseconds since the last call, both set back to 0
pub fn take() -> (Counts, [u64; PARTS.len()]) {
    #[cfg(any(work_tally, work_clock))]
    {
        return (
            COUNTS
                .with(|c| core::mem::replace(&mut *c.borrow_mut(), [[0; WORK.len()]; PARTS.len()])),
            SPENT.with(|s| core::mem::replace(&mut *s.borrow_mut(), [0; PARTS.len()])),
        );
    }
    #[cfg(not(any(work_tally, work_clock)))]
    ([[0; WORK.len()]; PARTS.len()], [0; PARTS.len()])
}
