//! Deterministic binary-decomposition reference baseline constructor (zero overshoot, <= 48 regs).

use slpebble_core::{CandidateDag, Op, Puzzle};

use crate::builder::DagBuilder;

/// Builds a deterministic, 100%-legal reference solution for `puzzle` via MSB-to-LSB binary chains.
///
/// Never exceeds `value_limit`, tolerates duplicate `starting_values` and pre-covered targets,
/// keeps at most `|S0| + |T| + 1 <= 41` live registers before optional guarded canonicalization,
/// and falls back cleanly without CSE if canonicalization ever risks exceeding register pressure.
#[must_use]
pub fn build_baseline_candidate(puzzle: &Puzzle) -> Option<CandidateDag> {
    let mut builder = DagBuilder::new(puzzle);
    let required = puzzle.required_targets();
    if required.is_empty() {
        return builder.finalize("baseline_binary");
    }

    if !builder.ensure_unit() {
        return None;
    }

    for target in required {
        if builder.contains(target) {
            continue;
        }
        let bit_len = 64 - target.leading_zeros();
        let mut acc = 1u64;
        for shift in (0..(bit_len.saturating_sub(1))).rev() {
            acc = builder.try_apply(Op::Add, acc, acc)?;
            if ((target >> shift) & 1) == 1 {
                acc = builder.try_apply(Op::Add, acc, 1)?;
            }
        }
    }

    let fallback_dag = builder.dag.clone();
    if let Some(cand) = builder.finalize("baseline_binary") {
        return Some(cand);
    }

    // Ultra-safe uncanonicalized fallback if CSE merging is rejected.
    let res = slpebble_pebble::schedule_tier1a(puzzle, &fallback_dag).ok()?;
    let (program, peak_regs) = res.into_program()?;
    slpebble_core::verify_program(puzzle, &program).ok()?;
    Some(CandidateDag {
        dag: fallback_dag,
        program,
        peak_regs,
        provenance: "baseline_binary_raw".to_owned(),
        discovery_cost_sec: 0.0,
    })
}
