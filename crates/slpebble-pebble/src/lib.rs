//! Layer 0 read-before-write dominance-collapsed pebbling and register coloring.

pub mod color;
pub mod tier1a;
pub mod tier1b;
pub mod tier2;
pub mod types;

use core::cell::RefCell;

use slpebble_core::{MAX_REGS, Puzzle, ValueDag, VerifyError};

pub use color::{
    OrderEval, color_schedule, compute_distinct_consumer_counts, eval_order, eval_order_trace,
};
pub use tier1a::{eval_tier1a_best_unchecked, schedule_tier1a, schedule_tier1a_unchecked};
pub use tier1b::{
    DEFAULT_BEAM_WIDTH, eval_tier1a_or_1b_best_unchecked, schedule_tier1a_or_1b_unchecked,
    schedule_tier1b, schedule_tier1b_unchecked,
};
pub use tier2::{
    CompressedDag, DEFAULT_MAX_SPLITS, SuperNode, find_exact_min_peak_bnb,
    rematerialize_bottleneck, schedule_tier2a, schedule_with_escalation,
};
pub use types::{ExactOrderOracle, PebbleError, PebbleResult};

/// Canonicalizes `dag` while preserving 48-register feasibility across every GVN/CSE
/// merge and root-dominance simplification (protects Tier 2B register splits).
pub fn canonicalize_pebble_safe(
    puzzle: &Puzzle,
    dag: &mut ValueDag,
) -> Result<PebbleResult, VerifyError> {
    slpebble_core::verify_dag(puzzle, dag)?;
    let cached: RefCell<Option<(u64, usize, PebbleResult)>> = RefCell::new(None);
    let tier1b_guard_ceiling = u8::try_from(MAX_REGS + 12).unwrap_or(u8::MAX);
    dag.canonicalize_with_guard(puzzle, |trial| {
        match schedule_tier1a_unchecked(trial) {
            Ok(res) if res.is_feasible() => {
                *cached.borrow_mut() = Some((trial.edge_hash, trial.op_count(), res));
                return true;
            }
            Ok(PebbleResult::Infeasible { peak_regs, .. }) if peak_regs <= tier1b_guard_ceiling => {
                if let Ok(Some(res)) =
                    tier1b::schedule_tier1b_only_unchecked(trial, DEFAULT_BEAM_WIDTH)
                {
                    *cached.borrow_mut() = Some((trial.edge_hash, trial.op_count(), res));
                    return true;
                }
            }
            _ => {}
        }
        false
    })?;
    if let Some((eh, ops, res)) = cached.into_inner()
        && eh == dag.edge_hash
        && ops == dag.op_count()
    {
        return Ok(res);
    }
    schedule_tier1a_or_1b_unchecked(dag, DEFAULT_BEAM_WIDTH).map_err(|e| match e {
        PebbleError::InvalidDag(v) => v,
        other => VerifyError::InvalidPuzzleSpec(other.to_string()),
    })
}
