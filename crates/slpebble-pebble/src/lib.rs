//! Layer 0 read-before-write dominance-collapsed pebbling and register coloring.

pub mod color;
pub mod tier1a;
pub mod types;

use slpebble_core::{Puzzle, ValueDag, VerifyError};

pub use color::{color_schedule, compute_distinct_consumer_counts, eval_order};
pub use tier1a::{schedule_tier1a, schedule_tier1a_unchecked};
pub use types::{ExactOrderOracle, PebbleError, PebbleResult};

/// Canonicalizes `dag` while preserving 48-register feasibility across every GVN/CSE
/// merge and root-dominance simplification (protects Tier 2B register splits).
pub fn canonicalize_pebble_safe(
    puzzle: &Puzzle,
    dag: &mut ValueDag,
) -> Result<PebbleResult, VerifyError> {
    slpebble_core::verify_dag(puzzle, dag)?;
    dag.canonicalize_with_guard(puzzle, |trial| {
        schedule_tier1a_unchecked(trial).is_ok_and(|res| res.is_feasible())
    })?;
    schedule_tier1a(puzzle, dag).map_err(|e| match e {
        PebbleError::InvalidDag(v) => v,
        other => VerifyError::InvalidPuzzleSpec(other.to_string()),
    })
}
