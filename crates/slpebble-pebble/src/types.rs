//! Pebbling result types, compressed DAG structures, and Tier 2A exact oracle trait.

use slpebble_core::{LinearProgram, NodeId, Puzzle, ValueDag, VerifyError};
use thiserror::Error;

/// Outcome of scheduling and register-allocating a `ValueDag` under the 48-register ceiling.
#[derive(Clone, Debug)]
pub enum PebbleResult {
    /// Successfully scheduled and colored within `<= 48` registers without duplicating nodes.
    Feasible {
        /// Valid 48-register linear program.
        program: LinearProgram,
        /// Exact peak live registers required (`0..=48`).
        peak_regs: u8,
    },
    /// Rescued via Tier 2B bottleneck rematerialization at cost `+extra_ops`.
    Rematerialized {
        /// Valid 48-register linear program after splitting.
        program: LinearProgram,
        /// Exact peak live registers required (`<= 48`).
        peak_regs: u8,
        /// Additional operations introduced by node splitting.
        extra_ops: u8,
    },
    /// No schedule found within 48 registers at this tier.
    Infeasible {
        /// Best peak register count observed.
        peak_regs: u8,
        /// Live node antichain at the worst bottleneck step.
        bottleneck_antichain: Vec<NodeId>,
        /// True when an exact Tier 2A solver proved > 48 registers unavoidable.
        proven_exact: bool,
    },
}

impl PebbleResult {
    /// Returns `true` for `Feasible` or `Rematerialized` outcomes.
    #[must_use]
    pub const fn is_feasible(&self) -> bool {
        matches!(self, Self::Feasible { .. } | Self::Rematerialized { .. })
    }

    /// Returns the peak register count observed across any outcome.
    #[must_use]
    pub const fn peak_regs(&self) -> u8 {
        match *self {
            Self::Feasible { peak_regs, .. }
            | Self::Rematerialized { peak_regs, .. }
            | Self::Infeasible { peak_regs, .. } => peak_regs,
        }
    }

    /// Extracts `(program, peak_regs)` when feasible.
    #[must_use]
    pub fn into_program(self) -> Option<(LinearProgram, u8)> {
        match self {
            Self::Feasible {
                program, peak_regs, ..
            }
            | Self::Rematerialized {
                program, peak_regs, ..
            } => Some((program, peak_regs)),
            Self::Infeasible { .. } => None,
        }
    }
}

/// Errors raised during pebbling or register allocation.
#[derive(Debug, Error)]
pub enum PebbleError {
    #[error("DAG verification failed before pebbling: {0}")]
    InvalidDag(#[from] VerifyError),
    #[error("duplicate root register {0} in ValueDag")]
    DuplicateRoot(u8),
    #[error("topological ordering incomplete: scheduled {scheduled} of {expected} ops")]
    IncompleteOrder { scheduled: usize, expected: usize },
    #[error("register exhaustion at step {step}: peak {peak_regs} > 48")]
    RegisterExhausted { step: usize, peak_regs: u8 },
}

/// Trait implemented in `slpebble-cpsat` for Tier 2A exact min-peak scheduling
/// without introducing a circular crate dependency into `slpebble-pebble`.
pub trait ExactOrderOracle {
    /// Searches for a topological execution order of `dag` with `peak_regs <= 48`,
    /// or returns `proven_exact = true` when > 48 is mathematically unavoidable.
    fn find_min_peak_order(
        &self,
        puzzle: &Puzzle,
        dag: &ValueDag,
    ) -> Result<(Vec<NodeId>, u8, bool), PebbleError>;
}
