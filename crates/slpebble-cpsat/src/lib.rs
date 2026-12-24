//! Exact Steiner-DAG Union Hypergraph recombiner, VASC exact optimizer, and tiny exact certifier.

pub mod backend;
pub mod error;
pub mod hypergraph;
pub mod recombine;
pub mod scc;
pub mod tiny_exact;
pub mod vasc_exact;

#[cfg(feature = "ortools")]
pub use backend::OrToolsBackend;
pub use backend::{
    BackendChoice, BoolLit, ExactModel, ExactSolverBackend, GlobalConstraintSpec, IntervalSpec,
    LinearExprSpec, MicrolpBackend, PumpkinBackend, SolveConfig, SolveOutput, SolveStatus,
    SubprocessBackend, VarSpec, solve_with_choice,
};
pub use error::CpsatError;
pub use hypergraph::{BonoronPruneStats, HEdge, HNode, MineConfig, UnionHypergraph};
pub use recombine::{PebbleOrderOracle, RecombineConfig, RecombineOutcome, recombine_candidates};
pub use scc::{tarjan_sccs, topo_or_cycles};
pub use tiny_exact::solve_tiny_exact;
pub use vasc_exact::{VascStep, solve_vasc_exact};

/// Returns `true` when compiled with native Google OR-Tools CP-SAT support (`--features ortools`).
#[must_use]
pub const fn ortools_enabled() -> bool {
    let _ = (
        slpebble_core::MAX_REGS,
        slpebble_pebble::PebbleResult::is_feasible,
        slpebble_num::core_layer(),
    );
    cfg!(feature = "ortools")
}
