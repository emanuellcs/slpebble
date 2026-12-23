//! Layer 3 memetic Large Neighborhood Search operators, value-guarded e-graphs, and Elite Archive.

pub mod archive;
pub mod context;
pub mod egraph;
pub mod mc_split;
pub mod memetic;
pub mod ops;
pub mod triwalk;

pub use archive::{
    ArchiveSnapshot, DEFAULT_ARCHIVE_CAPACITY, DEFAULT_JACCARD_THRESHOLD, EliteArchive, EliteEntry,
    compute_cone_costs, sorted_distinct_op_values, sorted_value_jaccard,
};
pub use context::{
    DagAnalysis, LnsWorkspace, MAX_MITM_POOL, build_subpool_frontiers, ensure_scratch_subset,
    finalize_candidate, find_one_step_in_context, materialize_from_scratch, select_subpool,
    synthesize_into_context,
};
pub use egraph::{
    EgraphOutcome, LegalValAnalysis, SlpLang, build_guarded_rules, rewrite_subdag_egraph,
    rewrite_subdag_egraph_with, saturate_and_extract_expr,
};
pub use mc_split::{mc_split_archive, mc_split_crossover, mc_split_crossover_any};
pub use memetic::{
    MemeticConfig, MemeticOutcome, health_potential, op_index, run_lns_burst, run_memetic,
    run_single_operator, run_single_operator_with,
};
pub use ops::{
    LnsMoveOutcome, LnsOpKind, egraph_rewrite, egraph_rewrite_with, hub_perturb, hub_perturb_with,
    joint_cone_cut, joint_cone_cut_with, prune_and_squeeze, window_order_beam,
    window_order_beam_with,
};
pub use triwalk::{
    BfsScratch, DeepRebuildCandidate, DeepRebuildHook, TriState, TriwalkConfig, TriwalkOutcome,
    run_triwalk,
};

/// Touch Layer 3 crate dependency graph markers.
#[must_use]
pub const fn core_layer() -> u8 {
    let _ = (
        slpebble_core::MAX_REGS,
        slpebble_pebble::PebbleResult::is_feasible,
        slpebble_mitm_cpu::core_layer(),
        slpebble_cpsat::ortools_enabled(),
    );
    0
}
