//! Layer 1 algebraic fingerprinter, Target Affinity Graph, and family-specialized Solvers A through E.

pub mod baseline;
pub mod beam_dict;
pub mod builder;
pub mod fingerprint;
pub mod solver_indep;
pub mod solver_mixed;
pub mod solver_mult;
pub mod solver_shared;
pub mod solver_tiny;

use std::time::Instant;

use slpebble_core::{CandidateDag, Puzzle};
use slpebble_mitm_cpu::{AffineScanner, FrontierScratch, TargetScratch};

pub use baseline::build_baseline_candidate;
pub use beam_dict::{
    BeamDictConfig, DictOrigin, DiverseLineageConfig, DynamicDict, TargetOrder,
    extract_preseed_hubs, generate_diverse_lineage, search_target_beam, solve_beam_dict_into,
    solve_beam_dict_portfolio,
};
pub use builder::{DagBuilder, compact_entropy_pool, compact_entropy_pool_weighted};
pub use fingerprint::{
    AffinityEdge, AffinityKind, ClusterKind, PuzzleClass, PuzzleProfile, TargetCluster, TargetDiag,
    analyze_puzzle,
};
pub use solver_indep::{
    solve_independent_into, solve_independent_into_ordered, solve_independent_portfolio,
    solve_independent_portfolio_with, solve_radix_portfolio_with, solve_radix_subset_with,
};
pub use solver_mixed::{solve_mixed_portfolio, solve_mixed_portfolio_with};
pub use solver_mult::{
    solve_multiplicative_into, solve_multiplicative_into_profile, solve_multiplicative_portfolio,
    solve_multiplicative_portfolio_with,
};
pub use solver_shared::{
    DirectedMsaEdge, chu_liu_edmonds_msa, solve_shared_into, solve_shared_portfolio,
    solve_shared_portfolio_with,
};
pub use solver_tiny::{TinySolveResult, solve_tiny_ida};

/// Reusable thread-local workspace avoiding repeated ~16 MB `FrontierScratch` allocations across puzzles.
#[derive(Default)]
pub struct ConstructWorkspace {
    /// Pre-allocated `F0/F1/F2` frontier buffers.
    pub scratch: FrontierScratch,
    /// Per-target factorization and `B1` scratch buffers.
    pub tscratch: TargetScratch,
}

/// Configuration controlling portfolio breadth and IDA* / MITM search budgets.
#[derive(Clone, Copy, Debug)]
pub struct ConstructConfig {
    /// Maximum IDA* node expansions for Solver A (`tiny`).
    pub tiny_max_nodes: usize,
    /// When `true`, also invoke secondary cross-family solvers alongside the fingerprinter primary.
    pub enable_cross_family_portfolio: bool,
    /// Deterministic seed propagated across randomized/multi-lineage constructor passes.
    pub seed: u64,
    /// Number of Backward Beam-Dictionary portfolio restarts (`1` runs deterministic base arms).
    pub beam_restarts: usize,
}

impl Default for ConstructConfig {
    fn default() -> Self {
        Self {
            tiny_max_nodes: 400_000,
            enable_cross_family_portfolio: true,
            seed: 0,
            beam_restarts: 1,
        }
    }
}

/// Verified portfolio of candidate DAGs constructed for a puzzle plus diagnostic telemetry.
#[derive(Clone, Debug)]
pub struct ConstructOutput {
    /// Computed 5-signal diagnostic profile.
    pub profile: PuzzleProfile,
    /// All distinct verified `CandidateDag` solutions sorted best-first by `(op_count, peak_regs, bit_sum)`.
    pub candidates: Vec<CandidateDag>,
    /// True when Solver A proved exact global optimality (`tiny`).
    pub certified_optimal: bool,
    /// Wall-clock construction time in seconds.
    pub elapsed_sec: f64,
}

/// Returns the base layer identifier after linking constructor crate dependencies.
#[must_use]
pub const fn core_layer() -> u8 {
    let _ = (
        slpebble_core::MAX_REGS,
        slpebble_pebble::PebbleResult::is_feasible,
        slpebble_num::core_layer(),
        slpebble_mitm_cpu::core_layer(),
        slpebble_mitm_gpu::cuda_compiled(),
        slpebble_cpsat::ortools_enabled(),
    );
    0
}

/// Analyzes `puzzle`, dispatches the fingerprinter-routed portfolio reusing `ws`,
/// and returns verified deduplicated candidates sorted best-first.
#[must_use]
pub fn construct_portfolio_with(
    puzzle: &Puzzle,
    scanner: Option<&dyn AffineScanner>,
    config: &ConstructConfig,
    ws: &mut ConstructWorkspace,
) -> ConstructOutput {
    let start = Instant::now();
    let profile = analyze_puzzle(puzzle);
    let mut all_cands: Vec<CandidateDag> = Vec::new();
    let mut certified_optimal = false;

    if profile.is_tiny {
        if let Some(tiny_res) = solve_tiny_ida(puzzle, config.tiny_max_nodes) {
            certified_optimal = tiny_res.certified_optimal;
            all_cands.push(tiny_res.candidate);
        }
    } else {
        let scratch = &mut ws.scratch;
        let tscratch = &mut ws.tscratch;
        match profile.puzzle_class {
            PuzzleClass::Tiny => {
                if let Some(tiny_res) = solve_tiny_ida(puzzle, config.tiny_max_nodes) {
                    certified_optimal = tiny_res.certified_optimal;
                    all_cands.push(tiny_res.candidate);
                }
            }
            PuzzleClass::Multiplicative => {
                all_cands.extend(solve_multiplicative_portfolio_with(
                    puzzle, &profile, scratch, tscratch,
                ));
                if config.enable_cross_family_portfolio {
                    all_cands.extend(solve_shared_portfolio_with(
                        puzzle, &profile, scratch, tscratch,
                    ));
                    all_cands.extend(solve_radix_portfolio_with(puzzle, scratch, tscratch));
                }
            }
            PuzzleClass::Shared => {
                all_cands.extend(solve_shared_portfolio_with(
                    puzzle, &profile, scratch, tscratch,
                ));
                if config.enable_cross_family_portfolio {
                    all_cands.extend(solve_multiplicative_portfolio_with(
                        puzzle, &profile, scratch, tscratch,
                    ));
                    all_cands.extend(solve_independent_portfolio_with(
                        puzzle, &profile, scanner, scratch, tscratch,
                    ));
                    all_cands.extend(solve_radix_portfolio_with(puzzle, scratch, tscratch));
                }
            }
            PuzzleClass::Independent => {
                all_cands.extend(solve_independent_portfolio_with(
                    puzzle, &profile, scanner, scratch, tscratch,
                ));
                if config.enable_cross_family_portfolio {
                    all_cands.extend(solve_shared_portfolio_with(
                        puzzle, &profile, scratch, tscratch,
                    ));
                }
                all_cands.extend(solve_radix_portfolio_with(puzzle, scratch, tscratch));
            }
            PuzzleClass::Mixed => {
                all_cands.extend(solve_mixed_portfolio_with(
                    puzzle, &profile, scanner, scratch, tscratch,
                ));
                if config.enable_cross_family_portfolio {
                    all_cands.extend(solve_shared_portfolio_with(
                        puzzle, &profile, scratch, tscratch,
                    ));
                    all_cands.extend(solve_multiplicative_portfolio_with(
                        puzzle, &profile, scratch, tscratch,
                    ));
                    all_cands.extend(solve_independent_portfolio_with(
                        puzzle, &profile, scanner, scratch, tscratch,
                    ));
                }
                all_cands.extend(solve_radix_portfolio_with(puzzle, scratch, tscratch));
            }
        }
        if profile.puzzle_class != PuzzleClass::Tiny {
            all_cands.extend(solve_beam_dict_portfolio(
                puzzle,
                &profile,
                config.seed,
                config.beam_restarts.max(1),
                tscratch,
            ));
        }
    }

    if (!certified_optimal || all_cands.is_empty())
        && let Some(base) = build_baseline_candidate(puzzle)
    {
        all_cands.push(base);
    }

    // Rank best-first by (op_count, peak_regs, bit_sum) and deduplicate identical edge hashes.
    all_cands.sort_by_key(|cand| (cand.program.len(), cand.peak_regs, cand.dag.bit_sum()));
    let mut seen_hashes = Vec::with_capacity(all_cands.len());
    all_cands.retain(|cand| {
        let key = (cand.dag.edge_hash, cand.program.len());
        if seen_hashes.contains(&key) {
            false
        } else {
            seen_hashes.push(key);
            true
        }
    });

    ConstructOutput {
        profile,
        candidates: all_cands,
        certified_optimal,
        elapsed_sec: start.elapsed().as_secs_f64(),
    }
}

/// Convenience wrapper allocating a temporary [`ConstructWorkspace`] and running [`construct_portfolio_with`].
#[must_use]
pub fn construct_portfolio(
    puzzle: &Puzzle,
    scanner: Option<&dyn AffineScanner>,
    config: &ConstructConfig,
) -> ConstructOutput {
    let mut ws = ConstructWorkspace::default();
    construct_portfolio_with(puzzle, scanner, config, &mut ws)
}
