//! Solver E (`mixed`): 3-phase backbone-first co-synthesis across clustered target partitions.

use slpebble_core::{CandidateDag, Puzzle};
use slpebble_mitm_cpu::{AffineScanner, FrontierScratch, TargetScratch};

use crate::builder::DagBuilder;
use crate::fingerprint::{ClusterKind, PuzzleProfile};
use crate::solver_indep::solve_independent_into;
use crate::solver_mult::solve_multiplicative_into;
use crate::solver_shared::solve_shared_into;
use crate::solver_tiny::solve_tiny_ida;

/// Runs Solver E 3-phase backbone-first co-synthesis reusing caller-owned MITM scratch buffers.
#[must_use]
pub fn solve_mixed_portfolio_with(
    puzzle: &Puzzle,
    profile: &PuzzleProfile,
    scanner: Option<&dyn AffineScanner>,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) -> Vec<CandidateDag> {
    let mut candidates = Vec::new();

    for &(reverse_indep, k_budget, tag) in &[
        (false, 12usize, "solver_e_backbone_k12"),
        (true, 18usize, "solver_e_backbone_rev_k18"),
    ] {
        let mut builder = DagBuilder::new(puzzle);

        // Phase 1: synthesize structured sub-clusters (Tiny, Multiplicative, Shared) first.
        let mut mult_targets = Vec::new();
        let mut shared_targets = Vec::new();
        let mut indep_targets = Vec::new();

        for cluster in &profile.clusters {
            match cluster.kind {
                ClusterKind::Tiny => {
                    let sub_puzzle = Puzzle {
                        id: puzzle.id.clone(),
                        starting_values: puzzle.starting_values.clone(),
                        targets: cluster.targets.clone(),
                        value_limit: puzzle.value_limit,
                        registers: puzzle.registers,
                    };
                    if let Some(tiny_res) = solve_tiny_ida(&sub_puzzle, 100_000) {
                        for node in &tiny_res.candidate.dag.nodes {
                            if let slpebble_core::NodeKind::Op { op, left, right } = node.kind {
                                let lval = tiny_res.candidate.dag.nodes[left.index()].val;
                                let rval = tiny_res.candidate.dag.nodes[right.index()].val;
                                let _ = builder.try_apply(op, lval, rval);
                            }
                        }
                    } else {
                        shared_targets.extend_from_slice(&cluster.targets);
                    }
                }
                ClusterKind::Multiplicative => {
                    mult_targets.extend_from_slice(&cluster.targets);
                }
                ClusterKind::Shared => {
                    shared_targets.extend_from_slice(&cluster.targets);
                }
                ClusterKind::Independent => {
                    indep_targets.extend_from_slice(&cluster.targets);
                }
            }
        }

        if !mult_targets.is_empty() {
            solve_multiplicative_into(&mult_targets, &mut builder, true, true, scratch, tscratch);
        }
        if !shared_targets.is_empty() {
            solve_shared_into(
                &shared_targets,
                &mut builder,
                profile,
                true,
                true,
                scratch,
                tscratch,
            );
        }

        // Phase 2 & 3: Scale-histogram guided top-up over residual independent cluster targets.
        if reverse_indep {
            indep_targets.reverse();
        }
        if !indep_targets.is_empty() {
            solve_independent_into(
                &indep_targets,
                &mut builder,
                k_budget,
                scanner,
                profile,
                scratch,
                tscratch,
            );
        }

        let _ = builder.finish_remaining_targets(38, scratch, tscratch);
        if let Some(cand) = builder.finalize(tag) {
            candidates.push(cand);
        }
    }

    candidates
}

/// Runs Solver E 3-phase backbone-first co-synthesis producing diverse verified candidates.
#[must_use]
pub fn solve_mixed_portfolio(
    puzzle: &Puzzle,
    profile: &PuzzleProfile,
    scanner: Option<&dyn AffineScanner>,
) -> Vec<CandidateDag> {
    let mut scratch = FrontierScratch::new();
    let mut tscratch = TargetScratch::default();
    solve_mixed_portfolio_with(puzzle, profile, scanner, &mut scratch, &mut tscratch)
}
