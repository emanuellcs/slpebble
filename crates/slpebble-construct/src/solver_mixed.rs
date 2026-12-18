//! Solver E (`mixed`): 3-phase backbone-first co-synthesis across clustered target partitions.

use slpebble_core::{CandidateDag, Puzzle};
use slpebble_mitm_cpu::{AffineScanner, FrontierScratch, TargetScratch};

use crate::beam_dict::{BeamDictConfig, solve_beam_dict_into};
use crate::builder::DagBuilder;
use crate::fingerprint::{ClusterKind, PuzzleProfile};
use crate::solver_indep::{solve_independent_into_ordered, solve_radix_subset_with};
use crate::solver_mult::solve_multiplicative_into_profile;
use crate::solver_shared::solve_shared_into;

/// Runs Solver E 3-phase backbone-first co-synthesis reusing caller-owned MITM scratch buffers.
#[must_use]
pub fn solve_mixed_portfolio_with(
    puzzle: &Puzzle,
    profile: &PuzzleProfile,
    scanner: Option<&dyn AffineScanner>,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) -> Vec<CandidateDag> {
    let mut mult_targets = Vec::new();
    let mut shared_targets = Vec::new();
    let mut indep_targets = Vec::new();

    for cluster in &profile.clusters {
        match cluster.kind {
            ClusterKind::Multiplicative => {
                mult_targets.extend_from_slice(&cluster.targets);
            }
            ClusterKind::Shared | ClusterKind::Tiny => {
                shared_targets.extend_from_slice(&cluster.targets);
            }
            ClusterKind::Independent => {
                indep_targets.extend_from_slice(&cluster.targets);
            }
        }
    }
    indep_targets.sort_unstable();
    indep_targets.dedup();

    // Build shared Phase 1 structured backbone once, then clone across independent/radix arms.
    let mut base_builder = DagBuilder::new(puzzle);
    if !mult_targets.is_empty() {
        solve_multiplicative_into_profile(
            &mult_targets,
            &mut base_builder,
            Some(profile),
            true,
            true,
            scratch,
            tscratch,
        );
    }
    if !shared_targets.is_empty() {
        solve_shared_into(
            &shared_targets,
            &mut base_builder,
            profile,
            true,
            true,
            scratch,
            tscratch,
        );
    }

    let mut candidates = Vec::new();
    for &(reverse_indep, k_budget, tag) in &[
        (false, 12usize, "solver_e_backbone_k12"),
        (true, 18usize, "solver_e_backbone_rev_k18"),
    ] {
        let mut builder = base_builder.clone();
        if !indep_targets.is_empty() {
            let mut ordered_indep = indep_targets.clone();
            if reverse_indep {
                ordered_indep.reverse();
            }
            solve_independent_into_ordered(
                &ordered_indep,
                &mut builder,
                k_budget,
                scanner,
                profile,
                reverse_indep,
                scratch,
                tscratch,
            );
        }

        let _ = builder.finish_remaining_targets(38, scratch, tscratch);
        if let Some(cand) = builder.finalize(tag) {
            candidates.push(cand);
        }
    }

    if !indep_targets.is_empty() {
        candidates.extend(solve_radix_subset_with(
            &indep_targets,
            puzzle,
            Some(&base_builder),
            scratch,
            tscratch,
        ));
        let mut beam_builder = base_builder.clone();
        let beam_cfg = BeamDictConfig {
            beam_width: 32,
            max_rounds: 12,
            entropy_rate: 8.0,
            active_v_window: None,
            warm_seed: false,
            factor_budget: 16,
            tag: "solver_e_backbone_beam_dict",
            ..BeamDictConfig::default()
        };
        if solve_beam_dict_into(
            &indep_targets,
            &mut beam_builder,
            Some(profile),
            &beam_cfg,
            tscratch,
        ) && beam_builder.finish_remaining_targets(38, scratch, tscratch)
            && let Some(cand) = beam_builder.finalize("solver_e_backbone_beam_dict")
        {
            candidates.push(cand);
        } else {
            let mut win_builder = base_builder;
            let win_cfg = BeamDictConfig {
                active_v_window: Some(42),
                tag: "solver_e_backbone_beam_win42",
                ..beam_cfg
            };
            if solve_beam_dict_into(
                &indep_targets,
                &mut win_builder,
                Some(profile),
                &win_cfg,
                tscratch,
            ) && win_builder.finish_remaining_targets(38, scratch, tscratch)
                && let Some(cand) = win_builder.finalize("solver_e_backbone_beam_win42")
            {
                candidates.push(cand);
            }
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
