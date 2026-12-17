//! Solver C (`shared`): 4-probe latent hub discovery, directed arborescence, and bridge activation.

use hashbrown::HashMap;
use slpebble_core::{CandidateDag, Puzzle};
use slpebble_mitm_cpu::{
    FrontierScratch, MitmConfig, TargetScratch, U64BuildHasher, b1_single, build_frontiers,
    search_batch, search_target,
};
use slpebble_num::gcd_u64;

use crate::builder::DagBuilder;
use crate::fingerprint::PuzzleProfile;

/// Collects and scores candidate latent hub integers across the 4-probe discovery signals.
fn harvest_latent_hubs(
    targets: &[u64],
    puzzle: &Puzzle,
    profile: &PuzzleProfile,
    include_lll_base: bool,
) -> Vec<u64> {
    let mut scores: HashMap<u64, u64, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(128, U64BuildHasher::default());

    let mut add_score = |val: u64, w: u64| {
        if val > 1 && val <= puzzle.value_limit && !puzzle.starting_values.contains(&val) {
            *scores.entry(val).or_default() += w;
        }
    };

    // Probe 1: difference-GCD and pairwise target GCDs.
    if let Some(hub) = profile.diff_gcd_hub {
        add_score(hub, 200);
        if let Some(first_t) = targets.first()
            && *first_t > hub
        {
            let offset = *first_t % hub;
            if offset > 1 {
                add_score(offset, 40);
            }
        }
    }
    for i in 0..targets.len().min(32) {
        for j in (i + 1)..targets.len().min(32) {
            let g = gcd_u64(targets[i], targets[j]);
            if g > 100 {
                add_score(g, 35);
            }
        }
    }

    // Probe 3: LLL simultaneous Diophantine base and nearby remainder-reducing shifts.
    if include_lll_base && let Some(ref base_match) = profile.latent_base {
        let b = base_match.base;
        add_score(b, 400);
        // Check tiny shifts B +- delta to pin down the exact generator hub if remainders cancel.
        let sample_pairs: Vec<(u64, i64)> = targets
            .iter()
            .copied()
            .zip(base_match.multipliers.iter().copied())
            .filter(|&(_, m)| m > 0 && m <= 64)
            .take(6)
            .collect();
        for delta in -8i64..=8i64 {
            if let Some(cand_b) = b.checked_add_signed(delta)
                && cand_b > 1
                && cand_b <= puzzle.value_limit
            {
                let mut zero_or_small = 0u64;
                for &(t, mult) in &sample_pairs {
                    let prod = cand_b.saturating_mul(mult.cast_unsigned());
                    if prod <= puzzle.value_limit && t.abs_diff(prod) <= 1_000 {
                        zero_or_small += 1;
                    }
                }
                if zero_or_small >= 2 {
                    add_score(cand_b, 250 + zero_or_small * 50);
                }
            }
        }
    }

    // Probe 4: B1 overlap hubs from current starting pool.
    let mut b1_counts: HashMap<u64, u64, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(128, U64BuildHasher::default());
    for &t in targets {
        for &s in &puzzle.starting_values {
            for (u_val, _, _) in b1_single(t, s, puzzle.value_limit) {
                if u_val > 10 {
                    *b1_counts.entry(u_val).or_default() += 1;
                }
            }
        }
    }
    for (u_val, cnt) in b1_counts {
        if cnt >= 2 {
            add_score(u_val, cnt * 80);
        }
    }

    let mut ranked: Vec<(u64, u64)> = scores.into_iter().collect();
    ranked.sort_by(|lhs, rhs| rhs.1.cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
    ranked.truncate(12);
    ranked.into_iter().map(|(v, _)| v).collect()
}

/// Synthesizes shared-cluster targets into `builder` via latent hub seeding, Primitive-D bridge
/// harvesting, and target-order arborescence expansion.
pub fn solve_shared_into(
    targets: &[u64],
    builder: &mut DagBuilder<'_>,
    profile: &PuzzleProfile,
    activate_lll_hubs: bool,
    run_bridge_rounds: bool,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) {
    let mut remaining: Vec<u64> = targets
        .iter()
        .copied()
        .filter(|&t| !builder.contains(t) && t >= 1 && t <= builder.puzzle.value_limit)
        .collect();
    remaining.sort_unstable();
    remaining.dedup();
    if remaining.is_empty() {
        return;
    }

    let hubs = harvest_latent_hubs(&remaining, builder.puzzle, profile, activate_lll_hubs);
    if activate_lll_hubs {
        for &hub in hubs.iter().take(4) {
            if !builder.contains(hub) && builder.pool.len() < 34 {
                if let Some(step) = builder.find_one_step_to(hub) {
                    let _ = builder.apply_step(step);
                } else {
                    let _ = builder.synthesize_value_safe(hub, 0);
                }
            }
        }
    }

    // Iterative Primitive-D bridge harvesting + easy target resolution round.
    let mut bridge_cfg = MitmConfig::fast_repair();
    bridge_cfg.enable_bridges = run_bridge_rounds;
    bridge_cfg.max_bridges = 16;
    bridge_cfg.keep_alt_paths = 3;

    let max_rounds = if run_bridge_rounds { 5 } else { 2 };
    for _ in 0..max_rounds {
        remaining.retain(|&t| !builder.contains(t));
        if remaining.is_empty() {
            break;
        }
        let search_pool =
            crate::builder::compact_entropy_pool(&builder.pool, builder.puzzle.value_limit, 36);
        let res = search_batch(
            &search_pool,
            &remaining,
            builder.puzzle.value_limit,
            &bridge_cfg,
            scratch,
        );

        let mut progressed = false;

        // Materialize all cheap resolved targets (<= 4 ops) immediately to grow shared context.
        for path in res.paths.into_iter().flatten() {
            if path.cost() <= 4 && builder.apply_path(&path) {
                progressed = true;
            }
        }

        // Materialize top ranked Primitive-D bridge if pool pressure allows.
        if run_bridge_rounds
            && builder.pool.len() < 38
            && let Some(top_bridge) = res.bridges.first()
            && top_bridge.net_savings >= 2
        {
            for &step in &top_bridge.steps {
                if builder.apply_step(step) {
                    progressed = true;
                }
            }
        }

        if !progressed {
            break;
        }
    }

    // Target-order directed arborescence pass: sort ascending and greedily attach any target
    // within 1-3 steps of an already built node via MITM before binary fallback.
    remaining.retain(|&t| !builder.contains(t));
    remaining.sort_unstable();
    let fast_cfg = MitmConfig::fast_repair();

    for target in remaining {
        if builder.contains(target) {
            continue;
        }
        if let Some(step) = builder.find_one_step_to(target)
            && builder.apply_step(step)
        {
            continue;
        }
        let active =
            crate::builder::compact_entropy_pool(&builder.pool, builder.puzzle.value_limit, 38);
        build_frontiers(&active, builder.puzzle.value_limit, scratch);
        if let Some(path) = search_target(scratch, target, &fast_cfg, tscratch)
            && builder.apply_path(&path)
        {
            continue;
        }
        let _ = builder.synthesize_value_safe(target, 0);
    }

    let _ = builder.finish_targets(targets, 38, scratch, tscratch);
}

/// Runs Solver C portfolio over `puzzle` reusing caller-owned MITM scratch buffers.
#[must_use]
pub fn solve_shared_portfolio_with(
    puzzle: &Puzzle,
    profile: &PuzzleProfile,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) -> Vec<CandidateDag> {
    let mut candidates = Vec::new();

    for &(lll_hubs, bridges, tag) in &[
        (true, true, "solver_c_lll_and_bridges"),
        (false, true, "solver_c_bridges_only"),
        (true, false, "solver_c_arborescence"),
    ] {
        let mut builder = DagBuilder::new(puzzle);
        solve_shared_into(
            &puzzle.targets,
            &mut builder,
            profile,
            lll_hubs,
            bridges,
            scratch,
            tscratch,
        );
        if let Some(cand) = builder.finalize(tag) {
            candidates.push(cand);
        }
    }

    candidates
}

/// Runs Solver C portfolio over `puzzle` producing verified candidates across hub/bridge variants.
#[must_use]
pub fn solve_shared_portfolio(puzzle: &Puzzle, profile: &PuzzleProfile) -> Vec<CandidateDag> {
    let mut scratch = FrontierScratch::new();
    let mut tscratch = TargetScratch::default();
    solve_shared_portfolio_with(puzzle, profile, &mut scratch, &mut tscratch)
}
