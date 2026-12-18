//! Solver D (`independent`): multi-scale dictionary engineering, shared-radix Horner, and `AffineScanner`.

use hashbrown::HashSet;
use slpebble_core::{CandidateDag, Op, Puzzle, checked_apply};
use slpebble_mitm_cpu::{
    AffineFilter, AffineScanner, F2Entry, FrontierScratch, MitmConfig, PathStep, SynthesizedPath,
    TargetScratch, U64BuildHasher, ValLoc, b1_single, build_frontiers, search_batch, search_target,
};
use slpebble_mitm_gpu::select_hot_f3_entries;
use smallvec::SmallVec;

use crate::builder::{DagBuilder, compact_entropy_pool};
use crate::fingerprint::PuzzleProfile;

/// Computes scale-coverage target demand weights per bit-length bucket from `targets`.
fn compute_scale_weights(targets: &[u64]) -> [f64; 64] {
    let mut weights = [0.5f64; 64];
    for &t in targets {
        if t == 0 {
            continue;
        }
        let b = (64 - t.leading_zeros()).min(63) as usize;
        weights[b] += 2.0;
        weights[b / 2] += 1.5;
        if b >= 10 {
            weights[b - 10] += 0.8;
        }
    }
    weights
}

struct DictStepState<'a> {
    remaining: &'a mut Vec<u64>,
    active_pool: &'a mut Vec<u64>,
    cached_bridges: Vec<slpebble_mitm_cpu::BridgeVote>,
    steps_since_bridge: Option<usize>,
    dict_steps_added: usize,
    scale_weights: [f64; 64],
    tight_v: bool,
    max_t: u64,
}

fn push_f2_steps(scratch: &FrontierScratch, entry: &F2Entry, steps: &mut SmallVec<[PathStep; 8]>) {
    let parent = &scratch.f1[entry.parent_f1_idx as usize];
    steps.push(PathStep {
        op: parent.op,
        left: parent.left_val,
        right: parent.right_val,
        out: parent.val,
    });
    let (left, right) = if entry.self_op {
        (parent.val, parent.val)
    } else if entry.parent_is_left {
        (parent.val, entry.other_val)
    } else {
        (entry.other_val, parent.val)
    };
    steps.push(PathStep {
        op: entry.op,
        left,
        right,
        out: entry.val,
    });
}

fn append_scratch_val_steps(
    builder: &DagBuilder<'_>,
    scratch: &FrontierScratch,
    val: u64,
    steps: &mut SmallVec<[PathStep; 8]>,
) -> bool {
    if builder.contains(val) || steps.iter().any(|s| s.out == val) {
        return true;
    }
    match scratch.lookup(val) {
        Some(ValLoc::F1(idx)) => {
            let e = &scratch.f1[idx as usize];
            if !append_scratch_val_steps(builder, scratch, e.left_val, steps)
                || !append_scratch_val_steps(builder, scratch, e.right_val, steps)
            {
                return false;
            }
            if !builder.contains(e.val) && !steps.iter().any(|s| s.out == e.val) {
                steps.push(PathStep {
                    op: e.op,
                    left: e.left_val,
                    right: e.right_val,
                    out: e.val,
                });
            }
            true
        }
        Some(ValLoc::F2(idx)) => {
            let entry = &scratch.f2[idx as usize];
            let mut tmp = SmallVec::<[PathStep; 8]>::new();
            push_f2_steps(scratch, entry, &mut tmp);
            for s in tmp {
                if !builder.contains(s.left) && !steps.iter().any(|p| p.out == s.left) {
                    return false;
                }
                if !builder.contains(s.right) && !steps.iter().any(|p| p.out == s.right) {
                    return false;
                }
                if !builder.contains(s.out) && !steps.iter().any(|p| p.out == s.out) {
                    steps.push(s);
                }
            }
            true
        }
        Some(ValLoc::Pool(_)) | None => false,
    }
}

fn advance_dictionary_step(
    builder: &mut DagBuilder<'_>,
    state: &mut DictStepState<'_>,
    step_limit: usize,
    scanner: Option<&dyn AffineScanner>,
    scratch: &mut FrontierScratch,
) -> bool {
    let value_limit = builder.puzzle.value_limit;
    if state.active_pool.len() > 38 {
        *state.active_pool = compact_entropy_pool(state.active_pool, value_limit, 34);
    }

    let need_bridge_refresh = state.steps_since_bridge.is_none_or(|since| since >= 4);
    if need_bridge_refresh {
        let mut bridge_cfg = MitmConfig::fast_repair();
        bridge_cfg.enable_bridges = true;
        bridge_cfg.max_bridges = 8;
        bridge_cfg.keep_alt_paths = 2;
        bridge_cfg.max_b1_factorizations = 8;

        let batch_res = search_batch(
            state.active_pool,
            state.remaining,
            value_limit,
            &bridge_cfg,
            scratch,
        );
        state.cached_bridges = batch_res.bridges;
        state.steps_since_bridge = Some(0);

        let mut solved_any = false;
        for path in batch_res.paths.into_iter().flatten() {
            if path.cost() <= 4 && builder.apply_path(&path) {
                solved_any = true;
                if state.active_pool.len() < 38 && !state.active_pool.contains(&path.target) {
                    state.active_pool.push(path.target);
                }
            }
        }
        if solved_any {
            state.remaining.retain(|&t| !builder.contains(t));
            if state.remaining.is_empty() {
                return false;
            }
            state.active_pool.sort_unstable();
            state.active_pool.dedup();
            build_frontiers(state.active_pool, value_limit, scratch);
        }
    } else {
        build_frontiers(state.active_pool, value_limit, scratch);
    }

    let mut scanner_bonus_vals: Vec<u64> = Vec::with_capacity(16);
    if (need_bridge_refresh || state.dict_steps_added == 0)
        && let Some(sc) = scanner
    {
        let f2_vals: Vec<u64> = scratch.f2.iter().take(65_536).map(|e| e.val).collect();
        let u_entries = select_hot_f3_entries(
            state.active_pool,
            &scratch.f1,
            &scratch.f2,
            value_limit,
            128,
        );
        let mut u_vals: Vec<u64> = u_entries.iter().map(|e| e.val).collect();
        for &u in state.active_pool.iter() {
            if (2..=value_limit.min(slpebble_mitm_gpu::MAX_DIVISOR_60)).contains(&u)
                && !u_vals.contains(&u)
            {
                u_vals.push(u);
            }
        }

        let filter = AffineFilter {
            max_w_bits: Some(20),
            w_allowed: None,
        };
        let mut hits =
            sc.scan_affine_filtered(&u_vals, &f2_vals, state.remaining, value_limit, 16, &filter);
        hits.sort_by_key(|h| {
            (
                !h.exact_div,
                h.w_val != 0 && !builder.contains(h.w_val) && scratch.lookup(h.w_val).is_none(),
                h.w_val,
            )
        });

        for hit in &hits {
            let Some(&target) = state.remaining.get(hit.target_idx as usize) else {
                continue;
            };
            if builder.contains(target) {
                continue;
            }
            if hit.exact_div || builder.contains(hit.w_val) || scratch.lookup(hit.w_val).is_some() {
                let mut steps: SmallVec<[PathStep; 8]> = SmallVec::new();
                let mut u_ok = true;
                if !builder.contains(hit.u_val) {
                    if let Some(entry) = u_entries.iter().find(|e| e.val == hit.u_val) {
                        for &s in &entry.steps {
                            if !builder.contains(s.left) && !steps.iter().any(|p| p.out == s.left) {
                                u_ok = false;
                                break;
                            }
                            if !builder.contains(s.right) && !steps.iter().any(|p| p.out == s.right)
                            {
                                u_ok = false;
                                break;
                            }
                            if !builder.contains(s.out) && !steps.iter().any(|p| p.out == s.out) {
                                steps.push(s);
                            }
                        }
                    } else {
                        u_ok = append_scratch_val_steps(builder, scratch, hit.u_val, &mut steps);
                    }
                }

                if u_ok
                    && append_scratch_val_steps(builder, scratch, hit.v_val, &mut steps)
                    && let Some(prod) = checked_apply(Op::Mul, hit.u_val, hit.v_val, value_limit)
                {
                    if !builder.contains(prod) && !steps.iter().any(|p| p.out == prod) {
                        steps.push(PathStep {
                            op: Op::Mul,
                            left: hit.u_val,
                            right: hit.v_val,
                            out: prod,
                        });
                    }
                    let tail_ok = if hit.exact_div {
                        prod == target
                    } else if append_scratch_val_steps(builder, scratch, hit.w_val, &mut steps) {
                        let tail_op = if hit.add_w { Op::Add } else { Op::Sub };
                        if checked_apply(tail_op, prod, hit.w_val, value_limit) == Some(target) {
                            steps.push(PathStep {
                                op: tail_op,
                                left: prod,
                                right: hit.w_val,
                                out: target,
                            });
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };

                    if tail_ok && !steps.is_empty() {
                        let path = SynthesizedPath { target, steps };
                        if builder.apply_path(&path) {
                            state.dict_steps_added += 1;
                            if let Some(ref mut since) = state.steps_since_bridge {
                                *since += 1;
                            }
                            if !state.active_pool.contains(&target) {
                                state.active_pool.push(target);
                            }
                            if state.active_pool.len() < 38 && !state.active_pool.contains(&prod) {
                                state.active_pool.push(prod);
                            }
                            state.active_pool.sort_unstable();
                            state.active_pool.dedup();
                            state.remaining.retain(|&t| !builder.contains(t));
                            return true;
                        }
                    }
                }
            }

            scanner_bonus_vals.push(hit.v_val);
            if let Some(ValLoc::F2(idx)) = scratch.lookup(hit.v_val) {
                let parent_v = scratch.f1[scratch.f2[idx as usize].parent_f1_idx as usize].val;
                scanner_bonus_vals.push(parent_v);
            }
        }
    }

    let mut best_f1_score = f64::NEG_INFINITY;
    let mut best_f1_entry = None;

    for entry in &scratch.f1 {
        let val = entry.val;
        if builder.contains(val) {
            continue;
        }
        if state.tight_v && val > state.max_t && !state.remaining.contains(&val) {
            continue;
        }

        let bucket = (64 - val.leading_zeros()).min(63) as usize;
        let mut score = if scratch.pool_histogram.is_empty_bucket(val) {
            3.2 * state.scale_weights[bucket]
        } else {
            0.05 * state.scale_weights[bucket]
        };

        if scanner_bonus_vals.contains(&val) {
            score += 6.0;
        }
        if entry.op == Op::Mul && entry.left_val == entry.right_val {
            score += 1.2;
        }
        if state.remaining.contains(&val) {
            score += 1_000.0;
        }

        for &t in &*state.remaining {
            for (u_val, _, _) in b1_single(t, val, value_limit) {
                if scratch.is_in_pool(u_val) {
                    score += 60.0;
                } else if matches!(scratch.lookup(u_val), Some(ValLoc::F1(_))) {
                    score += 12.0;
                }
            }
            if val > 1 && t.is_multiple_of(val) {
                score += 10.0;
            }
        }

        if score > best_f1_score {
            best_f1_score = score;
            best_f1_entry = Some(*entry);
        }
    }

    let top_bridge = state.cached_bridges.iter().find(|b| {
        !builder.contains(b.value)
            && (!state.tight_v || b.value <= state.max_t)
            && state.dict_steps_added + usize::from(b.step_cost) <= step_limit
    });

    let mut applied = false;
    if let Some(br) = top_bridge
        && f64::from(br.net_savings) * 2.5 >= best_f1_score
    {
        let br_path = SynthesizedPath {
            target: br.value,
            steps: SmallVec::from_slice(&br.steps),
        };
        if builder.apply_path(&br_path) {
            state.dict_steps_added += usize::from(br.step_cost);
            if !state.active_pool.contains(&br.value) {
                state.active_pool.push(br.value);
            }
            applied = true;
        }
    }

    if !applied
        && let Some(f1_e) = best_f1_entry
        && builder.try_apply(f1_e.op, f1_e.left_val, f1_e.right_val) == Some(f1_e.val)
    {
        state.dict_steps_added += 1;
        if !state.active_pool.contains(&f1_e.val) {
            state.active_pool.push(f1_e.val);
        }
        applied = true;
    }

    if applied {
        if let Some(ref mut since) = state.steps_since_bridge {
            *since += 1;
        }
        state.active_pool.sort_unstable();
        state.active_pool.dedup();
        state.remaining.retain(|&t| !builder.contains(t));
    }
    applied
}

fn finish_independent_residuals(
    targets: &[u64],
    builder: &mut DagBuilder<'_>,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) {
    let value_limit = builder.puzzle.value_limit;
    let mut remaining: Vec<u64> = targets
        .iter()
        .copied()
        .filter(|&t| !builder.contains(t) && t >= 1 && t <= value_limit)
        .collect();
    remaining.sort_unstable();
    remaining.dedup();

    let mut wave_cfg = MitmConfig::fast_repair();
    wave_cfg.max_depth = 5;
    wave_cfg.max_b1_factorizations = 8;
    wave_cfg.enable_bridges = false;

    for _ in 0..3 {
        remaining.retain(|&t| !builder.contains(t));
        if remaining.is_empty() {
            break;
        }
        let active_pool = builder.compact_pool(36);
        let res = search_batch(&active_pool, &remaining, value_limit, &wave_cfg, scratch);
        let mut sorted_hits: Vec<_> = res.paths.into_iter().flatten().collect();
        sorted_hits.sort_by_key(|p| (p.cost(), p.target));
        let mut any = false;
        for path in sorted_hits.into_iter().take(6) {
            if builder.apply_path(&path) {
                any = true;
            }
        }
        if !any {
            break;
        }
    }

    let _ = builder.finish_targets(targets, 38, scratch, tscratch);
}

/// Runs Solver D multi-scale dictionary expansion with budget `dict_budget` (`K`) into `builder`,
/// optionally preserving caller-supplied target ordering.
#[allow(clippy::too_many_arguments)]
pub fn solve_independent_into_ordered(
    targets: &[u64],
    builder: &mut DagBuilder<'_>,
    dict_budget: usize,
    scanner: Option<&dyn AffineScanner>,
    profile: &PuzzleProfile,
    preserve_order: bool,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) {
    let value_limit = builder.puzzle.value_limit;
    let mut remaining: Vec<u64> = Vec::with_capacity(targets.len());
    let mut seen_t: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(targets.len(), U64BuildHasher::default());
    for &t in targets {
        if !builder.contains(t) && t >= 1 && t <= value_limit && seen_t.insert(t) {
            remaining.push(t);
        }
    }
    if !preserve_order {
        remaining.sort_unstable();
    }
    if remaining.is_empty() {
        return;
    }

    let scale_weights = compute_scale_weights(&remaining);
    let mut active_pool = builder.compact_pool(36);
    let mut state = DictStepState {
        remaining: &mut remaining,
        active_pool: &mut active_pool,
        cached_bridges: Vec::new(),
        steps_since_bridge: None,
        dict_steps_added: 0,
        scale_weights,
        tight_v: profile.is_tight,
        max_t: builder.puzzle.max_target().max(1),
    };

    let mut empty_rounds = 0usize;
    while state.dict_steps_added < dict_budget && !state.remaining.is_empty() && empty_rounds < 3 {
        if advance_dictionary_step(builder, &mut state, dict_budget, scanner, scratch) {
            empty_rounds = 0;
        } else {
            empty_rounds += 1;
        }
    }

    finish_independent_residuals(targets, builder, scratch, tscratch);
}

/// Runs Solver D multi-scale dictionary expansion with budget `dict_budget` (`K`) into `builder`.
#[allow(clippy::too_many_arguments)]
pub fn solve_independent_into(
    targets: &[u64],
    builder: &mut DagBuilder<'_>,
    dict_budget: usize,
    scanner: Option<&dyn AffineScanner>,
    profile: &PuzzleProfile,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) {
    solve_independent_into_ordered(
        targets,
        builder,
        dict_budget,
        scanner,
        profile,
        false,
        scratch,
        tscratch,
    );
}

/// Runs a single incremental Solver D pass up to `max_k`, finishing clones at each checkpoint `K`.
#[must_use]
pub fn solve_independent_portfolio_with(
    puzzle: &Puzzle,
    profile: &PuzzleProfile,
    scanner: Option<&dyn AffineScanner>,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) -> Vec<CandidateDag> {
    let checkpoints: &[usize] = if puzzle.targets.len() <= 12 {
        &[4, 10, 16]
    } else {
        &[4, 10, 16, 22, 28]
    };

    let mut builder = DagBuilder::new(puzzle);
    let value_limit = puzzle.value_limit;
    let mut remaining: Vec<u64> = puzzle
        .required_targets()
        .into_iter()
        .filter(|&t| !builder.contains(t) && t >= 1 && t <= value_limit)
        .collect();
    if remaining.is_empty() {
        return builder.finalize("solver_d_trivial").into_iter().collect();
    }

    let scale_weights = compute_scale_weights(&remaining);
    let mut active_pool = builder.compact_pool(36);
    let mut state = DictStepState {
        remaining: &mut remaining,
        active_pool: &mut active_pool,
        cached_bridges: Vec::new(),
        steps_since_bridge: None,
        dict_steps_added: 0,
        scale_weights,
        tight_v: profile.is_tight,
        max_t: puzzle.max_target().max(1),
    };

    let mut candidates = Vec::new();
    let mut next_ckpt_idx = 0usize;
    let mut empty_rounds = 0usize;

    while next_ckpt_idx < checkpoints.len() && empty_rounds < 3 {
        let ckpt = checkpoints[next_ckpt_idx];
        while state.dict_steps_added < ckpt && !state.remaining.is_empty() && empty_rounds < 3 {
            if advance_dictionary_step(&mut builder, &mut state, ckpt, scanner, scratch) {
                empty_rounds = 0;
            } else {
                empty_rounds += 1;
            }
        }

        let mut ckpt_builder = builder.clone();
        finish_independent_residuals(&puzzle.targets, &mut ckpt_builder, scratch, tscratch);
        if let Some(cand) = ckpt_builder.finalize(&format!("solver_d_dict_k{ckpt}")) {
            candidates.push(cand);
        }
        next_ckpt_idx += 1;

        if state.remaining.is_empty() {
            break;
        }
    }

    candidates
}

/// Runs Solver D multi-budget sweep (`K in [4, 10, 16, 22, 28]`) producing verified candidates.
#[must_use]
pub fn solve_independent_portfolio(
    puzzle: &Puzzle,
    profile: &PuzzleProfile,
    scanner: Option<&dyn AffineScanner>,
) -> Vec<CandidateDag> {
    let mut scratch = FrontierScratch::new();
    let mut tscratch = TargetScratch::default();
    solve_independent_portfolio_with(puzzle, profile, scanner, &mut scratch, &mut tscratch)
}

fn synthesize_radix_limb(
    limb: u64,
    builder: &mut DagBuilder<'_>,
    scratch: &FrontierScratch,
    tscratch: &mut TargetScratch,
) -> bool {
    if limb == 0 {
        return true;
    }
    if builder.contains(limb) {
        return true;
    }
    if let Some(step) = builder.find_one_step_to(limb)
        && builder.apply_step(step)
    {
        return true;
    }
    let limb_cfg = MitmConfig {
        max_depth: 3,
        exact_depth4: false,
        enable_factorization: false,
        max_divisors: 0,
        max_b1_factorizations: 0,
        enable_bridges: false,
        max_bridges: 0,
        keep_alt_paths: 1,
        enable_extra_topologies: false,
    };
    if let Some(path) = search_target(scratch, limb, &limb_cfg, tscratch)
        && builder.apply_path(&path)
    {
        return true;
    }
    if limb >= 256 && builder.contains(256) {
        let hi = limb >> 8;
        let lo = limb & 255;
        if synthesize_radix_limb(hi, builder, scratch, tscratch)
            && synthesize_radix_limb(lo, builder, scratch, tscratch)
            && let Some(shifted) = builder.try_apply(Op::Mul, hi, 256)
        {
            if lo == 0 {
                return builder.contains(limb);
            }
            if builder.try_apply(Op::Add, shifted, lo) == Some(limb) {
                return true;
            }
        }
    }
    if limb >= 16 && builder.contains(16) {
        let hi = limb >> 4;
        let lo = limb & 15;
        if synthesize_radix_limb(hi, builder, scratch, tscratch)
            && synthesize_radix_limb(lo, builder, scratch, tscratch)
            && let Some(shifted) = builder.try_apply(Op::Mul, hi, 16)
        {
            if lo == 0 {
                return builder.contains(limb);
            }
            if builder.try_apply(Op::Add, shifted, lo) == Some(limb) {
                return true;
            }
        }
    }
    builder.synthesize_binary_horner(limb)
}

/// Synthesizes `targets` via radix-`{256, 4096, 65536}` decomposition into a cloned or fresh
/// builder, finishing all puzzle targets and returning verified candidate DAGs.
#[must_use]
pub fn solve_radix_subset_with(
    targets: &[u64],
    puzzle: &Puzzle,
    base_builder: Option<&DagBuilder<'_>>,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) -> Vec<CandidateDag> {
    let mut candidates = Vec::new();
    let mut required: Vec<u64> = targets
        .iter()
        .copied()
        .filter(|&t| t >= 1 && t <= puzzle.value_limit)
        .collect();
    required.sort_unstable();
    required.dedup();
    if required.is_empty() {
        return candidates;
    }

    let seed_ops: &[(Op, u64, u64, u64)] = &[
        (Op::Add, 1, 1, 2),
        (Op::Add, 2, 1, 3),
        (Op::Add, 2, 2, 4),
        (Op::Add, 4, 1, 5),
        (Op::Add, 4, 2, 6),
        (Op::Add, 4, 4, 8),
        (Op::Sub, 8, 1, 7),
        (Op::Add, 8, 1, 9),
        (Op::Add, 8, 2, 10),
        (Op::Add, 8, 4, 12),
        (Op::Add, 8, 8, 16),
        (Op::Add, 16, 8, 24),
        (Op::Add, 16, 16, 32),
        (Op::Add, 32, 16, 48),
        (Op::Add, 32, 32, 64),
        (Op::Add, 64, 64, 128),
        (Op::Add, 128, 128, 256),
    ];

    for &(bits, radix) in &[(8u32, 256u64), (12, 4_096), (16, 65_536)] {
        if radix > puzzle.value_limit {
            continue;
        }
        let mut builder = match base_builder {
            Some(base) => base.clone(),
            None => DagBuilder::new(puzzle),
        };
        if !builder.ensure_unit() {
            continue;
        }

        for &(op, l, r, expect) in seed_ops {
            if expect <= puzzle.value_limit && !builder.contains(expect) {
                if builder.contains(l) && builder.contains(r) {
                    let _ = builder.try_apply(op, l, r);
                } else {
                    let _ = builder.synthesize_binary_horner(expect);
                }
            }
        }
        if radix == 4_096 && !builder.contains(4_096) {
            if builder.contains(64) {
                let _ = builder.try_apply(Op::Mul, 64, 64);
            } else {
                let _ = builder.synthesize_binary_horner(4_096);
            }
        }
        if radix == 65_536 && !builder.contains(65_536) {
            if builder.contains(256) {
                let _ = builder.try_apply(Op::Mul, 256, 256);
            } else {
                let _ = builder.synthesize_binary_horner(65_536);
            }
        }
        if !builder.contains(radix) {
            continue;
        }

        let dict_pool = builder.compact_pool(32);
        build_frontiers(&dict_pool, puzzle.value_limit, scratch);

        let mut ok = true;
        for &target in &required {
            if builder.contains(target) {
                continue;
            }
            if let Some(step) = builder.find_one_step_to(target)
                && builder.apply_step(step)
            {
                continue;
            }
            let mut limbs = Vec::with_capacity(8);
            let mut rem = target;
            while rem > 0 {
                limbs.push(rem % radix);
                rem /= radix;
            }
            limbs.reverse();
            let Some(&ms_limb) = limbs.first() else {
                ok = false;
                break;
            };
            if !synthesize_radix_limb(ms_limb, &mut builder, scratch, tscratch) {
                ok = false;
                break;
            }
            let mut acc = ms_limb;
            for &limb in &limbs[1..] {
                let Some(shifted) = builder.try_apply(Op::Mul, acc, radix) else {
                    ok = false;
                    break;
                };
                acc = shifted;
                if limb > 0 {
                    if !synthesize_radix_limb(limb, &mut builder, scratch, tscratch) {
                        ok = false;
                        break;
                    }
                    let Some(added) = builder.try_apply(Op::Add, acc, limb) else {
                        ok = false;
                        break;
                    };
                    acc = added;
                }
            }
            if !ok || !builder.contains(target) {
                ok = false;
                break;
            }
        }

        if ok
            && builder.finish_remaining_targets(38, scratch, tscratch)
            && let Some(cand) = builder.finalize(&format!("solver_d_radix_b{bits}"))
        {
            candidates.push(cand);
        }
    }

    candidates
}

/// Fast shared-radix Horner portfolio across `radix in [256, 4096, 65536]`.
///
/// Zero transient overshoot: every intermediate prefix `acc * radix + limb <= target <= value_limit`.
#[must_use]
pub fn solve_radix_portfolio_with(
    puzzle: &Puzzle,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) -> Vec<CandidateDag> {
    let required = puzzle.required_targets();
    solve_radix_subset_with(&required, puzzle, None, scratch, tscratch)
}
