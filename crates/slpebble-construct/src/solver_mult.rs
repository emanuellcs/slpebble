//! Solver B (`multiplicative`): coprime basis contraction, joint atom factory, V-guarded VASC, and impure wrappers.

use hashbrown::HashMap;
use slpebble_core::{CandidateDag, Op, Puzzle};
use slpebble_cpsat::{BackendChoice, SolveConfig, solve_vasc_exact};
use slpebble_mitm_cpu::{
    FrontierScratch, MitmConfig, TargetScratch, U64BuildHasher, build_frontiers, search_target,
};
use slpebble_num::{coprime_basis, factor_into};

use crate::builder::DagBuilder;
use crate::fingerprint::PuzzleProfile;

const SMOOTH_ATOM_LIMIT: u64 = 100_000_000;

/// Synthesizes multiplicative target clusters into `builder` using coprime basis factorization
/// and V-guarded Vector Addition-Subtraction Chains (Pippenger frequent pairs + Olivos dominance).
pub fn solve_multiplicative_into(
    targets: &[u64],
    builder: &mut DagBuilder<'_>,
    use_pippenger: bool,
    try_impure_shifts: bool,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) {
    let mut pending: Vec<u64> = targets
        .iter()
        .copied()
        .filter(|&t| !builder.contains(t) && t >= 1 && t <= builder.puzzle.value_limit)
        .collect();
    pending.sort_unstable();
    pending.dedup();
    if pending.is_empty() {
        return;
    }

    // Separate huge non-smooth targets whose nearby +-delta shift factors cleanly.
    let mut shift_resolutions: Vec<(u64, u64, Op, u64)> = Vec::new();
    let mut factor_targets: Vec<u64> = Vec::with_capacity(pending.len());
    let mut fac_buf = Vec::with_capacity(16);
    let mut fac_scratch = Vec::with_capacity(16);

    for &t in &pending {
        if try_impure_shifts {
            factor_into(t, &mut fac_buf, &mut fac_scratch);
            let max_p = fac_buf.last().map_or(1, |&(p, _)| p);
            if max_p > SMOOTH_ATOM_LIMIT
                && let Some((shifted, op_back, delta)) =
                    find_cleaner_shift(t, builder.puzzle, &mut fac_buf, &mut fac_scratch)
            {
                factor_targets.push(shifted);
                shift_resolutions.push((t, shifted, op_back, delta));
                continue;
            }
        }
        factor_targets.push(t);
    }

    factor_targets.sort_unstable();
    factor_targets.dedup();

    // Compute Bernstein pairwise-coprime basis over active targets U current pool.
    let mut combined = Vec::with_capacity(factor_targets.len() + builder.pool.len());
    combined.extend_from_slice(&factor_targets);
    combined.extend_from_slice(&builder.pool);
    let decomp = coprime_basis(&combined);

    // Filter out huge coprime atoms that cannot share exponents; solve those via finish fallback.
    let basis_len = decomp.basis.len();
    let mut small_atoms: Vec<(usize, u64)> = Vec::new();
    let mut target_exp_list: Vec<(u64, Vec<u32>)> = Vec::new();

    for (idx, &t) in factor_targets.iter().enumerate() {
        let exps = &decomp.exponents[idx];
        let mut has_huge_atom = false;
        for (b_idx, &exp) in exps.iter().enumerate() {
            if exp > 0 && decomp.basis[b_idx] > SMOOTH_ATOM_LIMIT {
                has_huge_atom = true;
                break;
            }
        }
        if !has_huge_atom {
            target_exp_list.push((t, exps.clone()));
            for (b_idx, &exp) in exps.iter().enumerate() {
                if exp > 0 {
                    small_atoms.push((b_idx, decomp.basis[b_idx]));
                }
            }
        }
    }
    small_atoms.sort_unstable_by_key(|&(_, val)| val);
    small_atoms.dedup_by_key(|pair| pair.0);

    // Build all required small coprime basis atoms jointly (low-to-high so smaller atoms seed bigger ones).
    let fast_cfg = MitmConfig::fast_repair();
    for &(_, atom) in &small_atoms {
        if builder.contains(atom) {
            continue;
        }
        if let Some(step) = builder.find_one_step_to(atom)
            && builder.apply_step(step)
        {
            continue;
        }
        if builder.pool.len() <= 40 {
            build_frontiers(&builder.pool, builder.puzzle.value_limit, scratch);
            if let Some(path) = search_target(scratch, atom, &fast_cfg, tscratch)
                && builder.apply_path(&path)
            {
                continue;
            }
        }
        let _ = builder.synthesize_value_safe(atom, 0);
    }

    if !target_exp_list.is_empty() && basis_len > 0 {
        if use_pippenger {
            build_vasc_pippenger(&decomp.basis, &target_exp_list, builder);
        } else {
            build_vasc_dominance(&decomp.basis, &target_exp_list, builder);
        }
    }

    // Apply impure wrapper t = shifted +- delta.
    for (orig_t, shifted, op_back, delta) in shift_resolutions {
        if builder.contains(orig_t) {
            continue;
        }
        if builder.contains(shifted) && builder.synthesize_value_safe(delta, 0) {
            let _ = builder.try_apply(op_back, shifted, delta);
        }
    }

    let _ = builder.finish_targets(&pending, 40, scratch, tscratch);
}

fn find_cleaner_shift(
    target: u64,
    puzzle: &Puzzle,
    fac_buf: &mut Vec<(u64, u8)>,
    fac_scratch: &mut Vec<u64>,
) -> Option<(u64, Op, u64)> {
    factor_into(target, fac_buf, fac_scratch);
    let base_max_p = fac_buf.last().map_or(1, |&(p, _)| p);
    let mut best: Option<(u64, u64, Op, u64)> = None;

    let mut deltas: Vec<u64> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16];
    for &s in &puzzle.starting_values {
        if s <= 1_000_000 {
            deltas.push(s);
        }
    }
    deltas.sort_unstable();
    deltas.dedup();

    for delta in deltas {
        // target = shifted + delta => shifted = target - delta (< target <= value_limit).
        if target > delta {
            let cand = target - delta;
            factor_into(cand, fac_buf, fac_scratch);
            let max_p = fac_buf.last().map_or(1, |&(p, _)| p);
            if max_p <= SMOOTH_ATOM_LIMIT
                && max_p.saturating_mul(100) < base_max_p
                && best.is_none_or(|(bp, _, _, _)| max_p < bp)
            {
                best = Some((max_p, cand, Op::Add, delta));
            }
        }
        // target = shifted - delta => shifted = target + delta (strictly <= value_limit!).
        if delta <= puzzle.slack(target) {
            let cand = target + delta;
            factor_into(cand, fac_buf, fac_scratch);
            let max_p = fac_buf.last().map_or(1, |&(p, _)| p);
            if max_p <= SMOOTH_ATOM_LIMIT
                && max_p.saturating_mul(100) < base_max_p
                && best.is_none_or(|(bp, _, _, _)| max_p < bp)
            {
                best = Some((max_p, cand, Op::Sub, delta));
            }
        }
    }

    best.map(|(_, shifted, op_back, delta)| (shifted, op_back, delta))
}

/// Pippenger frequent-pair vector consolidation over exponent space, strictly bounded by `value_limit`.
fn build_vasc_pippenger(
    basis: &[u64],
    target_exps: &[(u64, Vec<u32>)],
    builder: &mut DagBuilder<'_>,
) {
    let r = basis.len();
    // Maintain virtual basis values extending `basis` as super-atoms are minted.
    let mut vals: Vec<u64> = basis.to_vec();
    let mut remaining: Vec<(u64, Vec<u32>)> = target_exps
        .iter()
        .filter(|(t, _)| !builder.contains(*t))
        .map(|(t, e)| {
            let mut row = e.clone();
            row.resize(r, 0);
            (*t, row)
        })
        .collect();

    let mut limit_guard = 0usize;
    while !remaining.is_empty() && limit_guard < 512 {
        limit_guard += 1;

        // First collapse any row with L1 sum == 1 (already built) or L1 sum == 2 (single mul).
        let mut progress = false;
        let mut idx = 0usize;
        while idx < remaining.len() {
            let sum: u32 = remaining[idx].1.iter().sum();
            if sum == 0 {
                remaining.swap_remove(idx);
                progress = true;
                continue;
            }
            if sum == 1
                && let Some(pos) = remaining[idx].1.iter().position(|&c| c == 1)
            {
                let v = vals[pos];
                if builder.contains(v) && v == remaining[idx].0 {
                    remaining.swap_remove(idx);
                    progress = true;
                    continue;
                }
            }
            if sum == 2 {
                let mut pair = [0usize; 2];
                let mut cnt = 0usize;
                for (c_idx, &coef) in remaining[idx].1.iter().enumerate() {
                    for _ in 0..coef {
                        if cnt < 2 {
                            pair[cnt] = c_idx;
                            cnt += 1;
                        }
                    }
                }
                if cnt == 2 {
                    let va = vals[pair[0]];
                    let vb = vals[pair[1]];
                    if builder.try_apply(Op::Mul, va, vb) == Some(remaining[idx].0) {
                        let built = remaining.swap_remove(idx).0;
                        vals.push(built);
                        for row in &mut remaining {
                            row.1.push(0);
                        }
                        progress = true;
                        continue;
                    }
                }
            }
            idx += 1;
        }
        if remaining.is_empty() {
            break;
        }

        // Count pairwise support across active targets (including doubling j == i).
        let cur_dim = vals.len();
        let mut pair_scores: HashMap<u64, usize, U64BuildHasher> =
            HashMap::with_capacity_and_hasher(cur_dim * 4, U64BuildHasher::default());

        for (_, row) in &remaining {
            let active_cols: Vec<usize> = row
                .iter()
                .enumerate()
                .filter_map(|(c, &e)| if e > 0 { Some(c) } else { None })
                .collect();
            for (pos_a, &ca) in active_cols.iter().enumerate() {
                if !builder.contains(vals[ca]) {
                    continue;
                }
                if row[ca] >= 2 {
                    let key =
                        (u64::try_from(ca).unwrap_or(0) << 32) | u64::try_from(ca).unwrap_or(0);
                    *pair_scores.entry(key).or_default() +=
                        usize::try_from(row[ca] / 2).unwrap_or(1);
                }
                for &cb in &active_cols[(pos_a + 1)..] {
                    if builder.contains(vals[cb]) {
                        let (lo, hi) = if ca <= cb { (ca, cb) } else { (cb, ca) };
                        let key =
                            (u64::try_from(lo).unwrap_or(0) << 32) | u64::try_from(hi).unwrap_or(0);
                        let mult = row[ca].min(row[cb]);
                        *pair_scores.entry(key).or_default() += usize::try_from(mult).unwrap_or(1);
                    }
                }
            }
        }

        let best_pair = pair_scores
            .into_iter()
            .filter_map(|(key, score)| {
                let ca = (key >> 32) as usize;
                let cb = (key & 0xFFFF_FFFF) as usize;
                let prod = vals[ca].checked_mul(vals[cb])?;
                if prod <= builder.puzzle.value_limit && !builder.contains(prod) {
                    Some((score, ca == cb, prod, ca, cb))
                } else {
                    None
                }
            })
            .max_by(|lhs, rhs| {
                lhs.0
                    .cmp(&rhs.0)
                    .then_with(|| lhs.1.cmp(&rhs.1))
                    .then_with(|| rhs.2.cmp(&lhs.2))
            });

        let Some((_, _, prod, ca, cb)) = best_pair else {
            if !progress {
                break;
            }
            continue;
        };

        if builder.try_apply(Op::Mul, vals[ca], vals[cb]) != Some(prod) {
            break;
        }
        let new_col = vals.len();
        vals.push(prod);

        for (_, row) in &mut remaining {
            let take = if ca == cb {
                row[ca] / 2
            } else {
                row[ca].min(row[cb])
            };
            if take > 0 {
                if ca == cb {
                    row[ca] -= take * 2;
                } else {
                    row[ca] -= take;
                    row[cb] -= take;
                }
                row.push(take);
            } else {
                row.push(0);
            }
        }
        let _ = new_col;
    }

    // Complete any single-target exponent rows cleanly using binary exponentiation.
    for (target, row) in remaining {
        if builder.contains(target) {
            continue;
        }
        build_monomial_from_available(&vals, &row, builder);
    }
}

/// Dominance-ordered addition chain building targets ascending and multiplying by maximal sub-vectors.
fn build_vasc_dominance(
    basis: &[u64],
    target_exps: &[(u64, Vec<u32>)],
    builder: &mut DagBuilder<'_>,
) {
    let mut available: Vec<(Vec<u32>, u64)> = Vec::with_capacity(basis.len() + target_exps.len());
    for (idx, &b) in basis.iter().enumerate() {
        if builder.contains(b) {
            let mut unit = vec![0u32; basis.len()];
            unit[idx] = 1;
            available.push((unit, b));
        }
    }

    let mut ordered = target_exps.to_vec();
    ordered.sort_by_key(|(val, e)| (e.iter().sum::<u32>(), *val));

    for (target, exp_vec) in ordered {
        if builder.contains(target) {
            available.push((exp_vec, target));
            continue;
        }
        if let Some(built) = build_dominant_rec(&exp_vec, &mut available, builder) {
            let _ = built;
        }
    }
}

fn build_dominant_rec(
    goal_exp: &[u32],
    available: &mut Vec<(Vec<u32>, u64)>,
    builder: &mut DagBuilder<'_>,
) -> Option<u64> {
    if let Some((_, val)) = available.iter().find(|(e, _)| e.as_slice() == goal_exp) {
        return Some(*val);
    }
    let l1: u32 = goal_exp.iter().sum();
    if l1 == 0 {
        return None;
    }

    // Prefer squaring exact half-vector when all exponents are even (log-depth exponentiation).
    if goal_exp.iter().all(|&e| e % 2 == 0) {
        let half: Vec<u32> = goal_exp.iter().map(|&e| e / 2).collect();
        if let Some(half_val) = build_dominant_rec(&half, available, builder)
            && let Some(sq) = builder.try_apply(Op::Mul, half_val, half_val)
        {
            available.push((goal_exp.to_vec(), sq));
            return Some(sq);
        }
    }

    // Find maximal available vector u <= goal_exp elementwise.
    let mut best_u: Option<(u32, usize)> = None;
    for (idx, (e, _)) in available.iter().enumerate() {
        if e.iter().zip(goal_exp.iter()).all(|(&a, &b)| a <= b) {
            let norm: u32 = e.iter().sum();
            if norm > 0 && best_u.is_none_or(|(bn, _)| norm > bn) {
                best_u = Some((norm, idx));
            }
        }
    }

    if let Some((_, idx)) = best_u {
        let (u_exp, u_val) = available[idx].clone();
        let rem_exp: Vec<u32> = goal_exp
            .iter()
            .zip(u_exp.iter())
            .map(|(&g, &u)| g - u)
            .collect();
        if let Some(rem_val) = build_dominant_rec(&rem_exp, available, builder)
            && let Some(prod) = builder.try_apply(Op::Mul, u_val, rem_val)
        {
            available.push((goal_exp.to_vec(), prod));
            return Some(prod);
        }
    }
    None
}

fn build_monomial_from_available(vals: &[u64], row: &[u32], builder: &mut DagBuilder<'_>) {
    let mut factors: Vec<u64> = Vec::new();
    for (idx, &exp) in row.iter().enumerate() {
        if exp == 0 || idx >= vals.len() {
            continue;
        }
        let base = vals[idx];
        if !builder.contains(base) {
            continue;
        }
        let mut power_acc: Option<u64> = None;
        let mut p_base = base;
        let mut rem = exp;
        while rem > 0 {
            if (rem & 1) == 1 {
                power_acc = Some(match power_acc {
                    None => p_base,
                    Some(prev) => builder.try_apply(Op::Mul, prev, p_base).unwrap_or(prev),
                });
            }
            rem >>= 1;
            if rem > 0 {
                p_base = builder.try_apply(Op::Mul, p_base, p_base).unwrap_or(p_base);
            }
        }
        if let Some(val) = power_acc {
            factors.push(val);
        }
    }

    if let Some(&first) = factors.first() {
        let mut acc = first;
        for &fac in &factors[1..] {
            if let Some(next) = builder.try_apply(Op::Mul, acc, fac) {
                acc = next;
            }
        }
    }
}

/// Runs Solver B portfolio over `puzzle` reusing caller-owned MITM scratch buffers.
#[must_use]
pub fn solve_multiplicative_portfolio_with(
    puzzle: &Puzzle,
    profile: &PuzzleProfile,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) -> Vec<CandidateDag> {
    let mut candidates = Vec::new();
    let _ = profile;

    for &(pippenger, shifts, tag) in &[
        (true, true, "solver_b_vasc_pippenger"),
        (false, true, "solver_b_vasc_dominance"),
        (true, false, "solver_b_vasc_pure"),
    ] {
        let mut builder = DagBuilder::new(puzzle);
        solve_multiplicative_into(
            &puzzle.targets,
            &mut builder,
            pippenger,
            shifts,
            scratch,
            tscratch,
        );
        if let Some(cand) = builder.finalize(tag) {
            candidates.push(cand);
        }
    }

    if let Some(cand) = solve_multiplicative_vasc_exact(puzzle, scratch, tscratch) {
        candidates.push(cand);
    }

    candidates
}

fn solve_multiplicative_vasc_exact(
    puzzle: &Puzzle,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) -> Option<CandidateDag> {
    let req = puzzle.required_targets();
    if req.is_empty() || req.len() > 16 {
        return None;
    }
    let mut builder = DagBuilder::new(puzzle);
    let mut combined = Vec::with_capacity(req.len() + builder.pool.len());
    combined.extend_from_slice(&req);
    combined.extend_from_slice(&builder.pool);
    let decomp = coprime_basis(&combined);
    if decomp.basis.is_empty() || decomp.basis.len() > 8 {
        return None;
    }

    let mut exps: Vec<Vec<u32>> = Vec::with_capacity(req.len());
    for (idx, _) in req.iter().enumerate() {
        let row = &decomp.exponents[idx];
        for (bi, &e) in row.iter().enumerate() {
            if e > 0 && decomp.basis[bi] > SMOOTH_ATOM_LIMIT {
                return None;
            }
        }
        exps.push(row.clone());
    }

    let cfg = SolveConfig {
        time_limit_secs: 0.25,
        num_workers: 1,
        seed: 42,
    };
    let steps = solve_vasc_exact(
        &decomp.basis,
        &exps,
        puzzle.value_limit,
        &BackendChoice::Microlp,
        &cfg,
    )?;

    let fast_cfg = MitmConfig::fast_repair();
    for (bi, &atom) in decomp.basis.iter().enumerate() {
        let used = exps.iter().any(|r| r[bi] > 0);
        if !used || builder.contains(atom) {
            continue;
        }
        if let Some(step) = builder.find_one_step_to(atom)
            && builder.apply_step(step)
        {
            continue;
        }
        if builder.pool.len() <= 40 {
            build_frontiers(&builder.pool, puzzle.value_limit, scratch);
            if let Some(path) = search_target(scratch, atom, &fast_cfg, tscratch)
                && builder.apply_path(&path)
            {
                continue;
            }
        }
        let _ = builder.synthesize_value_safe(atom, 0);
    }

    let eval_vec = |exp: &[u32]| -> Option<u64> {
        let mut acc = 1u128;
        let lim = u128::from(puzzle.value_limit);
        for (&b, &e) in decomp.basis.iter().zip(exp) {
            for _ in 0..e {
                acc = acc.checked_mul(u128::from(b))?;
                if acc > lim {
                    return None;
                }
            }
        }
        u64::try_from(acc).ok()
    };

    for step in steps {
        let (Some(lv), Some(rv)) = (eval_vec(&step.left_exp), eval_vec(&step.right_exp)) else {
            continue;
        };
        if builder.contains(lv) && builder.contains(rv) {
            let op = if step.is_add { Op::Mul } else { Op::Div };
            let _ = builder.try_apply(op, lv, rv);
        }
    }

    let _ = builder.finish_targets(&req, 40, scratch, tscratch);
    builder.finalize("solver_b_vasc_exact")
}

/// Runs Solver B portfolio over `puzzle` producing verified candidate DAGs across VASC variants.
#[must_use]
pub fn solve_multiplicative_portfolio(
    puzzle: &Puzzle,
    profile: &PuzzleProfile,
) -> Vec<CandidateDag> {
    let mut scratch = FrontierScratch::new();
    let mut tscratch = TargetScratch::default();
    solve_multiplicative_portfolio_with(puzzle, profile, &mut scratch, &mut tscratch)
}
