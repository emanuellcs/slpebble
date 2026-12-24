//! Solver A (`tiny`): IDA* exact optimality certifier with Zobrist hashing and admissible bounds.

use hashbrown::HashMap;
use slpebble_core::{
    CandidateDag, MAX_CELL_BYTES, MAX_INSTRUCTIONS, Op, Puzzle, checked_apply, verify_program,
};
use slpebble_cpsat::{BackendChoice, SolveConfig, solve_tiny_exact};
use slpebble_mitm_cpu::{PathStep, U64BuildHasher};
use slpebble_pebble::canonicalize_pebble_safe;
use smallvec::SmallVec;

use crate::builder::DagBuilder;

/// Result emitted by Solver A including whether IDA* certified global minimum instruction count.
#[derive(Clone, Debug)]
pub struct TinySolveResult {
    /// Verified 48-register candidate solution.
    pub candidate: CandidateDag,
    /// `true` when IDA* proved no strictly shorter straight-line program exists.
    pub certified_optimal: bool,
    /// Total IDA* search node expansions executed.
    pub nodes_expanded: usize,
}

#[derive(Clone, Copy)]
struct NextMove {
    step: PathStep,
    next_mask: u64,
    hits_target: bool,
}

/// Admissible lower bound `max(h1, h2)` on remaining ops for bitmask states (`V <= 64`).
#[inline]
fn admissible_lb_bitmask(avail_mask: u64, target_mask: u64, value_limit: u64) -> usize {
    let need_mask = target_mask & !avail_mask;
    let h1 = need_mask.count_ones() as usize;
    if h1 == 0 {
        return 0;
    }
    let cur_max = u64::from(64 - avail_mask.leading_zeros());
    let max_need = u64::from(64 - need_mask.leading_zeros());
    let mut horizon = cur_max.max(1);
    let mut h2 = 0usize;
    while horizon < max_need {
        let sq = horizon.saturating_mul(horizon);
        let dbl = horizon.saturating_mul(2);
        horizon = sq.max(dbl).min(value_limit);
        h2 += 1;
        if horizon == value_limit && horizon < max_need {
            return usize::MAX / 4;
        }
        if h2 > 16 {
            break;
        }
    }
    h1.max(h2)
}

fn collect_moves_bitmask(
    avail_mask: u64,
    need_mask: u64,
    value_limit: u64,
    only_target_hits: bool,
    moves: &mut SmallVec<[NextMove; 64]>,
) -> bool {
    moves.clear();
    let mut any_hit = false;

    let mut vals = SmallVec::<[u64; 32]>::new();
    let mut tmp = avail_mask;
    while tmp != 0 {
        let bit = tmp.trailing_zeros();
        vals.push(u64::from(bit) + 1);
        tmp &= tmp - 1;
    }

    let len = vals.len();
    for i in 0..len {
        let val_a = vals[i];
        for j in i..len {
            let val_b = vals[j];
            for op in [Op::Add, Op::Mul, Op::Sub, Op::Div] {
                if let Some(out) = checked_apply(op, val_a, val_b, value_limit) {
                    let bit = 1u64 << (out - 1);
                    if (avail_mask & bit) == 0 {
                        let hits_target = (need_mask & bit) != 0;
                        any_hit |= hits_target;
                        if !only_target_hits || hits_target {
                            moves.push(NextMove {
                                step: PathStep {
                                    op,
                                    left: val_a,
                                    right: val_b,
                                    out,
                                },
                                next_mask: avail_mask | bit,
                                hits_target,
                            });
                        }
                    }
                }
                if !op.is_commutative()
                    && i != j
                    && let Some(out) = checked_apply(op, val_b, val_a, value_limit)
                {
                    let bit = 1u64 << (out - 1);
                    if (avail_mask & bit) == 0 {
                        let hits_target = (need_mask & bit) != 0;
                        any_hit |= hits_target;
                        if !only_target_hits || hits_target {
                            moves.push(NextMove {
                                step: PathStep {
                                    op,
                                    left: val_b,
                                    right: val_a,
                                    out,
                                },
                                next_mask: avail_mask | bit,
                                hits_target,
                            });
                        }
                    }
                }
            }
        }
    }

    // Prioritize target-covering moves first, then larger values / multiplications.
    moves.sort_by(|lhs, rhs| {
        rhs.hits_target
            .cmp(&lhs.hits_target)
            .then_with(|| rhs.step.out.cmp(&lhs.step.out))
            .then_with(|| (rhs.step.op as u8).cmp(&(lhs.step.op as u8)))
    });
    any_hit
}

#[allow(clippy::too_many_arguments)]
fn ida_dfs_bitmask(
    avail_mask: u64,
    target_mask: u64,
    value_limit: u64,
    rem_budget: usize,
    max_nodes: usize,
    nodes_expanded: &mut usize,
    failed_depth: &mut HashMap<u64, u8, U64BuildHasher>,
    solution: &mut Vec<PathStep>,
) -> Result<bool, ()> {
    let need_mask = target_mask & !avail_mask;
    if need_mask == 0 {
        return Ok(true);
    }
    let lb = admissible_lb_bitmask(avail_mask, target_mask, value_limit);
    if lb > rem_budget {
        return Ok(false);
    }
    if *nodes_expanded >= max_nodes {
        return Err(());
    }
    if let Some(&prev_fail_rem) = failed_depth.get(&avail_mask)
        && usize::from(prev_fail_rem) >= rem_budget
    {
        return Ok(false);
    }

    *nodes_expanded += 1;
    let h1 = need_mask.count_ones() as usize;
    let only_target_hits = rem_budget == h1;

    let mut moves: SmallVec<[NextMove; 64]> = SmallVec::new();
    let any_hit = collect_moves_bitmask(
        avail_mask,
        need_mask,
        value_limit,
        only_target_hits,
        &mut moves,
    );

    // 1-step lookahead h3: if zero 1-step transitions cover any target, at least h1 + 1 ops remain.
    if !any_hit && rem_budget <= h1 {
        let rem_u8 = u8::try_from(rem_budget).unwrap_or(u8::MAX);
        failed_depth
            .entry(avail_mask)
            .and_modify(|prev| *prev = (*prev).max(rem_u8))
            .or_insert(rem_u8);
        return Ok(false);
    }

    for mv in moves {
        solution.push(mv.step);
        if ida_dfs_bitmask(
            mv.next_mask,
            target_mask,
            value_limit,
            rem_budget - 1,
            max_nodes,
            nodes_expanded,
            failed_depth,
            solution,
        )? {
            return Ok(true);
        }
        solution.pop();
    }

    let rem_u8 = u8::try_from(rem_budget).unwrap_or(u8::MAX);
    failed_depth
        .entry(avail_mask)
        .and_modify(|prev| *prev = (*prev).max(rem_u8))
        .or_insert(rem_u8);
    Ok(false)
}

/// Runs exact IDA* search for small puzzles (`value_limit <= 64`), falling back to bounded exact
/// MILP/CP-SAT synthesis up to `value_limit <= 128`, returning a verified [`TinySolveResult`].
#[must_use]
pub fn solve_tiny_ida(puzzle: &Puzzle, max_nodes: usize) -> Option<TinySolveResult> {
    if puzzle.value_limit == 0 || puzzle.value_limit > 128 {
        return None;
    }

    if puzzle.value_limit <= 64 {
        let mut avail_mask = 0u64;
        for &s in &puzzle.starting_values {
            if s >= 1 && s <= puzzle.value_limit {
                avail_mask |= 1u64 << (s - 1);
            }
        }
        let mut target_mask = 0u64;
        for &t in &puzzle.targets {
            if t >= 1 && t <= puzzle.value_limit {
                target_mask |= 1u64 << (t - 1);
            }
        }

        if (target_mask & !avail_mask) == 0 {
            let cand = DagBuilder::new(puzzle).finalize("solver_a_tiny_trivial")?;
            return Some(TinySolveResult {
                candidate: cand,
                certified_optimal: true,
                nodes_expanded: 1,
            });
        }

        let lb = admissible_lb_bitmask(avail_mask, target_mask, puzzle.value_limit);
        let max_depth = 16usize;
        let mut failed_depth = HashMap::with_capacity_and_hasher(8_192, U64BuildHasher::default());
        let mut solution = Vec::with_capacity(max_depth);
        let mut nodes_expanded = 0usize;

        for depth in lb..=max_depth {
            solution.clear();
            match ida_dfs_bitmask(
                avail_mask,
                target_mask,
                puzzle.value_limit,
                depth,
                max_nodes,
                &mut nodes_expanded,
                &mut failed_depth,
                &mut solution,
            ) {
                Ok(true) => {
                    let mut builder = DagBuilder::new(puzzle);
                    let mut ok = true;
                    for &step in &solution {
                        if !builder.apply_step(step) {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                    if let Some(cand) = builder.finalize("solver_a_tiny_ida") {
                        return Some(TinySolveResult {
                            candidate: cand,
                            certified_optimal: true,
                            nodes_expanded,
                        });
                    }
                    break;
                }
                Ok(false) => {}
                Err(()) => break,
            }
        }
    }

    let cfg = SolveConfig {
        time_limit_secs: 0.4,
        num_workers: 1,
        seed: 42,
        ..SolveConfig::default()
    };
    let (mut dag, optimal) = solve_tiny_exact(puzzle, 16, &BackendChoice::Microlp, &cfg)?;
    let pebble_res = canonicalize_pebble_safe(puzzle, &mut dag).ok()?;
    let (program, peak_regs) = pebble_res.into_program()?;
    if program.len() > MAX_INSTRUCTIONS || program.compact_json_len() > MAX_CELL_BYTES {
        return None;
    }
    verify_program(puzzle, &program).ok()?;
    Some(TinySolveResult {
        candidate: CandidateDag {
            dag,
            program,
            peak_regs,
            provenance: "solver_a_tiny_exact".to_owned(),
            discovery_cost_sec: 0.0,
        },
        certified_optimal: optimal,
        nodes_expanded: 1,
    })
}
