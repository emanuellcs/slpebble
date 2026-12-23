//! Five orthogonal non-descendant LNS operators over canonical Value-DAGs.

use std::time::{Duration, Instant};

use hashbrown::{HashMap, HashSet};
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;
use slpebble_core::{CandidateDag, NodeKind, Op, Puzzle, ValueDag, checked_apply, verify_program};
use slpebble_mitm_cpu::{
    AffineScanner, MitmConfig, PathStep, U64BuildHasher, ValLoc, b1_single, build_frontiers,
    search_batch,
};
use slpebble_pebble::{
    DEFAULT_BEAM_WIDTH, PebbleResult, schedule_tier1a_unchecked, schedule_tier1b,
};
use slpebble_store::HypergraphBridge;

use crate::context::{
    DagAnalysis, LnsWorkspace, build_subpool_frontiers, ensure_scratch_subset, finalize_candidate,
    find_one_step_in_context, materialize_from_scratch, select_subpool, synthesize_into_context,
};
use crate::egraph::rewrite_subdag_egraph_with;
use crate::memetic::health_potential;

/// Discrete Large Neighborhood Search operator identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LnsOpKind {
    /// Operator 1: Joint multi-target exclusive cone cut and MITM/bridge resynthesis.
    JointConeCut,
    /// Operator 2: High-fanout hub deletion or affine/alternative hub perturbation.
    HubPerturb,
    /// Operator 3: Topological sliding-window target-order beam search.
    WindowOrderBeam,
    /// Operator 4: Bounded value-guarded equality saturation via `egg`.
    EgraphRewrite,
    /// Operator 5: Single-use intermediate fusion and register-pressure squeeze.
    PruneAndSqueeze,
}

impl LnsOpKind {
    /// Short snake-case label for provenance and telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::JointConeCut => "lns_cone",
            Self::HubPerturb => "lns_hub",
            Self::WindowOrderBeam => "lns_window",
            Self::EgraphRewrite => "lns_egraph",
            Self::PruneAndSqueeze => "lns_prune",
        }
    }
}

/// Output produced by executing a single LNS operator on an incumbent DAG.
#[derive(Clone, Debug)]
pub struct LnsMoveOutcome {
    /// Verified candidate if the operator constructed a valid (and competitive) neighbor.
    pub candidate: Option<CandidateDag>,
    /// Newly discovered legal arithmetic bridges suitable for persistent archive storage.
    pub bridges: Vec<HypergraphBridge>,
    /// Operator that generated this outcome.
    pub op: LnsOpKind,
}

fn is_better_cand(cand: &CandidateDag, best: &CandidateDag, req_targets: &[u64]) -> bool {
    (cand.program.len(), cand.peak_regs, cand.dag.bit_sum())
        .cmp(&(best.program.len(), best.peak_regs, best.dag.bit_sum()))
        .then_with(|| {
            health_potential(&cand.dag, cand.peak_regs, req_targets).total_cmp(&health_potential(
                &best.dag,
                best.peak_regs,
                req_targets,
            ))
        })
        .is_lt()
}

type SeedSig = Vec<(u8, u64, u64, u64)>;

fn step_op_code(op: Op) -> u8 {
    match op {
        Op::Add => 0,
        Op::Sub => 1,
        Op::Mul => 2,
        Op::Div => 3,
    }
}

/// Operator 1: Destroys `k in 1..=6` target exclusive cones (`K`) and rebuilds jointly into `I(K)`.
pub fn joint_cone_cut(
    puzzle: &Puzzle,
    dag: &ValueDag,
    rng: &mut Xoshiro256PlusPlus,
    ws: &mut LnsWorkspace,
) -> LnsMoveOutcome {
    joint_cone_cut_with(puzzle, dag, rng, ws, false)
}

/// Operator 1 with optional `+1` instruction uphill acceptance for SA exploration.
pub fn joint_cone_cut_with(
    puzzle: &Puzzle,
    dag: &ValueDag,
    rng: &mut Xoshiro256PlusPlus,
    ws: &mut LnsWorkspace,
    allow_uphill: bool,
) -> LnsMoveOutcome {
    let mut out = LnsMoveOutcome {
        candidate: None,
        bridges: Vec::new(),
        op: LnsOpKind::JointConeCut,
    };
    let req = puzzle.required_targets();
    if req.is_empty() || dag.op_count() == 0 {
        return out;
    }

    let analysis = DagAnalysis::analyze(puzzle, dag);
    let cone_costs: Vec<u16> = req
        .iter()
        .map(|t| {
            analysis.target_node_by_val.get(t).map_or(u16::MAX, |&idx| {
                u16::try_from(analysis.anc_ops[idx]).unwrap_or(u16::MAX)
            })
        })
        .collect();

    let k = if req.len() <= 2 {
        req.len()
    } else {
        rng.random_range(1..=req.len().min(6))
    };

    let seed_idx = rng.random_range(0..req.len());
    let seed_val = req[seed_idx];
    let seed_node = analysis.target_node_by_val.get(&seed_val).copied();
    let words = analysis.op_words;
    let mut ranked_targets: Vec<(u32, u16, u16, u64)> = req
        .iter()
        .enumerate()
        .map(|(i, &val)| {
            let overlap = if val == seed_val {
                u32::MAX
            } else if let (Some(sn), Some(&tn)) = (seed_node, analysis.target_node_by_val.get(&val))
            {
                let sb = sn * words;
                let tb = tn * words;
                (0..words)
                    .map(|w| (analysis.op_bits[sb + w] & analysis.op_bits[tb + w]).count_ones())
                    .sum()
            } else {
                0
            };
            let bit_dist = val.ilog2().abs_diff(seed_val.ilog2()) as u16;
            (overlap, bit_dist, cone_costs[i], val)
        })
        .collect();
    ranked_targets.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    if rng.random_bool(0.3) {
        let pick_pool = ranked_targets.len().min(k * 3);
        let mut chosen = Vec::with_capacity(k);
        chosen.push(seed_val);
        while chosen.len() < k {
            let c = ranked_targets[rng.random_range(0..pick_pool)].3;
            if !chosen.contains(&c) {
                chosen.push(c);
            }
        }
        ranked_targets = chosen.into_iter().map(|v| (0, 0, 0, v)).collect();
    } else {
        ranked_targets.truncate(k);
    }

    let cut_targets: Vec<u64> = ranked_targets.iter().map(|x| x.3).collect();
    let (keep_mask, cut_ops, missing) = analysis.exclusive_cone_keep(dag, &cut_targets);
    if missing.is_empty() || cut_ops == 0 {
        return out;
    }

    let (ctx_vals, out_deg_by_val, _) = analysis.extract_context(puzzle, dag, &keep_mask);
    let base_subpool = select_subpool(puzzle, &ctx_vals, &out_deg_by_val, &missing);

    // Harvest Primitive D bridges on multi-target cuts from the compact subpool cleanly once.
    if missing.len() >= 2 && !base_subpool.is_empty() {
        let batch_cfg = MitmConfig {
            enable_bridges: true,
            max_bridges: 12,
            ..MitmConfig::fast_repair()
        };
        let batch = search_batch(
            &base_subpool,
            &missing,
            puzzle.value_limit,
            &batch_cfg,
            &mut ws.scratch,
        );
        for bv in &batch.bridges {
            for step in &bv.steps {
                out.bridges.push(HypergraphBridge {
                    op: step.op,
                    left_val: step.left,
                    right_val: step.right,
                    result_val: step.out,
                    provenance: LnsOpKind::JointConeCut.as_str().to_owned(),
                });
            }
        }
    } else {
        build_frontiers(&base_subpool, puzzle.value_limit, &mut ws.scratch);
    }

    let mut orderings = Vec::with_capacity(3);
    let mut asc = missing.clone();
    asc.sort_unstable();
    let mut desc = asc.clone();
    desc.reverse();
    orderings.push(desc);
    if asc != orderings[0] {
        orderings.push(asc);
    }
    if !out.bridges.is_empty() {
        let mut with_bridge = missing;
        with_bridge.sort_unstable();
        orderings.push(with_bridge);
    }

    let mut best_cand: Option<CandidateDag> = None;
    let base_ops = dag.op_count();
    let max_cand_ops = base_ops + usize::from(allow_uphill);
    let budget_total = cut_ops + usize::from(allow_uphill);
    let mut tried_bridge = false;
    let mut scratch_is_base = true;

    for ord in &orderings {
        if !scratch_is_base {
            build_frontiers(&base_subpool, puzzle.value_limit, &mut ws.scratch);
            scratch_is_base = true;
        }
        let mut ctx_set: HashSet<u64, U64BuildHasher> = ctx_vals.iter().copied().collect();
        let mut avail = ctx_vals.clone();
        let mut steps = Vec::new();
        let mut all_ok = true;

        // Try prepending top net-positive bridge once.
        if !tried_bridge && !out.bridges.is_empty() && ord == orderings.last().unwrap() {
            tried_bridge = true;
            for b in out.bridges.iter().take(2) {
                if !ctx_set.contains(&b.result_val)
                    && ctx_set.contains(&b.left_val)
                    && ctx_set.contains(&b.right_val)
                    && checked_apply(b.op, b.left_val, b.right_val, puzzle.value_limit)
                        == Some(b.result_val)
                {
                    ctx_set.insert(b.result_val);
                    avail.push(b.result_val);
                    steps.push(PathStep {
                        op: b.op,
                        left: b.left_val,
                        right: b.right_val,
                        out: b.result_val,
                    });
                }
            }
        }

        for (step_idx, &t) in ord.iter().enumerate() {
            if steps.len() > budget_total {
                all_ok = false;
                break;
            }
            if ctx_set.contains(&t) {
                continue;
            }
            let rem_budget = budget_total - steps.len();
            if let Some(sub) =
                synthesize_into_context(puzzle, &mut ctx_set, &mut avail, t, ws, rem_budget)
            {
                let added = sub.len();
                steps.extend(sub);
                if added >= 2 && step_idx + 1 < ord.len() {
                    build_subpool_frontiers(
                        puzzle,
                        &avail,
                        &out_deg_by_val,
                        &ord[step_idx + 1..],
                        ws,
                    );
                    scratch_is_base = false;
                }
            } else if !restore_original_cone_steps(
                dag,
                &analysis,
                t,
                &mut ctx_set,
                &mut avail,
                &mut steps,
                budget_total,
            ) {
                all_ok = false;
                break;
            }
        }

        if all_ok
            && steps.len() <= budget_total
            && let Some(new_dag) = analysis.splice_steps(puzzle, dag, &keep_mask, &steps)
            && let Some(cand) =
                finalize_candidate(puzzle, new_dag, LnsOpKind::JointConeCut.as_str(), 0.0)
            && cand.program.len() <= max_cand_ops
            && best_cand
                .as_ref()
                .is_none_or(|b| is_better_cand(&cand, b, &req))
        {
            best_cand = Some(cand);
        }
    }

    out.candidate = best_cand;
    out
}

/// Operator 2: Deletes a high-fanout internal hub `h` and `Desc(h)`, rebuilding orphaned targets directly
/// or via an alternative hub sourced from `F1(P_sub)`, `B1` consensus, or an optional `AffineScanner`.
pub fn hub_perturb(
    puzzle: &Puzzle,
    dag: &ValueDag,
    scanner: Option<&dyn AffineScanner>,
    rng: &mut Xoshiro256PlusPlus,
    ws: &mut LnsWorkspace,
) -> LnsMoveOutcome {
    hub_perturb_with(puzzle, dag, scanner, rng, ws, false)
}

/// Operator 2 with optional `+1` instruction uphill acceptance for SA exploration.
pub fn hub_perturb_with(
    puzzle: &Puzzle,
    dag: &ValueDag,
    scanner: Option<&dyn AffineScanner>,
    rng: &mut Xoshiro256PlusPlus,
    ws: &mut LnsWorkspace,
    allow_uphill: bool,
) -> LnsMoveOutcome {
    let mut out = LnsMoveOutcome {
        candidate: None,
        bridges: Vec::new(),
        op: LnsOpKind::HubPerturb,
    };
    if dag.op_count() == 0 {
        return out;
    }

    let analysis = DagAnalysis::analyze(puzzle, dag);
    let mut raw_hubs: Vec<(usize, usize)> = Vec::new();
    for (idx, _node) in dag.nodes.iter().enumerate() {
        if !analysis.is_root[idx] && analysis.out_deg[idx] >= 2 {
            raw_hubs.push((idx, analysis.out_deg[idx]));
        }
    }
    if raw_hubs.is_empty() {
        return out;
    }
    raw_hubs.sort_by_key(|a| std::cmp::Reverse(a.1));

    let mut filtered_hubs: Vec<(usize, Vec<bool>, usize)> = Vec::new();
    for &(idx, _) in raw_hubs.iter().take(24) {
        let desc_mask = analysis.descendants(&[idx]);
        let cut_ops = desc_mask
            .iter()
            .enumerate()
            .filter(|&(i, &d)| d && !analysis.is_root[i])
            .count();
        if (1..=140).contains(&cut_ops) {
            filtered_hubs.push((idx, desc_mask, cut_ops));
            if filtered_hubs.len() >= 8 {
                break;
            }
        }
    }
    if filtered_hubs.is_empty() {
        return out;
    }
    let pick_idx = rng.random_range(0..filtered_hubs.len());
    let (hub_idx, desc_mask, cut_ops) = filtered_hubs.swap_remove(pick_idx);
    let hub_val = dag.nodes[hub_idx].val;

    let keep_mask: Vec<bool> = desc_mask.iter().map(|&d| !d).collect();
    let (ctx_vals, out_deg_by_val, _) = analysis.extract_context(puzzle, dag, &keep_mask);
    let ctx_lookup: HashSet<u64, U64BuildHasher> = ctx_vals.iter().copied().collect();

    let mut missing = Vec::new();
    for &t in &analysis.req_targets {
        if !ctx_lookup.contains(&t) {
            missing.push(t);
        }
    }
    if missing.is_empty() {
        return out;
    }

    let base_subpool = select_subpool(puzzle, &ctx_vals, &out_deg_by_val, &missing);
    build_frontiers(&base_subpool, puzzle.value_limit, &mut ws.scratch);

    let mut alt_hubs: Vec<(i32, Vec<PathStep>)> = Vec::new();
    // Candidate 0: direct rebuild with no extra injected hub.
    alt_hubs.push((0, Vec::new()));

    // Candidate hubs from `AffineScanner` (when supplied).
    if let Some(sc) = scanner {
        let f2_vals: Vec<u64> = ws.scratch.f2.iter().take(32_768).map(|e| e.val).collect();
        let u_cands: Vec<u64> = ws
            .scratch
            .sorted_pool
            .iter()
            .copied()
            .chain(ws.scratch.f1.iter().take(256).map(|e| e.val))
            .filter(|&u| (2..=puzzle.value_limit.min(1_000_000)).contains(&u))
            .take(512)
            .collect();
        let hits = sc.scan_affine(&u_cands, &f2_vals, &missing, puzzle.value_limit, 4);
        for hit in hits {
            if let Some(ValLoc::F2(f2_idx)) = ws.scratch.lookup(hit.v_val) {
                let p_val =
                    ws.scratch.f1[ws.scratch.f2[f2_idx as usize].parent_f1_idx as usize].val;
                if p_val != hub_val && !ctx_lookup.contains(&p_val) {
                    let mut seed_steps = Vec::new();
                    if materialize_from_scratch(&ws.scratch, p_val, &mut seed_steps) {
                        alt_hubs.push((20, seed_steps));
                    }
                }
            }
        }
    }

    // Candidate hubs from `B1(missing, I(K))` intersection voting + nearby `F1(P_sub)` scale peers.
    let mut b1_votes: HashMap<u64, u32, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(64, U64BuildHasher::default());
    for &t in &missing {
        for &a in &ctx_vals {
            for (u, _, _) in b1_single(t, a, puzzle.value_limit) {
                if u != hub_val && !ctx_lookup.contains(&u) {
                    *b1_votes.entry(u).or_insert(0) += 1;
                }
            }
        }
    }
    let hub_bits = 64 - hub_val.leading_zeros();
    let mut f1_scored: Vec<(u32, u64)> = Vec::new();
    for e in &ws.scratch.f1 {
        if e.val == hub_val || ctx_lookup.contains(&e.val) {
            continue;
        }
        let votes = b1_votes.get(&e.val).copied().unwrap_or(0);
        let ebits = 64 - e.val.leading_zeros();
        if votes >= 2 || ebits.abs_diff(hub_bits) <= 2 {
            f1_scored.push((votes * 10 + u32::from(ebits.abs_diff(hub_bits) <= 1), e.val));
        }
    }
    f1_scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for &(score, hv) in f1_scored.iter().take(4) {
        let mut seed_steps = Vec::new();
        if materialize_from_scratch(&ws.scratch, hv, &mut seed_steps) {
            alt_hubs.push((score.cast_signed(), seed_steps));
        }
    }

    // Deduplicate and prioritize alternative hub seeds by score descending (retaining direct empty seed).
    let mut dedup_hubs: HashMap<SeedSig, (i32, Vec<PathStep>)> =
        HashMap::with_capacity(alt_hubs.len());
    for (score, seed_steps) in alt_hubs {
        let mut sig: SeedSig = seed_steps
            .iter()
            .map(|s| (step_op_code(s.op), s.left, s.right, s.out))
            .collect();
        sig.sort_unstable();
        dedup_hubs
            .entry(sig)
            .and_modify(|prev| {
                if score > prev.0 {
                    *prev = (score, seed_steps.clone());
                }
            })
            .or_insert((score, seed_steps));
    }
    let mut ranked_alt_hubs: Vec<(i32, Vec<PathStep>)> = dedup_hubs.into_values().collect();
    ranked_alt_hubs.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.len().cmp(&b.1.len()))
            .then_with(|| {
                a.1.first()
                    .map_or(0, |s| s.out)
                    .cmp(&b.1.first().map_or(0, |s| s.out))
            })
    });
    if ranked_alt_hubs.len() > 6 {
        ranked_alt_hubs.truncate(6);
    }

    let base_ops = dag.op_count();
    let max_cand_ops = base_ops + usize::from(allow_uphill);
    let budget_total = cut_ops + usize::from(allow_uphill);
    let mut best_cand: Option<CandidateDag> = None;
    let mut sorted_missing = missing;
    sorted_missing.sort_unstable();
    let mut scratch_is_base = true;
    let alt_deadline = Instant::now() + Duration::from_millis(150);

    for (alt_idx, (_, seed_steps)) in ranked_alt_hubs.into_iter().enumerate() {
        if alt_idx > 0 && Instant::now() >= alt_deadline {
            break;
        }
        if !scratch_is_base {
            build_frontiers(&base_subpool, puzzle.value_limit, &mut ws.scratch);
            scratch_is_base = true;
        }
        let mut ctx_set = ctx_lookup.clone();
        let mut avail = ctx_vals.clone();
        let mut steps = Vec::new();
        for s in seed_steps {
            if checked_apply(s.op, s.left, s.right, puzzle.value_limit) == Some(s.out)
                && ctx_set.insert(s.out)
            {
                avail.push(s.out);
                out.bridges.push(HypergraphBridge {
                    op: s.op,
                    left_val: s.left,
                    right_val: s.right,
                    result_val: s.out,
                    provenance: LnsOpKind::HubPerturb.as_str().to_owned(),
                });
                steps.push(s);
            }
        }

        let mut ok = true;
        for (step_idx, &t) in sorted_missing.iter().enumerate() {
            if steps.len() > budget_total {
                ok = false;
                break;
            }
            if ctx_set.contains(&t) {
                continue;
            }
            let rem = budget_total - steps.len();
            if let Some(sub) = synthesize_into_context(puzzle, &mut ctx_set, &mut avail, t, ws, rem)
            {
                let added = sub.len();
                steps.extend(sub);
                if added >= 2 && step_idx + 1 < sorted_missing.len() {
                    build_subpool_frontiers(
                        puzzle,
                        &avail,
                        &out_deg_by_val,
                        &sorted_missing[step_idx + 1..],
                        ws,
                    );
                    scratch_is_base = false;
                }
            } else if !restore_original_cone_steps(
                dag,
                &analysis,
                t,
                &mut ctx_set,
                &mut avail,
                &mut steps,
                budget_total,
            ) {
                ok = false;
                break;
            }
        }

        if ok
            && steps.len() <= budget_total
            && let Some(new_dag) = analysis.splice_steps(puzzle, dag, &keep_mask, &steps)
            && let Some(cand) =
                finalize_candidate(puzzle, new_dag, LnsOpKind::HubPerturb.as_str(), 0.0)
            && cand.program.len() <= max_cand_ops
            && best_cand
                .as_ref()
                .is_none_or(|b| is_better_cand(&cand, b, &analysis.req_targets))
        {
            best_cand = Some(cand);
        }
    }

    out.candidate = best_cand;
    out
}

const BEAM_WIDTH: usize = 4;

#[derive(Clone)]
struct BeamNode {
    steps: Vec<PathStep>,
    bit_sum: u64,
    done_mask: u16,
    ctx_set: HashSet<u64, U64BuildHasher>,
    avail: Vec<u64>,
}

/// Operator 3: Re-orders a sliding topological target window of length `3..=8` with width-4 beam search
/// so earlier synthesized targets become operands inside the remaining context.
pub fn window_order_beam(
    puzzle: &Puzzle,
    dag: &ValueDag,
    rng: &mut Xoshiro256PlusPlus,
    ws: &mut LnsWorkspace,
) -> LnsMoveOutcome {
    window_order_beam_with(puzzle, dag, rng, ws, false)
}

/// Operator 3 with optional `+1` instruction uphill acceptance for SA exploration.
pub fn window_order_beam_with(
    puzzle: &Puzzle,
    dag: &ValueDag,
    rng: &mut Xoshiro256PlusPlus,
    ws: &mut LnsWorkspace,
    allow_uphill: bool,
) -> LnsMoveOutcome {
    let mut out = LnsMoveOutcome {
        candidate: None,
        bridges: Vec::new(),
        op: LnsOpKind::WindowOrderBeam,
    };
    let req = puzzle.required_targets();
    if req.len() < 2 || dag.op_count() == 0 {
        return out;
    }

    let analysis = DagAnalysis::analyze(puzzle, dag);
    let mut ordered_targets: Vec<(usize, u64)> = req
        .iter()
        .filter_map(|&t| analysis.target_node_by_val.get(&t).map(|&idx| (idx, t)))
        .collect();
    ordered_targets.sort_unstable();
    if ordered_targets.len() < 2 {
        return out;
    }

    let w_len = if ordered_targets.len() <= 3 {
        ordered_targets.len()
    } else {
        rng.random_range(3..=ordered_targets.len().min(8))
    };
    let start = if ordered_targets.len() == w_len {
        0
    } else {
        rng.random_range(0..=ordered_targets.len() - w_len)
    };
    let window: Vec<u64> = ordered_targets[start..start + w_len]
        .iter()
        .map(|&(_, t)| t)
        .collect();

    let (keep_mask, cut_ops, missing) = analysis.exclusive_cone_keep(dag, &window);
    if missing.is_empty() || cut_ops == 0 {
        return out;
    }

    let (ctx_vals, out_deg_by_val, _) = analysis.extract_context(puzzle, dag, &keep_mask);
    let base_subpool = select_subpool(puzzle, &ctx_vals, &out_deg_by_val, &missing);
    build_frontiers(&base_subpool, puzzle.value_limit, &mut ws.scratch);

    let m = missing.len();
    let max_budget = cut_ops + usize::from(allow_uphill);
    let init_set: HashSet<u64, U64BuildHasher> = ctx_vals.iter().copied().collect();
    let base_avail_len = ctx_vals.len();
    let mut beam = vec![BeamNode {
        steps: Vec::new(),
        bit_sum: 0,
        done_mask: 0,
        ctx_set: init_set,
        avail: ctx_vals,
    }];
    let mut scratch_refreshes = 0usize;

    for _step in 0..m {
        let mut next_beam: Vec<BeamNode> = Vec::new();
        for state in &beam {
            ensure_scratch_subset(puzzle, &state.ctx_set, &base_subpool, ws);
            if scratch_refreshes < 6 && state.avail.len() >= base_avail_len + 3 {
                let rem_targets: Vec<u64> = missing
                    .iter()
                    .enumerate()
                    .filter(|&(ti, _)| (state.done_mask & (1u16 << ti)) == 0)
                    .map(|(_, &tv)| tv)
                    .collect();
                if !rem_targets.is_empty() {
                    build_subpool_frontiers(
                        puzzle,
                        &state.avail,
                        &out_deg_by_val,
                        &rem_targets,
                        ws,
                    );
                    scratch_refreshes += 1;
                }
            }
            for (ti, &t_val) in missing.iter().enumerate() {
                if (state.done_mask & (1u16 << ti)) != 0 {
                    continue;
                }
                let rem_budget = max_budget.saturating_sub(state.steps.len());
                if rem_budget == 0 && !state.ctx_set.contains(&t_val) {
                    continue;
                }
                let mut child_set = state.ctx_set.clone();
                let mut child_avail = state.avail.clone();
                let Some(sub_steps) = synthesize_into_context(
                    puzzle,
                    &mut child_set,
                    &mut child_avail,
                    t_val,
                    ws,
                    rem_budget.max(1),
                ) else {
                    continue;
                };
                if state.steps.len() + sub_steps.len() > max_budget {
                    continue;
                }
                let mut merged = state.steps.clone();
                let extra_bits: u64 = sub_steps
                    .iter()
                    .map(|s| u64::from(64 - s.out.leading_zeros()))
                    .sum();
                merged.extend(sub_steps);
                next_beam.push(BeamNode {
                    steps: merged,
                    bit_sum: state.bit_sum + extra_bits,
                    done_mask: state.done_mask | (1u16 << ti),
                    ctx_set: child_set,
                    avail: child_avail,
                });
            }
        }
        if next_beam.is_empty() {
            return out;
        }
        next_beam.sort_by_key(|b| (b.steps.len(), b.bit_sum, b.done_mask));
        let mut kept: Vec<BeamNode> = Vec::with_capacity(BEAM_WIDTH);
        let mut seen_masks: HashSet<u16> = HashSet::with_capacity(BEAM_WIDTH * 2);
        for node in next_beam {
            if seen_masks.insert(node.done_mask) {
                kept.push(node);
                if kept.len() >= BEAM_WIDTH {
                    break;
                }
            }
        }
        beam = kept;
    }

    let base_ops = dag.op_count();
    let max_cand_ops = base_ops + usize::from(allow_uphill);
    let mut best_cand: Option<CandidateDag> = None;
    for state in beam {
        if state.done_mask.count_ones() as usize != m {
            continue;
        }
        if let Some(new_dag) = analysis.splice_steps(puzzle, dag, &keep_mask, &state.steps)
            && let Some(cand) =
                finalize_candidate(puzzle, new_dag, LnsOpKind::WindowOrderBeam.as_str(), 0.0)
            && cand.program.len() <= max_cand_ops
            && best_cand
                .as_ref()
                .is_none_or(|b| is_better_cand(&cand, b, &req))
        {
            best_cand = Some(cand);
        }
    }

    out.candidate = best_cand;
    out
}

/// Operator 4: Applies bounded value-guarded `egg` equality saturation and harvests algebraic bridges.
pub fn egraph_rewrite(
    puzzle: &Puzzle,
    dag: &ValueDag,
    rng: &mut Xoshiro256PlusPlus,
) -> LnsMoveOutcome {
    egraph_rewrite_with(puzzle, dag, rng, false)
}

/// Operator 4 with optional `+1` instruction uphill acceptance for SA exploration.
pub fn egraph_rewrite_with(
    puzzle: &Puzzle,
    dag: &ValueDag,
    rng: &mut Xoshiro256PlusPlus,
    allow_uphill: bool,
) -> LnsMoveOutcome {
    let req = puzzle.required_targets();
    if req.is_empty() || dag.op_count() == 0 {
        return LnsMoveOutcome {
            candidate: None,
            bridges: Vec::new(),
            op: LnsOpKind::EgraphRewrite,
        };
    }
    let subset = if dag.op_count() <= 80 || req.len() <= 6 {
        req
    } else {
        let count = rng.random_range(3..=req.len().min(8));
        let start = rng.random_range(0..=req.len() - count);
        req[start..start + count].to_vec()
    };

    let eg = rewrite_subdag_egraph_with(puzzle, dag, &subset, false, allow_uphill);
    LnsMoveOutcome {
        candidate: eg.candidate,
        bridges: eg.bridges,
        op: LnsOpKind::EgraphRewrite,
    }
}

/// Operator 5: Fuses single-use parent+child pairs (`2 -> 1`) and squeezes register pressure.
#[must_use]
pub fn prune_and_squeeze(puzzle: &Puzzle, orig_dag: &ValueDag) -> LnsMoveOutcome {
    let mut out = LnsMoveOutcome {
        candidate: None,
        bridges: Vec::new(),
        op: LnsOpKind::PruneAndSqueeze,
    };
    if orig_dag.op_count() == 0 {
        return out;
    }

    let mut cur_dag = orig_dag.clone();
    let mut changed = false;
    let mut fusions = 0usize;

    while fusions < 32 {
        let analysis = DagAnalysis::analyze(puzzle, &cur_dag);
        let req_set: HashSet<u64, U64BuildHasher> = analysis.req_targets.iter().copied().collect();

        // Count how many nodes compute each value to protect multi-instance register splits.
        let mut val_counts: HashMap<u64, usize, U64BuildHasher> =
            HashMap::with_capacity_and_hasher(cur_dag.nodes.len(), U64BuildHasher::default());
        for node in &cur_dag.nodes {
            *val_counts.entry(node.val).or_insert(0) += 1;
        }

        let mut improved_pass = false;
        'scan: for v_idx in 0..cur_dag.nodes.len() {
            let NodeKind::Op { left, right, .. } = cur_dag.nodes[v_idx].kind else {
                continue;
            };
            let v_val = cur_dag.nodes[v_idx].val;
            let li = left.index();
            let ri = right.index();

            let mut single_parents = Vec::new();
            for p_idx in [li, ri] {
                if !analysis.is_root[p_idx] && analysis.out_deg[p_idx] == 1 {
                    let p_val = cur_dag.nodes[p_idx].val;
                    if !req_set.contains(&p_val) || val_counts.get(&p_val).copied().unwrap_or(0) > 1
                    {
                        single_parents.push(p_idx);
                    }
                }
            }
            if single_parents.is_empty() {
                continue;
            }

            // Eliminate one single-use parent by synthesizing `v_val` in 1 step from full
            // non-descendant context `I({p, v}) = V \ Desc({v}) \ {p}`, then re-toposort.
            let desc_v = analysis.descendants(&[v_idx]);
            for &p_idx in &single_parents {
                let mut ctx_vals =
                    Vec::with_capacity(cur_dag.nodes.len() + puzzle.starting_values.len());
                let mut ctx_set: HashSet<u64, U64BuildHasher> = HashSet::with_capacity_and_hasher(
                    cur_dag.nodes.len() + puzzle.starting_values.len(),
                    U64BuildHasher::default(),
                );
                for (idx, node) in cur_dag.nodes.iter().enumerate() {
                    if !desc_v[idx] && idx != p_idx && ctx_set.insert(node.val) {
                        ctx_vals.push(node.val);
                    }
                }
                for &sv in &puzzle.starting_values {
                    if sv > 0 && sv <= puzzle.value_limit && ctx_set.insert(sv) {
                        ctx_vals.push(sv);
                    }
                }
                ctx_vals.sort_unstable();

                if let Some(step) =
                    find_one_step_in_context(&ctx_set, &ctx_vals, v_val, puzzle.value_limit)
                    && let Some(rebuilt) =
                        rebuild_with_replaced_node(puzzle, &cur_dag, &analysis, v_idx, p_idx, step)
                    && let Some(cand) = finalize_candidate(
                        puzzle,
                        rebuilt,
                        LnsOpKind::PruneAndSqueeze.as_str(),
                        0.0,
                    )
                    && cand.program.len() < cur_dag.op_count()
                {
                    cur_dag = cand.dag.clone();
                    out.candidate = Some(cand);
                    changed = true;
                    fusions += 1;
                    improved_pass = true;
                    break 'scan;
                }
            }
        }
        if !improved_pass {
            break;
        }
    }

    // Attempt Tier 1B beam scheduling only when register peak is near 48 against canonicalized DAG.
    let orig_peak = schedule_tier1a_unchecked(orig_dag).map_or(u8::MAX, |r| r.peak_regs());
    let cur_peak = if changed {
        out.candidate.as_ref().map_or(u8::MAX, |c| c.peak_regs)
    } else {
        orig_peak
    };
    if cur_peak >= 44
        && let Some(mut best) = out.candidate.clone().or_else(|| {
            finalize_candidate(
                puzzle,
                cur_dag.clone(),
                LnsOpKind::PruneAndSqueeze.as_str(),
                0.0,
            )
        })
        && let Ok(PebbleResult::Feasible { program, peak_regs }) =
            schedule_tier1b(puzzle, &best.dag, DEFAULT_BEAM_WIDTH)
        && peak_regs < best.peak_regs.min(cur_peak)
        && program.len() == best.program.len()
        && verify_program(puzzle, &program).is_ok()
    {
        best.program = program;
        best.peak_regs = peak_regs;
        out.candidate = Some(best);
    }

    out
}

/// Restores `target_val`'s original exclusive cone steps when MITM/affine repair fails on one target
/// inside a multi-target cut, keeping remaining targets repaired within `budget_total`.
fn restore_original_cone_steps(
    dag: &ValueDag,
    analysis: &DagAnalysis,
    target_val: u64,
    ctx_set: &mut HashSet<u64, U64BuildHasher>,
    avail: &mut Vec<u64>,
    steps: &mut Vec<PathStep>,
    budget_total: usize,
) -> bool {
    let Some(&root_idx) = analysis.target_node_by_val.get(&target_val) else {
        return false;
    };
    let n = dag.nodes.len();
    let mut need = vec![false; n];
    let mut stack = vec![root_idx];
    need[root_idx] = true;
    while let Some(cur) = stack.pop() {
        if let NodeKind::Op { left, right, .. } = dag.nodes[cur].kind {
            for dep in [left.index(), right.index()] {
                if !need[dep] {
                    need[dep] = true;
                    stack.push(dep);
                }
            }
        }
    }
    for (idx, node) in dag.nodes.iter().enumerate() {
        if !need[idx] {
            continue;
        }
        let NodeKind::Op { op, left, right } = node.kind else {
            continue;
        };
        if ctx_set.contains(&node.val) {
            continue;
        }
        if steps.len() >= budget_total {
            return false;
        }
        let lv = dag.nodes[left.index()].val;
        let rv = dag.nodes[right.index()].val;
        if !ctx_set.contains(&lv) || !ctx_set.contains(&rv) {
            return false;
        }
        steps.push(PathStep {
            op,
            left: lv,
            right: rv,
            out: node.val,
        });
        ctx_set.insert(node.val);
        avail.push(node.val);
    }
    ctx_set.contains(&target_val)
}

/// Rebuilds `orig_dag` with node `v_idx` replaced by `step` (using non-descendant operands in `I({p, v})`)
/// and topological Kahn ordering across surviving nodes.
fn rebuild_with_replaced_node(
    puzzle: &Puzzle,
    orig_dag: &ValueDag,
    analysis: &DagAnalysis,
    v_idx: usize,
    drop_idx: usize,
    step: PathStep,
) -> Option<ValueDag> {
    let n = orig_dag.nodes.len();
    let desc_v = analysis.descendants(&[v_idx]);

    let mut rep_for_val: HashMap<u64, usize, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(n, U64BuildHasher::default());
    for (idx, node) in orig_dag.nodes.iter().enumerate() {
        if !desc_v[idx] && idx != drop_idx {
            rep_for_val.entry(node.val).or_insert(idx);
        }
    }

    let mut root_slot_by_val: HashMap<u64, slpebble_core::Reg, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(puzzle.starting_values.len(), U64BuildHasher::default());
    for (r_idx, &sv) in puzzle.starting_values.iter().enumerate() {
        if let Ok(r) = slpebble_core::Reg::new(r_idx as u8) {
            root_slot_by_val.entry(sv).or_insert(r);
        }
    }

    let l_rep = rep_for_val.get(&step.left).copied();
    let r_rep = rep_for_val.get(&step.right).copied();
    if (l_rep.is_none() && !root_slot_by_val.contains_key(&step.left))
        || (r_rep.is_none() && !root_slot_by_val.contains_key(&step.right))
    {
        return None;
    }

    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, node) in orig_dag.nodes.iter().enumerate() {
        if idx == drop_idx {
            continue;
        }
        if idx == v_idx {
            if let Some(lr) = l_rep {
                preds[idx].push(lr);
                succs[lr].push(idx);
            }
            if let Some(rr) = r_rep
                && Some(rr) != l_rep
            {
                preds[idx].push(rr);
                succs[rr].push(idx);
            }
            continue;
        }
        if let NodeKind::Op { left, right, .. } = node.kind {
            let l = left.index();
            let r = right.index();
            if l == drop_idx || r == drop_idx {
                return None;
            }
            preds[idx].push(l);
            succs[l].push(idx);
            if r != l {
                preds[idx].push(r);
                succs[r].push(idx);
            }
        }
    }

    let mut indeg: Vec<usize> = preds.iter().map(Vec::len).collect();
    let mut queue = std::collections::VecDeque::new();
    for (idx, &deg) in indeg.iter().enumerate().take(n) {
        if idx != drop_idx && deg == 0 {
            queue.push_back(idx);
        }
    }

    let mut rebuilt = ValueDag::new();
    let mut extra_root_ids: HashMap<u64, slpebble_core::NodeId, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(2, U64BuildHasher::default());
    for needed_val in [step.left, step.right] {
        if rep_for_val.get(&needed_val).is_none()
            && !extra_root_ids.contains_key(&needed_val)
            && let Some(&reg) = root_slot_by_val.get(&needed_val)
        {
            let rid = rebuilt.push_root(needed_val, reg);
            extra_root_ids.insert(needed_val, rid);
        }
    }

    let mut old_to_new = vec![None; n];
    let mut built_count = 0usize;
    while let Some(idx) = queue.pop_front() {
        built_count += 1;
        let node = orig_dag.nodes[idx];
        let nid = if idx == v_idx {
            let nl = match l_rep {
                Some(lr) => old_to_new[lr]?,
                None => *extra_root_ids.get(&step.left)?,
            };
            let nr = match r_rep {
                Some(rr) => old_to_new[rr]?,
                None => *extra_root_ids.get(&step.right)?,
            };
            rebuilt.push_op(step.out, step.op, nl, nr)
        } else {
            match node.kind {
                NodeKind::Root { reg } => rebuilt.push_root(node.val, reg),
                NodeKind::Op { op, left, right } => {
                    let nl = old_to_new[left.index()]?;
                    let nr = old_to_new[right.index()]?;
                    rebuilt.push_op(node.val, op, nl, nr)
                }
            }
        };
        old_to_new[idx] = Some(nid);
        for &s in &succs[idx] {
            indeg[s] -= 1;
            if indeg[s] == 0 {
                queue.push_back(s);
            }
        }
    }

    if built_count + 1 != n {
        return None;
    }
    rebuilt.recompute_hashes();
    Some(rebuilt)
}
