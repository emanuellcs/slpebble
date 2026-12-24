//! Tier 2A compressed-DAG exact branch-and-bound / oracle scheduling and Tier 2B bottleneck rematerialization.

use hashbrown::{HashMap, HashSet};
use slpebble_core::{
    MAX_INSTRUCTIONS, MAX_REGS, Node, NodeId, NodeKind, Op, Puzzle, ValueDag, checked_apply,
    verify_dag,
};
use smallvec::SmallVec;

use crate::color::{OrderEval, color_schedule, eval_order, eval_order_trace};
use crate::tier1a::{DagMeta, schedule_tier1a_unchecked};
use crate::tier1b::{
    DEFAULT_BEAM_WIDTH, PebbleSearchState, eval_tier1a_or_1b_best_unchecked,
    schedule_tier1a_or_1b_unchecked,
};
use crate::types::{ExactOrderOracle, PebbleError, PebbleResult};

const ALL_OPS: [Op; 4] = [Op::Add, Op::Sub, Op::Mul, Op::Div];
/// Default maximum iterative node splits permitted in Tier 2B rematerialization.
pub const DEFAULT_MAX_SPLITS: u8 = 8;
const TIER2B_FRONTIER_WIDTH: usize = 3;
const TIER2B_TOP_K: usize = 4;
const TIER2B_MAX_TOTAL_EVALS: usize = 24;
const TIER2B_E1_NODE_CAP: usize = 192;
const TIER2B_MID_LIVE_CAP: usize = 64;

/// A contracted operation chain/subtree super-node inside [`CompressedDag`].
#[derive(Clone, Debug)]
pub struct SuperNode {
    /// Output operation node of this super-node.
    pub head: NodeId,
    /// Contracted internal operations in valid topological order ending at `head`.
    pub ops_in_order: Vec<NodeId>,
    /// Internal Sethi-Ullman register demand estimated for this super-node.
    pub internal_demand: u8,
    /// Prerequisite super-node indices.
    pub preds: SmallVec<[usize; 4]>,
    /// Consumer super-node indices.
    pub consumers: SmallVec<[usize; 4]>,
}

/// Compressed DAG fusing forced single-consumer chains and private trees into super-nodes.
#[derive(Clone, Debug)]
pub struct CompressedDag {
    /// Contracted super-nodes in topological order.
    pub super_nodes: Vec<SuperNode>,
    /// Mapping from original op node index to owning super-node index (`usize::MAX` for roots).
    pub node_to_super: Vec<usize>,
}

fn collect_sethi_ullman(
    dag: &ValueDag,
    fused_into: &[Option<usize>],
    local_demand: &[u32],
    cur: usize,
    out: &mut Vec<NodeId>,
) {
    let NodeKind::Op { left, right, .. } = dag.nodes[cur].kind else {
        return;
    };
    let l = left.index();
    let r = right.index();
    let l_in = fused_into[l] == Some(cur);
    let r_in = r != l && fused_into[r] == Some(cur);
    if l_in && r_in {
        if local_demand[l] >= local_demand[r] {
            collect_sethi_ullman(dag, fused_into, local_demand, l, out);
            collect_sethi_ullman(dag, fused_into, local_demand, r, out);
        } else {
            collect_sethi_ullman(dag, fused_into, local_demand, r, out);
            collect_sethi_ullman(dag, fused_into, local_demand, l, out);
        }
    } else if l_in {
        collect_sethi_ullman(dag, fused_into, local_demand, l, out);
    } else if r_in {
        collect_sethi_ullman(dag, fused_into, local_demand, r, out);
    }
    out.push(NodeId(cur as u32));
}

impl CompressedDag {
    /// Contracts single-consumer forced unary/self-op chains and pure private trees into super-nodes
    /// ordered via recursive Sethi-Ullman (heavier subtree first) ordering.
    #[must_use]
    pub fn from_dag(dag: &ValueDag) -> Self {
        let meta = DagMeta::from_dag(dag);
        let mut fused_into: Vec<Option<usize>> = vec![None; meta.n];

        for idx in 0..meta.n {
            if !meta.is_op[idx] {
                continue;
            }
            if meta.consumers(idx).len() == 1 {
                let parent = meta.consumers(idx)[0] as usize;
                let NodeKind::Op { left, right, .. } = dag.nodes[parent].kind else {
                    continue;
                };
                let l = left.index();
                let r = right.index();
                // Fuse single-consumer node cleanly into `parent` when `parent` is a self-op
                // or every operand of `parent` also dies uniquely inside `parent`.
                let unique_in_parent =
                    meta.consumers(l).len() == 1 && (l == r || meta.consumers(r).len() == 1);
                if unique_in_parent {
                    fused_into[idx] = Some(parent);
                }
            }
        }

        // Compute subtree-local Sethi-Ullman demand (`local_demand`) inside each super-node.
        let mut local_demand = vec![1u32; meta.n];
        for (idx, &is_op) in meta.is_op.iter().enumerate().take(meta.n) {
            if !is_op {
                continue;
            }
            let NodeKind::Op { left, right, .. } = dag.nodes[idx].kind else {
                continue;
            };
            let l = left.index();
            let r = right.index();
            let dl = if fused_into[l] == Some(idx) {
                local_demand[l]
            } else {
                1
            };
            let dr = if fused_into[r] == Some(idx) {
                local_demand[r]
            } else {
                1
            };
            local_demand[idx] = if l == r {
                dl
            } else if dl == dr {
                dl + 1
            } else {
                dl.max(dr)
            };
        }

        let mut node_to_super = vec![usize::MAX; meta.n];
        let mut super_nodes: Vec<SuperNode> = Vec::new();

        for (idx, &is_op) in meta.is_op.iter().enumerate().take(meta.n) {
            if is_op && fused_into[idx].is_none() {
                let s_id = super_nodes.len();
                let mut ops_in_order = Vec::new();
                collect_sethi_ullman(dag, &fused_into, &local_demand, idx, &mut ops_in_order);
                for &m in &ops_in_order {
                    node_to_super[m.index()] = s_id;
                }
                super_nodes.push(SuperNode {
                    head: NodeId(idx as u32),
                    ops_in_order,
                    internal_demand: u8::try_from(local_demand[idx]).unwrap_or(u8::MAX),
                    preds: SmallVec::new(),
                    consumers: SmallVec::new(),
                });
            }
        }

        for s_id in 0..super_nodes.len() {
            let mut preds = SmallVec::<[usize; 4]>::new();
            for &op_nid in &super_nodes[s_id].ops_in_order {
                if let NodeKind::Op { left, right, .. } = dag.nodes[op_nid.index()].kind {
                    for dep in [left.index(), right.index()] {
                        let ps = node_to_super[dep];
                        if ps != usize::MAX && ps != s_id && !preds.contains(&ps) {
                            preds.push(ps);
                        }
                    }
                }
            }
            super_nodes[s_id].preds.clone_from(&preds);
            for p in preds {
                super_nodes[p].consumers.push(s_id);
            }
        }

        Self {
            super_nodes,
            node_to_super,
        }
    }

    /// Expands a topological order of super-nodes into full `ValueDag` operation `NodeId`s.
    #[must_use]
    pub fn expand_order(&self, super_order: &[usize]) -> Vec<NodeId> {
        let total: usize = self.super_nodes.iter().map(|s| s.ops_in_order.len()).sum();
        let mut out = Vec::with_capacity(total);
        for &sid in super_order {
            out.extend_from_slice(&self.super_nodes[sid].ops_in_order);
        }
        out
    }
}

struct BnbCtx<'a> {
    dag: &'a ValueDag,
    meta: &'a DagMeta,
    node_limit: usize,
    nodes_visited: usize,
    hit_limit: bool,
    stop_on_first: bool,
    upper_bound: usize,
    best_order: Option<Vec<NodeId>>,
    best_peak: usize,
    seen: HashMap<Vec<usize>, usize>,
}

impl BnbCtx<'_> {
    fn dfs(&mut self, state: &PebbleSearchState) {
        if self.hit_limit {
            return;
        }
        if self.stop_on_first && self.best_order.is_some() {
            return;
        }
        if state.peak > self.upper_bound {
            return;
        }
        if state.order.len() == self.meta.op_count {
            if state.peak < self.best_peak {
                self.best_peak = state.peak;
                self.best_order = Some(state.order.clone());
                self.upper_bound = state.peak.saturating_sub(1);
            }
            return;
        }

        // Quiescent non-terminal state contains only spike moves, so next peak is >= live_count + 1.
        if state.live_count + 1 > self.upper_bound {
            return;
        }

        self.nodes_visited += 1;
        if self.nodes_visited > self.node_limit {
            self.hit_limit = true;
            return;
        }

        let sched_words = state.scheduled.as_raw_slice();
        if let Some(prev_peak) = self.seen.get_mut(sched_words) {
            if *prev_peak <= state.peak {
                return;
            }
            *prev_peak = state.peak;
        } else if self.seen.len() < 200_000 {
            self.seen.insert(sched_words.to_vec(), state.peak);
        }

        let positions = state.sorted_spike_positions(self.dag, self.meta);
        for pos in positions {
            if self.hit_limit || (self.stop_on_first && self.best_order.is_some()) {
                break;
            }
            let mut child = state.clone();
            let chosen = child.ready.swap_remove(pos) as usize;
            child.step_op(self.dag, self.meta, chosen);
            if child.peak > self.upper_bound {
                continue;
            }
            let sink_limit = if self.stop_on_first {
                self.upper_bound
            } else {
                child.peak
            };
            child.drain_zero_spikes(self.dag, self.meta, sink_limit);
            if child.peak <= self.upper_bound {
                self.dfs(&child);
            }
        }
    }
}

/// Dominance-collapsed exact branch-and-bound pebbling over quiescent Theorem 2 states.
///
/// Returns `(order, min_peak_or_best, proven_exact)`.
/// When `stop_on_first` is `true`, stops on the first schedule achieving `peak <= max_allowed_peak`.
/// When `stop_on_first` is `false`, proves the exact global minimum peak up to `max_allowed_peak`.
#[must_use]
pub fn find_exact_min_peak_bnb(
    dag: &ValueDag,
    max_allowed_peak: u8,
    stop_on_first: bool,
    node_limit: usize,
) -> (Option<Vec<NodeId>>, u8, bool) {
    let meta = DagMeta::from_dag(dag);
    if meta.op_count == 0 {
        return (Some(Vec::new()), 0, true);
    }

    let max_allowed = usize::from(max_allowed_peak);
    let mut init = PebbleSearchState::new(&meta);
    let init_sink_limit = if stop_on_first {
        max_allowed
    } else {
        init.peak
    };
    init.drain_zero_spikes(dag, &meta, init_sink_limit);

    if init.peak > max_allowed {
        return (None, u8::try_from(init.peak).unwrap_or(u8::MAX), true);
    }
    if init.order.len() == meta.op_count {
        return (
            Some(init.order),
            u8::try_from(init.peak).unwrap_or(u8::MAX),
            true,
        );
    }

    let mut ctx = BnbCtx {
        dag,
        meta: &meta,
        node_limit,
        nodes_visited: 0,
        hit_limit: false,
        stop_on_first,
        upper_bound: max_allowed,
        best_order: None,
        best_peak: usize::MAX,
        seen: HashMap::with_capacity(1024),
    };
    ctx.dfs(&init);

    let proven = !ctx.hit_limit;
    let peak = if ctx.best_order.is_some() {
        u8::try_from(ctx.best_peak).unwrap_or(u8::MAX)
    } else {
        max_allowed_peak.saturating_add(1)
    };
    (ctx.best_order, peak, proven)
}

/// Runs Tier 2A exact pebbling (dominance-collapsed branch-and-bound, falling back to `oracle` if supplied).
pub fn schedule_tier2a(
    puzzle: &Puzzle,
    dag: &ValueDag,
    oracle: Option<&dyn ExactOrderOracle>,
) -> Result<PebbleResult, PebbleError> {
    verify_dag(puzzle, dag)?;
    schedule_tier2a_unchecked(puzzle, dag, oracle)
}

pub(crate) fn schedule_tier2a_unchecked(
    puzzle: &Puzzle,
    dag: &ValueDag,
    oracle: Option<&dyn ExactOrderOracle>,
) -> Result<PebbleResult, PebbleError> {
    let bnb_nodes = if dag.op_count() > 256 {
        0
    } else if dag.op_count() > 128 {
        4_000
    } else {
        150_000
    };
    let (order_opt, _, proven_bnb) = if bnb_nodes > 0 {
        find_exact_min_peak_bnb(dag, MAX_REGS as u8, true, bnb_nodes)
    } else {
        (None, (MAX_REGS + 1) as u8, false)
    };
    if let Some(order) = order_opt {
        let (program, peak) = color_schedule(dag, &order)?;
        return Ok(PebbleResult::Feasible {
            program,
            peak_regs: peak,
        });
    }
    if proven_bnb {
        return match schedule_tier1a_unchecked(dag)? {
            ok @ PebbleResult::Feasible { .. } => Ok(ok),
            PebbleResult::Rematerialized { .. } => unreachable!(),
            PebbleResult::Infeasible {
                peak_regs,
                bottleneck_antichain,
                ..
            } => Ok(PebbleResult::Infeasible {
                peak_regs: peak_regs.max((MAX_REGS + 1) as u8),
                bottleneck_antichain,
                proven_exact: true,
            }),
        };
    }

    if let Some(exact_oracle) = oracle {
        let (order, peak, proven_oracle) = exact_oracle.find_min_peak_order(puzzle, dag)?;
        if usize::from(peak) <= MAX_REGS && order.len() == dag.op_count() {
            let (program, colored_peak) = color_schedule(dag, &order)?;
            return Ok(PebbleResult::Feasible {
                program,
                peak_regs: colored_peak,
            });
        }
        let (_, _, worst_live) = if order.len() == dag.op_count() {
            eval_order(dag, &order)
        } else {
            match schedule_tier1a_unchecked(dag)? {
                PebbleResult::Infeasible {
                    bottleneck_antichain,
                    ..
                } => (peak, 0, bottleneck_antichain),
                _ => (peak, 0, Vec::new()),
            }
        };
        return Ok(PebbleResult::Infeasible {
            peak_regs: peak.max((MAX_REGS + 1) as u8),
            bottleneck_antichain: worst_live,
            proven_exact: proven_oracle,
        });
    }

    schedule_tier1a_unchecked(dag)
}

#[derive(Clone, Copy)]
enum Recipe {
    OneOp {
        op: Op,
        a: usize,
        b: usize,
    },
    TwoOps {
        op1: Op,
        a1: usize,
        b1: usize,
        op2: Op,
        /// `None` means self-op `v1 op2 v1`; `Some((other, true))` means `v1 op2 other`;
        /// `Some((other, false))` means `other op2 v1`.
        second: Option<(usize, bool)>,
    },
}

impl Recipe {
    fn cost(self) -> usize {
        match self {
            Self::OneOp { .. } => 1,
            Self::TwoOps { .. } => 2,
        }
    }
}

#[derive(Clone, Copy)]
struct E1Entry {
    op: Op,
    a: usize,
    b: usize,
    min_last_use: usize,
}

/// Exact 3-slot 1-op cache guaranteeing single-node exclusion completeness and maximum `min_last_use`.
#[derive(Clone, Copy, Default)]
struct E1Slot {
    first: Option<E1Entry>,
    avoid_a: Option<E1Entry>,
    avoid_b: Option<E1Entry>,
}

impl E1Slot {
    #[inline]
    fn insert(&mut self, cand: E1Entry) {
        let Some(f) = self.first else {
            self.first = Some(cand);
            return;
        };
        if cand.min_last_use > f.min_last_use {
            let old_a = self.avoid_a;
            let old_b = self.avoid_b;
            let mut next_avoid_a = None;
            let mut next_avoid_b = None;
            for old in [Some(f), old_a, old_b].into_iter().flatten() {
                if old.a != cand.a
                    && old.b != cand.a
                    && next_avoid_a.is_none_or(|cur: E1Entry| old.min_last_use > cur.min_last_use)
                {
                    next_avoid_a = Some(old);
                }
                if old.a != cand.b
                    && old.b != cand.b
                    && next_avoid_b.is_none_or(|cur: E1Entry| old.min_last_use > cur.min_last_use)
                {
                    next_avoid_b = Some(old);
                }
            }
            self.first = Some(cand);
            self.avoid_a = next_avoid_a;
            self.avoid_b = next_avoid_b;
        } else {
            if cand.a != f.a
                && cand.b != f.a
                && self
                    .avoid_a
                    .is_none_or(|cur| cand.min_last_use > cur.min_last_use)
            {
                self.avoid_a = Some(cand);
            }
            if cand.a != f.b
                && cand.b != f.b
                && self
                    .avoid_b
                    .is_none_or(|cur| cand.min_last_use > cur.min_last_use)
            {
                self.avoid_b = Some(cand);
            }
        }
    }

    #[inline]
    fn find_excluding(&self, excluded: usize) -> Option<E1Entry> {
        let f = self.first?;
        if f.a != excluded && f.b != excluded {
            return Some(f);
        }
        let mut best: Option<E1Entry> = None;
        for opt in [self.avoid_a, self.avoid_b] {
            if let Some(e) = opt
                && e.a != excluded
                && e.b != excluded
                && best.is_none_or(|b| e.min_last_use > b.min_last_use)
            {
                best = Some(e);
            }
        }
        best
    }
}

struct E1Pool {
    map: HashMap<u64, E1Slot>,
}

impl E1Pool {
    fn build(dag: &ValueDag, post_t2_desc: &[usize], last_use_step: &[usize], vl: u64) -> Self {
        let slice = &post_t2_desc[..post_t2_desc.len().min(TIER2B_E1_NODE_CAP)];
        let mut map: HashMap<u64, E1Slot> = HashMap::with_capacity(slice.len().saturating_mul(8));

        // Insert 1 = x / x for the two longest-surviving values so single-node exclusion stays exact.
        for &x in slice.iter().take(2) {
            map.entry(1).or_default().insert(E1Entry {
                op: Op::Div,
                a: x,
                b: x,
                min_last_use: last_use_step[x],
            });
        }

        for (ia, &a) in slice.iter().enumerate() {
            let va = dag.nodes[a].val;
            let la = last_use_step[a];
            for &b in &slice[ia..] {
                let vb = dag.nodes[b].val;
                let min_lu = la.min(last_use_step[b]);
                for op in ALL_OPS {
                    if let Some(out) = checked_apply(op, va, vb, vl) {
                        map.entry(out).or_default().insert(E1Entry {
                            op,
                            a,
                            b,
                            min_last_use: min_lu,
                        });
                    }
                    if a != b
                        && matches!(op, Op::Sub | Op::Div)
                        && let Some(out) = checked_apply(op, vb, va, vl)
                    {
                        map.entry(out).or_default().insert(E1Entry {
                            op,
                            a: b,
                            b: a,
                            min_last_use: min_lu,
                        });
                    }
                }
            }
        }
        Self { map }
    }

    #[inline]
    fn find_excluding(&self, val: u64, excluded: usize) -> Option<E1Entry> {
        self.map.get(&val)?.find_excluding(excluded)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct RecipeRank(u8, u8, usize);

#[allow(clippy::too_many_arguments)]
fn find_remat_recipe_general(
    puzzle: &Puzzle,
    dag: &ValueDag,
    node_idx: usize,
    u_step: usize,
    post_t2_desc: &[usize],
    mid_live: &[usize],
    e1_pool: &E1Pool,
    last_use_step: &[usize],
) -> Option<(Recipe, usize)> {
    let target_val = dag.nodes[node_idx].val;
    let vl = puzzle.value_limit;
    let vl128 = u128::from(vl);

    // Step 1: check all 1-op recipes (preferring place_step == u_step to avoid lifetime extension).
    let mut best_one: Option<(RecipeRank, Recipe, usize)> = None;
    let consider_one = |best: &mut Option<(RecipeRank, Recipe, usize)>,
                        op: Op,
                        a: usize,
                        b: usize,
                        min_lu: usize| {
        if a == node_idx || b == node_idx {
            return;
        }
        let place_step = u_step.min(min_lu);
        let zero_ext = u8::from(place_step < u_step);
        let rank = RecipeRank(1, zero_ext, usize::MAX - place_step);
        if best.as_ref().is_none_or(|&(br, _, _)| rank < br) {
            *best = Some((rank, Recipe::OneOp { op, a, b }, place_step));
        }
    };

    if let Some(e) = e1_pool.find_excluding(target_val, node_idx) {
        consider_one(&mut best_one, e.op, e.a, e.b, e.min_last_use);
    }

    // Check original Op parents explicitly in case `post_t2_desc` exceeded `TIER2B_E1_NODE_CAP`.
    if let NodeKind::Op { op, left, right } = dag.nodes[node_idx].kind {
        let l = left.index();
        let r = right.index();
        if l != node_idx && r != node_idx && post_t2_desc.contains(&l) && post_t2_desc.contains(&r)
        {
            consider_one(
                &mut best_one,
                op,
                l,
                r,
                last_use_step[l].min(last_use_step[r]),
            );
        }
    }

    if best_one.as_ref().is_none_or(|&(br, _, _)| br.1 > 0) && !mid_live.is_empty() {
        let live_at_u: Vec<usize> = post_t2_desc
            .iter()
            .copied()
            .filter(|&n| n != node_idx && last_use_step[n] >= u_step)
            .collect();
        for (im, &m) in mid_live.iter().enumerate() {
            let vm = dag.nodes[m].val;
            for &m2 in &mid_live[im..] {
                let vm2 = dag.nodes[m2].val;
                for op in ALL_OPS {
                    if checked_apply(op, vm, vm2, vl) == Some(target_val) {
                        consider_one(&mut best_one, op, m, m2, u_step);
                    }
                    if m != m2
                        && matches!(op, Op::Sub | Op::Div)
                        && checked_apply(op, vm2, vm, vl) == Some(target_val)
                    {
                        consider_one(&mut best_one, op, m2, m, u_step);
                    }
                }
            }
            for &p in &live_at_u {
                let vp = dag.nodes[p].val;
                for op in ALL_OPS {
                    if checked_apply(op, vm, vp, vl) == Some(target_val) {
                        consider_one(&mut best_one, op, m, p, u_step);
                    }
                    if matches!(op, Op::Sub | Op::Div)
                        && checked_apply(op, vp, vm, vl) == Some(target_val)
                    {
                        consider_one(&mut best_one, op, p, m, u_step);
                    }
                }
            }
        }
    }

    if let Some((_, recipe, place_step)) = best_one {
        return Some((recipe, place_step));
    }

    // Step 2: general 2-op synthesis via backward 1-op inversion `v1 in B_1(target_val, live)`.
    let mut best_two: Option<(RecipeRank, Recipe, usize)> = None;
    let try_v1 = |best: &mut Option<(RecipeRank, Recipe, usize)>,
                  v1: u64,
                  op2: Op,
                  second: Option<(usize, bool)>,
                  other_lu: usize| {
        if v1 == 0 || v1 > vl {
            return;
        }
        let Some(e1) = e1_pool.find_excluding(v1, node_idx) else {
            return;
        };
        let min_lu = e1.min_last_use.min(other_lu);
        let place_step = u_step.min(min_lu);
        let zero_ext = u8::from(place_step < u_step);
        let rank = RecipeRank(2, zero_ext, usize::MAX - place_step);
        if best.as_ref().is_none_or(|&(br, _, _)| rank < br) {
            *best = Some((
                rank,
                Recipe::TwoOps {
                    op1: e1.op,
                    a1: e1.a,
                    b1: e1.b,
                    op2,
                    second,
                },
                place_step,
            ));
        }
    };

    // Self-op inverses: target = v1 + v1 and target = v1 * v1.
    if target_val.is_multiple_of(2) {
        let half = target_val / 2;
        if checked_apply(Op::Add, half, half, vl) == Some(target_val) {
            try_v1(&mut best_two, half, Op::Add, None, usize::MAX);
        }
    }
    if target_val >= 4 {
        let root = target_val.isqrt();
        if root * root == target_val && checked_apply(Op::Mul, root, root, vl) == Some(target_val) {
            try_v1(&mut best_two, root, Op::Mul, None, usize::MAX);
        }
    }

    let check_other =
        |best: &mut Option<(RecipeRank, Recipe, usize)>, other: usize, other_lu: usize| {
            let vo = dag.nodes[other].val;
            // target = v1 + vo => v1 = target - vo
            if target_val > vo {
                try_v1(
                    best,
                    target_val - vo,
                    Op::Add,
                    Some((other, true)),
                    other_lu,
                );
            }
            // target = v1 - vo => v1 = target + vo
            if let Some(v1) = target_val.checked_add(vo)
                && v1 <= vl
            {
                try_v1(best, v1, Op::Sub, Some((other, true)), other_lu);
            }
            // target = vo - v1 => v1 = vo - target
            if vo > target_val {
                try_v1(
                    best,
                    vo - target_val,
                    Op::Sub,
                    Some((other, false)),
                    other_lu,
                );
            }
            // target = v1 * vo => v1 = target / vo
            if vo >= 2 && target_val.is_multiple_of(vo) {
                try_v1(
                    best,
                    target_val / vo,
                    Op::Mul,
                    Some((other, true)),
                    other_lu,
                );
            }
            // target = v1 / vo => v1 = target * vo
            if vo >= 2
                && let Some(p128) = u128::from(target_val).checked_mul(u128::from(vo))
                && p128 <= vl128
                && let Ok(v1) = u64::try_from(p128)
            {
                try_v1(best, v1, Op::Div, Some((other, true)), other_lu);
            }
            // target = vo / v1 => v1 = vo / target
            if target_val >= 2 && vo > target_val && vo.is_multiple_of(target_val) {
                try_v1(
                    best,
                    vo / target_val,
                    Op::Div,
                    Some((other, false)),
                    other_lu,
                );
            }
        };

    for &other in post_t2_desc {
        if other == node_idx {
            continue;
        }
        check_other(&mut best_two, other, last_use_step[other]);
        if best_two.as_ref().is_some_and(|&(br, _, _)| br.1 == 0) && last_use_step[other] < u_step {
            break;
        }
    }
    if best_two.as_ref().is_none_or(|&(br, _, _)| br.1 > 0) {
        for &m in mid_live {
            check_other(&mut best_two, m, u_step);
            if best_two.as_ref().is_some_and(|&(br, _, _)| br.1 == 0) {
                break;
            }
        }
    }

    best_two.map(|(_, recipe, place_step)| (recipe, place_step))
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SplitScore(u8, usize, u8, usize, u8, usize);

fn materialize_split_dag(
    puzzle: &Puzzle,
    dag: &ValueDag,
    order: &[NodeId],
    split_v: usize,
    recipe: Recipe,
    place_step: usize,
) -> Option<ValueDag> {
    let n = dag.nodes.len();
    let mut new_dag = ValueDag::new();
    let mut id_map = vec![NodeId(0); n];

    for (idx, node) in dag.nodes.iter().enumerate() {
        if let NodeKind::Root { reg } = node.kind {
            id_map[idx] = new_dag.push_root(node.val, reg);
        }
    }

    for &nid in &order[..place_step] {
        let idx = nid.index();
        let NodeKind::Op { op, left, right } = dag.nodes[idx].kind else {
            continue;
        };
        let l = id_map[left.index()];
        let r = id_map[right.index()];
        id_map[idx] = new_dag.push_op(dag.nodes[idx].val, op, l, r);
    }

    let remat_id = match recipe {
        Recipe::OneOp { op, a, b } => {
            let na = id_map[a];
            let nb = id_map[b];
            let val = checked_apply(op, dag.nodes[a].val, dag.nodes[b].val, puzzle.value_limit)?;
            new_dag.push_op(val, op, na, nb)
        }
        Recipe::TwoOps {
            op1,
            a1,
            b1,
            op2,
            second,
        } => {
            let na = id_map[a1];
            let nb = id_map[b1];
            let v1 = checked_apply(
                op1,
                dag.nodes[a1].val,
                dag.nodes[b1].val,
                puzzle.value_limit,
            )?;
            let id1 = new_dag.push_op(v1, op1, na, nb);
            let (l2, r2, vl, vr) = match second {
                None => (id1, id1, v1, v1),
                Some((other, true)) => (id1, id_map[other], v1, dag.nodes[other].val),
                Some((other, false)) => (id_map[other], id1, dag.nodes[other].val, v1),
            };
            let v2 = checked_apply(op2, vl, vr, puzzle.value_limit)?;
            new_dag.push_op(v2, op2, l2, r2)
        }
    };

    let mut post_map = id_map;
    post_map[split_v] = remat_id;

    for &nid in &order[place_step..] {
        let idx = nid.index();
        let NodeKind::Op { op, left, right } = dag.nodes[idx].kind else {
            continue;
        };
        let nl = post_map[left.index()];
        let nr = post_map[right.index()];
        let val = dag.nodes[idx].val;
        let created = Node {
            val,
            kind: NodeKind::Op {
                op,
                left: nl,
                right: nr,
            },
        };
        let new_id = NodeId(new_dag.nodes.len() as u32);
        new_dag.nodes.push(created);
        post_map[idx] = new_id;
    }

    new_dag.multi_instance = true;
    new_dag.canonicalize(puzzle).ok()?;
    if new_dag.op_count() > MAX_INSTRUCTIONS || verify_dag(puzzle, &new_dag).is_err() {
        return None;
    }
    Some(new_dag)
}

fn generate_bottleneck_splits(
    puzzle: &Puzzle,
    dag: &ValueDag,
    order: &[NodeId],
    worst_step: usize,
    top_k: usize,
) -> Vec<ValueDag> {
    let n = dag.nodes.len();
    let m = order.len();
    if m == 0 || top_k == 0 {
        return Vec::new();
    }

    let mut step_of = vec![0usize; n];
    for (step, &nid) in order.iter().enumerate() {
        step_of[nid.index()] = step;
    }

    let r_step = eval_order_trace(dag, order, true).r_step;
    let ws = worst_step.min(m - 1);
    let mut t1 = ws;
    while t1 > 0 && r_step[t1 - 1] > MAX_REGS {
        t1 -= 1;
    }
    let mut t2 = ws;
    while t2 + 1 < m && r_step[t2 + 1] > MAX_REGS {
        t2 += 1;
    }

    let mut last_use_step = vec![usize::MAX; n];
    let mut first_use_gt_t2 = vec![usize::MAX; n];
    let mut uses_before_t1 = vec![0usize; n];
    let mut uses_in_t1_to_ws = vec![0usize; n];
    let mut uses_at_ws = vec![0usize; n];
    let mut uses_after_ws_to_t2 = vec![0usize; n];
    let mut uses_after_t2 = vec![0usize; n];
    for (step, &nid) in order.iter().enumerate() {
        let NodeKind::Op { left, right, .. } = dag.nodes[nid.index()].kind else {
            continue;
        };
        let l = left.index();
        let r = right.index();
        let deps: SmallVec<[usize; 2]> = if l == r {
            SmallVec::from_slice(&[l])
        } else {
            SmallVec::from_slice(&[l, r])
        };
        for dep in deps {
            if last_use_step[dep] == usize::MAX || step > last_use_step[dep] {
                last_use_step[dep] = step;
            }
            if step < t1 {
                uses_before_t1[dep] += 1;
            } else if step < ws {
                uses_in_t1_to_ws[dep] += 1;
            } else if step == ws {
                uses_at_ws[dep] += 1;
            } else if step <= t2 {
                uses_after_ws_to_t2[dep] += 1;
            } else {
                uses_after_t2[dep] += 1;
                if first_use_gt_t2[dep] == usize::MAX || step < first_use_gt_t2[dep] {
                    first_use_gt_t2[dep] = step;
                }
            }
        }
    }

    let ws_dying_zero = match dag.nodes[order[ws].index()].kind {
        NodeKind::Op { left, right, .. } => {
            last_use_step[left.index()] > ws && last_use_step[right.index()] > ws
        }
        NodeKind::Root { .. } => false,
    };

    let target_set: HashSet<u64> = puzzle.targets.iter().copied().collect();
    let mut spanning_candidates: Vec<usize> = Vec::new();
    let mut post_t2_desc: Vec<usize> = Vec::new();
    for (idx, node) in dag.nodes.iter().enumerate() {
        let def_before_worst = match node.kind {
            NodeKind::Root { .. } => true,
            NodeKind::Op { .. } => step_of[idx] < ws,
        };
        let def_le_t2 = match node.kind {
            NodeKind::Root { .. } => true,
            NodeKind::Op { .. } => step_of[idx] <= t2,
        };
        if def_le_t2 && uses_after_t2[idx] > 0 {
            post_t2_desc.push(idx);
        }
        if def_before_worst
            && uses_after_t2[idx] > 0
            && uses_after_ws_to_t2[idx] == 0
            && (uses_at_ws[idx] == 0 || ws_dying_zero)
        {
            spanning_candidates.push(idx);
        }
    }
    if post_t2_desc.len() < 2 || spanning_candidates.is_empty() {
        return Vec::new();
    }
    post_t2_desc.sort_unstable_by(|&a, &b| last_use_step[b].cmp(&last_use_step[a]).then(a.cmp(&b)));
    let e1_pool = E1Pool::build(dag, &post_t2_desc, &last_use_step, puzzle.value_limit);

    let mut ranked: Vec<(SplitScore, usize, Recipe, usize)> = Vec::new();
    let mut mid_live: Vec<usize> = Vec::new();

    for v in spanning_candidates {
        let u_step = first_use_gt_t2[v];
        if u_step <= t2 || u_step >= m {
            continue;
        }
        mid_live.clear();
        for &nid in &order[(t2 + 1)..u_step] {
            let idx = nid.index();
            if idx != v && last_use_step[idx] != usize::MAX && last_use_step[idx] >= u_step {
                mid_live.push(idx);
                if mid_live.len() >= TIER2B_MID_LIVE_CAP {
                    break;
                }
            }
        }
        let Some((recipe, place_step)) = find_remat_recipe_general(
            puzzle,
            dag,
            v,
            u_step,
            &post_t2_desc,
            &mid_live,
            &e1_pool,
            &last_use_step,
        ) else {
            continue;
        };
        if place_step <= t2 || place_step > u_step {
            continue;
        }
        let cost = recipe.cost();
        let is_root = matches!(dag.nodes[v].kind, NodeKind::Root { .. });
        let def_before_t1 = is_root || step_of[v] < t1;
        let clears_full_window = u8::from(!(def_before_t1 && uses_in_t1_to_ws[v] == 0));
        let uses_up_to_t2 = uses_before_t1[v] + uses_in_t1_to_ws[v] + uses_at_ws[v];
        let net_extra = if !is_root && uses_up_to_t2 == 0 && !target_set.contains(&dag.nodes[v].val)
        {
            cost.saturating_sub(1)
        } else {
            cost
        };
        let zero_ext = u8::from(place_step < u_step);
        let key = SplitScore(
            clears_full_window,
            net_extra,
            zero_ext,
            cost,
            u8::from(is_root),
            uses_after_t2[v],
        );
        ranked.push((key, v, recipe, place_step));
    }

    ranked.sort_unstable_by_key(|&(k, _, _, _)| k);
    let mut out = Vec::with_capacity(top_k);
    let mut seen_hashes = HashSet::with_capacity(top_k * 2);
    for (_, v, recipe, place_step) in ranked {
        if let Some(next_dag) = materialize_split_dag(puzzle, dag, order, v, recipe, place_step)
            && seen_hashes.insert(next_dag.edge_hash)
        {
            out.push(next_dag);
            if out.len() >= top_k {
                break;
            }
        }
    }
    out
}

fn schedule_tiers_1a_to_2a(
    puzzle: &Puzzle,
    dag: &ValueDag,
    oracle: Option<&dyn ExactOrderOracle>,
) -> Result<PebbleResult, PebbleError> {
    let r1 = schedule_tier1a_or_1b_unchecked(dag, DEFAULT_BEAM_WIDTH)?;
    if r1.is_feasible() {
        return Ok(r1);
    }
    schedule_tier2a_unchecked(puzzle, dag, oracle)
}

fn wrap_remat_result(
    orig_ops: usize,
    dag: &ValueDag,
    program: slpebble_core::LinearProgram,
    peak_regs: u8,
) -> PebbleResult {
    let extra = dag.op_count().saturating_sub(orig_ops);
    if extra == 0 {
        PebbleResult::Feasible { program, peak_regs }
    } else {
        PebbleResult::Rematerialized {
            program,
            peak_regs,
            extra_ops: u8::try_from(extra).unwrap_or(u8::MAX),
        }
    }
}

struct BestFeasibleSplit {
    key: (usize, u8, u64),
    dag: ValueDag,
    program: slpebble_core::LinearProgram,
    peak_regs: u8,
}

/// Runs full Tier 1A -> 1B -> 2A escalation, followed by Tier 2B bounded backtracking
/// bottleneck rematerialization using general 1-op/2-op live recipes and fast Tier 1A/1B
/// intermediate evaluations.
///
/// Returns the final (possibly rematerialized) [`ValueDag`] alongside the [`PebbleResult`].
pub fn rematerialize_bottleneck(
    puzzle: &Puzzle,
    dag: &ValueDag,
    oracle: Option<&dyn ExactOrderOracle>,
    max_splits: u8,
) -> Result<(ValueDag, PebbleResult), PebbleError> {
    verify_dag(puzzle, dag)?;
    let orig_ops = dag.op_count();

    let use_tier2a = oracle.is_some() || orig_ops <= 96;
    let first = if use_tier2a {
        schedule_tiers_1a_to_2a(puzzle, dag, oracle)?
    } else {
        schedule_tier1a_or_1b_unchecked(dag, DEFAULT_BEAM_WIDTH)?
    };
    if first.is_feasible() || max_splits == 0 {
        return Ok((dag.clone(), first));
    }

    let (init_order, init_ev) = eval_tier1a_or_1b_best_unchecked(dag, DEFAULT_BEAM_WIDTH)?;
    if init_ev.peak <= MAX_REGS {
        let (program, colored_peak) = color_schedule(dag, &init_order)?;
        return Ok((
            dag.clone(),
            PebbleResult::Feasible {
                program,
                peak_regs: colored_peak,
            },
        ));
    }

    let mut frontier: Vec<(ValueDag, Vec<NodeId>, OrderEval)> =
        vec![(dag.clone(), init_order, init_ev.clone())];
    let mut best_infeasible: Option<(ValueDag, OrderEval)> = None;
    let mut seen_hashes = HashSet::with_capacity(TIER2B_MAX_TOTAL_EVALS + 4);
    seen_hashes.insert(dag.edge_hash);
    let mut total_evals = 0usize;

    for _depth in 0..max_splits {
        if frontier.is_empty() || total_evals >= TIER2B_MAX_TOTAL_EVALS {
            break;
        }
        let mut next_frontier: Vec<(ValueDag, Vec<NodeId>, OrderEval)> = Vec::new();
        let mut best_feasible: Option<BestFeasibleSplit> = None;

        for (parent_dag, parent_order, parent_ev) in &frontier {
            if total_evals >= TIER2B_MAX_TOTAL_EVALS {
                break;
            }
            let parent_key = (
                parent_ev.peak,
                parent_ev.overflow_steps,
                parent_ev.reg_cost(),
            );
            let splits = generate_bottleneck_splits(
                puzzle,
                parent_dag,
                parent_order,
                parent_ev.worst_step,
                TIER2B_TOP_K,
            );
            for next_dag in splits {
                if total_evals >= TIER2B_MAX_TOTAL_EVALS {
                    break;
                }
                if !seen_hashes.insert(next_dag.edge_hash) {
                    continue;
                }
                total_evals += 1;
                let (next_order, next_ev) = eval_tier1a_or_1b_best_unchecked(&next_dag, 32)?;
                if next_ev.peak <= MAX_REGS {
                    if let Ok((program, colored_peak)) = color_schedule(&next_dag, &next_order) {
                        let fkey = (next_dag.op_count(), colored_peak, next_dag.bit_sum());
                        if best_feasible.as_ref().is_none_or(|b| fkey < b.key) {
                            best_feasible = Some(BestFeasibleSplit {
                                key: fkey,
                                dag: next_dag,
                                program,
                                peak_regs: colored_peak,
                            });
                        }
                    }
                    continue;
                }

                // Require strict improvement in `(peak, overflow_steps, reg_cost)` before committing.
                let next_key = (next_ev.peak, next_ev.overflow_steps, next_ev.reg_cost());
                if next_key < parent_key {
                    if best_infeasible.as_ref().is_none_or(|(_, be)| {
                        next_key < (be.peak, be.overflow_steps, be.reg_cost())
                    }) {
                        best_infeasible = Some((next_dag.clone(), next_ev.clone()));
                    }
                    next_frontier.push((next_dag, next_order, next_ev));
                }
            }
        }

        if let Some(best) = best_feasible {
            let out = wrap_remat_result(orig_ops, &best.dag, best.program, best.peak_regs);
            return Ok((best.dag, out));
        }
        next_frontier
            .sort_by_key(|(d, _, ev)| (ev.peak, ev.overflow_steps, ev.reg_cost(), d.op_count()));
        next_frontier.truncate(TIER2B_FRONTIER_WIDTH);
        frontier = next_frontier;
    }

    if let Some((best_dag, best_ev)) = best_infeasible
        && best_ev.peak <= MAX_REGS + 2
    {
        let final_res = if oracle.is_some() || best_dag.op_count() <= 96 {
            schedule_tiers_1a_to_2a(puzzle, &best_dag, oracle)?
        } else {
            schedule_tier1a_or_1b_unchecked(&best_dag, DEFAULT_BEAM_WIDTH)?
        };
        if let PebbleResult::Feasible { program, peak_regs } = final_res {
            let out = wrap_remat_result(orig_ops, &best_dag, program, peak_regs);
            return Ok((best_dag, out));
        }
    }

    Ok((dag.clone(), first))
}

/// Escalates pebbling cleanly from Tier 1A through Tier 2B, discarding the modified DAG unless needed
/// for downstream program execution.
pub fn schedule_with_escalation(
    puzzle: &Puzzle,
    dag: &ValueDag,
    oracle: Option<&dyn ExactOrderOracle>,
) -> Result<PebbleResult, PebbleError> {
    let (_, res) = rematerialize_bottleneck(puzzle, dag, oracle, DEFAULT_MAX_SPLITS)?;
    Ok(res)
}
