//! Tier 2A compressed-DAG exact branch-and-bound / oracle scheduling and Tier 2B bottleneck rematerialization.

use hashbrown::HashMap;
use slpebble_core::{
    MAX_REGS, Node, NodeId, NodeKind, Op, Puzzle, ValueDag, checked_apply, verify_dag,
};
use smallvec::SmallVec;

use crate::color::{color_schedule, eval_order, eval_order_trace};
use crate::tier1a::{DagMeta, schedule_tier1a_unchecked};
use crate::tier1b::{
    DEFAULT_BEAM_WIDTH, PebbleSearchState, beam_min_peak_order, schedule_tier1a_or_1b_unchecked,
};
use crate::types::{ExactOrderOracle, PebbleError, PebbleResult};

const ALL_OPS: [Op; 4] = [Op::Add, Op::Sub, Op::Mul, Op::Div];
/// Default maximum iterative node splits permitted in Tier 2B rematerialization.
pub const DEFAULT_MAX_SPLITS: u8 = 8;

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

#[derive(Clone)]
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
        use_first_as_left: bool,
        other: usize,
    },
}

impl Recipe {
    fn cost(&self) -> usize {
        match self {
            Self::OneOp { .. } => 1,
            Self::TwoOps { .. } => 2,
        }
    }
}

fn find_remat_recipe(
    puzzle: &Puzzle,
    dag: &ValueDag,
    node_idx: usize,
    after_t2_live: &[usize],
    last_use_step: &[usize],
) -> Option<Recipe> {
    let target_val = dag.nodes[node_idx].val;
    let vl = puzzle.value_limit;

    // Cost +1a: synthesize `1 = x / x` using the live value surviving furthest past `t2`.
    if target_val == 1
        && let Some(&x) = after_t2_live.iter().max_by_key(|&&n| last_use_step[n])
    {
        return Some(Recipe::OneOp {
            op: Op::Div,
            a: x,
            b: x,
        });
    }

    // Cost +1b: original operation parents already survive past `t2`.
    if let NodeKind::Op { op, left, right } = dag.nodes[node_idx].kind {
        let l = left.index();
        let r = right.index();
        if after_t2_live.binary_search(&l).is_ok() && after_t2_live.binary_search(&r).is_ok() {
            return Some(Recipe::OneOp { op, a: l, b: r });
        }
    }

    // Cost +1c: any direct 1-step synthesis from `after_t2_live`.
    for (ia, &a) in after_t2_live.iter().enumerate() {
        let va = dag.nodes[a].val;
        for &b in &after_t2_live[ia..] {
            let vb = dag.nodes[b].val;
            for op in ALL_OPS {
                if checked_apply(op, va, vb, vl) == Some(target_val) {
                    return Some(Recipe::OneOp { op, a, b });
                }
                if a != b
                    && matches!(op, Op::Sub | Op::Div)
                    && checked_apply(op, vb, va, vl) == Some(target_val)
                {
                    return Some(Recipe::OneOp { op, a: b, b: a });
                }
            }
        }
    }

    // Cost +2: reconstruct one missing parent in 1 step from `after_t2_live`, then apply parent op.
    if let NodeKind::Op { op, left, right } = dag.nodes[node_idx].kind {
        let l = left.index();
        let r = right.index();
        let l_live = after_t2_live.binary_search(&l).is_ok();
        let r_live = after_t2_live.binary_search(&r).is_ok();
        if l_live && !r_live {
            if let Some(Recipe::OneOp {
                op: op1,
                a: a1,
                b: b1,
            }) = find_one_step_from_live(dag, r, vl, after_t2_live, last_use_step)
            {
                return Some(Recipe::TwoOps {
                    op1,
                    a1,
                    b1,
                    op2: op,
                    use_first_as_left: false,
                    other: l,
                });
            }
        } else if r_live
            && !l_live
            && let Some(Recipe::OneOp {
                op: op1,
                a: a1,
                b: b1,
            }) = find_one_step_from_live(dag, l, vl, after_t2_live, last_use_step)
        {
            return Some(Recipe::TwoOps {
                op1,
                a1,
                b1,
                op2: op,
                use_first_as_left: true,
                other: r,
            });
        }
    }

    None
}

fn find_one_step_from_live(
    dag: &ValueDag,
    node_idx: usize,
    vl: u64,
    after_t2_live: &[usize],
    last_use_step: &[usize],
) -> Option<Recipe> {
    let target_val = dag.nodes[node_idx].val;
    if target_val == 1
        && let Some(&x) = after_t2_live.iter().max_by_key(|&&n| last_use_step[n])
    {
        return Some(Recipe::OneOp {
            op: Op::Div,
            a: x,
            b: x,
        });
    }
    if let NodeKind::Op { op, left, right } = dag.nodes[node_idx].kind {
        let l = left.index();
        let r = right.index();
        if after_t2_live.binary_search(&l).is_ok() && after_t2_live.binary_search(&r).is_ok() {
            return Some(Recipe::OneOp { op, a: l, b: r });
        }
    }
    for (ia, &a) in after_t2_live.iter().enumerate() {
        let va = dag.nodes[a].val;
        for &b in &after_t2_live[ia..] {
            let vb = dag.nodes[b].val;
            for op in ALL_OPS {
                if checked_apply(op, va, vb, vl) == Some(target_val) {
                    return Some(Recipe::OneOp { op, a, b });
                }
                if a != b
                    && matches!(op, Op::Sub | Op::Div)
                    && checked_apply(op, vb, va, vl) == Some(target_val)
                {
                    return Some(Recipe::OneOp { op, a: b, b: a });
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SplitScore(usize, u8, u8, usize, usize);

fn apply_bottleneck_split(
    puzzle: &Puzzle,
    dag: &ValueDag,
    order: &[NodeId],
    worst_step: usize,
) -> Option<ValueDag> {
    let n = dag.nodes.len();
    let m = order.len();
    if m == 0 {
        return None;
    }

    let mut step_of = vec![0usize; n];
    for (step, &nid) in order.iter().enumerate() {
        step_of[nid.index()] = step;
    }

    let r_step = eval_order_trace(dag, order, true).r_step;

    let mut t1 = worst_step.min(m - 1);
    while t1 > 0 && r_step[t1 - 1] > MAX_REGS {
        t1 -= 1;
    }
    let mut t2 = worst_step.min(m - 1);
    while t2 + 1 < m && r_step[t2 + 1] > MAX_REGS {
        t2 += 1;
    }

    // Track earliest/latest consumer steps and spanning counts across `[t1, t2]`.
    let mut last_use_step = vec![usize::MAX; n];
    let mut uses_le_t2 = vec![0usize; n];
    let mut uses_gt_t2 = vec![0usize; n];
    for (step, &nid) in order.iter().enumerate() {
        let NodeKind::Op { left, right, .. } = dag.nodes[nid.index()].kind else {
            continue;
        };
        for dep in [left.index(), right.index()] {
            if last_use_step[dep] == usize::MAX || step > last_use_step[dep] {
                last_use_step[dep] = step;
            }
            if step <= t2 {
                uses_le_t2[dep] += 1;
            } else {
                uses_gt_t2[dep] += 1;
            }
        }
    }

    let mut spanning_candidates: Vec<usize> = Vec::new();
    let mut post_t2_pool: Vec<usize> = Vec::new();
    for (idx, node) in dag.nodes.iter().enumerate() {
        let def_before_t1 = match node.kind {
            NodeKind::Root { .. } => true,
            NodeKind::Op { .. } => step_of[idx] < t1,
        };
        let def_le_t2 = match node.kind {
            NodeKind::Root { .. } => true,
            NodeKind::Op { .. } => step_of[idx] <= t2,
        };
        if def_le_t2 && uses_gt_t2[idx] > 0 {
            post_t2_pool.push(idx);
        }
        if def_before_t1 && uses_gt_t2[idx] > 0 {
            spanning_candidates.push(idx);
        }
    }
    post_t2_pool.sort_unstable();

    let mut best_choice: Option<(SplitScore, usize, Recipe)> = None;
    for v in spanning_candidates {
        let pos = post_t2_pool.binary_search(&v);
        let mut live_without_v = post_t2_pool.clone();
        if let Ok(p) = pos {
            live_without_v.remove(p);
        }
        if live_without_v.is_empty() {
            continue;
        }
        if let Some(recipe) = find_remat_recipe(puzzle, dag, v, &live_without_v, &last_use_step) {
            let cost = recipe.cost();
            let is_root = matches!(dag.nodes[v].kind, NodeKind::Root { .. });
            // Favor splitting Ops with consumers both inside and beyond `[t1, t2]`.
            let net_extra =
                if !is_root && uses_le_t2[v] == 0 && !puzzle.targets.contains(&dag.nodes[v].val) {
                    cost.saturating_sub(1)
                } else {
                    cost
                };
            let key = SplitScore(
                net_extra,
                u8::from(is_root),
                u8::from(uses_le_t2[v] == 0),
                cost,
                uses_gt_t2[v],
            );
            if best_choice.as_ref().is_none_or(|&(bk, _, _)| key < bk) {
                best_choice = Some((key, v, recipe));
            }
        }
    }

    let (_, split_v, recipe) = best_choice?;

    // Rebuild DAG in validated topological order:
    // [roots, order[0..=t2], recipe_nodes, order[t2+1..] (with `split_v -> remat_id`)].
    let mut new_dag = ValueDag::new();
    let mut id_map = vec![NodeId(0); n];

    for (idx, node) in dag.nodes.iter().enumerate() {
        if let NodeKind::Root { reg } = node.kind {
            id_map[idx] = new_dag.push_root(node.val, reg);
        }
    }

    for &nid in &order[..=t2] {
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
            use_first_as_left,
            other,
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
            let noth = id_map[other];
            let (l2, r2, vl, vr) = if use_first_as_left {
                (id1, noth, v1, dag.nodes[other].val)
            } else {
                (noth, id1, dag.nodes[other].val, v1)
            };
            let v2 = checked_apply(op2, vl, vr, puzzle.value_limit)?;
            new_dag.push_op(v2, op2, l2, r2)
        }
    };

    // Divert post-`t2` consumers of `split_v` to `remat_id`.
    let mut post_map = id_map;
    post_map[split_v] = remat_id;

    for &nid in &order[(t2 + 1)..] {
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
    // Target-rooted DCE skips GVN/CSE because `multi_instance == true`, cleaning unused early splits.
    new_dag.canonicalize(puzzle).ok()?;
    Some(new_dag)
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

/// Runs full Tier 1A -> 1B -> 2A escalation, followed by Tier 2B iterative bottleneck splitting.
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

    let use_fast_tier1 = dag.op_count() > 96 && oracle.is_none();
    let first = if use_fast_tier1 {
        schedule_tier1a_or_1b_unchecked(dag, DEFAULT_BEAM_WIDTH)?
    } else {
        schedule_tiers_1a_to_2a(puzzle, dag, oracle)?
    };
    if first.is_feasible() {
        return Ok((dag.clone(), first));
    }

    let mut work_dag = dag.clone();
    let mut split_applied = false;

    for _ in 0..max_splits {
        let Some((order, beam_peak, worst_step, _)) =
            beam_min_peak_order(&work_dag, DEFAULT_BEAM_WIDTH)
        else {
            break;
        };
        if usize::from(beam_peak) <= MAX_REGS
            && let Ok((program, colored_peak)) = color_schedule(&work_dag, &order)
        {
            let extra = work_dag.op_count().saturating_sub(orig_ops);
            let out = if extra == 0 {
                PebbleResult::Feasible {
                    program,
                    peak_regs: colored_peak,
                }
            } else {
                PebbleResult::Rematerialized {
                    program,
                    peak_regs: colored_peak,
                    extra_ops: u8::try_from(extra).unwrap_or(u8::MAX),
                }
            };
            return Ok((work_dag, out));
        }
        let Some(next_dag) = apply_bottleneck_split(puzzle, &work_dag, &order, worst_step) else {
            break;
        };
        if verify_dag(puzzle, &next_dag).is_err() {
            break;
        }
        work_dag = next_dag;
        split_applied = true;
        let res = if use_fast_tier1 {
            schedule_tier1a_unchecked(&work_dag)?
        } else {
            schedule_tiers_1a_to_2a(puzzle, &work_dag, oracle)?
        };
        if let PebbleResult::Feasible { program, peak_regs } = res {
            let extra = work_dag.op_count().saturating_sub(orig_ops);
            let out = if extra == 0 {
                PebbleResult::Feasible { program, peak_regs }
            } else {
                PebbleResult::Rematerialized {
                    program,
                    peak_regs,
                    extra_ops: u8::try_from(extra).unwrap_or(u8::MAX),
                }
            };
            return Ok((work_dag, out));
        }
    }

    if use_fast_tier1
        && split_applied
        && let PebbleResult::Feasible { program, peak_regs } =
            schedule_tier1a_or_1b_unchecked(&work_dag, DEFAULT_BEAM_WIDTH)?
    {
        let extra = work_dag.op_count().saturating_sub(orig_ops);
        let out = if extra == 0 {
            PebbleResult::Feasible { program, peak_regs }
        } else {
            PebbleResult::Rematerialized {
                program,
                peak_regs,
                extra_ops: u8::try_from(extra).unwrap_or(u8::MAX),
            }
        };
        return Ok((work_dag, out));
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
