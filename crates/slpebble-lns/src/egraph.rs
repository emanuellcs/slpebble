//! Bounded value-guarded equality saturation (`egg`) over positive integers `<= value_limit`.

use std::sync::Arc;
use std::time::Duration;

use egg::{
    Analysis, Condition, CostFunction, DidMerge, EGraph, Extractor, Id, RecExpr, Rewrite, Runner,
    Subst, Var, define_language,
};
use hashbrown::{HashMap, HashSet};
use slpebble_core::{CandidateDag, NodeKind, Op, Puzzle, ValueDag, checked_apply};
use slpebble_mitm_cpu::{PathStep, U64BuildHasher};
use slpebble_store::HypergraphBridge;

use crate::context::{DagAnalysis, finalize_candidate};

define_language! {
    /// Positive-integer arithmetic e-graph language matching `SLPebble` primitives.
    pub enum SlpLang {
        Num(u64),
        "+" = Add([Id; 2]),
        "-" = Sub([Id; 2]),
        "*" = Mul([Id; 2]),
        "/" = Div([Id; 2]),
    }
}

/// `egg::Analysis` lattice computing `Some(val)` iff all children and the operation obey `SLPebble` legality.
#[derive(Clone, Debug)]
pub struct LegalValAnalysis {
    /// Maximum legal integer allowed in any register (`<= 10^18`).
    pub value_limit: u64,
    /// Precomputed context values in `I(K')` unified automatically to `SlpLang::Num(v)` for cost-0 sharing.
    pub known_ctx: Arc<HashSet<u64, U64BuildHasher>>,
    /// Maps each novel positive intermediate value to an e-class representative for deduplication.
    pub val_to_id: HashMap<u64, Id, U64BuildHasher>,
}

impl LegalValAnalysis {
    fn with_ctx(value_limit: u64, known_ctx: Arc<HashSet<u64, U64BuildHasher>>) -> Self {
        Self {
            value_limit,
            known_ctx,
            val_to_id: HashMap::with_hasher(U64BuildHasher::default()),
        }
    }
}

impl Analysis<SlpLang> for LegalValAnalysis {
    type Data = Option<u64>;

    fn make(egraph: &mut EGraph<SlpLang, Self>, enode: &SlpLang, _id: Id) -> Self::Data {
        let limit = egraph.analysis.value_limit;
        let val_of = |c: Id| egraph[c].data;
        match *enode {
            SlpLang::Num(v) => (1..=limit).contains(&v).then_some(v),
            SlpLang::Add([a, b]) => checked_apply(Op::Add, val_of(a)?, val_of(b)?, limit),
            SlpLang::Sub([a, b]) => checked_apply(Op::Sub, val_of(a)?, val_of(b)?, limit),
            SlpLang::Mul([a, b]) => checked_apply(Op::Mul, val_of(a)?, val_of(b)?, limit),
            SlpLang::Div([a, b]) => checked_apply(Op::Div, val_of(a)?, val_of(b)?, limit),
        }
    }

    fn merge(&mut self, a: &mut Self::Data, b: Self::Data) -> DidMerge {
        match (*a, b) {
            (Some(_), _) => DidMerge(false, *a != b),
            (None, Some(v)) => {
                *a = Some(v);
                DidMerge(true, false)
            }
            (None, None) => DidMerge(false, false),
        }
    }

    fn modify(egraph: &mut EGraph<SlpLang, Self>, id: Id) {
        if let Some(v) = egraph[id].data {
            if egraph.analysis.known_ctx.contains(&v) {
                let num_node = SlpLang::Num(v);
                if !egraph[id].nodes.contains(&num_node) {
                    let nid = egraph.add(num_node);
                    egraph.union(id, nid);
                }
            } else if let Some(&prev) = egraph.analysis.val_to_id.get(&v) {
                let p_find = egraph.find(prev);
                let cur_find = egraph.find(id);
                if p_find == cur_find {
                    egraph.analysis.val_to_id.insert(v, p_find);
                } else {
                    egraph.union(cur_find, p_find);
                }
            } else {
                egraph.analysis.val_to_id.insert(v, id);
            }
        }
    }
}

const INF_COST: u64 = 1_000_000_000;

struct LegalValCost<'a> {
    context_vals: &'a HashSet<u64, U64BuildHasher>,
    value_limit: u64,
    egraph: &'a EGraph<SlpLang, LegalValAnalysis>,
}

impl CostFunction<SlpLang> for LegalValCost<'_> {
    type Cost = u64;

    fn cost<C>(&mut self, enode: &SlpLang, mut costs: C) -> Self::Cost
    where
        C: FnMut(Id) -> Self::Cost,
    {
        match *enode {
            SlpLang::Num(v) => {
                if self.context_vals.contains(&v) {
                    0
                } else {
                    INF_COST
                }
            }
            SlpLang::Add([a, b])
            | SlpLang::Sub([a, b])
            | SlpLang::Mul([a, b])
            | SlpLang::Div([a, b]) => {
                let op = match enode {
                    SlpLang::Add(_) => Op::Add,
                    SlpLang::Sub(_) => Op::Sub,
                    SlpLang::Mul(_) => Op::Mul,
                    SlpLang::Div(_) => Op::Div,
                    SlpLang::Num(_) => unreachable!(),
                };
                let (Some(va), Some(vb)) = (self.egraph[a].data, self.egraph[b].data) else {
                    return INF_COST;
                };
                if checked_apply(op, va, vb, self.value_limit).is_none() {
                    return INF_COST;
                }
                let ca = costs(a);
                let cb = costs(b);
                if ca >= INF_COST || cb >= INF_COST {
                    return INF_COST;
                }
                1u64.saturating_add(ca).saturating_add(cb)
            }
        }
    }
}

fn var_pair(a: &str, b: &str) -> (Var, Var) {
    (
        a.parse().expect("valid pattern var"),
        b.parse().expect("valid pattern var"),
    )
}

fn cond_legal_op(
    op: Op,
    lhs: &'static str,
    rhs: &'static str,
) -> impl Condition<SlpLang, LegalValAnalysis> + Clone {
    let (va, vb) = var_pair(lhs, rhs);
    move |egraph: &mut EGraph<SlpLang, LegalValAnalysis>, id: Id, subst: &Subst| {
        if egraph[id].data.is_none() {
            return false;
        }
        let (Some(xa), Some(xb)) = (egraph[subst[va]].data, egraph[subst[vb]].data) else {
            return false;
        };
        checked_apply(op, xa, xb, egraph.analysis.value_limit).is_some()
    }
}

fn cond_legal_both(
    op1: Op,
    a1: &'static str,
    b1: &'static str,
    op2: Op,
    a2: &'static str,
    b2: &'static str,
) -> impl Condition<SlpLang, LegalValAnalysis> + Clone {
    let (v1a, v1b) = var_pair(a1, b1);
    let (v2a, v2b) = var_pair(a2, b2);
    move |egraph: &mut EGraph<SlpLang, LegalValAnalysis>, id: Id, subst: &Subst| {
        if egraph[id].data.is_none() {
            return false;
        }
        let limit = egraph.analysis.value_limit;
        let (Some(x1a), Some(x1b), Some(x2a), Some(x2b)) = (
            egraph[subst[v1a]].data,
            egraph[subst[v1b]].data,
            egraph[subst[v2a]].data,
            egraph[subst[v2b]].data,
        ) else {
            return false;
        };
        checked_apply(op1, x1a, x1b, limit).is_some()
            && checked_apply(op2, x2a, x2b, limit).is_some()
    }
}

/// Builds the full value-guarded arithmetic rewrite rule set.
#[must_use]
pub fn build_guarded_rules(has_unit_in_ctx: bool) -> Vec<Rewrite<SlpLang, LegalValAnalysis>> {
    let mut rules: Vec<Rewrite<SlpLang, LegalValAnalysis>> = vec![
        egg::rewrite!("comm-add"; "(+ ?a ?b)" => "(+ ?b ?a)"),
        egg::rewrite!("comm-mul"; "(* ?a ?b)" => "(* ?b ?a)"),
        egg::rewrite!("assoc-add-r"; "(+ (+ ?a ?b) ?c)" => "(+ ?a (+ ?b ?c))" if cond_legal_op(Op::Add, "?b", "?c")),
        egg::rewrite!("assoc-add-l"; "(+ ?a (+ ?b ?c))" => "(+ (+ ?a ?b) ?c)" if cond_legal_op(Op::Add, "?a", "?b")),
        egg::rewrite!("assoc-mul-r"; "(* (* ?a ?b) ?c)" => "(* ?a (* ?b ?c))" if cond_legal_op(Op::Mul, "?b", "?c")),
        egg::rewrite!("assoc-mul-l"; "(* ?a (* ?b ?c))" => "(* (* ?a ?b) ?c)" if cond_legal_op(Op::Mul, "?a", "?b")),
        egg::rewrite!("cancel-add-sub"; "(- (+ ?a ?b) ?b)" => "?a"),
        egg::rewrite!("cancel-sub-add"; "(+ (- ?a ?b) ?b)" => "?a"),
        egg::rewrite!("cancel-mul-div"; "(/ (* ?a ?b) ?b)" => "?a"),
        egg::rewrite!("cancel-div-mul"; "(* (/ ?a ?b) ?b)" => "?a"),
        egg::rewrite!("reassoc-add-sub-1"; "(- (+ ?a ?b) ?c)" => "(+ ?a (- ?b ?c))" if cond_legal_op(Op::Sub, "?b", "?c")),
        egg::rewrite!("reassoc-add-sub-2"; "(+ ?a (- ?b ?c))" => "(- (+ ?a ?b) ?c)" if cond_legal_op(Op::Add, "?a", "?b")),
        egg::rewrite!("reassoc-add-sub-3"; "(- (+ ?a ?b) ?c)" => "(+ (- ?a ?c) ?b)" if cond_legal_op(Op::Sub, "?a", "?c")),
        egg::rewrite!("reassoc-add-sub-4"; "(+ (- ?a ?c) ?b)" => "(- (+ ?a ?b) ?c)" if cond_legal_op(Op::Add, "?a", "?b")),
        egg::rewrite!("reassoc-sub-sub-1"; "(- (- ?a ?b) ?c)" => "(- ?a (+ ?b ?c))" if cond_legal_op(Op::Add, "?b", "?c")),
        egg::rewrite!("reassoc-sub-sub-2"; "(- ?a (+ ?b ?c))" => "(- (- ?a ?b) ?c)" if cond_legal_op(Op::Sub, "?a", "?b")),
        egg::rewrite!("reassoc-sub-sub-3"; "(- ?a (- ?b ?c))" => "(- (+ ?a ?c) ?b)" if cond_legal_op(Op::Add, "?a", "?c")),
        egg::rewrite!("reassoc-sub-sub-4"; "(- (+ ?a ?c) ?b)" => "(- ?a (- ?b ?c))" if cond_legal_op(Op::Sub, "?b", "?c")),
        egg::rewrite!("reassoc-mul-div-1"; "(/ (* ?a ?b) ?c)" => "(* ?a (/ ?b ?c))" if cond_legal_op(Op::Div, "?b", "?c")),
        egg::rewrite!("reassoc-mul-div-2"; "(* ?a (/ ?b ?c))" => "(/ (* ?a ?b) ?c)" if cond_legal_op(Op::Mul, "?a", "?b")),
        egg::rewrite!("reassoc-div-div-1"; "(/ (/ ?a ?b) ?c)" => "(/ ?a (* ?b ?c))" if cond_legal_op(Op::Mul, "?b", "?c")),
        egg::rewrite!("reassoc-div-div-2"; "(/ ?a (* ?b ?c))" => "(/ (/ ?a ?b) ?c)" if cond_legal_op(Op::Div, "?a", "?b")),
        egg::rewrite!("factor-mul-add"; "(+ (* ?a ?b) (* ?a ?c))" => "(* ?a (+ ?b ?c))" if cond_legal_op(Op::Add, "?b", "?c")),
        egg::rewrite!("factor-mul-sub"; "(- (* ?a ?b) (* ?a ?c))" => "(* ?a (- ?b ?c))" if cond_legal_op(Op::Sub, "?b", "?c")),
        egg::rewrite!("factor-div-add"; "(+ (/ ?a ?c) (/ ?b ?c))" => "(/ (+ ?a ?b) ?c)" if cond_legal_op(Op::Add, "?a", "?b")),
        egg::rewrite!("factor-div-sub"; "(- (/ ?a ?c) (/ ?b ?c))" => "(/ (- ?a ?b) ?c)" if cond_legal_op(Op::Sub, "?a", "?b")),
        egg::rewrite!("dist-mul-add"; "(* ?a (+ ?b ?c))" => "(+ (* ?a ?b) (* ?a ?c))" if cond_legal_both(Op::Mul, "?a", "?b", Op::Mul, "?a", "?c")),
        egg::rewrite!("dist-mul-sub"; "(* ?a (- ?b ?c))" => "(- (* ?a ?b) (* ?a ?c))" if cond_legal_both(Op::Mul, "?a", "?b", Op::Mul, "?a", "?c")),
        egg::rewrite!("dist-div-add"; "(/ (+ ?a ?b) ?c)" => "(+ (/ ?a ?c) (/ ?b ?c))" if cond_legal_both(Op::Div, "?a", "?c", Op::Div, "?b", "?c")),
        egg::rewrite!("dist-div-sub"; "(/ (- ?a ?b) ?c)" => "(- (/ ?a ?c) (/ ?b ?c))" if cond_legal_both(Op::Div, "?a", "?c", Op::Div, "?b", "?c")),
    ];

    if has_unit_in_ctx {
        rules.push(egg::rewrite!("id-mul-1"; "(* ?a 1)" => "?a"));
        rules.push(egg::rewrite!("id-div-1"; "(/ ?a 1)" => "?a"));
    }
    rules
}

/// Output from running bounded equality saturation on a sub-DAG slice.
#[derive(Clone, Debug)]
pub struct EgraphOutcome {
    /// Verified candidate if rewrite reduced ops or peak pressure cleanly.
    pub candidate: Option<CandidateDag>,
    /// Verified algebraic `HypergraphBridge` operations discovered during saturation.
    pub bridges: Vec<HypergraphBridge>,
}

const MAX_SUB_OPS: usize = 80;

/// Runs bounded (`<= 2,000` nodes, `<= 5` iters, `<= 40 ms`) value-guarded `egg` saturation on a
/// connected suffix sub-DAG covering `target_subset` (up to `max_sub_ops = 80` ops).
#[must_use]
pub fn rewrite_subdag_egraph(
    puzzle: &Puzzle,
    dag: &ValueDag,
    target_subset: &[u64],
    allow_if_multi_instance: bool,
) -> EgraphOutcome {
    rewrite_subdag_egraph_with(puzzle, dag, target_subset, allow_if_multi_instance, false)
}

/// Runs bounded value-guarded `egg` saturation, optionally permitting `+1` op uphill proposals.
#[must_use]
pub fn rewrite_subdag_egraph_with(
    puzzle: &Puzzle,
    dag: &ValueDag,
    target_subset: &[u64],
    allow_if_multi_instance: bool,
    allow_uphill: bool,
) -> EgraphOutcome {
    if dag.op_count() == 0 || (dag.multi_instance && !allow_if_multi_instance) {
        return EgraphOutcome {
            candidate: None,
            bridges: Vec::new(),
        };
    }

    let analysis = DagAnalysis::analyze(puzzle, dag);
    let cuts = if target_subset.is_empty() {
        analysis.req_targets.clone()
    } else {
        target_subset.to_vec()
    };

    let (mut keep_mask, mut cut_ops, mut missing_targets) =
        analysis.exclusive_cone_keep(dag, &cuts);
    if missing_targets.is_empty() || cut_ops == 0 {
        return EgraphOutcome {
            candidate: None,
            bridges: Vec::new(),
        };
    }

    // Enforce topological suffix cutoff at <= 80 op nodes so e-graph stays bounded cleanly.
    if cut_ops > MAX_SUB_OPS {
        let mut cut_op_indices: Vec<usize> = (0..dag.nodes.len())
            .filter(|&i| !keep_mask[i] && !analysis.is_root[i])
            .collect();
        let drop_prefix = cut_op_indices.len().saturating_sub(MAX_SUB_OPS);
        for &idx in &cut_op_indices[..drop_prefix] {
            keep_mask[idx] = true;
        }
        cut_op_indices.drain(..drop_prefix);
        cut_ops = cut_op_indices.len();

        let kept_vals: HashSet<u64, U64BuildHasher> = dag
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| keep_mask[i].then_some(n.val))
            .collect();
        missing_targets.retain(|t| !kept_vals.contains(t));
    }

    if missing_targets.is_empty() || cut_ops == 0 {
        return EgraphOutcome {
            candidate: None,
            bridges: Vec::new(),
        };
    }

    let (ctx_vals, _, _) = analysis.extract_context(puzzle, dag, &keep_mask);
    let ctx_set: HashSet<u64, U64BuildHasher> = ctx_vals.iter().copied().collect();
    let has_unit = ctx_set.contains(&1);
    let known_ctx = Arc::new(ctx_set.clone());

    let mut egraph = EGraph::new(LegalValAnalysis::with_ctx(
        puzzle.value_limit,
        Arc::clone(&known_ctx),
    ));
    let mut node_to_eid: Vec<Option<Id>> = vec![None; dag.nodes.len()];
    let mut orig_edges: HashSet<(u8, u64, u64, u64)> = HashSet::with_capacity(dag.nodes.len());

    let insert_canon_orig =
        |orig: &mut HashSet<(u8, u64, u64, u64)>, op: Op, l: u64, r: u64, v: u64| {
            let (cl, cr) = if op.is_commutative() && l > r {
                (r, l)
            } else {
                (l, r)
            };
            orig.insert((op_code(op), cl, cr, v));
        };

    for (idx, node) in dag.nodes.iter().enumerate() {
        if keep_mask[idx] {
            let needs_boundary = matches!(node.kind, NodeKind::Root { .. })
                || analysis.consumers[idx].iter().any(|&c| !keep_mask[c]);
            if needs_boundary {
                node_to_eid[idx] = Some(egraph.add(SlpLang::Num(node.val)));
            }
            if let NodeKind::Op { op, left, right } = node.kind {
                insert_canon_orig(
                    &mut orig_edges,
                    op,
                    dag.nodes[left.index()].val,
                    dag.nodes[right.index()].val,
                    node.val,
                );
            }
            continue;
        }

        if let NodeKind::Op { op, left, right } = node.kind {
            insert_canon_orig(
                &mut orig_edges,
                op,
                dag.nodes[left.index()].val,
                dag.nodes[right.index()].val,
                node.val,
            );
            let Some(lid) = node_to_eid[left.index()] else {
                return EgraphOutcome {
                    candidate: None,
                    bridges: Vec::new(),
                };
            };
            let Some(rid) = node_to_eid[right.index()] else {
                return EgraphOutcome {
                    candidate: None,
                    bridges: Vec::new(),
                };
            };
            let enode = match op {
                Op::Add => SlpLang::Add([lid, rid]),
                Op::Sub => SlpLang::Sub([lid, rid]),
                Op::Mul => SlpLang::Mul([lid, rid]),
                Op::Div => SlpLang::Div([lid, rid]),
            };
            node_to_eid[idx] = Some(egraph.add(enode));
        }
    }

    let mut target_eids: Vec<(u64, Id)> = Vec::with_capacity(missing_targets.len());
    for &t in &missing_targets {
        if let Some(&orig_idx) = analysis.target_node_by_val.get(&t)
            && let Some(eid) = node_to_eid[orig_idx]
        {
            target_eids.push((t, eid));
        }
    }
    if target_eids.is_empty() {
        return EgraphOutcome {
            candidate: None,
            bridges: Vec::new(),
        };
    }

    egraph.rebuild();
    let rules = build_guarded_rules(has_unit);
    let mut runner: Runner<SlpLang, LegalValAnalysis, ()> =
        Runner::new(LegalValAnalysis::with_ctx(puzzle.value_limit, known_ctx))
            .with_egraph(egraph)
            .with_node_limit(2_000)
            .with_iter_limit(5)
            .with_time_limit(Duration::from_millis(40));
    runner.roots.extend(target_eids.iter().map(|&(_, eid)| eid));
    let runner = runner.run(&rules);

    let mut extract_egraph = runner.egraph;
    let bridges = collect_legal_bridges(&extract_egraph, &orig_edges, puzzle.value_limit);

    let mut steps = Vec::new();
    let mut built_vals: HashSet<u64, U64BuildHasher> = ctx_set;
    let mut last_synced_vals = built_vals.clone();
    let mut ok = true;
    let mut next_idx = 0usize;
    while next_idx < target_eids.len() {
        let start_len = built_vals.len();
        {
            let extractor = Extractor::new(
                &extract_egraph,
                LegalValCost {
                    context_vals: &last_synced_vals,
                    value_limit: puzzle.value_limit,
                    egraph: &extract_egraph,
                },
            );
            while next_idx < target_eids.len() {
                let (t_val, eid) = target_eids[next_idx];
                next_idx += 1;
                if built_vals.contains(&t_val) {
                    continue;
                }
                let canon_eid = extract_egraph.find(eid);
                let (cost, expr) = extractor.find_best(canon_eid);
                if cost >= INF_COST {
                    ok = false;
                    break;
                }
                if let Some(root_eval) =
                    emit_recexpr_steps(&expr, puzzle.value_limit, &mut built_vals, &mut steps)
                    && root_eval == t_val
                {
                    if built_vals.len() > start_len && next_idx < target_eids.len() {
                        break;
                    }
                    continue;
                }
                ok = false;
                break;
            }
        }
        if !ok {
            break;
        }
        if built_vals.len() > last_synced_vals.len() && next_idx < target_eids.len() {
            let mut unioned = false;
            for &bv in &built_vals {
                if !last_synced_vals.contains(&bv)
                    && let Some(&existing_id) = extract_egraph.analysis.val_to_id.get(&bv)
                {
                    let cur = extract_egraph.find(existing_id);
                    let num_node = SlpLang::Num(bv);
                    if !extract_egraph[cur].nodes.contains(&num_node) {
                        let nid = extract_egraph.add(num_node);
                        extract_egraph.union(cur, nid);
                        unioned = true;
                    }
                }
            }
            if unioned {
                extract_egraph.rebuild();
            }
            last_synced_vals.clone_from(&built_vals);
        }
    }

    let max_steps_allowed = cut_ops + usize::from(allow_uphill);
    if !ok || steps.len() > max_steps_allowed {
        return EgraphOutcome {
            candidate: None,
            bridges,
        };
    }

    let max_total_ops = dag.op_count() + usize::from(allow_uphill);
    let candidate = analysis
        .splice_steps(puzzle, dag, &keep_mask, &steps)
        .and_then(|new_dag| finalize_candidate(puzzle, new_dag, "lns_egraph", 0.0))
        .filter(|cand| cand.program.len() <= max_total_ops);

    EgraphOutcome { candidate, bridges }
}

/// Evaluates an extracted `RecExpr` with `checked_apply` on every step, verifying legality bottom-up.
fn emit_recexpr_steps(
    expr: &RecExpr<SlpLang>,
    value_limit: u64,
    built_vals: &mut HashSet<u64, U64BuildHasher>,
    steps: &mut Vec<PathStep>,
) -> Option<u64> {
    let nodes = expr.as_ref();
    let mut vals: Vec<u64> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let v = match *node {
            SlpLang::Num(val) => {
                if !built_vals.contains(&val) {
                    return None;
                }
                val
            }
            SlpLang::Add([a, b])
            | SlpLang::Sub([a, b])
            | SlpLang::Mul([a, b])
            | SlpLang::Div([a, b]) => {
                let op = match node {
                    SlpLang::Add(_) => Op::Add,
                    SlpLang::Sub(_) => Op::Sub,
                    SlpLang::Mul(_) => Op::Mul,
                    SlpLang::Div(_) => Op::Div,
                    SlpLang::Num(_) => unreachable!(),
                };
                let la = vals[usize::from(a)];
                let rb = vals[usize::from(b)];
                let out = checked_apply(op, la, rb, value_limit)?;
                if built_vals.insert(out) {
                    steps.push(PathStep {
                        op,
                        left: la,
                        right: rb,
                        out,
                    });
                }
                out
            }
        };
        vals.push(v);
    }
    vals.last().copied()
}

fn collect_legal_bridges(
    egraph: &EGraph<SlpLang, LegalValAnalysis>,
    orig_edges: &HashSet<(u8, u64, u64, u64)>,
    value_limit: u64,
) -> Vec<HypergraphBridge> {
    const MAX_BRIDGES: usize = 128;
    let mut bridges = Vec::new();
    let mut seen: HashSet<(u8, u64, u64, u64)> = HashSet::with_capacity(256);

    for class in egraph.classes() {
        let Some(expected_out) = class.data else {
            continue;
        };
        for node in &class.nodes {
            let (op, a, b) = match *node {
                SlpLang::Num(_) => continue,
                SlpLang::Add([a, b]) => (Op::Add, a, b),
                SlpLang::Sub([a, b]) => (Op::Sub, a, b),
                SlpLang::Mul([a, b]) => (Op::Mul, a, b),
                SlpLang::Div([a, b]) => (Op::Div, a, b),
            };
            let (Some(va), Some(vb)) = (egraph[a].data, egraph[b].data) else {
                continue;
            };
            if va == expected_out || vb == expected_out {
                continue;
            }
            if checked_apply(op, va, vb, value_limit) != Some(expected_out) {
                continue;
            }
            let (ca, cb) = if op.is_commutative() && va > vb {
                (vb, va)
            } else {
                (va, vb)
            };
            let key = (op_code(op), ca, cb, expected_out);
            if orig_edges.contains(&key) || !seen.insert(key) {
                continue;
            }
            bridges.push(HypergraphBridge {
                op,
                left_val: ca,
                right_val: cb,
                result_val: expected_out,
                provenance: "lns_egraph".to_owned(),
            });
            if bridges.len() >= MAX_BRIDGES {
                return bridges;
            }
        }
    }
    bridges
}

const fn op_code(op: Op) -> u8 {
    match op {
        Op::Add => 0,
        Op::Sub => 1,
        Op::Mul => 2,
        Op::Div => 3,
    }
}

/// Validates a standalone arithmetic expression string against `SLPebble` legality via `LegalValAnalysis`.
///
/// Exposed primarily for verifying negative/non-exact/overflow rewrite rejection.
#[must_use]
pub fn saturate_and_extract_expr(
    expr_str: &str,
    context_vals: &[u64],
    value_limit: u64,
) -> Option<(u64, String)> {
    let expr: RecExpr<SlpLang> = expr_str.parse().ok()?;
    let ctx_set: HashSet<u64, U64BuildHasher> = context_vals.iter().copied().collect();
    let known_ctx = Arc::new(ctx_set.clone());
    let mut egraph = EGraph::new(LegalValAnalysis::with_ctx(
        value_limit,
        Arc::clone(&known_ctx),
    ));
    let init_root = egraph.add_expr(&expr);
    egraph.rebuild();
    let target_val = egraph[init_root].data?;

    let rules = build_guarded_rules(ctx_set.contains(&1));
    let mut runner: Runner<SlpLang, LegalValAnalysis, ()> =
        Runner::new(LegalValAnalysis::with_ctx(value_limit, known_ctx))
            .with_egraph(egraph)
            .with_node_limit(2_000)
            .with_iter_limit(5)
            .with_time_limit(Duration::from_millis(40));
    runner.roots.push(init_root);
    let runner = runner.run(&rules);
    let root = runner.roots[0];
    let _ = runner.egraph[root].data?;
    let extractor = Extractor::new(
        &runner.egraph,
        LegalValCost {
            context_vals: &runner.egraph.analysis.known_ctx,
            value_limit,
            egraph: &runner.egraph,
        },
    );
    let (cost, best) = extractor.find_best(root);
    if cost >= INF_COST {
        return None;
    }
    let mut built = ctx_set;
    let mut steps = Vec::new();
    let eval = emit_recexpr_steps(&best, value_limit, &mut built, &mut steps)?;
    if eval != target_val {
        return None;
    }
    Some((cost, best.to_string()))
}
