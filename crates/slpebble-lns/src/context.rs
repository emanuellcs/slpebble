//! Non-descendant DAG context extraction, MITM sub-pool repair, and pebbling finalization.

use hashbrown::{HashMap, HashSet};
use slpebble_core::{
    CandidateDag, MAX_INSTRUCTIONS, NodeId, NodeKind, Op, Puzzle, ValueDag, checked_apply,
    verify_dag, verify_program,
};
use slpebble_mitm_cpu::{
    FrontierScratch, MitmConfig, PathStep, TargetScratch, U64BuildHasher, ValLoc, b1_single,
    build_frontiers, search_target,
};
use slpebble_pebble::{DEFAULT_MAX_SPLITS, canonicalize_pebble_safe, rematerialize_bottleneck};
use smallvec::SmallVec;

/// Upper bound on pool entries passed to `build_frontiers` to keep `F1/F2` fast inside LNS.
pub const MAX_MITM_POOL: usize = 36;

/// Thread-local scratch workspace shared across LNS operators without heap reallocation.
#[derive(Default)]
pub struct LnsWorkspace {
    /// Reusable `F0/F1/F2` forward frontier buffers.
    pub scratch: FrontierScratch,
    /// Reusable factorization and `B1` backward search buffers.
    pub tscratch: TargetScratch,
}

/// Runs `canonicalize_pebble_safe` with Tier 2B bottleneck escalation and verifies all competition bounds.
#[must_use]
pub fn finalize_candidate(
    puzzle: &Puzzle,
    mut dag: ValueDag,
    provenance: &str,
    discovery_cost_sec: f64,
) -> Option<CandidateDag> {
    verify_dag(puzzle, &dag).ok()?;

    let mut pebble_res = canonicalize_pebble_safe(puzzle, &mut dag).ok()?;
    if !pebble_res.is_feasible() {
        let (split_dag, res) =
            rematerialize_bottleneck(puzzle, &dag, None, DEFAULT_MAX_SPLITS).ok()?;
        dag = split_dag;
        pebble_res = res;
    }

    let (program, peak_regs) = pebble_res.into_program()?;
    if program.len() > MAX_INSTRUCTIONS {
        return None;
    }
    verify_program(puzzle, &program).ok()?;

    Some(CandidateDag {
        dag,
        program,
        peak_regs,
        provenance: provenance.to_owned(),
        discovery_cost_sec,
    })
}

/// Context values, per-value consumer degree inside context, and node index lookup.
pub type ExtractedContext = (
    Vec<u64>,
    HashMap<u64, usize, U64BuildHasher>,
    HashMap<u64, NodeId, U64BuildHasher>,
);

/// Precomputed incidence structure over a `ValueDag` for non-descendant cut extraction.
#[derive(Clone, Debug)]
pub struct DagAnalysis {
    /// Node count.
    pub n: usize,
    /// Distinct consumer node indices per node (`out_deg[i] == consumers[i].len()`).
    pub consumers: Vec<Vec<usize>>,
    /// Distinct consumer count per node.
    pub out_deg: Vec<usize>,
    /// True for `NodeKind::Root` nodes.
    pub is_root: Vec<bool>,
    /// Distinct `puzzle.required_targets()`.
    pub req_targets: Vec<u64>,
    /// Chosen representative node index for each required target value.
    pub target_node_by_val: HashMap<u64, usize, U64BuildHasher>,
    /// Ancestor op count (`Op` nodes only) per node index.
    pub anc_ops: Vec<usize>,
    /// Packed `op_words`-per-node ancestor op bitsets.
    pub op_bits: Vec<u64>,
    /// Number of `u64` words per node row in `op_bits`.
    pub op_words: usize,
}

impl DagAnalysis {
    /// Analyzes parent/consumer incidence and target cones of `dag`.
    #[must_use]
    pub fn analyze(puzzle: &Puzzle, dag: &ValueDag) -> Self {
        let n = dag.nodes.len();
        let mut consumers = vec![Vec::new(); n];
        let mut is_root = vec![false; n];
        for (idx, node) in dag.nodes.iter().enumerate() {
            match node.kind {
                NodeKind::Root { .. } => is_root[idx] = true,
                NodeKind::Op { left, right, .. } => {
                    let l = left.index();
                    let r = right.index();
                    consumers[l].push(idx);
                    if r != l {
                        consumers[r].push(idx);
                    }
                }
            }
        }
        let out_deg: Vec<usize> = consumers.iter().map(Vec::len).collect();
        let req_targets = puzzle.required_targets();

        let words = n.div_ceil(64).max(1);
        let mut op_bits = vec![0u64; n * words];
        let mut anc_ops = vec![0usize; n];
        for (i, node) in dag.nodes.iter().enumerate() {
            let base = i * words;
            if let NodeKind::Op { left, right, .. } = node.kind {
                op_bits[base + (i >> 6)] |= 1u64 << (i & 63);
                let lb = left.index() * words;
                let rb = right.index() * words;
                for w in 0..words {
                    op_bits[base + w] |= op_bits[lb + w] | op_bits[rb + w];
                }
            }
            anc_ops[i] = op_bits[base..base + words]
                .iter()
                .map(|w| w.count_ones() as usize)
                .sum();
        }

        let req_set: HashSet<u64, U64BuildHasher> = req_targets.iter().copied().collect();
        let mut target_node_by_val: HashMap<u64, usize, U64BuildHasher> =
            HashMap::with_capacity_and_hasher(req_targets.len(), U64BuildHasher::default());
        for (i, node) in dag.nodes.iter().enumerate() {
            if req_set.contains(&node.val) {
                target_node_by_val
                    .entry(node.val)
                    .and_modify(|prev| {
                        if anc_ops[i] < anc_ops[*prev] {
                            *prev = i;
                        }
                    })
                    .or_insert(i);
            }
        }

        Self {
            n,
            consumers,
            out_deg,
            is_root,
            req_targets,
            target_node_by_val,
            anc_ops,
            op_bits,
            op_words: words,
        }
    }

    /// Computes boolean mask over `0..self.n` for `seeds U Desc(seeds)`.
    #[must_use]
    pub fn descendants(&self, seeds: &[usize]) -> Vec<bool> {
        let mut desc = vec![false; self.n];
        let mut stack = Vec::new();
        for &s in seeds {
            if s < self.n && !self.is_root[s] && !desc[s] {
                desc[s] = true;
                stack.push(s);
            }
        }
        while let Some(u) = stack.pop() {
            for &c in &self.consumers[u] {
                if !desc[c] {
                    desc[c] = true;
                    stack.push(c);
                }
            }
        }
        desc
    }

    /// Computes the non-descendant context mask `keep = I(K) = V \ K` preserving all required
    /// targets outside `cut_targets`, returning `(keep_mask, cut_op_count, missing_targets)`.
    #[must_use]
    pub fn exclusive_cone_keep(
        &self,
        dag: &ValueDag,
        cut_targets: &[u64],
    ) -> (Vec<bool>, usize, Vec<u64>) {
        let cut_set: HashSet<u64, U64BuildHasher> = cut_targets.iter().copied().collect();
        let mut keep = vec![false; self.n];
        let mut stack = Vec::new();

        for (i, &is_r) in self.is_root.iter().enumerate() {
            if is_r {
                keep[i] = true;
            }
        }

        for (&t, &node_idx) in &self.target_node_by_val {
            if !cut_set.contains(&t) && !keep[node_idx] {
                keep[node_idx] = true;
                stack.push(node_idx);
            }
        }

        while let Some(u) = stack.pop() {
            if let NodeKind::Op { left, right, .. } = dag.nodes[u].kind {
                for dep in [left.index(), right.index()] {
                    if !keep[dep] {
                        keep[dep] = true;
                        stack.push(dep);
                    }
                }
            }
        }

        let mut kept_vals: HashSet<u64, U64BuildHasher> =
            HashSet::with_capacity_and_hasher(self.n, U64BuildHasher::default());
        let mut cut_ops = 0usize;
        for (idx, node) in dag.nodes.iter().enumerate() {
            if keep[idx] {
                kept_vals.insert(node.val);
            } else if !self.is_root[idx] {
                cut_ops += 1;
            }
        }

        let mut missing = Vec::new();
        for &t in &self.req_targets {
            if !kept_vals.contains(&t) {
                missing.push(t);
            }
        }

        (keep, cut_ops, missing)
    }

    /// Collects sorted distinct context values (including unused `puzzle.starting_values` roots),
    /// `val -> out_deg`, and `val -> NodeId` over `keep_mask`.
    #[must_use]
    pub fn extract_context(
        &self,
        puzzle: &Puzzle,
        dag: &ValueDag,
        keep_mask: &[bool],
    ) -> ExtractedContext {
        let mut out_deg_by_val = HashMap::with_capacity_and_hasher(
            self.n + puzzle.starting_values.len(),
            U64BuildHasher::default(),
        );
        let mut val_map = HashMap::with_capacity_and_hasher(self.n, U64BuildHasher::default());
        let mut ctx_vals = Vec::with_capacity(self.n + puzzle.starting_values.len());

        for (idx, node) in dag.nodes.iter().enumerate() {
            if !keep_mask[idx] {
                continue;
            }
            out_deg_by_val
                .entry(node.val)
                .and_modify(|prev: &mut usize| *prev = (*prev).max(self.out_deg[idx]))
                .or_insert(self.out_deg[idx]);
            if !val_map.contains_key(&node.val) {
                val_map.insert(node.val, NodeId(idx as u32));
                ctx_vals.push(node.val);
            }
        }
        for &val in &puzzle.starting_values {
            if val > 0 && val <= puzzle.value_limit && !out_deg_by_val.contains_key(&val) {
                out_deg_by_val.insert(val, 0);
                ctx_vals.push(val);
            }
        }
        ctx_vals.sort_unstable();
        (ctx_vals, out_deg_by_val, val_map)
    }

    /// Builds a valid topological `ValueDag` retaining `keep_mask` nodes verbatim (preserving any
    /// kept `multi_instance` splits) plus any `starting_values` roots needed by `extra_steps`.
    #[must_use]
    pub fn splice_steps(
        &self,
        puzzle: &Puzzle,
        orig_dag: &ValueDag,
        keep_mask: &[bool],
        extra_steps: &[PathStep],
    ) -> Option<ValueDag> {
        let mut out = ValueDag::new();
        let mut old_to_new: Vec<Option<NodeId>> = vec![None; self.n];
        let mut val_to_id: HashMap<u64, NodeId, U64BuildHasher> = HashMap::with_capacity_and_hasher(
            self.n + puzzle.starting_values.len() + extra_steps.len(),
            U64BuildHasher::default(),
        );

        for (reg_idx, &val) in puzzle.starting_values.iter().enumerate() {
            if !val_to_id.contains_key(&val)
                && let Ok(reg) = slpebble_core::Reg::new(reg_idx as u8)
            {
                let id = out.push_root(val, reg);
                val_to_id.insert(val, id);
            }
        }

        for (idx, node) in orig_dag.nodes.iter().enumerate() {
            if !keep_mask[idx] && !matches!(node.kind, NodeKind::Root { .. }) {
                continue;
            }
            let new_id = match node.kind {
                NodeKind::Root { reg } => {
                    if let Some(&existing) = val_to_id.get(&node.val) {
                        existing
                    } else {
                        out.push_root(node.val, reg)
                    }
                }
                NodeKind::Op { op, left, right } => {
                    let nl = old_to_new[left.index()]?;
                    let nr = old_to_new[right.index()]?;
                    out.push_op(node.val, op, nl, nr)
                }
            };
            old_to_new[idx] = Some(new_id);
            val_to_id.entry(node.val).or_insert(new_id);
        }

        for step in extra_steps {
            if let Some(&existing) = val_to_id.get(&step.out) {
                let _ = existing;
                continue;
            }
            let lid = *val_to_id.get(&step.left)?;
            let rid = *val_to_id.get(&step.right)?;
            let eval = checked_apply(step.op, step.left, step.right, puzzle.value_limit)?;
            if eval != step.out {
                return None;
            }
            let id = out.push_op(step.out, step.op, lid, rid);
            val_to_id.insert(step.out, id);
        }

        for &req in &self.req_targets {
            if !val_to_id.contains_key(&req) {
                return None;
            }
        }
        out.recompute_hashes();
        Some(out)
    }
}

fn push_subpool_val(
    v: u64,
    subpool: &mut Vec<u64>,
    ctx_set: &HashSet<u64, U64BuildHasher>,
    chosen: &mut HashSet<u64, U64BuildHasher>,
) {
    if subpool.len() < MAX_MITM_POOL && ctx_set.contains(&v) && chosen.insert(v) {
        subpool.push(v);
    }
}

/// Selects a compact, scale-diverse sub-pool (`<= 36` entries) from `ctx_vals`.
#[must_use]
pub fn select_subpool(
    puzzle: &Puzzle,
    ctx_vals: &[u64],
    out_deg_by_val: &HashMap<u64, usize, U64BuildHasher>,
    goal_targets: &[u64],
) -> Vec<u64> {
    let mut subpool = Vec::with_capacity(MAX_MITM_POOL);
    let mut chosen: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(MAX_MITM_POOL * 2, U64BuildHasher::default());
    let ctx_set: HashSet<u64, U64BuildHasher> = ctx_vals.iter().copied().collect();

    if ctx_set.contains(&1) {
        push_subpool_val(1, &mut subpool, &ctx_set, &mut chosen);
    }

    // High-out-degree structural hubs inside non-descendant context.
    let mut ranked: Vec<(usize, u64)> = ctx_vals
        .iter()
        .map(|&v| (out_deg_by_val.get(&v).copied().unwrap_or(0), v))
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for &(deg, v) in ranked.iter().take(12) {
        if deg >= 2 {
            push_subpool_val(v, &mut subpool, &ctx_set, &mut chosen);
        }
    }

    // Divisors and closest integer square-root scale anchors for the first 4 goal targets.
    for &goal in goal_targets.iter().take(4) {
        let root_g = goal.isqrt();
        let mut div_cands: Vec<(bool, u64, u64)> = ctx_vals
            .iter()
            .copied()
            .filter(|&a| a >= 2 && a <= goal)
            .map(|a| (goal.is_multiple_of(a), a.abs_diff(root_g), a))
            .collect();
        div_cands.sort_by(|x, y| {
            y.0.cmp(&x.0)
                .then_with(|| x.1.cmp(&y.1))
                .then_with(|| x.2.cmp(&y.2))
        });
        for &(_, _, a) in div_cands.iter().take(6) {
            push_subpool_val(a, &mut subpool, &ctx_set, &mut chosen);
        }
    }

    // Distinct log-scale coverage from low bit-lengths upward.
    let mut covered_buckets = [false; 65];
    for &v in &subpool {
        let b = (64 - v.leading_zeros()).min(64) as usize;
        covered_buckets[b] = true;
    }
    for &v in ctx_vals {
        if subpool.len() >= MAX_MITM_POOL {
            break;
        }
        let b = (64 - v.leading_zeros()).min(64) as usize;
        if !covered_buckets[b] {
            covered_buckets[b] = true;
            push_subpool_val(v, &mut subpool, &ctx_set, &mut chosen);
        }
    }

    for &s in &puzzle.starting_values {
        if subpool.len() >= MAX_MITM_POOL {
            break;
        }
        push_subpool_val(s, &mut subpool, &ctx_set, &mut chosen);
    }
    for &(_, v) in &ranked {
        if subpool.len() >= MAX_MITM_POOL {
            break;
        }
        push_subpool_val(v, &mut subpool, &ctx_set, &mut chosen);
    }

    subpool
}

/// Selects a compact, scale-diverse sub-pool (`<= 36` entries) from `ctx_vals` and populates `ws.scratch`.
pub fn build_subpool_frontiers(
    puzzle: &Puzzle,
    ctx_vals: &[u64],
    out_deg_by_val: &HashMap<u64, usize, U64BuildHasher>,
    goal_targets: &[u64],
    ws: &mut LnsWorkspace,
) {
    let subpool = select_subpool(puzzle, ctx_vals, out_deg_by_val, goal_targets);
    build_frontiers(&subpool, puzzle.value_limit, &mut ws.scratch);
}

/// Ensures `ws.scratch.sorted_pool` contains only values present in `ctx_set`, rebuilding from
/// `fallback_subpool` when a prior sibling search refreshed `ws.scratch` with disjoint intermediates.
pub fn ensure_scratch_subset(
    puzzle: &Puzzle,
    ctx_set: &HashSet<u64, U64BuildHasher>,
    fallback_subpool: &[u64],
    ws: &mut LnsWorkspace,
) {
    if !ws.scratch.sorted_pool.iter().all(|v| ctx_set.contains(v)) {
        build_frontiers(fallback_subpool, puzzle.value_limit, &mut ws.scratch);
    }
}

/// Reconstructs the depth `1..=2` derivation of `val` from `FrontierScratch`.
pub fn materialize_from_scratch(
    scratch: &FrontierScratch,
    val: u64,
    out: &mut Vec<PathStep>,
) -> bool {
    match scratch.lookup(val) {
        Some(ValLoc::Pool(_)) => true,
        Some(ValLoc::F1(idx)) => {
            let e = scratch.f1[idx as usize];
            out.push(PathStep {
                op: e.op,
                left: e.left_val,
                right: e.right_val,
                out: e.val,
            });
            true
        }
        Some(ValLoc::F2(idx)) => {
            let e2 = scratch.f2[idx as usize];
            let e1 = scratch.f1[e2.parent_f1_idx as usize];
            out.push(PathStep {
                op: e1.op,
                left: e1.left_val,
                right: e1.right_val,
                out: e1.val,
            });
            let (left, right) = if e2.self_op {
                (e1.val, e1.val)
            } else if e2.parent_is_left {
                (e1.val, e2.other_val)
            } else {
                (e2.other_val, e1.val)
            };
            out.push(PathStep {
                op: e2.op,
                left,
                right,
                out: e2.val,
            });
            true
        }
        None => false,
    }
}

/// Finds an exact 1-step legal synthesis of `goal` using any two values present in `ctx_map`.
#[must_use]
pub fn find_one_step_in_context(
    ctx_map: &HashSet<u64, U64BuildHasher>,
    ctx_vals: &[u64],
    goal: u64,
    value_limit: u64,
) -> Option<PathStep> {
    if goal == 0 || goal > value_limit {
        return None;
    }
    if goal == 1
        && let Some(&first) = ctx_vals.first()
        && checked_apply(Op::Div, first, first, value_limit) == Some(1)
    {
        return Some(PathStep {
            op: Op::Div,
            left: first,
            right: first,
            out: 1,
        });
    }
    for &a in ctx_vals {
        for (u, op, u_is_left) in b1_single(goal, a, value_limit) {
            if ctx_map.contains(&u) {
                let (left, right) = if u_is_left { (u, a) } else { (a, u) };
                if checked_apply(op, left, right, value_limit) == Some(goal) {
                    return Some(PathStep {
                        op,
                        left,
                        right,
                        out: goal,
                    });
                }
            }
        }
    }
    None
}

/// Synthesizes `goal` using full `ctx_vals` + `ws.scratch` within `max_steps`, appending chosen steps.
pub fn synthesize_into_context(
    puzzle: &Puzzle,
    ctx_set: &mut HashSet<u64, U64BuildHasher>,
    ctx_vals: &mut Vec<u64>,
    goal: u64,
    ws: &mut LnsWorkspace,
    max_steps: usize,
) -> Option<Vec<PathStep>> {
    let steps = synthesize_readonly(puzzle, ctx_set, ctx_vals, goal, ws, max_steps, 1)?;
    let mut emitted = Vec::with_capacity(steps.len());
    for step in steps {
        if ctx_set.insert(step.out) {
            ctx_vals.push(step.out);
            emitted.push(step);
        }
    }
    Some(emitted)
}

fn synthesize_readonly(
    puzzle: &Puzzle,
    ctx_set: &HashSet<u64, U64BuildHasher>,
    ctx_vals: &[u64],
    goal: u64,
    ws: &mut LnsWorkspace,
    max_steps: usize,
    depth_left: u8,
) -> Option<Vec<PathStep>> {
    if ctx_set.contains(&goal) {
        return Some(Vec::new());
    }
    if max_steps == 0 || goal == 0 || goal > puzzle.value_limit {
        return None;
    }

    let limit = puzzle.value_limit;
    if let Some(step) = find_one_step_in_context(ctx_set, ctx_vals, goal, limit) {
        return Some(vec![step]);
    }
    if max_steps == 1 {
        return None;
    }

    let mut best_steps: Option<Vec<PathStep>> = None;
    let consider = |best_steps: &mut Option<Vec<PathStep>>, cand: Vec<PathStep>| {
        let len = cand.len();
        if len <= max_steps
            && len > 0
            && best_steps.as_ref().is_none_or(|b| len < b.len())
            && verify_step_chain(&cand, ctx_set, goal, limit)
        {
            *best_steps = Some(cand);
        }
    };

    // Depth-1/2 frontier lookup in sub-pool plus 1-step bridge across full `ctx_vals`.
    for &a in ctx_vals {
        for (u, op, u_is_left) in b1_single(goal, a, limit) {
            if let Some(loc) = ws.scratch.lookup(u) {
                let d = usize::from(loc.depth()) + 1;
                if d < best_steps.as_ref().map_or(max_steps + 1, Vec::len) {
                    let mut steps = Vec::with_capacity(d);
                    if materialize_from_scratch(&ws.scratch, u, &mut steps) {
                        steps.retain(|st| !ctx_set.contains(&st.out));
                        let (l, r) = if u_is_left { (u, a) } else { (a, u) };
                        steps.push(PathStep {
                            op,
                            left: l,
                            right: r,
                            out: goal,
                        });
                        consider(&mut best_steps, steps);
                    }
                }
            }
        }
    }

    // Fast MITM search over `P_sub` (skipping redundant full factorization inside recursion).
    let mitm_cfg = if depth_left > 0 {
        MitmConfig::fast_repair()
    } else {
        MitmConfig {
            enable_factorization: false,
            ..MitmConfig::fast_repair()
        }
    };
    if let Some(mitm) = search_target(&ws.scratch, goal, &mitm_cfg, &mut ws.tscratch)
        && mitm.steps.len() <= max_steps
    {
        consider(&mut best_steps, mitm.steps.into_vec());
    }

    // Affine decomposition using full `ctx_vals` (`goal = a * q +- r`) with bounded recursion.
    if depth_left > 0 && best_steps.as_ref().is_none_or(|b| b.len() > 3) {
        let root_g = goal.isqrt();
        let mut anchors: Vec<u64> = ctx_vals
            .iter()
            .copied()
            .filter(|&a| a >= 2 && a <= goal)
            .collect();
        anchors.sort_by_key(|&a| a.abs_diff(root_g));
        for &a in anchors.iter().take(10) {
            let q = goal / a;
            let r = goal % a;
            let q_budget = if r == 0 {
                max_steps.saturating_sub(1)
            } else {
                max_steps.saturating_sub(2)
            };
            if q >= 2
                && let Some(mut q_steps) =
                    synthesize_readonly(puzzle, ctx_set, ctx_vals, q, ws, q_budget, 0)
                && let Some(prod) = checked_apply(Op::Mul, a, q, limit)
            {
                q_steps.push(PathStep {
                    op: Op::Mul,
                    left: a,
                    right: q,
                    out: prod,
                });
                if r == 0 {
                    consider(&mut best_steps, q_steps);
                } else if let Some(r_steps) = synthesize_readonly(
                    puzzle,
                    ctx_set,
                    ctx_vals,
                    r,
                    ws,
                    max_steps.saturating_sub(q_steps.len() + 1),
                    0,
                ) {
                    q_steps.extend(r_steps);
                    q_steps.push(PathStep {
                        op: Op::Add,
                        left: prod,
                        right: r,
                        out: goal,
                    });
                    consider(&mut best_steps, q_steps);
                }
            }
            if r > 0 && a - r <= limit.saturating_sub(goal) {
                let q1 = q + 1;
                let comp = a - r;
                if let Some(mut q_steps) = synthesize_readonly(
                    puzzle,
                    ctx_set,
                    ctx_vals,
                    q1,
                    ws,
                    max_steps.saturating_sub(3),
                    0,
                ) && let Some(prod) = checked_apply(Op::Mul, a, q1, limit)
                    && let Some(c_steps) = synthesize_readonly(
                        puzzle,
                        ctx_set,
                        ctx_vals,
                        comp,
                        ws,
                        max_steps.saturating_sub(q_steps.len() + 2),
                        0,
                    )
                {
                    q_steps.push(PathStep {
                        op: Op::Mul,
                        left: a,
                        right: q1,
                        out: prod,
                    });
                    q_steps.extend(c_steps);
                    q_steps.push(PathStep {
                        op: Op::Sub,
                        left: prod,
                        right: comp,
                        out: goal,
                    });
                    consider(&mut best_steps, q_steps);
                }
            }
        }
    }

    best_steps
}

fn verify_step_chain(
    steps: &[PathStep],
    init: &HashSet<u64, U64BuildHasher>,
    goal: u64,
    limit: u64,
) -> bool {
    let mut added: SmallVec<[u64; 16]> = SmallVec::new();
    let has = |x: u64, added: &[u64]| init.contains(&x) || added.contains(&x);
    for &step in steps {
        if !has(step.left, &added) || !has(step.right, &added) {
            return false;
        }
        let Some(val) = checked_apply(step.op, step.left, step.right, limit) else {
            return false;
        };
        if val != step.out {
            return false;
        }
        if !has(val, &added) {
            added.push(val);
        }
    }
    has(goal, &added)
}
