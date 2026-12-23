//! Polynomial-time exact min-s-t-cut lineage cone crossover (`mc_split`) using Dinic's algorithm
//! and guaranteed-acyclic Kahn forward BFS reconstruction from `S_0`.

use std::collections::VecDeque;

use hashbrown::{HashMap, HashSet};
use slpebble_core::{CandidateDag, NodeKind, Op, Puzzle, ValueDag, checked_apply};
use slpebble_mitm_cpu::U64BuildHasher;

use crate::context::{DagAnalysis, finalize_candidate};

const INF_CAP: i64 = 1_000_000_000;

#[derive(Clone, Copy, Debug)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: i64,
    flow: i64,
}

/// Pure-Rust Dinic maximum flow / minimum s-t cut solver.
struct Dinic {
    n: usize,
    graph: Vec<Vec<FlowEdge>>,
    level: Vec<i32>,
    ptr: Vec<usize>,
}

impl Dinic {
    fn new(n: usize) -> Self {
        Self {
            n,
            graph: vec![Vec::new(); n],
            level: vec![-1; n],
            ptr: vec![0; n],
        }
    }

    fn add_edge(&mut self, from: usize, to: usize, cap: i64) {
        let rev_from = self.graph[to].len();
        let rev_to = self.graph[from].len();
        self.graph[from].push(FlowEdge {
            to,
            rev: rev_from,
            cap,
            flow: 0,
        });
        self.graph[to].push(FlowEdge {
            to: from,
            rev: rev_to,
            cap: 0,
            flow: 0,
        });
    }

    fn bfs(&mut self, source: usize, sink: usize) -> bool {
        self.level.fill(-1);
        self.level[source] = 0;
        let mut q = VecDeque::new();
        q.push_back(source);
        while let Some(v) = q.pop_front() {
            for e in &self.graph[v] {
                if e.cap - e.flow > 0 && self.level[e.to] == -1 {
                    self.level[e.to] = self.level[v] + 1;
                    q.push_back(e.to);
                }
            }
        }
        self.level[sink] != -1
    }

    fn dfs(&mut self, v: usize, sink: usize, pushed: i64) -> i64 {
        if pushed == 0 || v == sink {
            return pushed;
        }
        let len = self.graph[v].len();
        while self.ptr[v] < len {
            let id = self.ptr[v];
            let e = self.graph[v][id];
            if self.level[v] + 1 != self.level[e.to] || e.cap - e.flow == 0 {
                self.ptr[v] += 1;
                continue;
            }
            let tr = self.dfs(e.to, sink, pushed.min(e.cap - e.flow));
            if tr == 0 {
                self.ptr[v] += 1;
                continue;
            }
            self.graph[v][id].flow += tr;
            let rev = e.rev;
            self.graph[e.to][rev].flow -= tr;
            return tr;
        }
        0
    }

    fn max_flow(&mut self, source: usize, sink: usize) -> i64 {
        let mut total = 0i64;
        while self.bfs(source, sink) {
            self.ptr.fill(0);
            loop {
                let p = self.dfs(source, sink, INF_CAP);
                if p == 0 {
                    break;
                }
                total += p;
            }
        }
        total
    }

    fn min_cut(&self, source: usize) -> Vec<bool> {
        let mut vis = vec![false; self.n];
        let mut q = VecDeque::new();
        vis[source] = true;
        q.push_back(source);
        while let Some(v) = q.pop_front() {
            for e in &self.graph[v] {
                if e.cap - e.flow > 0 && !vis[e.to] {
                    vis[e.to] = true;
                    q.push_back(e.to);
                }
            }
        }
        vis
    }
}

#[derive(Clone, Copy, Debug)]
struct Recipe {
    op: Op,
    left: u64,
    right: u64,
    out: u64,
    from_a: bool,
}

struct ParentCones {
    cones: Vec<Vec<u64>>,
    recipes: HashMap<u64, Recipe, U64BuildHasher>,
    ops: HashSet<u64, U64BuildHasher>,
}

fn ancestor_value_cones(puzzle: &Puzzle, dag: &ValueDag, req_targets: &[u64]) -> ParentCones {
    let analysis = DagAnalysis::analyze(puzzle, dag);
    let mut cones = Vec::with_capacity(req_targets.len());
    let mut recipes: HashMap<u64, Recipe, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(dag.op_count() * 2, U64BuildHasher::default());
    let mut all_ops: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(dag.op_count() * 2, U64BuildHasher::default());

    for &tv in req_targets {
        let mut vals = Vec::new();
        let Some(&ti) = analysis.target_node_by_val.get(&tv) else {
            cones.push(vals);
            continue;
        };
        let base = ti * analysis.op_words;
        for (i, node) in dag.nodes.iter().enumerate() {
            if let NodeKind::Op { op, left, right } = node.kind
                && (analysis.op_bits[base + (i >> 6)] & (1u64 << (i & 63))) != 0
            {
                vals.push(node.val);
                all_ops.insert(node.val);
                recipes.entry(node.val).or_insert(Recipe {
                    op,
                    left: dag.nodes[left.index()].val,
                    right: dag.nodes[right.index()].val,
                    out: node.val,
                    from_a: true,
                });
            }
        }
        vals.sort_unstable();
        vals.dedup();
        cones.push(vals);
    }
    ParentCones {
        cones,
        recipes,
        ops: all_ops,
    }
}

fn reconstruct_kahn_dag(
    puzzle: &Puzzle,
    req_targets: &[u64],
    part_a: &[bool],
    pa: &ParentCones,
    pb: &ParentCones,
    prefer_a: bool,
) -> Option<ValueDag> {
    let mut edge_pool: Vec<Recipe> = Vec::new();
    let mut seen_recipe: HashSet<(u8, u64, u64, u64), U64BuildHasher> = HashSet::default();
    let op_code = |op: Op| match op {
        Op::Add => 0u8,
        Op::Sub => 1,
        Op::Mul => 2,
        Op::Div => 3,
    };

    let mut push_cone = |vals: &[u64], map: &HashMap<u64, Recipe, U64BuildHasher>, from_a: bool| {
        for &v in vals {
            if let Some(mut r) = map.get(&v).copied() {
                r.from_a = from_a;
                let key = (op_code(r.op), r.left, r.right, r.out);
                if seen_recipe.insert(key) {
                    edge_pool.push(r);
                }
            }
        }
    };

    for (ti, &in_a) in part_a.iter().enumerate() {
        if in_a {
            push_cone(&pa.cones[ti], &pa.recipes, true);
        } else {
            push_cone(&pb.cones[ti], &pb.recipes, false);
        }
    }
    edge_pool.sort_by_key(|r| {
        let pri = if prefer_a {
            u8::from(!r.from_a)
        } else {
            u8::from(r.from_a)
        };
        (pri, r.out)
    });

    let (mut dag, mut node_by_val) = ValueDag::with_roots(puzzle);
    let mut by_operand: HashMap<u64, Vec<usize>, U64BuildHasher> = HashMap::default();
    for (ei, r) in edge_pool.iter().enumerate() {
        by_operand.entry(r.left).or_default().push(ei);
        if r.right != r.left {
            by_operand.entry(r.right).or_default().push(ei);
        }
    }

    let mut pending_in = vec![0u8; edge_pool.len()];
    let mut ready_q: VecDeque<usize> = VecDeque::new();
    for (ei, r) in edge_pool.iter().enumerate() {
        let mut need = 0u8;
        if !node_by_val.contains_key(&r.left) {
            need += 1;
        }
        if r.right != r.left && !node_by_val.contains_key(&r.right) {
            need += 1;
        }
        pending_in[ei] = need;
        if need == 0 {
            ready_q.push_back(ei);
        }
    }

    // Order ready queue by parent preference deterministically (a-first or b-first).
    let mut ready_vec: Vec<usize> = ready_q.into_iter().collect();
    ready_vec.sort_unstable();
    ready_q = ready_vec.into_iter().collect();

    while let Some(ei) = ready_q.pop_front() {
        let r = edge_pool[ei];
        if node_by_val.contains_key(&r.out) {
            continue;
        }
        if checked_apply(r.op, r.left, r.right, puzzle.value_limit) != Some(r.out) {
            continue;
        }
        let (Some(&li), Some(&ri)) = (node_by_val.get(&r.left), node_by_val.get(&r.right)) else {
            continue;
        };
        let nid = dag.push_op(r.out, r.op, li, ri);
        node_by_val.insert(r.out, nid);
        if let Some(consumers) = by_operand.get(&r.out) {
            for &cei in consumers {
                if pending_in[cei] > 0 {
                    pending_in[cei] -= 1;
                    if pending_in[cei] == 0 {
                        ready_q.push_back(cei);
                    }
                }
            }
        }
    }

    if !req_targets.iter().all(|t| node_by_val.contains_key(t)) {
        return None;
    }

    // Reverse-BFS DCE from required targets.
    let n = dag.nodes.len();
    let mut keep = vec![false; n];
    let mut stack: Vec<usize> = Vec::with_capacity(req_targets.len());
    for &t in req_targets {
        let idx = node_by_val[&t].index();
        stack.push(idx);
    }
    while let Some(idx) = stack.pop() {
        if keep[idx] {
            continue;
        }
        keep[idx] = true;
        if let NodeKind::Op { left, right, .. } = dag.nodes[idx].kind {
            if !keep[left.index()] {
                stack.push(left.index());
            }
            if right != left && !keep[right.index()] {
                stack.push(right.index());
            }
        }
    }

    let mut clean = ValueDag::new();
    let mut remap: Vec<Option<slpebble_core::NodeId>> = vec![None; n];
    for (idx, node) in dag.nodes.iter().enumerate() {
        if !keep[idx] && !matches!(node.kind, NodeKind::Root { .. }) {
            continue;
        }
        let nid = match node.kind {
            NodeKind::Root { reg } => clean.push_root(node.val, reg),
            NodeKind::Op { op, left, right } => {
                let li = remap[left.index()]?;
                let ri = remap[right.index()]?;
                clean.push_op(node.val, op, li, ri)
            }
        };
        remap[idx] = Some(nid);
    }
    clean.recompute_hashes();
    Some(clean)
}

#[derive(Clone, Copy)]
struct CutPartition<'a> {
    unique_a: &'a [u64],
    unique_b: &'a [u64],
    shared: &'a [u64],
}

fn solve_min_cut_partition(
    req_len: usize,
    pa: &ParentCones,
    pb: &ParentCones,
    parts: CutPartition<'_>,
    w_shared: i64,
    pins: (Option<usize>, Option<usize>),
) -> Vec<bool> {
    let unique_a = parts.unique_a;
    let unique_b = parts.unique_b;
    let shared = parts.shared;
    let cones_a = &pa.cones;
    let cones_b = &pb.cones;
    let (pin_a, pin_b) = pins;
    let source = 0usize;
    let sink = 1usize;
    let tau_off = 2usize;
    let uniq_first_off = tau_off + req_len;
    let uniq_second_off = uniq_first_off + unique_a.len();
    let shared_first_off = uniq_second_off + unique_b.len();
    let shared_second_off = if w_shared > 0 {
        shared_first_off + shared.len()
    } else {
        shared_first_off
    };
    let total_nodes = if w_shared > 0 {
        shared_second_off + shared.len()
    } else {
        shared_first_off
    };

    let mut first_map: HashMap<u64, usize, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(unique_a.len() * 2, U64BuildHasher::default());
    for (i, &v) in unique_a.iter().enumerate() {
        first_map.insert(v, uniq_first_off + i);
    }
    let mut second_map: HashMap<u64, usize, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(unique_b.len() * 2, U64BuildHasher::default());
    for (i, &v) in unique_b.iter().enumerate() {
        second_map.insert(v, uniq_second_off + i);
    }
    let mut sh_map: HashMap<u64, usize, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(shared.len() * 2, U64BuildHasher::default());
    if w_shared > 0 {
        for (i, &v) in shared.iter().enumerate() {
            sh_map.insert(v, i);
        }
    }

    let mut dinic = Dinic::new(total_nodes);
    for (i, _) in unique_a.iter().enumerate() {
        dinic.add_edge(uniq_first_off + i, sink, 2);
    }
    for (i, _) in unique_b.iter().enumerate() {
        dinic.add_edge(source, uniq_second_off + i, 2);
    }
    if w_shared > 0 {
        for i in 0..shared.len() {
            dinic.add_edge(shared_first_off + i, sink, w_shared);
            dinic.add_edge(source, shared_second_off + i, w_shared);
        }
    }
    for ti in 0..req_len {
        let tn = tau_off + ti;
        for &v in &cones_a[ti] {
            if let Some(&an) = first_map.get(&v) {
                dinic.add_edge(tn, an, INF_CAP);
            } else if w_shared > 0
                && let Some(&si) = sh_map.get(&v)
            {
                dinic.add_edge(tn, shared_first_off + si, INF_CAP);
            }
        }
        for &v in &cones_b[ti] {
            if let Some(&bn) = second_map.get(&v) {
                dinic.add_edge(bn, tn, INF_CAP);
            } else if w_shared > 0
                && let Some(&si) = sh_map.get(&v)
            {
                dinic.add_edge(shared_second_off + si, tn, INF_CAP);
            }
        }
    }
    if let Some(pa) = pin_a {
        dinic.add_edge(source, tau_off + pa, INF_CAP);
    }
    if let Some(pb) = pin_b {
        dinic.add_edge(tau_off + pb, sink, INF_CAP);
    }

    let _ = dinic.max_flow(source, sink);
    let cut = dinic.min_cut(source);
    (0..req_len).map(|ti| cut[tau_off + ti]).collect()
}

fn mc_split_internal(
    puzzle: &Puzzle,
    cand_a: &CandidateDag,
    cand_b: &CandidateDag,
    require_strict_improve: bool,
) -> Option<CandidateDag> {
    let req_targets = puzzle.required_targets();
    if req_targets.len() < 2 {
        return None;
    }

    let pa = ancestor_value_cones(puzzle, &cand_a.dag, &req_targets);
    let pb = ancestor_value_cones(puzzle, &cand_b.dag, &req_targets);

    let mut unique_a: Vec<u64> = pa
        .ops
        .iter()
        .copied()
        .filter(|v| !pb.ops.contains(v))
        .collect();
    let mut unique_b: Vec<u64> = pb
        .ops
        .iter()
        .copied()
        .filter(|v| !pa.ops.contains(v))
        .collect();
    let mut shared: Vec<u64> = pa
        .ops
        .iter()
        .copied()
        .filter(|v| pb.ops.contains(v))
        .collect();
    unique_a.sort_unstable();
    unique_b.sort_unstable();
    shared.sort_unstable();
    let cut_parts = CutPartition {
        unique_a: &unique_a,
        unique_b: &unique_b,
        shared: &shared,
    };

    let mut partitions: Vec<Vec<bool>> = Vec::new();
    let mut seen_parts: HashSet<Vec<bool>> = HashSet::new();
    for w_shared in [0i64, 1, 2] {
        let part = solve_min_cut_partition(
            req_targets.len(),
            &pa,
            &pb,
            cut_parts,
            w_shared,
            (None, None),
        );
        let a_cnt = part.iter().filter(|&&b| b).count();
        if a_cnt > 0 && a_cnt < req_targets.len() && seen_parts.insert(part.clone()) {
            partitions.push(part);
        }
    }

    // Try up to 4 pinned non-trivial cuts based on cone-size advantage when natural cuts are trivial.
    if partitions.is_empty() {
        let mut adv: Vec<(isize, usize)> = (0..req_targets.len())
            .map(|ti| {
                let diff = pb.cones[ti].len().cast_signed() - pa.cones[ti].len().cast_signed();
                (diff, ti)
            })
            .collect();
        adv.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let n_adv = adv.len();
        let pairs = [
            (adv[0].1, adv[n_adv - 1].1),
            (adv[0].1, adv[n_adv.saturating_sub(2)].1),
            (adv[1.min(n_adv - 1)].1, adv[n_adv - 1].1),
            (adv[0].1, adv[n_adv / 2].1),
        ];
        for (pin_a, pin_b) in pairs {
            if pin_a == pin_b {
                continue;
            }
            let part = solve_min_cut_partition(
                req_targets.len(),
                &pa,
                &pb,
                cut_parts,
                1,
                (Some(pin_a), Some(pin_b)),
            );
            let a_cnt = part.iter().filter(|&&b| b).count();
            if a_cnt > 0 && a_cnt < req_targets.len() && seen_parts.insert(part.clone()) {
                partitions.push(part);
            }
        }
    }

    let score = |c: &CandidateDag| (c.program.len(), c.peak_regs, c.dag.bit_sum());
    let parent_best = score(cand_a).min(score(cand_b));
    let mut best_child: Option<CandidateDag> = None;

    for part in partitions {
        for prefer_a in [true, false] {
            if let Some(dag) = reconstruct_kahn_dag(puzzle, &req_targets, &part, &pa, &pb, prefer_a)
                && dag.edge_hash != cand_a.dag.edge_hash
                && dag.edge_hash != cand_b.dag.edge_hash
                && let Some(cand) = finalize_candidate(puzzle, dag, "mc_split", 0.0)
            {
                let sc = score(&cand);
                if (!require_strict_improve || sc < parent_best)
                    && best_child.as_ref().is_none_or(|b| sc < score(b))
                {
                    best_child = Some(cand);
                }
            }
        }
    }
    best_child
}

/// Computes exact min-s-t-cut lineage cone crossover between `cand_a` and `cand_b`,
/// returning a feasible child only if it strictly improves over `min(cand_a, cand_b)`.
#[must_use]
pub fn mc_split_crossover(
    puzzle: &Puzzle,
    cand_a: &CandidateDag,
    cand_b: &CandidateDag,
) -> Option<CandidateDag> {
    mc_split_internal(puzzle, cand_a, cand_b, true)
}

/// Computes exact min-s-t-cut lineage cone crossover returning the best distinct feasible hybrid
/// (even if neutral) for elite archive diversification.
#[must_use]
pub fn mc_split_crossover_any(
    puzzle: &Puzzle,
    cand_a: &CandidateDag,
    cand_b: &CandidateDag,
) -> Option<CandidateDag> {
    mc_split_internal(puzzle, cand_a, cand_b, false)
}

/// Crosses up to `max_pairs` elite pairs (prioritizing incumbent paired with diverse elites).
#[must_use]
pub fn mc_split_archive(
    puzzle: &Puzzle,
    elites: &[CandidateDag],
    max_pairs: usize,
) -> Vec<CandidateDag> {
    if elites.len() < 2 || max_pairs == 0 {
        return Vec::new();
    }
    let mut children = Vec::new();
    let mut seen_h: HashSet<u64, U64BuildHasher> = HashSet::default();
    let mut pairs_tried = 0usize;
    'outer: for i in 0..elites.len() {
        for j in (i + 1)..elites.len() {
            if pairs_tried >= max_pairs {
                break 'outer;
            }
            pairs_tried += 1;
            if let Some(child) = mc_split_crossover_any(puzzle, &elites[i], &elites[j])
                && seen_h.insert(child.dag.edge_hash)
            {
                children.push(child);
            }
        }
    }
    children.sort_by_key(|c| (c.program.len(), c.peak_regs, c.dag.bit_sum()));
    children
}
