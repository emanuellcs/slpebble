//! Union Hypergraph construction, cross-candidate edge mining, 1-node bridge discovery, and reachability pruning.

use std::collections::VecDeque;

use hashbrown::{HashMap, HashSet};
use slpebble_core::{NodeId, NodeKind, Op, Puzzle, Reg, ValueDag, VerifyError, checked_apply};
use slpebble_store::HypergraphBridge;
use smallvec::SmallVec;

const ALL_OPS: [Op; 4] = [Op::Add, Op::Sub, Op::Mul, Op::Div];

/// Configuration bounds for cross-candidate hypergraph mining and bridge discovery.
#[derive(Clone, Copy, Debug)]
pub struct MineConfig {
    /// Maximum initial node count allowed before skipping $O(|V|^2)$ pairwise edge mining.
    pub max_mine_nodes: usize,
    /// Maximum number of mined cross-candidate hyperedges to inject.
    pub max_mined_edges: usize,
    /// Maximum number of 1-node bridge intermediates to inject.
    pub max_bridge_nodes: usize,
    /// Enables 1-step bidirectional bridge node mining across archive candidates.
    pub enable_bridges: bool,
    /// Enables subtractive and exact divisive reverse edges during cross-edge mining.
    pub include_reverse_edges: bool,
}

impl Default for MineConfig {
    fn default() -> Self {
        Self {
            max_mine_nodes: 4_000,
            max_mined_edges: 6_000,
            max_bridge_nodes: 250,
            enable_bridges: true,
            include_reverse_edges: true,
        }
    }
}

/// Value node inside a pruned [`UnionHypergraph`].
#[derive(Clone, Debug)]
pub struct HNode {
    /// Positive integer value.
    pub val: u64,
    /// True when pre-available as a starting root or fixed anchor (zero synthesis cost).
    pub is_root: bool,
    /// Canonical lowest starting register slot if from `S_0`, `None` for anchored context values.
    pub root_reg: Option<Reg>,
    /// True when required as an output target (not in `S_0` / anchors).
    pub is_target: bool,
    /// Indices of incoming hyperedges `E^-(v)` producing `self.val`.
    pub in_edges: Vec<usize>,
    /// Indices of outgoing hyperedges consuming `self.val`.
    pub out_edges: Vec<usize>,
}

/// Directed synthesis hyperedge `(left, right, op) -> head`.
#[derive(Clone, Debug)]
pub struct HEdge {
    /// Result node index.
    pub head: usize,
    /// Arithmetic operator.
    pub op: Op,
    /// Canonical left operand node index (`left <= right` val for commutative ops).
    pub left: usize,
    /// Canonical right operand node index.
    pub right: usize,
    /// Unique non-head operand node indices (`1` for self-ops, `2` otherwise).
    pub operands: SmallVec<[usize; 2]>,
    /// Origin provenance (`"candidate"`, `"bridge"`, `"mined_add"`, `"mined_div"`, etc.).
    pub provenance: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct EdgeKey {
    res: u64,
    op: u8,
    left: u64,
    right: u64,
}

impl EdgeKey {
    fn new(op: Op, lv: u64, rv: u64, res: u64) -> Self {
        let (cl, cr) = if op.is_commutative() && lv > rv {
            (rv, lv)
        } else {
            (lv, rv)
        };
        let op_code = match op {
            Op::Add => 0,
            Op::Sub => 1,
            Op::Mul => 2,
            Op::Div => 3,
        };
        Self {
            res,
            op: op_code,
            left: cl,
            right: cr,
        }
    }
}

/// Reachability- and root-dominance-pruned Union Hypergraph for a puzzle and candidate pool.
#[derive(Clone, Debug)]
pub struct UnionHypergraph {
    /// Nodes ordered roots-first after compaction.
    pub nodes: Vec<HNode>,
    /// Deduplicated, self-loop-free, reachable hyperedges.
    pub edges: Vec<HEdge>,
    /// Required target node indices (`is_target == true`).
    pub target_nodes: Vec<usize>,
    /// True when edge mining, node cap, or bridge discovery truncated the search space.
    pub truncated: bool,
    /// Fast map from integer value to node index.
    val_to_node: HashMap<u64, usize>,
    /// Fast map from canonical [`EdgeKey`] to compacted edge index.
    edge_lookup: HashMap<EdgeKey, usize>,
}

struct RawEdge {
    head: usize,
    op: Op,
    left: usize,
    right: usize,
    provenance: String,
}

struct RawNode {
    val: u64,
    is_root: bool,
    root_reg: Option<Reg>,
    is_target: bool,
}

struct RawBuilder<'a> {
    puzzle: &'a Puzzle,
    nodes: Vec<RawNode>,
    edges: Vec<RawEdge>,
    val_to_idx: HashMap<u64, usize>,
    seen_edges: HashSet<EdgeKey>,
    overlap_freq: HashMap<u64, usize>,
    truncated: bool,
}

impl<'a> RawBuilder<'a> {
    fn new(puzzle: &'a Puzzle, extra_roots: &[u64], target_subset: Option<&[u64]>) -> Self {
        let mut raw = Self {
            puzzle,
            nodes: Vec::with_capacity(256),
            edges: Vec::with_capacity(512),
            val_to_idx: HashMap::with_capacity(256),
            seen_edges: HashSet::with_capacity(512),
            overlap_freq: HashMap::with_capacity(256),
            truncated: false,
        };
        for (idx, &val) in puzzle.starting_values.iter().enumerate() {
            if !raw.val_to_idx.contains_key(&val)
                && let Ok(reg) = Reg::new(idx as u8)
            {
                let id = raw.nodes.len();
                raw.nodes.push(RawNode {
                    val,
                    is_root: true,
                    root_reg: Some(reg),
                    is_target: false,
                });
                raw.val_to_idx.insert(val, id);
            }
        }
        // Extra anchored context nodes (`outside_needed` in clustered sweeps) bypass the 48-reg limit.
        for &anchor in extra_roots {
            if !raw.val_to_idx.contains_key(&anchor) && anchor >= 1 && anchor <= puzzle.value_limit
            {
                let id = raw.nodes.len();
                raw.nodes.push(RawNode {
                    val: anchor,
                    is_root: true,
                    root_reg: None,
                    is_target: false,
                });
                raw.val_to_idx.insert(anchor, id);
            }
        }

        let target_iter: &[u64] = target_subset.unwrap_or(&puzzle.targets);
        for &t in target_iter {
            if let Some(&id) = raw.val_to_idx.get(&t) {
                raw.nodes[id].is_root = true;
            } else {
                let id = raw.ensure_non_root(t);
                raw.nodes[id].is_target = true;
            }
        }
        raw
    }

    fn ensure_non_root(&mut self, val: u64) -> usize {
        if let Some(&id) = self.val_to_idx.get(&val) {
            return id;
        }
        let id = self.nodes.len();
        self.nodes.push(RawNode {
            val,
            is_root: false,
            root_reg: None,
            is_target: false,
        });
        self.val_to_idx.insert(val, id);
        id
    }

    fn try_add_edge(&mut self, op: Op, l_val: u64, r_val: u64, res_val: u64, prov: &str) -> bool {
        if l_val == res_val || r_val == res_val {
            return false;
        }
        if checked_apply(op, l_val, r_val, self.puzzle.value_limit) != Some(res_val) {
            return false;
        }
        let Some(&head) = self.val_to_idx.get(&res_val) else {
            return false;
        };
        if self.nodes[head].is_root {
            return false;
        }
        let Some(&li) = self.val_to_idx.get(&l_val) else {
            return false;
        };
        let Some(&ri) = self.val_to_idx.get(&r_val) else {
            return false;
        };
        let (left, right) = if op.is_commutative() && l_val > r_val {
            (ri, li)
        } else {
            (li, ri)
        };
        let key = EdgeKey::new(op, self.nodes[left].val, self.nodes[right].val, res_val);
        if !self.seen_edges.insert(key) {
            return false;
        }
        self.edges.push(RawEdge {
            head,
            op,
            left,
            right,
            provenance: prov.to_owned(),
        });
        true
    }
}

/// Diagnostic statistics returned by [`UnionHypergraph::prune_bonoron`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BonoronPruneStats {
    pub initial_nodes: usize,
    pub initial_edges: usize,
    pub final_nodes: usize,
    pub final_edges: usize,
    pub mandatory_count: usize,
    pub core_count: usize,
    pub cyclic_edges_removed: usize,
    pub dominated_edges_removed: usize,
    pub slack_pruned_nodes: usize,
    pub slack_pruned_edges: usize,
    pub rounds: usize,
    pub proven_infeasible: bool,
    pub skipped_too_large: bool,
}

#[inline]
fn bit_test(words: &[u64], idx: usize) -> bool {
    (words[idx >> 6] & (1u64 << (idx & 63))) != 0
}

#[inline]
fn bit_set(words: &mut [u64], idx: usize) {
    words[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline]
fn bit_popcount(words: &[u64]) -> usize {
    words.iter().map(|w| w.count_ones() as usize).sum()
}

#[inline]
fn bit_diff_popcount(a: &[u64], b: &[u64]) -> usize {
    a.iter()
        .zip(b.iter())
        .map(|(&wa, &wb)| (wa & !wb).count_ones() as usize)
        .sum()
}

impl UnionHypergraph {
    /// Builds a reachability-pruned, root-dominant Union Hypergraph from candidate DAGs,
    /// stored cross-bridges, and bounded cross-candidate arithmetic/divisive/1-bridge mining.
    #[must_use]
    pub fn build(
        puzzle: &Puzzle,
        dags: &[&ValueDag],
        bridges: &[HypergraphBridge],
        cfg: &MineConfig,
    ) -> Self {
        Self::build_with_anchors(puzzle, &[], None, dags, bridges, cfg)
    }

    /// Builds a Union Hypergraph keeping `S_0` plus arbitrary `extra_roots` anchored at zero cost,
    /// targeting either `target_subset` or all puzzle targets.
    #[must_use]
    pub fn build_with_anchors(
        puzzle: &Puzzle,
        extra_roots: &[u64],
        target_subset: Option<&[u64]>,
        dags: &[&ValueDag],
        bridges: &[HypergraphBridge],
        cfg: &MineConfig,
    ) -> Self {
        let mut raw = RawBuilder::new(puzzle, extra_roots, target_subset);

        for dag in dags {
            let mut seen_in_dag: HashSet<u64> = HashSet::with_capacity(dag.nodes.len());
            for node in &dag.nodes {
                if seen_in_dag.insert(node.val) {
                    *raw.overlap_freq.entry(node.val).or_insert(0) += 1;
                }
                if let NodeKind::Op { op, left, right } = node.kind {
                    let lv = dag.nodes[left.index()].val;
                    let rv = dag.nodes[right.index()].val;
                    let rv_res = node.val;
                    if checked_apply(op, lv, rv, puzzle.value_limit) == Some(rv_res) {
                        raw.ensure_non_root(lv);
                        raw.ensure_non_root(rv);
                        raw.ensure_non_root(rv_res);
                        raw.try_add_edge(op, lv, rv, rv_res, "candidate");
                    }
                }
            }
        }

        for b in bridges {
            if checked_apply(b.op, b.left_val, b.right_val, puzzle.value_limit)
                == Some(b.result_val)
            {
                raw.ensure_non_root(b.left_val);
                raw.ensure_non_root(b.right_val);
                raw.ensure_non_root(b.result_val);
                raw.try_add_edge(b.op, b.left_val, b.right_val, b.result_val, &b.provenance);
            }
        }

        let initial_nodes = raw.nodes.len();
        if cfg.max_mined_edges > 0 {
            if initial_nodes <= cfg.max_mine_nodes {
                mine_cross_edges(&mut raw, cfg.max_mined_edges, cfg.include_reverse_edges);
            } else {
                raw.truncated = true;
            }
        }
        if cfg.enable_bridges && cfg.max_bridge_nodes > 0 && raw.nodes.len() >= 2 {
            if raw.nodes.len() <= 2_000 {
                mine_one_node_bridges(&mut raw, cfg.max_bridge_nodes);
            } else {
                raw.truncated = true;
            }
        }

        compact_pruned(raw)
    }

    /// Looks up a node index by positive integer value.
    #[must_use]
    pub fn node_of(&self, val: u64) -> Option<usize> {
        self.val_to_node.get(&val).copied()
    }

    /// Maps every non-root operation edge of `dag` to hyperedge indices in `self`.
    #[must_use]
    pub fn dag_edge_indices(&self, dag: &ValueDag) -> Option<Vec<usize>> {
        let mut out = Vec::with_capacity(dag.op_count());
        let mut seen = HashSet::with_capacity(dag.op_count());
        for node in &dag.nodes {
            if let NodeKind::Op { op, left, right } = node.kind {
                if let Some(h) = self.node_of(node.val)
                    && self.nodes[h].is_root
                {
                    continue;
                }
                let lv = dag.nodes[left.index()].val;
                let rv = dag.nodes[right.index()].val;
                if lv == node.val || rv == node.val {
                    continue;
                }
                let key = EdgeKey::new(op, lv, rv, node.val);
                let &e_idx = self.edge_lookup.get(&key)?;
                if seen.insert(e_idx) {
                    out.push(e_idx);
                }
            }
        }
        Some(out)
    }

    /// Extracts a verified topological [`ValueDag`] from an acyclic edge assignment.
    pub fn build_value_dag(
        &self,
        puzzle: &Puzzle,
        topo_order: &[usize],
        selected_edge: &[Option<usize>],
    ) -> Result<ValueDag, VerifyError> {
        let mut dag = ValueDag::new();
        let mut node_to_id: Vec<Option<NodeId>> = vec![None; self.nodes.len()];

        for (idx, hnode) in self.nodes.iter().enumerate() {
            if hnode.is_root
                && let Some(reg) = hnode.root_reg
            {
                node_to_id[idx] = Some(dag.push_root(hnode.val, reg));
            }
        }

        for &hnode_idx in topo_order {
            if self.nodes[hnode_idx].is_root {
                continue;
            }
            let Some(e_idx) = selected_edge[hnode_idx] else {
                continue;
            };
            let edge = &self.edges[e_idx];
            let lid = node_to_id[edge.left].ok_or(VerifyError::NonTopologicalDag {
                node: hnode_idx as u32,
                operand: edge.left as u32,
            })?;
            let rid = node_to_id[edge.right].ok_or(VerifyError::NonTopologicalDag {
                node: hnode_idx as u32,
                operand: edge.right as u32,
            })?;
            let created = dag.push_op(self.nodes[hnode_idx].val, edge.op, lid, rid);
            node_to_id[hnode_idx] = Some(created);
        }

        dag.canonicalize(puzzle)?;
        slpebble_core::verify_dag(puzzle, &dag)?;
        Ok(dag)
    }

    /// Runs Bonoron's worklist bitset dominator fixpoint, deleting provably cyclic edges,
    /// slack-infeasible nodes/edges exceeding `max_ops`, and optionally dominated incoming edges
    /// of nodes already reachable within the zero-cost mandatory acyclic core.
    #[must_use]
    pub fn prune_bonoron(
        &self,
        max_ops: Option<usize>,
        prune_dominated: bool,
    ) -> (Self, BonoronPruneStats) {
        let n = self.nodes.len();
        let m = self.edges.len();
        let mut stats = BonoronPruneStats {
            initial_nodes: n,
            initial_edges: m,
            final_nodes: n,
            final_edges: m,
            ..BonoronPruneStats::default()
        };
        if n > 8_192 {
            stats.skipped_too_large = true;
            return (self.clone(), stats);
        }
        if n == 0 || self.target_nodes.is_empty() {
            return (self.clone(), stats);
        }

        let words = n.div_ceil(64);
        let mut node_alive = vec![true; n];
        let mut edge_alive = vec![true; m];
        let mut dom: Vec<Vec<u64>> = vec![vec![0u64; words]; n];
        let mut initialized = vec![false; n];
        let mut cand_buf = vec![0u64; words];
        let mut new_dom = vec![0u64; words];
        let mut mandatory = vec![0u64; words];
        let mut fwd_reach = vec![false; n];
        let mut bwd_reach = vec![false; n];
        let mut in_queue = vec![false; n];
        let mut queue = VecDeque::with_capacity(n);
        let mut in_core = vec![false; n];
        let mut core_edge: Vec<Option<usize>> = vec![None; n];
        let mut pending_deps = vec![0u8; m];

        for round in 0..16 {
            stats.rounds = round + 1;
            let mut changed = false;

            // 1. Forward and backward reachability over alive subgraph.
            fwd_reach.fill(false);
            queue.clear();
            for (v, hnode) in self.nodes.iter().enumerate() {
                if node_alive[v] && hnode.is_root {
                    fwd_reach[v] = true;
                    queue.push_back(v);
                }
            }
            for (ei, e) in self.edges.iter().enumerate() {
                if edge_alive[ei] {
                    pending_deps[ei] = e.operands.len() as u8;
                }
            }
            while let Some(u) = queue.pop_front() {
                for &ei in &self.nodes[u].out_edges {
                    if !edge_alive[ei] {
                        continue;
                    }
                    let e = &self.edges[ei];
                    if !node_alive[e.head] {
                        edge_alive[ei] = false;
                        changed = true;
                        continue;
                    }
                    pending_deps[ei] = pending_deps[ei].saturating_sub(1);
                    if pending_deps[ei] == 0 && !fwd_reach[e.head] {
                        fwd_reach[e.head] = true;
                        queue.push_back(e.head);
                    }
                }
            }
            for &t in &self.target_nodes {
                if !node_alive[t] || !fwd_reach[t] {
                    stats.proven_infeasible = true;
                    break;
                }
            }
            if stats.proven_infeasible {
                break;
            }

            bwd_reach.fill(false);
            queue.clear();
            for &t in &self.target_nodes {
                if !bwd_reach[t] {
                    bwd_reach[t] = true;
                    queue.push_back(t);
                }
            }
            while let Some(v) = queue.pop_front() {
                for &ei in &self.nodes[v].in_edges {
                    if !edge_alive[ei] {
                        continue;
                    }
                    let e = &self.edges[ei];
                    if e.operands.iter().all(|&u| node_alive[u] && fwd_reach[u]) {
                        for &u in &e.operands {
                            if !bwd_reach[u] {
                                bwd_reach[u] = true;
                                queue.push_back(u);
                            }
                        }
                    }
                }
            }
            for (v, hnode) in self.nodes.iter().enumerate() {
                if node_alive[v] && !hnode.is_root && (!fwd_reach[v] || !bwd_reach[v]) {
                    node_alive[v] = false;
                    changed = true;
                }
            }
            for (ei, e) in self.edges.iter().enumerate() {
                if edge_alive[ei]
                    && (!node_alive[e.head] || e.operands.iter().any(|&u| !node_alive[u]))
                {
                    edge_alive[ei] = false;
                    changed = true;
                }
            }

            // 2. Worklist bitset dominator fixpoint.
            initialized.fill(false);
            in_queue.fill(false);
            queue.clear();
            for (v, hnode) in self.nodes.iter().enumerate() {
                dom[v].fill(0);
                if node_alive[v] && hnode.is_root {
                    initialized[v] = true;
                    in_queue[v] = true;
                    queue.push_back(v);
                }
            }
            while let Some(u) = queue.pop_front() {
                in_queue[u] = false;
                for &ei in &self.nodes[u].out_edges {
                    if !edge_alive[ei] {
                        continue;
                    }
                    let v = self.edges[ei].head;
                    if !node_alive[v] || self.nodes[v].is_root {
                        continue;
                    }
                    let mut has_init_edge = false;
                    for &inei in &self.nodes[v].in_edges {
                        if !edge_alive[inei] {
                            continue;
                        }
                        let ie = &self.edges[inei];
                        if !ie.operands.iter().all(|&w| node_alive[w] && initialized[w]) {
                            continue;
                        }
                        cand_buf.fill(0);
                        for &w in &ie.operands {
                            for (dst, &src) in cand_buf.iter_mut().zip(dom[w].iter()) {
                                *dst |= src;
                            }
                        }
                        bit_set(&mut cand_buf, v);
                        if has_init_edge {
                            for (dst, &src) in new_dom.iter_mut().zip(cand_buf.iter()) {
                                *dst &= src;
                            }
                        } else {
                            new_dom.copy_from_slice(&cand_buf);
                            has_init_edge = true;
                        }
                    }
                    if has_init_edge && (!initialized[v] || new_dom != dom[v]) {
                        dom[v].copy_from_slice(&new_dom);
                        initialized[v] = true;
                        if !in_queue[v] {
                            in_queue[v] = true;
                            queue.push_back(v);
                        }
                    }
                }
            }

            // 3. Mandatory set and provably cyclic edge deletion.
            mandatory.fill(0);
            for &t in &self.target_nodes {
                if !initialized[t] {
                    stats.proven_infeasible = true;
                    break;
                }
                for (dst, &src) in mandatory.iter_mut().zip(dom[t].iter()) {
                    *dst |= src;
                }
            }
            if stats.proven_infeasible {
                break;
            }
            let mandatory_count = bit_popcount(&mandatory);
            stats.mandatory_count = mandatory_count;

            for (ei, e) in self.edges.iter().enumerate() {
                if !edge_alive[ei] {
                    continue;
                }
                let head = e.head;
                if e.operands
                    .iter()
                    .any(|&u| initialized[u] && bit_test(&dom[u], head))
                {
                    edge_alive[ei] = false;
                    stats.cyclic_edges_removed += 1;
                    changed = true;
                }
            }

            // 4. Exact max_ops slack pruning.
            if let Some(cap) = max_ops {
                if mandatory_count > cap {
                    stats.proven_infeasible = true;
                    break;
                }
                let slack = cap - mandatory_count;
                for (v, hnode) in self.nodes.iter().enumerate() {
                    if node_alive[v] && !hnode.is_root && initialized[v] {
                        let extra_v = bit_diff_popcount(&dom[v], &mandatory);
                        if extra_v > slack {
                            node_alive[v] = false;
                            stats.slack_pruned_nodes += 1;
                            changed = true;
                        }
                    }
                }
                for (ei, e) in self.edges.iter().enumerate() {
                    if !edge_alive[ei] {
                        continue;
                    }
                    if !node_alive[e.head] || e.operands.iter().any(|&u| !node_alive[u]) {
                        edge_alive[ei] = false;
                        changed = true;
                        continue;
                    }
                    cand_buf.fill(0);
                    for &u in &e.operands {
                        if initialized[u] {
                            for (dst, &src) in cand_buf.iter_mut().zip(dom[u].iter()) {
                                *dst |= src;
                            }
                        }
                    }
                    bit_set(&mut cand_buf, e.head);
                    let extra_e = bit_diff_popcount(&cand_buf, &mandatory);
                    if extra_e > slack {
                        edge_alive[ei] = false;
                        stats.slack_pruned_edges += 1;
                        changed = true;
                    }
                }
            }

            // 5. Zero-cost acyclic mandatory core K-closure and dominated-edge deletion.
            if prune_dominated {
                in_core.fill(false);
                core_edge.fill(None);
                queue.clear();
                for (v, hnode) in self.nodes.iter().enumerate() {
                    if node_alive[v] && hnode.is_root {
                        in_core[v] = true;
                        queue.push_back(v);
                    }
                }
                for (ei, e) in self.edges.iter().enumerate() {
                    if edge_alive[ei] {
                        pending_deps[ei] = e.operands.len() as u8;
                    }
                }
                while let Some(u) = queue.pop_front() {
                    for &ei in &self.nodes[u].out_edges {
                        if !edge_alive[ei] {
                            continue;
                        }
                        let e = &self.edges[ei];
                        if !node_alive[e.head] {
                            continue;
                        }
                        pending_deps[ei] = pending_deps[ei].saturating_sub(1);
                        if pending_deps[ei] == 0 && bit_test(&mandatory, e.head) && !in_core[e.head]
                        {
                            in_core[e.head] = true;
                            core_edge[e.head] = Some(ei);
                            queue.push_back(e.head);
                        }
                    }
                }
                stats.core_count = in_core
                    .iter()
                    .enumerate()
                    .filter(|&(v, &c)| c && !self.nodes[v].is_root)
                    .count();

                for (v, hnode) in self.nodes.iter().enumerate() {
                    if !node_alive[v] || hnode.is_root {
                        continue;
                    }
                    let keep_opt = if in_core[v] {
                        core_edge[v]
                    } else {
                        hnode.in_edges.iter().copied().find(|&ei| {
                            edge_alive[ei]
                                && self.edges[ei]
                                    .operands
                                    .iter()
                                    .all(|&u| node_alive[u] && in_core[u])
                        })
                    };
                    if let Some(keep_ei) = keep_opt {
                        for &ei in &hnode.in_edges {
                            if edge_alive[ei] && ei != keep_ei {
                                edge_alive[ei] = false;
                                stats.dominated_edges_removed += 1;
                                changed = true;
                            }
                        }
                    }
                }
            }

            if !changed {
                break;
            }
        }

        if stats.proven_infeasible {
            let mut nodes = Vec::new();
            let mut val_to_node = HashMap::new();
            let mut target_nodes = Vec::new();
            for hnode in &self.nodes {
                if hnode.is_root || hnode.is_target {
                    let idx = nodes.len();
                    val_to_node.insert(hnode.val, idx);
                    if hnode.is_target {
                        target_nodes.push(idx);
                    }
                    nodes.push(HNode {
                        val: hnode.val,
                        is_root: hnode.is_root,
                        root_reg: hnode.root_reg,
                        is_target: hnode.is_target,
                        in_edges: Vec::new(),
                        out_edges: Vec::new(),
                    });
                }
            }
            stats.final_nodes = nodes.len();
            stats.final_edges = 0;
            return (
                Self {
                    nodes,
                    edges: Vec::new(),
                    target_nodes,
                    truncated: self.truncated,
                    val_to_node,
                    edge_lookup: HashMap::new(),
                },
                stats,
            );
        }

        // Compact surviving alive nodes and edges.
        let mut old_to_new = vec![usize::MAX; n];
        let mut nodes = Vec::with_capacity(n);
        for (v, hnode) in self.nodes.iter().enumerate() {
            if hnode.is_root {
                old_to_new[v] = nodes.len();
                nodes.push(HNode {
                    val: hnode.val,
                    is_root: true,
                    root_reg: hnode.root_reg,
                    is_target: hnode.is_target,
                    in_edges: Vec::new(),
                    out_edges: Vec::new(),
                });
            }
        }
        for (v, hnode) in self.nodes.iter().enumerate() {
            if node_alive[v] && !hnode.is_root {
                old_to_new[v] = nodes.len();
                nodes.push(HNode {
                    val: hnode.val,
                    is_root: false,
                    root_reg: None,
                    is_target: hnode.is_target,
                    in_edges: Vec::new(),
                    out_edges: Vec::new(),
                });
            }
        }
        let mut val_to_node = HashMap::with_capacity(nodes.len());
        let mut target_nodes = Vec::with_capacity(self.target_nodes.len());
        for (idx, hnode) in nodes.iter().enumerate() {
            val_to_node.insert(hnode.val, idx);
            if hnode.is_target {
                target_nodes.push(idx);
            }
        }
        let mut edges = Vec::with_capacity(m);
        let mut edge_lookup = HashMap::with_capacity(m);
        for (ei, e) in self.edges.iter().enumerate() {
            if !edge_alive[ei] {
                continue;
            }
            let head = old_to_new[e.head];
            let left = old_to_new[e.left];
            let right = old_to_new[e.right];
            if head == usize::MAX || left == usize::MAX || right == usize::MAX {
                continue;
            }
            let mut operands: SmallVec<[usize; 2]> = SmallVec::new();
            operands.push(left);
            if right != left {
                operands.push(right);
            }
            let new_ei = edges.len();
            let key = EdgeKey::new(e.op, nodes[left].val, nodes[right].val, nodes[head].val);
            edge_lookup.insert(key, new_ei);
            nodes[head].in_edges.push(new_ei);
            for &u in &operands {
                nodes[u].out_edges.push(new_ei);
            }
            edges.push(HEdge {
                head,
                op: e.op,
                left,
                right,
                operands,
                provenance: e.provenance.clone(),
            });
        }
        stats.final_nodes = nodes.len();
        stats.final_edges = edges.len();
        (
            Self {
                nodes,
                edges,
                target_nodes,
                truncated: self.truncated,
                val_to_node,
                edge_lookup,
            },
            stats,
        )
    }
}

/// Mines pairwise cross-candidate edges without costly integer factorization using sorted early-exit loops.
fn mine_cross_edges(raw: &mut RawBuilder<'_>, max_mined: usize, include_reverse: bool) {
    let mut ranked: Vec<(bool, bool, usize, u64)> = raw
        .nodes
        .iter()
        .map(|n| {
            let freq = raw.overlap_freq.get(&n.val).copied().unwrap_or(0);
            (n.is_target, n.is_root, freq, n.val)
        })
        .collect();
    ranked.sort_unstable();
    ranked.dedup_by_key(|item| item.3);
    if ranked.len() > 2_500 {
        ranked.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| b.3.cmp(&a.3))
        });
        ranked.truncate(2_500);
        raw.truncated = true;
    }
    let mut vals: Vec<u64> = ranked.into_iter().map(|item| item.3).collect();
    vals.sort_unstable();
    let pair_cap = vals.len();
    let vl = raw.puzzle.value_limit;
    let vl128 = u128::from(vl);
    let max_checks = 2_000_000usize;
    let add_cap = max_mined.div_ceil(2);
    let add_check_cap = max_checks / 2;
    let mut add_added = 0usize;
    let mut add_checks = 0usize;

    // 1. Sorted Add / Sub loop with dedicated budget and early break when `a + b > value_limit`.
    'add_loop: for ia in 0..pair_cap {
        let a = vals[ia];
        for &b in &vals[ia..pair_cap] {
            if add_added >= add_cap || add_checks >= add_check_cap {
                raw.truncated = true;
                break 'add_loop;
            }
            add_checks += 1;
            let Some(s) = a.checked_add(b) else {
                break;
            };
            if s > vl {
                break;
            }
            if raw.val_to_idx.contains_key(&s) {
                if raw.try_add_edge(Op::Add, a, b, s, "mined_add") {
                    add_added += 1;
                }
                if include_reverse && add_added < add_cap {
                    if raw.try_add_edge(Op::Sub, s, a, b, "mined_sub") {
                        add_added += 1;
                    }
                    if add_added < add_cap
                        && a != b
                        && raw.try_add_edge(Op::Sub, s, b, a, "mined_sub")
                    {
                        add_added += 1;
                    }
                }
            }
        }
    }

    // 2. Sorted Mul / exact Div inverse loop inheriting any unused Add/Sub budget.
    let mul_cap = max_mined.saturating_sub(add_added);
    let mul_check_cap = max_checks.saturating_sub(add_checks);
    let mut mul_added = 0usize;
    let mut mul_checks = 0usize;
    'mul_loop: for ia in 0..pair_cap {
        let a = vals[ia];
        if a <= 1 {
            continue;
        }
        let a128 = u128::from(a);
        if a128 * a128 > vl128 {
            break;
        }
        for &b in &vals[ia..pair_cap] {
            if mul_added >= mul_cap || mul_checks >= mul_check_cap {
                raw.truncated = true;
                break 'mul_loop;
            }
            mul_checks += 1;
            let p128 = a128 * u128::from(b);
            if p128 > vl128 {
                break;
            }
            let p = p128 as u64;
            if raw.val_to_idx.contains_key(&p) {
                if raw.try_add_edge(Op::Mul, a, b, p, "mined_mul") {
                    mul_added += 1;
                }
                if include_reverse && mul_added < mul_cap {
                    if raw.try_add_edge(Op::Div, p, a, b, "mined_div") {
                        mul_added += 1;
                    }
                    if mul_added < mul_cap
                        && a != b
                        && raw.try_add_edge(Op::Div, p, b, a, "mined_div")
                    {
                        mul_added += 1;
                    }
                }
            }
        }
    }
}

type BridgeConsumer = (Op, u64, u64, u64);
type BridgeVotes = (usize, Vec<BridgeConsumer>);

struct BridgeHit {
    votes: usize,
    z: u64,
    prod_op: Op,
    pa: u64,
    pb: u64,
    consumers: Vec<BridgeConsumer>,
}

fn op_sort_key(op: Op) -> u8 {
    match op {
        Op::Add => 0,
        Op::Sub => 1,
        Op::Mul => 2,
        Op::Div => 3,
    }
}

fn mine_one_node_bridges(raw: &mut RawBuilder<'_>, max_bridges: usize) {
    let vl = raw.puzzle.value_limit;
    let is_tight = raw.puzzle.is_tight();

    let mut non_roots: Vec<(bool, usize, u64)> = raw
        .nodes
        .iter()
        .filter(|n| !n.is_root)
        .map(|n| {
            let freq = raw.overlap_freq.get(&n.val).copied().unwrap_or(0);
            (n.is_target, freq, n.val)
        })
        .collect();
    non_roots.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
    });
    let mut seen_nr: HashSet<u64> = HashSet::with_capacity(non_roots.len());
    non_roots.retain(|item| seen_nr.insert(item.2));
    if non_roots.len() > 160 {
        raw.truncated = true;
    }

    let mut seeds: Vec<u64> = raw
        .nodes
        .iter()
        .filter(|n| n.is_root)
        .map(|n| n.val)
        .collect();
    seeds.extend(
        non_roots
            .iter()
            .map(|item| item.2)
            .take(160usize.saturating_sub(seeds.len())),
    );
    seeds.sort_unstable();
    seeds.dedup();

    let mut b1_votes: HashMap<u64, Vec<(Op, u64, u64, u64)>> = HashMap::new();
    for &(_, _, w) in non_roots.iter().take(160) {
        let slack_w = vl.saturating_sub(w);
        for &p in &seeds {
            let mut push_cand = |op: Op, lv: u64, rv: u64, z: u64| {
                if z >= 1 && z <= vl && !raw.val_to_idx.contains_key(&z) && z != w {
                    b1_votes.entry(z).or_default().push((op, lv, rv, w));
                }
            };
            if w > p {
                let z = w - p;
                push_cand(Op::Add, z, p, z);
            }
            if (!is_tight || p <= slack_w)
                && let Some(z) = w.checked_add(p)
                && z <= vl
            {
                push_cand(Op::Sub, z, p, z);
            }
            if p > w {
                let z = p - w;
                push_cand(Op::Sub, p, z, z);
            }
            if p > 1 && w.is_multiple_of(p) {
                let z = w / p;
                push_cand(Op::Mul, z, p, z);
            }
            if p > 1
                && !is_tight
                && let Some(z) = u64::try_from(u128::from(w) * u128::from(p)).ok()
                && z <= vl
            {
                push_cand(Op::Div, z, p, z);
            }
            if w > 1 && p > w && p.is_multiple_of(w) {
                let z = p / w;
                push_cand(Op::Div, p, z, z);
            }
        }
    }

    if b1_votes.is_empty() {
        return;
    }
    let mut b1_deduped: HashMap<u64, BridgeVotes> = HashMap::with_capacity(b1_votes.len());
    for (z, mut consumers) in b1_votes {
        consumers.sort_unstable_by_key(|&(op, lv, rv, cw)| (op_sort_key(op), lv, rv, cw));
        consumers.dedup_by_key(|c| (op_sort_key(c.0), c.1, c.2, c.3));
        let mut distinct_w: Vec<u64> = consumers.iter().map(|c| c.3).collect();
        distinct_w.sort_unstable();
        distinct_w.dedup();
        if distinct_w.len() >= 2 {
            b1_deduped.insert(z, (distinct_w.len(), consumers));
        }
    }

    let mut bridge_hits: Vec<BridgeHit> = Vec::new();
    for (ia, &a) in seeds.iter().enumerate() {
        for &b in &seeds[ia..] {
            for op in ALL_OPS {
                if let Some(z) = checked_apply(op, a, b, vl)
                    && let Some((votes, consumers)) = b1_deduped.get(&z)
                {
                    bridge_hits.push(BridgeHit {
                        votes: *votes,
                        z,
                        prod_op: op,
                        pa: a,
                        pb: b,
                        consumers: consumers.clone(),
                    });
                }
                if a != b
                    && matches!(op, Op::Sub | Op::Div)
                    && let Some(z) = checked_apply(op, b, a, vl)
                    && let Some((votes, consumers)) = b1_deduped.get(&z)
                {
                    bridge_hits.push(BridgeHit {
                        votes: *votes,
                        z,
                        prod_op: op,
                        pa: b,
                        pb: a,
                        consumers: consumers.clone(),
                    });
                }
            }
        }
    }

    bridge_hits.sort_unstable_by(|a, b| b.votes.cmp(&a.votes).then_with(|| a.z.cmp(&b.z)));
    let mut injected_nodes = 0usize;
    let mut seen_z = HashSet::new();

    for hit in bridge_hits {
        if !seen_z.insert(hit.z) {
            continue;
        }
        raw.ensure_non_root(hit.z);
        raw.try_add_edge(hit.prod_op, hit.pa, hit.pb, hit.z, "bridge");
        for (cop, cl, cr, cw) in hit.consumers {
            raw.try_add_edge(cop, cl, cr, cw, "bridge");
        }
        injected_nodes += 1;
        if injected_nodes >= max_bridges {
            break;
        }
    }
}

fn compact_pruned(raw: RawBuilder<'_>) -> UnionHypergraph {
    let raw_n = raw.nodes.len();
    let truncated = raw.truncated;
    let mut in_edges_raw: Vec<Vec<usize>> = vec![Vec::new(); raw_n];
    let mut out_edges_raw: Vec<Vec<usize>> = vec![Vec::new(); raw_n];
    for (ei, e) in raw.edges.iter().enumerate() {
        in_edges_raw[e.head].push(ei);
        out_edges_raw[e.left].push(ei);
        if e.right != e.left {
            out_edges_raw[e.right].push(ei);
        }
    }

    let mut fwd_reach = vec![false; raw_n];
    let mut edge_left_ready = vec![false; raw.edges.len()];
    let mut edge_right_ready = vec![false; raw.edges.len()];
    let mut queue = VecDeque::new();
    for (idx, n) in raw.nodes.iter().enumerate() {
        if n.is_root {
            fwd_reach[idx] = true;
            queue.push_back(idx);
        }
    }

    while let Some(u) = queue.pop_front() {
        for &ei in &out_edges_raw[u] {
            let e = &raw.edges[ei];
            if e.left == u {
                edge_left_ready[ei] = true;
            }
            if e.right == u {
                edge_right_ready[ei] = true;
            }
            if edge_left_ready[ei] && edge_right_ready[ei] && !fwd_reach[e.head] {
                fwd_reach[e.head] = true;
                queue.push_back(e.head);
            }
        }
    }

    let mut bwd_reach = vec![false; raw_n];
    for (idx, n) in raw.nodes.iter().enumerate() {
        if n.is_target && fwd_reach[idx] {
            bwd_reach[idx] = true;
            queue.push_back(idx);
        }
    }

    while let Some(v) = queue.pop_front() {
        for &ei in &in_edges_raw[v] {
            let e = &raw.edges[ei];
            if fwd_reach[e.left] && fwd_reach[e.right] {
                for dep in [e.left, e.right] {
                    if !bwd_reach[dep] {
                        bwd_reach[dep] = true;
                        queue.push_back(dep);
                    }
                }
            }
        }
    }

    let mut keep_node = vec![false; raw_n];
    for idx in 0..raw_n {
        if raw.nodes[idx].is_root || (fwd_reach[idx] && bwd_reach[idx]) {
            keep_node[idx] = true;
        }
    }

    let mut old_to_new = vec![usize::MAX; raw_n];
    let mut nodes: Vec<HNode> = Vec::new();
    for (idx, rn) in raw.nodes.iter().enumerate() {
        if keep_node[idx] && rn.is_root {
            old_to_new[idx] = nodes.len();
            nodes.push(HNode {
                val: rn.val,
                is_root: true,
                root_reg: rn.root_reg,
                is_target: rn.is_target,
                in_edges: Vec::new(),
                out_edges: Vec::new(),
            });
        }
    }
    for (idx, rn) in raw.nodes.iter().enumerate() {
        if keep_node[idx] && !rn.is_root {
            old_to_new[idx] = nodes.len();
            nodes.push(HNode {
                val: rn.val,
                is_root: false,
                root_reg: None,
                is_target: rn.is_target,
                in_edges: Vec::new(),
                out_edges: Vec::new(),
            });
        }
    }

    let mut val_to_node = HashMap::with_capacity(nodes.len());
    let mut target_nodes = Vec::new();
    for (idx, hn) in nodes.iter().enumerate() {
        val_to_node.insert(hn.val, idx);
        if hn.is_target {
            target_nodes.push(idx);
        }
    }

    let mut edges: Vec<HEdge> = Vec::with_capacity(raw.edges.len());
    let mut edge_lookup: HashMap<EdgeKey, usize> = HashMap::with_capacity(raw.edges.len());
    for re in raw.edges {
        if !(keep_node[re.head]
            && fwd_reach[re.head]
            && bwd_reach[re.head]
            && fwd_reach[re.left]
            && fwd_reach[re.right])
        {
            continue;
        }
        let head = old_to_new[re.head];
        let left = old_to_new[re.left];
        let right = old_to_new[re.right];
        if head == usize::MAX || left == usize::MAX || right == usize::MAX || nodes[head].is_root {
            continue;
        }
        let key = EdgeKey::new(re.op, nodes[left].val, nodes[right].val, nodes[head].val);
        if edge_lookup.contains_key(&key) {
            continue;
        }
        let mut operands: SmallVec<[usize; 2]> = SmallVec::new();
        operands.push(left);
        if right != left {
            operands.push(right);
        }
        let e_idx = edges.len();
        edge_lookup.insert(key, e_idx);
        nodes[head].in_edges.push(e_idx);
        for &u in &operands {
            nodes[u].out_edges.push(e_idx);
        }
        edges.push(HEdge {
            head,
            op: re.op,
            left,
            right,
            operands,
            provenance: re.provenance,
        });
    }

    UnionHypergraph {
        nodes,
        edges,
        target_nodes,
        truncated,
        val_to_node,
        edge_lookup,
    }
}
