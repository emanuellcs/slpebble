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
}

impl<'a> RawBuilder<'a> {
    fn new(puzzle: &'a Puzzle, extra_roots: &[u64], target_subset: Option<&[u64]>) -> Self {
        let mut raw = Self {
            puzzle,
            nodes: Vec::with_capacity(256),
            edges: Vec::with_capacity(512),
            val_to_idx: HashMap::with_capacity(256),
            seen_edges: HashSet::with_capacity(512),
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
            for node in &dag.nodes {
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
        if initial_nodes <= cfg.max_mine_nodes && cfg.max_mined_edges > 0 {
            mine_cross_edges(&mut raw, cfg.max_mined_edges, cfg.include_reverse_edges);
        }
        if cfg.enable_bridges
            && cfg.max_bridge_nodes > 0
            && raw.nodes.len() <= 2_000
            && raw.nodes.len() >= 2
        {
            mine_one_node_bridges(&mut raw, cfg.max_bridge_nodes);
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
                    return None;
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
}

/// Mines pairwise cross-candidate edges without costly integer factorization using sorted early-exit loops.
fn mine_cross_edges(raw: &mut RawBuilder<'_>, max_mined: usize, include_reverse: bool) {
    let mut vals: Vec<u64> = raw.nodes.iter().map(|n| n.val).collect();
    vals.sort_unstable();
    vals.dedup();
    let n = vals.len();
    let vl = raw.puzzle.value_limit;
    let vl128 = u128::from(vl);
    let mut added = 0usize;
    let pair_cap = n.min(2_500);
    let mut checks = 0usize;
    let max_checks = 2_000_000usize;

    // 1. Sorted Add / Sub loop with early break when `a + b > value_limit`.
    for ia in 0..pair_cap {
        let a = vals[ia];
        for &b in &vals[ia..pair_cap] {
            if added >= max_mined || checks >= max_checks {
                return;
            }
            checks += 1;
            let Some(s) = a.checked_add(b) else {
                break;
            };
            if s > vl {
                break;
            }
            if raw.val_to_idx.contains_key(&s) {
                if raw.try_add_edge(Op::Add, a, b, s, "mined_add") {
                    added += 1;
                }
                if include_reverse && added < max_mined {
                    if raw.try_add_edge(Op::Sub, s, a, b, "mined_sub") {
                        added += 1;
                    }
                    if added < max_mined
                        && a != b
                        && raw.try_add_edge(Op::Sub, s, b, a, "mined_sub")
                    {
                        added += 1;
                    }
                }
            }
        }
    }

    // 2. Sorted Mul / exact Div inverse loop with early break when `a * b > value_limit`.
    for ia in 0..pair_cap {
        let a = vals[ia];
        if a <= 1 {
            continue;
        }
        let a128 = u128::from(a);
        if a128 * a128 > vl128 {
            break;
        }
        for &b in &vals[ia..pair_cap] {
            if added >= max_mined || checks >= max_checks {
                return;
            }
            checks += 1;
            let p128 = a128 * u128::from(b);
            if p128 > vl128 {
                break;
            }
            let p = p128 as u64;
            if raw.val_to_idx.contains_key(&p) {
                if raw.try_add_edge(Op::Mul, a, b, p, "mined_mul") {
                    added += 1;
                }
                if include_reverse && added < max_mined {
                    if raw.try_add_edge(Op::Div, p, a, b, "mined_div") {
                        added += 1;
                    }
                    if added < max_mined
                        && a != b
                        && raw.try_add_edge(Op::Div, p, b, a, "mined_div")
                    {
                        added += 1;
                    }
                }
            }
        }
    }
}

struct BridgeHit {
    votes: usize,
    z: u64,
    prod_op: Op,
    pa: u64,
    pb: u64,
    consumers: Vec<(Op, u64, u64, u64)>,
}

fn mine_one_node_bridges(raw: &mut RawBuilder<'_>, max_bridges: usize) {
    let vl = raw.puzzle.value_limit;
    let is_tight = raw.puzzle.is_tight();

    let mut non_roots: Vec<u64> = raw
        .nodes
        .iter()
        .filter(|n| !n.is_root)
        .map(|n| n.val)
        .collect();
    non_roots.sort_unstable();
    non_roots.dedup();

    let mut seeds: Vec<u64> = raw
        .nodes
        .iter()
        .filter(|n| n.is_root)
        .map(|n| n.val)
        .collect();
    seeds.extend(
        non_roots
            .iter()
            .copied()
            .take(160usize.saturating_sub(seeds.len())),
    );
    seeds.sort_unstable();
    seeds.dedup();

    let mut b1_votes: HashMap<u64, Vec<(Op, u64, u64, u64)>> = HashMap::new();
    for &w in non_roots.iter().take(160) {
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
            if p > 1 && w % p == 0 {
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
        }
    }

    if b1_votes.is_empty() {
        return;
    }

    let mut bridge_hits: Vec<BridgeHit> = Vec::new();
    for (ia, &a) in seeds.iter().enumerate() {
        for &b in &seeds[ia..] {
            for op in ALL_OPS {
                if let Some(z) = checked_apply(op, a, b, vl)
                    && let Some(consumers) = b1_votes.get(&z)
                    && consumers.len() >= 2
                {
                    bridge_hits.push(BridgeHit {
                        votes: consumers.len(),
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
                    && let Some(consumers) = b1_votes.get(&z)
                    && consumers.len() >= 2
                {
                    bridge_hits.push(BridgeHit {
                        votes: consumers.len(),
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
        val_to_node,
        edge_lookup,
    }
}
