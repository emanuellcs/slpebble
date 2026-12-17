//! Canonical SSA Value-DAG representation, DCE/GVN/root-dominance passes, and Zobrist hashing.

use core::cmp::Reverse;
use std::collections::BinaryHeap;

use hashbrown::{HashMap, HashSet};

use crate::arith::checked_apply;
use crate::types::{NodeId, Op, Puzzle, Reg, VerifyError};
use crate::zobrist;

/// Internal topological tie-break key used by `compact_subset`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ReadyKey {
    is_op: u8,
    val: u64,
    op_code: u8,
    orig_idx: usize,
}

/// Target representation for GVN/CSE node unification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum MergeTarget {
    Existing(usize),
    NewRoot(Reg),
}

/// Single SSA node inside a [`ValueDag`] arena.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct Node {
    /// Positive integer value represented by this node.
    pub val: u64,
    /// Root register binding or arithmetic operation.
    pub kind: NodeKind,
}

/// Discriminator for a [`ValueDag`] node.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub enum NodeKind {
    /// Initial value bound to starting register `reg`.
    Root { reg: Reg },
    /// Computed arithmetic value from two strictly earlier operand nodes.
    Op { op: Op, left: NodeId, right: NodeId },
}

/// Value-DAG in topological order (`nodes[id]` defines node `id`).
#[derive(
    Clone, Debug, Default, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct ValueDag {
    /// Arena of root and operation nodes in topological order.
    pub nodes: Vec<Node>,
    /// True when Tier 2B rematerialization (or lifted code) retains duplicate computed values.
    pub multi_instance: bool,
    /// Order-independent Zobrist XOR fingerprint over distinct computed values.
    pub value_hash: u64,
    /// Order-independent structural hash over canonical computed edges.
    pub edge_hash: u64,
}

impl ValueDag {
    /// Creates an empty `ValueDag`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            multi_instance: false,
            value_hash: 0,
            edge_hash: 0,
        }
    }

    /// Initializes a `ValueDag` pre-populated with deduplicated roots from `puzzle.starting_values`.
    #[must_use]
    pub fn with_roots(puzzle: &Puzzle) -> (Self, HashMap<u64, NodeId>) {
        let mut dag = Self::new();
        let mut root_map = HashMap::new();
        for (idx, &val) in puzzle.starting_values.iter().enumerate() {
            if root_map.contains_key(&val) {
                continue;
            }
            if let Ok(idx_u8) = u8::try_from(idx)
                && let Ok(reg) = Reg::new(idx_u8)
            {
                let id = dag.push_root(val, reg);
                root_map.insert(val, id);
            }
        }
        (dag, root_map)
    }

    /// Appends a root node and returns its [`NodeId`].
    pub fn push_root(&mut self, val: u64, reg: Reg) -> NodeId {
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(Node {
            val,
            kind: NodeKind::Root { reg },
        });
        id
    }

    /// Appends an arithmetic operation node (canonicalizing commutative operand order) and returns its [`NodeId`].
    pub fn push_op(&mut self, val: u64, op: Op, left: NodeId, right: NodeId) -> NodeId {
        let (l, r) = self.canonical_operands(op, left, right);
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(Node {
            val,
            kind: NodeKind::Op {
                op,
                left: l,
                right: r,
            },
        });
        id
    }

    /// Returns the number of computed arithmetic operations (`NodeKind::Op`), excluding initial roots.
    #[must_use]
    pub fn op_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| matches!(n.kind, NodeKind::Op { .. }))
            .count()
    }

    /// Returns the sum of bit-lengths across all computed operation nodes.
    #[must_use]
    pub fn bit_sum(&self) -> u64 {
        self.nodes
            .iter()
            .filter_map(|n| match n.kind {
                NodeKind::Op { .. } => Some(u64::from(64 - n.val.leading_zeros())),
                NodeKind::Root { .. } => None,
            })
            .sum()
    }

    /// Returns the set of distinct computed operation values (for archive Jaccard distance).
    #[must_use]
    pub fn distinct_op_values(&self) -> HashSet<u64> {
        let mut set = HashSet::new();
        for n in &self.nodes {
            if matches!(n.kind, NodeKind::Op { .. }) {
                set.insert(n.val);
            }
        }
        set
    }

    /// Computes Jaccard similarity of computed intermediate/target value sets between two DAGs.
    #[must_use]
    pub fn value_jaccard(&self, other: &Self) -> f64 {
        let a = self.distinct_op_values();
        let b = other.distinct_op_values();
        if a.is_empty() && b.is_empty() {
            return 1.0;
        }
        let inter = a.intersection(&b).count();
        let union = a.len() + b.len() - inter;
        if union == 0 {
            1.0
        } else {
            inter as f64 / union as f64
        }
    }

    /// Recomputes `multi_instance`, `value_hash`, and `edge_hash` from current nodes.
    pub fn recompute_hashes(&mut self) {
        let mut root_vals = HashSet::new();
        for n in &self.nodes {
            if matches!(n.kind, NodeKind::Root { .. }) {
                root_vals.insert(n.val);
            }
        }
        let mut seen_vals = HashSet::new();
        let mut v_hash = 0u64;
        let mut e_hash = 0u64;
        let mut has_dup = false;

        for n in &self.nodes {
            if let NodeKind::Op { op, left, right } = n.kind {
                if seen_vals.insert(n.val) {
                    v_hash ^= zobrist::value_token(n.val);
                    if root_vals.contains(&n.val) {
                        has_dup = true;
                    }
                } else {
                    has_dup = true;
                }
                let lv = self.nodes[left.index()].val;
                let rv = self.nodes[right.index()].val;
                e_hash = e_hash.wrapping_add(zobrist::edge_token(op, lv, rv));
            }
        }
        self.multi_instance = has_dup;
        self.value_hash = v_hash;
        self.edge_hash = e_hash;
    }

    /// Runs lossless canonicalization: fixed-point DCE, plus GVN/CSE and root-dominance when `!multi_instance`.
    ///
    /// When `multi_instance` is true (e.g., after Tier 2B rematerialization), GVN/CSE and
    /// root-dominance are skipped so existing register splits are preserved; use
    /// [`ValueDag::canonicalize_with_guard`] when a pebbling oracle is available.
    pub fn canonicalize(&mut self, puzzle: &Puzzle) -> Result<(), VerifyError> {
        self.canonicalize_inner(puzzle, None)
    }

    /// Canonicalizes the DAG while guarding every GVN/CSE merge and root-dominance rewrite
    /// with `is_feasible`, ensuring multi-instance register splits are merged only when safe.
    pub fn canonicalize_with_guard<F>(
        &mut self,
        puzzle: &Puzzle,
        is_feasible: F,
    ) -> Result<(), VerifyError>
    where
        F: Fn(&Self) -> bool,
    {
        self.canonicalize_inner(puzzle, Some(&is_feasible))
    }

    fn canonical_operands(&self, op: Op, left: NodeId, right: NodeId) -> (NodeId, NodeId) {
        if op.is_commutative() {
            let lv = self.nodes[left.index()].val;
            let rv = self.nodes[right.index()].val;
            if (lv, left.0) > (rv, right.0) {
                return (right, left);
            }
        }
        (left, right)
    }

    fn canonicalize_inner(
        &mut self,
        puzzle: &Puzzle,
        guard: Option<&dyn Fn(&Self) -> bool>,
    ) -> Result<(), VerifyError> {
        let was_multi = self.multi_instance;
        self.normalize_roots_and_ops(puzzle);
        self.dce_and_compact(puzzle)?;

        let run_cse_and_dom = guard.is_some() || !was_multi;
        if run_cse_and_dom {
            loop {
                let prev_ops = self.op_count();
                let prev_nodes = self.nodes.len();
                let prev_hash = self.edge_hash;
                self.cse_pass(puzzle, guard)?;
                self.root_dominance_pass(puzzle, guard)?;
                if self.op_count() == prev_ops
                    && self.nodes.len() == prev_nodes
                    && self.edge_hash == prev_hash
                {
                    break;
                }
            }
        }

        self.recompute_hashes();
        Ok(())
    }

    /// Deduplicates `starting_values` onto the lowest register slot and normalizes commutative ops.
    fn normalize_roots_and_ops(&mut self, puzzle: &Puzzle) {
        let mut val_to_min_reg: HashMap<u64, Reg> = HashMap::new();
        for (idx, &val) in puzzle.starting_values.iter().enumerate() {
            if let Ok(idx_u8) = u8::try_from(idx)
                && let Ok(reg) = Reg::new(idx_u8)
            {
                val_to_min_reg.entry(val).or_insert(reg);
            }
        }

        let mut canonical_root: HashMap<Reg, NodeId> = HashMap::new();
        let mut remap: Vec<NodeId> = Vec::with_capacity(self.nodes.len());

        for idx in 0..self.nodes.len() {
            let node = self.nodes[idx];
            match node.kind {
                NodeKind::Root { reg } => {
                    let min_reg = val_to_min_reg.get(&node.val).copied().unwrap_or(reg);
                    if let Some(&first_id) = canonical_root.get(&min_reg) {
                        remap.push(first_id);
                    } else {
                        self.nodes[idx].kind = NodeKind::Root { reg: min_reg };
                        let id = NodeId(idx as u32);
                        canonical_root.insert(min_reg, id);
                        remap.push(id);
                    }
                }
                NodeKind::Op { op, left, right } => {
                    let nl = remap[left.index()];
                    let nr = remap[right.index()];
                    let (cl, cr) = self.canonical_operands(op, nl, nr);
                    self.nodes[idx].kind = NodeKind::Op {
                        op,
                        left: cl,
                        right: cr,
                    };
                    remap.push(NodeId(idx as u32));
                }
            }
        }
    }

    /// Eliminates unreachable nodes relative to `targets \ starting_values` and compacts into canonical topological order.
    fn dce_and_compact(&mut self, puzzle: &Puzzle) -> Result<(), VerifyError> {
        let n = self.nodes.len();
        let req_targets = puzzle.required_targets();
        if req_targets.is_empty() {
            self.nodes.clear();
            self.recompute_hashes();
            return Ok(());
        }

        let mut val_to_nodes: HashMap<u64, Vec<usize>> = HashMap::new();
        for (idx, node) in self.nodes.iter().enumerate() {
            val_to_nodes.entry(node.val).or_default().push(idx);
        }

        // Order targets with fewest candidate definitions first so shared nodes are preferred.
        let mut ordered_targets = req_targets;
        ordered_targets.sort_by_key(|t| (val_to_nodes.get(t).map_or(0, Vec::len), *t));

        let mut live = vec![false; n];
        let mut stack = Vec::new();
        let mut anc_counts: Option<Vec<usize>> = None;

        for target in ordered_targets {
            let candidates = val_to_nodes
                .get(&target)
                .ok_or_else(|| VerifyError::UncoveredTargets(vec![target]))?;

            let best_idx = if candidates.len() == 1 {
                candidates[0]
            } else if let Some(&already_live) = candidates.iter().find(|&&c| live[c]) {
                already_live
            } else {
                let anc = anc_counts.get_or_insert_with(|| self.compute_ancestor_op_counts());
                let mut best = candidates[0];
                let mut best_cost = (usize::MAX, usize::MAX);
                for &cand in candidates {
                    let cost = self.count_unmarked_op_ancestors(cand, &live);
                    if (cost.0, anc[cand], cost.1, cand)
                        < (best_cost.0, anc[best], best_cost.1, best)
                    {
                        best_cost = cost;
                        best = cand;
                    }
                }
                best
            };

            if !live[best_idx] {
                live[best_idx] = true;
                stack.push(best_idx);
                while let Some(cur) = stack.pop() {
                    if let NodeKind::Op { left, right, .. } = self.nodes[cur].kind {
                        for dep in [left.index(), right.index()] {
                            if !live[dep] {
                                live[dep] = true;
                                stack.push(dep);
                            }
                        }
                    }
                }
            }
        }

        self.compact_subset(&live)
    }

    /// Returns `(unmarked_op_ancestors, unmarked_root_ancestors)` reachable from `start`.
    fn count_unmarked_op_ancestors(&self, start: usize, live: &[bool]) -> (usize, usize) {
        if live[start] {
            return (0, 0);
        }
        let mut seen = HashSet::new();
        let mut stack = vec![start];
        let mut op_count = 0usize;
        let mut root_count = 0usize;
        while let Some(cur) = stack.pop() {
            if live[cur] || !seen.insert(cur) {
                continue;
            }
            match self.nodes[cur].kind {
                NodeKind::Root { .. } => root_count += 1,
                NodeKind::Op { left, right, .. } => {
                    op_count += 1;
                    stack.push(left.index());
                    stack.push(right.index());
                }
            }
        }
        (op_count, root_count)
    }

    fn compact_subset(&mut self, live: &[bool]) -> Result<(), VerifyError> {
        let n = self.nodes.len();
        let mut in_deg = vec![0u32; n];
        let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];

        for (idx, node) in self.nodes.iter().enumerate() {
            if !live[idx] {
                continue;
            }
            if let NodeKind::Op { left, right, .. } = node.kind {
                let l = left.index();
                let r = right.index();
                consumers[l].push(idx);
                in_deg[idx] += 1;
                if r != l {
                    consumers[r].push(idx);
                    in_deg[idx] += 1;
                }
            }
        }

        let make_key = |idx: usize, nodes: &[Node]| -> ReadyKey {
            let node = nodes[idx];
            match node.kind {
                NodeKind::Root { reg } => ReadyKey {
                    is_op: 0,
                    val: u64::from(reg.raw()),
                    op_code: 0,
                    orig_idx: idx,
                },
                NodeKind::Op { op, .. } => ReadyKey {
                    is_op: 1,
                    val: node.val,
                    op_code: op as u8,
                    orig_idx: idx,
                },
            }
        };

        let mut heap = BinaryHeap::new();
        for (idx, &is_live) in live.iter().enumerate() {
            if is_live && in_deg[idx] == 0 {
                heap.push(Reverse(make_key(idx, &self.nodes)));
            }
        }

        let mut new_nodes: Vec<Node> = Vec::with_capacity(live.iter().filter(|&&b| b).count());
        let mut old_to_new: Vec<Option<NodeId>> = vec![None; n];

        while let Some(Reverse(key)) = heap.pop() {
            let idx = key.orig_idx;
            let orig = self.nodes[idx];
            let new_id = NodeId(new_nodes.len() as u32);
            let mapped = match orig.kind {
                NodeKind::Root { reg } => Node {
                    val: orig.val,
                    kind: NodeKind::Root { reg },
                },
                NodeKind::Op { op, left, right } => {
                    let nl = old_to_new[left.index()].ok_or(VerifyError::NonTopologicalDag {
                        node: idx as u32,
                        operand: left.0,
                    })?;
                    let nr = old_to_new[right.index()].ok_or(VerifyError::NonTopologicalDag {
                        node: idx as u32,
                        operand: right.0,
                    })?;
                    let (cl, cr) = if op.is_commutative() {
                        let lv = new_nodes[nl.index()].val;
                        let rv = new_nodes[nr.index()].val;
                        if (lv, nl.0) > (rv, nr.0) {
                            (nr, nl)
                        } else {
                            (nl, nr)
                        }
                    } else {
                        (nl, nr)
                    };
                    Node {
                        val: orig.val,
                        kind: NodeKind::Op {
                            op,
                            left: cl,
                            right: cr,
                        },
                    }
                }
            };
            new_nodes.push(mapped);
            old_to_new[idx] = Some(new_id);

            for &cons in &consumers[idx] {
                in_deg[cons] -= 1;
                if in_deg[cons] == 0 {
                    heap.push(Reverse(make_key(cons, &self.nodes)));
                }
            }
        }

        let expected = live.iter().filter(|&&b| b).count();
        if new_nodes.len() != expected {
            return Err(VerifyError::NonTopologicalDag {
                node: 0,
                operand: 0,
            });
        }

        self.nodes = new_nodes;
        self.recompute_hashes();
        Ok(())
    }

    /// Computes exact inclusive ancestor `Op` node count per node (roots count as 0).
    fn compute_ancestor_op_counts(&self) -> Vec<usize> {
        let n = self.nodes.len();
        let mut op_idx_of = vec![usize::MAX; n];
        let mut op_count = 0usize;
        for (i, node) in self.nodes.iter().enumerate() {
            if matches!(node.kind, NodeKind::Op { .. }) {
                op_idx_of[i] = op_count;
                op_count += 1;
            }
        }
        let mut counts = vec![0usize; n];
        if op_count == 0 {
            return counts;
        }

        let words = op_count.div_ceil(64);
        let mut bitsets = vec![0u64; op_count * words];

        for (i, node) in self.nodes.iter().enumerate() {
            if let NodeKind::Op { left, right, .. } = node.kind {
                let oi = op_idx_of[i];
                let base = oi * words;
                bitsets[base + (oi >> 6)] |= 1u64 << (oi & 63);
                let lo = op_idx_of[left.index()];
                if lo != usize::MAX {
                    let l_base = lo * words;
                    for w in 0..words {
                        bitsets[base + w] |= bitsets[l_base + w];
                    }
                }
                let ro = op_idx_of[right.index()];
                if ro != usize::MAX && ro != lo {
                    let r_base = ro * words;
                    for w in 0..words {
                        bitsets[base + w] |= bitsets[r_base + w];
                    }
                }
                let ones: u32 = bitsets[base..base + words]
                    .iter()
                    .map(|w| w.count_ones())
                    .sum();
                counts[i] = ones as usize;
            }
        }
        counts
    }

    /// Unifies nodes computing identical integers onto minimum-ancestor-cone representatives,
    /// including replacing `Op` nodes that recompute a `starting_values` root.
    fn cse_pass(
        &mut self,
        puzzle: &Puzzle,
        guard: Option<&dyn Fn(&Self) -> bool>,
    ) -> Result<(), VerifyError> {
        let mut start_min_reg: HashMap<u64, Reg> = HashMap::new();
        for (idx, &val) in puzzle.starting_values.iter().enumerate() {
            if let Ok(idx_u8) = u8::try_from(idx)
                && let Ok(reg) = Reg::new(idx_u8)
            {
                start_min_reg.entry(val).or_insert(reg);
            }
        }

        let mut visited_states: HashSet<(usize, usize, u64)> = HashSet::new();
        visited_states.insert((self.op_count(), self.nodes.len(), self.edge_hash));

        loop {
            let mut groups: HashMap<u64, Vec<usize>> = HashMap::new();
            let mut existing_root_by_val: HashMap<u64, usize> = HashMap::new();
            for (idx, node) in self.nodes.iter().enumerate() {
                groups.entry(node.val).or_default().push(idx);
                if matches!(node.kind, NodeKind::Root { .. }) {
                    existing_root_by_val.entry(node.val).or_insert(idx);
                }
            }

            let needs_anc = groups.values().any(|ids| ids.len() > 1);
            let has_new_root = groups.keys().any(|val| {
                start_min_reg.contains_key(val) && !existing_root_by_val.contains_key(val)
            });
            if !needs_anc && !has_new_root {
                break;
            }

            let anc = if needs_anc {
                Some(self.compute_ancestor_op_counts())
            } else {
                None
            };

            let mut sorted_groups: Vec<(u64, Vec<usize>)> = groups.into_iter().collect();
            sorted_groups.sort_unstable_by_key(|(val, _)| *val);

            let mut merges: Vec<(usize, MergeTarget)> = Vec::new();
            for (val, mut ids) in sorted_groups {
                if let Some(&reg) = start_min_reg.get(&val)
                    && !existing_root_by_val.contains_key(&val)
                {
                    for dup in ids {
                        merges.push((dup, MergeTarget::NewRoot(reg)));
                    }
                    continue;
                }
                if ids.len() <= 1 {
                    continue;
                }
                let anc_ref = anc.as_deref().unwrap_or(&[]);
                // Smaller Op-ancestor count guarantees `keep` cannot depend on `dup`.
                ids.sort_by_key(|&id| {
                    let is_op = usize::from(!matches!(self.nodes[id].kind, NodeKind::Root { .. }));
                    (is_op, anc_ref[id], id)
                });
                let keep = ids[0];
                for &dup in &ids[1..] {
                    merges.push((dup, MergeTarget::Existing(keep)));
                }
            }
            if merges.is_empty() {
                break;
            }
            merges.sort_unstable();

            let apply = |pairs: &[(usize, &MergeTarget)]| -> Result<Self, VerifyError> {
                let mut trial = self.clone();
                let mut redirect: Vec<NodeId> =
                    (0..self.nodes.len()).map(|i| NodeId(i as u32)).collect();
                let mut synth_roots: HashMap<Reg, NodeId> = HashMap::new();
                for &(dup, target) in pairs {
                    let keep_id = match *target {
                        MergeTarget::Existing(k) => NodeId(k as u32),
                        MergeTarget::NewRoot(reg) => {
                            if let Some(&id) = synth_roots.get(&reg) {
                                id
                            } else {
                                let val = puzzle.starting_values[reg.index()];
                                let id = trial.push_root(val, reg);
                                synth_roots.insert(reg, id);
                                id
                            }
                        }
                    };
                    redirect[dup] = keep_id;
                }

                for i in 0..trial.nodes.len() {
                    if let NodeKind::Op { op, left, right } = trial.nodes[i].kind {
                        let nl = redirect[left.index()];
                        let nr = redirect[right.index()];
                        let (cl, cr) = trial.canonical_operands(op, nl, nr);
                        trial.nodes[i].kind = NodeKind::Op {
                            op,
                            left: cl,
                            right: cr,
                        };
                    }
                }
                let mut all_live = vec![true; trial.nodes.len()];
                for &(dup, _) in pairs {
                    all_live[dup] = false;
                }
                trial.compact_subset(&all_live)?;
                trial.dce_and_compact(puzzle)?;
                Ok(trial)
            };

            let is_strict_progress = |trial: &Self, cur: &Self| -> bool {
                trial.op_count() < cur.op_count()
                    || (trial.op_count() == cur.op_count()
                        && (trial.nodes.len() < cur.nodes.len()
                            || (trial.edge_hash != cur.edge_hash && trial.nodes != cur.nodes)))
            };

            if let Some(check) = guard {
                let all_refs: Vec<(usize, &MergeTarget)> =
                    merges.iter().map(|(d, t)| (*d, t)).collect();
                if all_refs.len() > 1
                    && let Ok(trial) = apply(&all_refs)
                    && is_strict_progress(&trial, self)
                    && check(&trial)
                    && visited_states.insert((trial.op_count(), trial.nodes.len(), trial.edge_hash))
                {
                    *self = trial;
                    continue;
                }

                let mut progressed = false;
                for (dup, target) in &merges {
                    if let Ok(trial) = apply(&[(*dup, target)])
                        && is_strict_progress(&trial, self)
                        && check(&trial)
                        && visited_states.insert((
                            trial.op_count(),
                            trial.nodes.len(),
                            trial.edge_hash,
                        ))
                    {
                        *self = trial;
                        progressed = true;
                        break;
                    }
                }
                if !progressed {
                    break;
                }
            } else {
                let all_refs: Vec<(usize, &MergeTarget)> =
                    merges.iter().map(|(d, t)| (*d, t)).collect();
                let trial = apply(&all_refs)?;
                if !is_strict_progress(&trial, self)
                    || !visited_states.insert((
                        trial.op_count(),
                        trial.nodes.len(),
                        trial.edge_hash,
                    ))
                {
                    break;
                }
                *self = trial;
            }
        }
        Ok(())
    }

    /// Replaces `Op` nodes reachable in 1 step from `starting_values` whenever it strictly improves cost.
    fn root_dominance_pass(
        &mut self,
        puzzle: &Puzzle,
        guard: Option<&dyn Fn(&Self) -> bool>,
    ) -> Result<(), VerifyError> {
        let mut unique_starts: Vec<(Reg, u64)> = Vec::new();
        let mut seen_start_vals = HashSet::new();
        for (idx, &val) in puzzle.starting_values.iter().enumerate() {
            if seen_start_vals.insert(val)
                && let Ok(idx_u8) = u8::try_from(idx)
                && let Ok(reg) = Reg::new(idx_u8)
            {
                unique_starts.push((reg, val));
            }
        }
        if unique_starts.is_empty() {
            return Ok(());
        }

        let mut one_step: HashMap<u64, Vec<(Op, Reg, Reg)>> = HashMap::new();
        for &(ra, va) in &unique_starts {
            for &(rb, vb) in &unique_starts {
                for op in [Op::Add, Op::Sub, Op::Mul, Op::Div] {
                    if let Some(res) = checked_apply(op, va, vb, puzzle.value_limit) {
                        let (ca, cb) = if op.is_commutative() && ra > rb {
                            (rb, ra)
                        } else {
                            (ra, rb)
                        };
                        let entry = one_step.entry(res).or_default();
                        let cand = (op, ca, cb);
                        if !entry.contains(&cand) {
                            entry.push(cand);
                        }
                    }
                }
            }
        }
        if one_step.is_empty() {
            return Ok(());
        }

        loop {
            let mut live_roots_mask = 0u64;
            for node in &self.nodes {
                if let NodeKind::Root { reg } = node.kind {
                    live_roots_mask |= 1u64 << reg.index();
                }
            }

            let mut improved = false;
            for idx in 0..self.nodes.len() {
                let node = self.nodes[idx];
                let NodeKind::Op { left, right, .. } = node.kind else {
                    continue;
                };
                let already_root_pair =
                    matches!(self.nodes[left.index()].kind, NodeKind::Root { .. })
                        && matches!(self.nodes[right.index()].kind, NodeKind::Root { .. });
                if already_root_pair {
                    continue;
                }
                let Some(recipes) = one_step.get(&node.val) else {
                    continue;
                };

                let mut ranked = recipes.clone();
                ranked.sort_unstable_by_key(|&(op, ra, rb)| {
                    let add_a = u8::from((live_roots_mask & (1u64 << ra.index())) == 0);
                    let add_b = if ra == rb {
                        0
                    } else {
                        u8::from((live_roots_mask & (1u64 << rb.index())) == 0)
                    };
                    (
                        add_a + add_b,
                        u8::from(ra != rb),
                        op as u8,
                        ra.raw(),
                        rb.raw(),
                    )
                });

                for (op_r, ra, rb) in ranked {
                    let mut trial = self.clone();
                    let mut root_by_reg: HashMap<Reg, NodeId> = HashMap::new();
                    for (n_idx, n) in trial.nodes.iter().enumerate() {
                        if let NodeKind::Root { reg } = n.kind {
                            root_by_reg.insert(reg, NodeId(n_idx as u32));
                        }
                    }
                    let ensure_root = |r: Reg, d: &mut ValueDag, map: &mut HashMap<Reg, NodeId>| {
                        if let Some(&id) = map.get(&r) {
                            id
                        } else {
                            let id = d.push_root(puzzle.starting_values[r.index()], r);
                            map.insert(r, id);
                            id
                        }
                    };
                    let ida = ensure_root(ra, &mut trial, &mut root_by_reg);
                    let idb = ensure_root(rb, &mut trial, &mut root_by_reg);
                    let (cl, cr) = trial.canonical_operands(op_r, ida, idb);
                    trial.nodes[idx].kind = NodeKind::Op {
                        op: op_r,
                        left: cl,
                        right: cr,
                    };
                    let all_live = vec![true; trial.nodes.len()];
                    trial.compact_subset(&all_live)?;
                    trial.dce_and_compact(puzzle)?;

                    let better = trial.op_count() < self.op_count()
                        || (guard.is_some()
                            && trial.op_count() == self.op_count()
                            && trial.bit_sum() < self.bit_sum());
                    if !better {
                        continue;
                    }
                    if let Some(check) = guard
                        && !check(&trial)
                    {
                        continue;
                    }
                    *self = trial;
                    improved = true;
                    break;
                }
                if improved {
                    break;
                }
            }
            if !improved {
                break;
            }
        }

        Ok(())
    }
}
