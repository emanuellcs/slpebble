//! Value-set triple annealing (`triwalk`) with O(triples) forward BFS reachability,
//! implicit unit handling, LIFO trial rollback, and pluggable deep-rebuild hooks.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use hashbrown::{HashMap, HashSet};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use slpebble_core::{
    CandidateDag, MAX_INSTRUCTIONS, MAX_REGS, Op, Puzzle, ValueDag, checked_apply, verify_dag,
    verify_program,
};
use slpebble_mitm_cpu::{MitmConfig, PathStep, U64BuildHasher, build_frontiers, search_target};
use slpebble_pebble::{
    DEFAULT_MAX_SPLITS, OrderEval, PebbleResult, canonicalize_pebble_safe,
    eval_tier1a_best_unchecked, eval_tier1a_or_1b_best_unchecked, rematerialize_bottleneck,
};

use crate::context::{LnsWorkspace, find_one_step_in_context, select_subpool};

/// Candidate replacement step sequence emitted by a [`DeepRebuildHook`].
#[derive(Clone, Debug)]
pub struct DeepRebuildCandidate {
    /// Forward-ordered arithmetic steps reconstructing the target value from `v_keep`.
    pub steps: Vec<PathStep>,
}

/// Optional accelerator hook (e.g., GPU `(2,2)` lateral split and Horner chain search)
/// invoked by `triwalk` during `k`-to-`m` cone rebuild moves.
pub trait DeepRebuildHook: Send + Sync {
    /// Returns `true` when backed by an offloaded accelerator (such as CUDA) that can run on every deep cone.
    fn is_accelerated(&self) -> bool {
        false
    }

    /// Searches for up to `max_steps`-op paths reaching `target` from `v_keep` under `value_limit`.
    fn rebuild_value(
        &self,
        v_keep: &[u64],
        target: u64,
        value_limit: u64,
        max_steps: usize,
    ) -> Vec<DeepRebuildCandidate>;
}

/// Configuration controlling value-set triple simulated annealing.
#[derive(Clone, Debug)]
pub struct TriwalkConfig {
    /// Wall-clock time limit in seconds.
    pub time_limit_secs: f64,
    /// Maximum annealing move proposals before stopping.
    pub max_steps: usize,
    /// Initial geometric probability of accepting a `+1` op uphill move.
    pub p_up_start: f64,
    /// Final geometric probability of accepting a `+1` op uphill move.
    pub p_up_end: f64,
    /// Periodic 48-register scheduling check interval (in accepted moves) when `cur_ops <= best`.
    pub schedule_check_every: usize,
    /// Enable register-aware energy using Bonoron `reg_cost` and bottleneck repair.
    pub reg_aware: bool,
    /// Maximum temporary register overflow above `MAX_REGS` permitted during annealing.
    pub max_overflow: usize,
    /// Base penalty weight on `reg_cost` inside the combined Metropolis energy.
    pub lambda_reg: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Optional external hard wall-clock deadline.
    pub deadline: Option<Instant>,
    /// Optional cooperative cancellation flag.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for TriwalkConfig {
    fn default() -> Self {
        Self {
            time_limit_secs: 0.8,
            max_steps: 4_000,
            p_up_start: 0.02,
            p_up_end: 0.0005,
            schedule_check_every: 32,
            reg_aware: true,
            max_overflow: 3,
            lambda_reg: 0.03,
            seed: 2026,
            deadline: None,
            cancel: None,
        }
    }
}

/// Verified outcome and telemetry produced by [`run_triwalk`].
#[derive(Clone, Debug)]
pub struct TriwalkOutcome {
    /// Best verified 48-register candidate observed (never worse than initial incumbent).
    pub best: CandidateDag,
    /// True when `best` strictly improved `(program.len(), peak_regs, bit_sum)`.
    pub improved: bool,
    /// Up to 4 distinct feasible DAGs discovered during the walk.
    pub elites: Vec<CandidateDag>,
    /// Total annealing moves attempted.
    pub steps_attempted: usize,
    /// Total moves accepted (improving, neutral, or uphill).
    pub moves_accepted: usize,
    /// Accepted `+1` op uphill transitions.
    pub uphill_accepted: usize,
    /// Count of 48-register pebbling feasibility checks executed.
    pub schedule_checks: usize,
    /// Count of pebbling checks that succeeded within 48 registers.
    pub schedule_feasible: usize,
    /// Count of accepted transitions moving from `<= 48` registers into `> 48` registers.
    pub overflow_excursions: usize,
    /// Count of accepted transitions repairing from `> 48` registers back to `<= 48` registers.
    pub overflow_repairs: usize,
    /// Count of strictly valid Tier 2B rematerialization rescues recorded.
    pub tier2b_rescues: usize,
    /// Minimum live non-root value-set op count observed during the walk (pre-pebbling).
    pub best_vset_ops: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TripleKind {
    Add,
    Mul,
}

#[derive(Clone, Copy, Debug)]
struct Triple {
    kind: TripleKind,
    a: usize,
    b: usize,
    c: usize,
    alive: bool,
}

#[derive(Clone, Copy, Debug)]
enum ReachEdge {
    ImplicitUnit,
    Op { op: Op, left: usize, right: usize },
}

/// Undo token returned by [`TriState::insert_val_trial`] for strict LIFO rollback.
#[derive(Clone, Copy, Debug)]
pub struct TrialUndo {
    val: u64,
    old_vals_len: usize,
    old_triples_len: usize,
}

/// Reusable scratch buffers for O(triples) forward BFS reachability and reverse-BFS DCE.
#[derive(Clone, Debug, Default)]
pub struct BfsScratch {
    reached: Vec<bool>,
    parent: Vec<Option<ReachEdge>>,
    queue: Vec<usize>,
    live: Vec<bool>,
    stack: Vec<usize>,
    skip_mark: Vec<bool>,
}

impl BfsScratch {
    fn ensure_len(&mut self, n: usize) {
        if self.reached.len() < n {
            self.reached.resize(n, false);
            self.parent.resize(n, None);
            self.live.resize(n, false);
            self.skip_mark.resize(n, false);
        }
    }
}

/// Unordered value-set + `{a, b, c}` arithmetic triple graph with LIFO trial rollback.
#[derive(Clone, Debug)]
pub struct TriState {
    value_limit: u64,
    roots: Vec<u64>,
    req_targets: Vec<u64>,
    vals: Vec<u64>,
    alive: Vec<bool>,
    is_root: Vec<bool>,
    is_target: Vec<bool>,
    val_to_idx: HashMap<u64, usize, U64BuildHasher>,
    triples: Vec<Triple>,
    adj: Vec<Vec<usize>>,
    dead_count: usize,
    has_root_one: bool,
}

impl TriState {
    /// Builds a [`TriState`] from a puzzle and starting `ValueDag`.
    #[must_use]
    pub fn from_dag(puzzle: &Puzzle, dag: &ValueDag) -> Self {
        let mut roots: Vec<u64> = puzzle
            .starting_values
            .iter()
            .copied()
            .filter(|&v| v > 0 && v <= puzzle.value_limit)
            .collect();
        roots.sort_unstable();
        roots.dedup();
        let req_targets = puzzle.required_targets();
        let has_root_one = roots.binary_search(&1).is_ok();

        let cap = roots.len() + dag.op_count() + 16;
        let mut st = Self {
            value_limit: puzzle.value_limit,
            roots: roots.clone(),
            req_targets,
            vals: Vec::with_capacity(cap),
            alive: Vec::with_capacity(cap),
            is_root: Vec::with_capacity(cap),
            is_target: Vec::with_capacity(cap),
            val_to_idx: HashMap::with_capacity_and_hasher(cap * 2, U64BuildHasher::default()),
            triples: Vec::with_capacity(cap * 8),
            adj: Vec::with_capacity(cap),
            dead_count: 0,
            has_root_one,
        };

        for r in roots {
            let _ = st.insert_node_internal(r, true);
        }
        for node in &dag.nodes {
            if !st.val_to_idx.contains_key(&node.val) {
                let _ = st.insert_node_internal(node.val, false);
            }
        }
        st
    }

    /// Number of triple relations currently allocated (including dead entries pending compaction).
    #[must_use]
    pub const fn triples_len(&self) -> usize {
        self.triples.len()
    }

    /// Returns the live triples as `(is_mul, a_val, b_val, c_val)` tuples for testing and auditing.
    #[must_use]
    pub fn live_triples_values(&self) -> Vec<(bool, u64, u64, u64)> {
        self.triples
            .iter()
            .filter(|t| t.alive)
            .map(|t| {
                (
                    t.kind == TripleKind::Mul,
                    self.vals[t.a],
                    self.vals[t.b],
                    self.vals[t.c],
                )
            })
            .collect()
    }

    /// Returns the currently alive value count (including roots).
    #[must_use]
    pub fn alive_val_count(&self) -> usize {
        self.val_to_idx.len()
    }

    /// Returns sorted snapshot of `(vals_len, live_triples_count, adj_edge_sum, map_len)` for rollback checks.
    #[must_use]
    pub fn structural_snapshot(&self) -> (usize, usize, usize, usize) {
        let adj_sum: usize = self.adj.iter().map(Vec::len).sum();
        (
            self.vals.len(),
            self.triples.len(),
            adj_sum,
            self.val_to_idx.len(),
        )
    }

    /// Attempts to insert `val` as a trial non-root value, returning an undo token for LIFO rollback.
    pub fn insert_val_trial(&mut self, val: u64) -> Option<TrialUndo> {
        if val == 0 || val > self.value_limit || self.val_to_idx.contains_key(&val) {
            return None;
        }
        let undo = TrialUndo {
            val,
            old_vals_len: self.vals.len(),
            old_triples_len: self.triples.len(),
        };
        let _ = self.insert_node_internal(val, false);
        Some(undo)
    }

    /// Reverts the most recent [`TrialUndo`] in strict LIFO order.
    pub fn rollback_trial(&mut self, undo: TrialUndo) {
        for ti in (undo.old_triples_len..self.triples.len()).rev() {
            let tr = self.triples[ti];
            let p_c = self.adj[tr.c].pop();
            debug_assert_eq!(p_c, Some(ti));
            if tr.b != tr.a {
                let p_b = self.adj[tr.b].pop();
                debug_assert_eq!(p_b, Some(ti));
            }
            let p_a = self.adj[tr.a].pop();
            debug_assert_eq!(p_a, Some(ti));
        }
        self.triples.truncate(undo.old_triples_len);
        self.val_to_idx.remove(&undo.val);
        self.vals.truncate(undo.old_vals_len);
        self.alive.truncate(undo.old_vals_len);
        self.is_root.truncate(undo.old_vals_len);
        self.is_target.truncate(undo.old_vals_len);
        self.adj.truncate(undo.old_vals_len);
    }

    fn push_triple(&mut self, kind: TripleKind, a: usize, b: usize, c: usize) {
        debug_assert!(self.vals[a] <= self.vals[b]);
        debug_assert!(c != a && c != b);
        let ti = self.triples.len();
        self.triples.push(Triple {
            kind,
            a,
            b,
            c,
            alive: true,
        });
        self.adj[a].push(ti);
        if b != a {
            self.adj[b].push(ti);
        }
        self.adj[c].push(ti);
    }

    fn insert_node_internal(&mut self, val: u64, is_root: bool) -> usize {
        let old_len = self.vals.len();
        let idx = old_len;
        let vl = self.value_limit;
        let vl128 = u128::from(vl);

        self.vals.push(val);
        self.alive.push(true);
        self.is_root.push(is_root);
        self.is_target
            .push(self.req_targets.binary_search(&val).is_ok());
        self.adj.push(Vec::new());
        self.val_to_idx.insert(val, idx);

        // Self-operand Add triples: val + val = 2*val and (val/2) + (val/2) = val.
        if let Some(s) = val.checked_add(val)
            && s <= vl
            && let Some(&si) = self.val_to_idx.get(&s)
            && si < old_len
            && self.alive[si]
        {
            self.push_triple(TripleKind::Add, idx, idx, si);
        }
        if val.is_multiple_of(2)
            && let Some(&hi) = self.val_to_idx.get(&(val / 2))
            && hi < old_len
            && self.alive[hi]
        {
            self.push_triple(TripleKind::Add, hi, hi, idx);
        }

        // Self-operand Mul triples (strictly excluding 1 * x = x).
        if val >= 2 {
            let val_wide = u128::from(val);
            if let Some(sq128) = val_wide.checked_mul(val_wide)
                && sq128 <= vl128
                && let Ok(sq) = u64::try_from(sq128)
                && let Some(&sqi) = self.val_to_idx.get(&sq)
                && sqi < old_len
                && self.alive[sqi]
            {
                self.push_triple(TripleKind::Mul, idx, idx, sqi);
            }
            let r = val.isqrt();
            if r >= 2
                && r * r == val
                && let Some(&ri) = self.val_to_idx.get(&r)
                && ri < old_len
                && self.alive[ri]
            {
                self.push_triple(TripleKind::Mul, ri, ri, idx);
            }
        }

        for x in 0..old_len {
            if !self.alive[x] {
                continue;
            }
            let xv = self.vals[x];

            // Add: val + xv = s and d + xv = val (with d < xv to avoid duplicates).
            if let Some(s) = val.checked_add(xv)
                && s <= vl
                && let Some(&si) = self.val_to_idx.get(&s)
                && si < old_len
                && self.alive[si]
            {
                let (a, b) = if val < xv { (idx, x) } else { (x, idx) };
                self.push_triple(TripleKind::Add, a, b, si);
            }
            if val > xv {
                let d = val - xv;
                if d < xv
                    && let Some(&di) = self.val_to_idx.get(&d)
                    && di < old_len
                    && self.alive[di]
                {
                    self.push_triple(TripleKind::Add, di, x, idx);
                }
            }

            // Mul: val * xv = p and q * xv = val (strictly >= 2 and q < xv).
            if val >= 2 && xv >= 2 {
                if let Some(p128) = u128::from(val).checked_mul(u128::from(xv))
                    && p128 <= vl128
                    && let Ok(p) = u64::try_from(p128)
                    && let Some(&pi) = self.val_to_idx.get(&p)
                    && pi < old_len
                    && self.alive[pi]
                {
                    let (a, b) = if val < xv { (idx, x) } else { (x, idx) };
                    self.push_triple(TripleKind::Mul, a, b, pi);
                }
                if val > xv && val.is_multiple_of(xv) {
                    let q = val / xv;
                    if q >= 2
                        && q < xv
                        && let Some(&qi) = self.val_to_idx.get(&q)
                        && qi < old_len
                        && self.alive[qi]
                    {
                        self.push_triple(TripleKind::Mul, qi, x, idx);
                    }
                }
            }
        }
        idx
    }

    /// Runs O(triples) forward BFS reachability from `S_0` (plus implicit `1 = r / r` when present),
    /// ignoring nodes in `skip`, and populates `scratch.live` via reverse-BFS DCE from required targets.
    /// Returns `Some(live_non_root_count)` when every required target is reachable.
    pub fn forward_bfs(&self, skip: &[usize], scratch: &mut BfsScratch) -> Option<usize> {
        let n = self.vals.len();
        scratch.ensure_len(n);
        scratch.reached[..n].fill(false);
        scratch.parent[..n].fill(None);
        scratch.queue.clear();
        for &s in skip {
            if s < n {
                scratch.skip_mark[s] = true;
            }
        }

        for i in 0..n {
            if self.alive[i] && self.is_root[i] && !scratch.skip_mark[i] {
                scratch.reached[i] = true;
                scratch.queue.push(i);
            }
        }

        // Implicit unit 1 = r / r does not bind 1 to any single removable non-root operand.
        if !self.has_root_one
            && !self.roots.is_empty()
            && let Some(&one_idx) = self.val_to_idx.get(&1)
            && self.alive[one_idx]
            && !scratch.skip_mark[one_idx]
            && !scratch.reached[one_idx]
        {
            scratch.reached[one_idx] = true;
            scratch.parent[one_idx] = Some(ReachEdge::ImplicitUnit);
            scratch.queue.push(one_idx);
        }

        let mut head = 0usize;
        while head < scratch.queue.len() {
            let u = scratch.queue[head];
            head += 1;
            for &ti in &self.adj[u] {
                let tr = self.triples[ti];
                if !tr.alive {
                    continue;
                }
                let (ta, tb, tc) = (tr.a, tr.b, tr.c);
                if !self.alive[ta]
                    || !self.alive[tb]
                    || !self.alive[tc]
                    || scratch.skip_mark[ta]
                    || scratch.skip_mark[tb]
                    || scratch.skip_mark[tc]
                {
                    continue;
                }
                let (fwd_op, rev_op) = match tr.kind {
                    TripleKind::Add => (Op::Add, Op::Sub),
                    TripleKind::Mul => (Op::Mul, Op::Div),
                };
                if scratch.reached[ta] && scratch.reached[tb] && !scratch.reached[tc] {
                    scratch.reached[tc] = true;
                    scratch.parent[tc] = Some(ReachEdge::Op {
                        op: fwd_op,
                        left: ta,
                        right: tb,
                    });
                    scratch.queue.push(tc);
                } else if ta != tb {
                    if scratch.reached[tc] && scratch.reached[tb] && !scratch.reached[ta] {
                        scratch.reached[ta] = true;
                        scratch.parent[ta] = Some(ReachEdge::Op {
                            op: rev_op,
                            left: tc,
                            right: tb,
                        });
                        scratch.queue.push(ta);
                    } else if scratch.reached[tc] && scratch.reached[ta] && !scratch.reached[tb] {
                        scratch.reached[tb] = true;
                        scratch.parent[tb] = Some(ReachEdge::Op {
                            op: rev_op,
                            left: tc,
                            right: ta,
                        });
                        scratch.queue.push(tb);
                    }
                }
            }
        }

        let mut all_ok = true;
        scratch.stack.clear();
        for &tv in &self.req_targets {
            if let Some(&ti) = self.val_to_idx.get(&tv)
                && self.alive[ti]
                && scratch.reached[ti]
            {
                if !self.is_root[ti] {
                    scratch.stack.push(ti);
                }
            } else {
                all_ok = false;
                break;
            }
        }

        for &s in skip {
            if s < n {
                scratch.skip_mark[s] = false;
            }
        }
        if !all_ok {
            return None;
        }

        scratch.live[..n].fill(false);
        let mut live_ops = 0usize;
        while let Some(v) = scratch.stack.pop() {
            if scratch.live[v] || self.is_root[v] {
                continue;
            }
            scratch.live[v] = true;
            live_ops += 1;
            if let Some(ReachEdge::Op { left, right, .. }) = scratch.parent[v] {
                if !self.is_root[left] && !scratch.live[left] {
                    scratch.stack.push(left);
                }
                if right != left && !self.is_root[right] && !scratch.live[right] {
                    scratch.stack.push(right);
                }
            }
        }
        Some(live_ops)
    }

    /// Commits removal of `skip` and all non-root values not marked in `live_mask[..self.vals.len()]`,
    /// compacting dense arrays once `dead_count >= 32`.
    pub fn commit_removals_and_prune(&mut self, skip: &[usize], live_mask: &[bool]) {
        let n = self.vals.len();
        let mut kill = vec![false; n];
        for &s in skip {
            if s < n && self.alive[s] && !self.is_root[s] {
                kill[s] = true;
            }
        }
        for i in 0..n {
            if self.alive[i] && !self.is_root[i] && !live_mask[i] {
                kill[i] = true;
            }
        }

        for i in 0..n {
            if !kill[i] {
                continue;
            }
            self.alive[i] = false;
            self.val_to_idx.remove(&self.vals[i]);
            self.dead_count += 1;
            for &ti in &self.adj[i] {
                self.triples[ti].alive = false;
            }
        }

        if self.dead_count >= 32 {
            self.compact();
        }
    }

    fn compact(&mut self) {
        let n = self.vals.len();
        let mut remap = vec![usize::MAX; n];
        let mut new_vals = Vec::with_capacity(self.val_to_idx.len() + 8);
        let mut new_root = Vec::with_capacity(self.val_to_idx.len() + 8);
        let mut new_target = Vec::with_capacity(self.val_to_idx.len() + 8);
        let mut new_map = HashMap::with_capacity_and_hasher(
            self.val_to_idx.len() * 2 + 8,
            U64BuildHasher::default(),
        );

        for i in 0..n {
            if self.alive[i] {
                let ni = new_vals.len();
                remap[i] = ni;
                new_vals.push(self.vals[i]);
                new_root.push(self.is_root[i]);
                new_target.push(self.is_target[i]);
                new_map.insert(self.vals[i], ni);
            }
        }

        let nn = new_vals.len();
        let mut new_triples = Vec::with_capacity(self.triples.len());
        let mut new_adj = vec![Vec::new(); nn];
        for tr in &self.triples {
            if !tr.alive {
                continue;
            }
            let a = remap[tr.a];
            let b = remap[tr.b];
            let c = remap[tr.c];
            if a == usize::MAX || b == usize::MAX || c == usize::MAX {
                continue;
            }
            let ti = new_triples.len();
            new_triples.push(Triple {
                kind: tr.kind,
                a,
                b,
                c,
                alive: true,
            });
            new_adj[a].push(ti);
            if b != a {
                new_adj[b].push(ti);
            }
            new_adj[c].push(ti);
        }

        self.vals = new_vals;
        self.alive = vec![true; nn];
        self.is_root = new_root;
        self.is_target = new_target;
        self.val_to_idx = new_map;
        self.triples = new_triples;
        self.adj = new_adj;
        self.dead_count = 0;
    }

    /// Reconstructs a strictly verified topological `ValueDag` from a successful `forward_bfs`.
    #[must_use]
    pub fn build_value_dag(&self, puzzle: &Puzzle, scratch: &BfsScratch) -> Option<ValueDag> {
        let (mut dag, mut val_to_node) = ValueDag::with_roots(puzzle);
        let n = self.vals.len();

        // Pick a live root already referenced by another live op for implicit 1 = r / r if needed.
        if !self.has_root_one
            && let Some(&one_idx) = self.val_to_idx.get(&1)
            && one_idx < n
            && self.alive[one_idx]
            && scratch.live[one_idx]
            && matches!(scratch.parent[one_idx], Some(ReachEdge::ImplicitUnit))
        {
            let mut chosen_root_val = *self.roots.first()?;
            'find_ref: for &v in &scratch.queue {
                if v != one_idx
                    && scratch.live[v]
                    && let Some(ReachEdge::Op { left, right, .. }) = scratch.parent[v]
                {
                    if self.is_root[left] {
                        chosen_root_val = self.vals[left];
                        break 'find_ref;
                    }
                    if self.is_root[right] {
                        chosen_root_val = self.vals[right];
                        break 'find_ref;
                    }
                }
            }
            let r_id = *val_to_node.get(&chosen_root_val)?;
            let id_one = dag.push_op(1, Op::Div, r_id, r_id);
            val_to_node.insert(1, id_one);
        }

        for &v in &scratch.queue {
            if self.is_root[v] || !scratch.live[v] {
                continue;
            }
            let Some(ReachEdge::Op { op, left, right }) = scratch.parent[v] else {
                continue;
            };
            let lv = self.vals[left];
            let rv = self.vals[right];
            let out_v = self.vals[v];
            if checked_apply(op, lv, rv, puzzle.value_limit) != Some(out_v) {
                return None;
            }
            let &li = val_to_node.get(&lv)?;
            let &ri = val_to_node.get(&rv)?;
            if !val_to_node.contains_key(&out_v) {
                let id = dag.push_op(out_v, op, li, ri);
                val_to_node.insert(out_v, id);
            }
        }
        dag.recompute_hashes();
        Some(dag)
    }

    fn removable_live_nodes(&self, live_mask: &[bool]) -> Vec<usize> {
        let n = self.vals.len();
        (0..n)
            .filter(|&i| self.alive[i] && !self.is_root[i] && !self.is_target[i] && live_mask[i])
            .collect()
    }

    fn reached_values(&self, reached: &[bool]) -> Vec<u64> {
        let n = self.vals.len();
        let mut out = Vec::with_capacity(self.val_to_idx.len());
        for i in 0..n {
            if self.alive[i] && reached[i] {
                out.push(self.vals[i]);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    fn live_values_except(&self, skip: &[usize], live_mask: &[bool]) -> Vec<u64> {
        let n = self.vals.len();
        let mut out = Vec::with_capacity(self.val_to_idx.len());
        for i in 0..n {
            if self.alive[i] && (self.is_root[i] || live_mask[i]) && !skip.contains(&i) {
                out.push(self.vals[i]);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    fn live_bit_sum(&self, live_mask: &[bool]) -> u64 {
        let n = self.vals.len();
        let mut sum = 0u64;
        for i in 0..n {
            if self.alive[i] && !self.is_root[i] && live_mask[i] {
                sum += u64::from(64 - self.vals[i].leading_zeros());
            }
        }
        sum
    }
}

fn is_in_e1(val: u64, r_vals: &[u64], r_set: &HashSet<u64, U64BuildHasher>, vl: u64) -> bool {
    if val == 0 || val > vl {
        return false;
    }
    if r_set.contains(&val) {
        return true;
    }
    let vl128 = u128::from(vl);
    for &x in r_vals {
        if val > x && r_set.contains(&(val - x)) {
            return true;
        }
        if let Some(s) = val.checked_add(x)
            && s <= vl
            && r_set.contains(&s)
        {
            return true;
        }
        if x >= 2 && val.is_multiple_of(x) && r_set.contains(&(val / x)) {
            return true;
        }
        if x >= 2
            && let Some(p128) = u128::from(val).checked_mul(u128::from(x))
            && p128 <= vl128
            && let Ok(p) = u64::try_from(p128)
            && r_set.contains(&p)
        {
            return true;
        }
    }
    false
}

fn find_one_op_into_r(
    val: u64,
    r_vals: &[u64],
    r_set: &HashSet<u64, U64BuildHasher>,
    vl: u64,
) -> Option<PathStep> {
    find_one_step_in_context(r_set, r_vals, val, vl)
}

fn collect_b1_votes(
    frontier: &[u64],
    r_vals: &[u64],
    r_set: &HashSet<u64, U64BuildHasher>,
    vl: u64,
    max_out: usize,
) -> Vec<u64> {
    let mut votes: HashMap<u64, u32, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(256, U64BuildHasher::default());
    let vl128 = u128::from(vl);
    let mut bump = |cand: u64| {
        if cand >= 1 && cand <= vl && !r_set.contains(&cand) {
            *votes.entry(cand).or_insert(0) += 1;
        }
    };
    for &x in frontier {
        if x >= 4 {
            let sr = x.isqrt();
            if sr * sr == x {
                bump(sr);
            }
        }
        if x >= 2 && x.is_multiple_of(2) {
            bump(x / 2);
        }
        for &r in r_vals {
            if x > r {
                bump(x - r);
            }
            if r > x {
                bump(r - x);
            }
            if let Some(s) = x.checked_add(r)
                && s <= vl
            {
                bump(s);
            }
            if r >= 2 && x.is_multiple_of(r) {
                bump(x / r);
            }
            if r >= 2
                && let Some(p128) = u128::from(x).checked_mul(u128::from(r))
                && p128 <= vl128
                && let Ok(p) = u64::try_from(p128)
            {
                bump(p);
            }
            if x >= 2 && r > x && r.is_multiple_of(x) {
                bump(r / x);
            }
        }
    }
    let mut ranked: Vec<(u32, u64)> = votes.into_iter().map(|(v, c)| (c, v)).collect();
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.truncate(max_out);
    ranked.into_iter().map(|(_, v)| v).collect()
}

fn find_bridge_for_w2(
    w2: u64,
    r_vals: &[u64],
    r_set: &HashSet<u64, U64BuildHasher>,
    vl: u64,
) -> Option<u64> {
    let vl128 = u128::from(vl);
    for &r in r_vals {
        if w2 > r {
            let w1 = w2 - r;
            if w1 != w2 && !r_set.contains(&w1) && is_in_e1(w1, r_vals, r_set, vl) {
                return Some(w1);
            }
        }
        if let Some(w1) = w2.checked_add(r)
            && w1 <= vl
            && w1 != w2
            && !r_set.contains(&w1)
            && is_in_e1(w1, r_vals, r_set, vl)
        {
            return Some(w1);
        }
        if r > w2 {
            let w1 = r - w2;
            if w1 != w2 && !r_set.contains(&w1) && is_in_e1(w1, r_vals, r_set, vl) {
                return Some(w1);
            }
        }
        if r >= 2 && w2.is_multiple_of(r) {
            let w1 = w2 / r;
            if w1 != w2 && !r_set.contains(&w1) && is_in_e1(w1, r_vals, r_set, vl) {
                return Some(w1);
            }
        }
        if r >= 2
            && let Some(p128) = u128::from(w2).checked_mul(u128::from(r))
            && p128 <= vl128
            && let Ok(w1) = u64::try_from(p128)
            && w1 != w2
            && !r_set.contains(&w1)
            && is_in_e1(w1, r_vals, r_set, vl)
        {
            return Some(w1);
        }
    }
    // Check w2 = q * r +/- rem with q, r, rem in R via bridge w1 = q * r.
    let small_lim = r_vals.len().min(48);
    for &q in &r_vals[..small_lim] {
        if q < 2 {
            continue;
        }
        let q0 = w2 / q;
        for qcand in [q0, q0.saturating_add(1)] {
            if qcand < 2 {
                continue;
            }
            let Some(p128) = u128::from(q).checked_mul(u128::from(qcand)) else {
                continue;
            };
            if p128 > vl128 {
                continue;
            }
            let Ok(prod) = u64::try_from(p128) else {
                continue;
            };
            if r_set.contains(&prod) || prod == w2 {
                continue;
            }
            let rem = prod.abs_diff(w2);
            if rem > 0 && r_set.contains(&rem) && is_in_e1(prod, r_vals, r_set, vl) {
                return Some(prod);
            }
        }
    }
    None
}

const REG_TIGHT_PEAK_THRESHOLD: usize = 42;
const REG_TIGHT_OP_THRESHOLD: usize = 90;
const MAX_STUCK_OVERFLOW_STEPS: usize = 120;
const SWAP_REG_EVAL_LIMIT: usize = 4;

fn zero_order_eval(peak: usize) -> OrderEval {
    OrderEval {
        peak,
        worst_step: 0,
        worst_live: Vec::new(),
        overflow_steps: usize::from(peak > MAX_REGS),
        near_full_sum: peak.saturating_sub(46),
        r_step: Vec::new(),
    }
}

#[derive(Clone, Copy)]
struct AcceptCtx {
    max_overflow: usize,
    lambda_eff: f64,
    temp: f64,
    neutral_accept_prob: f64,
}

#[inline]
fn lambda_eff(cfg: &TriwalkConfig, prog: f64) -> f64 {
    if prog > 0.85 {
        cfg.lambda_reg * (1.0 + 2.0 * (prog - 0.85) / 0.15)
    } else {
        cfg.lambda_reg
    }
}

#[inline]
fn combined_energy(ops: usize, reg_cost: usize, lambda: f64) -> f64 {
    (ops as f64) + lambda * (reg_cost as f64)
}

#[derive(Clone, Copy)]
struct RegMetrics<'a> {
    ops: usize,
    eval: &'a OrderEval,
    bits: u64,
}

#[inline]
fn accept_reg_transition(
    old: RegMetrics<'_>,
    new: RegMetrics<'_>,
    ctx: AcceptCtx,
    rng: &mut Xoshiro256PlusPlus,
) -> (bool, bool) {
    if new.eval.peak > MAX_REGS + ctx.max_overflow {
        return (false, false);
    }
    let old_rc = old.eval.reg_cost();
    let new_rc = new.eval.reg_cost();
    if old_rc == 0 && new_rc == 0 {
        if new.ops < old.ops {
            return (true, false);
        }
        if new.ops == old.ops {
            let allow = new.bits <= old.bits
                || new.eval.peak < old.eval.peak
                || rng.random_bool(ctx.neutral_accept_prob);
            return (allow, false);
        }
        if new.ops == old.ops + 1 {
            let prob = (-1.0 / ctx.temp).exp().clamp(0.0, 1.0);
            return (rng.random_bool(prob), true);
        }
        return (false, false);
    }

    let delta_e = combined_energy(new.ops, new_rc, ctx.lambda_eff)
        - combined_energy(old.ops, old_rc, ctx.lambda_eff);
    if delta_e < -1e-9 {
        return (true, new.ops > old.ops);
    }
    if delta_e.abs() <= 1e-9 {
        let allow = new.eval.peak < old.eval.peak
            || new_rc < old_rc
            || (new_rc == old_rc
                && (new.bits <= old.bits || rng.random_bool(ctx.neutral_accept_prob)));
        return (allow, new.ops > old.ops);
    }
    let prob = (-delta_e / ctx.temp).exp().clamp(0.0, 1.0);
    (rng.random_bool(prob), new.ops > old.ops || delta_e > 0.0)
}

fn eval_walk_reg(
    puzzle: &Puzzle,
    st: &TriState,
    bfs: &BfsScratch,
    max_overflow: usize,
) -> Option<(OrderEval, Vec<u64>)> {
    let dag = st.build_value_dag(puzzle, bfs)?;
    let (_, mut ev) = eval_tier1a_best_unchecked(&dag).ok()?;
    let ceil = MAX_REGS + max_overflow;
    if ev.peak > ceil
        && ev.peak <= ceil + 4
        && let Ok((_, ev1b)) = eval_tier1a_or_1b_best_unchecked(&dag, 16)
        && (ev1b.peak, ev1b.overflow_steps, ev1b.reg_cost())
            < (ev.peak, ev.overflow_steps, ev.reg_cost())
    {
        ev = ev1b;
    }
    let worst_live_vals: Vec<u64> = ev
        .worst_live
        .iter()
        .map(|&id| dag.nodes[id.index()].val)
        .collect();
    Some((ev, worst_live_vals))
}

struct RegSweepGuard<'a> {
    puzzle: &'a Puzzle,
    max_overflow: usize,
    lambda_eff: f64,
    cur_eval: OrderEval,
    cur_worst_vals: Vec<u64>,
}

struct SweepHit {
    node: usize,
    ops: usize,
    eval_state: Option<(OrderEval, Vec<u64>)>,
}

struct SwapRegCand {
    key: (usize, usize, u64),
    val: u64,
    eval: OrderEval,
    worst_vals: Vec<u64>,
}

fn greedy_one_for_zero_sweep(
    st: &mut TriState,
    base_bfs: &mut BfsScratch,
    trial_bfs: &mut BfsScratch,
    cur_ops: &mut usize,
    mut reg_guard: Option<&mut RegSweepGuard<'_>>,
) -> usize {
    let mut dropped = 0usize;
    loop {
        let rem = st.removable_live_nodes(&base_bfs.live);
        let mut hit: Option<SweepHit> = None;
        for u in rem {
            if let Some(new_ops) = st.forward_bfs(&[u], trial_bfs)
                && new_ops < *cur_ops
            {
                if let Some(ref g) = reg_guard {
                    let Some((new_ev, new_worst)) =
                        eval_walk_reg(g.puzzle, st, trial_bfs, g.max_overflow)
                    else {
                        continue;
                    };
                    if new_ev.peak > MAX_REGS + g.max_overflow {
                        continue;
                    }
                    let old_e = combined_energy(*cur_ops, g.cur_eval.reg_cost(), g.lambda_eff);
                    let new_e = combined_energy(new_ops, new_ev.reg_cost(), g.lambda_eff);
                    if new_e > old_e + 1e-9 {
                        continue;
                    }
                    hit = Some(SweepHit {
                        node: u,
                        ops: new_ops,
                        eval_state: Some((new_ev, new_worst)),
                    });
                    break;
                }
                hit = Some(SweepHit {
                    node: u,
                    ops: new_ops,
                    eval_state: None,
                });
                break;
            }
        }
        if let Some(h) = hit {
            let live_copy = trial_bfs.live.clone();
            st.commit_removals_and_prune(&[h.node], &live_copy);
            let verified = st.forward_bfs(&[], base_bfs).unwrap_or(h.ops);
            *cur_ops = verified;
            if let (Some(g), Some((new_ev, new_worst))) = (reg_guard.as_deref_mut(), h.eval_state) {
                g.cur_eval = new_ev;
                g.cur_worst_vals = new_worst;
            }
            dropped += 1;
        } else {
            break;
        }
    }
    dropped
}

fn compute_frontier_for_removed(
    st: &TriState,
    u: usize,
    base_bfs: &BfsScratch,
    trial_bfs: &BfsScratch,
) -> Vec<u64> {
    let mut out = Vec::with_capacity(10);
    let n = st.vals.len();
    for v in 0..n {
        if st.alive[v]
            && base_bfs.live[v]
            && !st.is_root[v]
            && let Some(ReachEdge::Op { left, right, .. }) = base_bfs.parent[v]
            && (left == u || right == u)
            && !out.contains(&st.vals[v])
        {
            out.push(st.vals[v]);
            if out.len() >= 6 {
                break;
            }
        }
    }
    let mut added_t = 0usize;
    for &tv in &st.req_targets {
        if let Some(&ti) = st.val_to_idx.get(&tv)
            && ti < n
            && st.alive[ti]
            && !trial_bfs.reached[ti]
            && !out.contains(&tv)
        {
            out.push(tv);
            added_t += 1;
            if added_t >= 4 {
                break;
            }
        }
    }
    out
}

struct FeasibleTracker {
    best_feasible: CandidateDag,
    elites: Vec<CandidateDag>,
    seen_hashes: HashSet<u64, U64BuildHasher>,
    seen_infeasible_hashes: HashSet<u64, U64BuildHasher>,
    schedule_checks: usize,
    schedule_feasible: usize,
    tier2b_rescues: usize,
}

fn check_and_record_feasible(
    puzzle: &Puzzle,
    st: &TriState,
    bfs: &BfsScratch,
    tracker: &mut FeasibleTracker,
) -> bool {
    let Some(mut dag) = st.build_value_dag(puzzle, bfs) else {
        return false;
    };
    if verify_dag(puzzle, &dag).is_err() {
        return false;
    }
    tracker.schedule_checks += 1;
    let Ok(mut res) = canonicalize_pebble_safe(puzzle, &mut dag) else {
        return false;
    };
    let mut was_remat = false;
    if !res.is_feasible()
        && dag.op_count() < tracker.best_feasible.program.len()
        && !tracker.seen_infeasible_hashes.contains(&dag.edge_hash)
    {
        if let Ok((split_dag, split_res)) =
            rematerialize_bottleneck(puzzle, &dag, None, DEFAULT_MAX_SPLITS)
        {
            if matches!(split_res, PebbleResult::Rematerialized { .. }) {
                was_remat = true;
                dag = split_dag;
                res = split_res;
            } else if split_res.is_feasible() {
                dag = split_dag;
                res = split_res;
            } else {
                tracker.seen_infeasible_hashes.insert(dag.edge_hash);
            }
        } else {
            tracker.seen_infeasible_hashes.insert(dag.edge_hash);
        }
    }
    let Some((program, peak_regs)) = res.into_program() else {
        return false;
    };
    if program.len() > MAX_INSTRUCTIONS || verify_program(puzzle, &program).is_err() {
        return false;
    }
    tracker.schedule_feasible += 1;
    if was_remat {
        tracker.tier2b_rescues += 1;
    }
    let cand = CandidateDag {
        dag,
        program,
        peak_regs,
        provenance: "triwalk".to_owned(),
        discovery_cost_sec: 0.0,
    };
    let key = (cand.program.len(), cand.peak_regs, cand.dag.bit_sum());
    let best_key = (
        tracker.best_feasible.program.len(),
        tracker.best_feasible.peak_regs,
        tracker.best_feasible.dag.bit_sum(),
    );
    let improved = key < best_key;
    if tracker.seen_hashes.insert(cand.dag.edge_hash) {
        if tracker.elites.len() < 4 {
            tracker.elites.push(cand.clone());
        } else if let Some((wi, worst)) = tracker
            .elites
            .iter()
            .enumerate()
            .max_by_key(|(_, e)| (e.program.len(), e.peak_regs, e.dag.bit_sum()))
            && key < (worst.program.len(), worst.peak_regs, worst.dag.bit_sum())
        {
            tracker.elites[wi] = cand.clone();
        }
    }
    if improved {
        tracker.best_feasible = cand;
    }
    improved
}

fn qr_rebuild_candidates(
    target: u64,
    v_keep: &[u64],
    v_set: &HashSet<u64, U64BuildHasher>,
    vl: u64,
    max_steps: usize,
) -> Vec<Vec<PathStep>> {
    let mut cands: Vec<Vec<PathStep>> = Vec::new();
    if let Some(s) = find_one_op_into_r(target, v_keep, v_set, vl) {
        cands.push(vec![s]);
        return cands;
    }
    if max_steps < 2 {
        return cands;
    }
    let vl128 = u128::from(vl);
    for &m in v_keep {
        if m < 2 || m >= target {
            continue;
        }
        let q0 = target / m;
        for q in [q0, q0.saturating_add(1)] {
            if q < 1 {
                continue;
            }
            let Some(p128) = u128::from(q).checked_mul(u128::from(m)) else {
                continue;
            };
            if p128 > vl128 {
                continue;
            }
            let Ok(prod) = u64::try_from(p128) else {
                continue;
            };
            let rem = prod.abs_diff(target);
            let tail_op = if prod <= target { Op::Add } else { Op::Sub };
            if rem == 0 {
                if let Some(qs) = find_one_op_into_r(q, v_keep, v_set, vl)
                    && checked_apply(Op::Mul, q, m, vl) == Some(target)
                {
                    cands.push(vec![
                        qs,
                        PathStep {
                            op: Op::Mul,
                            left: q,
                            right: m,
                            out: target,
                        },
                    ]);
                }
            } else if max_steps >= 2 && v_set.contains(&q) && v_set.contains(&rem) {
                if checked_apply(Op::Mul, q, m, vl) == Some(prod)
                    && checked_apply(tail_op, prod, rem, vl) == Some(target)
                {
                    cands.push(vec![
                        PathStep {
                            op: Op::Mul,
                            left: q,
                            right: m,
                            out: prod,
                        },
                        PathStep {
                            op: tail_op,
                            left: prod,
                            right: rem,
                            out: target,
                        },
                    ]);
                }
            } else if max_steps >= 3 && v_set.contains(&rem) {
                if let Some(qs) = find_one_op_into_r(q, v_keep, v_set, vl)
                    && checked_apply(Op::Mul, q, m, vl) == Some(prod)
                    && checked_apply(tail_op, prod, rem, vl) == Some(target)
                {
                    cands.push(vec![
                        qs,
                        PathStep {
                            op: Op::Mul,
                            left: q,
                            right: m,
                            out: prod,
                        },
                        PathStep {
                            op: tail_op,
                            left: prod,
                            right: rem,
                            out: target,
                        },
                    ]);
                }
            } else if max_steps >= 3
                && v_set.contains(&q)
                && let Some(rs) = find_one_op_into_r(rem, v_keep, v_set, vl)
                && checked_apply(Op::Mul, q, m, vl) == Some(prod)
                && checked_apply(tail_op, prod, rem, vl) == Some(target)
            {
                cands.push(vec![
                    rs,
                    PathStep {
                        op: Op::Mul,
                        left: q,
                        right: m,
                        out: prod,
                    },
                    PathStep {
                        op: tail_op,
                        left: prod,
                        right: rem,
                        out: target,
                    },
                ]);
            }
            if cands.len() >= 4 {
                cands.sort_by_key(Vec::len);
                cands.truncate(2);
                return cands;
            }
        }
    }
    cands.sort_by_key(Vec::len);
    cands.truncate(2);
    cands
}

fn mini_qr_beam_rebuild(
    target: u64,
    v_keep: &[u64],
    v_set: &HashSet<u64, U64BuildHasher>,
    vl: u64,
    max_depth: usize,
) -> Option<Vec<PathStep>> {
    const BW: usize = 12;
    let depth_cap = max_depth.min(7);
    if depth_cap < 2 || v_keep.is_empty() {
        return None;
    }
    let mut beam: Vec<(u64, Vec<PathStep>)> = vec![(target, Vec::new())];
    let vl128 = u128::from(vl);
    for _d in 0..depth_cap {
        let mut next: Vec<(u64, Vec<PathStep>)> = Vec::with_capacity(BW * 4);
        for (cur, tail_rev) in &beam {
            if let Some(s) = find_one_op_into_r(*cur, v_keep, v_set, vl) {
                let mut steps = Vec::with_capacity(tail_rev.len() + 1);
                steps.push(s);
                for stp in tail_rev.iter().rev() {
                    steps.push(*stp);
                }
                return Some(steps);
            }
            // Limit expansion to a small stride of anchors spanning all scales in v_keep.
            let step = (v_keep.len() / 24).max(1);
            for &m in v_keep.iter().step_by(step) {
                if m < 2 || m >= *cur {
                    continue;
                }
                let q0 = cur / m;
                for q in [q0, q0.saturating_add(1)] {
                    if q < 2 || q >= *cur {
                        continue;
                    }
                    let Some(p128) = u128::from(q).checked_mul(u128::from(m)) else {
                        continue;
                    };
                    if p128 > vl128 {
                        continue;
                    }
                    let Ok(prod) = u64::try_from(p128) else {
                        continue;
                    };
                    let rem = prod.abs_diff(*cur);
                    if rem == 0 {
                        let mut nt = tail_rev.clone();
                        nt.push(PathStep {
                            op: Op::Mul,
                            left: q,
                            right: m,
                            out: *cur,
                        });
                        next.push((q, nt));
                    } else if v_set.contains(&rem) {
                        let tail_op = if prod <= *cur { Op::Add } else { Op::Sub };
                        let mut nt = tail_rev.clone();
                        nt.push(PathStep {
                            op: tail_op,
                            left: prod,
                            right: rem,
                            out: *cur,
                        });
                        nt.push(PathStep {
                            op: Op::Mul,
                            left: q,
                            right: m,
                            out: prod,
                        });
                        next.push((q, nt));
                    }
                }
            }
        }
        if next.is_empty() {
            return None;
        }
        next.sort_unstable_by_key(|(v, p)| (p.len(), *v));
        next.dedup_by_key(|(v, _)| *v);
        next.truncate(BW);
        beam = next;
    }
    None
}

fn try_apply_candidate_steps(
    st: &mut TriState,
    skip: &[usize],
    steps: &[PathStep],
    v_set: &HashSet<u64, U64BuildHasher>,
    trial_bfs: &mut BfsScratch,
    max_ops_allowed: usize,
) -> Option<(Vec<TrialUndo>, usize)> {
    let vl = st.value_limit;
    let mut known = v_set.clone();
    let mut undos = Vec::with_capacity(steps.len());
    for s in steps {
        if !known.contains(&s.left)
            || !known.contains(&s.right)
            || checked_apply(s.op, s.left, s.right, vl) != Some(s.out)
        {
            for u in undos.into_iter().rev() {
                st.rollback_trial(u);
            }
            return None;
        }
        known.insert(s.out);
        if let Some(u) = st.insert_val_trial(s.out) {
            undos.push(u);
        }
    }
    if let Some(new_ops) = st.forward_bfs(skip, trial_bfs)
        && new_ops <= max_ops_allowed
    {
        return Some((undos, new_ops));
    }
    for u in undos.into_iter().rev() {
        st.rollback_trial(u);
    }
    None
}

fn target_cone_skip(st: &TriState, base_bfs: &BfsScratch, t_idx: usize) -> Option<Vec<usize>> {
    let n = st.vals.len();
    let non_root_targets: Vec<usize> = st
        .req_targets
        .iter()
        .filter_map(|&tv| {
            st.val_to_idx
                .get(&tv)
                .copied()
                .filter(|&i| i < n && st.alive[i] && !st.is_root[i] && base_bfs.live[i])
        })
        .collect();
    let mut keep_by_other = vec![false; n];
    let mut stack = Vec::new();
    for &oi in &non_root_targets {
        if oi != t_idx {
            stack.push(oi);
        }
    }
    while let Some(v) = stack.pop() {
        if keep_by_other[v] || st.is_root[v] {
            continue;
        }
        keep_by_other[v] = true;
        if let Some(ReachEdge::Op { left, right, .. }) = base_bfs.parent[v] {
            if !st.is_root[left] && !keep_by_other[left] {
                stack.push(left);
            }
            if right != left && !st.is_root[right] && !keep_by_other[right] {
                stack.push(right);
            }
        }
    }
    let skip: Vec<usize> = (0..n)
        .filter(|&i| st.alive[i] && base_bfs.live[i] && !st.is_root[i] && !keep_by_other[i])
        .collect();
    (skip.len() >= 2).then_some(skip)
}

fn hub_cone_skip(
    st: &TriState,
    base_bfs: &BfsScratch,
    x_idx: usize,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let n = st.vals.len();
    let mut children = vec![Vec::new(); n];
    for i in 0..n {
        if st.alive[i]
            && base_bfs.live[i]
            && !st.is_root[i]
            && let Some(ReachEdge::Op { left, right, .. }) = base_bfs.parent[i]
        {
            children[left].push(i);
            if right != left {
                children[right].push(i);
            }
        }
    }
    let mut is_desc = vec![false; n];
    let mut dstack = vec![x_idx];
    while let Some(v) = dstack.pop() {
        if is_desc[v] {
            continue;
        }
        is_desc[v] = true;
        for &ch in &children[v] {
            if !is_desc[ch] {
                dstack.push(ch);
            }
        }
    }
    let mut needed_outside = vec![false; n];
    let mut ostack: Vec<usize> = (0..n)
        .filter(|&i| st.alive[i] && base_bfs.live[i] && st.is_target[i] && !st.is_root[i])
        .collect();
    while let Some(v) = ostack.pop() {
        if v == x_idx || needed_outside[v] || st.is_root[v] {
            continue;
        }
        needed_outside[v] = true;
        if let Some(ReachEdge::Op { left, right, .. }) = base_bfs.parent[v] {
            if left != x_idx && !st.is_root[left] && !needed_outside[left] {
                ostack.push(left);
            }
            if right != left && right != x_idx && !st.is_root[right] && !needed_outside[right] {
                ostack.push(right);
            }
        }
    }
    let mut skip = Vec::new();
    for i in 0..n {
        if st.alive[i]
            && base_bfs.live[i]
            && !st.is_root[i]
            && (i == x_idx || (!is_desc[i] && !needed_outside[i]))
        {
            skip.push(i);
        }
    }
    if skip.len() < 2 {
        return None;
    }
    let mut keep_excl = skip.clone();
    for (i, &d) in is_desc.iter().enumerate() {
        if d && i != x_idx {
            keep_excl.push(i);
        }
    }
    Some((skip, keep_excl))
}

fn compute_bottleneck_rebuild_skip(
    st: &TriState,
    base_bfs: &BfsScratch,
    bottleneck_live: &[usize],
    rng: &mut Xoshiro256PlusPlus,
) -> Option<(usize, Vec<usize>, Vec<usize>)> {
    if bottleneck_live.is_empty() {
        return compute_rebuild_skip(st, base_bfs, rng);
    }
    let n = st.vals.len();
    let mut has_bn_anc = vec![false; n];
    for &b in bottleneck_live {
        if b < n && st.alive[b] && base_bfs.live[b] && !st.is_root[b] {
            has_bn_anc[b] = true;
        }
    }
    for &v in &base_bfs.queue {
        if v >= n || st.is_root[v] || !base_bfs.live[v] {
            continue;
        }
        if let Some(ReachEdge::Op { left, right, .. }) = base_bfs.parent[v]
            && (has_bn_anc[left] || has_bn_anc[right])
        {
            has_bn_anc[v] = true;
        }
    }
    let bn_targets: Vec<usize> = st
        .req_targets
        .iter()
        .filter_map(|&tv| {
            st.val_to_idx.get(&tv).copied().filter(|&i| {
                i < n && st.alive[i] && !st.is_root[i] && base_bfs.live[i] && has_bn_anc[i]
            })
        })
        .collect();
    let bn_hubs: Vec<usize> = bottleneck_live
        .iter()
        .copied()
        .filter(|&i| i < n && st.alive[i] && base_bfs.live[i] && !st.is_root[i])
        .collect();

    if !bn_targets.is_empty() && (bn_hubs.is_empty() || rng.random_bool(0.5)) {
        let t_idx = bn_targets[rng.random_range(0..bn_targets.len())];
        if let Some(skip) = target_cone_skip(st, base_bfs, t_idx) {
            return Some((t_idx, skip.clone(), skip));
        }
    }
    if !bn_hubs.is_empty() {
        let x_idx = bn_hubs[rng.random_range(0..bn_hubs.len())];
        if let Some((skip, keep_excl)) = hub_cone_skip(st, base_bfs, x_idx) {
            return Some((x_idx, skip, keep_excl));
        }
    }
    compute_rebuild_skip(st, base_bfs, rng)
}

fn compute_rebuild_skip(
    st: &TriState,
    base_bfs: &BfsScratch,
    rng: &mut Xoshiro256PlusPlus,
) -> Option<(usize, Vec<usize>, Vec<usize>)> {
    let n = st.vals.len();
    let mode_target = rng.random_bool(0.5);
    if mode_target {
        let non_root_targets: Vec<usize> = st
            .req_targets
            .iter()
            .filter_map(|&tv| {
                st.val_to_idx
                    .get(&tv)
                    .copied()
                    .filter(|&i| i < n && st.alive[i] && !st.is_root[i] && base_bfs.live[i])
            })
            .collect();
        if non_root_targets.is_empty() {
            return None;
        }
        let t_idx = non_root_targets[rng.random_range(0..non_root_targets.len())];
        let skip = target_cone_skip(st, base_bfs, t_idx)?;
        return Some((t_idx, skip.clone(), skip));
    }

    let live_nodes: Vec<usize> = (0..n)
        .filter(|&i| st.alive[i] && base_bfs.live[i] && !st.is_root[i])
        .collect();
    if live_nodes.is_empty() {
        return None;
    }
    let x_idx = live_nodes[rng.random_range(0..live_nodes.len())];
    let (skip, keep_excl) = hub_cone_skip(st, base_bfs, x_idx)?;
    Some((x_idx, skip, keep_excl))
}

/// Runs value-set triple simulated annealing (`triwalk`) starting from `initial`,
/// optionally invoking `hook` for accelerated deep-rebuild candidates.
#[allow(clippy::too_many_lines)]
pub fn run_triwalk(
    puzzle: &Puzzle,
    initial: &CandidateDag,
    hook: Option<&dyn DeepRebuildHook>,
    cfg: &TriwalkConfig,
    ws: &mut LnsWorkspace,
) -> TriwalkOutcome {
    let mut seen_hashes: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(16, U64BuildHasher::default());
    seen_hashes.insert(initial.dag.edge_hash);
    let mut tracker = FeasibleTracker {
        best_feasible: initial.clone(),
        elites: vec![initial.clone()],
        seen_hashes,
        seen_infeasible_hashes: HashSet::with_capacity_and_hasher(16, U64BuildHasher::default()),
        schedule_checks: 0,
        schedule_feasible: 0,
        tier2b_rescues: 0,
    };

    let req = puzzle.required_targets();
    if req.is_empty() || initial.program.is_empty() {
        return TriwalkOutcome {
            best: tracker.best_feasible,
            improved: false,
            elites: tracker.elites,
            steps_attempted: 0,
            moves_accepted: 0,
            uphill_accepted: 0,
            schedule_checks: 0,
            schedule_feasible: 0,
            overflow_excursions: 0,
            overflow_repairs: 0,
            tier2b_rescues: 0,
            best_vset_ops: initial.dag.op_count(),
        };
    }

    let mut st = TriState::from_dag(puzzle, &initial.dag);
    let mut base_bfs = BfsScratch::default();
    let mut trial_bfs = BfsScratch::default();
    let Some(mut cur_ops) = st.forward_bfs(&[], &mut base_bfs) else {
        return TriwalkOutcome {
            best: tracker.best_feasible,
            improved: false,
            elites: tracker.elites,
            steps_attempted: 0,
            moves_accepted: 0,
            uphill_accepted: 0,
            schedule_checks: 0,
            schedule_feasible: 0,
            overflow_excursions: 0,
            overflow_repairs: 0,
            tier2b_rescues: 0,
            best_vset_ops: initial.dag.op_count(),
        };
    };
    st.commit_removals_and_prune(&[], &base_bfs.live.clone());
    cur_ops = st.forward_bfs(&[], &mut base_bfs).unwrap_or(cur_ops);

    let (mut cur_eval, mut cur_worst_vals) = if cfg.reg_aware {
        eval_walk_reg(puzzle, &st, &base_bfs, cfg.max_overflow)
            .unwrap_or_else(|| (zero_order_eval(usize::from(initial.peak_regs)), Vec::new()))
    } else {
        (zero_order_eval(usize::from(initial.peak_regs)), Vec::new())
    };
    let mut reg_tight = cfg.reg_aware
        && (cur_eval.peak >= REG_TIGHT_PEAK_THRESHOLD || cur_ops >= REG_TIGHT_OP_THRESHOLD);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(cfg.seed);
    let start = Instant::now();
    let local_dl = start + Duration::from_secs_f64(cfg.time_limit_secs.max(0.01));
    let deadline = cfg.deadline.map_or(local_dl, |d| d.min(local_dl));
    let budget_secs = deadline
        .saturating_duration_since(start)
        .as_secs_f64()
        .max(1e-3);

    let mut steps_attempted = 0usize;
    let mut moves_accepted = 0usize;
    let mut uphill_accepted = 0usize;
    let mut overflow_excursions = 0usize;
    let mut overflow_repairs = 0usize;
    let mut best_vset_ops = cur_ops;
    let mut best_vset_state: Option<(TriState, BfsScratch)> = None;
    let mut best_tight_state: Option<((usize, usize, usize), TriState, BfsScratch)> = None;
    let mut accepted_since_check = 0usize;
    let mut accepted_since_reg_refresh = 0usize;
    let mut steps_in_overflow = 0usize;
    let mut best_overflow_key: Option<(usize, usize)> = None;

    let dropped_init = if reg_tight {
        let mut guard = RegSweepGuard {
            puzzle,
            max_overflow: cfg.max_overflow,
            lambda_eff: cfg.lambda_reg,
            cur_eval: cur_eval.clone(),
            cur_worst_vals: cur_worst_vals.clone(),
        };
        let d = greedy_one_for_zero_sweep(
            &mut st,
            &mut base_bfs,
            &mut trial_bfs,
            &mut cur_ops,
            Some(&mut guard),
        );
        cur_eval = guard.cur_eval;
        cur_worst_vals = guard.cur_worst_vals;
        d
    } else {
        greedy_one_for_zero_sweep(&mut st, &mut base_bfs, &mut trial_bfs, &mut cur_ops, None)
    };
    if dropped_init > 0 {
        moves_accepted += dropped_init;
        accepted_since_check += dropped_init;
        if cur_ops < best_vset_ops {
            best_vset_ops = cur_ops;
            best_vset_state = Some((st.clone(), base_bfs.clone()));
        }
        let _ = check_and_record_feasible(puzzle, &st, &base_bfs, &mut tracker);
    }

    let vl = puzzle.value_limit;
    let ratio = if cfg.p_up_start > 0.0 && cfg.p_up_end > 0.0 {
        cfg.p_up_end / cfg.p_up_start
    } else {
        1.0
    };
    let max_steps = cfg.max_steps.max(1);
    let check_every = cfg.schedule_check_every.max(1);
    let mut steps_since_improve = 0usize;
    let mut steps_since_hook = 24usize;

    for step in 0..max_steps {
        let now = Instant::now();
        if now >= deadline
            || cfg
                .cancel
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            break;
        }
        let prog_time = now.duration_since(start).as_secs_f64() / budget_secs;
        let prog_step = (step as f64) / (max_steps as f64);
        let prog = prog_time.max(prog_step).clamp(0.0, 1.0);
        let p_up = (cfg.p_up_start * ratio.powf(prog)).clamp(0.0, 1.0);
        let lam = lambda_eff(cfg, prog);
        let temp = 1.0 / (-p_up.clamp(1e-9, 0.999_999).ln());

        let in_overflow = cfg.reg_aware && cur_eval.peak > MAX_REGS;
        let mut bottleneck_live: Vec<usize> = Vec::new();
        let mut bottleneck_removable: Vec<usize> = Vec::new();
        if in_overflow {
            for &bv in &cur_worst_vals {
                if let Some(&bi) = st.val_to_idx.get(&bv)
                    && bi < st.vals.len()
                    && st.alive[bi]
                    && base_bfs.live[bi]
                    && !st.is_root[bi]
                {
                    bottleneck_live.push(bi);
                    if !st.is_target[bi] {
                        bottleneck_removable.push(bi);
                    }
                }
            }
            let cur_ov_key = (cur_eval.peak, cur_eval.reg_cost());
            if best_overflow_key.is_none_or(|bk| cur_ov_key < bk) {
                best_overflow_key = Some(cur_ov_key);
                steps_in_overflow = 0;
            } else {
                steps_in_overflow += 1;
            }
            if steps_in_overflow >= MAX_STUCK_OVERFLOW_STEPS {
                st = TriState::from_dag(puzzle, &tracker.best_feasible.dag);
                if let Some(ops) = st.forward_bfs(&[], &mut base_bfs) {
                    let live_copy = base_bfs.live.clone();
                    st.commit_removals_and_prune(&[], &live_copy);
                    cur_ops = st.forward_bfs(&[], &mut base_bfs).unwrap_or(ops);
                }
                if let Some((ev, wv)) = eval_walk_reg(puzzle, &st, &base_bfs, cfg.max_overflow) {
                    cur_eval = ev;
                    cur_worst_vals = wv;
                } else {
                    cur_eval = zero_order_eval(usize::from(tracker.best_feasible.peak_regs));
                    cur_worst_vals.clear();
                }
                steps_in_overflow = 0;
                best_overflow_key = None;
                continue;
            }
        } else {
            steps_in_overflow = 0;
            best_overflow_key = None;
        }

        steps_attempted += 1;
        steps_since_improve += 1;
        steps_since_hook += 1;
        let roll: u8 = rng.random_range(0..100);
        let mut accepted = false;
        let mut was_uphill = false;
        let mut dropped = false;
        let old_ops = cur_ops;
        let old_peak = cur_eval.peak;
        let old_bits = st.live_bit_sum(&base_bfs.live);

        let (swap_end, bridge_end, use_bn_rebuild) = if in_overflow {
            (30u8, 45u8, (45..75).contains(&roll))
        } else {
            (40u8, 60u8, false)
        };

        let pick_removable = |rng: &mut Xoshiro256PlusPlus| -> Option<usize> {
            if in_overflow && !bottleneck_removable.is_empty() && rng.random_bool(0.75) {
                return Some(bottleneck_removable[rng.random_range(0..bottleneck_removable.len())]);
            }
            let rem = st.removable_live_nodes(&base_bfs.live);
            if rem.is_empty() {
                None
            } else {
                Some(rem[rng.random_range(0..rem.len())])
            }
        };

        if roll < swap_end {
            // Move 1: Swap (1-for-0 / 1-for-1).
            if let Some(u) = pick_removable(&mut rng) {
                let ctx = AcceptCtx {
                    max_overflow: cfg.max_overflow,
                    lambda_eff: lam,
                    temp,
                    neutral_accept_prob: 0.35,
                };
                if let Some(new_ops) = st.forward_bfs(&[u], &mut trial_bfs) {
                    if reg_tight {
                        if new_ops <= old_ops + 1
                            && let Some((new_ev, new_worst)) =
                                eval_walk_reg(puzzle, &st, &trial_bfs, cfg.max_overflow)
                        {
                            let nb = st.live_bit_sum(&trial_bfs.live);
                            let (allow, up) = accept_reg_transition(
                                RegMetrics {
                                    ops: old_ops,
                                    eval: &cur_eval,
                                    bits: old_bits,
                                },
                                RegMetrics {
                                    ops: new_ops,
                                    eval: &new_ev,
                                    bits: nb,
                                },
                                ctx,
                                &mut rng,
                            );
                            if allow {
                                let live_copy = trial_bfs.live.clone();
                                st.commit_removals_and_prune(&[u], &live_copy);
                                cur_ops = st.forward_bfs(&[], &mut base_bfs).unwrap_or(new_ops);
                                cur_eval = new_ev;
                                cur_worst_vals = new_worst;
                                accepted = true;
                                was_uphill = up;
                                dropped = cur_ops < old_ops;
                            }
                        }
                    } else {
                        let live_copy = trial_bfs.live.clone();
                        st.commit_removals_and_prune(&[u], &live_copy);
                        cur_ops = st.forward_bfs(&[], &mut base_bfs).unwrap_or(new_ops);
                        accepted = true;
                        dropped = cur_ops < old_ops;
                    }
                } else {
                    let frontier = compute_frontier_for_removed(&st, u, &base_bfs, &trial_bfs);
                    let r_vals = st.reached_values(&trial_bfs.reached);
                    let r_set: HashSet<u64, U64BuildHasher> = r_vals.iter().copied().collect();
                    let votes = collect_b1_votes(&frontier, &r_vals, &r_set, vl, 24);
                    let mut best_neutral: Option<(u64, u64)> = None;
                    let mut neutral_reg_cands: Vec<(u64, u64)> = Vec::new();
                    for w in votes {
                        if !is_in_e1(w, &r_vals, &r_set, vl) {
                            continue;
                        }
                        let Some(undo) = st.insert_val_trial(w) else {
                            continue;
                        };
                        if let Some(new_ops) = st.forward_bfs(&[u], &mut trial_bfs) {
                            if new_ops < old_ops {
                                if reg_tight {
                                    if let Some((new_ev, new_worst)) =
                                        eval_walk_reg(puzzle, &st, &trial_bfs, cfg.max_overflow)
                                    {
                                        let nb = st.live_bit_sum(&trial_bfs.live);
                                        let (allow, up) = accept_reg_transition(
                                            RegMetrics {
                                                ops: old_ops,
                                                eval: &cur_eval,
                                                bits: old_bits,
                                            },
                                            RegMetrics {
                                                ops: new_ops,
                                                eval: &new_ev,
                                                bits: nb,
                                            },
                                            ctx,
                                            &mut rng,
                                        );
                                        if allow {
                                            let live_copy = trial_bfs.live.clone();
                                            st.commit_removals_and_prune(&[u], &live_copy);
                                            cur_ops = st
                                                .forward_bfs(&[], &mut base_bfs)
                                                .unwrap_or(new_ops);
                                            cur_eval = new_ev;
                                            cur_worst_vals = new_worst;
                                            accepted = true;
                                            was_uphill = up;
                                            dropped = cur_ops < old_ops;
                                            break;
                                        }
                                    }
                                } else {
                                    let live_copy = trial_bfs.live.clone();
                                    st.commit_removals_and_prune(&[u], &live_copy);
                                    cur_ops = st.forward_bfs(&[], &mut base_bfs).unwrap_or(new_ops);
                                    accepted = true;
                                    dropped = true;
                                    break;
                                }
                            } else if new_ops == old_ops {
                                let nb = st.live_bit_sum(&trial_bfs.live);
                                if reg_tight && in_overflow {
                                    neutral_reg_cands.push((nb, w));
                                } else if best_neutral.is_none_or(|(_, bb)| nb < bb) {
                                    best_neutral = Some((w, nb));
                                }
                            }
                        }
                        st.rollback_trial(undo);
                    }
                    if !accepted && reg_tight && in_overflow && !neutral_reg_cands.is_empty() {
                        neutral_reg_cands.sort_unstable_by_key(|&(nb, _)| nb);
                        neutral_reg_cands.truncate(SWAP_REG_EVAL_LIMIT);
                        let mut best_reg_cand: Option<SwapRegCand> = None;
                        for (nb, w) in neutral_reg_cands {
                            let Some(undo) = st.insert_val_trial(w) else {
                                continue;
                            };
                            if let Some(new_ops) = st.forward_bfs(&[u], &mut trial_bfs)
                                && new_ops <= old_ops
                                && let Some((new_ev, new_worst)) =
                                    eval_walk_reg(puzzle, &st, &trial_bfs, cfg.max_overflow)
                                && new_ev.peak <= MAX_REGS + cfg.max_overflow
                            {
                                let key = (new_ev.peak, new_ev.reg_cost(), nb);
                                if best_reg_cand.as_ref().is_none_or(|b| key < b.key) {
                                    best_reg_cand = Some(SwapRegCand {
                                        key,
                                        val: w,
                                        eval: new_ev,
                                        worst_vals: new_worst,
                                    });
                                }
                            }
                            st.rollback_trial(undo);
                        }
                        if let Some(bc) = best_reg_cand {
                            let nb = bc.key.2;
                            let improves_reg = (bc.eval.peak, bc.eval.reg_cost())
                                < (cur_eval.peak, cur_eval.reg_cost());
                            let (allow, up) = if improves_reg {
                                (true, false)
                            } else {
                                accept_reg_transition(
                                    RegMetrics {
                                        ops: old_ops,
                                        eval: &cur_eval,
                                        bits: old_bits,
                                    },
                                    RegMetrics {
                                        ops: old_ops,
                                        eval: &bc.eval,
                                        bits: nb,
                                    },
                                    ctx,
                                    &mut rng,
                                )
                            };
                            if allow && let Some(undo) = st.insert_val_trial(bc.val) {
                                if let Some(new_ops) = st.forward_bfs(&[u], &mut trial_bfs)
                                    && new_ops <= old_ops
                                {
                                    let live_copy = trial_bfs.live.clone();
                                    st.commit_removals_and_prune(&[u], &live_copy);
                                    cur_ops = st.forward_bfs(&[], &mut base_bfs).unwrap_or(new_ops);
                                    cur_eval = bc.eval;
                                    cur_worst_vals = bc.worst_vals;
                                    accepted = true;
                                    was_uphill = up;
                                    dropped = cur_ops < old_ops;
                                } else {
                                    st.rollback_trial(undo);
                                }
                            }
                        }
                    } else if !accepted
                        && let Some((w, nb)) = best_neutral
                        && (reg_tight || nb <= old_bits || rng.random_bool(0.35))
                        && let Some(undo) = st.insert_val_trial(w)
                    {
                        if let Some(new_ops) = st.forward_bfs(&[u], &mut trial_bfs)
                            && new_ops <= old_ops
                        {
                            if reg_tight {
                                if let Some((new_ev, new_worst)) =
                                    eval_walk_reg(puzzle, &st, &trial_bfs, cfg.max_overflow)
                                {
                                    let (allow, up) = accept_reg_transition(
                                        RegMetrics {
                                            ops: old_ops,
                                            eval: &cur_eval,
                                            bits: old_bits,
                                        },
                                        RegMetrics {
                                            ops: new_ops,
                                            eval: &new_ev,
                                            bits: nb,
                                        },
                                        ctx,
                                        &mut rng,
                                    );
                                    if allow {
                                        let live_copy = trial_bfs.live.clone();
                                        st.commit_removals_and_prune(&[u], &live_copy);
                                        cur_ops =
                                            st.forward_bfs(&[], &mut base_bfs).unwrap_or(new_ops);
                                        cur_eval = new_ev;
                                        cur_worst_vals = new_worst;
                                        accepted = true;
                                        was_uphill = up;
                                        dropped = cur_ops < old_ops;
                                    } else {
                                        st.rollback_trial(undo);
                                    }
                                } else {
                                    st.rollback_trial(undo);
                                }
                            } else {
                                let live_copy = trial_bfs.live.clone();
                                st.commit_removals_and_prune(&[u], &live_copy);
                                cur_ops = st.forward_bfs(&[], &mut base_bfs).unwrap_or(new_ops);
                                accepted = true;
                            }
                        } else {
                            st.rollback_trial(undo);
                        }
                    }
                }
            }
        } else if roll < bridge_end {
            // Move 2: Bridge Swap (1-for-2, uphill annealing allowed with p_up / reg_cost).
            if let Some(u) = pick_removable(&mut rng) {
                let ctx = AcceptCtx {
                    max_overflow: cfg.max_overflow,
                    lambda_eff: lam,
                    temp,
                    neutral_accept_prob: 1.0,
                };
                if let Some(new_ops) = st.forward_bfs(&[u], &mut trial_bfs) {
                    if reg_tight {
                        if new_ops <= old_ops + 1
                            && let Some((new_ev, new_worst)) =
                                eval_walk_reg(puzzle, &st, &trial_bfs, cfg.max_overflow)
                        {
                            let nb = st.live_bit_sum(&trial_bfs.live);
                            let (allow, up) = accept_reg_transition(
                                RegMetrics {
                                    ops: old_ops,
                                    eval: &cur_eval,
                                    bits: old_bits,
                                },
                                RegMetrics {
                                    ops: new_ops,
                                    eval: &new_ev,
                                    bits: nb,
                                },
                                ctx,
                                &mut rng,
                            );
                            if allow {
                                let live_copy = trial_bfs.live.clone();
                                st.commit_removals_and_prune(&[u], &live_copy);
                                cur_ops = st.forward_bfs(&[], &mut base_bfs).unwrap_or(new_ops);
                                cur_eval = new_ev;
                                cur_worst_vals = new_worst;
                                accepted = true;
                                was_uphill = up;
                                dropped = cur_ops < old_ops;
                            }
                        }
                    } else {
                        let live_copy = trial_bfs.live.clone();
                        st.commit_removals_and_prune(&[u], &live_copy);
                        cur_ops = st.forward_bfs(&[], &mut base_bfs).unwrap_or(new_ops);
                        accepted = true;
                        dropped = cur_ops < old_ops;
                    }
                } else {
                    let frontier = compute_frontier_for_removed(&st, u, &base_bfs, &trial_bfs);
                    let r_vals = st.reached_values(&trial_bfs.reached);
                    let r_set: HashSet<u64, U64BuildHasher> = r_vals.iter().copied().collect();
                    let votes = collect_b1_votes(&frontier, &r_vals, &r_set, vl, 16);
                    let mut checked_w2 = 0usize;
                    for w2 in votes {
                        if is_in_e1(w2, &r_vals, &r_set, vl) {
                            continue;
                        }
                        checked_w2 += 1;
                        if let Some(w1) = find_bridge_for_w2(w2, &r_vals, &r_set, vl) {
                            let u1 = st.insert_val_trial(w1);
                            let u2 = st.insert_val_trial(w2);
                            let mut commit = false;
                            let mut commit_eval: Option<(OrderEval, Vec<u64>)> = None;
                            if let Some(new_ops) = st.forward_bfs(&[u], &mut trial_bfs)
                                && new_ops <= old_ops + 1
                            {
                                if reg_tight {
                                    if let Some((new_ev, new_worst)) =
                                        eval_walk_reg(puzzle, &st, &trial_bfs, cfg.max_overflow)
                                    {
                                        let nb = st.live_bit_sum(&trial_bfs.live);
                                        let (allow, up) = accept_reg_transition(
                                            RegMetrics {
                                                ops: old_ops,
                                                eval: &cur_eval,
                                                bits: old_bits,
                                            },
                                            RegMetrics {
                                                ops: new_ops,
                                                eval: &new_ev,
                                                bits: nb,
                                            },
                                            ctx,
                                            &mut rng,
                                        );
                                        if allow {
                                            commit = true;
                                            was_uphill = up;
                                            commit_eval = Some((new_ev, new_worst));
                                        }
                                    }
                                } else if new_ops <= old_ops {
                                    commit = true;
                                } else if rng.random_bool(p_up) {
                                    commit = true;
                                    was_uphill = true;
                                }
                            }
                            if commit {
                                let live_copy = trial_bfs.live.clone();
                                st.commit_removals_and_prune(&[u], &live_copy);
                                cur_ops = st.forward_bfs(&[], &mut base_bfs).unwrap_or(old_ops);
                                if let Some((new_ev, new_worst)) = commit_eval {
                                    cur_eval = new_ev;
                                    cur_worst_vals = new_worst;
                                }
                                accepted = true;
                                dropped = cur_ops < old_ops;
                                break;
                            }
                            if let Some(t2) = u2 {
                                st.rollback_trial(t2);
                            }
                            if let Some(t1) = u1 {
                                st.rollback_trial(t1);
                            }
                        }
                        if checked_w2 >= 4 {
                            break;
                        }
                    }
                }
            }
        } else if let Some((x_idx, skip, keep_excl)) = if use_bn_rebuild {
            compute_bottleneck_rebuild_skip(&st, &base_bfs, &bottleneck_live, &mut rng)
        } else {
            compute_rebuild_skip(&st, &base_bfs, &mut rng)
        } {
            // Move 3: Rebuild (k-to-m) via Mode 3a target cone or Mode 3b hub private cone.
            let target_x = st.vals[x_idx];
            let k = skip.len();
            let max_rebuild = k + 1;
            let v_keep = st.live_values_except(&keep_excl, &base_bfs.live);
            let v_set: HashSet<u64, U64BuildHasher> = v_keep.iter().copied().collect();
            let ctx = AcceptCtx {
                max_overflow: cfg.max_overflow,
                lambda_eff: lam,
                temp,
                neutral_accept_prob: 1.0,
            };

            let mut step_cands: Vec<Vec<PathStep>> =
                qr_rebuild_candidates(target_x, &v_keep, &v_set, vl, max_rebuild);
            if let Some(h) = hook
                && max_rebuild >= 3
                && step_cands.iter().all(|c| c.len() >= k)
                && (h.is_accelerated() || (steps_since_improve >= 48 && steps_since_hook >= 24))
            {
                steps_since_hook = 0;
                for dc in h.rebuild_value(&v_keep, target_x, vl, max_rebuild) {
                    if !dc.steps.is_empty() && dc.steps.len() <= max_rebuild {
                        step_cands.push(dc.steps);
                    }
                }
            }

            if step_cands.iter().all(|c| c.len() >= k)
                && step_cands.iter().all(|c| c.len() > 3)
                && !v_keep.is_empty()
            {
                let zero_deg: HashMap<u64, usize, U64BuildHasher> = HashMap::default();
                let subpool = select_subpool(puzzle, &v_keep, &zero_deg, &[target_x]);
                if !subpool.is_empty() {
                    build_frontiers(&subpool, vl, &mut ws.scratch);
                    if let Some(sp) = search_target(
                        &ws.scratch,
                        target_x,
                        &MitmConfig::fast_repair(),
                        &mut ws.tscratch,
                    ) && !sp.steps.is_empty()
                        && sp.steps.len() <= max_rebuild
                    {
                        step_cands.push(sp.steps.to_vec());
                    }
                }
            }
            if k >= 4
                && step_cands.iter().all(|c| c.len() >= k)
                && step_cands.iter().all(|c| c.len() > 3)
                && let Some(bs) = mini_qr_beam_rebuild(target_x, &v_keep, &v_set, vl, k)
            {
                step_cands.push(bs);
            }
            step_cands.sort_by_key(Vec::len);
            step_cands.truncate(4);

            for steps in step_cands {
                if let Some((undos, new_ops)) = try_apply_candidate_steps(
                    &mut st,
                    &skip,
                    &steps,
                    &v_set,
                    &mut trial_bfs,
                    old_ops + 1,
                ) {
                    let mut allow = false;
                    let mut commit_eval: Option<(OrderEval, Vec<u64>)> = None;
                    if reg_tight {
                        if let Some((new_ev, new_worst)) =
                            eval_walk_reg(puzzle, &st, &trial_bfs, cfg.max_overflow)
                        {
                            let nb = st.live_bit_sum(&trial_bfs.live);
                            let (ok, up) = accept_reg_transition(
                                RegMetrics {
                                    ops: old_ops,
                                    eval: &cur_eval,
                                    bits: old_bits,
                                },
                                RegMetrics {
                                    ops: new_ops,
                                    eval: &new_ev,
                                    bits: nb,
                                },
                                ctx,
                                &mut rng,
                            );
                            if ok {
                                allow = true;
                                was_uphill = up;
                                commit_eval = Some((new_ev, new_worst));
                            }
                        }
                    } else if new_ops <= old_ops {
                        allow = true;
                    } else if new_ops == old_ops + 1 && rng.random_bool(p_up) {
                        was_uphill = true;
                        allow = true;
                    }
                    if allow {
                        let live_copy = trial_bfs.live.clone();
                        st.commit_removals_and_prune(&skip, &live_copy);
                        cur_ops = st.forward_bfs(&[], &mut base_bfs).unwrap_or(new_ops);
                        if let Some((new_ev, new_worst)) = commit_eval {
                            cur_eval = new_ev;
                            cur_worst_vals = new_worst;
                        }
                        accepted = true;
                        dropped = cur_ops < old_ops;
                        break;
                    }
                    for u in undos.into_iter().rev() {
                        st.rollback_trial(u);
                    }
                }
            }
        }

        if accepted {
            if cfg.reg_aware && !reg_tight {
                accepted_since_reg_refresh += 1;
                if (accepted_since_reg_refresh >= 4 || cur_ops < best_vset_ops)
                    && let Some((ev, wv)) = eval_walk_reg(puzzle, &st, &base_bfs, cfg.max_overflow)
                {
                    cur_eval = ev;
                    cur_worst_vals = wv;
                    accepted_since_reg_refresh = 0;
                    if cur_eval.peak >= REG_TIGHT_PEAK_THRESHOLD
                        || cur_ops >= REG_TIGHT_OP_THRESHOLD
                    {
                        reg_tight = true;
                    }
                }
            }
            moves_accepted += 1;
            accepted_since_check += 1;
            if was_uphill {
                uphill_accepted += 1;
            }
            if dropped {
                let extra = if reg_tight {
                    let mut guard = RegSweepGuard {
                        puzzle,
                        max_overflow: cfg.max_overflow,
                        lambda_eff: lam,
                        cur_eval: cur_eval.clone(),
                        cur_worst_vals: cur_worst_vals.clone(),
                    };
                    let d = greedy_one_for_zero_sweep(
                        &mut st,
                        &mut base_bfs,
                        &mut trial_bfs,
                        &mut cur_ops,
                        Some(&mut guard),
                    );
                    cur_eval = guard.cur_eval;
                    cur_worst_vals = guard.cur_worst_vals;
                    d
                } else {
                    greedy_one_for_zero_sweep(
                        &mut st,
                        &mut base_bfs,
                        &mut trial_bfs,
                        &mut cur_ops,
                        None,
                    )
                };
                moves_accepted += extra;
                accepted_since_check += extra;
            }
            if cfg.reg_aware {
                if old_peak <= MAX_REGS && cur_eval.peak > MAX_REGS {
                    overflow_excursions += 1;
                } else if old_peak > MAX_REGS && cur_eval.peak <= MAX_REGS {
                    overflow_repairs += 1;
                }
            }
            if cur_ops < best_vset_ops {
                best_vset_ops = cur_ops;
                best_vset_state = Some((st.clone(), base_bfs.clone()));
                steps_since_improve = 0;
            }
            if cfg.reg_aware && cur_eval.peak <= MAX_REGS + 2 {
                let tkey = (cur_ops, cur_eval.peak, cur_eval.reg_cost());
                if best_tight_state
                    .as_ref()
                    .is_none_or(|(bk, _, _)| tkey < *bk)
                {
                    best_tight_state = Some((tkey, st.clone(), base_bfs.clone()));
                }
            }
            let best_len = tracker.best_feasible.program.len();
            let (force_check, periodic_check) = if cfg.reg_aware {
                let f = (cur_ops < best_len && cur_eval.peak <= MAX_REGS + 2)
                    || (cur_ops + 2 < best_len && cur_eval.peak <= MAX_REGS + cfg.max_overflow);
                let p = accepted_since_check >= check_every
                    && cur_ops <= best_len
                    && cur_eval.peak <= MAX_REGS + 2;
                (f, p)
            } else {
                (
                    cur_ops < best_len,
                    accepted_since_check >= check_every && cur_ops <= best_len,
                )
            };
            if force_check || periodic_check {
                accepted_since_check = 0;
                let _ = check_and_record_feasible(puzzle, &st, &base_bfs, &mut tracker);
            }
        }
    }

    // Final feasibility check on the shortest overall and tight-register states observed.
    if let Some((ref bst, ref bbfs)) = best_vset_state {
        let _ = check_and_record_feasible(puzzle, bst, bbfs, &mut tracker);
    }
    if let Some((_, ref tst, ref tbfs)) = best_tight_state {
        let _ = check_and_record_feasible(puzzle, tst, tbfs, &mut tracker);
    }

    let initial_key = (
        initial.program.len(),
        initial.peak_regs,
        initial.dag.bit_sum(),
    );
    let final_key = (
        tracker.best_feasible.program.len(),
        tracker.best_feasible.peak_regs,
        tracker.best_feasible.dag.bit_sum(),
    );
    TriwalkOutcome {
        best: tracker.best_feasible,
        improved: final_key < initial_key,
        elites: tracker.elites,
        steps_attempted,
        moves_accepted,
        uphill_accepted,
        schedule_checks: tracker.schedule_checks,
        schedule_feasible: tracker.schedule_feasible,
        overflow_excursions,
        overflow_repairs,
        tier2b_rescues: tracker.tier2b_rescues,
        best_vset_ops,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accept_reg_transition_enforces_ceiling_and_guides_repair() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let ctx_zero = AcceptCtx {
            max_overflow: 0,
            lambda_eff: 0.03,
            temp: 1.0,
            neutral_accept_prob: 1.0,
        };
        let ev48 = zero_order_eval(48);
        let ev49 = zero_order_eval(49);
        assert_eq!(
            accept_reg_transition(
                RegMetrics {
                    ops: 100,
                    eval: &ev48,
                    bits: 500
                },
                RegMetrics {
                    ops: 99,
                    eval: &ev49,
                    bits: 490
                },
                ctx_zero,
                &mut rng
            ),
            (false, false)
        );

        let ctx_ov3 = AcceptCtx {
            max_overflow: 3,
            lambda_eff: 0.03,
            temp: 0.25,
            neutral_accept_prob: 1.0,
        };
        let ev52 = zero_order_eval(52);
        assert_eq!(
            accept_reg_transition(
                RegMetrics {
                    ops: 100,
                    eval: &ev48,
                    bits: 500
                },
                RegMetrics {
                    ops: 95,
                    eval: &ev52,
                    bits: 400
                },
                ctx_ov3,
                &mut rng
            ),
            (false, false)
        );

        // Repairing 49 -> 48 at equal ops strictly lowers combined energy and is accepted deterministically.
        assert!(
            accept_reg_transition(
                RegMetrics {
                    ops: 100,
                    eval: &ev49,
                    bits: 500
                },
                RegMetrics {
                    ops: 100,
                    eval: &ev48,
                    bits: 510
                },
                ctx_ov3,
                &mut rng
            )
            .0
        );

        // Dropping peak 49 -> 48 with a strong reg_cost reduction accepts +0 ops or even +1 ops at high lambda.
        let mut high_ev49 = zero_order_eval(49);
        high_ev49.near_full_sum = 40;
        let ctx_high = AcceptCtx {
            max_overflow: 3,
            lambda_eff: 0.09,
            temp: 0.05,
            neutral_accept_prob: 0.0,
        };
        // energy(100, 56, 0.09) = 105.04 > energy(101, 0, 0.09) = 101.00
        let (ok, up) = accept_reg_transition(
            RegMetrics {
                ops: 100,
                eval: &high_ev49,
                bits: 500,
            },
            RegMetrics {
                ops: 101,
                eval: &ev48,
                bits: 500,
            },
            ctx_high,
            &mut rng,
        );
        assert!(ok);
        assert!(up);
    }
}
