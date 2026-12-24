//! Exact Steiner-DAG Union Hypergraph recombiner, 3-stage pipeline, Tarjan SCC cycle cuts, RINS, clustered sweeps, and exact pebbling oracle.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use hashbrown::{HashMap, HashSet};
use slpebble_core::{
    CandidateDag, MAX_REGS, NodeId, NodeKind, Puzzle, Reg, ValueDag, verify_program,
};
use slpebble_pebble::{
    DEFAULT_MAX_SPLITS, ExactOrderOracle, PebbleError, PebbleResult, canonicalize_pebble_safe,
    compute_distinct_consumer_counts, eval_order, rematerialize_bottleneck,
};
use slpebble_store::HypergraphBridge;
use smallvec::SmallVec;

use crate::backend::{
    BackendChoice, ExactModel, ExactSolverBackend, LinearExprSpec, SolveConfig, SolveOutput,
    SolveStatus, SubprocessBackend, solve_with_choice,
};
use crate::error::CpsatError;
use crate::hypergraph::{MineConfig, UnionHypergraph};
use crate::scc::{tarjan_sccs, topo_or_cycles};

const ORACLE_MILP_OP_LIMIT: usize = 24;
const ORACLE_CUMULATIVE_OP_LIMIT: usize = 96;

enum BackendExecutor {
    Choice(BackendChoice),
    Persistent(SubprocessBackend),
}

impl BackendExecutor {
    fn from_choice(choice: &BackendChoice) -> Self {
        match choice {
            BackendChoice::Subprocess(cmd) => Self::Persistent(SubprocessBackend::new(cmd.clone())),
            other => Self::Choice(other.clone()),
        }
    }

    fn solve(&self, model: &ExactModel, cfg: &SolveConfig) -> Result<SolveOutput, CpsatError> {
        match self {
            Self::Choice(choice) => solve_with_choice(choice, model, cfg),
            Self::Persistent(sub) => sub.solve(model, cfg),
        }
    }

    fn supports_cumulative(&self) -> bool {
        matches!(
            self,
            Self::Choice(BackendChoice::OrTools | BackendChoice::Subprocess(_))
                | Self::Persistent(_)
        )
    }
}

/// Configuration for exact Union Hypergraph recombination.
#[derive(Clone, Debug)]
pub struct RecombineConfig {
    /// Solver engine (`Microlp`, `Pumpkin`, `Subprocess`, or `OrTools`).
    pub backend: BackendChoice,
    /// Shared per-puzzle wall-clock budget in seconds across all stages.
    pub time_limit_secs: f64,
    /// Worker threads for parallel backends (such as OR-Tools).
    pub num_workers: usize,
    /// Deterministic solver seed.
    pub seed: u32,
    /// Upfront rank-variable SCC size threshold (`2 <= |C| <= scc_rank_limit`).
    pub scc_rank_limit: usize,
    /// Maximum lazy cycle-elimination rounds per stage.
    pub max_cycle_cuts: usize,
    /// Maximum lazy 48-register pebbling no-good cuts.
    pub max_pebble_cuts: usize,
    /// Node count threshold triggering RINS consensus fixing across archive candidates.
    pub rins_node_threshold: usize,
    /// Instruction count threshold triggering RINS consensus fixing + clustered sweeps.
    pub rins_op_threshold: usize,
    /// Target count per overlapping window in clustered recombination sweeps.
    pub cluster_window: usize,
    /// Window stride in clustered recombination sweeps.
    pub cluster_stride: usize,
    /// Maximum number of target windows attempted per clustered sweep.
    pub max_cluster_windows: usize,
    /// Hypergraph cross-edge mining configuration.
    pub mine: MineConfig,
}

impl Default for RecombineConfig {
    fn default() -> Self {
        Self {
            backend: BackendChoice::Microlp,
            time_limit_secs: 2.0,
            num_workers: 4,
            seed: 42,
            scc_rank_limit: 400,
            max_cycle_cuts: 10,
            max_pebble_cuts: 4,
            rins_node_threshold: 4_000,
            rins_op_threshold: 400,
            cluster_window: 24,
            cluster_stride: 16,
            max_cluster_windows: 6,
            mine: MineConfig::default(),
        }
    }
}

/// Summary and best verified candidate produced by Union Hypergraph recombination.
#[derive(Clone, Debug)]
pub struct RecombineOutcome {
    /// Best verified 48-register candidate (improved or incumbent).
    pub candidate: CandidateDag,
    /// True when the returned candidate strictly improves on the input incumbent.
    pub improved: bool,
    /// Stage that produced the winning improvement (`0` none, `1` monotone, `2` bidirectional, `3` clustered).
    pub stage_won: u8,
    /// True if any solve stage hit `max_cycle_cuts` without reaching acyclicity.
    pub cycle_exhausted: bool,
    /// Number of lazy cycle-elimination rounds executed.
    pub cycle_cuts: usize,
    /// Number of lazy 48-register pebbling no-good cuts executed.
    pub pebble_cuts: usize,
    /// Hypergraph node count after reachability pruning.
    pub hypergraph_nodes: usize,
    /// Hypergraph edge count after reachability pruning.
    pub hypergraph_edges: usize,
    /// Final exact solver status observed.
    pub status: SolveStatus,
}

/// Exact CP-SAT / MILP read-before-write minimum-peak pebbling oracle (`ExactOrderOracle`).
#[derive(Clone, Debug)]
pub struct PebbleOrderOracle {
    /// Underlying exact backend.
    pub backend: BackendChoice,
    /// Per-query timeout in seconds.
    pub time_limit_secs: f64,
    /// Target peak register ceiling to enforce (`<= 48`).
    pub max_regs: u8,
    /// Return immediately on the first feasible schedule within `max_regs`.
    pub stop_on_first_feasible: bool,
}

impl Default for PebbleOrderOracle {
    fn default() -> Self {
        Self {
            backend: BackendChoice::Microlp,
            time_limit_secs: 0.5,
            max_regs: MAX_REGS as u8,
            stop_on_first_feasible: false,
        }
    }
}

impl PebbleOrderOracle {
    /// Solves the exact read-before-write pebbling model reusing `exec`, selecting the `O(m)`
    /// `AddCumulative` formulation (`ops <= 96`) on OR-Tools / subprocess backends and the
    /// time-indexed MILP formulation (`ops <= 24`) on pure-Rust backends.
    fn solve_rbw_exact_with(
        &self,
        dag: &ValueDag,
        exec: &BackendExecutor,
    ) -> (Vec<NodeId>, u8, bool) {
        if exec.supports_cumulative() {
            return self.solve_rbw_cumulative(dag, exec);
        }
        self.solve_rbw_time_indexed(dag, exec)
    }

    /// Exact `O(m)` `AddCumulative` read-before-write formulation (`ops <= 96`):
    /// ops occupy distinct times `1..=m`; referenced roots span `[0, t_last(r))`, non-sink ops
    /// span `[t_def, t_last)`, sink ops span `[t_def, t_def + 1)`, and unreferenced roots are omitted.
    fn solve_rbw_cumulative(
        &self,
        dag: &ValueDag,
        exec: &BackendExecutor,
    ) -> (Vec<NodeId>, u8, bool) {
        let op_nodes: Vec<usize> = dag
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(idx, node)| matches!(node.kind, NodeKind::Op { .. }).then_some(idx))
            .collect();
        let m = op_nodes.len();
        if m == 0 {
            return (Vec::new(), 0, true);
        }
        if m > ORACLE_CUMULATIVE_OP_LIMIT {
            return (Vec::new(), u8::MAX, false);
        }

        let n = dag.nodes.len();
        let mut node_to_op = vec![usize::MAX; n];
        for (oi, &ni) in op_nodes.iter().enumerate() {
            node_to_op[ni] = oi;
        }
        let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (oi, &ni) in op_nodes.iter().enumerate() {
            if let NodeKind::Op { left, right, .. } = dag.nodes[ni].kind {
                consumers[left.index()].push(oi);
                if right != left {
                    consumers[right.index()].push(oi);
                }
            }
        }
        let referenced_roots: Vec<usize> = (0..n)
            .filter(|&i| {
                matches!(dag.nodes[i].kind, NodeKind::Root { .. }) && !consumers[i].is_empty()
            })
            .collect();
        if referenced_roots.len() > usize::from(self.max_regs) {
            return (Vec::new(), self.max_regs.saturating_add(1), true);
        }

        let mut model = ExactModel::new();
        let m_i64 = i64::try_from(m).unwrap_or(i64::MAX);
        let t_def: Vec<usize> = (0..m).map(|_| model.add_int(1, m_i64)).collect();
        model.add_all_different(t_def.clone());

        for (vi, &ni) in op_nodes.iter().enumerate() {
            if let NodeKind::Op { left, right, .. } = dag.nodes[ni].kind {
                let ui_l = node_to_op[left.index()];
                if ui_l != usize::MAX {
                    model.add_le([(t_def[ui_l], 1), (t_def[vi], -1)], -1);
                }
                if right != left {
                    let ui_r = node_to_op[right.index()];
                    if ui_r != usize::MAX {
                        model.add_le([(t_def[ui_r], 1), (t_def[vi], -1)], -1);
                    }
                }
            }
        }

        let mut all_intervals = Vec::with_capacity(referenced_roots.len() + m);
        let make_t_last = |model: &mut ExactModel, cons: &[usize]| -> usize {
            if cons.len() == 1 {
                t_def[cons[0]]
            } else {
                let tl = model.add_int(1, m_i64);
                let cvars: Vec<usize> = cons.iter().map(|&ci| t_def[ci]).collect();
                model.add_max_equality(tl, cvars);
                tl
            }
        };

        for &ri in &referenced_roots {
            let t_last = make_t_last(&mut model, &consumers[ri]);
            all_intervals.push(model.add_interval(
                LinearExprSpec::constant(0),
                LinearExprSpec::var(t_last),
                LinearExprSpec::var(t_last),
            ));
        }
        for (oi, &ni) in op_nodes.iter().enumerate() {
            if consumers[ni].is_empty() {
                all_intervals.push(model.add_interval(
                    LinearExprSpec::var(t_def[oi]),
                    LinearExprSpec::constant(1),
                    LinearExprSpec::var_plus(t_def[oi], 1),
                ));
            } else {
                let t_last = make_t_last(&mut model, &consumers[ni]);
                let dur = model.add_int(1, m_i64);
                model.add_eq([(t_def[oi], 1), (dur, 1), (t_last, -1)], 0);
                all_intervals.push(model.add_interval(
                    LinearExprSpec::var(t_def[oi]),
                    LinearExprSpec::var(dur),
                    LinearExprSpec::var(t_last),
                ));
            }
        }

        let min_lb = i64::try_from(referenced_roots.len().max(1)).unwrap_or(1);
        let peak_var = model.add_int(min_lb, i64::from(self.max_regs));
        let demands = vec![LinearExprSpec::constant(1); all_intervals.len()];
        model.add_cumulative(all_intervals, demands, LinearExprSpec::var(peak_var));
        model.set_objective([(peak_var, 1)]);

        let cfg = SolveConfig {
            time_limit_secs: self.time_limit_secs,
            num_workers: 1,
            seed: 42,
            stop_after_first_solution: self.stop_on_first_feasible,
        };
        let Ok(sol) = exec.solve(&model, &cfg) else {
            return (Vec::new(), u8::MAX, false);
        };
        if sol.status == SolveStatus::Infeasible {
            return (Vec::new(), self.max_regs.saturating_add(1), true);
        }
        if !sol.status.is_feasible() {
            return (Vec::new(), u8::MAX, false);
        }

        let mut indexed: Vec<(i64, NodeId)> = op_nodes
            .iter()
            .enumerate()
            .map(|(oi, &ni)| (sol.values[t_def[oi]], NodeId(ni as u32)))
            .collect();
        indexed.sort_unstable_by_key(|&(t, _)| t);
        let order: Vec<NodeId> = indexed.into_iter().map(|(_, nid)| nid).collect();
        let (peak, _, _) = eval_order(dag, &order);
        (order, peak, sol.status == SolveStatus::Optimal)
    }

    /// Solves the exact time-indexed read-before-write pebbling model on small DAGs (`ops <= 24`).
    fn solve_rbw_time_indexed(
        &self,
        dag: &ValueDag,
        exec: &BackendExecutor,
    ) -> (Vec<NodeId>, u8, bool) {
        let op_nodes: Vec<usize> = dag
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(idx, node)| matches!(node.kind, NodeKind::Op { .. }).then_some(idx))
            .collect();
        let m = op_nodes.len();
        if m == 0 {
            return (Vec::new(), 0, true);
        }
        if m > ORACLE_MILP_OP_LIMIT {
            return (Vec::new(), u8::MAX, false);
        }

        let n = dag.nodes.len();
        let mut node_to_op = vec![usize::MAX; n];
        for (oi, &ni) in op_nodes.iter().enumerate() {
            node_to_op[ni] = oi;
        }
        let rem_counts = compute_distinct_consumer_counts(dag);
        let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (oi, &ni) in op_nodes.iter().enumerate() {
            if let NodeKind::Op { left, right, .. } = dag.nodes[ni].kind {
                consumers[left.index()].push(oi);
                if right != left {
                    consumers[right.index()].push(oi);
                }
            }
        }

        let mut model = ExactModel::new();
        let mut at = vec![vec![0usize; m]; m];
        for row in &mut at {
            for cell in row.iter_mut() {
                *cell = model.add_binary();
            }
        }
        for row in &at {
            model.add_eq(row.iter().map(|&v| (v, 1)), 1);
        }
        (0..m).for_each(|t| model.add_eq(at.iter().map(|row| (row[t], 1)), 1));

        for (vi, &ni) in op_nodes.iter().enumerate() {
            if let NodeKind::Op { left, right, .. } = dag.nodes[ni].kind {
                for dep in [left.index(), right.index()] {
                    let ui = node_to_op[dep];
                    if ui != usize::MAX {
                        let mut terms = Vec::with_capacity(2 * m);
                        for (t, _) in (0..m).enumerate() {
                            let c = i64::try_from(t).unwrap_or(i64::MAX);
                            terms.push((at[ui][t], c));
                            terms.push((at[vi][t], -c));
                        }
                        model.add_le(terms, -1);
                    }
                }
            }
        }

        let active_nodes: Vec<usize> = (0..n).filter(|&i| rem_counts[i] > 0).collect();
        let mut live_before = vec![vec![0usize; m]; active_nodes.len()];
        let mut at_or_after_need = vec![vec![0usize; m]; active_nodes.len()];

        for (ai, &ni) in active_nodes.iter().enumerate() {
            let is_root = matches!(dag.nodes[ni].kind, NodeKind::Root { .. });
            let op_idx = node_to_op[ni];
            for t in 0..m {
                live_before[ai][t] = model.add_binary();
                at_or_after_need[ai][t] = model.add_binary();

                for &ci in &consumers[ni] {
                    let mut step_terms: Vec<(usize, i64)> =
                        (t..m).map(|s| (at[ci][s], 1)).collect();
                    step_terms.push((at_or_after_need[ai][t], -1));
                    model.add_le(step_terms, 0);
                }

                if is_root {
                    model.add_ge([(live_before[ai][t], 1), (at_or_after_need[ai][t], -1)], 0);
                } else {
                    let mut terms: Vec<(usize, i64)> = (0..t).map(|s| (at[op_idx][s], 1)).collect();
                    terms.push((at_or_after_need[ai][t], 1));
                    terms.push((live_before[ai][t], -1));
                    model.add_le(terms, 1);
                }
            }
        }

        let peak_var = model.add_int(0, i64::from(self.max_regs));
        for t in 0..m {
            let has_dying = model.add_binary();
            let mut cf_vars = Vec::new();
            for (vi, &ni) in op_nodes.iter().enumerate() {
                if let NodeKind::Op { left, right, .. } = dag.nodes[ni].kind {
                    let ops = if left == right {
                        [Some(left.index()), None]
                    } else {
                        [Some(left.index()), Some(right.index())]
                    };
                    for u in ops.into_iter().flatten() {
                        let cf = model.add_binary();
                        model.add_le([(cf, 1), (at[vi][t], -1)], 0);
                        for &ci in &consumers[u] {
                            if ci != vi && t + 1 < m {
                                let mut terms: Vec<(usize, i64)> =
                                    ((t + 1)..m).map(|s| (at[ci][s], 1)).collect();
                                terms.push((cf, 1));
                                model.add_le(terms, 1);
                            }
                        }
                        cf_vars.push(cf);
                    }
                }
            }
            let mut sum_cf: Vec<(usize, i64)> = cf_vars.into_iter().map(|v| (v, 1)).collect();
            sum_cf.push((has_dying, -1));
            model.add_ge(sum_cf, 0);

            let mut pterms: Vec<(usize, i64)> = (0..active_nodes.len())
                .map(|ai| (live_before[ai][t], 1))
                .collect();
            pterms.push((has_dying, -1));
            pterms.push((peak_var, -1));
            model.add_le(pterms, -1);
        }

        model.set_objective([(peak_var, 1)]);
        let cfg = SolveConfig {
            time_limit_secs: self.time_limit_secs,
            num_workers: 1,
            seed: 42,
            stop_after_first_solution: self.stop_on_first_feasible,
        };
        let Ok(sol) = exec.solve(&model, &cfg) else {
            return (Vec::new(), u8::MAX, false);
        };

        if sol.status == SolveStatus::Infeasible {
            return (Vec::new(), self.max_regs.saturating_add(1), true);
        }
        if !sol.status.is_feasible() {
            return (Vec::new(), u8::MAX, false);
        }

        let mut order = Vec::with_capacity(m);
        for t in 0..m {
            for (oi, &ni) in op_nodes.iter().enumerate() {
                if sol.values[at[oi][t]] == 1 {
                    order.push(NodeId(ni as u32));
                    break;
                }
            }
        }
        if order.len() != m {
            return (Vec::new(), u8::MAX, false);
        }
        let (peak, _, _) = eval_order(dag, &order);
        (order, peak, sol.status == SolveStatus::Optimal)
    }
}

struct SharedOracle<'a> {
    inner: &'a PebbleOrderOracle,
    exec: &'a BackendExecutor,
}

impl ExactOrderOracle for SharedOracle<'_> {
    fn find_min_peak_order(
        &self,
        _puzzle: &Puzzle,
        dag: &ValueDag,
    ) -> Result<(Vec<NodeId>, u8, bool), PebbleError> {
        Ok(self.inner.solve_rbw_exact_with(dag, self.exec))
    }
}

impl ExactOrderOracle for PebbleOrderOracle {
    fn find_min_peak_order(
        &self,
        _puzzle: &Puzzle,
        dag: &ValueDag,
    ) -> Result<(Vec<NodeId>, u8, bool), PebbleError> {
        let exec = BackendExecutor::from_choice(&self.backend);
        Ok(self.solve_rbw_exact_with(dag, &exec))
    }
}

#[must_use]
fn cand_score(cand: &CandidateDag) -> (usize, u8, u64) {
    (cand.program.len(), cand.peak_regs, cand.dag.bit_sum())
}

fn ancestor_cone_edges(
    num_nodes: usize,
    antichain: &[NodeId],
    dag: &ValueDag,
    topo_order: &[usize],
    selected_edge: &[Option<usize>],
    hg: &UnionHypergraph,
) -> Vec<usize> {
    let mut target_vals: HashSet<u64> = antichain
        .iter()
        .filter_map(|nid| dag.nodes.get(nid.index()).map(|n| n.val))
        .collect();
    if target_vals.is_empty() {
        return topo_order
            .iter()
            .filter_map(|&v| selected_edge[v])
            .collect();
    }

    let mut visited = vec![false; num_nodes];
    let mut queue = VecDeque::new();
    for val in target_vals.drain() {
        if let Some(v) = hg.node_of(val)
            && !visited[v]
        {
            visited[v] = true;
            queue.push_back(v);
        }
    }

    let mut edges = Vec::new();
    while let Some(v) = queue.pop_front() {
        if let Some(e_idx) = selected_edge[v] {
            edges.push(e_idx);
            for &u in &hg.edges[e_idx].operands {
                if !visited[u] {
                    visited[u] = true;
                    queue.push_back(u);
                }
            }
        }
    }
    edges.sort_unstable();
    edges.dedup();
    edges
}

/// Computes non-root Tarjan SCCs, adding upfront rank inequalities for small SCCs (`2 <= |C| <= scc_rank_limit`)
/// bounded by `op_budget` and explicit 2-cycle exclusion bans for all cyclic SCCs, plus valid rank hints.
fn add_scc_and_two_cycle_constraints(
    model: &mut ExactModel,
    hg: &UnionHypergraph,
    y_var: &[usize],
    scc_rank_limit: usize,
    op_budget: usize,
    incumbent_topo_rank: Option<&[usize]>,
) {
    let n = hg.nodes.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for e in &hg.edges {
        for &u in &e.operands {
            if !hg.nodes[u].is_root && !hg.nodes[e.head].is_root {
                adj[u].push(e.head);
            }
        }
    }
    for row in &mut adj {
        row.sort_unstable();
        row.dedup();
    }

    let sccs = tarjan_sccs(n, &adj);
    let mut node_scc = vec![usize::MAX; n];
    for (cid, comp) in sccs.iter().enumerate() {
        for &v in comp {
            node_scc[v] = cid;
        }
    }

    for (cid, comp) in sccs.iter().enumerate() {
        if comp.len() < 2 {
            continue;
        }

        if comp.len() <= scc_rank_limit {
            let c_len_usize = comp.len().min(op_budget.max(2)).max(2);
            let c_len = i64::try_from(c_len_usize).unwrap_or(i64::MAX);
            let mut rank_var: HashMap<usize, usize> = HashMap::with_capacity(comp.len());
            let mut sorted_comp = comp.clone();
            if let Some(ranks) = incumbent_topo_rank {
                sorted_comp.sort_by_key(|&v| ranks[v]);
            }
            for (local_r, &v) in sorted_comp.iter().enumerate() {
                let rv = model.add_int(0, c_len - 1);
                if incumbent_topo_rank.is_some() {
                    let hint_val = i64::try_from(local_r).unwrap_or(0).min(c_len - 1);
                    model.add_hint(rv, hint_val);
                }
                rank_var.insert(v, rv);
            }
            for &v in comp {
                let mut by_pred: HashMap<usize, Vec<usize>> = HashMap::new();
                for &ei in &hg.nodes[v].in_edges {
                    for &u in &hg.edges[ei].operands {
                        if u != v && node_scc[u] == cid {
                            by_pred.entry(u).or_default().push(ei);
                        }
                    }
                }
                for (u, elist) in by_pred {
                    let ru = rank_var[&u];
                    let rv = rank_var[&v];
                    let mut terms: Vec<(usize, i64)> =
                        elist.into_iter().map(|ei| (y_var[ei], c_len)).collect();
                    terms.push((ru, 1));
                    terms.push((rv, -1));
                    model.add_le(terms, c_len - 1);
                }
            }
        }

        // Ban all direct 2-cycles {u <-> v} upfront in every non-trivial SCC.
        let mut dir_edges: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        for &v in comp {
            for &ei in &hg.nodes[v].in_edges {
                for &u in &hg.edges[ei].operands {
                    if u != v && node_scc[u] == cid {
                        dir_edges.entry((u, v)).or_default().push(ei);
                    }
                }
            }
        }
        for (&(u, v), fwd_list) in &dir_edges {
            if u < v
                && let Some(rev_list) = dir_edges.get(&(v, u))
            {
                let mut terms: Vec<(usize, i64)> =
                    Vec::with_capacity(fwd_list.len() + rev_list.len());
                for &ei in fwd_list {
                    terms.push((y_var[ei], 1));
                }
                for &ei in rev_list {
                    terms.push((y_var[ei], 1));
                }
                model.add_le(terms, 1);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct RecombineVars<'a> {
    x_var: &'a [Option<usize>],
    y_var: &'a [usize],
}

fn add_lazy_cycle_cuts(
    model: &mut ExactModel,
    hg: &UnionHypergraph,
    vars: RecombineVars<'_>,
    is_active: &[bool],
    selected_edge: &[Option<usize>],
    preds: &[SmallVec<[usize; 2]>],
    cycles: &[Vec<usize>],
) -> usize {
    let x_var = vars.x_var;
    let y_var = vars.y_var;
    let n = hg.nodes.len();
    let mut added = 0usize;

    for cyc in cycles {
        let mut in_cyc = vec![false; n];
        let mut cyc_edges = Vec::with_capacity(cyc.len());
        for &v in cyc {
            in_cyc[v] = true;
            if let Some(ei) = selected_edge[v] {
                cyc_edges.push(y_var[ei]);
            }
        }
        if cyc_edges.len() >= 2 {
            let rhs = i64::try_from(cyc_edges.len()).unwrap_or(i64::MAX) - 1;
            model.add_le(cyc_edges.into_iter().map(|yv| (yv, 1)), rhs);
            added += 1;
        }
        let mut ext_edges = Vec::new();
        for &v in cyc {
            for &ei in &hg.nodes[v].in_edges {
                if hg.edges[ei].operands.iter().all(|&u| !in_cyc[u]) {
                    ext_edges.push(y_var[ei]);
                }
            }
        }
        for &rep in cyc.iter().take(6) {
            if let Some(xv) = x_var[rep] {
                let mut terms: Vec<(usize, i64)> = ext_edges.iter().map(|&yv| (yv, 1)).collect();
                terms.push((xv, -1));
                model.add_ge(terms, 0);
            }
        }
    }

    // Also emit an external-support cut per non-trivial active SCC to eliminate multi-chord webs.
    let mut active_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for v in 0..n {
        if is_active[v] {
            for &u in &preds[v] {
                if is_active[u] {
                    active_adj[u].push(v);
                }
            }
        }
    }
    for comp in tarjan_sccs(n, &active_adj) {
        if comp.len() < 2 {
            continue;
        }
        let mut in_comp = vec![false; n];
        for &v in &comp {
            in_comp[v] = true;
        }
        let mut ext_edges = Vec::new();
        for &v in &comp {
            for &ei in &hg.nodes[v].in_edges {
                if hg.edges[ei].operands.iter().all(|&u| !in_comp[u]) {
                    ext_edges.push(y_var[ei]);
                }
            }
        }
        for &rep in comp.iter().take(4) {
            if let Some(xv) = x_var[rep] {
                let mut terms: Vec<(usize, i64)> = ext_edges.iter().map(|&yv| (yv, 1)).collect();
                terms.push((xv, -1));
                model.add_ge(terms, 0);
            }
        }
    }

    added.max(cycles.len())
}

fn incumbent_node_ranks(hg: &UnionHypergraph, dag: &ValueDag) -> Option<(Vec<usize>, Vec<usize>)> {
    let inc_edges = hg.dag_edge_indices(dag)?;
    let n = hg.nodes.len();
    let mut rank = vec![usize::MAX; n];
    for (step, node) in dag.nodes.iter().enumerate() {
        if let Some(v) = hg.node_of(node.val)
            && !hg.nodes[v].is_root
            && rank[v] == usize::MAX
        {
            rank[v] = step;
        }
    }
    Some((inc_edges, rank))
}

/// Runs exact Steiner-DAG hypergraph recombination over candidate DAGs using a 3-stage pipeline
/// under a shared wall-clock budget.
pub fn recombine_candidates(
    puzzle: &Puzzle,
    candidates: &[CandidateDag],
    bridges: &[HypergraphBridge],
    cfg: &RecombineConfig,
) -> Result<RecombineOutcome, CpsatError> {
    assert!(
        !candidates.is_empty(),
        "recombine_candidates requires at least one verified candidate"
    );

    let total_budget = Duration::from_secs_f64(cfg.time_limit_secs.max(0.1));
    let total_deadline = Instant::now() + total_budget;

    let mut best_cand = candidates
        .iter()
        .min_by_key(|c| cand_score(c))
        .cloned()
        .unwrap();
    let orig_score = cand_score(&best_cand);
    let exec = BackendExecutor::from_choice(&cfg.backend);

    let dag_refs: Vec<&ValueDag> = candidates.iter().map(|c| &c.dag).collect();

    // Stage 1: Monotone candidate-union + Add/Mul edges (near-acyclic, rapid global solve).
    let stage1_mine = MineConfig {
        include_reverse_edges: false,
        enable_bridges: false,
        ..cfg.mine
    };
    let hg1 = UnionHypergraph::build(puzzle, &dag_refs, bridges, &stage1_mine);
    let mut total_cycle_cuts = 0usize;
    let mut total_pebble_cuts = 0usize;
    let mut cycle_exhausted = false;
    let mut stage_won = 0u8;
    let mut last_status = SolveStatus::Optimal;
    let reported_nodes = hg1.nodes.len();
    let reported_edges = hg1.edges.len();
    let req_targets = puzzle.required_targets();
    let can_s2 = cfg.mine.include_reverse_edges && reported_nodes <= 2_000;
    let can_s3 = req_targets.len() > cfg.cluster_window;

    if !hg1.target_nodes.is_empty() && !hg1.edges.is_empty() {
        let mut consensus = Vec::new();
        let apply_rins = candidates.len() >= 2
            && (hg1.nodes.len() > cfg.rins_node_threshold
                || best_cand.program.len() >= cfg.rins_op_threshold);
        if apply_rins {
            let mut common = candidates[0].dag.distinct_op_values();
            for c in &candidates[1..] {
                let s = c.dag.distinct_op_values();
                common.retain(|v| s.contains(v));
            }
            consensus.extend(common);
            consensus.sort_unstable();
        }
        let rem_s1 = total_deadline
            .saturating_duration_since(Instant::now())
            .as_secs_f64();
        let s1_deadline = if !can_s2 && !can_s3 {
            total_deadline
        } else {
            let s1_frac = if !can_s2 || !can_s3 { 0.65 } else { 0.50 };
            (Instant::now() + Duration::from_secs_f64((rem_s1 * s1_frac).max(0.05)))
                .min(total_deadline)
        };
        let out1 = solve_hypergraph_inner(
            puzzle,
            &hg1,
            &best_cand,
            &consensus,
            cfg,
            &exec,
            s1_deadline,
        )?;
        total_cycle_cuts += out1.cycle_cuts;
        total_pebble_cuts += out1.pebble_cuts;
        cycle_exhausted |= out1.cycle_exhausted;
        last_status = out1.status;
        if cand_score(&out1.candidate) < cand_score(&best_cand) {
            best_cand = out1.candidate;
            stage_won = 1;
        }
    }

    // Stage 2: Bidirectional Sub/Div + optional 1-node bridges on bounded hypergraphs.
    let rem_after_s1 = total_deadline.saturating_duration_since(Instant::now());
    if rem_after_s1.as_secs_f64() >= 0.10 && can_s2 {
        let stage2_mine = MineConfig {
            include_reverse_edges: true,
            enable_bridges: cfg.mine.enable_bridges && reported_nodes <= 800,
            ..cfg.mine
        };
        let mut s2_dags = dag_refs.clone();
        if stage_won != 0 {
            s2_dags.push(&best_cand.dag);
        }
        let hg2 = UnionHypergraph::build(puzzle, &s2_dags, bridges, &stage2_mine);
        if !hg2.target_nodes.is_empty() && !hg2.edges.is_empty() {
            let rem_s2_avail = total_deadline
                .saturating_duration_since(Instant::now())
                .as_secs_f64();
            let s2_deadline = if can_s3 {
                (Instant::now() + Duration::from_secs_f64((rem_s2_avail * 0.50).max(0.05)))
                    .min(total_deadline)
            } else {
                total_deadline
            };
            let out2 =
                solve_hypergraph_inner(puzzle, &hg2, &best_cand, &[], cfg, &exec, s2_deadline)?;
            total_cycle_cuts += out2.cycle_cuts;
            total_pebble_cuts += out2.pebble_cuts;
            cycle_exhausted |= out2.cycle_exhausted;
            last_status = out2.status;
            if cand_score(&out2.candidate) < cand_score(&best_cand) {
                best_cand = out2.candidate;
                stage_won = 2;
            }
        }
    }

    // Stage 3: Anchored overlapping target-cluster sub-hypergraph sweep for multi-target puzzles.
    let rem_after_s2 = total_deadline.saturating_duration_since(Instant::now());
    if rem_after_s2.as_secs_f64() >= 0.10 && can_s3 {
        let out3 = recombine_clustered(
            puzzle,
            &dag_refs,
            bridges,
            &best_cand,
            cfg,
            &exec,
            total_deadline,
        )?;
        total_cycle_cuts += out3.cycle_cuts;
        total_pebble_cuts += out3.pebble_cuts;
        cycle_exhausted |= out3.cycle_exhausted;
        last_status = out3.status;
        if cand_score(&out3.candidate) < cand_score(&best_cand) {
            best_cand = out3.candidate;
            if stage_won == 0 {
                stage_won = 3;
            }
        }
    }

    Ok(RecombineOutcome {
        improved: cand_score(&best_cand) < orig_score,
        candidate: best_cand,
        stage_won,
        cycle_exhausted,
        cycle_cuts: total_cycle_cuts,
        pebble_cuts: total_pebble_cuts,
        hypergraph_nodes: reported_nodes,
        hypergraph_edges: reported_edges,
        status: last_status,
    })
}

fn solve_hypergraph_inner(
    puzzle: &Puzzle,
    hg: &UnionHypergraph,
    incumbent: &CandidateDag,
    consensus_vals: &[u64],
    cfg: &RecombineConfig,
    exec: &BackendExecutor,
    deadline: Instant,
) -> Result<RecombineOutcome, CpsatError> {
    let inc_ops = incumbent.program.len();
    if inc_ops <= 1 {
        return Ok(RecombineOutcome {
            improved: false,
            candidate: incumbent.clone(),
            stage_won: 0,
            cycle_exhausted: false,
            cycle_cuts: 0,
            pebble_cuts: 0,
            hypergraph_nodes: hg.nodes.len(),
            hypergraph_edges: hg.edges.len(),
            status: SolveStatus::Optimal,
        });
    }
    let op_cutoff = inc_ops - 1;
    let (pruned_hg, bstats) = hg.prune_bonoron(Some(op_cutoff), true);
    if bstats.proven_infeasible {
        return Ok(RecombineOutcome {
            improved: false,
            candidate: incumbent.clone(),
            stage_won: 0,
            cycle_exhausted: false,
            cycle_cuts: 0,
            pebble_cuts: 0,
            hypergraph_nodes: hg.nodes.len(),
            hypergraph_edges: hg.edges.len(),
            status: SolveStatus::Infeasible,
        });
    }
    let mut best_out = solve_hypergraph_core(
        puzzle,
        &pruned_hg,
        incumbent,
        consensus_vals,
        cfg,
        exec,
        deadline,
    )?;
    if best_out.pebble_cuts > 0
        && !best_out.improved
        && bstats.dominated_edges_removed > 0
        && deadline
            .saturating_duration_since(Instant::now())
            .as_secs_f64()
            >= 0.15
    {
        let (fallback_hg, fb_stats) = hg.prune_bonoron(Some(op_cutoff), false);
        if !fb_stats.proven_infeasible {
            let fb_out = solve_hypergraph_core(
                puzzle,
                &fallback_hg,
                &best_out.candidate,
                consensus_vals,
                cfg,
                exec,
                deadline,
            )?;
            let sum_cycle_cuts = best_out.cycle_cuts + fb_out.cycle_cuts;
            let sum_pebble_cuts = best_out.pebble_cuts + fb_out.pebble_cuts;
            let cyc_ex = best_out.cycle_exhausted || fb_out.cycle_exhausted;
            if cand_score(&fb_out.candidate) < cand_score(&best_out.candidate) {
                best_out = fb_out;
                best_out.improved = cand_score(&best_out.candidate) < cand_score(incumbent);
            } else {
                best_out.status = fb_out.status;
            }
            best_out.cycle_cuts = sum_cycle_cuts;
            best_out.pebble_cuts = sum_pebble_cuts;
            best_out.cycle_exhausted = cyc_ex;
        }
    }
    best_out.hypergraph_nodes = hg.nodes.len();
    best_out.hypergraph_edges = hg.edges.len();
    Ok(best_out)
}

fn solve_hypergraph_core(
    puzzle: &Puzzle,
    hg: &UnionHypergraph,
    incumbent: &CandidateDag,
    consensus_vals: &[u64],
    cfg: &RecombineConfig,
    exec: &BackendExecutor,
    deadline: Instant,
) -> Result<RecombineOutcome, CpsatError> {
    let n = hg.nodes.len();
    let m = hg.edges.len();
    let inc_ops = incumbent.program.len();
    if inc_ops <= 1 {
        return Ok(RecombineOutcome {
            improved: false,
            candidate: incumbent.clone(),
            stage_won: 0,
            cycle_exhausted: false,
            cycle_cuts: 0,
            pebble_cuts: 0,
            hypergraph_nodes: n,
            hypergraph_edges: m,
            status: SolveStatus::Optimal,
        });
    }
    let op_cutoff = inc_ops - 1;

    let mut model = ExactModel::new();
    let mut x_var = vec![None; n];
    for (v, hnode) in hg.nodes.iter().enumerate() {
        if !hnode.is_root {
            x_var[v] = Some(model.add_binary());
        }
    }
    let y_var: Vec<usize> = (0..m).map(|_| model.add_binary()).collect();

    let obj_terms: Vec<(usize, i64)> = x_var.iter().flatten().map(|&xv| (xv, 1)).collect();
    model.add_le(
        obj_terms.clone(),
        i64::try_from(op_cutoff).unwrap_or(i64::MAX),
    );
    model.set_objective(obj_terms);

    for &t in &hg.target_nodes {
        if let Some(xv) = x_var[t] {
            model.add_eq([(xv, 1)], 1);
        }
    }

    let mut is_rins_pinned = vec![false; n];
    for &val in consensus_vals {
        if let Some(v) = hg.node_of(val)
            && !hg.nodes[v].is_root
            && !hg.nodes[v].is_target
            && let Some(xv) = x_var[v]
        {
            model.add_eq([(xv, 1)], 1);
            is_rins_pinned[v] = true;
        }
    }

    for (v, hnode) in hg.nodes.iter().enumerate() {
        if let Some(xv) = x_var[v] {
            if hnode.in_edges.is_empty() {
                model.add_eq([(xv, 1)], 0);
            } else {
                let mut terms: Vec<(usize, i64)> =
                    hnode.in_edges.iter().map(|&ei| (y_var[ei], 1)).collect();
                terms.push((xv, -1));
                model.add_eq(terms, 0);
            }
            if !hnode.is_target && !is_rins_pinned[v] {
                let mut out_terms: Vec<(usize, i64)> =
                    hnode.out_edges.iter().map(|&ei| (y_var[ei], 1)).collect();
                out_terms.push((xv, -1));
                model.add_ge(out_terms, 0);
            }
        }
    }

    for hnode in &hg.nodes {
        if hnode.is_root || hnode.in_edges.is_empty() {
            continue;
        }
        let mut by_operand: HashMap<usize, Vec<usize>> = HashMap::new();
        for &ei in &hnode.in_edges {
            for &u in &hg.edges[ei].operands {
                if !hg.nodes[u].is_root {
                    by_operand.entry(u).or_default().push(ei);
                }
            }
        }
        for (u, elist) in by_operand {
            if let Some(xu) = x_var[u] {
                let mut terms: Vec<(usize, i64)> =
                    elist.into_iter().map(|ei| (y_var[ei], 1)).collect();
                terms.push((xu, -1));
                model.add_le(terms, 0);
            }
        }
    }

    let inc_info = incumbent_node_ranks(hg, &incumbent.dag);
    add_scc_and_two_cycle_constraints(
        &mut model,
        hg,
        &y_var,
        cfg.scc_rank_limit,
        op_cutoff,
        inc_info.as_ref().map(|(_, r)| r.as_slice()),
    );

    if let Some((ref inc_edges, _)) = inc_info {
        let mut active_nodes = vec![false; n];
        let mut active_edges = vec![false; m];
        for &ei in inc_edges {
            active_edges[ei] = true;
            active_nodes[hg.edges[ei].head] = true;
        }
        for (v, xv_opt) in x_var.iter().enumerate() {
            if let Some(xv) = xv_opt {
                model.add_hint(*xv, i64::from(active_nodes[v]));
            }
        }
        for (ei, &yv) in y_var.iter().enumerate() {
            model.add_hint(yv, i64::from(active_edges[ei]));
        }
    }

    let oracle = PebbleOrderOracle {
        backend: cfg.backend.clone(),
        time_limit_secs: 0.25,
        max_regs: MAX_REGS as u8,
        stop_on_first_feasible: true,
    };
    let shared_oracle = SharedOracle {
        inner: &oracle,
        exec,
    };

    let mut best_cand = incumbent.clone();
    let orig_score = cand_score(incumbent);
    let mut total_cycle_cuts = 0usize;
    let mut total_pebble_cuts = 0usize;
    let mut cycle_exhausted = false;
    let mut last_status = SolveStatus::Unknown;

    for pebble_round in 0..=cfg.max_pebble_cuts {
        if deadline
            .saturating_duration_since(Instant::now())
            .as_secs_f64()
            < 0.05
        {
            break;
        }
        let mut acyclic_solution: Option<(Vec<usize>, Vec<Option<usize>>)> = None;

        for cycle_round in 0..=cfg.max_cycle_cuts {
            let rem = deadline
                .saturating_duration_since(Instant::now())
                .as_secs_f64();
            if rem < 0.05 {
                break;
            }
            let rounds_left = (cfg.max_cycle_cuts + 1).saturating_sub(cycle_round).max(1) as f64;
            let round_budget = (rem / rounds_left).max(0.05).min(rem);
            let round_seed = (cfg
                .seed
                .wrapping_add((pebble_round * 31 + cycle_round * 7) as u32))
                & 0x7FFF_FFFF;
            let solve_cfg = SolveConfig {
                time_limit_secs: round_budget,
                num_workers: cfg.num_workers,
                seed: round_seed,
                stop_after_first_solution: false,
            };
            let out = exec.solve(&model, &solve_cfg)?;
            last_status = out.status;
            if !out.status.is_feasible() {
                break;
            }

            let mut is_active = vec![false; n];
            let mut selected_edge: Vec<Option<usize>> = vec![None; n];
            let mut preds: Vec<SmallVec<[usize; 2]>> = vec![SmallVec::new(); n];

            for (v, hnode) in hg.nodes.iter().enumerate() {
                if hnode.is_root {
                    is_active[v] = true;
                } else if let Some(xv) = x_var[v]
                    && out.values[xv] == 1
                {
                    is_active[v] = true;
                    if let Some(&chosen) = hnode
                        .in_edges
                        .iter()
                        .find(|&&ei| out.values[y_var[ei]] == 1)
                    {
                        selected_edge[v] = Some(chosen);
                        for &u in &hg.edges[chosen].operands {
                            if !hg.nodes[u].is_root {
                                preds[v].push(u);
                            }
                        }
                    }
                }
            }

            match topo_or_cycles(n, &is_active, &preds) {
                Ok(order) => {
                    acyclic_solution = Some((order, selected_edge));
                    break;
                }
                Err(cycles) => {
                    if cycles.is_empty() {
                        break;
                    }
                    if cycle_round == cfg.max_cycle_cuts {
                        cycle_exhausted = true;
                        break;
                    }
                    total_cycle_cuts += add_lazy_cycle_cuts(
                        &mut model,
                        hg,
                        RecombineVars {
                            x_var: &x_var,
                            y_var: &y_var,
                        },
                        &is_active,
                        &selected_edge,
                        &preds,
                        &cycles,
                    );
                }
            }
        }

        let Some((topo_order, selected_edge)) = acyclic_solution else {
            break;
        };

        let Ok(mut dag) = hg.build_value_dag(puzzle, &topo_order, &selected_edge) else {
            break;
        };
        let selected_list: Vec<usize> = topo_order
            .iter()
            .filter_map(|&v| selected_edge[v])
            .collect();

        let (final_dag, pebble_res) =
            rematerialize_bottleneck(puzzle, &dag, Some(&shared_oracle), DEFAULT_MAX_SPLITS)?;

        match pebble_res {
            PebbleResult::Feasible { program, peak_regs }
            | PebbleResult::Rematerialized {
                program, peak_regs, ..
            } => {
                dag = final_dag;
                if verify_program(puzzle, &program).is_ok() {
                    let cand = CandidateDag {
                        dag,
                        program,
                        peak_regs,
                        provenance: "cpsat_recombine".to_owned(),
                        discovery_cost_sec: 0.0,
                    };
                    if cand_score(&cand) < cand_score(&best_cand) {
                        best_cand = cand;
                    }
                }
                break;
            }
            PebbleResult::Infeasible {
                bottleneck_antichain,
                proven_exact,
                ..
            } => {
                total_pebble_cuts += 1;
                let cut_edges = if proven_exact && !bottleneck_antichain.is_empty() {
                    let cone = ancestor_cone_edges(
                        n,
                        &bottleneck_antichain,
                        &dag,
                        &topo_order,
                        &selected_edge,
                        hg,
                    );
                    if cone.is_empty() { selected_list } else { cone }
                } else {
                    selected_list
                };
                if cut_edges.is_empty() {
                    break;
                }
                let rhs = i64::try_from(cut_edges.len()).unwrap_or(i64::MAX) - 1;
                model.add_le(cut_edges.into_iter().map(|ei| (y_var[ei], 1)), rhs);
            }
        }
    }

    Ok(RecombineOutcome {
        improved: cand_score(&best_cand) < orig_score,
        candidate: best_cand,
        stage_won: 0,
        cycle_exhausted,
        cycle_cuts: total_cycle_cuts,
        pebble_cuts: total_pebble_cuts,
        hypergraph_nodes: n,
        hypergraph_edges: m,
        status: last_status,
    })
}

fn recombine_clustered(
    puzzle: &Puzzle,
    dag_refs: &[&ValueDag],
    bridges: &[HypergraphBridge],
    incumbent: &CandidateDag,
    cfg: &RecombineConfig,
    exec: &BackendExecutor,
    total_deadline: Instant,
) -> Result<RecombineOutcome, CpsatError> {
    let req = puzzle.required_targets();
    let mut best = incumbent.clone();
    let orig_score = cand_score(incumbent);
    let mut cycle_cuts = 0usize;
    let mut pebble_cuts = 0usize;
    let mut cycle_exhausted = false;
    let mut last_status = SolveStatus::Optimal;

    if req.is_empty() {
        return Ok(RecombineOutcome {
            candidate: best,
            improved: false,
            stage_won: 0,
            cycle_exhausted: false,
            cycle_cuts: 0,
            pebble_cuts: 0,
            hypergraph_nodes: 0,
            hypergraph_edges: 0,
            status: last_status,
        });
    }

    let step = cfg.cluster_stride.max(1);
    let win = cfg.cluster_window.max(1).min(req.len());
    let start_offset = ((cfg.seed as usize).wrapping_mul(step)) % req.len();

    let cluster_mine = MineConfig {
        max_mine_nodes: 2_500,
        max_mined_edges: 2_000,
        max_bridge_nodes: 0,
        enable_bridges: false,
        include_reverse_edges: cfg.mine.include_reverse_edges,
    };

    for windows_run in 0..cfg.max_cluster_windows {
        if windows_run * step >= req.len() {
            break;
        }
        let rem_total = total_deadline
            .saturating_duration_since(Instant::now())
            .as_secs_f64();
        if rem_total < 0.08 {
            break;
        }
        let offset = (start_offset + windows_run * step) % req.len();
        let window_vec: Vec<u64> = (0..win).map(|k| req[(offset + k) % req.len()]).collect();
        let window_set: HashSet<u64> = window_vec.iter().copied().collect();

        // Non-descendant values of `window_set`: everything feeding targets outside `window_set`.
        let mut outside_needed = vec![false; best.dag.nodes.len()];
        let mut outside_vals_set: HashSet<u64> = req
            .iter()
            .copied()
            .filter(|t| !window_set.contains(t))
            .collect();
        for (idx, node) in best.dag.nodes.iter().enumerate() {
            if outside_vals_set.remove(&node.val) {
                outside_needed[idx] = true;
            }
        }
        for idx in (0..best.dag.nodes.len()).rev() {
            if outside_needed[idx]
                && let NodeKind::Op { left, right, .. } = best.dag.nodes[idx].kind
            {
                outside_needed[left.index()] = true;
                outside_needed[right.index()] = true;
            }
        }

        let mut extra_anchors: Vec<u64> = Vec::new();
        let mut seen_anchor: HashSet<u64> = puzzle.starting_values.iter().copied().collect();
        for (idx, node) in best.dag.nodes.iter().enumerate() {
            if outside_needed[idx] && seen_anchor.insert(node.val) {
                extra_anchors.push(node.val);
            }
        }

        let mut win_dags = dag_refs.to_vec();
        win_dags.push(&best.dag);
        let sub_hg = UnionHypergraph::build_with_anchors(
            puzzle,
            &extra_anchors,
            Some(&window_vec),
            &win_dags,
            bridges,
            &cluster_mine,
        );

        let win_share = rem_total / ((cfg.max_cluster_windows - windows_run) as f64).max(1.0);
        let win_deadline = Instant::now() + Duration::from_secs_f64(win_share.max(0.08));

        if !sub_hg.target_nodes.is_empty() && !sub_hg.edges.is_empty() {
            let sub_out = solve_hypergraph_sub(
                &sub_hg,
                &best,
                &outside_needed,
                puzzle,
                cfg,
                exec,
                win_deadline.min(total_deadline),
            )?;
            cycle_cuts += sub_out.cycle_cuts;
            pebble_cuts += sub_out.pebble_cuts;
            cycle_exhausted |= sub_out.cycle_exhausted;
            last_status = sub_out.status;
            if cand_score(&sub_out.candidate) < cand_score(&best) {
                best = sub_out.candidate;
            }
        }
    }

    Ok(RecombineOutcome {
        improved: cand_score(&best) < orig_score,
        candidate: best,
        stage_won: 0,
        cycle_exhausted,
        cycle_cuts,
        pebble_cuts,
        hypergraph_nodes: 0,
        hypergraph_edges: 0,
        status: last_status,
    })
}

fn solve_hypergraph_sub(
    sub_hg: &UnionHypergraph,
    incumbent: &CandidateDag,
    outside_needed: &[bool],
    real_puzzle: &Puzzle,
    cfg: &RecombineConfig,
    exec: &BackendExecutor,
    deadline: Instant,
) -> Result<RecombineOutcome, CpsatError> {
    let inc_non_outside_ops = incumbent
        .dag
        .nodes
        .iter()
        .enumerate()
        .filter(|&(i, node)| !outside_needed[i] && matches!(node.kind, NodeKind::Op { .. }))
        .count();
    if inc_non_outside_ops == 0 {
        return Ok(RecombineOutcome {
            improved: false,
            candidate: incumbent.clone(),
            stage_won: 0,
            cycle_exhausted: false,
            cycle_cuts: 0,
            pebble_cuts: 0,
            hypergraph_nodes: sub_hg.nodes.len(),
            hypergraph_edges: sub_hg.edges.len(),
            status: SolveStatus::Optimal,
        });
    }
    let op_cutoff = inc_non_outside_ops - 1;
    let (pruned_sub, bstats) = sub_hg.prune_bonoron(Some(op_cutoff), true);
    if bstats.proven_infeasible {
        return Ok(RecombineOutcome {
            improved: false,
            candidate: incumbent.clone(),
            stage_won: 0,
            cycle_exhausted: false,
            cycle_cuts: 0,
            pebble_cuts: 0,
            hypergraph_nodes: sub_hg.nodes.len(),
            hypergraph_edges: sub_hg.edges.len(),
            status: SolveStatus::Infeasible,
        });
    }
    let sub_hg = &pruned_sub;
    let n = sub_hg.nodes.len();
    let m = sub_hg.edges.len();

    let mut model = ExactModel::new();
    let mut x_var = vec![None; n];
    for (v, hnode) in sub_hg.nodes.iter().enumerate() {
        if !hnode.is_root {
            x_var[v] = Some(model.add_binary());
        }
    }
    let y_var: Vec<usize> = (0..m).map(|_| model.add_binary()).collect();

    let obj_terms: Vec<(usize, i64)> = x_var.iter().flatten().map(|&xv| (xv, 1)).collect();
    model.add_le(
        obj_terms.clone(),
        i64::try_from(op_cutoff).unwrap_or(i64::MAX),
    );
    model.set_objective(obj_terms);

    for &t in &sub_hg.target_nodes {
        if let Some(xv) = x_var[t] {
            model.add_eq([(xv, 1)], 1);
        }
    }
    for (v, hnode) in sub_hg.nodes.iter().enumerate() {
        if let Some(xv) = x_var[v] {
            if hnode.in_edges.is_empty() {
                model.add_eq([(xv, 1)], 0);
            } else {
                let mut terms: Vec<(usize, i64)> =
                    hnode.in_edges.iter().map(|&ei| (y_var[ei], 1)).collect();
                terms.push((xv, -1));
                model.add_eq(terms, 0);
            }
            if !hnode.is_target {
                let mut out_terms: Vec<(usize, i64)> =
                    hnode.out_edges.iter().map(|&ei| (y_var[ei], 1)).collect();
                out_terms.push((xv, -1));
                model.add_ge(out_terms, 0);
            }
            let mut by_op: HashMap<usize, Vec<usize>> = HashMap::new();
            for &ei in &hnode.in_edges {
                for &u in &sub_hg.edges[ei].operands {
                    if !sub_hg.nodes[u].is_root {
                        by_op.entry(u).or_default().push(ei);
                    }
                }
            }
            for (u, elist) in by_op {
                if let Some(xu) = x_var[u] {
                    let mut terms: Vec<(usize, i64)> =
                        elist.into_iter().map(|ei| (y_var[ei], 1)).collect();
                    terms.push((xu, -1));
                    model.add_le(terms, 0);
                }
            }
        }
    }

    let inc_info = incumbent_node_ranks(sub_hg, &incumbent.dag);
    add_scc_and_two_cycle_constraints(
        &mut model,
        sub_hg,
        &y_var,
        cfg.scc_rank_limit.min(200),
        op_cutoff,
        inc_info.as_ref().map(|(_, r)| r.as_slice()),
    );

    if let Some((ref inc_edges, _)) = inc_info {
        let mut active_nodes = vec![false; n];
        let mut active_edges = vec![false; m];
        for &ei in inc_edges {
            active_edges[ei] = true;
            active_nodes[sub_hg.edges[ei].head] = true;
        }
        for (v, xv_opt) in x_var.iter().enumerate() {
            if let Some(xv) = xv_opt {
                model.add_hint(*xv, i64::from(active_nodes[v]));
            }
        }
        for (ei, &yv) in y_var.iter().enumerate() {
            model.add_hint(yv, i64::from(active_edges[ei]));
        }
    }

    let mut cycle_cuts = 0usize;
    let mut cycle_exhausted = false;
    let mut best_cand = incumbent.clone();
    let mut last_status = SolveStatus::Unknown;

    for cycle_round in 0..=cfg.max_cycle_cuts {
        let rem = deadline
            .saturating_duration_since(Instant::now())
            .as_secs_f64();
        if rem < 0.05 {
            break;
        }
        let rounds_left = (cfg.max_cycle_cuts + 1).saturating_sub(cycle_round).max(1) as f64;
        let round_budget = (rem / rounds_left).max(0.05).min(rem);
        let round_seed = (cfg.seed.wrapping_add((cycle_round * 7) as u32)) & 0x7FFF_FFFF;
        let solve_cfg = SolveConfig {
            time_limit_secs: round_budget,
            num_workers: cfg.num_workers,
            seed: round_seed,
            stop_after_first_solution: false,
        };
        let out = exec.solve(&model, &solve_cfg)?;
        last_status = out.status;
        if !out.status.is_feasible() {
            break;
        }
        let mut is_active = vec![false; n];
        let mut selected_edge = vec![None; n];
        let mut preds: Vec<SmallVec<[usize; 2]>> = vec![SmallVec::new(); n];
        for (v, hnode) in sub_hg.nodes.iter().enumerate() {
            if hnode.is_root {
                is_active[v] = true;
            } else if let Some(xv) = x_var[v]
                && out.values[xv] == 1
            {
                is_active[v] = true;
                if let Some(&chosen) = hnode
                    .in_edges
                    .iter()
                    .find(|&&ei| out.values[y_var[ei]] == 1)
                {
                    selected_edge[v] = Some(chosen);
                    for &u in &sub_hg.edges[chosen].operands {
                        if !sub_hg.nodes[u].is_root {
                            preds[v].push(u);
                        }
                    }
                }
            }
        }

        match topo_or_cycles(n, &is_active, &preds) {
            Ok(topo) => {
                let mut merged = ValueDag::new();
                let mut val_to_id: HashMap<u64, NodeId> = HashMap::new();
                let mut node_to_id: Vec<Option<NodeId>> = vec![None; incumbent.dag.nodes.len()];
                for (ri, &sv) in real_puzzle.starting_values.iter().enumerate() {
                    if !val_to_id.contains_key(&sv)
                        && let Ok(reg) = Reg::new(ri as u8)
                    {
                        val_to_id.insert(sv, merged.push_root(sv, reg));
                    }
                }
                for (idx, node) in incumbent.dag.nodes.iter().enumerate() {
                    if !outside_needed[idx] {
                        continue;
                    }
                    match node.kind {
                        NodeKind::Root { .. } => {
                            node_to_id[idx] = val_to_id.get(&node.val).copied();
                        }
                        NodeKind::Op { op, left, right } => {
                            let lv = incumbent.dag.nodes[left.index()].val;
                            let rv = incumbent.dag.nodes[right.index()].val;
                            let li =
                                node_to_id[left.index()].or_else(|| val_to_id.get(&lv).copied());
                            let ri =
                                node_to_id[right.index()].or_else(|| val_to_id.get(&rv).copied());
                            if let (Some(li), Some(ri)) = (li, ri) {
                                let id = merged.push_op(node.val, op, li, ri);
                                node_to_id[idx] = Some(id);
                                val_to_id.entry(node.val).or_insert(id);
                            }
                        }
                    }
                }
                for &v in &topo {
                    if sub_hg.nodes[v].is_root {
                        continue;
                    }
                    let Some(ei) = selected_edge[v] else {
                        continue;
                    };
                    let edge = &sub_hg.edges[ei];
                    let lv = sub_hg.nodes[edge.left].val;
                    let rv = sub_hg.nodes[edge.right].val;
                    if let (Some(&li), Some(&ri)) = (val_to_id.get(&lv), val_to_id.get(&rv))
                        && !val_to_id.contains_key(&sub_hg.nodes[v].val)
                    {
                        let id = merged.push_op(sub_hg.nodes[v].val, edge.op, li, ri);
                        val_to_id.insert(sub_hg.nodes[v].val, id);
                    }
                }
                merged.recompute_hashes();
                if let Ok(mut pebble_res) = canonicalize_pebble_safe(real_puzzle, &mut merged) {
                    let mut final_dag = merged;
                    if !pebble_res.is_feasible()
                        && let Ok((split_dag, split_res)) = rematerialize_bottleneck(
                            real_puzzle,
                            &final_dag,
                            None,
                            DEFAULT_MAX_SPLITS,
                        )
                    {
                        final_dag = split_dag;
                        pebble_res = split_res;
                    }
                    if let Some((program, peak_regs)) = pebble_res.into_program()
                        && verify_program(real_puzzle, &program).is_ok()
                    {
                        let cand = CandidateDag {
                            dag: final_dag,
                            program,
                            peak_regs,
                            provenance: "cpsat_cluster".to_owned(),
                            discovery_cost_sec: 0.0,
                        };
                        if cand_score(&cand) < cand_score(&best_cand) {
                            best_cand = cand;
                        }
                    }
                }
                break;
            }
            Err(cycles) => {
                if cycles.is_empty() {
                    break;
                }
                if cycle_round == cfg.max_cycle_cuts {
                    cycle_exhausted = true;
                    break;
                }
                cycle_cuts += add_lazy_cycle_cuts(
                    &mut model,
                    sub_hg,
                    RecombineVars {
                        x_var: &x_var,
                        y_var: &y_var,
                    },
                    &is_active,
                    &selected_edge,
                    &preds,
                    &cycles,
                );
            }
        }
    }

    Ok(RecombineOutcome {
        improved: cand_score(&best_cand) < cand_score(incumbent),
        candidate: best_cand,
        stage_won: 0,
        cycle_exhausted,
        cycle_cuts,
        pebble_cuts: 0,
        hypergraph_nodes: n,
        hypergraph_edges: m,
        status: last_status,
    })
}
