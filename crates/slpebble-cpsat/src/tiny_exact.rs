//! Bounded exact MILP/CP-SAT synthesis over compact integer domains (`value_limit <= 128`, `L <= 16`).

use hashbrown::HashMap;
use slpebble_core::{Op, Puzzle, ValueDag, checked_apply};
use smallvec::SmallVec;

use crate::backend::{BackendChoice, ExactModel, SolveConfig, SolveStatus, solve_with_choice};
use crate::hypergraph::{MineConfig, UnionHypergraph};
use crate::scc::{tarjan_sccs, topo_or_cycles};

const ALL_OPS: [Op; 4] = [Op::Add, Op::Sub, Op::Mul, Op::Div];

/// Solves a small bounded puzzle (`value_limit <= 128`) over the complete reachable arithmetic hypergraph.
///
/// Returns `Some((dag, proven_optimal))` when a valid DAG with `<= max_ops` operations is found.
#[must_use]
pub fn solve_tiny_exact(
    puzzle: &Puzzle,
    max_ops: usize,
    backend: &BackendChoice,
    cfg: &SolveConfig,
) -> Option<(ValueDag, bool)> {
    let vl = puzzle.value_limit;
    if vl == 0 || vl > 128 || max_ops == 0 || max_ops > 16 {
        return None;
    }

    // Build complete valid operator seed DAGs up to domain `[1, vl]`.
    let (mut seed_dag, mut node_by_val) = ValueDag::with_roots(puzzle);
    let mut vals: Vec<u64> = (1..=vl).collect();
    vals.sort_unstable();
    let _ = vals;

    // Seed multi-layer reachable ops up to `max_ops` BFS layers.
    for _layer in 0..max_ops.min(8) {
        let mut cur_vals: Vec<(u64, slpebble_core::NodeId)> =
            node_by_val.iter().map(|(&v, &id)| (v, id)).collect();
        cur_vals.sort_unstable_by_key(|&(v, _)| v);
        let mut added_any = false;
        for (ia, &(va, ida)) in cur_vals.iter().enumerate() {
            for &(vb, idb) in &cur_vals[ia..] {
                for op in ALL_OPS {
                    if let Some(res) = checked_apply(op, va, vb, vl)
                        && !node_by_val.contains_key(&res)
                    {
                        let nid = seed_dag.push_op(res, op, ida, idb);
                        node_by_val.insert(res, nid);
                        added_any = true;
                    }
                    if va != vb
                        && matches!(op, Op::Sub | Op::Div)
                        && let Some(res) = checked_apply(op, vb, va, vl)
                        && !node_by_val.contains_key(&res)
                    {
                        let nid = seed_dag.push_op(res, op, idb, ida);
                        node_by_val.insert(res, nid);
                        added_any = true;
                    }
                }
            }
        }
        if !added_any {
            break;
        }
    }

    // Construct dense hypergraph across all `[1, vl]` edges via mining.
    let mine = MineConfig {
        max_mine_nodes: 256,
        max_mined_edges: 20_000,
        max_bridge_nodes: 128,
        enable_bridges: false,
        include_reverse_edges: true,
    };
    let mut unit_bridges = Vec::new();
    if !puzzle.starting_values.contains(&1) {
        let mut sorted_sv = puzzle.starting_values.clone();
        sorted_sv.sort_unstable();
        sorted_sv.dedup();
        for sv in sorted_sv {
            if sv > 1 && sv <= vl {
                unit_bridges.push(slpebble_store::HypergraphBridge {
                    op: Op::Div,
                    left_val: sv,
                    right_val: sv,
                    result_val: 1,
                    provenance: "tiny_unit".to_owned(),
                });
            }
        }
    }
    let hg = UnionHypergraph::build(puzzle, &[&seed_dag], &unit_bridges, &mine);
    if hg.target_nodes.is_empty() || hg.edges.is_empty() {
        return None;
    }

    let n = hg.nodes.len();
    let m = hg.edges.len();
    let mut model = ExactModel::new();
    let mut x_var = vec![None; n];
    for (v, hnode) in hg.nodes.iter().enumerate() {
        if !hnode.is_root {
            x_var[v] = Some(model.add_binary());
        }
    }
    let y_var: Vec<usize> = (0..m).map(|_| model.add_binary()).collect();

    let obj: Vec<(usize, i64)> = x_var.iter().flatten().map(|&xv| (xv, 1)).collect();
    model.add_le(obj.clone(), i64::try_from(max_ops).unwrap_or(i64::MAX));
    model.set_objective(obj);

    for &t in &hg.target_nodes {
        if let Some(xv) = x_var[t] {
            model.add_eq([(xv, 1)], 1);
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
            let mut by_op: HashMap<usize, Vec<usize>> = HashMap::new();
            for &ei in &hnode.in_edges {
                for &u in &hg.edges[ei].operands {
                    if !hg.nodes[u].is_root {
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

    let mut adj = vec![Vec::new(); n];
    for e in &hg.edges {
        for &u in &e.operands {
            if !hg.nodes[u].is_root && !hg.nodes[e.head].is_root {
                adj[u].push(e.head);
            }
        }
    }
    let sccs = tarjan_sccs(n, &adj);
    let mut node_scc = vec![usize::MAX; n];
    for (cid, comp) in sccs.iter().enumerate() {
        for &v in comp {
            node_scc[v] = cid;
        }
    }
    for (cid, comp) in sccs.iter().enumerate() {
        if comp.len() < 2 || comp.len() > 64 {
            continue;
        }
        let c_len = i64::try_from(comp.len()).unwrap_or(i64::MAX);
        let mut rmap = HashMap::with_capacity(comp.len());
        for &v in comp {
            rmap.insert(v, model.add_int(0, c_len - 1));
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
                let mut terms: Vec<(usize, i64)> =
                    elist.into_iter().map(|ei| (y_var[ei], c_len)).collect();
                terms.push((rmap[&u], 1));
                terms.push((rmap[&v], -1));
                model.add_le(terms, c_len - 1);
            }
        }
    }
    for (cid, comp) in sccs.iter().enumerate() {
        if comp.len() < 2 {
            continue;
        }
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

    for _ in 0..16 {
        let out = solve_with_choice(backend, &model, cfg).ok()?;
        if !out.status.is_feasible() {
            return None;
        }
        let mut is_active = vec![false; n];
        let mut selected = vec![None; n];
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
                    selected[v] = Some(chosen);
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
                let dag = hg.build_value_dag(puzzle, &order, &selected).ok()?;
                let pebble_ok = matches!(
                    slpebble_pebble::schedule_tier1a_or_1b_unchecked(
                        &dag,
                        slpebble_pebble::DEFAULT_BEAM_WIDTH,
                    ),
                    Ok(res) if res.is_feasible()
                );
                return Some((
                    dag,
                    out.status == SolveStatus::Optimal && !hg.truncated && pebble_ok,
                ));
            }
            Err(cycles) => {
                for cyc in cycles {
                    let mut in_cyc = vec![false; n];
                    let mut cyc_edges = Vec::with_capacity(cyc.len());
                    for &v in &cyc {
                        in_cyc[v] = true;
                        if let Some(ei) = selected[v] {
                            cyc_edges.push(y_var[ei]);
                        }
                    }
                    if cyc_edges.len() >= 2 {
                        let rhs = i64::try_from(cyc_edges.len() - 1).unwrap_or(i64::MAX);
                        model.add_le(cyc_edges.into_iter().map(|yv| (yv, 1)), rhs);
                    }
                    let mut ext_edges = Vec::new();
                    for &v in &cyc {
                        for &ei in &hg.nodes[v].in_edges {
                            if hg.edges[ei].operands.iter().all(|&u| !in_cyc[u]) {
                                ext_edges.push(y_var[ei]);
                            }
                        }
                    }
                    for &rep in cyc.iter().take(6) {
                        if let Some(xv) = x_var[rep] {
                            let mut terms: Vec<(usize, i64)> =
                                ext_edges.iter().map(|&yv| (yv, 1)).collect();
                            terms.push((xv, -1));
                            model.add_ge(terms, 0);
                        }
                    }
                }
            }
        }
    }

    None
}
