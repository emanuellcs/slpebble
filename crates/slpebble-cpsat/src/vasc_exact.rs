//! Exponent-space exact Vector Addition-Subtraction Chain (VASC) Steiner solver.

use hashbrown::HashMap;
use smallvec::SmallVec;

use crate::backend::{BackendChoice, ExactModel, SolveConfig, solve_with_choice};
use crate::scc::{tarjan_sccs, topo_or_cycles};

/// Single step in an exponent-space Vector Addition-Subtraction Chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VascStep {
    /// True for exponent addition (`Mul` in value space), false for exponent subtraction (`Div`).
    pub is_add: bool,
    /// Left exponent vector in topological order.
    pub left_exp: Vec<u32>,
    /// Right exponent vector in topological order.
    pub right_exp: Vec<u32>,
    /// Resulting exponent vector `left +/- right`.
    pub result_exp: Vec<u32>,
}

fn eval_exp_val(basis: &[u64], exp: &[u32], value_limit: u64) -> Option<u64> {
    let mut acc: u128 = 1;
    let lim = u128::from(value_limit);
    for (&b, &e) in basis.iter().zip(exp) {
        for _ in 0..e {
            acc = acc.checked_mul(u128::from(b))?;
            if acc > lim {
                return None;
            }
        }
    }
    u64::try_from(acc).ok()
}

fn checked_add_vec(a: &[u32], b: &[u32]) -> Option<Vec<u32>> {
    a.iter().zip(b).map(|(&x, &y)| x.checked_add(y)).collect()
}

/// Solves a small multi-target exponent-space VASC problem (`dim <= 8`, `targets <= 16`),
/// respecting `prod basis[i]^{e_i} <= value_limit` along every synthesized edge.
#[must_use]
pub fn solve_vasc_exact(
    basis: &[u64],
    target_exps: &[Vec<u32>],
    value_limit: u64,
    backend: &BackendChoice,
    cfg: &SolveConfig,
) -> Option<Vec<VascStep>> {
    let d = basis.len();
    if d == 0
        || d > 8
        || basis.iter().any(|&b| b <= 1)
        || target_exps.is_empty()
        || target_exps.len() > 16
    {
        return None;
    }

    let mut max_e = vec![0u32; d];
    for t in target_exps {
        if t.len() != d || eval_exp_val(basis, t, value_limit).is_none() {
            return None;
        }
        for i in 0..d {
            max_e[i] = max_e[i].max(t[i]);
        }
    }

    // Collect reachable exponent vectors: unit vectors, targets, and half/difference decompositions.
    let mut vecs: Vec<Vec<u32>> = Vec::with_capacity(128);
    let mut idx_map: HashMap<Vec<u32>, usize> = HashMap::new();
    let mut is_unit = Vec::new();
    let mut is_target = Vec::new();

    for i in 0..d {
        let mut u = vec![0u32; d];
        u[i] = 1;
        if eval_exp_val(basis, &u, value_limit).is_some() && !idx_map.contains_key(&u) {
            idx_map.insert(u.clone(), vecs.len());
            vecs.push(u);
            is_unit.push(true);
            is_target.push(false);
        }
    }

    for t in target_exps {
        if t.iter().all(|&e| e == 0) {
            continue;
        }
        if let Some(&id) = idx_map.get(t) {
            is_target[id] = true;
        } else {
            idx_map.insert(t.clone(), vecs.len());
            vecs.push(t.clone());
            is_unit.push(false);
            is_target.push(true);
        }
    }

    // Seed binary/halving intermediates downward from target vectors (capped at 160 nodes).
    let mut cursor = 0usize;
    while cursor < vecs.len() && vecs.len() < 160 {
        let cur = vecs[cursor].clone();
        cursor += 1;
        let half: Vec<u32> = cur.iter().map(|&x| x / 2).collect();
        let rem: Vec<u32> = cur.iter().zip(&half).map(|(&x, &h)| x - h).collect();
        for cand in [half, rem] {
            if cand.iter().any(|&x| x > 0)
                && !idx_map.contains_key(&cand)
                && eval_exp_val(basis, &cand, value_limit).is_some()
                && vecs.len() < 160
            {
                idx_map.insert(cand.clone(), vecs.len());
                vecs.push(cand);
                is_unit.push(false);
                is_target.push(false);
            }
        }
    }

    // Inject pairwise differences among active non-trivial vectors (exponent subtraction & common pieces).
    let snap_len = vecs.len();
    for ia in 0..snap_len {
        for ib in (ia + 1)..snap_len {
            if vecs.len() >= 220 {
                break;
            }
            if vecs[ia].iter().zip(&vecs[ib]).all(|(a, b)| a <= b) {
                let diff: Vec<u32> = vecs[ib].iter().zip(&vecs[ia]).map(|(b, a)| b - a).collect();
                if diff.iter().any(|&x| x > 0)
                    && !idx_map.contains_key(&diff)
                    && eval_exp_val(basis, &diff, value_limit).is_some()
                {
                    idx_map.insert(diff.clone(), vecs.len());
                    vecs.push(diff);
                    is_unit.push(false);
                    is_target.push(false);
                }
            } else if vecs[ib].iter().zip(&vecs[ia]).all(|(b, a)| b <= a) {
                let diff: Vec<u32> = vecs[ia].iter().zip(&vecs[ib]).map(|(a, b)| a - b).collect();
                if diff.iter().any(|&x| x > 0)
                    && !idx_map.contains_key(&diff)
                    && eval_exp_val(basis, &diff, value_limit).is_some()
                {
                    idx_map.insert(diff.clone(), vecs.len());
                    vecs.push(diff);
                    is_unit.push(false);
                    is_target.push(false);
                }
            }
        }
    }

    // Add V-guarded overshoot exponent vectors to unlock subtraction chains (e.g. 2^k - 1).
    let mut try_push_overshoot = |cand: Vec<u32>| {
        if vecs.len() < 256
            && cand.iter().any(|&x| x > 0)
            && !idx_map.contains_key(&cand)
            && eval_exp_val(basis, &cand, value_limit).is_some()
        {
            idx_map.insert(cand.clone(), vecs.len());
            vecs.push(cand);
            is_unit.push(false);
            is_target.push(false);
        }
    };
    for (i, &mx) in max_e.iter().enumerate() {
        if let Some(p2) = mx.checked_add(1).and_then(u32::checked_next_power_of_two) {
            let mut ov = vec![0u32; d];
            ov[i] = p2;
            try_push_overshoot(ov);
        }
    }
    for t in target_exps {
        for i in 0..d {
            if let Some(next) = t[i].checked_add(1) {
                let mut ov = t.clone();
                ov[i] = next;
                try_push_overshoot(ov);
            }
        }
        if t.iter().any(|&x| x % 2 == 1)
            && let Some(even_ov) = t
                .iter()
                .map(|&x| {
                    if x % 2 == 1 {
                        x.checked_add(1)
                    } else {
                        Some(x)
                    }
                })
                .collect::<Option<Vec<u32>>>()
        {
            try_push_overshoot(even_ov);
        }
    }

    let n = vecs.len();
    let mut edges: Vec<(usize, usize, usize, bool)> = Vec::new();
    let mut in_edges: Vec<Vec<usize>> = vec![Vec::new(); n];

    // Add valid addition `u + w = v` edges (and V-guarded subtraction `u - w = v`).
    for i in 0..n {
        for j in i..n {
            if let Some(sum_v) = checked_add_vec(&vecs[i], &vecs[j])
                && let Some(&h) = idx_map.get(&sum_v)
                && !is_unit[h]
                && h != i
                && h != j
            {
                let ei = edges.len();
                edges.push((h, i, j, true));
                in_edges[h].push(ei);
            }
            if i != j {
                if vecs[i].iter().zip(&vecs[j]).all(|(a, b)| a >= b) {
                    let diff_v: Vec<u32> =
                        vecs[i].iter().zip(&vecs[j]).map(|(a, b)| a - b).collect();
                    if let Some(&h) = idx_map.get(&diff_v)
                        && !is_unit[h]
                        && h != i
                        && h != j
                    {
                        let ei = edges.len();
                        edges.push((h, i, j, false));
                        in_edges[h].push(ei);
                    }
                } else if vecs[j].iter().zip(&vecs[i]).all(|(b, a)| b >= a) {
                    let diff_v: Vec<u32> =
                        vecs[j].iter().zip(&vecs[i]).map(|(b, a)| b - a).collect();
                    if let Some(&h) = idx_map.get(&diff_v)
                        && !is_unit[h]
                        && h != i
                        && h != j
                    {
                        let ei = edges.len();
                        edges.push((h, j, i, false));
                        in_edges[h].push(ei);
                    }
                }
            }
        }
    }

    if edges.is_empty() {
        return None;
    }

    // Compute an O(|edges|) addition-only feasible solution to bound objective and tighten MTZ.
    let coord_sum: Vec<u32> = vecs.iter().map(|v| v.iter().sum()).collect();
    let mut order_by_sum: Vec<usize> = (0..n).collect();
    order_by_sum.sort_unstable_by_key(|&v| (coord_sum[v], v));
    let mut add_ok = is_unit.clone();
    let mut best_add_edge: Vec<Option<usize>> = vec![None; n];
    for &v in &order_by_sum {
        if is_unit[v] {
            continue;
        }
        let mut best: Option<((u32, usize), usize)> = None;
        for &ei in &in_edges[v] {
            let (_, l, r, is_add) = edges[ei];
            if is_add && add_ok[l] && add_ok[r] {
                let key = (coord_sum[l].abs_diff(coord_sum[r]), ei);
                if best.is_none_or(|(bk, _)| key < bk) {
                    best = Some((key, ei));
                }
            }
        }
        if let Some((_, ei)) = best {
            add_ok[v] = true;
            best_add_edge[v] = Some(ei);
        }
    }
    let ws_info: Option<(usize, Vec<bool>, Vec<Option<usize>>)> =
        if (0..n).filter(|&v| is_target[v]).all(|v| add_ok[v]) {
            let mut ws_active = vec![false; n];
            let mut stack: Vec<usize> = (0..n).filter(|&v| is_target[v] && !is_unit[v]).collect();
            while let Some(v) = stack.pop() {
                if ws_active[v] || is_unit[v] {
                    continue;
                }
                ws_active[v] = true;
                if let Some(ei) = best_add_edge[v] {
                    let (_, l, r, _) = edges[ei];
                    if !is_unit[l] {
                        stack.push(l);
                    }
                    if r != l && !is_unit[r] {
                        stack.push(r);
                    }
                }
            }
            let ub_ops = (0..n).filter(|&v| ws_active[v] && !is_unit[v]).count();
            (ub_ops > 0).then_some((ub_ops, ws_active, best_add_edge))
        } else {
            None
        };

    let mut model = ExactModel::new();
    let x_var: Vec<Option<usize>> = (0..n)
        .map(|i| (!is_unit[i]).then(|| model.add_binary()))
        .collect();
    let y_var: Vec<usize> = (0..edges.len()).map(|_| model.add_binary()).collect();
    model.set_objective(x_var.iter().flatten().map(|&xv| (xv, 1)));
    if let Some((ub_ops, ref ws_active, ref best_add_edge)) = ws_info {
        model.add_le(
            x_var.iter().flatten().map(|&xv| (xv, 1)),
            i64::try_from(ub_ops).unwrap_or(i64::MAX),
        );
        for (v, xv_opt) in x_var.iter().enumerate() {
            if let Some(xv) = *xv_opt {
                model.add_hint(xv, i64::from(ws_active[v]));
            }
        }
        for (ei, &(h, _, _, _)) in edges.iter().enumerate() {
            model.add_hint(
                y_var[ei],
                i64::from(ws_active[h] && best_add_edge[h] == Some(ei)),
            );
        }
    }

    for (v, xv_opt) in x_var.iter().enumerate() {
        let Some(xv) = *xv_opt else { continue };
        if is_target[v] {
            model.add_eq([(xv, 1)], 1);
        }
        if in_edges[v].is_empty() {
            model.add_eq([(xv, 1)], 0);
            continue;
        }
        let mut flow: Vec<(usize, i64)> = in_edges[v].iter().map(|&ei| (y_var[ei], 1)).collect();
        flow.push((xv, -1));
        model.add_eq(flow, 0);

        let mut by_op: HashMap<usize, Vec<usize>> = HashMap::new();
        for &ei in &in_edges[v] {
            let (_, l, r, _) = edges[ei];
            if !is_unit[l] {
                by_op.entry(l).or_default().push(ei);
            }
            if r != l && !is_unit[r] {
                by_op.entry(r).or_default().push(ei);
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

    let mut out_edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (ei, &(_, l, r, _)) in edges.iter().enumerate() {
        out_edges[l].push(ei);
        if r != l {
            out_edges[r].push(ei);
        }
    }
    for (u, xu_opt) in x_var.iter().enumerate() {
        if let Some(xu) = *xu_opt
            && !is_target[u]
        {
            let mut terms: Vec<(usize, i64)> =
                out_edges[u].iter().map(|&ei| (y_var[ei], 1)).collect();
            terms.push((xu, -1));
            model.add_ge(terms, 0);
        }
    }

    let mut adj = vec![Vec::new(); n];
    for &(h, l, r, _) in &edges {
        if !is_unit[h] {
            if !is_unit[l] {
                adj[l].push(h);
            }
            if r != l && !is_unit[r] {
                adj[r].push(h);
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
        let c_len_usize = if let Some((ub_ops, _, _)) = ws_info {
            comp.len().min(ub_ops.max(2)).max(2)
        } else {
            comp.len()
        };
        let c_len = i64::try_from(c_len_usize).unwrap_or(i64::MAX);
        let mut rmap = HashMap::with_capacity(comp.len());
        for &v in comp {
            rmap.insert(v, model.add_int(0, c_len - 1));
        }
        if let Some((_, ref ws_active, _)) = ws_info {
            let mut active_in_comp: Vec<usize> =
                comp.iter().copied().filter(|&v| ws_active[v]).collect();
            active_in_comp.sort_unstable_by_key(|&v| (coord_sum[v], v));
            for (rank, v) in active_in_comp.into_iter().enumerate() {
                let rv = i64::try_from(rank).unwrap_or(0).min(c_len - 1);
                model.add_hint(rmap[&v], rv);
            }
            for &v in comp {
                if !ws_active[v] {
                    model.add_hint(rmap[&v], 0);
                }
            }
        }
        for &v in comp {
            let mut by_pred: HashMap<usize, Vec<usize>> = HashMap::new();
            for &ei in &in_edges[v] {
                let (_, l, r, _) = edges[ei];
                if l != v && node_scc[l] == cid {
                    by_pred.entry(l).or_default().push(ei);
                }
                if r != l && r != v && node_scc[r] == cid {
                    by_pred.entry(r).or_default().push(ei);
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
            for &ei in &in_edges[v] {
                let (_, l, r, _) = edges[ei];
                if l != v && node_scc[l] == cid {
                    dir_edges.entry((l, v)).or_default().push(ei);
                }
                if r != l && r != v && node_scc[r] == cid {
                    dir_edges.entry((r, v)).or_default().push(ei);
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
        for v in 0..n {
            if is_unit[v] {
                is_active[v] = true;
            } else if let Some(xv) = x_var[v]
                && out.values[xv] == 1
                && let Some(&chosen) = in_edges[v].iter().find(|&&ei| out.values[y_var[ei]] == 1)
            {
                is_active[v] = true;
                selected[v] = Some(chosen);
                let (_, l, r, _) = edges[chosen];
                if !is_unit[l] {
                    preds[v].push(l);
                }
                if r != l && !is_unit[r] {
                    preds[v].push(r);
                }
            }
        }

        match topo_or_cycles(n, &is_active, &preds) {
            Ok(order) => {
                let mut steps = Vec::new();
                for v in order {
                    if let Some(ei) = selected[v] {
                        let (_, l, r, is_add) = edges[ei];
                        steps.push(VascStep {
                            is_add,
                            left_exp: vecs[l].clone(),
                            right_exp: vecs[r].clone(),
                            result_exp: vecs[v].clone(),
                        });
                    }
                }
                return Some(steps);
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
                        for &ei in &in_edges[v] {
                            let (_, l, r, _) = edges[ei];
                            if !in_cyc[l] && !in_cyc[r] {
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
