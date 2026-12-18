//! Solver C (`shared`): 4-probe latent hub discovery, Chu-Liu/Edmonds MSA, and linear relations.

use std::collections::VecDeque;

use hashbrown::HashMap;
use slpebble_core::{CandidateDag, Op, Puzzle, checked_apply};
use slpebble_mitm_cpu::{
    FrontierScratch, MitmConfig, SynthesizedPath, TargetScratch, U64BuildHasher, b1_single,
    build_frontiers, search_batch, search_target,
};
use slpebble_num::gcd_u64;
use smallvec::SmallVec;

use crate::builder::DagBuilder;
use crate::fingerprint::PuzzleProfile;

/// Directed weighted edge `(from, to, weight, orig_id)` for [`chu_liu_edmonds_msa`].
#[derive(Clone, Copy, Debug)]
pub struct DirectedMsaEdge {
    pub from: usize,
    pub to: usize,
    pub weight: u64,
    pub id: usize,
}

fn chu_liu_recurse(n: usize, root: usize, cur_edges: &[DirectedMsaEdge]) -> Vec<usize> {
    let mut best_in: Vec<Option<DirectedMsaEdge>> = vec![None; n];
    for &e in cur_edges {
        if e.to == root || e.from == e.to || e.to >= n || e.from >= n {
            continue;
        }
        let replace = best_in[e.to].is_none_or(|prev| {
            e.weight < prev.weight || (e.weight == prev.weight && e.id < prev.id)
        });
        if replace {
            best_in[e.to] = Some(e);
        }
    }

    // Detect whether chosen incoming edges contain any directed cycle.
    let mut state = vec![0u8; n]; // 0=unvisited, 1=visiting, 2=done
    let mut cycle_id = vec![usize::MAX; n];
    let mut has_cycle = false;

    for start in 0..n {
        if start == root || best_in[start].is_none() || state[start] != 0 {
            continue;
        }
        let mut path = Vec::new();
        let mut cur = start;
        while cur != root && state[cur] == 0 {
            state[cur] = 1;
            path.push(cur);
            if let Some(edge) = best_in[cur] {
                cur = edge.from;
            } else {
                break;
            }
        }
        if cur != root && state[cur] == 1 {
            has_cycle = true;
            let cycle_start = path.iter().rposition(|&x| x == cur).unwrap_or(0);
            for &node in &path[cycle_start..] {
                cycle_id[node] = 0;
            }
            for &node in &path {
                state[node] = 2;
            }
            break;
        }
        for &node in &path {
            state[node] = 2;
        }
    }

    if !has_cycle {
        let mut chosen = Vec::new();
        for (v, edge_opt) in best_in.iter().enumerate() {
            if v != root
                && let Some(edge) = edge_opt
            {
                chosen.push(edge.id);
            }
        }
        return chosen;
    }

    // Contract detected cycle nodes into supernode index 0 and renumber outside vertices 1..super_n.
    let cycle_supernode = 0usize;
    let mut comp_of = vec![0usize; n];
    let mut super_n = 1usize;
    for v in 0..n {
        if cycle_id[v] == 0 {
            comp_of[v] = cycle_supernode;
        } else {
            comp_of[v] = super_n;
            super_n += 1;
        }
    }
    let super_root = comp_of[root];

    let mut next_edges = Vec::with_capacity(cur_edges.len());
    for &e in cur_edges {
        if e.from >= n || e.to >= n {
            continue;
        }
        let su = comp_of[e.from];
        let sv = comp_of[e.to];
        if su == sv {
            continue;
        }
        if sv == cycle_supernode
            && let Some(prev_in) = best_in[e.to]
        {
            next_edges.push(DirectedMsaEdge {
                from: su,
                to: sv,
                weight: e.weight.saturating_sub(prev_in.weight),
                id: e.id,
            });
        } else {
            next_edges.push(DirectedMsaEdge {
                from: su,
                to: sv,
                weight: e.weight,
                id: e.id,
            });
        }
    }

    let sub_ids = chu_liu_recurse(super_n, super_root, &next_edges);

    let mut entered_cycle_vertex = None;
    for &eid in &sub_ids {
        if let Some(cur_e) = cur_edges.iter().find(|ce| ce.id == eid)
            && comp_of[cur_e.to] == cycle_supernode
        {
            entered_cycle_vertex = Some(cur_e.to);
            break;
        }
    }

    let mut result = sub_ids;
    for (v, edge_opt) in best_in.iter().enumerate() {
        if cycle_id[v] == 0
            && Some(v) != entered_cycle_vertex
            && let Some(edge) = edge_opt
        {
            result.push(edge.id);
        }
    }
    result
}

/// Pure-Rust Chu-Liu/Edmonds optimum branching (Minimum Spanning Arborescence) rooted at `root`.
///
/// Returns the parent node for each vertex `0..num_nodes` (`None` at `root` or unreachable vertices).
#[must_use]
pub fn chu_liu_edmonds_msa(
    num_nodes: usize,
    root: usize,
    edges: &[DirectedMsaEdge],
) -> Vec<Option<usize>> {
    if num_nodes == 0 || root >= num_nodes {
        return Vec::new();
    }

    let tagged: Vec<DirectedMsaEdge> = edges
        .iter()
        .enumerate()
        .filter(|(_, e)| e.from < num_nodes && e.to < num_nodes && e.from != e.to && e.to != root)
        .map(|(idx, e)| DirectedMsaEdge {
            from: e.from,
            to: e.to,
            weight: e.weight,
            id: idx,
        })
        .collect();

    let selected_ids = chu_liu_recurse(num_nodes, root, &tagged);
    let mut parent = vec![None; num_nodes];
    for id in selected_ids {
        let e = tagged[id];
        parent[e.to] = Some(e.from);
    }
    parent
}

/// Collects and scores candidate latent hub integers across the 4-probe discovery signals.
fn harvest_latent_hubs(
    targets: &[u64],
    puzzle: &Puzzle,
    profile: &PuzzleProfile,
    include_lll_base: bool,
) -> Vec<u64> {
    let mut scores: HashMap<u64, u64, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(128, U64BuildHasher::default());

    let mut add_score = |val: u64, w: u64| {
        if val > 1 && val <= puzzle.value_limit && !puzzle.starting_values.contains(&val) {
            *scores.entry(val).or_default() += w;
        }
    };

    // Probe 1: difference-GCD, modal residue mod hub, and pairwise target GCDs.
    if let Some(hub) = profile.diff_gcd_hub {
        add_score(hub, 200);
        let mut res_counts: HashMap<u64, u64, U64BuildHasher> =
            HashMap::with_capacity_and_hasher(32, U64BuildHasher::default());
        for &t in targets {
            if t > hub {
                let offset = t % hub;
                if offset > 1 {
                    *res_counts.entry(offset).or_default() += 1;
                }
            }
        }
        if let Some((modal_res, cnt)) = res_counts
            .into_iter()
            .max_by_key(|&(res, cnt)| (cnt, u64::MAX - res))
        {
            add_score(modal_res, cnt * 40);
        }
    }
    for i in 0..targets.len().min(32) {
        for j in (i + 1)..targets.len().min(32) {
            let g = gcd_u64(targets[i], targets[j]);
            if g > 100 {
                add_score(g, 35);
            }
        }
    }

    // Probe 3: LLL simultaneous Diophantine base keyed by target value (fixing sub-cluster index skew).
    if include_lll_base && let Some(ref base_match) = profile.latent_base {
        let b = base_match.base;
        add_score(b, 400);
        let mult_by_target: HashMap<u64, i64, U64BuildHasher> = profile
            .required_targets
            .iter()
            .copied()
            .zip(base_match.multipliers.iter().copied())
            .collect();

        let sample_pairs: Vec<(u64, i64)> = targets
            .iter()
            .copied()
            .filter_map(|t| {
                mult_by_target
                    .get(&t)
                    .copied()
                    .filter(|&m| m > 0 && m <= 64)
                    .map(|m| (t, m))
            })
            .take(8)
            .collect();
        for delta in -8i64..=8i64 {
            if let Some(cand_b) = b.checked_add_signed(delta)
                && cand_b > 1
                && cand_b <= puzzle.value_limit
            {
                let mut zero_or_small = 0u64;
                for &(t, mult) in &sample_pairs {
                    let prod = cand_b.saturating_mul(mult.cast_unsigned());
                    if prod <= puzzle.value_limit && t.abs_diff(prod) <= 1_000 {
                        zero_or_small += 1;
                    }
                }
                if zero_or_small >= 2 {
                    add_score(cand_b, 250 + zero_or_small * 50);
                }
            }
        }
    }

    // Linear-relation residuals and partial combinations from Signal 3c.
    for rel in &profile.linear_relations {
        let abs_res = rel.residual.unsigned_abs();
        if let Ok(r_u64) = u64::try_from(abs_res)
            && r_u64 > 1
            && r_u64 <= 1_000_000
        {
            add_score(r_u64, 55);
        }
    }

    // Probe 4: B1 overlap hubs from current starting pool.
    let mut b1_counts: HashMap<u64, u64, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(128, U64BuildHasher::default());
    for &t in targets {
        for &s in &puzzle.starting_values {
            for (u_val, _, _) in b1_single(t, s, puzzle.value_limit) {
                if u_val > 10 {
                    *b1_counts.entry(u_val).or_default() += 1;
                }
            }
        }
    }
    for (u_val, cnt) in b1_counts {
        if cnt >= 2 {
            add_score(u_val, cnt * 80);
        }
    }

    let mut ranked: Vec<(u64, u64)> = scores.into_iter().collect();
    ranked.sort_by(|lhs, rhs| rhs.1.cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
    ranked.truncate(12);
    ranked.into_iter().map(|(v, _)| v).collect()
}

/// Attempts direct synthesis of single missing targets using unit-coefficient linear relations
/// when every other active term in the relation is already available in `builder`.
fn apply_linear_relation_completions(builder: &mut DagBuilder<'_>, profile: &PuzzleProfile) {
    let limit = builder.puzzle.value_limit;
    for rel in &profile.linear_relations {
        let mut missing_k: Option<(usize, i64)> = None;
        let mut active_terms = 0usize;
        for (idx, (&c, &t)) in rel
            .coeffs
            .iter()
            .zip(profile.required_targets.iter())
            .enumerate()
        {
            if c == 0 {
                continue;
            }
            active_terms += 1;
            if !builder.contains(t) {
                if missing_k.is_some() || c.unsigned_abs() != 1 {
                    missing_k = None;
                    active_terms = 0;
                    break;
                }
                missing_k = Some((idx, c));
            }
        }
        let Some((target_idx, ck)) = missing_k else {
            continue;
        };
        if active_terms < 2 {
            continue;
        }
        let goal_t = profile.required_targets[target_idx];
        if goal_t == 0 || goal_t > limit {
            continue;
        }
        // Check exact residual magnitude bound before synthesizing multipliers.
        if rel.residual.unsigned_abs() > u128::from(limit) {
            continue;
        }

        let mut pos_terms: Vec<u64> = Vec::new();
        let mut neg_terms: Vec<u64> = Vec::new();
        let mut feasible = true;
        // ck * t_k = residual - sum_{i != k} c_i * t_i => flip signs when ck == -1.
        let sign_flip = if ck > 0 { -1i128 } else { 1i128 };
        for (idx, (&c, &t)) in rel
            .coeffs
            .iter()
            .zip(profile.required_targets.iter())
            .enumerate()
        {
            if idx == target_idx || c == 0 {
                continue;
            }
            let eff_c = i128::from(c) * sign_flip;
            let mag = eff_c.unsigned_abs();
            let Ok(mag_u64) = u64::try_from(mag) else {
                feasible = false;
                break;
            };
            if mag_u64 > 24 {
                feasible = false;
                break;
            }
            let Some(scaled) = checked_apply(Op::Mul, t, mag_u64, limit) else {
                feasible = false;
                break;
            };
            if mag_u64 > 1
                && !builder.contains(scaled)
                && (!builder.synthesize_value_safe(mag_u64, 0)
                    || builder.try_apply(Op::Mul, t, mag_u64) != Some(scaled))
            {
                feasible = false;
                break;
            }
            if eff_c > 0 {
                pos_terms.push(scaled);
            } else {
                neg_terms.push(scaled);
            }
        }
        if !feasible {
            continue;
        }
        let eff_res = rel.residual * (-sign_flip);
        let res_u64 = match u64::try_from(eff_res.unsigned_abs()) {
            Ok(v) if v <= 1_000_000 => v,
            _ => continue,
        };
        if res_u64 > 0 {
            if !builder.synthesize_value_safe(res_u64, 0) {
                continue;
            }
            if eff_res > 0 {
                pos_terms.push(res_u64);
            } else {
                neg_terms.push(res_u64);
            }
        }
        if let Some(&first) = pos_terms.first() {
            let mut acc = first;
            let mut ni = 0usize;
            for &p in &pos_terms[1..] {
                while acc.checked_add(p).is_none_or(|s| s > limit) && ni < neg_terms.len() {
                    if let Some(sub) = builder.try_apply(Op::Sub, acc, neg_terms[ni]) {
                        acc = sub;
                        ni += 1;
                    } else {
                        break;
                    }
                }
                if let Some(sum) = builder.try_apply(Op::Add, acc, p) {
                    acc = sum;
                } else {
                    feasible = false;
                    break;
                }
            }
            while feasible && ni < neg_terms.len() {
                if let Some(sub) = builder.try_apply(Op::Sub, acc, neg_terms[ni]) {
                    acc = sub;
                    ni += 1;
                } else {
                    feasible = false;
                }
            }
            let _ = (feasible, acc);
        }
    }
}

/// Orders `targets` by pure-Rust Chu-Liu/Edmonds MSA rooted at the current builder pool.
fn order_targets_by_chu_liu_edmonds(targets: &[u64], builder: &DagBuilder<'_>) -> Vec<u64> {
    if targets.len() <= 2 || targets.len() > 64 {
        let mut sorted = targets.to_vec();
        sorted.sort_unstable();
        return sorted;
    }

    let n_targets = targets.len();
    let num_nodes = n_targets + 1; // 0 = virtual root (pool), 1..=n_targets = remaining targets
    let limit = builder.puzzle.value_limit;
    let mut edges = Vec::with_capacity(n_targets + n_targets * n_targets / 4);

    // Base edges from virtual root 0 -> node (i + 1).
    for (i, &t) in targets.iter().enumerate() {
        let bits = u64::from(64 - t.leading_zeros());
        let w = if builder.find_one_step_to(t).is_some() {
            1
        } else {
            bits.max(2)
        };
        edges.push(DirectedMsaEdge {
            from: 0,
            to: i + 1,
            weight: w,
            id: 0,
        });
    }

    // Inter-target edges u -> v weighted by estimated delta synthesis cost from t_u to t_v.
    for (i, &ti) in targets.iter().enumerate() {
        let base_j_bits = u64::from(64 - ti.leading_zeros());
        for (j, &tj) in targets.iter().enumerate() {
            if i == j {
                continue;
            }
            let base_w = u64::from(64 - tj.leading_zeros()).max(2);
            let mut est_w = base_w;

            // Direct 1-step from ti via current pool or self-op.
            if (ti <= limit - ti && ti + ti == tj) || (ti > 1 && ti <= limit / ti && ti * ti == tj)
            {
                est_w = 1;
            } else {
                for (u_val, _, _) in b1_single(tj, ti, limit) {
                    if builder.contains(u_val) {
                        est_w = 1;
                        break;
                    }
                }
            }
            if est_w > 1 {
                let diff = ti.abs_diff(tj);
                let diff_bits = if diff == 0 {
                    1
                } else {
                    u64::from(64 - diff.leading_zeros()) + 1
                };
                est_w = est_w.min(diff_bits);

                if tj > ti && ti >= 2 {
                    let q0 = tj / ti;
                    let r0 = tj % ti;
                    let q_bits = if q0 <= 1 {
                        0
                    } else {
                        u64::from(64 - q0.leading_zeros())
                    };
                    let r_bits = if r0 == 0 {
                        0
                    } else {
                        u64::from(64 - r0.leading_zeros()) + 1
                    };
                    let qr_w = q_bits + r_bits + 2;
                    if qr_w < base_j_bits.saturating_add(4) {
                        est_w = est_w.min(qr_w);
                    }
                }
            }

            if est_w < base_w {
                edges.push(DirectedMsaEdge {
                    from: i + 1,
                    to: j + 1,
                    weight: est_w,
                    id: 0,
                });
            }
        }
    }

    let parents = chu_liu_edmonds_msa(num_nodes, 0, &edges);
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); num_nodes];
    for (node, p_opt) in parents.iter().enumerate().skip(1) {
        let p = p_opt.unwrap_or(0);
        children[p].push(node);
    }
    for kids in &mut children {
        kids.sort_unstable_by_key(|&v| targets[v - 1]);
    }

    let mut ordered = Vec::with_capacity(n_targets);
    let mut queue = VecDeque::with_capacity(num_nodes);
    queue.push_back(0);
    let mut visited = vec![false; num_nodes];
    visited[0] = true;
    while let Some(u) = queue.pop_front() {
        if u > 0 {
            ordered.push(targets[u - 1]);
        }
        for &v in &children[u] {
            if !visited[v] {
                visited[v] = true;
                queue.push_back(v);
            }
        }
    }
    for &t in targets {
        if !ordered.contains(&t) {
            ordered.push(t);
        }
    }
    ordered
}

/// Synthesizes shared-cluster targets into `builder` via latent hub seeding, Primitive-D bridge
/// harvesting, linear-relation completion, and Chu-Liu/Edmonds arborescence expansion.
pub fn solve_shared_into(
    targets: &[u64],
    builder: &mut DagBuilder<'_>,
    profile: &PuzzleProfile,
    activate_lll_hubs: bool,
    run_bridge_rounds: bool,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) {
    let mut remaining: Vec<u64> = targets
        .iter()
        .copied()
        .filter(|&t| !builder.contains(t) && t >= 1 && t <= builder.puzzle.value_limit)
        .collect();
    remaining.sort_unstable();
    remaining.dedup();
    if remaining.is_empty() {
        return;
    }

    let hubs = harvest_latent_hubs(&remaining, builder.puzzle, profile, activate_lll_hubs);
    if activate_lll_hubs {
        let hub_cfg = MitmConfig::fast_repair();
        for &hub in hubs.iter().take(4) {
            if !builder.contains(hub) {
                if let Some(step) = builder.find_one_step_to(hub)
                    && builder.apply_step(step)
                {
                    continue;
                }
                let active = builder.compact_pool(36);
                build_frontiers(&active, builder.puzzle.value_limit, scratch);
                if let Some(path) = search_target(scratch, hub, &hub_cfg, tscratch)
                    && builder.apply_path(&path)
                {
                    continue;
                }
                let _ = builder.synthesize_value_safe(hub, 0);
            }
        }
    }

    apply_linear_relation_completions(builder, profile);

    // Iterative Primitive-D bridge harvesting + easy target resolution round.
    let mut bridge_cfg = MitmConfig::fast_repair();
    bridge_cfg.enable_bridges = run_bridge_rounds;
    bridge_cfg.max_bridges = 16;
    bridge_cfg.keep_alt_paths = 3;

    let max_rounds = if run_bridge_rounds { 5 } else { 2 };
    for _ in 0..max_rounds {
        remaining.retain(|&t| !builder.contains(t));
        if remaining.is_empty() {
            break;
        }
        let search_pool = builder.compact_pool(36);
        let res = search_batch(
            &search_pool,
            &remaining,
            builder.puzzle.value_limit,
            &bridge_cfg,
            scratch,
        );

        let mut progressed = false;

        // Materialize all cheap resolved targets (<= 4 ops) immediately to grow shared context.
        for path in res.paths.into_iter().flatten() {
            if path.cost() <= 4 && builder.apply_path(&path) {
                progressed = true;
            }
        }

        // Materialize highest-savings non-existing Primitive-D bridge atomically.
        if run_bridge_rounds
            && let Some(top_bridge) = res
                .bridges
                .iter()
                .find(|b| b.net_savings >= 2 && !builder.contains(b.value))
        {
            let br_path = SynthesizedPath {
                target: top_bridge.value,
                steps: SmallVec::from_slice(&top_bridge.steps),
            };
            if builder.apply_path(&br_path) {
                progressed = true;
            }
        }

        if !progressed {
            break;
        }
        apply_linear_relation_completions(builder, profile);
    }

    // Order remaining targets via Chu-Liu/Edmonds MSA and synthesize in arborescence order.
    remaining.retain(|&t| !builder.contains(t));
    let ordered = order_targets_by_chu_liu_edmonds(&remaining, builder);
    let fast_cfg = MitmConfig::fast_repair();

    for target in ordered {
        if builder.contains(target) {
            continue;
        }
        if let Some(step) = builder.find_one_step_to(target)
            && builder.apply_step(step)
        {
            continue;
        }
        let active = builder.compact_pool(38);
        build_frontiers(&active, builder.puzzle.value_limit, scratch);
        if let Some(path) = search_target(scratch, target, &fast_cfg, tscratch)
            && builder.apply_path(&path)
        {
            continue;
        }
        let _ = builder.synthesize_value_safe(target, 0);
        apply_linear_relation_completions(builder, profile);
    }

    let _ = builder.finish_targets(targets, 38, scratch, tscratch);
}

/// Runs Solver C portfolio over `puzzle` reusing caller-owned MITM scratch buffers.
#[must_use]
pub fn solve_shared_portfolio_with(
    puzzle: &Puzzle,
    profile: &PuzzleProfile,
    scratch: &mut FrontierScratch,
    tscratch: &mut TargetScratch,
) -> Vec<CandidateDag> {
    let mut candidates = Vec::new();

    for &(lll_hubs, bridges, tag) in &[
        (true, true, "solver_c_lll_and_bridges"),
        (false, true, "solver_c_bridges_only"),
        (true, false, "solver_c_arborescence"),
    ] {
        let mut builder = DagBuilder::new(puzzle);
        solve_shared_into(
            &puzzle.targets,
            &mut builder,
            profile,
            lll_hubs,
            bridges,
            scratch,
            tscratch,
        );
        if let Some(cand) = builder.finalize(tag) {
            candidates.push(cand);
        }
    }

    candidates
}

/// Runs Solver C portfolio over `puzzle` producing verified candidates across hub/bridge variants.
#[must_use]
pub fn solve_shared_portfolio(puzzle: &Puzzle, profile: &PuzzleProfile) -> Vec<CandidateDag> {
    let mut scratch = FrontierScratch::new();
    let mut tscratch = TargetScratch::default();
    solve_shared_portfolio_with(puzzle, profile, &mut scratch, &mut tscratch)
}
