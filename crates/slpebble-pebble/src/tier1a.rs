//! Tier 1A dominance-collapsed priority scheduling portfolio (6 rules + peak restarts).

use slpebble_core::{MAX_REGS, NodeId, NodeKind, Puzzle, ValueDag};

use crate::color::{color_schedule, compute_distinct_consumer_counts, eval_order};
use crate::types::{PebbleError, PebbleResult};

#[derive(Clone, Copy)]
enum SpikeRule {
    LastUseProximity,
    ErshovDemand,
    MinActiveCut,
    TargetConeDfs,
    PeakBiased { seed: u64 },
}

pub(crate) struct DagMeta {
    pub(crate) n: usize,
    pub(crate) op_count: usize,
    pub(crate) is_op: Vec<bool>,
    pub(crate) init_rem_uses: Vec<u32>,
    pub(crate) init_unsched_preds: Vec<u8>,
    consumer_offsets: Vec<u32>,
    consumer_data: Vec<u32>,
    pub(crate) ershov: Vec<u32>,
    cone_info: Option<(Vec<usize>, Vec<usize>)>,
}

impl DagMeta {
    pub(crate) fn from_dag(dag: &ValueDag) -> Self {
        let n = dag.nodes.len();
        let mut is_op = vec![false; n];
        let mut op_count = 0usize;
        let init_rem_uses = compute_distinct_consumer_counts(dag);
        let mut init_unsched_preds = vec![0u8; n];
        let mut ershov = vec![1u32; n];
        let mut consumer_counts = vec![0u32; n];

        for (idx, node) in dag.nodes.iter().enumerate() {
            if let NodeKind::Op { left, right, .. } = node.kind {
                is_op[idx] = true;
                op_count += 1;
                let l = left.index();
                let r = right.index();
                consumer_counts[l] += 1;
                if is_op[l] {
                    init_unsched_preds[idx] += 1;
                }
                if r != l {
                    consumer_counts[r] += 1;
                    if is_op[r] {
                        init_unsched_preds[idx] += 1;
                    }
                }

                ershov[idx] = if l == r {
                    ershov[l]
                } else if ershov[l] == ershov[r] {
                    ershov[l] + 1
                } else {
                    ershov[l].max(ershov[r])
                };
            }
        }

        let mut consumer_offsets = Vec::with_capacity(n + 1);
        let mut total_edges = 0u32;
        for &cnt in &consumer_counts {
            consumer_offsets.push(total_edges);
            total_edges += cnt;
        }
        consumer_offsets.push(total_edges);

        let mut write_pos = consumer_offsets[..n].to_vec();
        let mut consumer_data = vec![0u32; total_edges as usize];
        for (idx, node) in dag.nodes.iter().enumerate() {
            if let NodeKind::Op { left, right, .. } = node.kind {
                let l = left.index();
                consumer_data[write_pos[l] as usize] = idx as u32;
                write_pos[l] += 1;
                let r = right.index();
                if r != l {
                    consumer_data[write_pos[r] as usize] = idx as u32;
                    write_pos[r] += 1;
                }
            }
        }

        Self {
            n,
            op_count,
            is_op,
            init_rem_uses,
            init_unsched_preds,
            consumer_offsets,
            consumer_data,
            ershov,
            cone_info: None,
        }
    }

    #[inline]
    pub(crate) fn consumers(&self, node: usize) -> &[u32] {
        let start = self.consumer_offsets[node] as usize;
        let end = self.consumer_offsets[node + 1] as usize;
        &self.consumer_data[start..end]
    }

    fn ensure_cones(&mut self, dag: &ValueDag) {
        if self.cone_info.is_some() {
            return;
        }
        let sinks: Vec<usize> = (0..self.n)
            .filter(|&i| self.is_op[i] && self.init_rem_uses[i] == 0)
            .collect();
        let mut sink_cones: Vec<(usize, Vec<usize>)> = Vec::with_capacity(sinks.len());
        let mut seen = vec![usize::MAX; self.n];
        let mut stack = Vec::new();
        for (tag, &s) in sinks.iter().enumerate() {
            let mut cone = Vec::new();
            stack.push(s);
            seen[s] = tag;
            while let Some(cur) = stack.pop() {
                if self.is_op[cur] {
                    cone.push(cur);
                }
                if let NodeKind::Op { left, right, .. } = dag.nodes[cur].kind {
                    for dep in [left.index(), right.index()] {
                        if seen[dep] != tag {
                            seen[dep] = tag;
                            stack.push(dep);
                        }
                    }
                }
            }
            sink_cones.push((s, cone));
        }
        sink_cones.sort_by_key(|(_, c)| c.len());

        let mut sink_cone_id = vec![usize::MAX; self.n];
        let mut cone_sizes = Vec::with_capacity(sink_cones.len());
        for (cid, (_, cone)) in sink_cones.iter().enumerate() {
            cone_sizes.push(cone.len());
            for &node in cone {
                if sink_cone_id[node] == usize::MAX {
                    sink_cone_id[node] = cid;
                }
            }
        }
        self.cone_info = Some((sink_cone_id, cone_sizes));
    }
}

#[inline]
const fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
pub(crate) fn cascade_score(
    dag: &ValueDag,
    meta: &DagMeta,
    rem_uses: &[u32],
    vid: usize,
) -> (u8, u8, u32, usize) {
    let NodeKind::Op { left, right, .. } = dag.nodes[vid].kind else {
        return (0, 0, 0, usize::MAX);
    };
    let l = left.index();
    let r = right.index();
    let mut dying = 0u8;
    if rem_uses[l] == 1 {
        dying += 1;
    }
    if r != l && rem_uses[r] == 1 {
        dying += 1;
    }
    let is_sink = u8::from(rem_uses[vid] == 0);
    (dying, is_sink, meta.ershov[vid], usize::MAX - vid)
}

fn schedule_with_rule(
    dag: &ValueDag,
    meta: &mut DagMeta,
    rule: SpikeRule,
    peak_set: Option<&[bool]>,
) -> Result<Vec<NodeId>, PebbleError> {
    if matches!(rule, SpikeRule::ErshovDemand | SpikeRule::TargetConeDfs) {
        meta.ensure_cones(dag);
    }

    let mut rem_uses = meta.init_rem_uses.clone();
    let mut unsched_preds = meta.init_unsched_preds.clone();
    let mut scheduled = vec![false; meta.n];
    let mut live = vec![false; meta.n];
    let mut cone_rem = meta
        .cone_info
        .as_ref()
        .map_or_else(Vec::new, |(_, sizes)| sizes.clone());

    for i in 0..meta.n {
        if !meta.is_op[i] && rem_uses[i] > 0 {
            live[i] = true;
        }
    }

    let mut cascade = Vec::with_capacity(64);
    let mut spike = Vec::with_capacity(64);
    let mut in_cascade = vec![false; meta.n];
    let mut in_spike = vec![false; meta.n];

    let is_casc_node = |v: usize, ru: &[u32]| -> bool {
        let NodeKind::Op { left, right, .. } = dag.nodes[v].kind else {
            return false;
        };
        ru[left.index()] == 1 || ru[right.index()] == 1
    };

    for i in 0..meta.n {
        if meta.is_op[i] && unsched_preds[i] == 0 {
            if is_casc_node(i, &rem_uses) {
                in_cascade[i] = true;
                cascade.push(i);
            } else {
                in_spike[i] = true;
                spike.push(i);
            }
        }
    }

    let mut order = Vec::with_capacity(meta.op_count);

    while !cascade.is_empty() || !spike.is_empty() {
        let chosen = if cascade.is_empty() {
            let mut best_pos = 0usize;
            let mut best_key = spike_priority(
                dag,
                meta,
                &rem_uses,
                &unsched_preds,
                &live,
                &cone_rem,
                peak_set,
                rule,
                spike[0],
            );
            for (pos, &vid) in spike.iter().enumerate().skip(1) {
                let k = spike_priority(
                    dag,
                    meta,
                    &rem_uses,
                    &unsched_preds,
                    &live,
                    &cone_rem,
                    peak_set,
                    rule,
                    vid,
                );
                if k < best_key {
                    best_key = k;
                    best_pos = pos;
                }
            }
            let v = spike.swap_remove(best_pos);
            in_spike[v] = false;
            v
        } else {
            let mut best_pos = 0usize;
            let mut best_key = cascade_score(dag, meta, &rem_uses, cascade[0]);
            for (pos, &vid) in cascade.iter().enumerate().skip(1) {
                let k = cascade_score(dag, meta, &rem_uses, vid);
                if k > best_key {
                    best_key = k;
                    best_pos = pos;
                }
            }
            let v = cascade.swap_remove(best_pos);
            in_cascade[v] = false;
            v
        };

        scheduled[chosen] = true;
        order.push(NodeId(chosen as u32));
        if let Some((sink_cone_id, _)) = &meta.cone_info {
            let cid = sink_cone_id[chosen];
            if cid != usize::MAX {
                cone_rem[cid] = cone_rem[cid].saturating_sub(1);
            }
        }

        let NodeKind::Op { left, right, .. } = dag.nodes[chosen].kind else {
            continue;
        };
        let l = left.index();
        let r = right.index();
        let ops = if l == r {
            [Some(l), None]
        } else {
            [Some(l), Some(r)]
        };

        for u in ops.into_iter().flatten() {
            rem_uses[u] -= 1;
            if rem_uses[u] == 0 {
                live[u] = false;
            } else if rem_uses[u] == 1 {
                for &w_u32 in meta.consumers(u) {
                    let w = w_u32 as usize;
                    if !scheduled[w] && in_spike[w] {
                        if let Some(pos) = spike.iter().position(|&x| x == w) {
                            spike.swap_remove(pos);
                        }
                        in_spike[w] = false;
                        in_cascade[w] = true;
                        cascade.push(w);
                    }
                }
            }
        }

        if rem_uses[chosen] > 0 {
            live[chosen] = true;
        }

        for &w_u32 in meta.consumers(chosen) {
            let w = w_u32 as usize;
            if scheduled[w] {
                continue;
            }
            unsched_preds[w] -= 1;
            if unsched_preds[w] == 0 {
                if is_casc_node(w, &rem_uses) {
                    in_cascade[w] = true;
                    cascade.push(w);
                } else {
                    in_spike[w] = true;
                    spike.push(w);
                }
            }
        }
    }

    if order.len() != meta.op_count {
        return Err(PebbleError::IncompleteOrder {
            scheduled: order.len(),
            expected: meta.op_count,
        });
    }
    Ok(order)
}

#[allow(clippy::too_many_arguments)]
fn spike_priority(
    dag: &ValueDag,
    meta: &DagMeta,
    rem_uses: &[u32],
    unsched_preds: &[u8],
    live: &[bool],
    cone_rem: &[usize],
    peak_set: Option<&[bool]>,
    rule: SpikeRule,
    vid: usize,
) -> (u64, u64, u64, usize) {
    let NodeKind::Op { left, right, .. } = dag.nodes[vid].kind else {
        return (u64::MAX, u64::MAX, u64::MAX, vid);
    };
    let l = left.index();
    let r = right.index();
    let min_rem = rem_uses[l].min(rem_uses[r]) as u64;
    let sum_rem = (rem_uses[l] + rem_uses[r]) as u64;

    match rule {
        SpikeRule::LastUseProximity => (min_rem, sum_rem, u64::from(meta.ershov[vid]), vid),
        SpikeRule::ErshovDemand => {
            let has_open_parent = u64::from(
                !(matches!(dag.nodes[l].kind, NodeKind::Root { .. })
                    && matches!(dag.nodes[r].kind, NodeKind::Root { .. })),
            );
            let cone_left = meta.cone_info.as_ref().map_or(usize::MAX, |(ids, _)| {
                let cid = ids[vid];
                if cid == usize::MAX {
                    usize::MAX
                } else {
                    cone_rem[cid]
                }
            });
            (
                1 - has_open_parent,
                cone_left as u64,
                u64::MAX - u64::from(meta.ershov[vid]),
                vid,
            )
        }
        SpikeRule::MinActiveCut => {
            let cons = meta.consumers(vid);
            let unlocked = cons
                .iter()
                .filter(|&&w| unsched_preds[w as usize] == 1)
                .count() as u64;
            let live_bonus = u64::from(live[l]) + u64::from(r != l && live[r]);
            (
                u64::MAX - unlocked,
                cons.len() as u64,
                u64::MAX - live_bonus,
                vid,
            )
        }
        SpikeRule::TargetConeDfs => {
            let cone_left = meta.cone_info.as_ref().map_or(usize::MAX, |(ids, _)| {
                let cid = ids[vid];
                if cid == usize::MAX {
                    usize::MAX
                } else {
                    cone_rem[cid]
                }
            });
            (cone_left as u64, min_rem, sum_rem, vid)
        }
        SpikeRule::PeakBiased { seed } => {
            let touches_peak = peak_set.map_or(0, |p| u64::from(p[l] || p[r]));
            let jitter = splitmix(seed ^ (vid as u64)) & 7;
            (1 - touches_peak, min_rem + jitter, sum_rem, vid)
        }
    }
}

/// Rule 5: schedules the transposed Op-DAG and reverses the resulting order.
fn schedule_reverse_dual(dag: &ValueDag, meta: &DagMeta) -> Option<Vec<NodeId>> {
    if meta.op_count == 0 {
        return Some(Vec::new());
    }
    let mut rev_preds: Vec<Vec<usize>> = vec![Vec::new(); meta.n];
    let mut in_deg_rev = vec![0u32; meta.n];

    for (idx, node) in dag.nodes.iter().enumerate() {
        if let NodeKind::Op { left, right, .. } = node.kind {
            let l = left.index();
            let r = right.index();
            if meta.is_op[l] {
                rev_preds[idx].push(l);
                in_deg_rev[l] += 1;
            }
            if r != l && meta.is_op[r] {
                rev_preds[idx].push(r);
                in_deg_rev[r] += 1;
            }
        }
    }

    let mut ready: Vec<usize> = (0..meta.n)
        .filter(|&i| meta.is_op[i] && in_deg_rev[i] == 0)
        .collect();
    let mut rev_order = Vec::with_capacity(meta.op_count);

    while !ready.is_empty() {
        let mut best_pos = 0usize;
        let mut best_key = (
            rev_preds[ready[0]]
                .iter()
                .filter(|&&u| in_deg_rev[u] == 1)
                .count(),
            meta.ershov[ready[0]],
        );
        for (pos, &vid) in ready.iter().enumerate().skip(1) {
            let clears = rev_preds[vid]
                .iter()
                .filter(|&&u| in_deg_rev[u] == 1)
                .count();
            let key = (clears, meta.ershov[vid]);
            if key > best_key {
                best_key = key;
                best_pos = pos;
            }
        }
        let v = ready.swap_remove(best_pos);
        rev_order.push(NodeId(v as u32));
        for &u in &rev_preds[v] {
            in_deg_rev[u] -= 1;
            if in_deg_rev[u] == 0 {
                ready.push(u);
            }
        }
    }

    if rev_order.len() != meta.op_count {
        return None;
    }
    rev_order.reverse();
    Some(rev_order)
}

/// Runs Tier 1A dominance-collapsed priority scheduling portfolio across 6 rules,
/// verifying the DAG specification first.
pub fn schedule_tier1a(puzzle: &Puzzle, dag: &ValueDag) -> Result<PebbleResult, PebbleError> {
    slpebble_core::verify_dag(puzzle, dag)?;
    schedule_tier1a_unchecked(dag)
}

/// Runs Tier 1A scheduling on an already-verified topological [`ValueDag`] without
/// re-running `verify_dag` allocation overhead.
pub fn schedule_tier1a_unchecked(dag: &ValueDag) -> Result<PebbleResult, PebbleError> {
    let mut meta = DagMeta::from_dag(dag);
    if meta.op_count == 0 {
        return Ok(PebbleResult::Feasible {
            program: slpebble_core::LinearProgram::default(),
            peak_regs: 0,
        });
    }

    let mut best_peak = u8::MAX;
    let mut best_worst_live: Vec<NodeId> = Vec::new();

    let primary_rules = [
        SpikeRule::LastUseProximity,
        SpikeRule::TargetConeDfs,
        SpikeRule::ErshovDemand,
        SpikeRule::MinActiveCut,
    ];

    for rule in primary_rules {
        let order = schedule_with_rule(dag, &mut meta, rule, None)?;
        let (peak, _, worst_live) = eval_order(dag, &order);
        if usize::from(peak) <= MAX_REGS {
            let (program, colored_peak) = color_schedule(dag, &order)?;
            return Ok(PebbleResult::Feasible {
                program,
                peak_regs: colored_peak,
            });
        }
        if peak < best_peak {
            best_peak = peak;
            best_worst_live = worst_live;
        }
    }

    if let Some(order) = schedule_reverse_dual(dag, &meta) {
        let (peak, _, worst_live) = eval_order(dag, &order);
        if usize::from(peak) <= MAX_REGS {
            let (program, colored_peak) = color_schedule(dag, &order)?;
            return Ok(PebbleResult::Feasible {
                program,
                peak_regs: colored_peak,
            });
        }
        if peak < best_peak {
            best_peak = peak;
            best_worst_live = worst_live;
        }
    }

    if (49..=54).contains(&best_peak) {
        let mut peak_mask = vec![false; meta.n];
        for &id in &best_worst_live {
            peak_mask[id.index()] = true;
        }
        for seed in 1u64..=8u64 {
            let order = schedule_with_rule(
                dag,
                &mut meta,
                SpikeRule::PeakBiased { seed },
                Some(&peak_mask),
            )?;
            let (peak, _, worst_live) = eval_order(dag, &order);
            if usize::from(peak) <= MAX_REGS {
                let (program, colored_peak) = color_schedule(dag, &order)?;
                return Ok(PebbleResult::Feasible {
                    program,
                    peak_regs: colored_peak,
                });
            }
            if peak < best_peak {
                best_peak = peak;
                best_worst_live = worst_live;
            }
        }
    }

    Ok(PebbleResult::Infeasible {
        peak_regs: best_peak,
        bottleneck_antichain: best_worst_live,
        proven_exact: false,
    })
}
