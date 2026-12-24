//! Tier 1B dominance-collapsed beam search over quiescent Theorem 2 states.

use bitvec::prelude::BitVec;
use hashbrown::HashMap;
use slpebble_core::{MAX_REGS, NodeId, NodeKind, Puzzle, ValueDag, zobrist};
use smallvec::SmallVec;

use crate::color::{OrderEval, color_schedule, eval_order_trace};
use crate::tier1a::{
    DagMeta, cascade_score, eval_tier1a_best_unchecked, schedule_tier1a_unchecked,
};
use crate::types::{PebbleError, PebbleResult};

/// Default beam width for Tier 1B pebbling.
pub const DEFAULT_BEAM_WIDTH: usize = 64;
const MAX_SPIKE_BRANCH: usize = 10;

/// Quiescent state after draining all ready zero-spike (`|D| >= 1`) cascades.
#[derive(Clone)]
pub(crate) struct PebbleSearchState {
    pub(crate) scheduled: BitVec,
    pub(crate) sched_hash: u64,
    pub(crate) rem_uses: Vec<u32>,
    pub(crate) unsched_preds: Vec<u8>,
    pub(crate) ready: Vec<u32>,
    pub(crate) live_count: usize,
    pub(crate) peak: usize,
    pub(crate) order: Vec<NodeId>,
}

impl PebbleSearchState {
    pub(crate) fn new(meta: &DagMeta) -> Self {
        let mut live_count = 0usize;
        let mut ready = Vec::with_capacity(64);
        for i in 0..meta.n {
            if meta.is_op[i] {
                if meta.init_unsched_preds[i] == 0 {
                    ready.push(i as u32);
                }
            } else if meta.init_rem_uses[i] > 0 {
                live_count += 1;
            }
        }
        Self {
            scheduled: BitVec::repeat(false, meta.n),
            sched_hash: 0,
            rem_uses: meta.init_rem_uses.clone(),
            unsched_preds: meta.init_unsched_preds.clone(),
            ready,
            live_count,
            peak: live_count,
            order: Vec::with_capacity(meta.op_count),
        }
    }

    #[inline]
    pub(crate) fn is_cascade_node(&self, dag: &ValueDag, v: usize) -> bool {
        let NodeKind::Op { left, right, .. } = dag.nodes[v].kind else {
            return false;
        };
        let l = left.index();
        let r = right.index();
        self.rem_uses[l] == 1 || (r != l && self.rem_uses[r] == 1)
    }

    /// Executes operation `v`, which must already be removed from `self.ready`.
    #[inline]
    pub(crate) fn step_op(&mut self, dag: &ValueDag, meta: &DagMeta, v: usize) {
        let NodeKind::Op { left, right, .. } = dag.nodes[v].kind else {
            return;
        };
        let l = left.index();
        let r = right.index();
        let dying = self.rem_uses[l] == 1 || (r != l && self.rem_uses[r] == 1);
        let r_t = if dying {
            self.live_count
        } else {
            self.live_count + 1
        };
        self.peak = self.peak.max(r_t);
        self.scheduled.set(v, true);
        self.sched_hash ^= zobrist::splitmix64((v as u64) ^ 0x9E37_79B9_7F4A_7C15);
        self.order.push(NodeId(v as u32));

        self.rem_uses[l] -= 1;
        if self.rem_uses[l] == 0 {
            self.live_count -= 1;
        }
        if r != l {
            self.rem_uses[r] -= 1;
            if self.rem_uses[r] == 0 {
                self.live_count -= 1;
            }
        }
        if self.rem_uses[v] > 0 {
            self.live_count += 1;
        }

        for &w_u32 in meta.consumers(v) {
            let w = w_u32 as usize;
            if !self.scheduled[w] {
                self.unsched_preds[w] -= 1;
                if self.unsched_preds[w] == 0 {
                    self.ready.push(w_u32);
                }
            }
        }
    }

    /// Executes Theorem 2 zero-spike dominance drains (`|D| >= 1`) first, followed by
    /// ready sinks (`rem_uses[v] == 0`) whenever `live_count + 1 <= sink_limit`.
    pub(crate) fn drain_zero_spikes(&mut self, dag: &ValueDag, meta: &DagMeta, sink_limit: usize) {
        loop {
            let mut best_pos: Option<usize> = None;
            let mut best_key = (0u8, 0u8, 0u32, 0usize);
            for (pos, &vid_u32) in self.ready.iter().enumerate() {
                let vid = vid_u32 as usize;
                if self.is_cascade_node(dag, vid) {
                    let key = cascade_score(dag, meta, &self.rem_uses, vid);
                    if best_pos.is_none() || key > best_key {
                        best_key = key;
                        best_pos = Some(pos);
                    }
                }
            }
            if let Some(pos) = best_pos {
                let chosen = self.ready.swap_remove(pos) as usize;
                self.step_op(dag, meta, chosen);
                continue;
            }

            if self.live_count < sink_limit
                && let Some(pos) = self
                    .ready
                    .iter()
                    .position(|&vid_u32| self.rem_uses[vid_u32 as usize] == 0)
            {
                let chosen = self.ready.swap_remove(pos) as usize;
                self.step_op(dag, meta, chosen);
                continue;
            }
            break;
        }
    }

    /// Returns candidate spike positions inside `self.ready` ordered by heuristic quality.
    pub(crate) fn sorted_spike_positions(&self, dag: &ValueDag, meta: &DagMeta) -> Vec<usize> {
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        struct SpikeScore(u8, usize, u8, u32, usize);

        let mut cands: Vec<(SpikeScore, usize)> = self
            .ready
            .iter()
            .enumerate()
            .filter_map(|(pos, &vid_u32)| {
                let vid = vid_u32 as usize;
                if self.is_cascade_node(dag, vid) {
                    return None;
                }
                let NodeKind::Op { left, right, .. } = dag.nodes[vid].kind else {
                    return None;
                };
                let l = left.index();
                let r = right.index();
                let rem_min = if l == r {
                    self.rem_uses[l]
                } else {
                    self.rem_uses[l].min(self.rem_uses[r])
                };
                let mut unlocks_ready = 0usize;
                let mut unlocks_casc = 0usize;
                for &w_u32 in meta.consumers(vid) {
                    let w = w_u32 as usize;
                    if !self.scheduled[w] && self.unsched_preds[w] == 1 {
                        unlocks_ready += 1;
                        if self.is_cascade_node(dag, w) || self.rem_uses[vid] == 1 {
                            unlocks_casc += 1;
                        }
                    }
                }
                let is_sink = u8::from(self.rem_uses[vid] == 0);
                let key = SpikeScore(
                    1 - is_sink,
                    usize::MAX - unlocks_casc,
                    u8::from(rem_min > 2),
                    rem_min,
                    usize::MAX - unlocks_ready,
                );
                Some((key, pos))
            })
            .collect();
        cands.sort_unstable_by_key(|&(k, p)| (k, p));
        cands.into_iter().map(|(_, pos)| pos).collect()
    }
}

fn insert_dedup_state(
    dedup_idx: &mut HashMap<u64, SmallVec<[usize; 2]>>,
    next_beam: &mut Vec<PebbleSearchState>,
    child: PebbleSearchState,
) {
    let entry = dedup_idx.entry(child.sched_hash).or_default();
    for &slot in entry.iter() {
        if next_beam[slot].scheduled == child.scheduled {
            if (child.peak, child.live_count) < (next_beam[slot].peak, next_beam[slot].live_count) {
                next_beam[slot] = child;
            }
            return;
        }
    }
    let slot = next_beam.len();
    entry.push(slot);
    next_beam.push(child);
}

/// Runs Tier 1B dominance-collapsed beam search, verifying the DAG specification first.
pub fn schedule_tier1b(
    puzzle: &Puzzle,
    dag: &ValueDag,
    beam_width: usize,
) -> Result<PebbleResult, PebbleError> {
    slpebble_core::verify_dag(puzzle, dag)?;
    schedule_tier1b_unchecked(dag, beam_width)
}

/// Runs Tier 1B beam search alone, returning `Some(Feasible)` on success or `None` if exhausted.
pub(crate) fn schedule_tier1b_only_unchecked(
    dag: &ValueDag,
    beam_width: usize,
) -> Result<Option<PebbleResult>, PebbleError> {
    let meta = DagMeta::from_dag(dag);
    if meta.op_count == 0 {
        return Ok(Some(PebbleResult::Feasible {
            program: slpebble_core::LinearProgram::default(),
            peak_regs: 0,
        }));
    }

    let effective_width = if meta.op_count > 1_024 {
        beam_width.clamp(1, 32)
    } else {
        beam_width.max(1)
    };

    let mut init = PebbleSearchState::new(&meta);
    init.drain_zero_spikes(dag, &meta, MAX_REGS);
    if init.peak <= MAX_REGS && init.order.len() == meta.op_count {
        let (program, peak) = color_schedule(dag, &init.order)?;
        return Ok(Some(PebbleResult::Feasible {
            program,
            peak_regs: peak,
        }));
    }

    let mut beam: Vec<PebbleSearchState> = if init.peak <= MAX_REGS {
        vec![init]
    } else {
        Vec::new()
    };

    while !beam.is_empty() {
        let mut dedup_idx: HashMap<u64, SmallVec<[usize; 2]>> =
            HashMap::with_capacity(effective_width * 4);
        let mut next_beam: Vec<PebbleSearchState> = Vec::with_capacity(effective_width * 4);

        for state in &beam {
            if state.order.len() == meta.op_count {
                let (program, peak) = color_schedule(dag, &state.order)?;
                return Ok(Some(PebbleResult::Feasible {
                    program,
                    peak_regs: peak,
                }));
            }
            if state.live_count + 1 > MAX_REGS {
                continue;
            }
            let positions = state.sorted_spike_positions(dag, &meta);
            for pos in positions.into_iter().take(MAX_SPIKE_BRANCH) {
                let mut child = state.clone();
                let chosen = child.ready.swap_remove(pos) as usize;
                child.step_op(dag, &meta, chosen);
                if child.peak > MAX_REGS {
                    continue;
                }
                child.drain_zero_spikes(dag, &meta, MAX_REGS);
                if child.peak > MAX_REGS {
                    continue;
                }
                if child.order.len() == meta.op_count {
                    let (program, peak) = color_schedule(dag, &child.order)?;
                    return Ok(Some(PebbleResult::Feasible {
                        program,
                        peak_regs: peak,
                    }));
                }

                insert_dedup_state(&mut dedup_idx, &mut next_beam, child);
            }
        }

        if next_beam.is_empty() {
            break;
        }
        if next_beam.len() > effective_width {
            next_beam.select_nth_unstable_by_key(effective_width - 1, |s| {
                (
                    s.live_count,
                    meta.op_count.saturating_sub(s.order.len()),
                    s.peak,
                )
            });
            next_beam.truncate(effective_width);
        }
        beam = next_beam;
    }

    Ok(None)
}

/// Runs Tier 1B beam search over an already-verified [`ValueDag`] without repeating `verify_dag`.
pub fn schedule_tier1b_unchecked(
    dag: &ValueDag,
    beam_width: usize,
) -> Result<PebbleResult, PebbleError> {
    if let Some(res) = schedule_tier1b_only_unchecked(dag, beam_width)? {
        return Ok(res);
    }

    match schedule_tier1a_unchecked(dag)? {
        ok @ PebbleResult::Feasible { .. } => Ok(ok),
        PebbleResult::Rematerialized { .. } => unreachable!(),
        PebbleResult::Infeasible {
            peak_regs,
            bottleneck_antichain,
            ..
        } => Ok(PebbleResult::Infeasible {
            peak_regs: peak_regs.max((MAX_REGS + 1) as u8),
            bottleneck_antichain,
            proven_exact: false,
        }),
    }
}

/// Runs Tier 1A scheduling first, escalating directly to Tier 1B without repeating Tier 1A on failure.
pub fn schedule_tier1a_or_1b_unchecked(
    dag: &ValueDag,
    beam_width: usize,
) -> Result<PebbleResult, PebbleError> {
    let r1a = schedule_tier1a_unchecked(dag)?;
    if r1a.is_feasible() {
        return Ok(r1a);
    }
    if let Some(r1b) = schedule_tier1b_only_unchecked(dag, beam_width)? {
        return Ok(r1b);
    }
    Ok(r1a)
}

/// Evaluates Tier 1A first and escalates to unconstrained Tier 1B beam search when
/// `eval.peak` is in `(MAX_REGS, MAX_REGS + 16]` and `beam_width > 0`, returning the
/// minimum `(peak, overflow_steps, reg_cost())` schedule.
pub fn eval_tier1a_or_1b_best_unchecked(
    dag: &ValueDag,
    beam_width: usize,
) -> Result<(Vec<NodeId>, OrderEval), PebbleError> {
    let (order_1a, ev_1a) = eval_tier1a_best_unchecked(dag)?;
    if ev_1a.peak <= MAX_REGS || beam_width == 0 || ev_1a.peak > MAX_REGS + 16 {
        return Ok((order_1a, ev_1a));
    }
    if let Some((order_1b, ev_1b)) = beam_min_peak_order_eval(dag, beam_width)
        && (ev_1b.peak, ev_1b.overflow_steps, ev_1b.reg_cost())
            < (ev_1a.peak, ev_1a.overflow_steps, ev_1a.reg_cost())
    {
        return Ok((order_1b, ev_1b));
    }
    Ok((order_1a, ev_1a))
}

/// Runs unconstrained-ceiling Tier 1B beam search returning the best `(order, OrderEval)`
/// ranked by `(peak, overflow_steps, reg_cost())`, stopping early once `peak <= MAX_REGS`.
pub(crate) fn beam_min_peak_order_eval(
    dag: &ValueDag,
    beam_width: usize,
) -> Option<(Vec<NodeId>, OrderEval)> {
    let meta = DagMeta::from_dag(dag);
    if meta.op_count == 0 {
        return Some((
            Vec::new(),
            OrderEval {
                peak: 0,
                worst_step: 0,
                worst_live: Vec::new(),
                overflow_steps: 0,
                near_full_sum: 0,
                r_step: Vec::new(),
            },
        ));
    }

    let effective_width = if meta.op_count > 1_024 {
        beam_width.clamp(1, 32)
    } else {
        beam_width.max(1)
    };

    let mut init = PebbleSearchState::new(&meta);
    let init_limit = init.peak;
    init.drain_zero_spikes(dag, &meta, init_limit);
    if init.order.len() == meta.op_count {
        let ev = eval_order_trace(dag, &init.order, false);
        return Some((init.order, ev));
    }

    let mut beam = vec![init];
    let mut best_done: Option<(Vec<NodeId>, OrderEval)> = None;

    let consider_done = |best: &mut Option<(Vec<NodeId>, OrderEval)>, order: Vec<NodeId>| -> bool {
        let ev = eval_order_trace(dag, &order, false);
        let done_feasible = ev.peak <= MAX_REGS;
        let key = (ev.peak, ev.overflow_steps, ev.reg_cost());
        let better = best
            .as_ref()
            .is_none_or(|(_, be)| key < (be.peak, be.overflow_steps, be.reg_cost()));
        if better {
            *best = Some((order, ev));
        }
        done_feasible
    };

    'outer: while !beam.is_empty() {
        let mut dedup_idx: HashMap<u64, SmallVec<[usize; 2]>> =
            HashMap::with_capacity(effective_width * 4);
        let mut next_beam: Vec<PebbleSearchState> = Vec::with_capacity(effective_width * 4);

        for state in &beam {
            if state.order.len() == meta.op_count {
                if consider_done(&mut best_done, state.order.clone()) {
                    break 'outer;
                }
                continue;
            }
            if let Some((_, ref be)) = best_done
                && state.peak > be.peak
            {
                continue;
            }
            let positions = state.sorted_spike_positions(dag, &meta);
            for pos in positions.into_iter().take(MAX_SPIKE_BRANCH) {
                let mut child = state.clone();
                let chosen = child.ready.swap_remove(pos) as usize;
                child.step_op(dag, &meta, chosen);
                let cur_peak = child.peak;
                child.drain_zero_spikes(dag, &meta, cur_peak);
                if let Some((_, ref be)) = best_done
                    && child.peak > be.peak
                {
                    continue;
                }
                if child.order.len() == meta.op_count {
                    if consider_done(&mut best_done, child.order) {
                        break 'outer;
                    }
                    continue;
                }
                insert_dedup_state(&mut dedup_idx, &mut next_beam, child);
            }
        }

        if next_beam.is_empty() {
            break;
        }
        if next_beam.len() > effective_width {
            next_beam.select_nth_unstable_by_key(effective_width - 1, |s| {
                (
                    s.peak,
                    s.live_count,
                    meta.op_count.saturating_sub(s.order.len()),
                )
            });
            next_beam.truncate(effective_width);
        }
        beam = next_beam;
    }

    best_done
}
