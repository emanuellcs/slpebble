//! Exact read-before-write live pressure evaluator and O(N) bitmask register coloring.

use slpebble_core::{Instruction, LinearProgram, MAX_REGS, NodeId, NodeKind, Reg, ValueDag};

use crate::types::PebbleError;

/// Detailed read-before-write evaluation metrics for a fixed topological ordering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrderEval {
    /// Exact peak live registers required (`max_t R_t`).
    pub peak: usize,
    /// Step index inside `order` where `peak` first occurred.
    pub worst_step: usize,
    /// Active node antichain at `worst_step`.
    pub worst_live: Vec<NodeId>,
    /// Number of operation steps where `R_t > MAX_REGS`.
    pub overflow_steps: usize,
    /// Sum of `r_t.saturating_sub(46)` across all operation steps.
    pub near_full_sum: usize,
    /// Optional per-step register pressure aligned with `order` (`0` for root entries).
    pub r_step: Vec<usize>,
}

impl OrderEval {
    /// Computes the near-full register penalty (`0` when `peak <= 48`).
    #[inline]
    #[must_use]
    pub const fn reg_cost(&self) -> usize {
        if self.peak <= MAX_REGS {
            0
        } else {
            16 * (self.peak - MAX_REGS) + self.near_full_sum
        }
    }
}

/// Computes distinct unscheduled consumer counts for every node in `dag`.
///
/// Self-operations (`a == b`) count as a single distinct consumer node so `rem_uses[u]`
/// drops to zero when the final consumer executes, preserving Theorem 2 under in-place overwrites.
#[must_use]
pub fn compute_distinct_consumer_counts(dag: &ValueDag) -> Vec<u32> {
    let mut rem_uses = vec![0u32; dag.nodes.len()];
    for node in &dag.nodes {
        if let NodeKind::Op { left, right, .. } = node.kind {
            rem_uses[left.index()] += 1;
            if right != left {
                rem_uses[right.index()] += 1;
            }
        }
    }
    rem_uses
}

/// Evaluates detailed read-before-write register pressure metrics for a fixed topological `order`.
#[must_use]
pub fn eval_order_trace(dag: &ValueDag, order: &[NodeId], record_steps: bool) -> OrderEval {
    let n = dag.nodes.len();
    let mut rem_uses = compute_distinct_consumer_counts(dag);
    let mut live = vec![false; n];
    let mut live_count = 0usize;

    for (idx, node) in dag.nodes.iter().enumerate() {
        if matches!(node.kind, NodeKind::Root { .. }) && rem_uses[idx] > 0 {
            live[idx] = true;
            live_count += 1;
        }
    }

    let mut peak = 0usize;
    let mut worst_step = 0usize;
    let mut worst_live = Vec::new();
    let mut overflow_steps = 0usize;
    let mut near_full_sum = 0usize;
    let mut r_step = if record_steps {
        Vec::with_capacity(order.len())
    } else {
        Vec::new()
    };

    for (step, &vid) in order.iter().enumerate() {
        let NodeKind::Op { left, right, .. } = dag.nodes[vid.index()].kind else {
            if record_steps {
                r_step.push(0);
            }
            continue;
        };
        let l = left.index();
        let r = right.index();

        let mut dying = 0usize;
        if rem_uses[l] == 1 {
            dying += 1;
        }
        if r != l && rem_uses[r] == 1 {
            dying += 1;
        }

        let r_t = if dying > 0 {
            live_count
        } else {
            live_count + 1
        };
        if record_steps {
            r_step.push(r_t);
        }
        if r_t > MAX_REGS {
            overflow_steps += 1;
        }
        near_full_sum += r_t.saturating_sub(46);

        if r_t > peak {
            peak = r_t;
            worst_step = step;
            worst_live = live
                .iter()
                .enumerate()
                .filter_map(|(i, &is_live)| is_live.then_some(NodeId(i as u32)))
                .collect();
            if dying == 0 {
                worst_live.push(vid);
            }
        }

        rem_uses[l] -= 1;
        if rem_uses[l] == 0 && live[l] {
            live[l] = false;
            live_count -= 1;
        }
        if r != l {
            rem_uses[r] -= 1;
            if rem_uses[r] == 0 && live[r] {
                live[r] = false;
                live_count -= 1;
            }
        }

        if rem_uses[vid.index()] > 0 && !live[vid.index()] {
            live[vid.index()] = true;
            live_count += 1;
        }
    }

    OrderEval {
        peak,
        worst_step,
        worst_live,
        overflow_steps,
        near_full_sum,
        r_step,
    }
}

/// Evaluates the exact read-before-write peak register demand for a fixed topological `order`.
///
/// Returns `(peak_regs, worst_step, active_nodes_at_worst_step)` with `peak_regs` saturated at `u8::MAX`.
#[must_use]
pub fn eval_order(dag: &ValueDag, order: &[NodeId]) -> (u8, usize, Vec<NodeId>) {
    let ev = eval_order_trace(dag, order, false);
    (
        u8::try_from(ev.peak).unwrap_or(u8::MAX),
        ev.worst_step,
        ev.worst_live,
    )
}

/// Colors a feasible topological `order` into a concrete 48-register [`LinearProgram`]
/// using greedy lowest-free-index interval coloring (Theorem 1).
pub fn color_schedule(
    dag: &ValueDag,
    order: &[NodeId],
) -> Result<(LinearProgram, u8), PebbleError> {
    let n = dag.nodes.len();
    let mut rem_uses = compute_distinct_consumer_counts(dag);
    let mut reg_of: Vec<Option<Reg>> = vec![None; n];
    let mut used_mask = 0u64;
    let mut live_count = 0usize;

    for (idx, node) in dag.nodes.iter().enumerate() {
        if let NodeKind::Root { reg } = node.kind
            && rem_uses[idx] > 0
        {
            let bit = 1u64 << reg.index();
            if (used_mask & bit) != 0 {
                return Err(PebbleError::DuplicateRoot(reg.raw()));
            }
            reg_of[idx] = Some(reg);
            used_mask |= bit;
            live_count += 1;
        }
    }

    let valid_regs_mask = if MAX_REGS == 64 {
        u64::MAX
    } else {
        (1u64 << MAX_REGS) - 1
    };
    let mut free_mask = valid_regs_mask & !used_mask;

    let mut instructions = Vec::with_capacity(order.len());
    let mut peak_regs = 0u8;

    for (step, &vid) in order.iter().enumerate() {
        let NodeKind::Op { op, left, right } = dag.nodes[vid.index()].kind else {
            continue;
        };
        let l = left.index();
        let r = right.index();
        let reg_a = reg_of[l].ok_or(PebbleError::IncompleteOrder {
            scheduled: step,
            expected: order.len(),
        })?;
        let reg_b = reg_of[r].ok_or(PebbleError::IncompleteOrder {
            scheduled: step,
            expected: order.len(),
        })?;

        let mut dying = 0usize;
        if rem_uses[l] == 1 {
            dying += 1;
        }
        if r != l && rem_uses[r] == 1 {
            dying += 1;
        }

        let r_t = if dying > 0 {
            live_count
        } else {
            live_count + 1
        };
        let r_t_u8 = u8::try_from(r_t).unwrap_or(u8::MAX);
        if r_t > MAX_REGS {
            return Err(PebbleError::RegisterExhausted {
                step,
                peak_regs: r_t_u8,
            });
        }
        peak_regs = peak_regs.max(r_t_u8);

        rem_uses[l] -= 1;
        if rem_uses[l] == 0 {
            let freed = reg_of[l].take().ok_or(PebbleError::RegisterExhausted {
                step,
                peak_regs: r_t_u8,
            })?;
            free_mask |= 1u64 << freed.index();
            live_count -= 1;
        }
        if r != l {
            rem_uses[r] -= 1;
            if rem_uses[r] == 0 {
                let freed = reg_of[r].take().ok_or(PebbleError::RegisterExhausted {
                    step,
                    peak_regs: r_t_u8,
                })?;
                free_mask |= 1u64 << freed.index();
                live_count -= 1;
            }
        }

        if free_mask == 0 {
            return Err(PebbleError::RegisterExhausted {
                step,
                peak_regs: r_t_u8,
            });
        }
        let dst_raw = free_mask.trailing_zeros() as u8;
        free_mask &= free_mask - 1;
        let dst = Reg::new(dst_raw)?;
        instructions.push(Instruction::new(op, reg_a, reg_b, dst));

        if rem_uses[vid.index()] > 0 {
            reg_of[vid.index()] = Some(dst);
            live_count += 1;
        } else {
            // Sink target: immediately release its destination register for reuse.
            free_mask |= 1u64 << dst.index();
        }
    }

    Ok((LinearProgram::new(instructions), peak_regs))
}
