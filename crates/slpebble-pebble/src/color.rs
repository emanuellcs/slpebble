//! Exact read-before-write live pressure evaluator and O(N log R) interval register coloring.

use core::cmp::Reverse;
use std::collections::BinaryHeap;

use slpebble_core::{Instruction, LinearProgram, MAX_REGS, NodeId, NodeKind, Reg, ValueDag};

use crate::types::PebbleError;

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

/// Evaluates the exact read-before-write peak register demand for a fixed topological `order`.
///
/// Returns `(peak_regs, worst_step, active_nodes_at_worst_step)`.
#[must_use]
pub fn eval_order(dag: &ValueDag, order: &[NodeId]) -> (u8, usize, Vec<NodeId>) {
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

    let mut peak_regs = 0u8;
    let mut worst_step = 0usize;
    let mut worst_live = Vec::new();

    for (step, &vid) in order.iter().enumerate() {
        let NodeKind::Op { left, right, .. } = dag.nodes[vid.index()].kind else {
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

        if r_t as u8 > peak_regs {
            peak_regs = r_t as u8;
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

    (peak_regs, worst_step, worst_live)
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
    let mut used_initial = [false; MAX_REGS];
    let mut live_count = 0usize;

    for (idx, node) in dag.nodes.iter().enumerate() {
        if let NodeKind::Root { reg } = node.kind
            && rem_uses[idx] > 0
        {
            if used_initial[reg.index()] {
                return Err(PebbleError::DuplicateRoot(reg.raw()));
            }
            reg_of[idx] = Some(reg);
            used_initial[reg.index()] = true;
            live_count += 1;
        }
    }

    let mut free_regs: BinaryHeap<Reverse<u8>> = BinaryHeap::with_capacity(MAX_REGS);
    for (idx, &used) in used_initial.iter().enumerate() {
        if !used {
            free_regs.push(Reverse(idx as u8));
        }
    }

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
        if r_t > MAX_REGS {
            return Err(PebbleError::RegisterExhausted {
                step,
                peak_regs: r_t as u8,
            });
        }
        peak_regs = peak_regs.max(r_t as u8);

        rem_uses[l] -= 1;
        if rem_uses[l] == 0 {
            let freed = reg_of[l].take().ok_or(PebbleError::RegisterExhausted {
                step,
                peak_regs: r_t as u8,
            })?;
            free_regs.push(Reverse(freed.raw()));
            live_count -= 1;
        }
        if r != l {
            rem_uses[r] -= 1;
            if rem_uses[r] == 0 {
                let freed = reg_of[r].take().ok_or(PebbleError::RegisterExhausted {
                    step,
                    peak_regs: r_t as u8,
                })?;
                free_regs.push(Reverse(freed.raw()));
                live_count -= 1;
            }
        }

        let Reverse(dst_raw) = free_regs.pop().ok_or(PebbleError::RegisterExhausted {
            step,
            peak_regs: r_t as u8,
        })?;
        let dst = Reg::new(dst_raw)?;
        instructions.push(Instruction::new(op, reg_a, reg_b, dst));

        if rem_uses[vid.index()] > 0 {
            reg_of[vid.index()] = Some(dst);
            live_count += 1;
        } else {
            // Sink target: immediately release its destination register for reuse.
            free_regs.push(Reverse(dst.raw()));
        }
    }

    Ok((LinearProgram::new(instructions), peak_regs))
}
