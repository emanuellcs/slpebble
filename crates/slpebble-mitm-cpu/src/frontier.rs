//! Zero-allocation depth-1 (`F1`), depth-2 (`F2`), and 1-step backward (`B1`) frontier builders.

use hashbrown::hash_map::Entry;
use slpebble_core::Op;
use smallvec::SmallVec;

use crate::scratch::{F1Entry, F2Entry, FrontierScratch, encode_f1, encode_f2, encode_pool};

/// Builds canonical deduplicated `F0`, `F1`, and `F2` frontiers inside `scratch`, retaining capacity.
pub fn build_frontiers(pool: &[u64], value_limit: u64, scratch: &mut FrontierScratch) {
    scratch.sorted_pool.clear();
    scratch.f1.clear();
    scratch.f2.clear();
    scratch.f2_sorted.clear();
    scratch.val_map.clear();
    scratch.histogram.clear();
    scratch.pool_histogram.clear();
    scratch.value_limit = value_limit;

    if value_limit == 0 {
        return;
    }

    for &val in pool {
        if val > 0 && val <= value_limit {
            scratch.sorted_pool.push(val);
        }
    }
    scratch.sorted_pool.sort_unstable();
    scratch.sorted_pool.dedup();

    for (idx, &val) in scratch.sorted_pool.iter().enumerate() {
        let Ok(idx_u32) = u32::try_from(idx) else {
            break;
        };
        if let Entry::Vacant(vacant) = scratch.val_map.entry(val) {
            vacant.insert(encode_pool(idx_u32));
            scratch.histogram.record(val);
            scratch.pool_histogram.record(val);
        }
    }

    build_f1(value_limit, scratch);
    build_f2(value_limit, scratch);
}

#[inline]
fn try_insert_f1(val: u64, left_val: u64, right_val: u64, op: Op, scratch: &mut FrontierScratch) {
    if let Entry::Vacant(vacant) = scratch.val_map.entry(val)
        && let Ok(idx_u32) = u32::try_from(scratch.f1.len())
    {
        vacant.insert(encode_f1(idx_u32));
        scratch.f1.push(F1Entry {
            val,
            left_val,
            right_val,
            op,
        });
        scratch.histogram.record(val);
    }
}

fn build_f1(value_limit: u64, scratch: &mut FrontierScratch) {
    let pool_len = scratch.sorted_pool.len();
    for i in 0..pool_len {
        let a_val = scratch.sorted_pool[i];
        let add_lim = value_limit - a_val;
        let mul_lim = value_limit / a_val;

        // Self operations (a + a, a * a, a / a).
        if a_val <= add_lim {
            try_insert_f1(a_val + a_val, a_val, a_val, Op::Add, scratch);
        }
        if a_val > 1 && a_val <= mul_lim {
            try_insert_f1(a_val * a_val, a_val, a_val, Op::Mul, scratch);
        }
        if a_val > 1 {
            try_insert_f1(1, a_val, a_val, Op::Div, scratch);
        }

        for j in (i + 1)..pool_len {
            let b_val = scratch.sorted_pool[j];
            // Sorted strictly ascending: b_val > a_val always holds.
            if b_val <= add_lim {
                try_insert_f1(a_val + b_val, a_val, b_val, Op::Add, scratch);
            }
            try_insert_f1(b_val - a_val, b_val, a_val, Op::Sub, scratch);
            if a_val > 1 && b_val <= mul_lim {
                try_insert_f1(a_val * b_val, a_val, b_val, Op::Mul, scratch);
            }
            if b_val.is_multiple_of(a_val) {
                try_insert_f1(b_val / a_val, b_val, a_val, Op::Div, scratch);
            }
        }
    }
}

#[inline]
fn try_insert_f2(
    val: u64,
    parent_f1_idx: u32,
    other_val: u64,
    op: Op,
    parent_is_left: bool,
    self_op: bool,
    scratch: &mut FrontierScratch,
) {
    if let Entry::Vacant(vacant) = scratch.val_map.entry(val)
        && let Ok(idx_u32) = u32::try_from(scratch.f2.len())
    {
        vacant.insert(encode_f2(idx_u32));
        scratch.f2.push(F2Entry {
            val,
            parent_f1_idx,
            other_val,
            op,
            parent_is_left,
            self_op,
        });
        scratch.histogram.record(val);
    }
}

fn build_f2(value_limit: u64, scratch: &mut FrontierScratch) {
    let f1_len = scratch.f1.len();
    let pool_len = scratch.sorted_pool.len();
    if f1_len == 0 || pool_len == 0 {
        return;
    }
    let max_pool_half = scratch.sorted_pool[pool_len - 1] >> 1;

    for f1_idx in 0..f1_len {
        let Ok(parent_idx_u32) = u32::try_from(f1_idx) else {
            break;
        };
        let x_val = scratch.f1[f1_idx].val;
        let add_lim = value_limit - x_val;
        let mul_lim = value_limit / x_val;
        let half_x = x_val >> 1;

        if x_val <= add_lim {
            try_insert_f2(
                x_val + x_val,
                parent_idx_u32,
                x_val,
                Op::Add,
                true,
                true,
                scratch,
            );
        }
        if x_val > 1 && x_val <= mul_lim {
            try_insert_f2(
                x_val * x_val,
                parent_idx_u32,
                x_val,
                Op::Mul,
                true,
                true,
                scratch,
            );
        }

        // Split pool around x_val so lower and upper scans avoid x vs p branch mispredictions.
        let split_lt = scratch.sorted_pool.partition_point(|&p| p < x_val);
        for pool_idx in 0..split_lt {
            let p_val = scratch.sorted_pool[pool_idx];
            if p_val <= add_lim {
                try_insert_f2(
                    x_val + p_val,
                    parent_idx_u32,
                    p_val,
                    Op::Add,
                    true,
                    false,
                    scratch,
                );
            }
            if p_val != 1 && p_val <= mul_lim {
                try_insert_f2(
                    x_val * p_val,
                    parent_idx_u32,
                    p_val,
                    Op::Mul,
                    true,
                    false,
                    scratch,
                );
            }
            try_insert_f2(
                x_val - p_val,
                parent_idx_u32,
                p_val,
                Op::Sub,
                true,
                false,
                scratch,
            );
            if p_val > 1 && p_val <= half_x && x_val.is_multiple_of(p_val) {
                try_insert_f2(
                    x_val / p_val,
                    parent_idx_u32,
                    p_val,
                    Op::Div,
                    true,
                    false,
                    scratch,
                );
            }
        }

        let start_gt = if split_lt < pool_len && scratch.sorted_pool[split_lt] == x_val {
            split_lt + 1
        } else {
            split_lt
        };
        let check_p_div_x = x_val > 1 && x_val <= max_pool_half;
        for pool_idx in start_gt..pool_len {
            let p_val = scratch.sorted_pool[pool_idx];
            if p_val <= add_lim {
                try_insert_f2(
                    x_val + p_val,
                    parent_idx_u32,
                    p_val,
                    Op::Add,
                    true,
                    false,
                    scratch,
                );
            }
            if p_val <= mul_lim {
                try_insert_f2(
                    x_val * p_val,
                    parent_idx_u32,
                    p_val,
                    Op::Mul,
                    true,
                    false,
                    scratch,
                );
            }
            try_insert_f2(
                p_val - x_val,
                parent_idx_u32,
                p_val,
                Op::Sub,
                false,
                false,
                scratch,
            );
            if check_p_div_x && x_val <= (p_val >> 1) && p_val.is_multiple_of(x_val) {
                try_insert_f2(
                    p_val / x_val,
                    parent_idx_u32,
                    p_val,
                    Op::Div,
                    false,
                    false,
                    scratch,
                );
            }
        }
    }
}

/// Returns all legal 1-step pre-image tuples `(u, op, u_is_left)` such that combining `u` and `known_x` yields `target`.
#[must_use]
pub fn b1_single(target: u64, known_x: u64, value_limit: u64) -> SmallVec<[(u64, Op, bool); 6]> {
    let mut out = SmallVec::new();
    if target == 0
        || known_x == 0
        || target > value_limit
        || known_x > value_limit
        || target == known_x
    {
        return out;
    }

    let add_lim = value_limit - target;
    let mul_lim = value_limit / target;

    // u + x == target
    if target > known_x {
        out.push((target - known_x, Op::Add, true));
    }
    // u - x == target
    if known_x <= add_lim {
        out.push((target + known_x, Op::Sub, true));
    }
    // x - u == target
    if known_x > target {
        out.push((known_x - target, Op::Sub, false));
    }
    // u * x == target (skip x == 1 self-loop)
    if known_x > 1 && target.is_multiple_of(known_x) {
        out.push((target / known_x, Op::Mul, true));
    }
    // u / x == target (skip x == 1 self-loop)
    if known_x > 1 && known_x <= mul_lim {
        out.push((target * known_x, Op::Div, true));
    }
    // x / u == target
    if known_x > target && known_x.is_multiple_of(target) {
        let cand_u = known_x / target;
        if cand_u > 1 && cand_u != target {
            out.push((cand_u, Op::Div, false));
        }
    }

    out
}

/// Collects distinct legal 1-step backward pre-images `u in B1(target, sorted_pool)` respecting `value_limit`.
pub fn collect_b1_into(target: u64, sorted_pool: &[u64], value_limit: u64, out: &mut Vec<u64>) {
    out.clear();
    if target == 0 || target > value_limit || sorted_pool.is_empty() {
        return;
    }

    let add_lim = value_limit - target;
    let mul_lim = value_limit / target;

    for &p_val in sorted_pool {
        if p_val == 0 || p_val > value_limit {
            continue;
        }
        if target > p_val {
            out.push(target - p_val);
        }
        if p_val <= add_lim {
            out.push(target + p_val);
        }
        if p_val > target {
            out.push(p_val - target);
        }
        if p_val > 1 && target.is_multiple_of(p_val) {
            out.push(target / p_val);
        }
        if p_val > 1 && p_val <= mul_lim {
            out.push(target * p_val);
        }
        if p_val >= target && p_val.is_multiple_of(target) {
            let cand_u = p_val / target;
            if cand_u > 1 || (cand_u == 1 && target == 1) {
                out.push(cand_u);
            }
        }
    }

    out.sort_unstable();
    out.dedup();
}
