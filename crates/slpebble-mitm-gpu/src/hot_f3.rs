//! Scale-stratified `F3^{hot}(P)` multiplier selector for bounded affine cofactor scanning.

use hashbrown::HashSet;
use slpebble_core::{Op, checked_apply};
use slpebble_mitm_cpu::{F1Entry, F2Entry, PathStep, U64BuildHasher};

use crate::reciprocal::MAX_DIVISOR_60;

/// Selected multiplier candidate in `F0 U F1 U F2 U F3^{hot}` together with its provenance steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotEntry {
    /// Positive multiplier value inside `2..=min(value_limit, 2^60)`.
    pub val: u64,
    /// Minimal sequence of `0..=3` operations constructing `val` from the pool.
    pub steps: Vec<PathStep>,
}

fn push_f1_step(entry: &F1Entry, steps: &mut Vec<PathStep>) {
    steps.push(PathStep {
        op: entry.op,
        left: entry.left_val,
        right: entry.right_val,
        out: entry.val,
    });
}

fn reconstruct_f2_steps(f1: &[F1Entry], entry: &F2Entry) -> Vec<PathStep> {
    let parent = &f1[entry.parent_f1_idx as usize];
    let mut steps = Vec::with_capacity(3);
    push_f1_step(parent, &mut steps);
    let (left, right) = if entry.self_op {
        (parent.val, parent.val)
    } else if entry.parent_is_left {
        (parent.val, entry.other_val)
    } else {
        (entry.other_val, parent.val)
    };
    steps.push(PathStep {
        op: entry.op,
        left,
        right,
        out: entry.val,
    });
    steps
}

fn push_bucket_entry(
    buckets: &mut [Vec<HotEntry>; 64],
    seen: &mut HashSet<u64, U64BuildHasher>,
    max_u: u64,
    per_bucket_cap: usize,
    val: u64,
    build_steps: impl FnOnce() -> Vec<PathStep>,
) -> bool {
    if val < 2 || val > max_u {
        return false;
    }
    let b = (64 - val.leading_zeros()).min(63) as usize;
    if buckets[b].len() >= per_bucket_cap || !seen.insert(val) {
        return false;
    }
    buckets[b].push(HotEntry {
        val,
        steps: build_steps(),
    });
    true
}

fn drain_round_robin(
    buckets: &mut [Vec<HotEntry>; 64],
    out: &mut Vec<HotEntry>,
    target_len: usize,
) {
    let mut indices = [0usize; 64];
    let mut advanced = true;
    while out.len() < target_len && advanced {
        advanced = false;
        for (b_idx, bucket) in buckets.iter().enumerate() {
            let pos = indices[b_idx];
            if pos < bucket.len() {
                out.push(bucket[pos].clone());
                indices[b_idx] = pos + 1;
                advanced = true;
                if out.len() >= target_len {
                    break;
                }
            }
        }
    }
    for (b_idx, bucket) in buckets.iter_mut().enumerate() {
        let consumed = indices[b_idx];
        if consumed > 0 {
            bucket.drain(..consumed);
        }
    }
}

/// Deterministically selects up to `cap` scale-stratified positive multiplier candidates in
/// `2..=min(value_limit, 2^60)` with full provenance steps, reserving half the budget for
/// depth-3 `F2 op pool` (including reversed `p - f2` and `p / f2`) candidates.
#[must_use]
pub fn select_hot_f3_entries(
    pool: &[u64],
    f1: &[F1Entry],
    f2: &[F2Entry],
    value_limit: u64,
    cap: usize,
) -> Vec<HotEntry> {
    if cap == 0 || value_limit < 2 {
        return Vec::new();
    }
    let max_u = value_limit.min(MAX_DIVISOR_60);
    let mut seen: HashSet<u64, U64BuildHasher> = HashSet::with_capacity_and_hasher(
        cap.saturating_mul(4).max(256),
        U64BuildHasher::default(),
    );
    let mut buckets_base: [Vec<HotEntry>; 64] = core::array::from_fn(|_| Vec::new());
    let mut buckets_f3: [Vec<HotEntry>; 64] = core::array::from_fn(|_| Vec::new());
    let per_bucket_cap = 8usize;

    for &v in pool {
        push_bucket_entry(
            &mut buckets_base,
            &mut seen,
            max_u,
            per_bucket_cap,
            v,
            Vec::new,
        );
    }

    let f1_stride = (f1.len() / 4_096).max(1);
    for e in f1.iter().step_by(f1_stride) {
        push_bucket_entry(
            &mut buckets_base,
            &mut seen,
            max_u,
            per_bucket_cap,
            e.val,
            || {
                vec![PathStep {
                    op: e.op,
                    left: e.left_val,
                    right: e.right_val,
                    out: e.val,
                }]
            },
        );
    }

    let mut f2_seed_buckets: [Vec<usize>; 64] = core::array::from_fn(|_| Vec::new());
    let f2_stride = (f2.len() / 16_384).max(1);
    for (idx, e) in f2.iter().enumerate().step_by(f2_stride) {
        if e.val >= 2 && e.val <= max_u {
            let b = (64 - e.val.leading_zeros()).min(63) as usize;
            if f2_seed_buckets[b].len() < 4 {
                f2_seed_buckets[b].push(idx);
            }
            push_bucket_entry(
                &mut buckets_base,
                &mut seen,
                max_u,
                per_bucket_cap,
                e.val,
                || reconstruct_f2_steps(f1, e),
            );
        }
    }

    // Build stratified pool anchors: 8 evenly spaced across pool + top 2 largest values.
    let mut pool_seeds: Vec<u64> = Vec::with_capacity(10);
    if !pool.is_empty() {
        let pool_stride = (pool.len() / 8).max(1);
        for &p in pool.iter().step_by(pool_stride).take(8) {
            if p >= 1 && p <= value_limit && !pool_seeds.contains(&p) {
                pool_seeds.push(p);
            }
        }
        let mut sorted_pool = pool.to_vec();
        sorted_pool.sort_unstable();
        for &largest in sorted_pool.iter().rev().take(2) {
            if largest >= 1 && largest <= value_limit && !pool_seeds.contains(&largest) {
                pool_seeds.push(largest);
            }
        }
    }

    // Reserve explicit F3 budget across all bit-scales using both (f2 op p) and reversed (p op f2).
    let mut f3_seeds = Vec::new();
    for round in 0..4 {
        for bucket in &f2_seed_buckets {
            if let Some(&f2_idx) = bucket.get(round) {
                f3_seeds.push(f2_idx);
            }
        }
    }

    let mut f3_added = 0usize;
    let f3_target_total = cap.saturating_mul(2).max(64);
    for f2_idx in f3_seeds {
        if f3_added >= f3_target_total {
            break;
        }
        let e = &f2[f2_idx];
        let mut base_steps: Option<Vec<PathStep>> = None;
        for &p in &pool_seeds {
            for op in [Op::Add, Op::Sub, Op::Mul, Op::Div] {
                let mut try_pair = |left: u64, right: u64| {
                    if let Some(v3) = checked_apply(op, left, right, value_limit)
                        && v3 >= 2
                        && v3 <= max_u
                    {
                        let added = push_bucket_entry(
                            &mut buckets_f3,
                            &mut seen,
                            max_u,
                            per_bucket_cap,
                            v3,
                            || {
                                let mut s = base_steps
                                    .get_or_insert_with(|| reconstruct_f2_steps(f1, e))
                                    .clone();
                                s.push(PathStep {
                                    op,
                                    left,
                                    right,
                                    out: v3,
                                });
                                s
                            },
                        );
                        if added {
                            f3_added += 1;
                        }
                    }
                };
                try_pair(e.val, p);
                if !op.is_commutative() && p != e.val {
                    try_pair(p, e.val);
                }
            }
        }
    }

    let mut out = Vec::with_capacity(cap);
    let f3_quota = cap / 2;
    drain_round_robin(&mut buckets_f3, &mut out, f3_quota);
    drain_round_robin(&mut buckets_base, &mut out, cap);
    if out.len() < cap {
        drain_round_robin(&mut buckets_f3, &mut out, cap);
    }
    out
}

/// Deterministically selects up to `cap` scale-stratified positive multiplier values in
/// `2..=min(value_limit, 2^60)` drawn from `pool`, `F1`, `F2`, and stratified depth-3 `F2 op pool` values.
#[must_use]
pub fn select_hot_f3(
    pool: &[u64],
    f1: &[F1Entry],
    f2: &[F2Entry],
    value_limit: u64,
    cap: usize,
) -> Vec<u64> {
    select_hot_f3_entries(pool, f1, f2, value_limit, cap)
        .into_iter()
        .map(|entry| entry.val)
        .collect()
}
