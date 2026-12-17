//! Scale-stratified `F3^{hot}(P)` multiplier selector for bounded affine cofactor scanning.

use hashbrown::HashSet;
use slpebble_core::{Op, checked_apply};
use slpebble_mitm_cpu::{F1Entry, F2Entry, U64BuildHasher};

use crate::reciprocal::MAX_DIVISOR_60;

/// Deterministically selects up to `cap` scale-stratified positive multiplier candidates in
/// `2..=min(value_limit, 2^60)` drawn from `pool`, `F1`, `F2`, and sampled `F2 op pool` depth-3 values.
#[must_use]
pub fn select_hot_f3(
    pool: &[u64],
    f1: &[F1Entry],
    f2: &[F2Entry],
    value_limit: u64,
    cap: usize,
) -> Vec<u64> {
    if cap == 0 || value_limit < 2 {
        return Vec::new();
    }
    let max_u = value_limit.min(MAX_DIVISOR_60);
    let mut seen: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(cap * 2, U64BuildHasher::default());
    let mut buckets: [Vec<u64>; 64] = std::array::from_fn(|_| Vec::new());

    let mut push_bucket = |val: u64| {
        if val >= 2 && val <= max_u && seen.insert(val) {
            let b = (64 - val.leading_zeros()).min(63) as usize;
            buckets[b].push(val);
        }
    };

    for &v in pool {
        push_bucket(v);
    }
    for e in f1.iter().take(2_048) {
        push_bucket(e.val);
    }
    for e in f2.iter().take(8_192) {
        push_bucket(e.val);
    }

    // Add stratified depth-3 `F2 op pool` candidates across the top F2 anchors and pool items.
    let f3_budget = cap.saturating_mul(2);
    let mut added_f3 = 0usize;
    let pool_stride = (pool.len() / 8).max(1);
    for e in f2.iter().take(512) {
        if added_f3 >= f3_budget {
            break;
        }
        for &p in pool.iter().step_by(pool_stride).take(8) {
            for op in [Op::Add, Op::Sub, Op::Mul, Op::Div] {
                if let Some(v3) = checked_apply(op, e.val, p, value_limit)
                    && v3 >= 2
                    && v3 <= max_u
                {
                    let b = (64 - v3.leading_zeros()).min(63) as usize;
                    if buckets[b].len() < 16 && seen.insert(v3) {
                        buckets[b].push(v3);
                        added_f3 += 1;
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(cap);
    let mut round = 0usize;
    while out.len() < cap {
        let mut progressed = false;
        for bucket in &buckets {
            if let Some(&v) = bucket.get(round) {
                out.push(v);
                progressed = true;
                if out.len() >= cap {
                    break;
                }
            }
        }
        if !progressed {
            break;
        }
        round += 1;
    }
    out
}
