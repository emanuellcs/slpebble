//! Continued-fraction convergent generator for rational target ratio probes.

use smallvec::SmallVec;

/// Generates simple continued-fraction convergents `(p_k, q_k)` of `num / den` with `1 <= q_k <= max_q`.
///
/// The first returned convergent corresponds to the integer floor `floor(num / den) / 1`
/// (with `p_k >= 1` when `num >= den`, or `0 / 1` if `num < den` skipped when `p_k == 0`).
#[must_use]
pub fn convergents(mut num: u64, mut den: u64, max_q: u64) -> SmallVec<[(u64, u64); 32]> {
    let mut out = SmallVec::new();
    if den == 0 || max_q == 0 {
        return out;
    }

    let mut p_prev: u128 = 0;
    let mut p_curr: u128 = 1;
    let mut q_prev: u128 = 1;
    let mut q_curr: u128 = 0;

    while den != 0 {
        let a = u128::from(num / den);
        let p_next = a.saturating_mul(p_curr).saturating_add(p_prev);
        let q_next = a.saturating_mul(q_curr).saturating_add(q_prev);
        if q_next > u128::from(max_q) || p_next > u128::from(u64::MAX) {
            break;
        }
        if p_next > 0 && q_next > 0 {
            out.push((p_next as u64, q_next as u64));
        }
        p_prev = p_curr;
        p_curr = p_next;
        q_prev = q_curr;
        q_curr = q_next;

        let rem = num % den;
        num = den;
        den = rem;
    }

    out
}
