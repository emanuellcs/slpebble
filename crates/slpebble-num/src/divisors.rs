//! Divisor-lattice enumeration with range pruning and balanced-divisor prioritization.

use crate::factor::isqrt_u64;

/// Enumerates divisors of `n` (whose prime factors are `factors`) inside `[min_d, max_d]` into `out`.
///
/// When total divisors exceed `max_count`, truncates while keeping balanced divisors near `sqrt(n)` first.
pub fn enumerate_divisors_into(
    n: u64,
    factors: &[(u64, u8)],
    min_d: u64,
    max_d: u64,
    max_count: usize,
    out: &mut Vec<u64>,
) {
    out.clear();
    if n == 0 || min_d > max_d || max_d == 0 {
        return;
    }

    let mut total_est: usize = 1;
    let mut capped = false;
    for &(_, exp) in factors {
        total_est = total_est.saturating_mul(usize::from(exp) + 1);
        if total_est > max_count {
            capped = true;
            break;
        }
    }

    out.push(1);
    for &(p, exp) in factors {
        let cur_len = out.len();
        let mut p_pow = 1u64;
        for _ in 1..=exp {
            p_pow = p_pow.saturating_mul(p);
            for i in 0..cur_len {
                if let Some(prod) = out[i].checked_mul(p_pow)
                    && prod <= max_d
                {
                    out.push(prod);
                }
            }
            if capped && out.len() >= max_count.saturating_mul(4) {
                break;
            }
        }
    }

    out.retain(|&d| d >= min_d && d <= max_d);
    if capped && out.len() > max_count {
        let root = isqrt_u64(n);
        out.sort_unstable_by_key(|&d| d.abs_diff(root));
        out.truncate(max_count);
    }
    out.sort_unstable();
    out.dedup();
}
