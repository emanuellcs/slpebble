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
    if n == 0 || min_d > max_d || max_d == 0 || max_count == 0 {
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

    let root = isqrt_u64(n);
    let cap_buf = max_count.saturating_mul(4).max(256);

    out.push(1);
    for &(p, exp) in factors {
        if p <= 1 {
            continue;
        }
        let cur_len = out.len();
        let mut p_pow = 1u64;
        for _ in 1..=exp {
            let Some(next_p) = p_pow.checked_mul(p) else {
                break;
            };
            p_pow = next_p;
            if p_pow > max_d {
                break;
            }
            for i in 0..cur_len {
                if let Some(prod) = out[i].checked_mul(p_pow)
                    && prod <= max_d
                {
                    out.push(prod);
                }
            }
        }
        // Trim per prime factor to prevent exponential blowup on square-free inputs while
        // preserving both balanced near-sqrt(n) divisors and small building blocks.
        if capped && out.len() > cap_buf {
            let small_keep = (cap_buf / 4).clamp(1, 64);
            out.sort_unstable();
            out.dedup();
            if out.len() > cap_buf {
                let (small, rest) = out.split_at_mut(small_keep);
                let _ = small;
                rest.sort_unstable_by_key(|&d| d.abs_diff(root));
                out.truncate(cap_buf);
            }
        }
    }

    out.retain(|&d| d >= min_d && d <= max_d);
    out.sort_unstable();
    out.dedup();
    if out.len() > max_count {
        out.sort_unstable_by_key(|&d| d.abs_diff(root));
        out.truncate(max_count);
        out.sort_unstable();
    }
}
