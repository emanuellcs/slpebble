//! Deterministic 64-bit Miller-Rabin primality, Brent Pollard-Rho factorization, and exact integer roots.

use smallvec::SmallVec;

use crate::mont::Mont64;

/// Odd primes from 3 up to 97 for instant smooth-factor stripping.
const SMALL_ODD_PRIMES: [u64; 24] = [
    3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
];

/// Proven deterministic Miller-Rabin witness bases for all `n < 2^64` (Sinclair, 2011).
const MR7_BASES: [u64; 7] = [2, 325, 9_375, 28_178, 450_775, 9_780_504, 1_795_265_022];

/// Binary GCD for unsigned 64-bit integers.
#[inline]
#[must_use]
pub const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            core::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            return a << shift;
        }
    }
}

/// Exact integer floor square root `floor(sqrt(n))` for `u64`.
#[inline]
#[must_use]
pub const fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros()).div_ceil(2));
    loop {
        let next = u64::midpoint(x, n / x);
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// Exact integer floor square root `floor(sqrt(n))` for `u128`.
#[inline]
#[must_use]
pub const fn isqrt_u128(n: u128) -> u64 {
    if n < 2 {
        return n as u64;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros()).div_ceil(2));
    loop {
        let next = u128::midpoint(x, n / x);
        if next >= x {
            return x as u64;
        }
        x = next;
    }
}

/// Exact integer floor cube root `floor(cbrt(n))` for `u64`.
#[inline]
#[must_use]
pub const fn icbrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let bits = (64 - n.leading_zeros()).div_ceil(3);
    let mut x = 1u64 << bits;
    loop {
        let x2 = (x as u128) * (x as u128);
        let q = (n as u128) / x2;
        let next = ((2 * (x as u128) + q) / 3) as u64;
        if next >= x {
            // Adjust down once if initial overestimate converged slightly above exact floor.
            let mut r = x;
            while (r as u128) * (r as u128) * (r as u128) > (n as u128) {
                r -= 1;
            }
            return r;
        }
        x = next;
    }
}

/// Exact deterministic primality test for all 64-bit unsigned integers.
#[must_use]
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 {
        return true;
    }
    if (n & 1) == 0 {
        return false;
    }
    for p in SMALL_ODD_PRIMES {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    if n < 101 * 101 {
        return true;
    }

    let mont = Mont64::new(n);
    let odd_part = (n - 1) >> (n - 1).trailing_zeros();
    let tz = (n - 1).trailing_zeros();
    let neg_one = mont.to_mont(n - 1);

    for &base in &MR7_BASES {
        let witness = base % n;
        if witness == 0 {
            continue;
        }
        let mut cur = mont.pow_mont(mont.to_mont(witness), odd_part);
        if cur == mont.one || cur == neg_one {
            continue;
        }
        let mut witness_composite = true;
        for _ in 1..tz {
            cur = mont.mul(cur, cur);
            if cur == neg_one {
                witness_composite = false;
                break;
            }
        }
        if witness_composite {
            return false;
        }
    }
    true
}

/// Monomorphic fast Brent Pollard-Rho with batched GCD and lazy Montgomery arithmetic for `n < 2^62`.
fn brent_split_lazy(n: u64) -> u64 {
    let mont = Mont64::new(n);
    let n2 = n.wrapping_mul(2);
    let mut seed = 1u64;

    loop {
        let add_c = mont.to_mont((seed % (n - 1)).max(1));
        let mut cur_y = mont.to_mont(
            ((seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(17))
                % (n - 2))
                .max(2),
        );
        let mut range_r = 1usize;
        let mut prod_q = mont.one;
        let mut hare_x = cur_y;
        let mut saved_y = cur_y;
        let mut gcd_val = 1u64;

        let step_fn = |val: u64| {
            let sq = mont.redc_lazy((val as u128) * (val as u128));
            let sum = sq + add_c;
            if sum >= n2 { sum - n2 } else { sum }
        };

        while gcd_val == 1 {
            hare_x = cur_y;
            for _ in 0..range_r {
                cur_y = step_fn(cur_y);
            }
            let mut offset = 0usize;
            while offset < range_r && gcd_val == 1 {
                saved_y = cur_y;
                let batch = (range_r - offset).min(128);
                for _ in 0..batch {
                    cur_y = step_fn(cur_y);
                    let diff = hare_x.abs_diff(cur_y);
                    prod_q = mont.redc_lazy((prod_q as u128) * (diff as u128));
                }
                gcd_val = gcd_u64(prod_q, n);
                offset += batch;
            }
            range_r <<= 1;
        }

        if gcd_val == n {
            loop {
                saved_y = step_fn(saved_y);
                gcd_val = gcd_u64(hare_x.abs_diff(saved_y), n);
                if gcd_val > 1 {
                    break;
                }
            }
        }

        if gcd_val > 1 && gcd_val < n {
            return gcd_val;
        }
        seed += 1;
    }
}

/// Exact-reduction Brent Pollard-Rho with batched GCD for large odd composites `n >= 2^62`.
fn brent_split_full(n: u64) -> u64 {
    let mont = Mont64::new(n);
    let mut seed = 1u64;

    loop {
        let add_c = mont.to_mont((seed % (n - 1)).max(1));
        let mut cur_y = mont.to_mont(
            ((seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(17))
                % (n - 2))
                .max(2),
        );
        let mut range_r = 1usize;
        let mut prod_q = mont.one;
        let mut hare_x = cur_y;
        let mut saved_y = cur_y;
        let mut gcd_val = 1u64;

        let step_fn = |val: u64| mont.add(mont.mul(val, val), add_c);

        while gcd_val == 1 {
            hare_x = cur_y;
            for _ in 0..range_r {
                cur_y = step_fn(cur_y);
            }
            let mut offset = 0usize;
            while offset < range_r && gcd_val == 1 {
                saved_y = cur_y;
                let batch = (range_r - offset).min(128);
                for _ in 0..batch {
                    cur_y = step_fn(cur_y);
                    let diff = hare_x.abs_diff(cur_y);
                    if diff == 0 {
                        gcd_val = n;
                        break;
                    }
                    prod_q = mont.mul(prod_q, diff);
                }
                if gcd_val == n {
                    break;
                }
                gcd_val = gcd_u64(prod_q, n);
                offset += batch;
            }
            range_r <<= 1;
        }

        if gcd_val == n {
            loop {
                saved_y = step_fn(saved_y);
                gcd_val = gcd_u64(hare_x.abs_diff(saved_y), n);
                if gcd_val > 1 {
                    break;
                }
            }
        }

        if gcd_val > 1 && gcd_val < n {
            return gcd_val;
        }
        seed += 1;
    }
}

fn split_odd_composite_into(n: u64, primes: &mut Vec<u64>) {
    if n <= 1 {
        return;
    }
    if is_prime_u64(n) {
        primes.push(n);
        return;
    }
    let root = isqrt_u64(n);
    if (root as u128) * (root as u128) == (n as u128) {
        split_odd_composite_into(root, primes);
        split_odd_composite_into(root, primes);
        return;
    }
    let d = if n < (1u64 << 62) {
        brent_split_lazy(n)
    } else {
        brent_split_full(n)
    };
    split_odd_composite_into(d, primes);
    split_odd_composite_into(n / d, primes);
}

/// Completely factors `n >= 1` into sorted `(prime, exponent)` pairs using a caller-owned scratch buffer.
pub fn factor_into(mut n: u64, out: &mut Vec<(u64, u8)>, scratch: &mut Vec<u64>) {
    out.clear();
    scratch.clear();
    if n <= 1 {
        return;
    }

    let twos = n.trailing_zeros();
    if twos > 0 {
        out.push((2, twos as u8));
        n >>= twos;
    }

    for p in SMALL_ODD_PRIMES {
        if n == 1 || (p as u128) * (p as u128) > (n as u128) {
            break;
        }
        if n.is_multiple_of(p) {
            let mut exp = 0u8;
            while n.is_multiple_of(p) {
                n /= p;
                exp += 1;
            }
            out.push((p, exp));
        }
    }

    if n > 1 {
        split_odd_composite_into(n, scratch);
        scratch.sort_unstable();
        let mut i = 0;
        while i < scratch.len() {
            let p = scratch[i];
            let mut j = i + 1;
            while j < scratch.len() && scratch[j] == p {
                j += 1;
            }
            out.push((p, (j - i) as u8));
            i = j;
        }
    }
}

/// Convenience factorization returning inline `SmallVec<[(u64, u8); 16]>`.
#[must_use]
pub fn factor_u64(n: u64) -> SmallVec<[(u64, u8); 16]> {
    let mut out = Vec::with_capacity(16);
    let mut scratch = Vec::with_capacity(16);
    factor_into(n, &mut out, &mut scratch);
    SmallVec::from_vec(out)
}
