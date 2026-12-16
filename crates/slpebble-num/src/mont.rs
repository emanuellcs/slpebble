//! 64-bit Montgomery modular arithmetic for arbitrary odd moduli `n < 2^64`.

/// Precomputed Montgomery arithmetic context for an odd modulus `n >= 3`.
#[derive(Clone, Copy, Debug)]
pub struct Mont64 {
    /// Odd modulus `n >= 3`.
    pub n: u64,
    /// `-n^(-1) mod 2^64`.
    n_inv: u64,
    /// `2^64 mod n` (Montgomery representation of `1`).
    pub one: u64,
    /// `2^128 mod n` (used to convert standard integers into Montgomery form).
    r2: u64,
}

impl Mont64 {
    /// Constructs a Montgomery context for an odd modulus `n >= 3`.
    ///
    /// # Panics
    ///
    /// Debug-asserts that `n >= 3` and `n` is odd.
    #[inline]
    #[must_use]
    pub const fn new(n: u64) -> Self {
        debug_assert!(n >= 3 && (n & 1) == 1);
        // Newton iteration converges quadratically mod 2^64 (6 steps suffice for 64 bits).
        let mut inv = 1u64;
        let mut i = 0;
        while i < 6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(n.wrapping_mul(inv)));
            i += 1;
        }
        let n_inv = inv.wrapping_neg();
        let n128 = n as u128;
        let r1 = (((1u128 << 64) % n128) as u64) as u128;
        let r2 = ((r1 * r1) % n128) as u64;
        Self {
            n,
            n_inv,
            one: r1 as u64,
            r2,
        }
    }

    /// Overflow-free Montgomery reduction `REDC(t) = t * 2^(-64) mod n` for `t < n^2`.
    #[inline]
    #[must_use]
    pub const fn redc(self, t: u128) -> u64 {
        let m = (t as u64).wrapping_mul(self.n_inv);
        let (sum, overflow) = t.overflowing_add((m as u128) * (self.n as u128));
        let hi = (sum >> 64) as u64;
        if overflow {
            hi.wrapping_sub(self.n)
        } else if hi >= self.n {
            hi - self.n
        } else {
            hi
        }
    }

    /// Lazy Montgomery reduction returning a residue in `[0, 2*n)` when `n < 2^62` and `t < 4*n^2`.
    #[inline]
    #[must_use]
    pub const fn redc_lazy(self, t: u128) -> u64 {
        debug_assert!(self.n < (1u64 << 62));
        let m = (t as u64).wrapping_mul(self.n_inv);
        ((t + (m as u128) * (self.n as u128)) >> 64) as u64
    }

    /// Converts `x` into Montgomery form `(x mod n) * 2^64 mod n`.
    #[inline]
    #[must_use]
    pub const fn to_mont(self, x: u64) -> u64 {
        let xm = if x >= self.n { x % self.n } else { x };
        self.redc((xm as u128) * (self.r2 as u128))
    }

    /// Converts a Montgomery residue back to standard `[0, n)`.
    #[inline]
    #[must_use]
    pub const fn from_mont(self, a: u64) -> u64 {
        self.redc(a as u128)
    }

    /// Montgomery modular addition `(a + b) mod n` for `a, b < n`.
    #[inline]
    #[must_use]
    pub const fn add(self, a: u64, b: u64) -> u64 {
        let (sum, overflow) = a.overflowing_add(b);
        if overflow {
            sum.wrapping_sub(self.n)
        } else if sum >= self.n {
            sum - self.n
        } else {
            sum
        }
    }

    /// Montgomery modular multiplication `a * b * 2^(-64) mod n`.
    #[inline]
    #[must_use]
    pub const fn mul(self, a: u64, b: u64) -> u64 {
        self.redc((a as u128) * (b as u128))
    }

    /// Montgomery modular exponentiation `base_mont^exp mod n`.
    #[inline]
    #[must_use]
    pub const fn pow_mont(self, mut base_mont: u64, mut exp: u64) -> u64 {
        let mut acc = self.one;
        while exp > 0 {
            if (exp & 1) == 1 {
                acc = self.mul(acc, base_mont);
            }
            exp >>= 1;
            if exp > 0 {
                base_mont = self.mul(base_mont, base_mont);
            }
        }
        acc
    }
}
