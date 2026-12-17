//! Branchless 60-bit Granlund-Montgomery reciprocal division for `1 <= u <= 2^60` and `t < 2^60`.

/// Largest divisor supported by branchless 60-bit reciprocal multiplication (`2^60`).
pub const MAX_DIVISOR_60: u64 = 1u64 << 60;

/// Precomputed invariant multiplier and post-shift for branchless Euclidean division by `divisor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reciprocal60 {
    /// Positive divisor in `1..=2^60`.
    pub divisor: u64,
    /// Precomputed 64-bit unsigned multiplier `ceil(2^(64 + shift) / divisor)`.
    pub magic: u64,
    /// Post-shift count in `0..=59`.
    pub shift: u8,
}

impl Reciprocal60 {
    /// Computes branchless reciprocal parameters for `u in 1..=2^60`, returning `None` otherwise.
    #[inline]
    #[must_use]
    pub const fn new(u: u64) -> Option<Self> {
        if u == 0 || u > MAX_DIVISOR_60 {
            return None;
        }
        if u == 1 {
            return Some(Self {
                divisor: 1,
                magic: 0,
                shift: 0,
            });
        }
        let ell = 64 - (u - 1).leading_zeros();
        let shift = (ell - 1) as u8;
        let power = 1u128 << (64 + shift);
        let u128_u = u as u128;
        let magic = power.div_ceil(u128_u) as u64;
        Some(Self {
            divisor: u,
            magic,
            shift,
        })
    }

    /// Computes `floor(t / self.divisor)` branchlessly for every `t <= MAX_DIVISOR_60`.
    #[inline]
    #[must_use]
    pub const fn div(self, t: u64) -> u64 {
        if self.divisor == 1 {
            return t;
        }
        let hi = (((t as u128) * (self.magic as u128)) >> 64) as u64;
        hi >> self.shift
    }

    /// Computes `(floor(t / u), t % u)` for `t <= MAX_DIVISOR_60`.
    #[inline]
    #[must_use]
    pub const fn div_rem(self, t: u64) -> (u64, u64) {
        let q = self.div(t);
        (q, t - q * self.divisor)
    }
}
