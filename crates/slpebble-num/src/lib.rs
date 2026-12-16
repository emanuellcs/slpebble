//! 64-bit Montgomery arithmetic, Miller-Rabin, Pollard-Rho, coprime basis, and exact LLL.

pub mod cf;
pub mod coprime;
pub mod divisors;
pub mod factor;
pub mod lll;
pub mod mont;

pub use cf::convergents;
pub use coprime::{CoprimeDecomposition, coprime_basis};
pub use divisors::enumerate_divisors_into;
pub use factor::{
    factor_into, factor_u64, gcd_u64, icbrt_u64, is_prime_u64, isqrt_u64, isqrt_u128,
};
pub use lll::{
    LatentBaseMatch, LinearRelation, find_linear_relations, find_simultaneous_diophantine_base,
    lll_bigint, lll_reduce_exact,
};
pub use mont::Mont64;

/// Touch core layer marker for workspace linkage.
#[must_use]
pub const fn core_layer() -> u8 {
    let _ = slpebble_core::MAX_REGS;
    0
}
