//! Deterministic `SplitMix64` and Zobrist structural hashing for Value-DAGs.

use crate::types::Op;

/// Finalizes a 64-bit integer with the `SplitMix64` bijection.
#[inline]
#[must_use]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Computes an order-independent hash token for an intermediate value.
#[inline]
#[must_use]
pub const fn value_token(val: u64) -> u64 {
    splitmix64(val ^ 0x517C_C1B7_2722_0A95)
}

/// Computes a structural hash token for a canonicalized arithmetic operation edge.
#[inline]
#[must_use]
pub const fn edge_token(op: Op, left_val: u64, right_val: u64) -> u64 {
    let (a, b) = if op.is_commutative() && left_val > right_val {
        (right_val, left_val)
    } else {
        (left_val, right_val)
    };
    let h1 = splitmix64(a ^ ((op as u64) << 60));
    let h2 = splitmix64(b ^ 0xD6E8_FEB8_6659_FD93);
    splitmix64(h1 ^ h2.rotate_left(23))
}
