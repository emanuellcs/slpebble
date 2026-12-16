//! Overflow-free 128-bit checked arithmetic enforcing Elf Calculator rules.

use crate::types::Op;

/// Applies `op` to positive operands `a` and `b` under ceiling `value_limit`.
///
/// Enforces:
/// - both inputs are strictly positive and at most `value_limit`,
/// - addition does not overflow and stays at most `value_limit`,
/// - subtraction satisfies `a > b` (strictly positive result),
/// - multiplication uses `u128` to prevent 64-bit overflow and stays at most `value_limit`,
/// - division satisfies `b > 0` and `a % b == 0` with quotient in `1..=value_limit`.
#[inline]
#[must_use]
pub const fn checked_apply(op: Op, a: u64, b: u64, value_limit: u64) -> Option<u64> {
    if a == 0 || b == 0 || a > value_limit || b > value_limit {
        return None;
    }
    match op {
        Op::Add => match a.checked_add(b) {
            Some(sum) if sum <= value_limit => Some(sum),
            _ => None,
        },
        Op::Sub => {
            if a > b {
                let diff = a - b;
                if diff <= value_limit {
                    Some(diff)
                } else {
                    None
                }
            } else {
                None
            }
        }
        Op::Mul => {
            let prod = (a as u128) * (b as u128);
            if prod >= 1 && prod <= value_limit as u128 {
                Some(prod as u64)
            } else {
                None
            }
        }
        Op::Div => {
            if a.is_multiple_of(b) {
                let q = a / b;
                if q >= 1 && q <= value_limit {
                    Some(q)
                } else {
                    None
                }
            } else {
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MAX_VALUE_LIMIT;

    #[test]
    fn boundary_arithmetic() {
        let lim = MAX_VALUE_LIMIT;
        assert_eq!(checked_apply(Op::Add, lim - 1, 1, lim), Some(lim));
        assert_eq!(checked_apply(Op::Add, lim, 1, lim), None);

        assert_eq!(checked_apply(Op::Sub, 5, 4, lim), Some(1));
        assert_eq!(checked_apply(Op::Sub, 5, 5, lim), None);
        assert_eq!(checked_apply(Op::Sub, 4, 5, lim), None);

        assert_eq!(
            checked_apply(Op::Mul, 1_000_000_000, 1_000_000_000, lim),
            Some(lim)
        );
        assert_eq!(
            checked_apply(Op::Mul, 1_000_000_001, 1_000_000_000, lim),
            None
        );
        assert_eq!(checked_apply(Op::Mul, lim, 2, lim), None);
        assert_eq!(checked_apply(Op::Mul, u64::MAX, 2, lim), None);

        assert_eq!(checked_apply(Op::Div, 42, 42, lim), Some(1));
        assert_eq!(checked_apply(Op::Div, 42, 7, lim), Some(6));
        assert_eq!(checked_apply(Op::Div, 7, 3, lim), None);
        assert_eq!(checked_apply(Op::Div, 3, 7, lim), None);
        assert_eq!(checked_apply(Op::Div, 10, 0, lim), None);
    }
}
