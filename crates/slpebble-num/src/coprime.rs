//! Bernstein / Bach-Driscoll-Shallit coarsest pairwise-coprime basis algorithm.

use crate::factor::gcd_u64;

/// Pairwise-coprime basis decomposition of an integer collection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoprimeDecomposition {
    /// Sorted pairwise-coprime generating elements (`b_j > 1`).
    pub basis: Vec<u64>,
    /// Exponent vectors (`exponents[i][j]` is the power of `basis[j]` dividing `inputs[i]`).
    pub exponents: Vec<Vec<u32>>,
}

/// Computes the coarsest pairwise-coprime basis over `values` and expresses each input in exponent space.
#[must_use]
pub fn coprime_basis(values: &[u64]) -> CoprimeDecomposition {
    let mut basis: Vec<u64> = Vec::new();
    let mut pending: Vec<u64> = Vec::new();

    for &v in values {
        if v <= 1 {
            continue;
        }
        pending.push(v);
        while let Some(mut x) = pending.pop() {
            if x <= 1 {
                continue;
            }
            let mut split_occurred = false;
            let mut i = 0usize;
            while i < basis.len() {
                let b = basis[i];
                let g = gcd_u64(x, b);
                if g == 1 {
                    i += 1;
                    continue;
                }
                if g == b {
                    while x.is_multiple_of(b) {
                        x /= b;
                    }
                    if x == 1 {
                        break;
                    }
                    // Re-test the same `basis[i]` since remaining `x` may still share a proper factor of `b`.
                    continue;
                }
                // `1 < g < b`: refine `b` into `(g, b / g)` and push `x` back for full coprime split.
                basis.swap_remove(i);
                pending.push(b / g);
                pending.push(g);
                pending.push(x);
                split_occurred = true;
                break;
            }
            if !split_occurred && x > 1 {
                basis.push(x);
            }
        }
    }

    basis.sort_unstable();
    basis.dedup();

    let mut exponents = Vec::with_capacity(values.len());
    for &v in values {
        let mut row = vec![0u32; basis.len()];
        let mut rem = v;
        if rem > 1 {
            for (j, &b) in basis.iter().enumerate() {
                while rem.is_multiple_of(b) {
                    rem /= b;
                    row[j] += 1;
                }
            }
        }
        debug_assert!(rem <= 1, "coprime basis failed to completely factor {v}");
        exponents.push(row);
    }

    CoprimeDecomposition { basis, exponents }
}
