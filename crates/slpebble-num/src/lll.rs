//! Pure-Rust exact integral de Weger (1987) LLL lattice basis reduction
//! with an `i128` fast path and automatic `BigInt` overflow promotion.

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{Signed, Zero};

use crate::factor::isqrt_u64;

#[inline]
fn round_div_i128(num: i128, den: i128) -> Option<i128> {
    if den == 0 {
        return None;
    }
    let (numer, denom) = if den < 0 {
        (num.checked_neg()?, den.checked_neg()?)
    } else {
        (num, den)
    };
    let half = denom / 2;
    if numer >= 0 {
        Some((numer.checked_add(half)?) / denom)
    } else {
        Some((numer.checked_sub(half)?) / denom)
    }
}

#[inline]
fn round_div_bigint(num: &BigInt, den: &BigInt) -> BigInt {
    debug_assert!(!den.is_zero());
    let (numer, denom) = if den.is_negative() {
        (-num, -den)
    } else {
        (num.clone(), den.clone())
    };
    let half = &denom >> 1;
    if numer.is_negative() {
        (numer - half) / denom
    } else {
        (numer + half) / denom
    }
}

/// Runs exact integer LLL (Lovasz parameter `delta = 3/4`) using `i128` arithmetic,
/// returning `None` if any intermediate overflows `i128` or has zero determinant.
fn lll_i128_fast(rows: &[Vec<i128>]) -> Option<Vec<Vec<i128>>> {
    let num_rows = rows.len();
    if num_rows <= 1 {
        return Some(rows.to_vec());
    }
    let cols = rows[0].len();
    let mut basis = rows.to_vec();

    let mut det = vec![0i128; num_rows + 1];
    let mut lam = vec![vec![0i128; num_rows]; num_rows];
    det[0] = 1;

    let compute_gs_row = |row_i: usize,
                          mat: &[Vec<i128>],
                          dets: &[i128],
                          mu_mat: &mut [Vec<i128>]|
     -> Option<i128> {
        for col_j in 0..=row_i {
            let mut acc = 0i128;
            for c in 0..cols {
                acc = acc.checked_add(mat[row_i][c].checked_mul(mat[col_j][c])?)?;
            }
            for step in 0..col_j {
                let prod_u = acc.checked_mul(dets[step + 1])?;
                let prod_l = mu_mat[row_i][step].checked_mul(mu_mat[col_j][step])?;
                acc = prod_u.checked_sub(prod_l)?.checked_div(dets[step])?;
            }
            if col_j < row_i {
                mu_mat[row_i][col_j] = acc;
            } else {
                return Some(acc);
            }
        }
        None
    };

    for row_i in 0..num_rows {
        det[row_i + 1] = compute_gs_row(row_i, &basis, &det, &mut lam)?;
        if det[row_i + 1] <= 0 {
            return None;
        }
    }

    let mut idx = 1usize;
    let mut max_iters = num_rows * num_rows * 64 + 128;
    while idx < num_rows && max_iters > 0 {
        max_iters -= 1;
        for col_j in (0..idx).rev() {
            if lam[idx][col_j].checked_abs()?.checked_mul(2)? > det[col_j + 1] {
                let quot = round_div_i128(lam[idx][col_j], det[col_j + 1])?;
                if quot != 0 {
                    for c in 0..cols {
                        let sub = quot.checked_mul(basis[col_j][c])?;
                        basis[idx][c] = basis[idx][c].checked_sub(sub)?;
                    }
                    lam[idx][col_j] =
                        lam[idx][col_j].checked_sub(quot.checked_mul(det[col_j + 1])?)?;
                    for col_l in 0..col_j {
                        let sub = quot.checked_mul(lam[col_j][col_l])?;
                        lam[idx][col_l] = lam[idx][col_l].checked_sub(sub)?;
                    }
                }
            }
        }

        let lhs = det[idx - 1]
            .checked_mul(det[idx + 1])?
            .checked_add(lam[idx][idx - 1].checked_mul(lam[idx][idx - 1])?)?
            .checked_mul(4)?;
        let rhs = det[idx].checked_mul(det[idx])?.checked_mul(3)?;

        if lhs < rhs {
            let mu = lam[idx][idx - 1];
            let next_det = det[idx - 1]
                .checked_mul(det[idx + 1])?
                .checked_add(mu.checked_mul(mu)?)?
                .checked_div(det[idx])?;
            let (left_lam, right_lam) = lam.split_at_mut(idx);
            for col_l in 0..(idx - 1) {
                core::mem::swap(&mut left_lam[idx - 1][col_l], &mut right_lam[0][col_l]);
            }
            for lam_row in lam.iter_mut().take(num_rows).skip(idx + 1) {
                let prev_lam = lam_row[idx - 1];
                let cur_lam = lam_row[idx];
                let num_k = det[idx + 1]
                    .checked_mul(prev_lam)?
                    .checked_sub(mu.checked_mul(cur_lam)?)?;
                lam_row[idx] = num_k.checked_div(det[idx])?;
                let num_prev = det[idx - 1]
                    .checked_mul(cur_lam)?
                    .checked_add(mu.checked_mul(prev_lam)?)?;
                lam_row[idx - 1] = num_prev.checked_div(det[idx])?;
            }
            det[idx] = next_det;
            basis.swap(idx - 1, idx);
            idx = idx.saturating_sub(1).max(1);
        } else {
            idx += 1;
        }
    }

    Some(basis)
}

/// Arbitrary-precision fallback for exact de Weger integral LLL (`delta = 3/4`).
#[must_use]
pub fn lll_bigint(rows: &[Vec<BigInt>]) -> Vec<Vec<BigInt>> {
    let num_rows = rows.len();
    if num_rows <= 1 {
        return rows.to_vec();
    }
    let cols = rows[0].len();
    let mut basis = rows.to_vec();
    let mut det = vec![BigInt::zero(); num_rows + 1];
    let mut lam = vec![vec![BigInt::zero(); num_rows]; num_rows];
    det[0] = BigInt::from(1);

    for row_i in 0..num_rows {
        for col_j in 0..=row_i {
            let mut acc = BigInt::zero();
            for c in 0..cols {
                acc += &basis[row_i][c] * &basis[col_j][c];
            }
            for step in 0..col_j {
                if det[step].is_zero() {
                    return basis;
                }
                acc = (acc * &det[step + 1] - &lam[row_i][step] * &lam[col_j][step]) / &det[step];
            }
            if col_j < row_i {
                lam[row_i][col_j] = acc;
            } else {
                det[row_i + 1] = acc;
                if det[row_i + 1].is_zero() {
                    return basis;
                }
            }
        }
    }

    let mut idx = 1usize;
    let mut max_iters = num_rows * num_rows * 64 + 128;
    while idx < num_rows && max_iters > 0 {
        max_iters -= 1;
        if det[idx].is_zero() {
            return basis;
        }
        for col_j in (0..idx).rev() {
            if det[col_j + 1].is_zero() {
                return basis;
            }
            if (&lam[idx][col_j].abs() * 2) > det[col_j + 1] {
                let quot = round_div_bigint(&lam[idx][col_j], &det[col_j + 1]);
                if !quot.is_zero() {
                    for c in 0..cols {
                        let sub = &quot * &basis[col_j][c];
                        basis[idx][c] -= sub;
                    }
                    lam[idx][col_j] -= &quot * &det[col_j + 1];
                    for col_l in 0..col_j {
                        let sub = &quot * &lam[col_j][col_l];
                        lam[idx][col_l] -= sub;
                    }
                }
            }
        }

        let lhs = (&det[idx - 1] * &det[idx + 1] + &lam[idx][idx - 1] * &lam[idx][idx - 1]) * 4;
        let rhs = &det[idx] * &det[idx] * 3;
        if lhs < rhs {
            let mu = lam[idx][idx - 1].clone();
            let next_det = (&det[idx - 1] * &det[idx + 1] + &mu * &mu) / &det[idx];
            let (left_lam, right_lam) = lam.split_at_mut(idx);
            for col_l in 0..(idx - 1) {
                core::mem::swap(&mut left_lam[idx - 1][col_l], &mut right_lam[0][col_l]);
            }
            for lam_row in lam.iter_mut().take(num_rows).skip(idx + 1) {
                let prev_lam = lam_row[idx - 1].clone();
                let cur_lam = lam_row[idx].clone();
                lam_row[idx] = (&det[idx + 1] * &prev_lam - &mu * &cur_lam) / &det[idx];
                lam_row[idx - 1] = (&det[idx - 1] * &cur_lam + &mu * &prev_lam) / &det[idx];
            }
            det[idx] = next_det;
            basis.swap(idx - 1, idx);
            idx = idx.saturating_sub(1).max(1);
        } else {
            idx += 1;
        }
    }

    basis
}

/// Runs exact integer LLL reduction on `rows` using the `i128` fast path when entry magnitudes
/// fit comfortably without Gramian overflow, and promoting to `BigInt` otherwise.
#[must_use]
pub fn lll_reduce_exact(rows: &[Vec<i128>]) -> Vec<Vec<BigInt>> {
    let skip_fast = rows
        .iter()
        .flatten()
        .any(|v| v.unsigned_abs() > (1u128 << 28));
    if !skip_fast && let Some(reduced) = lll_i128_fast(rows) {
        return reduced
            .into_iter()
            .map(|row| row.into_iter().map(BigInt::from).collect())
            .collect();
    }
    let big_rows: Vec<Vec<BigInt>> = rows
        .iter()
        .map(|row| row.iter().map(|&val| BigInt::from(val)).collect())
        .collect();
    lll_bigint(&big_rows)
}

/// Discovered low-weight integer relation `sum(coeffs[i] * targets[i]) = residual`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearRelation {
    /// Small integer coefficients parallel to `targets`.
    pub coeffs: Vec<i64>,
    /// Exact integer residual `sum_i coeffs[i] * targets[i]`.
    pub residual: i128,
}

/// Discovered hidden shared base `B` satisfying `targets[i] = multipliers[i] * B + remainders[i]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LatentBaseMatch {
    /// Discovered unobserved base `B`.
    pub base: u64,
    /// Multipliers parallel to `targets`.
    pub multipliers: Vec<i64>,
    /// Signed remainders `targets[i] - multipliers[i] * base`.
    pub remainders: Vec<i128>,
}

/// Uses scaled exact LLL over `targets` (`m <= 16`) to uncover small-coefficient linear relations.
#[must_use]
pub fn find_linear_relations(targets: &[u64], max_coeff_l1: i64) -> Vec<LinearRelation> {
    let num_targets = targets.len();
    if num_targets < 3 {
        return Vec::new();
    }
    let max_t = targets.iter().copied().max().unwrap_or(1);
    let q_root = i128::from(isqrt_u64(isqrt_u64(max_t)).max(4));
    let s_root = i128::from(isqrt_u64(max_t).max(8));
    let scales = [1i128, q_root, s_root];
    let mut relations = Vec::new();
    let max_l1_u64 = u64::try_from(max_coeff_l1.max(0)).unwrap_or(0);

    for weight in scales {
        let mut basis = vec![vec![0i128; num_targets + 1]; num_targets];
        for i in 0..num_targets {
            basis[i][i] = 1;
            basis[i][num_targets] = weight.saturating_mul(i128::from(targets[i]));
        }
        let reduced = if max_t > (1u64 << 28) {
            let big_rows: Vec<Vec<BigInt>> = basis
                .iter()
                .map(|row| row.iter().map(|&val| BigInt::from(val)).collect())
                .collect();
            lll_bigint(&big_rows)
        } else {
            lll_reduce_exact(&basis)
        };
        for vec in reduced {
            let mut coeffs = Vec::with_capacity(num_targets);
            let mut l1_norm = 0u64;
            let mut ok = true;
            for v in &vec[..num_targets] {
                let Ok(c) = i64::try_from(v) else {
                    ok = false;
                    break;
                };
                l1_norm = l1_norm.saturating_add(c.unsigned_abs());
                coeffs.push(c);
            }
            if !ok || l1_norm == 0 || l1_norm > max_l1_u64 {
                continue;
            }
            let gcd_c = coeffs
                .iter()
                .fold(0u64, |acc, &c| acc.gcd(&c.unsigned_abs()));
            if gcd_c > 1
                && let Ok(gcd_i64) = i64::try_from(gcd_c)
            {
                for c in &mut coeffs {
                    *c /= gcd_i64;
                }
            }
            if let Some(&first_nz) = coeffs.iter().find(|&&c| c != 0)
                && first_nz < 0
            {
                for c in &mut coeffs {
                    let Some(neg) = c.checked_neg() else {
                        ok = false;
                        break;
                    };
                    *c = neg;
                }
            }
            if !ok {
                continue;
            }
            let mut residual = 0i128;
            for (&c, &t) in coeffs.iter().zip(targets.iter()) {
                let Some(prod) = i128::from(c).checked_mul(i128::from(t)) else {
                    ok = false;
                    break;
                };
                let Some(sum) = residual.checked_add(prod) else {
                    ok = false;
                    break;
                };
                residual = sum;
            }
            if !ok {
                continue;
            }
            let max_rem = i128::from(max_t / 4).max(64);
            if residual.unsigned_abs() <= max_rem.unsigned_abs()
                && !relations
                    .iter()
                    .any(|rel: &LinearRelation| rel.coeffs == coeffs)
            {
                relations.push(LinearRelation { coeffs, residual });
            }
        }
    }
    relations
}

fn eval_diophantine_candidate(
    targets: &[u64],
    base_u64: u64,
    max_mult: u64,
    max_t: u64,
) -> Option<(usize, u128, LatentBaseMatch)> {
    let base_i128 = i128::from(base_u64);
    let max_allowed_mult = max_mult.saturating_mul(4);
    let inlier_tol = u128::from((base_u64 / 1_000).clamp(16, (base_u64 / 8).max(16)));

    let mut num_dot = 0i128;
    let mut den_sq = 0i128;
    let mut init_inliers = 0usize;
    for &target in targets {
        if target == 0 {
            continue;
        }
        let mult_i128 = (i128::from(target).checked_add(base_i128 / 2))? / base_i128;
        let Ok(mult_i64) = i64::try_from(mult_i128) else {
            continue;
        };
        if mult_i64 < 1 || mult_i64.unsigned_abs() > max_allowed_mult {
            continue;
        }
        let rem = i128::from(target).checked_sub(i128::from(mult_i64).checked_mul(base_i128)?)?;
        if rem.unsigned_abs() <= inlier_tol {
            let a_128 = i128::from(mult_i64);
            num_dot = num_dot.checked_add(a_128.checked_mul(i128::from(target))?)?;
            den_sq = den_sq.checked_add(a_128.checked_mul(a_128)?)?;
            init_inliers += 1;
        }
    }
    if init_inliers < 3 || den_sq <= 0 || num_dot <= 0 {
        return None;
    }

    let refined_wide = num_dot.checked_add(den_sq / 2)? / den_sq;
    if refined_wide < 2 {
        return None;
    }
    let refined_b = u64::try_from(refined_wide).ok()?;
    let refined_tol = u128::from((refined_b / 1_000).clamp(16, (refined_b / 8).max(16)));

    let mut mults = Vec::with_capacity(targets.len());
    let mut rems = Vec::with_capacity(targets.len());
    let mut inlier_count = 0usize;
    let mut inlier_rem_sum = 0u128;

    for &target in targets {
        let mult_i128 = i128::from(target).checked_add(refined_wide / 2)? / refined_wide;
        let mult_i64 = i64::try_from(mult_i128).ok()?;
        let prod = i128::from(mult_i64).checked_mul(refined_wide)?;
        let rem = i128::from(target).checked_sub(prod)?;
        if mult_i64 >= 1
            && mult_i64.unsigned_abs() <= max_allowed_mult
            && rem.unsigned_abs() <= refined_tol
        {
            inlier_count += 1;
            inlier_rem_sum = inlier_rem_sum.saturating_add(rem.unsigned_abs());
        }
        mults.push(mult_i64);
        rems.push(rem);
    }

    let rem_cap = u128::from((max_t / 8).max(1));
    let avg_tol = refined_tol.saturating_mul(u128::try_from(inlier_count).unwrap_or(1));
    if inlier_count >= 3 && inlier_rem_sum < rem_cap && inlier_rem_sum <= avg_tol {
        Some((
            inlier_count,
            inlier_rem_sum,
            LatentBaseMatch {
                base: refined_b,
                multipliers: mults,
                remainders: rems,
            },
        ))
    } else {
        None
    }
}

/// Applies Lagarias simultaneous Diophantine approximation via `BigInt` LLL across multiple anchors
/// (largest, upper-quartile, median, smallest) to uncover a shared base `B` when
/// `targets[i] = a_i * B + r_i` with small remainders `r_i`.
#[must_use]
pub fn find_simultaneous_diophantine_base(
    targets: &[u64],
    max_mult: u64,
) -> Option<LatentBaseMatch> {
    let num_targets = targets.len();
    if num_targets < 3 || max_mult == 0 {
        return None;
    }
    let mut non_zero: Vec<(u64, usize)> = targets
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(idx, t)| (t > 0).then_some((t, idx)))
        .collect();
    if non_zero.len() < 3 {
        return None;
    }
    non_zero.sort_unstable_by_key(|&(t, _)| t);
    let max_t = non_zero.last()?.0;

    let anchor_positions = [
        non_zero.len() - 1,
        (non_zero.len() * 3) / 4,
        non_zero.len() / 2,
        0,
    ];
    let mut anchor_indices = Vec::with_capacity(4);
    let mut seen_vals = Vec::with_capacity(4);
    for &pos in &anchor_positions {
        let (val, orig_idx) = non_zero[pos];
        if !anchor_indices.contains(&orig_idx) && !seen_vals.contains(&val) {
            anchor_indices.push(orig_idx);
            seen_vals.push(val);
        }
    }

    let mut best: Option<(usize, u128, LatentBaseMatch)> = None;

    for anchor_idx in anchor_indices {
        let t0 = targets[anchor_idx];
        let mut reordered: Vec<u64> = Vec::with_capacity(num_targets);
        reordered.push(t0);
        for (idx, &t) in targets.iter().enumerate() {
            if idx != anchor_idx && t > 0 {
                reordered.push(t);
            }
        }
        let dim = reordered.len();
        if dim < 3 {
            continue;
        }

        // Build exact Lagarias lattice in BigInt to avoid i128 overflow on 60-bit products.
        let c_scale = BigInt::from(isqrt_u64(t0).max(max_mult.saturating_mul(4)).max(16));
        let t0_big = BigInt::from(t0);
        let half_t0 = BigInt::from(t0 / 2);

        let mut basis = vec![vec![BigInt::zero(); dim]; dim];
        basis[0][0] = BigInt::from(1);
        for col_j in 1..dim {
            basis[0][col_j] = (&c_scale * BigInt::from(reordered[col_j]) + &half_t0) / &t0_big;
            basis[col_j][col_j].clone_from(&c_scale);
        }

        let reduced = lll_bigint(&basis);
        for vec in reduced {
            let Ok(q_raw) = i64::try_from(&vec[0]) else {
                continue;
            };
            let q_u64 = q_raw.unsigned_abs();
            if q_u64 < 1 || q_u64 > max_mult {
                continue;
            }
            let approx_b_u128 = (u128::from(t0) + u128::from(q_u64) / 2) / u128::from(q_u64);
            if approx_b_u128 < 2 {
                continue;
            }
            let Ok(base_u64) = u64::try_from(approx_b_u128) else {
                continue;
            };
            if let Some((inliers, rem_sum, matched)) =
                eval_diophantine_candidate(targets, base_u64, max_mult, max_t)
            {
                let is_better = best.as_ref().is_none_or(|(b_inliers, b_rem, _)| {
                    inliers > *b_inliers || (inliers == *b_inliers && rem_sum < *b_rem)
                });
                if is_better {
                    best = Some((inliers, rem_sum, matched));
                }
            }
        }
    }

    best.map(|(_, _, matched)| matched)
}
