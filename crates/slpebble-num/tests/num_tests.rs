//! Boundary and property tests for `slpebble-num`.

use num_bigint::BigInt;
use num_traits::Signed;
use proptest::prelude::*;
use slpebble_num::{
    Mont64, convergents, coprime_basis, enumerate_divisors_into, factor_u64, find_linear_relations,
    find_simultaneous_diophantine_base, gcd_u64, icbrt_u64, is_prime_u64, isqrt_u64, isqrt_u128,
    lll_reduce_exact,
};

#[test]
fn mont64_matches_u128_up_to_u64_max() {
    let moduli = [3u64, 17, 1_000_000_007, 999_999_999_999_999_989, u64::MAX];
    let inputs = [
        0u64,
        1,
        2,
        123_456_789,
        1_000_000_000_000_000_000,
        u64::MAX - 5,
    ];
    for &n in &moduli {
        let m = Mont64::new(n);
        for &a in &inputs {
            let ma = m.to_mont(a);
            assert_eq!(m.from_mont(ma), a % n);
            for &b in &inputs {
                let mb = m.to_mont(b);
                let got = m.from_mont(m.mul(ma, mb));
                let want = ((u128::from(a) % u128::from(n)) * (u128::from(b) % u128::from(n))
                    % u128::from(n)) as u64;
                assert_eq!(got, want);
            }
        }
        assert_eq!(
            m.from_mont(m.pow_mont(m.to_mont(5), 13)),
            5u128.pow(13) as u64 % n
        );
    }
}

#[test]
fn integer_roots_exact() {
    for x in [0u64, 1, 2, 3, 4, 8, 9, 15, 16, 17, 10u64.pow(18), u64::MAX] {
        let s = isqrt_u64(x);
        assert!(u128::from(s) * u128::from(s) <= u128::from(x));
        assert!(u128::from(s + 1) * u128::from(s + 1) > u128::from(x));

        let c = icbrt_u64(x);
        assert!(u128::from(c) * u128::from(c) * u128::from(c) <= u128::from(x));
        assert!(u128::from(c + 1) * u128::from(c + 1) * u128::from(c + 1) > u128::from(x));
    }
    let big = 1_000_000_000_000_000_000u128 * 4;
    let sbig = isqrt_u128(big);
    assert_eq!(sbig, 2_000_000_000);
}

#[test]
fn primality_carmichael_and_boundaries() {
    assert!(!is_prime_u64(0));
    assert!(!is_prime_u64(1));
    assert!(is_prime_u64(2));
    assert!(is_prime_u64(3));
    assert!(!is_prime_u64(4));
    assert!(is_prime_u64(97));
    assert!(is_prime_u64(101));

    // Carmichael numbers and Sinclair strong pseudoprime tests.
    for &carm in &[561u64, 1_105, 1_729, 41_041, 341_550_071_728_321] {
        assert!(!is_prime_u64(carm), "{carm} is composite");
    }
    assert!(is_prime_u64(999_999_999_999_999_989));
    assert!(is_prime_u64(u64::MAX - 58)); // 2^64 - 59 is prime
    assert!(!is_prime_u64(u64::MAX)); // 2^64 - 1 is composite
}

#[test]
fn factorization_and_divisors() {
    assert!(factor_u64(1).is_empty());
    assert_eq!(factor_u64(2).as_slice(), &[(2, 1)]);
    assert_eq!(factor_u64(12).as_slice(), &[(2, 2), (3, 1)]);

    let sq = 1_000_000_007u64 * 1_000_000_007u64;
    assert_eq!(factor_u64(sq).as_slice(), &[(1_000_000_007, 2)]);

    let fmax = factor_u64(u64::MAX);
    let prod: u128 = fmax
        .iter()
        .map(|&(p, e)| u128::from(p).pow(u32::from(e)))
        .product();
    assert_eq!(prod, u128::from(u64::MAX));
    for &(p, _) in &fmax {
        assert!(is_prime_u64(p));
    }

    let n = 2u64 * 2 * 3 * 5 * 7;
    let fn_ = factor_u64(n);
    let mut divs = Vec::new();
    enumerate_divisors_into(n, &fn_, 2, 100, 100, &mut divs);
    assert!(divs.contains(&6));
    assert!(divs.contains(&70));
    assert!(!divs.contains(&1));
    assert!(!divs.contains(&105));
}

#[test]
fn coprime_basis_and_convergents() {
    let decomp1 = coprime_basis(&[12, 18]);
    assert_eq!(decomp1.basis, vec![2, 3]);
    assert_eq!(decomp1.exponents, vec![vec![2, 1], vec![1, 2]]);

    // 36 = 6^2, 42 = 6 * 7 -> coarsest coprime basis keeps 6 intact.
    let decomp2 = coprime_basis(&[36, 42]);
    assert_eq!(decomp2.basis, vec![6, 7]);
    assert_eq!(decomp2.exponents, vec![vec![2, 0], vec![1, 1]]);

    let decomp3 = coprime_basis(&[63, 3_969]);
    assert_eq!(decomp3.basis, vec![63]);
    assert_eq!(decomp3.exponents, vec![vec![1], vec![2]]);

    let conv = convergents(355, 113, 200);
    assert!(conv.contains(&(355, 113)));
}

fn verify_exact_lll(reduced: &[Vec<BigInt>]) {
    let num_rows = reduced.len();
    let cols = reduced[0].len();
    let mut det = vec![BigInt::from(0); num_rows + 1];
    let mut lam = vec![vec![BigInt::from(0); num_rows]; num_rows];
    det[0] = BigInt::from(1);
    for row_i in 0..num_rows {
        for col_j in 0..=row_i {
            let mut acc = BigInt::from(0);
            for c in 0..cols {
                acc += &reduced[row_i][c] * &reduced[col_j][c];
            }
            for step in 0..col_j {
                acc = (acc * &det[step + 1] - &lam[row_i][step] * &lam[col_j][step]) / &det[step];
            }
            if col_j < row_i {
                lam[row_i][col_j] = acc;
            } else {
                det[row_i + 1] = acc;
            }
        }
    }
    for row_k in 1..num_rows {
        for col_j in 0..row_k {
            assert!((&lam[row_k][col_j].abs() * 2) <= det[col_j + 1]);
        }
        let lhs = (&det[row_k - 1] * &det[row_k + 1]
            + &lam[row_k][row_k - 1] * &lam[row_k][row_k - 1])
            * 4;
        let rhs = &det[row_k] * &det[row_k] * 3;
        assert!(lhs >= rhs);
    }
}

#[test]
fn exact_lll_lovasz_and_relation_recovery() {
    let lattice = vec![
        vec![1i128, 0, 0, 1_000_000_000_000_003],
        vec![0, 1, 0, 2_000_000_000_000_007],
        vec![0, 0, 1, 3_000_000_000_000_011],
        vec![0, 0, 0, 10_000_000_000_000_000],
    ];
    let reduced = lll_reduce_exact(&lattice);
    verify_exact_lll(&reduced);

    let t1 = 123_456_789_012_345u64;
    let t2 = 314_159_265_358_979u64;
    let t3 = 2 * t1 + 3 * t2 - 7;
    let rels = find_linear_relations(&[t1, t2, t3, 777_777_777_777_771], 10);
    assert!(
        rels.iter().any(|r| r.residual.abs() == 7
            && (r.coeffs[0..3] == [2, 3, -1] || r.coeffs[0..3] == [-2, -3, 1])),
        "failed to recover planted relation: {rels:?}"
    );

    let b = 987_654_321_012u64;
    let targets = [3 * b + 11, 5 * b + 29, 7 * b - 13, 11 * b + 5];
    let matched = find_simultaneous_diophantine_base(&targets, 32).expect("recover base B");
    assert_eq!(matched.multipliers, vec![3, 5, 7, 11]);
    assert!(
        matched.base.abs_diff(b) <= 10,
        "recovered base {} too far from {b}",
        matched.base
    );
    for ((&t, &a), &r) in targets
        .iter()
        .zip(matched.multipliers.iter())
        .zip(matched.remainders.iter())
    {
        assert_eq!(i128::from(a) * i128::from(matched.base) + r, i128::from(t));
        assert!(r.abs() <= 100, "unexpected remainder {r}");
    }

    // Outlier at index 0 plus q == 1 inlier must still recover the planted base B.
    let targets_with_outlier = [
        987_654_321_987_654u64,
        b + 7,
        3 * b - 9,
        5 * b + 13,
        7 * b - 5,
    ];
    let matched_out = find_simultaneous_diophantine_base(&targets_with_outlier, 32)
        .expect("outlier at idx 0 should not kill shared base B");
    assert!(
        matched_out.base.abs_diff(b) <= 20,
        "recovered base {} too far from {b}",
        matched_out.base
    );
    for ((&t, &a), &r) in targets_with_outlier
        .iter()
        .zip(matched_out.multipliers.iter())
        .zip(matched_out.remainders.iter())
    {
        assert_eq!(
            i128::from(a) * i128::from(matched_out.base) + r,
            i128::from(t)
        );
    }

    // Linear relation signs are canonicalized so negated duplicates are never emitted.
    let rels_canon = find_linear_relations(&[t1, t2, t3, 2 * t1 + 3 * t2 + 9], 10);
    for r in &rels_canon {
        let first_nz = r.coeffs.iter().copied().find(|&c| c != 0).unwrap_or(0);
        assert!(first_nz > 0, "expected positive leading sign in {r:?}");
    }

    // Random unrelated 60-bit values must not falsely trigger a shared hidden base.
    let unrelated = [
        111_222_333_444_555_667u64,
        293_847_561_029_384_759,
        412_983_741_928_374_911,
        598_761_234_987_612_343,
        741_852_963_159_753_461,
        887_654_321_987_654_323,
    ];
    assert!(
        find_simultaneous_diophantine_base(&unrelated, 64).is_none(),
        "false positive shared base on unrelated 60-bit targets"
    );
}

#[test]
fn divisors_squarefree_primorial_capped_and_balanced() {
    // 14-prime square-free primorial <= 10^18: 2^14 = 16,384 raw divisors.
    let primes = [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43];
    let n: u64 = primes.iter().product();
    let factors: Vec<(u64, u8)> = primes.iter().map(|&p| (p, 1)).collect();
    let mut divs = Vec::new();
    enumerate_divisors_into(n, &factors, 2, n, 0, &mut divs);
    assert_eq!(divs.len(), 0);

    enumerate_divisors_into(n, &factors, 2, n, 64, &mut divs);
    assert_ne!(divs.len(), 0);
    assert!(divs.len() <= 64);
    for &d in &divs {
        assert_eq!(n % d, 0);
    }
}

#[test]
fn separated_60bit_semiprimes_and_boundaries() {
    let mut primes_p = Vec::with_capacity(20);
    for i in 0..20u64 {
        let mut cand = 300_000_001 + i * 15_000_000;
        while !is_prime_u64(cand) {
            cand += 2;
        }
        primes_p.push(cand);
    }
    let mut primes_q = Vec::with_capacity(20);
    for i in 0..20u64 {
        let mut cand = 750_000_001 + i * 25_000_000;
        while !is_prime_u64(cand) {
            cand += 2;
        }
        primes_q.push(cand);
    }
    for (idx_p, &p) in primes_p.iter().enumerate() {
        for (idx_q, &q) in primes_q.iter().take(10).enumerate() {
            let n = p * q;
            assert_eq!(
                factor_u64(n).as_slice(),
                &[(p, 1), (q, 1)],
                "pair ({idx_p}, {idx_q})"
            );
        }
    }

    for boundary in [u64::MAX, u64::MAX - 58, (1u64 << 62) - 1] {
        let facs = factor_u64(boundary);
        let mut recon = 1u64;
        let mut prev_p = 0u64;
        for &(p, exp) in &facs {
            assert!(p > prev_p);
            assert!(exp >= 1);
            assert!(is_prime_u64(p));
            prev_p = p;
            recon *= p.pow(u32::from(exp));
        }
        assert_eq!(recon, boundary);
    }
}

proptest! {
    #[test]
    fn proptest_factor_reconstructs_and_all_factors_prime(n in 2u64..=1_000_000_000_000_000_000u64) {
        let facs = factor_u64(n);
        let mut prod = 1u64;
        let mut prev_p = 0u64;
        for (p, exp) in facs {
            prop_assert!(p > prev_p);
            prop_assert!(exp >= 1);
            prop_assert!(is_prime_u64(p));
            prev_p = p;
            prod *= p.pow(u32::from(exp));
        }
        prop_assert_eq!(prod, n);
    }

    #[test]
    fn proptest_coprime_basis_invariant(vals in prop::collection::vec(2u64..100_000, 2..=12)) {
        let decomp = coprime_basis(&vals);
        for i in 0..decomp.basis.len() {
            prop_assert!(decomp.basis[i] > 1);
            for j in (i + 1)..decomp.basis.len() {
                prop_assert_eq!(gcd_u64(decomp.basis[i], decomp.basis[j]), 1);
            }
        }
        for (idx, &v) in vals.iter().enumerate() {
            let mut recon = 1u128;
            for (j, &b) in decomp.basis.iter().enumerate() {
                recon *= u128::from(b).pow(decomp.exponents[idx][j]);
            }
            prop_assert_eq!(recon, u128::from(v));
        }
    }
}
