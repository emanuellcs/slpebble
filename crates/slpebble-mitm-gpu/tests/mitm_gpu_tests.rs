use hashbrown::HashSet;
use rand::RngExt;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use slpebble_core::{Op, checked_apply};
use slpebble_mitm_cpu::{AffineFilter, AffineHit, AffineScanner, U64BuildHasher};
use slpebble_mitm_gpu::{
    BlockedBloomFilter, CpuAffineScanner, DEFAULT_BITS_PER_KEY, MAX_DIVISOR_60, Reciprocal60,
    select_hot_f3, select_hot_f3_entries,
};

#[test]
fn reciprocal60_exhaustive_small_and_power_boundaries() {
    assert!(Reciprocal60::new(0).is_none());
    assert!(Reciprocal60::new(MAX_DIVISOR_60 + 1).is_none());

    let mut test_divisors = Vec::new();
    test_divisors.extend(1u64..=4_096);
    for exp in 12u32..=60 {
        let p = 1u64 << exp;
        test_divisors.push(p - 1);
        if p <= MAX_DIVISOR_60 {
            test_divisors.push(p);
        }
        if p < MAX_DIVISOR_60 {
            test_divisors.push(p + 1);
        }
    }
    test_divisors.extend([
        999_999_999_999_999_999u64,
        1_000_000_000_000_000_000u64,
        1_000_000_000_000_000_001u64,
        MAX_DIVISOR_60 - 1,
        MAX_DIVISOR_60,
    ]);

    let sample_ts = [
        0u64,
        1,
        2,
        17,
        4_095,
        4_096,
        4_097,
        1_000_000_000_000_000_000,
        MAX_DIVISOR_60 - 1,
    ];

    for u in test_divisors {
        let rec = Reciprocal60::new(u).expect("valid 60-bit divisor");
        for &t in &sample_ts {
            assert_eq!(rec.div_rem(t), (t / u, t % u), "mismatch for t={t}, u={u}");
        }
        for delta in [-1i64, 0, 1] {
            for mult in [1u64, 2, 7] {
                if let Some(t) = u
                    .checked_mul(mult)
                    .and_then(|v| v.checked_add_signed(delta))
                    && t < MAX_DIVISOR_60
                {
                    assert_eq!(rec.div_rem(t), (t / u, t % u));
                }
            }
        }
    }
}

#[test]
fn reciprocal60_random_10k_parity() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x60A7_F1E1);
    for _ in 0..10_000 {
        let bits = rng.random_range(1u32..=60);
        let mask = if bits == 60 {
            MAX_DIVISOR_60 - 1
        } else {
            (1u64 << bits) - 1
        };
        let u = (rng.random::<u64>() & mask).clamp(1, MAX_DIVISOR_60);
        let t = rng.random::<u64>() % MAX_DIVISOR_60;
        let rec = Reciprocal60::new(u).unwrap();
        assert_eq!(rec.div_rem(t), (t / u, t % u));
    }
}

#[test]
fn blocked_bloom_filter_zero_fn_and_low_fpr() {
    let empty = BlockedBloomFilter::build(&[], DEFAULT_BITS_PER_KEY);
    assert!(!empty.contains(1));
    assert_eq!(empty.num_blocks(), 0);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xB100_F117);
    let mut inserted = Vec::with_capacity(100_000);
    let mut seen: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(310_000, U64BuildHasher::default());
    while inserted.len() < 100_000 {
        let val = 1 + (rng.random::<u64>() % 1_000_000_000_000_000_000);
        if seen.insert(val) {
            inserted.push(val);
        }
    }

    let bloom = BlockedBloomFilter::build(&inserted, DEFAULT_BITS_PER_KEY);
    for &key in &inserted {
        assert!(bloom.contains(key), "false negative for {key}");
    }

    let mut false_positives = 0usize;
    let mut disjoint_tested = 0usize;
    while disjoint_tested < 200_000 {
        let probe = 1 + (rng.random::<u64>() % 1_000_000_000_000_000_000);
        if seen.contains(&probe) {
            continue;
        }
        if bloom.contains(probe) {
            false_positives += 1;
        }
        disjoint_tested += 1;
    }

    let fpr = (false_positives as f64) / (disjoint_tested as f64);
    assert!(
        fpr < 5e-4,
        "blocked Bloom FPR {fpr} exceeds 5e-4 ({false_positives}/200000)"
    );
}

fn brute_force_affine_reference(
    u_candidates: &[u64],
    f2_values: &[u64],
    targets: &[u64],
    value_limit: u64,
) -> Vec<(u16, u64, u64, u64, bool, bool)> {
    let mut f2_set: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(f2_values.len(), U64BuildHasher::default());
    for &v in f2_values {
        if v >= 1 && v <= value_limit {
            f2_set.insert(v);
        }
    }

    let mut hits = Vec::new();
    for (ti, &t) in targets.iter().enumerate() {
        if t == 0 || t > value_limit {
            continue;
        }
        let target_idx = ti as u16;
        let mut seen_u: HashSet<u64, U64BuildHasher> =
            HashSet::with_capacity_and_hasher(u_candidates.len(), U64BuildHasher::default());
        for &u in u_candidates {
            if u == 0 || u > value_limit || !seen_u.insert(u) {
                continue;
            }
            let q = t / u;
            let r = t % u;
            if r == 0 {
                if q >= 1
                    && f2_set.contains(&q)
                    && checked_apply(Op::Mul, u, q, value_limit) == Some(t)
                {
                    hits.push((target_idx, u, q, 0, false, true));
                }
                continue;
            }
            if q >= 1
                && f2_set.contains(&q)
                && let Some(p) = checked_apply(Op::Mul, u, q, value_limit)
                && checked_apply(Op::Add, p, r, value_limit) == Some(t)
            {
                hits.push((target_idx, u, q, r, true, false));
            }
            let q1 = q + 1;
            let comp = u - r;
            if f2_set.contains(&q1)
                && let Some(p) = checked_apply(Op::Mul, u, q1, value_limit)
                && checked_apply(Op::Sub, p, comp, value_limit) == Some(t)
            {
                hits.push((target_idx, u, q1, comp, false, false));
            }
        }
    }
    hits.sort_unstable();
    hits.dedup();
    hits
}

#[test]
fn cpu_affine_scanner_matches_bruteforce_across_50_pools_and_tight_ceilings() {
    let scanner = CpuAffineScanner::default();

    // Explicit tight ceiling boundary: t = 100, u = 13 -> q = 7, r = 9, comp = 4, u*q1 = 104.
    // At V = 104 (comp == V - t), ceiling hit is legal; at V = 103 (comp > V - t), illegal.
    let exact_u = [1u64, 13];
    let exact_f2 = [8u64, 100];
    let exact_t = [100u64];

    let hits_legal = scanner.scan_affine(&exact_u, &exact_f2, &exact_t, 104, 16);
    assert!(hits_legal.contains(&AffineHit {
        target_idx: 0,
        u_val: 1,
        v_val: 100,
        w_val: 0,
        add_w: false,
        exact_div: true,
    }));
    assert!(hits_legal.contains(&AffineHit {
        target_idx: 0,
        u_val: 13,
        v_val: 8,
        w_val: 4,
        add_w: false,
        exact_div: false,
    }));

    let hits_overshoot = scanner.scan_affine(&exact_u, &exact_f2, &exact_t, 103, 16);
    assert!(hits_overshoot.iter().all(|h| h.u_val != 13 || h.add_w));

    // 50 randomized pool differential parity tests.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xD1FF_5050);
    for round in 0..50 {
        let value_limit = 10_000_000_000_000u64 + (rng.random::<u64>() % 900_000_000_000_000_000);
        let f2_values: Vec<u64> = (0..256)
            .map(|_| 1 + (rng.random::<u64>() % 1_000_000_000))
            .collect();
        let mut u_candidates: Vec<u64> = (0..48)
            .map(|_| 1 + (rng.random::<u64>() % 1_000_000_000))
            .collect();
        u_candidates[0] = 1;

        let mut targets = Vec::with_capacity(8);
        for _ in 0..6 {
            let u = u_candidates[rng.random_range(0..u_candidates.len())];
            let v = f2_values[rng.random_range(0..f2_values.len())];
            if let Some(p) = checked_apply(Op::Mul, u, v, value_limit) {
                let rem = if u > 1 { rng.random_range(0..u) } else { 0 };
                if let Some(t) = if rem == 0 {
                    Some(p)
                } else if rng.random_bool(0.5) {
                    checked_apply(Op::Add, p, rem, value_limit)
                } else {
                    checked_apply(Op::Sub, p, rem, value_limit)
                } {
                    targets.push(t);
                }
            }
        }
        if targets.is_empty() {
            targets.push(1 + (rng.random::<u64>() % value_limit));
        }

        let got_raw =
            scanner.scan_affine(&u_candidates, &f2_values, &targets, value_limit, usize::MAX);
        let mut got: Vec<(u16, u64, u64, u64, bool, bool)> = got_raw
            .into_iter()
            .map(|h| {
                (
                    h.target_idx,
                    h.u_val,
                    h.v_val,
                    h.w_val,
                    h.add_w,
                    h.exact_div,
                )
            })
            .collect();
        got.sort_unstable();
        got.dedup();

        let expected =
            brute_force_affine_reference(&u_candidates, &f2_values, &targets, value_limit);
        assert_eq!(got, expected, "parity mismatch on round {round}");
    }
}

#[test]
fn select_hot_f3_respects_bounds_and_diversity() {
    let mut scratch = slpebble_mitm_cpu::FrontierScratch::with_capacity(4_096);
    let pool = [2u64, 3, 17, 1_009, 97_001, 50_000_003];
    slpebble_mitm_cpu::build_frontiers(&pool, 100_000_000_000, &mut scratch);
    let hot = select_hot_f3(&pool, &scratch.f1, &scratch.f2, 100_000_000_000, 128);
    assert_ne!(hot.len(), 0);
    assert!(hot.len() <= 128);
    for &u in &hot {
        assert!((2..=100_000_000_000).contains(&u));
    }
}

#[test]
fn select_hot_f3_entries_preserves_f3_quota_reversed_ops_and_valid_steps() {
    let mut scratch = slpebble_mitm_cpu::FrontierScratch::with_capacity(32_768);
    let pool = [2u64, 3, 5, 11, 17, 101, 1_009, 97_001, 50_000_003];
    let limit = 1_000_000_000_000_000u64;
    slpebble_mitm_cpu::build_frontiers(&pool, limit, &mut scratch);

    let entries = select_hot_f3_entries(&pool, &scratch.f1, &scratch.f2, limit, 64);
    assert_eq!(entries.len(), 64);
    let f3_count = entries.iter().filter(|e| e.steps.len() == 3).count();
    assert!(
        f3_count >= 16,
        "expected dedicated F3 quota, got {f3_count}/64"
    );

    // Every provenance sequence must evaluate legally from the initial pool to entry.val.
    let mut has_high_bit = false;
    for entry in &entries {
        if entry.val >= (1u64 << 36) {
            has_high_bit = true;
        }
        let mut known: HashSet<u64, U64BuildHasher> = HashSet::default();
        known.extend(pool);
        for step in &entry.steps {
            assert!(known.contains(&step.left));
            assert!(known.contains(&step.right));
            assert_eq!(
                checked_apply(step.op, step.left, step.right, limit),
                Some(step.out)
            );
            known.insert(step.out);
        }
        assert!(known.contains(&entry.val));
    }
    assert!(
        has_high_bit,
        "expected high-bit (>2^36) stratified coverage"
    );

    // Filtered scan must filter huge-remainder noise before truncating to max_hits.
    let scanner = CpuAffineScanner::default();
    let u_cands = [1_000_000u64, 1_000_003];
    let f2_vals = [100u64, 200];
    // Target = 1_000_003 * 200 + 7 (small w = 7) AND 1_000_000 * 200 + 607 (excluded by 10-bit / w_allowed).
    let target = 1_000_003 * 200 + 7;
    let w_ok = [7u64];
    let filter = AffineFilter {
        max_w_bits: Some(4),
        w_allowed: Some(&w_ok),
    };
    let filtered = scanner.scan_affine_filtered(&u_cands, &f2_vals, &[target], limit, 1, &filter);
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].w_val, 7);
    assert_eq!(filtered[0].u_val, 1_000_003);
}
