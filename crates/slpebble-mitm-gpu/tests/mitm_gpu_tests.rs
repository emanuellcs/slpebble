use hashbrown::HashSet;
use rand::RngExt;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use slpebble_core::{Op, checked_apply};
use slpebble_mitm_cpu::{AffineFilter, AffineHit, AffineScanner, U64BuildHasher};
use slpebble_mitm_gpu::{
    BlockedBloomFilter, CpuAffineScanner, CpuDeepRebuilder, DEFAULT_BITS_PER_KEY,
    DeepRebuildConfig, DeepRebuildKind, MAX_DIVISOR_60, Reciprocal60, build_open_hash_table,
    forward_step_from_inv, inverse_predecessors, select_hot_f3, select_hot_f3_entries,
    select_rebuild_subpool,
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

fn verify_deep_hit_steps(
    v_keep: &[u64],
    steps: &[slpebble_mitm_cpu::PathStep],
    target: u64,
    value_limit: u64,
    max_steps: usize,
) {
    assert!(!steps.is_empty() && steps.len() <= max_steps);
    let mut known: HashSet<u64, U64BuildHasher> = HashSet::default();
    known.extend(v_keep.iter().copied());
    for s in steps {
        assert!(
            known.contains(&s.left),
            "missing left {} in {steps:?}",
            s.left
        );
        assert!(
            known.contains(&s.right),
            "missing right {} in {steps:?}",
            s.right
        );
        assert_eq!(
            checked_apply(s.op, s.left, s.right, value_limit),
            Some(s.out),
            "illegal step {s:?} at limit {value_limit}"
        );
        known.insert(s.out);
    }
    assert_eq!(steps.last().unwrap().out, target);
}

#[test]
fn open_hash_table_and_bloom_have_zero_false_negatives() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x7AB1_E123);
    let mut keys = Vec::with_capacity(10_000);
    let mut seen: HashSet<u64, U64BuildHasher> = HashSet::default();
    while keys.len() < 10_000 {
        let v = 1 + (rng.random::<u64>() % 1_000_000_000_000);
        if seen.insert(v) {
            keys.push(v);
        }
    }
    let bloom = BlockedBloomFilter::build(&keys, DEFAULT_BITS_PER_KEY);
    let (table, mask) = build_open_hash_table(&keys);
    let probe_table = |key: u64| -> bool {
        let mut slot = (slpebble_core::zobrist::splitmix64(key) as usize) & (mask as usize);
        loop {
            let cur = table[slot];
            if cur == key {
                return true;
            }
            if cur == 0 {
                return false;
            }
            slot = (slot + 1) & (mask as usize);
        }
    };
    for &k in &keys {
        assert!(bloom.contains(k), "bloom false negative for {k}");
        assert!(probe_table(k), "hash table false negative for {k}");
    }
    for _ in 0..5_000 {
        let q = 1 + (rng.random::<u64>() % 1_000_000_000_000);
        if !seen.contains(&q) {
            assert!(!probe_table(q), "hash table false positive for {q}");
        }
    }
}

#[test]
fn inverse_predecessors_roundtrip_all_six_branches() {
    let value_limit = 1_000_000u64;
    let cases = [
        // 0: cur - v = prev -> prev + v = cur
        (100u64, 37u64, 0u8, 63u64),
        // 1: cur + v = prev -> prev - v = cur
        (100u64, 37u64, 1u8, 137u64),
        // 2: v - cur = prev -> v - prev = cur
        (37u64, 100u64, 2u8, 63u64),
        // 3: cur / v = prev -> prev * v = cur
        (105u64, 7u64, 3u8, 15u64),
        // 4: cur * v = prev -> prev / v = cur
        (13u64, 11u64, 4u8, 143u64),
        // 5: v / cur = prev -> v / prev = cur
        (7u64, 105u64, 5u8, 15u64),
    ];
    for (cur, v, expected_code, expected_prev) in cases {
        let (invs, cnt) = inverse_predecessors(cur, v, value_limit);
        let found = invs[..cnt]
            .iter()
            .copied()
            .find(|&(code, prev)| code == expected_code && prev == expected_prev);
        assert!(
            found.is_some(),
            "missing inverse branch {expected_code} ({expected_prev}) for cur={cur}, v={v}, got {:?}",
            &invs[..cnt]
        );
        let step = forward_step_from_inv(expected_code, expected_prev, v, cur);
        assert_eq!(
            checked_apply(step.op, step.left, step.right, value_limit),
            Some(cur)
        );
    }

    // Tight ceiling rejects inv 1 (cur + v > V) and inv 4 (cur * v > V).
    let (tight_invs, tight_cnt) = inverse_predecessors(100, 10, 109);
    assert!(
        tight_invs[..tight_cnt]
            .iter()
            .all(|&(c, _)| c != 1 && c != 4)
    );
}

#[test]
fn cpu_deep_rebuilder_lateral_22_covers_all_ops_shared_f1_and_tight_limits() {
    let rebuilder = CpuDeepRebuilder::new(DeepRebuildConfig {
        enable_lateral_22: true,
        enable_horner: false,
        ..DeepRebuildConfig::exact_cpu()
    });

    // Build v_keep where each target uses distinct 2-op F2 values (4-op diamond/lateral).
    let v_keep = [3u64, 11, 29, 97];
    let limit = 100_000_000u64;
    // d1 = ((3 + 11) * 11) = 154, d2 = ((29 + 97) * 3) = 378
    let targets = [(154 + 378, "add"), (378 - 154, "sub"), (154 * 378, "mul")];
    for (target, label) in targets {
        let hits = rebuilder.rebuild(&v_keep, target, limit, 5);
        assert!(
            !hits.is_empty(),
            "expected lateral hit for {label} target {target}"
        );
        assert!(hits.iter().any(|h| h.kind == DeepRebuildKind::Lateral22));
        for h in &hits {
            verify_deep_hit_steps(&v_keep, &h.steps, target, limit, 5);
        }
    }

    // Exact division lateral hit: ((97 + 11) * 29) = 3132, ((3 * 3) + 3) = 12, 3132 / 12 = 261.
    let div_hits = rebuilder.rebuild(&v_keep, 261, limit, 5);
    assert_ne!(div_hits.len(), 0);
    for h in &div_hits {
        verify_deep_hit_steps(&v_keep, &h.steps, 261, limit, 5);
    }

    // Shared F1 diamond saves 1 op: f1 = 11 + 29 = 40; d1 = 40 * 40 = 1600, d2 = 40 + 97 = 137;
    // target = 1600 + 137 = 1737 should be reachable in 4 ops (1 shared F1 + 2 F2 + 1 lateral).
    let shared = rebuilder.rebuild(&v_keep, 1_737, limit, 4);
    assert!(
        shared.iter().any(|h| h.steps.len() <= 4),
        "expected shared-F1 4-op hit for 1737, got {shared:?}"
    );
    for h in &shared {
        verify_deep_hit_steps(&v_keep, &h.steps, 1_737, limit, 4);
    }

    // Tight ceiling: target = 200, v_keep = [10, 2000] would need other = 200 + d or target * d.
    // With limit = 205, (200 * 10 = 2000 > 205) and (200 + 10 = 210 > 205) must never appear.
    let tight_v = [10u64, 21];
    let tight_hits = rebuilder.rebuild(&tight_v, 200, 205, 5);
    for h in &tight_hits {
        verify_deep_hit_steps(&tight_v, &h.steps, 200, 205, 5);
    }
}

#[test]
fn cpu_deep_rebuilder_horner_covers_all_branches_and_tight_limits() {
    let rebuilder = CpuDeepRebuilder::new(DeepRebuildConfig {
        enable_lateral_22: false,
        enable_horner: true,
        ..DeepRebuildConfig::exact_cpu()
    });
    let v_keep = [3u64, 7, 19, 101];
    let limit = 100_000_000u64;

    // Construct s in E1(V_keep): s = 19 + 101 = 120.
    // 3-op and 4-op Horner chains exercising all 6 inverse branches:
    let s = 120u64;
    let y1_add = s + 7; // 127 (inv 0)
    let y2_mul = y1_add * 19; // 2413 (inv 3)
    let t1 = y2_mul + 101; // 2514 (inv 0)

    let y1_sub = s - 3; // 117 (inv 1)
    let y2_div = y1_sub / 3; // 39 (inv 4)
    let t2 = 101 - y2_div; // 62 (inv 2)

    let t3 = (101 - (19 * 3)) + 7; // exercises rev-sub + mul
    let y1_rdiv = 120 / 3; // 40 (inv 4)
    let y2_rsub = 101 - y1_rdiv; // 61 (inv 2)
    let t4 = y2_rsub * 101; // 6161 (inv 3), 4 ops total including s = 19 + 101
    let t5 = ((19u64 * 101) - 7) * 3 - 101; // 5632, exercises sub/mul/sub (4 ops total)

    for target in [t1, t2, t3, t4, t5] {
        let hits = rebuilder.rebuild(&v_keep, target, limit, 4);
        assert!(
            !hits.is_empty(),
            "expected Horner hit <= 4 ops for target {target}"
        );
        assert!(hits.iter().any(|h| h.kind == DeepRebuildKind::Horner));
        for h in &hits {
            verify_deep_hit_steps(&v_keep, &h.steps, target, limit, 4);
        }
    }

    // Tight ceiling: target = 150 with limit = 155 must never emit intermediates > 155.
    let tight_hits = rebuilder.rebuild(&[3u64, 7, 19], 150, 155, 4);
    for h in &tight_hits {
        verify_deep_hit_steps(&[3u64, 7, 19], &h.steps, 150, 155, 4);
    }

    // Subpool selection respects cap and preserves smallest + largest anchors.
    let wide: Vec<u64> = (1..=64)
        .map(|b| (1u64 << (b - 1)).min(1_000_000_000_000))
        .collect();
    let sub = select_rebuild_subpool(&wide, 50_000, 1_000_000_000_000, 12);
    assert!(sub.len() <= 12);
    assert!(sub.contains(&1));
    assert!(sub.contains(&1_000_000_000_000));
}
