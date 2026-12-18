//! Differential brute-force Depth 1-4 DAG oracle tests, Primitive B/D tests, and boundary checks.

use std::collections::{BTreeMap, HashSet};

use proptest::prelude::*;

use slpebble_core::{Op, checked_apply};
use slpebble_mitm_cpu::{
    FrontierScratch, MitmConfig, TargetScratch, build_frontiers, search_batch,
    search_batch_parallel, search_target,
};

/// True multi-set DAG brute-force oracle computing exact minimum op count for every reachable value
/// in `1..=max_depth` ops from `pool` under `value_limit` (no DAG sharing or collision approximations).
fn brute_force_min_costs(pool: &[u64], value_limit: u64, max_depth: usize) -> BTreeMap<u64, usize> {
    let mut initial: Vec<u64> = pool
        .iter()
        .copied()
        .filter(|&v| v > 0 && v <= value_limit)
        .collect();
    initial.sort_unstable();
    initial.dedup();

    let mut min_cost: BTreeMap<u64, usize> = BTreeMap::new();
    for &val in &initial {
        min_cost.insert(val, 0);
    }

    let mut current_states: HashSet<Vec<u64>> = HashSet::new();
    current_states.insert(initial);

    for depth in 1..=max_depth {
        let mut next_states: HashSet<Vec<u64>> = HashSet::new();
        for state in &current_states {
            let len = state.len();
            for i in 0..len {
                let left = state[i];
                for j in i..len {
                    let right = state[j];
                    for op in [Op::Add, Op::Sub, Op::Mul, Op::Div] {
                        for (op_a, op_b) in if op.is_commutative() || i == j {
                            vec![(left, right)]
                        } else {
                            vec![(left, right), (right, left)]
                        } {
                            if let Some(out) = checked_apply(op, op_a, op_b, value_limit) {
                                min_cost
                                    .entry(out)
                                    .and_modify(|cost| *cost = (*cost).min(depth))
                                    .or_insert(depth);

                                if depth < max_depth && !state.contains(&out) {
                                    let mut next = state.clone();
                                    let pos = next.partition_point(|&x| x < out);
                                    next.insert(pos, out);
                                    next_states.insert(next);
                                }
                            }
                        }
                    }
                }
            }
        }
        current_states = next_states;
    }

    min_cost
}

fn verify_synthesized_path(
    pool: &[u64],
    value_limit: u64,
    target: u64,
    path: &slpebble_mitm_cpu::SynthesizedPath,
) {
    assert_eq!(path.target, target);
    let mut known: HashSet<u64> = pool.iter().copied().collect();
    for step in &path.steps {
        assert!(
            known.contains(&step.left),
            "missing left operand {} in step {step:?} for target {target}",
            step.left
        );
        assert!(
            known.contains(&step.right),
            "missing right operand {} in step {step:?} for target {target}",
            step.right
        );
        assert_eq!(
            checked_apply(step.op, step.left, step.right, value_limit),
            Some(step.out),
            "illegal arithmetic step {step:?} under limit {value_limit}"
        );
        known.insert(step.out);
    }
    assert!(
        known.contains(&target),
        "target {target} not produced by path"
    );
}

#[test]
fn differential_exact_depth_1_to_4_oracle_parity() {
    let cases: &[(&[u64], u64)] = &[
        (&[3, 5], 120),
        (&[2, 7], 110),
        (&[4, 9], 95),
        (&[3, 8, 13], 45),
    ];

    let cfg = MitmConfig::deep_cpu();
    let mut scratch = FrontierScratch::with_capacity(65_536);
    let mut tscratch = TargetScratch::default();

    for &(pool, limit) in cases {
        let oracle = brute_force_min_costs(pool, limit, 4);
        build_frontiers(pool, limit, &mut scratch);

        for (&val, &expected_cost) in &oracle {
            let found = search_target(&scratch, val, &cfg, &mut tscratch).unwrap_or_else(|| {
                panic!("missed reachable target {val} (oracle depth {expected_cost}) for pool {pool:?}, limit {limit}")
            });
            verify_synthesized_path(pool, limit, val, &found);
            assert!(
                found.cost() <= expected_cost,
                "suboptimal cost for {val} in pool {pool:?}, limit {limit}: got {} > oracle {expected_cost}: {:?}",
                found.cost(),
                found.steps
            );
        }

        // Also check sampled unreachable values <= limit to confirm zero false positives.
        let mut false_pos = 0usize;
        for cand in 1..=limit {
            if !oracle.contains_key(&cand)
                && let Some(found) = search_target(&scratch, cand, &cfg, &mut tscratch)
            {
                verify_synthesized_path(pool, limit, cand, &found);
                assert!(
                    found.cost() > 4,
                    "oracle missing <=4 path that solver found for {cand}: {:?}",
                    found.steps
                );
                false_pos += 1;
            }
        }
        let _ = false_pos;
    }
}

#[test]
fn tight_value_limit_blocks_transient_overshoot_and_allows_legal_paths() {
    // Pool [6, 10], target 8 with limit 10: (10 + 6)/2 needs 16 > 10 (illegal),
    // while 10 - 6 = 4, 4 + 4 = 8 takes 2 ops strictly <= 10.
    let pool = [6u64, 10u64];
    let limit = 10u64;
    let oracle = brute_force_min_costs(&pool, limit, 4);
    assert_eq!(oracle.get(&8), Some(&2));

    let mut scratch = FrontierScratch::with_capacity(4_096);
    let mut tscratch = TargetScratch::default();
    build_frontiers(&pool, limit, &mut scratch);

    let cfg = MitmConfig::deep_cpu();
    let path = search_target(&scratch, 8, &cfg, &mut tscratch).expect("legal path <= limit");
    verify_synthesized_path(&pool, limit, 8, &path);
    assert_eq!(path.cost(), 2);

    // Pool [2, 17, 29], target 23: costs 2 ops at limit=46 via (17+29)/2, vs 3 ops at tight limit=29
    // (where 17+29=46 > 29 is illegal, leaving e.g. 17+2=19, 2+2=4, 19+4=23).
    let overshoot_pool = [2u64, 17, 29];
    build_frontiers(&overshoot_pool, 46, &mut scratch);
    let p_loose = search_target(&scratch, 23, &cfg, &mut tscratch).expect("2-op path at limit=46");
    verify_synthesized_path(&overshoot_pool, 46, 23, &p_loose);
    assert_eq!(p_loose.cost(), 2);

    let tight_limit_29 = 29u64;
    let oracle_29 = brute_force_min_costs(&overshoot_pool, tight_limit_29, 4);
    assert_eq!(oracle_29.get(&23), Some(&3));
    build_frontiers(&overshoot_pool, tight_limit_29, &mut scratch);
    let p_tight =
        search_target(&scratch, 23, &cfg, &mut tscratch).expect("legal 3-op path at limit=29");
    verify_synthesized_path(&overshoot_pool, tight_limit_29, 23, &p_tight);
    assert_eq!(p_tight.cost(), 3);

    // Ensure a value that ONLY exists via transient overshoot above value_limit=15 is NOT synthesized
    // using an illegal step. Suppose pool=[7, 9], limit=14, target=12:
    // Legal: 9-7=2, 9+2=11? wait 7+2=9, 9+2=11, 11+2=13; what about (9+7)=16 > 14!
    let tight_pool = [7u64, 9u64];
    let tight_limit = 14u64;
    let tight_oracle = brute_force_min_costs(&tight_pool, tight_limit, 4);
    build_frontiers(&tight_pool, tight_limit, &mut scratch);
    for val in 1..=tight_limit {
        if let Some(found) = search_target(&scratch, val, &cfg, &mut tscratch) {
            verify_synthesized_path(&tight_pool, tight_limit, val, &found);
        } else {
            assert!(!tight_oracle.contains_key(&val));
        }
    }
}

#[test]
fn topologies_3b_3c_4c_diamond_collision_and_primitive_b() {
    let limit = 1_000_000_000_000_000_000u64;
    let cfg = MitmConfig::deep_cpu();
    let mut scratch = FrontierScratch::with_capacity(65_536);
    let mut tscratch = TargetScratch::default();

    // 3B: (a + b)^2 near 10^18 where a = 123_456_789, b = 87_654_321
    // v1 = a + b, v2 = v1 + c? Let's test F2^2 = ((a + b) + c)^2 = 3 ops: (a+b)->+c->sq.
    let a = 123_456_789u64;
    let b = 87_654_321u64;
    let c = 11_111_111u64;
    let pool = [a, b, c, 997u64, 1_009u64];
    build_frontiers(&pool, limit, &mut scratch);

    let f2_sq_root = a + b + c;
    let sq_goal = f2_sq_root * f2_sq_root;
    let sq_path = search_target(&scratch, sq_goal, &cfg, &mut tscratch).expect("find 3B square");
    verify_synthesized_path(&pool, limit, sq_goal, &sq_path);
    assert!(
        sq_path.cost() <= 3,
        "expected <= 3 ops for 3B, got {}",
        sq_path.cost()
    );

    // 3C: ((a + b) + c) * (a + b) = 3 ops
    let shared_goal = f2_sq_root * (a + b);
    let shared_path = search_target(&scratch, shared_goal, &cfg, &mut tscratch).expect("find 3C");
    verify_synthesized_path(&pool, limit, shared_goal, &shared_path);
    assert!(
        shared_path.cost() <= 3,
        "expected <= 3 ops for 3C, got {}",
        shared_path.cost()
    );

    // 4C Diamond: v1 = a + b, v2 = v1 + c, v3 = v1 + 997, target = v2 * v3 (4 ops)
    let diamond_goal = (a + b + c) * (a + b + 997);
    let diamond_path =
        search_target(&scratch, diamond_goal, &cfg, &mut tscratch).expect("find 4C diamond");
    verify_synthesized_path(&pool, limit, diamond_goal, &diamond_path);
    assert!(
        diamond_path.cost() <= 4,
        "expected <= 4 ops for 4C, got {}",
        diamond_path.cost()
    );

    // Primitive B: 5-op product of two independent F2 intermediates ((a+b)+c) * ((a+997)+1009)
    let target_5 = (a + b + c) * (a + 997 + 1_009);
    let p_5 = search_target(&scratch, target_5, &cfg, &mut tscratch)
        .expect("find Primitive B 5-op product");
    verify_synthesized_path(&pool, limit, target_5, &p_5);
    assert!(
        p_5.cost() <= 5,
        "expected <= 5 ops for F2*F2 product, got {}",
        p_5.cost()
    );

    // Explicit F2 duplicate-value collision test for 3C:
    // Pool [2, 3, 6, 7]:
    // F1 contains both x1 = 2*3 = 6? Already in pool, pick pool=[3, 5, 11, 20]:
    // F1 has v1_a = 11 + 5 = 16, v1_b = 20 - 3 = 17.
    // Colliding value Y = 16 + 20 = 36, and Y = 11 * 3 + 3? Let pool=[2, 7, 10, 17]:
    // Let's construct: v1_a = 10 + 2 = 12, v1_b = 7 + 10 = 17 (in pool), try [3, 4, 19, 25]:
    // 3+4=7, 19+3=22 -> 25-3=22! Even simpler: [2, 5, 13, 21]:
    // x1 = 2 + 5 = 7, x2 = 13 + 2 = 15. Y = 7 + 13 = 20 AND Y = 15 + 5 = 20!
    // Target = 20 * 15 = 300 (3 ops via x2=15, Y=15+5=20, 20*15=300; or via x1+13=20 takes 4 ops!).
    let col_pool = [2u64, 5, 13, 21];
    build_frontiers(&col_pool, 10_000, &mut scratch);
    let col_oracle = brute_force_min_costs(&col_pool, 10_000, 3);
    assert_eq!(col_oracle.get(&300), Some(&3));
    let p_col =
        search_target(&scratch, 300, &cfg, &mut tscratch).expect("find 3C despite F2 collision");
    verify_synthesized_path(&col_pool, 10_000, 300, &p_col);
    assert_eq!(
        p_col.cost(),
        3,
        "F2 collision hid shared parent: {:?}",
        p_col.steps
    );
}

#[test]
fn primitive_d_planted_bridge_and_parallel_determinism() {
    // Pool gives bridge b = (101 * 103) + 17 = 10_420 in F2 (2 ops).
    // Three targets share b: t_i = b * p_i + r_i (4 ops each individually, 2 + 3*2 = 8 total via b).
    let pool = [17u64, 101, 103, 1_009, 2_003, 3_001, 7, 11, 13];
    let bridge_b = 101 * 103 + 17;
    let targets = [
        bridge_b * 1_009 + 7,
        bridge_b * 2_003 + 11,
        bridge_b * 3_001 + 13,
    ];
    let limit = 1_000_000_000_000_000_000u64;
    let cfg = MitmConfig::deep_cpu();

    let mut scratch_seq = FrontierScratch::with_capacity(65_536);
    let seq = search_batch(&pool, &targets, limit, &cfg, &mut scratch_seq);

    let mut scratch_par = FrontierScratch::with_capacity(65_536);
    let par = search_batch_parallel(&pool, &targets, limit, &cfg, &mut scratch_par);

    assert_eq!(seq.paths.len(), 3);
    assert_eq!(par.paths, seq.paths);
    assert_eq!(par.bridges, seq.bridges);

    for (idx, path_opt) in seq.paths.iter().enumerate() {
        let path = path_opt.as_ref().expect("target path found");
        verify_synthesized_path(&pool, limit, targets[idx], path);
    }

    let planted = seq
        .bridges
        .iter()
        .find(|vote| vote.value == bridge_b)
        .unwrap_or_else(|| panic!("expected planted bridge {bridge_b} in {:?}", seq.bridges));
    assert_eq!(planted.step_cost, 2);
    assert_eq!(planted.helped_targets.as_slice(), &[0, 1, 2]);
    assert!(planted.net_savings > 0);
}

#[test]
fn max_depth_enforced_and_extra_topologies_verified() {
    let pool = [3u64, 5, 11, 101, 1_009];
    let limit = 1_000_000_000_000_000_000u64;
    let mut scratch = FrontierScratch::with_capacity(65_536);
    let mut tscratch = TargetScratch::default();
    build_frontiers(&pool, limit, &mut scratch);
    scratch.ensure_f2_sorted();

    // Depth-3 target ((101 * 1009 + 11) * 5) must be rejected when max_depth == 2.
    let d3_target = (101 * 1009 + 11) * 5;
    let shallow_cfg = MitmConfig {
        max_depth: 2,
        enable_factorization: true,
        ..MitmConfig::fast_repair()
    };
    assert!(search_target(&scratch, d3_target, &shallow_cfg, &mut tscratch).is_none());

    // Sorted-F2 nearest-product topology: t = X * p + rem where p and rem are distinct unshared F2s.
    let f2_p = (1_009 + 3) * 5; // 2 ops
    let f2_r = (11 + 5) * 3; // 2 ops
    let np_target = 101 * f2_p + f2_r;
    let deep = MitmConfig::deep_cpu();
    let p_np = search_target(&scratch, np_target, &deep, &mut tscratch)
        .expect("sorted-F2 nearest-product found");
    verify_synthesized_path(&pool, limit, np_target, &p_np);
    assert!(p_np.cost() <= 6);

    // Extra topologies in deep_cpu must solve F2 +- F2 (5 ops) and near-cube (<= 7 ops).
    let f2_a = (101 * 1009) + 11; // F2 (2 ops)
    let f2_b = (1009 + 3) * 5; // F2 (2 ops)
    let target_f2_sum = f2_a + f2_b;
    let p_sum =
        search_target(&scratch, target_f2_sum, &deep, &mut tscratch).expect("F2 + F2 found");
    verify_synthesized_path(&pool, limit, target_f2_sum, &p_sum);
    assert!(p_sum.cost() <= 5);

    // Near-cube: c = 101*101 = 10201 (F1, 1 op), c^3 + 11.
    let c = 101u64 * 101;
    let near_cube = c * c * c + 11;
    let p_cube = search_target(&scratch, near_cube, &deep, &mut tscratch).expect("near-cube found");
    verify_synthesized_path(&pool, limit, near_cube, &p_cube);
    assert!(p_cube.cost() <= 7);

    // Balanced b1_buf: lots of small exact divisors (powers of 2) plus a composite t + p target.
    let div_pool = [
        2u64, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 10_007, 10_009,
    ];
    let mut div_scratch = FrontierScratch::with_capacity(65_536);
    build_frontiers(&div_pool, limit, &mut div_scratch);
    let comp_shift = 10_007u64 * 10_009 - 2; // cand = target + 2 = 10_007 * 10_009
    let cap_cfg = MitmConfig {
        max_depth: 5,
        exact_depth4: false,
        max_b1_factorizations: 10,
        ..MitmConfig::fast_repair()
    };
    let p_shift = search_target(&div_scratch, comp_shift, &cap_cfg, &mut tscratch)
        .expect("balanced b1_buf reaches t + p");
    verify_synthesized_path(&div_pool, limit, comp_shift, &p_shift);

    // SplitMixU64Hasher mixes tuples rather than overwriting previous state.
    {
        use core::hash::BuildHasher;
        let bh = slpebble_mitm_cpu::U64BuildHasher::default();
        assert_ne!(bh.hash_one((11u64, 42u64)), bh.hash_one((22u64, 42u64)));
    }

    // Convergent topology: target = (p * x + err) / q with x in pool, p,q,err in F0..F2.
    // Using p = 1009, x = 101, q = 3, err = 5 => (1009*101 + 5) = 101_914 (not div by 3; +2 = 101_916 = 3 * 33_972).
    let conv_pool = [3u64, 5, 11, 101, 1_009];
    let mut conv_scratch = FrontierScratch::with_capacity(65_536);
    build_frontiers(&conv_pool, limit, &mut conv_scratch);
    conv_scratch.ensure_f2_sorted();
    // 11 * 1009 = 11099; + 101 = 11200 (not F2: (1009*11)+5 = 11104); try (101*1009 + 3) = 101_912? Div by 3 no:
    // Let x = 1009, p = 101*3 = 303 (F1), q = 5 (F0), err = 3 (F0): p*x + err = 303*1009 + 3 = 305_730 -> /5 = 61_146.
    // Wait: 61_146 / 1009 = 60.60059 -> convergent 303/5 has err = |5*61146 - 303*1009| = 3!
    let conv_target = (303u64 * 1_009 + 3) / 5;
    let p_conv = search_target(&conv_scratch, conv_target, &deep, &mut tscratch)
        .expect("convergent topology path found");
    verify_synthesized_path(&conv_pool, limit, conv_target, &p_conv);
    assert!(p_conv.cost() <= 6);

    // Sieved t +- c topology with completely 31-smooth cand (cofac == 1) after subtracting 1.
    // shifted = 2^6 * 3^3 * 5^2 * 7 * 11 * 13 * 17 * 19 = 1_470_268_800 * 11 * 13? Keep in F2*F2:
    // Let d1 = 2*3*5*7*11 = 2310, d2 = 13*17*19*23 = 96577 -> build small smooth pool where d1, d2 in F2:
    // Easier: shifted = 2*3*5*7*11*13*17*19*23 = 223_092_870 -> target = shifted + 1 (if factors in F2).
    // Even cleaner: shifted = (11 * 13) * (17 * 19 * 2) = 143 * 646 = 92_378? Actually cofac <= cand/10 holds for
    // 2^8 * 3^3 * 5 * 7 * ... Let's make 11*13*... wait: pool = [2, 3, 5, 7, 11, 29],
    // d1 = 2^3 * 3 * 5 = 120 (not 2 ops), F2 has (2*5)*(29) = 290 and (3*7)*11 = 231 -> 290*231 = 66_990 (cofac=77<=6699).
    // Or completely 31-smooth: d1 = (2*7)*3 = 42, d2 = (5*11)*29? Wait 5*11=55, 55*7=385 -> 42*385 = 16_170, + 1!
    // Wait: test cofac==1 specifically with cand = 2*3*5*7*11*13... wait F2 can hold d1 = (2*101)=202? Then cofac!=1.
    // What if d1 = 16*3 = 48? Pool = [2, 3, 5, 7, 16, 17], F2 has d1=(16+2)*3=54 (31-smooth!) and d2=(5*7)*17=595, product = 32_130, +1 = 32_131!
    let sm_pool = [1u64, 2, 3, 5, 7, 16, 17];
    let mut sm_scratch = FrontierScratch::with_capacity(65_536);
    build_frontiers(&sm_pool, limit, &mut sm_scratch);
    sm_scratch.ensure_f2_sorted();
    let sm_shifted = 54u64 * 595; // 2*3^3*5*7*17 -> completely 31-smooth (cofac == 1)!
    let p_smooth = search_target(&sm_scratch, sm_shifted + 1, &deep, &mut tscratch)
        .expect("sieved 31-smooth t - 1 found");
    verify_synthesized_path(&sm_pool, limit, sm_shifted + 1, &p_smooth);

    // Primitive D bridge harvesting even when all batch targets are unreached (max_depth = 1).
    let b_pool = [3u64, 101, 103, 1_009, 2_003];
    let bridge = 101u64 * 103; // F1 (1 op)
    let unreached_targets = [
        bridge * 1_009 + 101 * 1009, // >= 3 steps
        bridge * 2_003 + 103 * 2003,
    ];
    let shallow_bridge_cfg = MitmConfig {
        max_depth: 1,
        exact_depth4: false,
        enable_factorization: false,
        enable_bridges: true,
        max_bridges: 8,
        keep_alt_paths: 1,
        enable_extra_topologies: false,
        ..MitmConfig::fast_repair()
    };
    let mut b_scratch = FrontierScratch::with_capacity(16_384);
    let batch_unreached = search_batch(
        &b_pool,
        &unreached_targets,
        limit,
        &shallow_bridge_cfg,
        &mut b_scratch,
    );
    assert!(batch_unreached.paths.iter().all(Option::is_none));
    // Verify with unreached targets directly 1-2 ops from an F1 bridge while max_depth == 0:
    let b_only_pool = [17u64, 101, 103, 1_009, 2_003, 3_001];
    let f1_b = 101u64 * 103;
    let b_targets = [f1_b * 1_009 + 17, f1_b * 2_003 + 17, f1_b * 3_001 + 17];
    let zero_depth_cfg = MitmConfig {
        max_depth: 0,
        exact_depth4: false,
        enable_factorization: false,
        enable_bridges: true,
        max_bridges: 8,
        keep_alt_paths: 1,
        enable_extra_topologies: false,
        ..MitmConfig::fast_repair()
    };
    let res_unreached = search_batch(
        &b_only_pool,
        &b_targets,
        limit,
        &zero_depth_cfg,
        &mut b_scratch,
    );
    assert!(res_unreached.paths.iter().all(Option::is_none));
    assert!(
        res_unreached.bridges.iter().any(|v| v.value == f1_b),
        "expected unreached batch to still discover F1 bridge {f1_b}: {:?}",
        res_unreached.bridges
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn proptest_mitm_paths_always_legal_within_value_limit(
        pool in prop::collection::vec(1u64..=120, 2..=4),
        limit in 10u64..=500,
        target_seed in 1u64..=500,
    ) {
        let mut scratch = FrontierScratch::with_capacity(16_384);
        let mut tscratch = TargetScratch::default();
        build_frontiers(&pool, limit, &mut scratch);
        let cfg = MitmConfig::deep_cpu();
        let target = ((target_seed - 1) % limit) + 1;
        if let Some(path) = search_target(&scratch, target, &cfg, &mut tscratch) {
            verify_synthesized_path(&pool, limit, target, &path);
        }
    }
}
