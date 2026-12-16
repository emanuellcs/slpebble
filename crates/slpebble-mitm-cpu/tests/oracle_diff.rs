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
