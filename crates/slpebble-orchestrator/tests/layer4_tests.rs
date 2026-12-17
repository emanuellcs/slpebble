//! Layer 4 unit and property tests covering lower-bound admissibility, Gamma-Poisson bandit
//! parameterization, delayed provenance credit attribution, preconditions, and within-family calibration.

use hashbrown::HashMap;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Gamma};
use rand_xoshiro::Xoshiro256PlusPlus;
use slpebble_core::{
    Instruction, LinearProgram, Op, Puzzle, Reg, ValueDag, checked_apply, verify_program,
};
use slpebble_orchestrator::bandit::{
    canonical_edge_key, record_dag_edge_origins, split_delayed_credit,
};
use slpebble_orchestrator::bounds::{ClusterFeature, PuzzleFeatures};
use slpebble_orchestrator::calibrate::CalibrateRow;
use slpebble_orchestrator::{
    ArmKind, ArmState, OPERATOR_VERSION, PuzzlePrecond, check_precondition, compute_hard_lb,
    fit_within_family_artifact, predict_ach_floor,
};

#[test]
fn compute_hard_lb_is_admissible_across_200_random_programs_and_special_cases() {
    // 1. Pre-covered targets and duplicate starts.
    let p_pre = Puzzle {
        id: "pre".to_owned(),
        starting_values: vec![5, 5, 10],
        targets: vec![5, 10, 10],
        value_limit: 100,
        registers: 48,
    };
    assert_eq!(compute_hard_lb(&p_pre, 0), 0);

    // 2. Reachable in 1 step -> h3 does NOT wrongly add +1.
    let p_one = Puzzle {
        id: "one".to_owned(),
        starting_values: vec![2, 3],
        targets: vec![6, 12],
        value_limit: 100,
        registers: 48,
    };
    assert_eq!(compute_hard_lb(&p_one, 0), 2);

    // 3. Single target unreachable in <= 2 steps -> certified >= 3.
    let p_three = Puzzle {
        id: "three".to_owned(),
        starting_values: vec![2],
        targets: vec![19],
        value_limit: 100,
        registers: 48,
    };
    // F1({2}) = {1, 4}; 2-step closure from {1,2,4}: max <= 16, none equals 19.
    assert_eq!(compute_hard_lb(&p_three, 0), 3);

    // 4. Squaring horizon envelope: starting 2 -> 4 -> 16 -> 256 -> 65536 (4 steps) for 1 target.
    let p_sq = Puzzle {
        id: "sq".to_owned(),
        starting_values: vec![2],
        targets: vec![50_000],
        value_limit: 100_000,
        registers: 48,
    };
    assert_eq!(compute_hard_lb(&p_sq, 0), 4);

    // 5. 240 randomly generated valid SLPs checked for strict lb <= actual instruction count.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xB0AD_5000);
    for round in 0..240 {
        let n_start = rng.random_range(1usize..=6);
        let value_limit = 10_000_000u64;
        let mut regs = vec![0u64; 48];
        let mut starts = Vec::with_capacity(n_start);
        for (i, slot) in regs.iter_mut().take(n_start).enumerate() {
            let v = if i == 0 && rng.random_bool(0.4) {
                starts.first().copied().unwrap_or(2)
            } else {
                rng.random_range(1u64..=100)
            };
            *slot = v;
            starts.push(v);
        }
        let mut live_count = n_start;
        let mut insts = Vec::new();
        let num_steps = rng.random_range(1usize..=16);
        let mut pool = starts.clone();

        for _ in 0..num_steps {
            let ra = rng.random_range(0..live_count);
            let rb = rng.random_range(0..live_count);
            let op = match rng.random_range(0u8..4) {
                0 => Op::Add,
                1 => Op::Mul,
                2 => Op::Sub,
                _ => Op::Div,
            };
            if let Some(out) = checked_apply(op, regs[ra], regs[rb], value_limit) {
                let rd = if live_count < 48 && rng.random_bool(0.75) {
                    let idx = live_count;
                    live_count += 1;
                    idx
                } else {
                    rng.random_range(0..live_count)
                };
                regs[rd] = out;
                pool.push(out);
                insts.push(Instruction::new(
                    op,
                    Reg::new(ra as u8).unwrap(),
                    Reg::new(rb as u8).unwrap(),
                    Reg::new(rd as u8).unwrap(),
                ));
            }
        }
        if insts.is_empty() {
            continue;
        }
        let n_targets = rng.random_range(1usize..=pool.len().min(6));
        let mut targets = Vec::with_capacity(n_targets);
        for _ in 0..n_targets {
            targets.push(pool[rng.random_range(0..pool.len())]);
        }
        let puzzle = Puzzle {
            id: format!("rand_{round}"),
            starting_values: starts,
            targets,
            value_limit,
            registers: 48,
        };
        let prog = LinearProgram::new(insts);
        verify_program(&puzzle, &prog).expect("generated program valid");
        let lb = compute_hard_lb(&puzzle, 0);
        assert!(
            lb <= prog.len(),
            "inadmissible hard_lb={lb} > len={} on round {round}",
            prog.len()
        );
    }
}

#[test]
fn gamma_parameterization_matches_rate_inverse_scale_over_50k_samples() {
    let alpha = 3.5f64;
    let beta = 2.0f64;
    let gamma = Gamma::new(alpha, 1.0 / beta).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x6A33_A123);

    let n = 50_000usize;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for _ in 0..n {
        let x = gamma.sample(&mut rng);
        sum += x;
        sum_sq += x * x;
    }
    let mean = sum / (n as f64);
    let var = sum_sq / (n as f64) - mean * mean;
    let expected_mean = alpha / beta;
    let expected_var = alpha / (beta * beta);

    assert!(
        (mean - expected_mean).abs() / expected_mean < 0.02,
        "gamma mean {mean} vs expected {expected_mean} (rate parameterization bug?)"
    );
    assert!(
        (var - expected_var).abs() / expected_var < 0.05,
        "gamma var {var} vs expected {expected_var}"
    );
}

#[test]
fn delayed_credit_splitting_conserves_total_and_credits_contributing_edges() {
    let puzzle = Puzzle {
        id: "credit".to_owned(),
        starting_values: vec![2, 3],
        targets: vec![19],
        value_limit: 1_000,
        registers: 48,
    };
    let (mut dag, roots) = ValueDag::with_roots(&puzzle);
    let n2 = roots[&2];
    let n3 = roots[&3];
    let n5 = dag.push_op(5, Op::Add, n2, n3);
    let n15 = dag.push_op(15, Op::Mul, n3, n5);
    let n4 = dag.push_op(4, Op::Mul, n2, n2);
    let n19 = dag.push_op(19, Op::Add, n15, n4);

    let _ = n19;
    let mut origins: HashMap<(Op, u64, u64, u64), ArmKind> = HashMap::new();
    origins.insert(canonical_edge_key(Op::Add, 2, 3, 5), ArmKind::LnsCone);
    origins.insert(canonical_edge_key(Op::Mul, 5, 3, 15), ArmKind::AffineScan);
    origins.insert(canonical_edge_key(Op::Mul, 2, 2, 4), ArmKind::LnsCone);

    let credits = split_delayed_credit(10, ArmKind::Recombine, &dag, &origins);
    let total: f64 = credits.iter().map(|(_, s)| *s).sum();
    assert!((total - 10.0).abs() < 1e-12);

    let map: HashMap<ArmKind, f64> = credits.into_iter().collect();
    // Winner gets 50% (5.0); 3 non-winner edges matched: 2 LnsCone, 1 AffineScan.
    assert!((map[&ArmKind::Recombine] - 5.0).abs() < 1e-12);
    assert!((map[&ArmKind::LnsCone] - 5.0 * (2.0 / 3.0)).abs() < 1e-12);
    assert!((map[&ArmKind::AffineScan] - 5.0 * (1.0 / 3.0)).abs() < 1e-12);

    // Unattributed DAG gives 100% directly to winner.
    let empty_origins = HashMap::new();
    let fallback = split_delayed_credit(6, ArmKind::Recombine, &dag, &empty_origins);
    assert_eq!(fallback, vec![(ArmKind::Recombine, 6.0)]);

    // Recording respects cap cleanly.
    let mut capped = HashMap::new();
    record_dag_edge_origins(&dag, ArmKind::LnsHub, &mut capped, 2);
    assert_eq!(capped.len(), 2);
}

#[test]
fn preconditions_freshness_reheating_and_version_reset_behave_correctly() {
    // At hard_lb, every arm must be gated off.
    let at_lb = PuzzlePrecond {
        bkp_ops: 12,
        hard_lb: 12,
        elite_count: 10,
        bridge_count: 20,
        is_tiny: false,
        has_novel_since_recombine: true,
    };
    for arm in ArmKind::ALL {
        assert!(!check_precondition(arm, &at_lb));
    }

    // Recombine requires >= 2 elites AND novelty since last recombine AND !is_tiny.
    let one_elite = PuzzlePrecond {
        bkp_ops: 50,
        hard_lb: 20,
        elite_count: 1,
        bridge_count: 0,
        is_tiny: false,
        has_novel_since_recombine: true,
    };
    assert!(!check_precondition(ArmKind::Recombine, &one_elite));
    assert!(check_precondition(ArmKind::LnsCone, &one_elite));

    let no_novelty = PuzzlePrecond {
        bkp_ops: 50,
        hard_lb: 20,
        elite_count: 5,
        bridge_count: 10,
        is_tiny: false,
        has_novel_since_recombine: false,
    };
    assert!(!check_precondition(ArmKind::Recombine, &no_novelty));

    // Tiny instances allow ConstructReseed when above LB, while gating Lns/AffineScan/Recombine.
    let tiny_subopt = PuzzlePrecond {
        bkp_ops: 5,
        hard_lb: 3,
        elite_count: 2,
        bridge_count: 0,
        is_tiny: true,
        has_novel_since_recombine: true,
    };
    assert!(check_precondition(ArmKind::ConstructReseed, &tiny_subopt));
    assert!(!check_precondition(ArmKind::LnsCone, &tiny_subopt));
    assert!(!check_precondition(ArmKind::AffineScan, &tiny_subopt));

    // Freshness reheating lifts mean Thompson score over stale arm.
    let stale = ArmState {
        alpha: 2.0,
        beta: 4.0,
        alpha_floor: 0.5,
        beta_0: 1.0,
        freshness: 0.0,
        last_spent_quanta: 0.0,
        operator_version: OPERATOR_VERSION,
    };
    let mut reheated = stale;
    reheated.reheat(1.5, 10.0);
    assert!(reheated.freshness > stale.freshness);

    let mut rng_a = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut rng_b = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut sum_stale = 0.0;
    let mut sum_reheat = 0.0;
    for _ in 0..2_000 {
        sum_stale += stale.sample_score(&mut rng_a, 10.0, 4.0, 0.5, 8.0);
        sum_reheat += reheated.sample_score(&mut rng_b, 10.0, 4.0, 0.5, 8.0);
    }
    assert!(sum_reheat > sum_stale * 1.4);

    // Operator version bump resets stale posteriors back to prior floors.
    let mut old = ArmState {
        alpha: 25.0,
        beta: 120.0,
        alpha_floor: 0.4,
        beta_0: 1.5,
        freshness: 0.05,
        last_spent_quanta: 99.0,
        operator_version: OPERATOR_VERSION - 1,
    };
    assert!(old.maybe_reset_for_version(OPERATOR_VERSION));
    assert!((old.alpha - 0.4).abs() < 1e-12);
    assert!((old.beta - 1.5).abs() < 1e-12);
    assert_eq!(old.operator_version, OPERATOR_VERSION);
    assert!(!old.maybe_reset_for_version(OPERATOR_VERSION));
}

#[test]
fn within_family_quantile_regression_is_isolated_across_families_and_monotone() {
    let make_row =
        |fam: &str, n_req: usize, mean_bits: f64, rank: usize, ops: usize| CalibrateRow {
            family: fam.to_owned(),
            features: PuzzleFeatures {
                class_tag: fam.to_owned(),
                n_req,
                n_start: 4,
                mean_bits,
                max_bits: mean_bits,
                coprime_rank: rank,
                edge_density: 0.1,
                smooth_frac: 0.2,
                is_tight: false,
                is_tiny: fam == "tiny",
                clusters: Vec::new(),
            },
            hard_lb: n_req,
            observed_ops: ops,
            provenance: "lns_cone".to_owned(),
        };

    let base_rows = vec![
        make_row("independent", 8, 20.0, 8, 35),
        make_row("independent", 16, 40.0, 16, 110),
        make_row("independent", 32, 55.0, 32, 320),
        make_row("independent", 40, 58.0, 40, 440),
        make_row("shared", 10, 30.0, 3, 28),
        make_row("shared", 20, 45.0, 4, 65),
    ];

    // Duplicate `shared` 10x and corrupt its observed_ops: `independent` weights must NOT change by 1 bit.
    let mut skewed_rows = base_rows.clone();
    for _ in 0..10 {
        skewed_rows.push(make_row("shared", 20, 45.0, 4, 900));
        skewed_rows.push(make_row("multiplicative", 12, 50.0, 5, 180));
    }

    let art_base = fit_within_family_artifact(&base_rows, 0.10);
    let art_skew = fit_within_family_artifact(&skewed_rows, 0.10);
    assert_eq!(
        art_base.family_models["independent"],
        art_skew.family_models["independent"]
    );
    assert_eq!(
        art_base.operator_priors["independent"],
        art_skew.operator_priors["independent"]
    );

    // Non-negativity guarantees monotonicity in `n_req`, `mean_bits`, `coprime_rank` and `>= hard_lb`.
    let w = &art_base.family_models["independent"];
    assert!(w.weights.iter().all(|&x| x >= 0.0));

    let f_small = PuzzleFeatures {
        class_tag: "independent".to_owned(),
        n_req: 12,
        n_start: 4,
        mean_bits: 30.0,
        max_bits: 32.0,
        coprime_rank: 12,
        edge_density: 0.0,
        smooth_frac: 0.1,
        is_tight: false,
        is_tiny: false,
        clusters: Vec::new(),
    };
    let f_big = PuzzleFeatures {
        n_req: 28,
        mean_bits: 54.0,
        max_bits: 58.0,
        coprime_rank: 28,
        ..f_small.clone()
    };
    let pred_small = predict_ach_floor(&art_base, &f_small, 12);
    let pred_big = predict_ach_floor(&art_base, &f_big, 28);
    assert!(pred_small >= 12.0);
    assert!(pred_big >= pred_small);

    // Mixed cluster-additive path combines sub-cluster floors cleanly >= hard_lb.
    let f_mixed = PuzzleFeatures {
        class_tag: "mixed".to_owned(),
        n_req: 30,
        n_start: 4,
        mean_bits: 40.0,
        max_bits: 50.0,
        coprime_rank: 15,
        edge_density: 0.2,
        smooth_frac: 0.4,
        is_tight: false,
        is_tiny: false,
        clusters: vec![
            ClusterFeature {
                kind: "shared".to_owned(),
                count: 15,
                mean_bits: 35.0,
            },
            ClusterFeature {
                kind: "independent".to_owned(),
                count: 15,
                mean_bits: 45.0,
            },
        ],
    };
    assert!(predict_ach_floor(&art_base, &f_mixed, 30) >= 30.0);
}
