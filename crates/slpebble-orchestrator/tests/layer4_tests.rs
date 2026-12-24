//! Layer 4 unit and property tests covering lower-bound admissibility, Gamma-Poisson bandit
//! parameterization, delayed provenance credit attribution, preconditions, and within-family calibration.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use hashbrown::HashMap;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Gamma};
use rand_xoshiro::Xoshiro256PlusPlus;
use slpebble_core::{
    CandidateDag, Instruction, LinearProgram, Op, Puzzle, Reg, ValueDag, checked_apply,
    lift_program_to_dag, verify_program,
};
use slpebble_orchestrator::bandit::{
    canonical_edge_key, record_dag_edge_origins, seed_baseline_edges, split_delayed_credit,
};
use slpebble_orchestrator::bounds::{ClusterFeature, PuzzleFeatures};
use slpebble_orchestrator::calibrate::CalibrateRow;
use slpebble_orchestrator::{
    ArmKind, ArmState, CampaignConfig, OPERATOR_VERSION, PuzzleBucket, PuzzlePrecond,
    TriwalkPartitionConfig, check_precondition, compute_hard_lb, fit_within_family_artifact,
    load_candidates_for_puzzle, predict_ach_floor, run_campaign, triwalk_store_partition,
};
use slpebble_pebble::schedule_tier1a;
use slpebble_store::Store;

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
    let mut origins: HashMap<(Op, u64, u64, u64), Option<ArmKind>> = HashMap::new();
    origins.insert(canonical_edge_key(Op::Add, 2, 3, 5), Some(ArmKind::LnsCone));
    origins.insert(
        canonical_edge_key(Op::Mul, 5, 3, 15),
        Some(ArmKind::AffineScan),
    );
    origins.insert(canonical_edge_key(Op::Mul, 2, 2, 4), Some(ArmKind::LnsCone));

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
        peak_regs: 10,
        elite_count: 10,
        bridge_count: 20,
        is_tiny: false,
        has_novel_since_recombine: true,
        has_novel_since_mc_split: true,
    };
    for arm in ArmKind::ALL {
        assert!(!check_precondition(arm, &at_lb));
    }

    // Recombine and McSplit require >= 2 elites AND novelty AND !is_tiny.
    let one_elite = PuzzlePrecond {
        bkp_ops: 50,
        hard_lb: 20,
        peak_regs: 20,
        elite_count: 1,
        bridge_count: 0,
        is_tiny: false,
        has_novel_since_recombine: true,
        has_novel_since_mc_split: true,
    };
    assert!(!check_precondition(ArmKind::Recombine, &one_elite));
    assert!(!check_precondition(ArmKind::McSplit, &one_elite));
    assert!(check_precondition(ArmKind::LnsCone, &one_elite));
    assert!(check_precondition(ArmKind::Triwalk, &one_elite));
    assert!(!check_precondition(ArmKind::TriwalkRegAware, &one_elite));

    let no_novelty = PuzzlePrecond {
        bkp_ops: 50,
        hard_lb: 20,
        peak_regs: 44,
        elite_count: 5,
        bridge_count: 10,
        is_tiny: false,
        has_novel_since_recombine: false,
        has_novel_since_mc_split: false,
    };
    assert!(!check_precondition(ArmKind::Recombine, &no_novelty));
    assert!(!check_precondition(ArmKind::McSplit, &no_novelty));
    assert!(check_precondition(ArmKind::TriwalkRegAware, &no_novelty));

    // Tiny instances allow ConstructReseed when above LB, while gating Lns/AffineScan/Recombine/Triwalk.
    let tiny_subopt = PuzzlePrecond {
        bkp_ops: 5,
        hard_lb: 3,
        peak_regs: 3,
        elite_count: 2,
        bridge_count: 0,
        is_tiny: true,
        has_novel_since_recombine: true,
        has_novel_since_mc_split: true,
    };
    assert!(check_precondition(ArmKind::ConstructReseed, &tiny_subopt));
    assert!(!check_precondition(ArmKind::LnsCone, &tiny_subopt));
    assert!(!check_precondition(ArmKind::AffineScan, &tiny_subopt));
    assert!(!check_precondition(ArmKind::DeepRebuild, &tiny_subopt));

    // Freshness reheating lifts mean Thompson score without overwriting last_spent_quanta.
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
    assert!((reheated.last_spent_quanta - stale.last_spent_quanta).abs() < 1e-12);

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

    // Splitting a sub-cluster into singletons of identical bit width must leave
    // the weighted mixed-puzzle prediction invariant (no intercept/mean_bits inflation).
    let f_grouped = PuzzleFeatures {
        clusters: vec![
            ClusterFeature {
                kind: "shared".to_owned(),
                count: 10,
                mean_bits: 35.0,
            },
            ClusterFeature {
                kind: "independent".to_owned(),
                count: 20,
                mean_bits: 50.0,
            },
        ],
        ..f_mixed.clone()
    };
    let mut split_clusters = vec![ClusterFeature {
        kind: "shared".to_owned(),
        count: 10,
        mean_bits: 35.0,
    }];
    for _ in 0..20 {
        split_clusters.push(ClusterFeature {
            kind: "independent".to_owned(),
            count: 1,
            mean_bits: 50.0,
        });
    }
    let f_split = PuzzleFeatures {
        clusters: split_clusters,
        ..f_mixed
    };
    let pred_grouped = predict_ach_floor(&art_base, &f_grouped, 30);
    let pred_split = predict_ach_floor(&art_base, &f_split, 30);
    assert!(
        (pred_grouped - pred_split).abs() < 1e-9,
        "mixed split mismatch: grouped={pred_grouped} split={pred_split}"
    );
}

fn unique_test_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("slpebble_l4_{tag}_{}_{}", std::process::id(), id));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn compute_hard_lb_hdmin_and_general_f2_bounds() {
    // Upper bound safety on squaring chain S0={2}, T={4, 65536}.
    let p_sq = Puzzle {
        id: "sq_dmin".to_owned(),
        starting_values: vec![2],
        targets: vec![4, 65_536],
        value_limit: 1_000_000,
        registers: 48,
    };
    assert!(compute_hard_lb(&p_sq, 0) <= 4);

    // h_dmin strictly tightens beyond h2 and old h3: S0={2}, T={65536, 65537}.
    let p_hdmin = Puzzle {
        id: "hdmin_tight".to_owned(),
        starting_values: vec![2],
        targets: vec![65_536, 65_537],
        value_limit: 1_000_000,
        registers: 48,
    };
    assert_eq!(compute_hard_lb(&p_hdmin, 0), 5);

    // General F2 bound h1 + 2 for h1 >= 2: S0={3}, T={19, 23} -> h1=2, h2=2, h_dmin=3, F2 gives 4.
    let p_f2 = Puzzle {
        id: "f2_multi".to_owned(),
        starting_values: vec![3],
        targets: vec![19, 23],
        value_limit: 1_000,
        registers: 48,
    };
    assert_eq!(compute_hard_lb(&p_f2, 0), 4);
}

#[test]
fn load_candidates_sorts_before_dedup_orders_best_first_and_keeps_bkp() {
    let dir = unique_test_dir("load_cands");
    let db_path = dir.join("test.db");
    let mut store = Store::open(&db_path).unwrap();

    let puzzle = Puzzle {
        id: "p_load".to_owned(),
        starting_values: vec![2, 3],
        targets: vec![18],
        value_limit: 1_000,
        registers: 48,
    };
    store.upsert_puzzle(&puzzle, 1).unwrap();

    // Non-canonical 3-op BKP containing a dead intermediate op (4 = 2 + 2) plus 6 = 2*3, 18 = 6*3.
    let prog_bkp = LinearProgram::new(vec![
        Instruction {
            op: Op::Add,
            a: Reg::new(0).unwrap(),
            b: Reg::new(0).unwrap(),
            dst: Reg::new(2).unwrap(),
        },
        Instruction {
            op: Op::Mul,
            a: Reg::new(0).unwrap(),
            b: Reg::new(1).unwrap(),
            dst: Reg::new(3).unwrap(),
        },
        Instruction {
            op: Op::Mul,
            a: Reg::new(3).unwrap(),
            b: Reg::new(1).unwrap(),
            dst: Reg::new(4).unwrap(),
        },
    ]);
    verify_program(&puzzle, &prog_bkp).unwrap();
    let dag_bkp = lift_program_to_dag(&puzzle, &prog_bkp).unwrap();
    let bkp_cand = CandidateDag {
        dag: dag_bkp.clone(),
        program: prog_bkp.clone(),
        peak_regs: 5,
        provenance: "bkp_init".to_owned(),
        discovery_cost_sec: 0.0,
    };
    assert!(store.promote_bkp(&puzzle, &bkp_cand).unwrap());

    // Build a shorter 2-op elite so SQLite returns [e_short (2), e_dup_bkp (3)], while loader has
    // [BKP (3, hash_bkp), e_short (2, hash_short), e_dup_bkp (3, hash_bkp)] before sort-before-dedup!
    let (mut dag_short, map_s) = ValueDag::with_roots(&puzzle);
    let n6 = dag_short.push_op(6, Op::Mul, map_s[&2], map_s[&3]);
    let _n18 = dag_short.push_op(18, Op::Mul, n6, map_s[&3]);
    let Ok(slpebble_pebble::PebbleResult::Feasible {
        program: prog_short,
        peak_regs: peak_short,
    }) = schedule_tier1a(&puzzle, &dag_short)
    else {
        panic!("expected feasible short elite");
    };
    let short_cand = CandidateDag {
        dag: dag_short,
        program: prog_short.clone(),
        peak_regs: peak_short,
        provenance: "short".to_owned(),
        discovery_cost_sec: 0.0,
    };
    let dup_cand = CandidateDag {
        dag: dag_bkp,
        program: prog_bkp,
        peak_regs: 4,
        provenance: "dup_bkp".to_owned(),
        discovery_cost_sec: 0.0,
    };
    store.insert_elite(&puzzle.id, &short_cand, None).unwrap();
    store.insert_elite(&puzzle.id, &dup_cand, None).unwrap();
    // Wait until now: `promote_bkp` had len 3 and did NOT rewrite `dag_bkp`? Check sort-before-dedup:
    let (cands, _bridges, inc_ops, _) = load_candidates_for_puzzle(&store, &puzzle, 8).unwrap();
    assert_eq!(inc_ops, 3);
    assert_eq!(
        cands.len(),
        2,
        "duplicate (edge_hash, op_count) must collapse even when non-adjacent"
    );
    assert_eq!(cands[0].program.len(), prog_short.len());
    assert_eq!(
        cands[1].program.len(),
        3,
        "BKP must not be unguardedly canonicalized"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn run_campaign_stop_drain_and_background_export_staging_cleanup() {
    let dir = unique_test_dir("campaign_bg");
    let db_path = dir.join("camp.db");
    let mut store = Store::open(&db_path).unwrap();

    // 105 puzzles (= 7 * 15) exceeding scan_count=96 to exercise coprime_stride + cancel + bg export.
    let mut csv_buf = String::from("id,starting_values,targets,value_limit\n");
    for i in 0..105usize {
        let id = format!("p_{i:03}");
        let p = Puzzle {
            id: id.clone(),
            starting_values: vec![2, 3],
            targets: vec![12],
            value_limit: 500,
            registers: 48,
        };
        store.upsert_puzzle(&p, 2).unwrap();
        let (mut dag3, m3) = ValueDag::with_roots(&p);
        let n4 = dag3.push_op(4, Op::Add, m3[&2], m3[&2]);
        let n6b = dag3.push_op(6, Op::Add, n4, m3[&2]);
        let _n12 = dag3.push_op(12, Op::Add, n6b, n6b);
        let Ok(slpebble_pebble::PebbleResult::Feasible { program, peak_regs }) =
            schedule_tier1a(&p, &dag3)
        else {
            panic!("feasible init");
        };
        store
            .promote_bkp(
                &p,
                &CandidateDag {
                    dag: dag3,
                    program,
                    peak_regs,
                    provenance: "init".to_owned(),
                    discovery_cost_sec: 0.0,
                },
            )
            .unwrap();
        let _ = writeln!(csv_buf, "{id},\"[2, 3]\",\"[12]\",500");
    }
    let puz_csv = dir.join("puzzles.csv");
    fs::write(&puz_csv, csv_buf).unwrap();

    // Part A: Failing external verifier cleans up all `.staging.*` files and leaves `export_path` absent.
    let bad_export = dir.join("bad_sub.csv");
    let cfg_bad = CampaignConfig {
        practice: false,
        duration_secs: 2.0,
        fast_workers: 2,
        heavy_workers: 0,
        gpu_workers: 0,
        solver_workers: 1,
        max_elites: 4,
        seed: 7,
        export_interval_secs: 0.5,
        puzzles_csv: Some(puz_csv.clone()),
        export_path: Some(bad_export.clone()),
        verify_bin: Some(PathBuf::from("/bin/false")),
        ..CampaignConfig::default()
    };
    assert!(run_campaign(&db_path, &cfg_bad).is_err());
    assert!(!bad_export.exists());
    let bad_leftovers: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().contains(".staging."))
        .collect();
    assert!(
        bad_leftovers.is_empty(),
        "leftover staging files: {bad_leftovers:?}"
    );

    // Part B: Valid background export + stop_file triggers prompt drain and zero staging leftovers.
    let good_export = dir.join("good_sub.csv");
    let stop_file = dir.join("stop.now");
    let stop_spawn = stop_file.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(850));
        let _ = fs::write(stop_spawn, "stop\n");
    });
    let cfg_good = CampaignConfig {
        practice: false,
        duration_secs: 10.0,
        fast_workers: 2,
        heavy_workers: 0,
        gpu_workers: 0,
        solver_workers: 1,
        max_elites: 4,
        seed: 13,
        export_interval_secs: 0.5,
        export_path: Some(good_export.clone()),
        stop_file: Some(stop_file),
        ..CampaignConfig::default()
    };
    let t0 = Instant::now();
    let summary = run_campaign(&db_path, &cfg_good).unwrap();
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "campaign did not stop promptly"
    );
    assert!(good_export.exists());
    assert!(summary.exports_completed >= 1);
    let ro = Store::open_readonly(&db_path).unwrap();
    assert_eq!(ro.integrity_check().unwrap(), "ok");
    let good_leftovers: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().contains(".staging."))
        .collect();
    assert!(
        good_leftovers.is_empty(),
        "leftover staging files: {good_leftovers:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn triwalk_store_partition_improves_and_promotes_deterministically() {
    let dir = unique_test_dir("triwalk_store");
    let puzzle = Puzzle {
        id: "tw_p1".to_owned(),
        starting_values: vec![2, 3, 5, 7],
        targets: vec![20, 42],
        value_limit: 500,
        registers: 48,
    };

    let build_from_steps = |steps: &[(Op, u64, u64, u64)]| -> CandidateDag {
        let (mut dag, mut map) = ValueDag::with_roots(&puzzle);
        for &(op, l, r, out) in steps {
            let id = dag.push_op(out, op, map[&l], map[&r]);
            map.entry(out).or_insert(id);
        }
        dag.recompute_hashes();
        let Ok(slpebble_pebble::PebbleResult::Feasible { program, peak_regs }) =
            schedule_tier1a(&puzzle, &dag)
        else {
            panic!("feasible");
        };
        CandidateDag {
            dag,
            program,
            peak_regs,
            provenance: "seed".to_owned(),
            discovery_cost_sec: 0.0,
        }
    };

    let pa = build_from_steps(&[
        (Op::Mul, 2, 5, 10),
        (Op::Mul, 10, 2, 20),
        (Op::Add, 2, 2, 4),
        (Op::Add, 4, 4, 8),
        (Op::Add, 8, 8, 16),
        (Op::Add, 16, 16, 32),
        (Op::Add, 32, 7, 39),
        (Op::Add, 39, 3, 42),
    ]);
    let pb = build_from_steps(&[
        (Op::Mul, 2, 3, 6),
        (Op::Mul, 6, 7, 42),
        (Op::Mul, 3, 3, 9),
        (Op::Add, 9, 3, 12),
        (Op::Add, 12, 3, 15),
        (Op::Add, 15, 2, 17),
        (Op::Add, 17, 3, 20),
    ]);

    let db1 = dir.join("run1.db");
    let db2 = dir.join("run2.db");
    for db_p in [&db1, &db2] {
        let mut store = Store::open(db_p).unwrap();
        store.upsert_puzzle(&puzzle, 2).unwrap();
        assert!(store.promote_bkp(&puzzle, &pa).unwrap());
        assert!(store.insert_elite(&puzzle.id, &pb, None).unwrap());
    }

    let cfg = TriwalkPartitionConfig {
        practice: false,
        time_limit_secs: 0.25,
        workers: 1,
        max_elites: 8,
        seed: 2026,
        enable_mc_split: true,
        min_ops: 0,
        ..TriwalkPartitionConfig::default()
    };
    let s1 = triwalk_store_partition(&db1, &cfg).unwrap();
    let s2 = triwalk_store_partition(&db2, &cfg).unwrap();
    assert_eq!(s1.wins, 1);
    assert!(s1.mc_split_wins >= 1);
    assert!(s1.after_total_ops <= 4);
    assert_eq!(s1.after_total_ops, s2.after_total_ops);
    assert_eq!(
        Store::open_readonly(&db1)
            .unwrap()
            .integrity_check()
            .unwrap(),
        "ok"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn triwalk_store_partition_with_deep_rebuild_runs_and_verifies() {
    let dir = unique_test_dir("triwalk_deep_rebuild");
    let puzzle = Puzzle {
        id: "tw_deep_0".to_owned(),
        starting_values: vec![2, 3, 7, 19],
        targets: vec![2_514, 1_737],
        value_limit: 100_000_000,
        registers: 48,
    };
    let (mut dag, mut map) = ValueDag::with_roots(&puzzle);
    let steps = [
        (Op::Mul, 2, 3, 6),
        (Op::Add, 6, 6, 12),
        (Op::Add, 12, 12, 24),
        (Op::Add, 24, 24, 48),
        (Op::Add, 48, 48, 96),
        (Op::Add, 96, 96, 192),
        (Op::Add, 192, 192, 384),
        (Op::Add, 384, 384, 768),
        (Op::Add, 768, 768, 1_536),
        (Op::Add, 1_536, 192, 1_728),
        (Op::Add, 1_728, 7, 1_735),
        (Op::Add, 1_735, 2, 1_737),
        (Op::Add, 1_737, 768, 2_505),
        (Op::Add, 2_505, 7, 2_512),
        (Op::Add, 2_512, 2, 2_514),
    ];
    for (op, l, r, out) in steps {
        let id = dag.push_op(out, op, map[&l], map[&r]);
        map.entry(out).or_insert(id);
    }
    dag.recompute_hashes();
    let slpebble_pebble::PebbleResult::Feasible { program, peak_regs } =
        schedule_tier1a(&puzzle, &dag).unwrap()
    else {
        panic!("expected feasible seed");
    };
    let seed = CandidateDag {
        dag,
        program,
        peak_regs,
        provenance: "seed".to_owned(),
        discovery_cost_sec: 0.0,
    };

    let db_path = dir.join("deep.db");
    let mut store = Store::open(&db_path).unwrap();
    store.upsert_puzzle(&puzzle, 2).unwrap();
    assert!(store.promote_bkp(&puzzle, &seed).unwrap());
    drop(store);

    let cfg = TriwalkPartitionConfig {
        practice: false,
        time_limit_secs: 0.4,
        workers: 1,
        max_elites: 8,
        seed: 2027,
        enable_mc_split: false,
        enable_deep_rebuild: true,
        use_cuda: false,
        min_ops: 0,
        ..TriwalkPartitionConfig::default()
    };
    let summary = triwalk_store_partition(&db_path, &cfg).unwrap();
    assert_eq!(summary.puzzles, 1);
    assert_eq!(summary.active_puzzles, 1);
    assert!(summary.after_total_ops <= summary.before_total_ops);
    assert_eq!(
        Store::open_readonly(&db_path)
            .unwrap()
            .integrity_check()
            .unwrap(),
        "ok"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bandit_v2_flipped_freshness_credit_only_baseline_edges_and_two_level_selection() {
    assert_eq!(OPERATOR_VERSION, 2);
    assert_eq!(PuzzleBucket::classify(true, 3, 2), PuzzleBucket::Tiny);
    assert_eq!(
        PuzzleBucket::classify(false, 50, 20),
        PuzzleBucket::SmallLt80
    );
    assert_eq!(
        PuzzleBucket::classify(false, 120, 40),
        PuzzleBucket::Medium80To149
    );
    assert_eq!(
        PuzzleBucket::classify(false, 120, 47),
        PuzzleBucket::LargeTight150Plus
    );
    assert_eq!(
        PuzzleBucket::classify(false, 180, 30),
        PuzzleBucket::LargeTight150Plus
    );

    // Version reset overwrites stale persisted priors with fresh priors.
    let mut stale_v1 = ArmState {
        alpha: 50.0,
        beta: 80.0,
        alpha_floor: 0.1,
        beta_0: 4.0,
        freshness: 1.2,
        last_spent_quanta: 77.0,
        operator_version: 1,
    };
    assert!(stale_v1.maybe_reset_for_version_with_priors(OPERATOR_VERSION, 0.75, 0.5));
    assert!((stale_v1.alpha_floor - 0.75).abs() < 1e-12);
    assert!((stale_v1.beta_0 - 0.5).abs() < 1e-12);
    assert!((stale_v1.alpha - 0.75).abs() < 1e-12);
    assert!((stale_v1.beta - 0.5).abs() < 1e-12);
    assert!((stale_v1.freshness - 0.0).abs() < 1e-12);
    assert!((stale_v1.last_spent_quanta - 0.0).abs() < 1e-12);

    // Flipped freshness: idle arm (age = 20) outscores recently executed arm (age = 0).
    let recent = ArmState {
        alpha: 2.0,
        beta: 2.0,
        alpha_floor: 0.5,
        beta_0: 1.0,
        freshness: 0.0,
        last_spent_quanta: 20.0,
        operator_version: OPERATOR_VERSION,
    };
    let idle = ArmState {
        last_spent_quanta: 0.0,
        ..recent
    };
    let mut ra = Xoshiro256PlusPlus::seed_from_u64(77);
    let mut rb = Xoshiro256PlusPlus::seed_from_u64(77);
    let mut s_recent = 0.0;
    let mut s_idle = 0.0;
    for _ in 0..2_000 {
        s_recent += recent.sample_score(&mut ra, 20.0, 4.0, 0.6, 8.0);
        s_idle += idle.sample_score(&mut rb, 20.0, 4.0, 0.6, 8.0);
    }
    assert!(
        s_idle > s_recent * 1.4,
        "idle={s_idle} vs recent={s_recent}"
    );

    // credit_only increases alpha without discounting alpha, charging beta, or touching last_spent_quanta.
    let mut contrib = ArmState {
        alpha: 4.0,
        beta: 2.0,
        alpha_floor: 0.5,
        beta_0: 1.0,
        freshness: 0.25,
        last_spent_quanta: 12.0,
        operator_version: OPERATOR_VERSION,
    };
    contrib.credit_only(1.5);
    assert!((contrib.alpha - 5.5).abs() < 1e-12);
    assert!((contrib.beta - 2.0).abs() < 1e-12);
    assert!((contrib.last_spent_quanta - 12.0).abs() < 1e-12);

    // Wall-second update accepts sub-0.15s cost without clamping distortion.
    let mut fast_arm = ArmState::new_prior(0.5, 0.5);
    fast_arm.update(0.0, 0.02, 1.0, 1.0);
    assert!((fast_arm.beta - 0.52).abs() < 1e-12);

    // Baseline edges (None) are preserved against overwrites and receive zero delayed credit.
    let puzzle = Puzzle {
        id: "base_credit".to_owned(),
        starting_values: vec![2, 3],
        targets: vec![19],
        value_limit: 1_000,
        registers: 48,
    };
    let (mut dag, roots) = ValueDag::with_roots(&puzzle);
    let n5 = dag.push_op(5, Op::Add, roots[&2], roots[&3]);
    let n15 = dag.push_op(15, Op::Mul, roots[&3], n5);
    let n4 = dag.push_op(4, Op::Mul, roots[&2], roots[&2]);
    let _n19 = dag.push_op(19, Op::Add, n15, n4);

    let mut origins = HashMap::new();
    seed_baseline_edges(&dag, &mut origins, 100);
    record_dag_edge_origins(&dag, ArmKind::AffineScan, &mut origins, 100);
    assert!(origins.values().all(Option::is_none));
    let credits = split_delayed_credit(10, ArmKind::Recombine, &dag, &origins);
    assert_eq!(credits, vec![(ArmKind::Recombine, 10.0)]);

    // Short run_campaign smoke test with lineage_frac=0.20 and telemetry credit conservation.
    let dir = unique_test_dir("bandit_v2_smoke");
    let db_path = dir.join("smoke.db");
    let tel_path = dir.join("tel.json");
    let mut store = Store::open(&db_path).unwrap();
    let sp = Puzzle {
        id: "s_01".to_owned(),
        starting_values: vec![2, 3, 5],
        targets: vec![1_003, 2_007, 4_019],
        value_limit: 1_000_000,
        registers: 48,
    };
    store.upsert_puzzle(&sp, 3).unwrap();
    let base = slpebble_construct::build_baseline_candidate(&sp).unwrap();
    store.promote_bkp(&sp, &base).unwrap();
    drop(store);

    let cfg = CampaignConfig {
        practice: false,
        duration_secs: 1.5,
        fast_workers: 2,
        heavy_workers: 0,
        gpu_workers: 1,
        solver_workers: 1,
        max_elites: 6,
        lineage_frac: 0.20,
        seed: 2029,
        export_interval_secs: 0.0,
        telemetry_path: Some(tel_path.clone()),
        ..CampaignConfig::default()
    };
    let summary = run_campaign(&db_path, &cfg).unwrap();
    assert!(summary.jobs_completed >= 1);
    let tel_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&tel_path).unwrap()).unwrap();
    let credit_sum: f64 = tel_json["arm_credit_sum"]
        .as_object()
        .unwrap()
        .values()
        .map(|v| v.as_f64().unwrap())
        .sum();
    let ops_saved = tel_json["ops_saved"].as_u64().unwrap() as f64;
    assert!(
        (credit_sum - ops_saved).abs() < 1e-6,
        "credit conservation mismatch: {credit_sum} vs {ops_saved}"
    );
    assert!(tel_json["lineage_jobs"].as_u64().unwrap() >= 1);
    assert_eq!(
        Store::open_readonly(&db_path)
            .unwrap()
            .integrity_check()
            .unwrap(),
        "ok"
    );
    let _ = fs::remove_dir_all(&dir);
}
