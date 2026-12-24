//! Unit and integration tests for algebraic fingerprinting, baseline fallback, and Solvers A-E.

use proptest::prelude::*;
use slpebble_construct::{
    BeamDictConfig, ConstructConfig, DagBuilder, DirectedMsaEdge, DiverseLineageConfig,
    DynamicDict, PuzzleClass, analyze_puzzle, build_baseline_candidate, chu_liu_edmonds_msa,
    compact_entropy_pool, construct_portfolio, extract_preseed_hubs, generate_diverse_lineage,
    search_target_beam, solve_beam_dict_portfolio, solve_independent_portfolio,
    solve_multiplicative_portfolio, solve_radix_portfolio_with, solve_shared_portfolio,
    solve_tiny_ida,
};
use slpebble_core::{Op, Puzzle, verify_program};
use slpebble_mitm_cpu::{FrontierScratch, PathStep, SynthesizedPath, TargetScratch};
use slpebble_mitm_gpu::CpuAffineScanner;
use smallvec::SmallVec;

#[test]
fn example_0001_certified_optimal_4_ops() {
    let puzzle = Puzzle {
        id: "example_0001".to_owned(),
        starting_values: vec![3],
        targets: vec![1, 2, 5, 8],
        value_limit: 9,
        registers: 48,
    };
    let res = solve_tiny_ida(&puzzle, 100_000).expect("IDA* solves example_0001");
    assert!(res.certified_optimal);
    assert_eq!(res.candidate.program.len(), 4);
    verify_program(&puzzle, &res.candidate.program).expect("replay verify");
}

#[test]
fn baseline_handles_duplicates_precovered_and_tight_limit() {
    let puzzle = Puzzle {
        id: "tight_dup_test".to_owned(),
        starting_values: vec![7, 7, 15, 31],
        targets: vec![7, 1, 29, 31, 10_000_000_003],
        value_limit: 10_000_000_003,
        registers: 48,
    };
    let cand = build_baseline_candidate(&puzzle).expect("baseline succeeds on exact limit");
    verify_program(&puzzle, &cand.program).expect("legal 48-reg program");
    assert!(cand.peak_regs <= 48);
}

#[test]
fn solver_b_multiplicative_beats_binary_baseline() {
    let puzzle = Puzzle {
        id: "mult_planted".to_owned(),
        starting_values: vec![2, 3],
        targets: vec![
            30,
            210,
            630,
            1_890,
            9_450,
            18_900,
            37_800,
            113_400,
            2_usize.pow(6) as u64 * 3_u64.pow(4) * 5_u64.pow(3) * 7_u64.pow(2),
            2_usize.pow(8) as u64 * 3_u64.pow(5) * 5_u64.pow(4) * 7_u64.pow(3),
        ],
        value_limit: 1_000_000_000_000,
        registers: 48,
    };
    let profile = analyze_puzzle(&puzzle);
    assert_eq!(profile.puzzle_class, PuzzleClass::Multiplicative);

    let base = build_baseline_candidate(&puzzle).expect("baseline");
    let cands = solve_multiplicative_portfolio(&puzzle, &profile);
    let best = cands
        .iter()
        .min_by_key(|c| c.program.len())
        .expect("solver B candidate");
    verify_program(&puzzle, &best.program).expect("legal solver B output");
    assert!(
        best.program.len() * 2 < base.program.len(),
        "expected Solver B ({}) << baseline ({})",
        best.program.len(),
        base.program.len()
    );
}

#[test]
fn solver_c_shared_lll_hub_beats_binary_baseline() {
    let hub = 987_654_321_012u64;
    let puzzle = Puzzle {
        id: "shared_planted".to_owned(),
        starting_values: vec![2, 3, 5, 7],
        targets: vec![
            3 * hub + 5,
            5 * hub + 7,
            7 * hub - 3,
            11 * hub + 2,
            13 * hub - 5,
            17 * hub + 3,
        ],
        value_limit: 100_000_000_000_000,
        registers: 48,
    };
    let profile = analyze_puzzle(&puzzle);
    assert_eq!(profile.puzzle_class, PuzzleClass::Shared);
    assert!(profile.latent_base.is_some());

    let base = build_baseline_candidate(&puzzle).expect("baseline");
    let cands = solve_shared_portfolio(&puzzle, &profile);
    let best = cands
        .iter()
        .min_by_key(|c| c.program.len())
        .expect("solver C candidate");
    verify_program(&puzzle, &best.program).expect("legal solver C output");
    assert!(
        best.program.len() + 40 < base.program.len(),
        "expected Solver C ({}) << baseline ({})",
        best.program.len(),
        base.program.len()
    );
}

#[test]
fn solver_d_and_portfolio_end_to_end() {
    let puzzle = Puzzle {
        id: "indep_planted".to_owned(),
        starting_values: vec![3, 11, 17],
        targets: vec![
            1_000_003_911,
            4_999_999_007,
            12_345_678_901,
            98_765_432_103,
            314_159_265_359,
            777_777_777_777,
        ],
        value_limit: 1_000_000_000_000_000,
        registers: 48,
    };
    let profile = analyze_puzzle(&puzzle);
    let cands = solve_independent_portfolio(&puzzle, &profile, None);
    assert!(!cands.is_empty());
    for cand in &cands {
        verify_program(&puzzle, &cand.program).expect("legal solver D output");
    }

    let out = construct_portfolio(&puzzle, None, &ConstructConfig::default());
    assert!(!out.candidates.is_empty());
    verify_program(&puzzle, &out.candidates[0].program).expect("best portfolio valid");
}

#[test]
fn solver_radix_tight_60bit_beats_baseline() {
    let mut targets = Vec::with_capacity(16);
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..16 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        targets.push(100_000_000_000_000_000 + (state % 800_000_000_000_000_000));
    }
    let max_t = targets.iter().copied().max().unwrap();
    let puzzle = Puzzle {
        id: "radix_tight_60bit".to_owned(),
        starting_values: vec![3, 7, 13],
        targets,
        value_limit: max_t,
        registers: 48,
    };

    let base = build_baseline_candidate(&puzzle).expect("baseline");
    let mut scratch = FrontierScratch::new();
    let mut tscratch = TargetScratch::default();
    let cands = solve_radix_portfolio_with(&puzzle, &mut scratch, &mut tscratch);
    assert!(!cands.is_empty());
    let best = cands.iter().min_by_key(|c| c.program.len()).unwrap();
    verify_program(&puzzle, &best.program).expect("radix legal at V == max_t");
    assert!(
        best.program.len() * 2 < base.program.len(),
        "expected radix ({}) << baseline ({})",
        best.program.len(),
        base.program.len()
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn proptest_construct_portfolio_always_valid(
        s0 in prop::collection::vec(1u64..=100, 1..=4),
        targets in prop::collection::vec(1u64..=50_000, 1..=6),
        extra in 0u64..=1_000,
    ) {
        let max_v = s0.iter().chain(targets.iter()).copied().max().unwrap_or(1);
        let limit = max_v + extra;
        let puzzle = Puzzle {
            id: "prop_puzzle".to_owned(),
            starting_values: s0,
            targets,
            value_limit: limit,
            registers: 48,
        };
        let out = construct_portfolio(&puzzle, None, &ConstructConfig {
            tiny_max_nodes: 50_000,
            enable_cross_family_portfolio: true,
            seed: 0,
            beam_restarts: 1,
        });
        prop_assert!(!out.candidates.is_empty());
        let best = &out.candidates[0];
        prop_assert!(verify_program(&puzzle, &best.program).is_ok());
    }
}

#[test]
fn compact_entropy_pool_retains_large_60bit_values_and_atomic_apply_path() {
    let mut pool = Vec::with_capacity(50);
    for i in 1u64..=38 {
        pool.push(1u64 << (i.min(36) - 1) ^ (i * 3));
    }
    let high_a = 1u64 << 45;
    let high_b = 1u64 << 55;
    pool.push(high_a);
    pool.push(high_b);
    let compact = compact_entropy_pool(&pool, 1_000_000_000_000_000_000, 32);
    assert!(compact.len() <= 32);
    assert!(
        compact.contains(&high_a) || compact.contains(&high_b),
        "expected >2^36 anchors to be retained in {compact:?}"
    );

    let puzzle = Puzzle {
        id: "atomic_path".to_owned(),
        starting_values: vec![3, 5],
        targets: vec![8, 40],
        value_limit: 100,
        registers: 48,
    };
    let mut builder = DagBuilder::new(&puzzle);
    let before_ops = builder.op_count();
    let bad_path = SynthesizedPath {
        target: 40,
        steps: SmallVec::from_slice(&[
            PathStep {
                op: Op::Add,
                left: 3,
                right: 5,
                out: 8,
            },
            PathStep {
                op: Op::Mul,
                left: 8,
                right: 99,
                out: 40,
            },
        ]),
    };
    assert!(!builder.apply_path(&bad_path));
    assert_eq!(builder.op_count(), before_ops);
    assert!(!builder.contains(8));
}

#[test]
fn chu_liu_edmonds_solves_directed_cycle_optimally() {
    // Classic 4-node graph with root 0 and a 1->2->3->1 zero/low-cost cycle.
    // Naive min-in picks 1<-3(1), 2<-1(1), 3<-2(1) forming a cycle; optimal breaks at cheapest entry from 0.
    let edges = vec![
        DirectedMsaEdge {
            from: 0,
            to: 1,
            weight: 10,
            id: 0,
        },
        DirectedMsaEdge {
            from: 0,
            to: 2,
            weight: 20,
            id: 1,
        },
        DirectedMsaEdge {
            from: 0,
            to: 3,
            weight: 30,
            id: 2,
        },
        DirectedMsaEdge {
            from: 1,
            to: 2,
            weight: 2,
            id: 3,
        },
        DirectedMsaEdge {
            from: 2,
            to: 3,
            weight: 3,
            id: 4,
        },
        DirectedMsaEdge {
            from: 3,
            to: 1,
            weight: 4,
            id: 5,
        },
    ];
    let parents = chu_liu_edmonds_msa(4, 0, &edges);
    assert_eq!(parents, vec![None, Some(0), Some(1), Some(2)]);
}

#[test]
fn affine_scanner_commit_and_fingerprint_no_collapse() {
    // Scanner should directly resolve targets without falling back to Horner bloat.
    let pool_p = Puzzle {
        id: "affine_commit".to_owned(),
        starting_values: vec![1, 101, 1_009],
        targets: vec![(101u64 * 1_009) * 1_009 + 1, (101u64 * 1_009) * 1_009 + 101],
        value_limit: 1_000_000_000_000,
        registers: 48,
    };
    let scanner = CpuAffineScanner::default();
    let prof = analyze_puzzle(&pool_p);
    let cands = solve_independent_portfolio(&pool_p, &prof, Some(&scanner));
    assert!(!cands.is_empty());
    verify_program(&pool_p, &cands[0].program).expect("valid scanner commit program");

    // Large random 60-bit numbers sharing gcd=18 must NOT collapse into Multiplicative.
    let p_no_collapse = Puzzle {
        id: "no_gcd_collapse".to_owned(),
        starting_values: vec![3, 7, 11],
        targets: vec![
            18 * 10_000_000_000_003,
            18 * 27_182_818_284_593,
            18 * 31_415_926_535_907,
            18 * 49_999_999_999_981,
        ],
        value_limit: 10_000_000_000_000_000,
        registers: 48,
    };
    let p_prof = analyze_puzzle(&p_no_collapse);
    assert_ne!(p_prof.puzzle_class, PuzzleClass::Multiplicative);

    // Pre-existing S_0 composite reuse in Solver B (30 = 2 * 3 * 5 already in starting_values).
    let mult_s0 = Puzzle {
        id: "mult_s0_reuse".to_owned(),
        starting_values: vec![2, 3, 5, 30, 900],
        targets: vec![900 * 30, 900 * 900, 900 * 5],
        value_limit: 1_000_000_000,
        registers: 48,
    };
    let m_prof = analyze_puzzle(&mult_s0);
    let m_cands = solve_multiplicative_portfolio(&mult_s0, &m_prof);
    let m_best = m_cands.iter().min_by_key(|c| c.program.len()).unwrap();
    verify_program(&mult_s0, &m_best.program).expect("legal S0 composite reuse");
    assert!(
        m_best.program.len() <= 3,
        "expected <= 3 ops via existing 30/900, got {}",
        m_best.program.len()
    );

    // Exact division shortcut in Solver B VASC (900 / 3 = 300).
    let mult_div = Puzzle {
        id: "mult_div_shortcut".to_owned(),
        starting_values: vec![3, 900],
        targets: vec![300, 900 * 3],
        value_limit: 1_000_000,
        registers: 48,
    };
    let d_prof = analyze_puzzle(&mult_div);
    let d_cands = solve_multiplicative_portfolio(&mult_div, &d_prof);
    let d_best = d_cands.iter().min_by_key(|c| c.program.len()).unwrap();
    verify_program(&mult_div, &d_best.program).expect("legal Op::Div VASC");
    assert_eq!(d_best.program.len(), 2);

    // Nested Chu-Liu/Edmonds cycle contraction (2 nested cycles).
    let nested_edges = vec![
        DirectedMsaEdge {
            from: 0,
            to: 1,
            weight: 20,
            id: 0,
        },
        DirectedMsaEdge {
            from: 0,
            to: 3,
            weight: 10,
            id: 1,
        },
        DirectedMsaEdge {
            from: 1,
            to: 2,
            weight: 1,
            id: 2,
        },
        DirectedMsaEdge {
            from: 2,
            to: 1,
            weight: 1,
            id: 3,
        },
        DirectedMsaEdge {
            from: 2,
            to: 3,
            weight: 2,
            id: 4,
        },
        DirectedMsaEdge {
            from: 3,
            to: 4,
            weight: 1,
            id: 5,
        },
        DirectedMsaEdge {
            from: 4,
            to: 2,
            weight: 2,
            id: 6,
        },
    ];
    let nested_parents = chu_liu_edmonds_msa(5, 0, &nested_edges);
    assert_eq!(nested_parents[0], None);
    assert!(nested_parents[1..].iter().all(Option::is_some));
}

#[test]
fn beam_dict_tight_headroom_and_no_overshoot() {
    let puzzle = Puzzle {
        id: "beam_tight".to_owned(),
        starting_values: vec![7, 19],
        targets: vec![133, 190_001, 9_999_999_997, 10_000_000_003],
        value_limit: 10_000_000_003,
        registers: 48,
    };
    let prof = analyze_puzzle(&puzzle);
    let mut ts = TargetScratch::default();
    let cands = solve_beam_dict_portfolio(&puzzle, &prof, 0, 1, &mut ts);
    assert!(!cands.is_empty());
    for cand in &cands {
        verify_program(&puzzle, &cand.program).expect("strict tight value_limit compliance");
        assert!(cand.peak_regs <= 48);
    }
}

#[test]
fn beam_dict_implicit_unit_and_window_eviction_preserve_anchors() {
    // Missing 1 in S0: forces implicit r / r = 1 and tests windowed eviction consistency.
    let mut s_targets = Vec::new();
    let mut x = 1_009u64;
    for i in 0..24u64 {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let t = (x % 900_000_000_000_000_000).max(1_000_000 + i);
        s_targets.push(t);
    }
    s_targets.sort_unstable();
    s_targets.dedup();
    let puzzle = Puzzle {
        id: "beam_win_evict".to_owned(),
        starting_values: vec![7, 19],
        targets: s_targets,
        value_limit: 1_000_000_000_000_000_000,
        registers: 48,
    };
    let prof = analyze_puzzle(&puzzle);
    let mut ts = TargetScratch::default();
    let cands = solve_beam_dict_portfolio(&puzzle, &prof, 7, 1, &mut ts);
    assert!(!cands.is_empty());
    for cand in &cands {
        verify_program(&puzzle, &cand.program).expect("windowed beam_dict verifies cleanly");
    }

    // Direct non-FIFO active_v_window utility eviction unit test.
    let mut builder = DagBuilder::new(&puzzle);
    builder.ensure_unit();
    let _ = builder.try_apply(Op::Add, 1, 1); // 2
    let anchor_50bit = 1u64 << 50;
    assert!(builder.synthesize_value_safe(anchor_50bit, 0));
    for k in 3..=40u64 {
        let _ = builder.synthesize_value_safe(k, 0);
    }
    assert!(builder.contains(anchor_50bit));
    let mut dict = DynamicDict::from_builder(&builder, Some(16), 8_192, 512);
    dict.sync_from_builder(&builder, &[anchor_50bit, 7, 19], &puzzle.targets);
    assert!(dict.active_v().len() <= 16);
    assert!(dict.in_v(1));
    assert!(dict.in_v(7) && dict.in_v(19));
    assert!(dict.in_v(anchor_50bit));
    assert!(dict.d_sorted().windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn beam_dict_max_e1_stratified_compaction_keeps_all_v_and_scale_buckets() {
    let puzzle = Puzzle {
        id: "beam_e1_cap".to_owned(),
        starting_values: vec![1, 2, 3, 5, 7, 11],
        targets: vec![1u64 << 50],
        value_limit: 1_000_000_000_000_000_000,
        registers: 48,
    };
    let mut builder = DagBuilder::new(&puzzle);
    let mut vals = vec![13u64, 29, 61, 127, 251, 509, 1_021, 2_039, 4_093];
    for shift in 12u32..48 {
        vals.push(1u64 << shift);
    }
    for v in vals {
        let _ = builder.synthesize_value_safe(v, 0);
    }
    let dict = DynamicDict::from_builder(&builder, None, 256, 256);
    assert!(dict.len() <= 256);
    for &v in dict.active_v() {
        assert!(
            dict.in_v(v),
            "every active_v value must stay InV after E1 compaction"
        );
    }
    assert!(dict.d_sorted().iter().any(|&v| v <= 4_096));
    assert!(dict.d_sorted().iter().any(|&v| v >= (1u64 << 40)));
}

#[test]
fn beam_dict_exact_square_cube_revdiv_and_nearest_product_hits() {
    let mut ts = TargetScratch::default();
    let cfg = BeamDictConfig::default();

    let puzzle = Puzzle {
        id: "beam_special_hits".to_owned(),
        starting_values: vec![3, 17, 1009, 2_000_000_000_000],
        targets: vec![
            1_018_081,         // 1009^2
            27,                // 3^3
            1_000_000_000_000, // 2e12 / 2 where 2 = (17 + 3) ... Wait exact reverse div:
            1009 * 17,         // E1 product
        ],
        value_limit: 1_000_000_000_000_000_000,
        registers: 48,
    };
    let mut builder = DagBuilder::new(&puzzle);
    builder.ensure_unit();
    let _ = builder.try_apply(Op::Add, 1, 1); // 2
    let dict = DynamicDict::from_builder(&builder, None, 16_384, 512);

    // Exact square 1009 * 1009
    let p_sq = search_target_beam(&dict, 1009 * 1009, &cfg, &mut ts).expect("exact square");
    assert_eq!(p_sq.cost(), 1);

    // Exact cube 1009^3
    let p_cb = search_target_beam(&dict, 1009u64 * 1009 * 1009, &cfg, &mut ts).expect("exact cube");
    assert_eq!(p_cb.cost(), 2);

    // Exact reverse division: 2_000_000_000_000 / 2 = 1_000_000_000_000
    let p_div =
        search_target_beam(&dict, 1_000_000_000_000, &cfg, &mut ts).expect("exact reverse div");
    assert_eq!(p_div.cost(), 1);

    // Nearest product hit: (1009 * 17) * 3 + 1
    let p_np = search_target_beam(&dict, (1009 * 17) * 3 + 1, &cfg, &mut ts)
        .expect("sorted-D product + 1");
    assert!(p_np.cost() <= 3);
}

#[test]
fn beam_dict_seeded_reproducible_and_beats_baseline_on_synthetic_60bit() {
    let mut targets = Vec::with_capacity(16);
    let mut s = 0x1234_5678_9ABC_DEF0u64;
    for _ in 0..16 {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let t = (s >> 4) | (1u64 << 57);
        if t < 1_000_000_000_000_000_000 {
            targets.push(t);
        }
    }
    targets.sort_unstable();
    targets.dedup();
    let puzzle = Puzzle {
        id: "beam_synth_60".to_owned(),
        starting_values: vec![3, 17, 41],
        targets,
        value_limit: 1_000_000_000_000_000_000,
        registers: 48,
    };
    let prof = analyze_puzzle(&puzzle);
    let base = build_baseline_candidate(&puzzle).expect("baseline");

    let rep_puzzle = Puzzle {
        id: "beam_synth_60_rep".to_owned(),
        starting_values: puzzle.starting_values.clone(),
        targets: puzzle.targets[..8.min(puzzle.targets.len())].to_vec(),
        value_limit: puzzle.value_limit,
        registers: 48,
    };
    let rep_prof = analyze_puzzle(&rep_puzzle);
    let mut ts1 = TargetScratch::default();
    let c1 = solve_beam_dict_portfolio(&rep_puzzle, &rep_prof, 42, 2, &mut ts1);
    let mut ts2 = TargetScratch::default();
    let c2 = solve_beam_dict_portfolio(&rep_puzzle, &rep_prof, 42, 2, &mut ts2);
    assert!(!c1.is_empty());
    assert_eq!(c1.len(), c2.len());
    for (a, b) in c1.iter().zip(c2.iter()) {
        assert_eq!(a.program.len(), b.program.len());
        assert_eq!(a.dag.edge_hash, b.dag.edge_hash);
    }

    let full_cands = solve_beam_dict_portfolio(&puzzle, &prof, 0, 1, &mut ts1);
    let best = full_cands.iter().min_by_key(|c| c.program.len()).unwrap();
    verify_program(&puzzle, &best.program).expect("synthetic 60bit program valid");
    assert!(best.peak_regs <= 48);
    assert!(
        best.program.len() * 100 <= base.program.len() * 60,
        "expected >=40% savings vs baseline: beam={} vs base={}",
        best.program.len(),
        base.program.len()
    );
}

#[test]
fn beam_dict_two_ptr_finds_e1_mul_e1_plus_e1() {
    let e1 = 1009u64 + 11;
    let e2 = 2003u64 + 11;
    let e3 = 4001u64 - 11;
    let target = e1 * e2 + e3;
    let puzzle = Puzzle {
        id: "beam_two_ptr_e1_triple".to_owned(),
        starting_values: vec![11, 1009, 2003, 4001],
        targets: vec![target],
        value_limit: 1_000_000_000,
        registers: 48,
    };
    let mut builder = DagBuilder::new(&puzzle);
    let dict = DynamicDict::from_builder(&builder, None, 4_096, 512);
    let mut ts = TargetScratch::default();
    let cfg = BeamDictConfig::default();
    let path = search_target_beam(&dict, target, &cfg, &mut ts).expect("two-ptr E1 triple hit");
    assert!(
        path.cost() <= 5,
        "expected <= 5 ops for E1*E1 + E1, got {}",
        path.cost()
    );
    assert!(builder.apply_path(&path));
    assert!(builder.contains(target));
}

#[test]
fn preseed_hubs_detects_10bit_gcd_smooth_and_hidden_base_and_builds_valid_dag() {
    // 1. Pairwise >= 10-bit GCD hub (4099).
    let g = 4_099u64;
    let p_gcd = Puzzle {
        id: "preseed_gcd".to_owned(),
        starting_values: vec![2, 3, 5],
        targets: vec![g * 17, g * 31, g * 43, g * 59, 9_999_991],
        value_limit: 1_000_000_000,
        registers: 48,
    };
    let prof_gcd = analyze_puzzle(&p_gcd);
    let hubs_gcd = extract_preseed_hubs(&p_gcd, &prof_gcd);
    assert!(
        hubs_gcd.contains(&g),
        "expected >=10-bit GCD {g} in {hubs_gcd:?}"
    );
    let mut ts = TargetScratch::default();
    let cands_gcd = solve_beam_dict_portfolio(&p_gcd, &prof_gcd, 7, 1, &mut ts);
    assert!(!cands_gcd.is_empty());
    for c in &cands_gcd {
        assert!(c.peak_regs <= 48);
        verify_program(&p_gcd, &c.program).expect("preseed gcd program valid");
    }

    // 2. Smooth prime power factor base (101^2 = 10_201).
    let p_smooth = Puzzle {
        id: "preseed_smooth".to_owned(),
        starting_values: vec![2, 3],
        targets: vec![10_201 * 1_009, 10_201 * 2_003, 10_201 * 3_001],
        value_limit: 1_000_000_000,
        registers: 48,
    };
    let prof_smooth = analyze_puzzle(&p_smooth);
    let hubs_smooth = extract_preseed_hubs(&p_smooth, &prof_smooth);
    assert!(
        hubs_smooth.contains(&10_201) || hubs_smooth.contains(&101),
        "expected smooth factor hub in {hubs_smooth:?}"
    );

    // 3. Hidden simultaneous Diophantine base q * B + r.
    let base = 1_000_003u64;
    let p_base = Puzzle {
        id: "preseed_hidden_base".to_owned(),
        starting_values: vec![3, 7, 11],
        targets: vec![
            17 * base + 3,
            29 * base + 5,
            43 * base + 7,
            53 * base + 11,
            61 * base + 13,
        ],
        value_limit: 1_000_000_000_000,
        registers: 48,
    };
    let prof_base = analyze_puzzle(&p_base);
    let hubs_base = extract_preseed_hubs(&p_base, &prof_base);
    assert!(
        hubs_base.iter().any(|&h| h.abs_diff(base) <= 10),
        "expected hidden base near {base} in {hubs_base:?}"
    );
    let cands_base = solve_beam_dict_portfolio(&p_base, &prof_base, 11, 1, &mut ts);
    assert!(!cands_base.is_empty());
    for c in &cands_base {
        assert!(c.peak_regs <= 48);
        verify_program(&p_base, &c.program).expect("preseed hidden base program valid");
    }
}

#[test]
fn generate_diverse_lineage_produces_distinct_verified_lineages() {
    let mut s = 0x1234_5678_9ABC_DEF0u64;
    let mut targets = Vec::new();
    for _ in 0..12 {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        targets.push(((s >> 16) | (1u64 << 45)) & ((1u64 << 48) - 1));
    }
    targets.sort_unstable();
    targets.dedup();
    let puzzle = Puzzle {
        id: "diverse_lineage_48".to_owned(),
        starting_values: vec![3, 13, 29],
        targets,
        value_limit: 1_000_000_000_000_000,
        registers: 48,
    };
    let prof = analyze_puzzle(&puzzle);
    let mut ts = TargetScratch::default();
    let mut hashes = std::collections::HashSet::new();
    let mut ok_count = 0usize;

    for seed in 1u64..=6 {
        let cfg = DiverseLineageConfig {
            seed: seed * 1_000_003,
            max_beam_width: 96,
            allow_preseed: true,
            tag: "beam_dict_lineage",
        };
        if let Some(cand) = generate_diverse_lineage(&puzzle, &prof, &cfg, &mut ts) {
            assert!(cand.peak_regs <= 48);
            verify_program(&puzzle, &cand.program).expect("diverse lineage valid");
            hashes.insert(cand.dag.edge_hash);
            ok_count += 1;
        }
    }
    assert!(
        ok_count >= 4,
        "expected >=4 feasible lineages, got {ok_count}"
    );
    assert!(
        hashes.len() >= 2,
        "expected >=2 distinct lineage hashes, got {}",
        hashes.len()
    );
}
