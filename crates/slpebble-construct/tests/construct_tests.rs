//! Unit and integration tests for algebraic fingerprinting, baseline fallback, and Solvers A-E.

use proptest::prelude::*;
use slpebble_construct::{
    ConstructConfig, PuzzleClass, analyze_puzzle, build_baseline_candidate, construct_portfolio,
    solve_independent_portfolio, solve_multiplicative_portfolio, solve_radix_portfolio_with,
    solve_shared_portfolio, solve_tiny_ida,
};
use slpebble_core::{Puzzle, verify_program};
use slpebble_mitm_cpu::{FrontierScratch, TargetScratch};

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
        });
        prop_assert!(!out.candidates.is_empty());
        let best = &out.candidates[0];
        prop_assert!(verify_program(&puzzle, &best.program).is_ok());
    }
}
