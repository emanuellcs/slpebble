//! Boundary and property tests for `slpebble-core`.

use proptest::prelude::*;
use slpebble_core::{
    Instruction, LinearProgram, MAX_CELL_BYTES, MAX_INSTRUCTIONS, MAX_VALUE_LIMIT, Op, Puzzle, Reg,
    ValueDag, VerifyError, checked_apply, lift_program_to_dag, verify_dag, verify_program,
};

fn reg(i: u8) -> Reg {
    Reg::new(i).expect("valid test register")
}

fn example_puzzle() -> Puzzle {
    Puzzle {
        id: "example_0001".to_owned(),
        starting_values: vec![3],
        targets: vec![1, 2, 5, 8],
        value_limit: 9,
        registers: 48,
    }
}

#[test]
fn worked_example_0001_passes_end_to_end() {
    let p = example_puzzle();
    let json = r#"[["/",0,0,1],["-",0,1,2],["+",0,2,3],["+",0,3,4]]"#;
    let prog = LinearProgram::from_json_str(json).expect("parse example_0001");
    let stats = verify_program(&p, &prog).expect("verify example_0001");
    assert_eq!(stats.instructions, 4);
    assert_eq!(stats.covered_at_start, 0);

    let mut dag = lift_program_to_dag(&p, &prog).expect("lift example_0001");
    assert_eq!(dag.op_count(), 4);
    dag.canonicalize(&p).expect("canonicalize example_0001");
    assert_eq!(dag.op_count(), 4);
    verify_dag(&p, &dag).expect("verify dag");
    assert_eq!(prog.to_json_string().unwrap(), json);
}

#[test]
fn overflow_and_value_limit_traps() {
    let lim = MAX_VALUE_LIMIT;
    let p = Puzzle {
        id: "lim_test".to_owned(),
        starting_values: vec![1_000_000_000_000, 1_000_000_000, 2, lim],
        targets: vec![lim],
        value_limit: lim,
        registers: 48,
    };

    // Product exceeding u64::MAX and transient overshoot before division must fail.
    let overshoot = LinearProgram::new(vec![
        Instruction::new(Op::Mul, reg(0), reg(1), reg(4)), // 1e21 > 1e18 (and > u64::MAX)
        Instruction::new(Op::Div, reg(4), reg(2), reg(5)),
    ]);
    assert!(matches!(
        verify_program(&p, &overshoot),
        Err(VerifyError::IllegalArithmetic { step: 0, .. })
    ));

    // Exact value_limit equality is legal, value_limit + 1 is illegal.
    let p_add = Puzzle {
        id: "add_edge".to_owned(),
        starting_values: vec![lim - 1, 1, 2],
        targets: vec![lim],
        value_limit: lim,
        registers: 48,
    };
    let ok = LinearProgram::new(vec![Instruction::new(Op::Add, reg(0), reg(1), reg(3))]);
    assert!(verify_program(&p_add, &ok).is_ok());
    let over = LinearProgram::new(vec![Instruction::new(Op::Add, reg(0), reg(2), reg(3))]);
    assert!(matches!(
        verify_program(&p_add, &over),
        Err(VerifyError::IllegalArithmetic { step: 0, .. })
    ));
}

#[test]
fn subtraction_division_and_self_op_rules() {
    let p = Puzzle {
        id: "ops_test".to_owned(),
        starting_values: vec![7, 3, 21],
        targets: vec![1, 14, 4],
        value_limit: 100,
        registers: 48,
    };

    let legal = LinearProgram::new(vec![
        Instruction::new(Op::Sub, reg(0), reg(1), reg(3)), // 7 - 3 = 4
        Instruction::new(Op::Add, reg(0), reg(0), reg(0)), // 7 + 7 = 14 (in-place overwrite)
        Instruction::new(Op::Div, reg(2), reg(2), reg(2)), // 21 / 21 = 1 (in-place overwrite)
    ]);
    assert!(verify_program(&p, &legal).is_ok());

    for bad_inst in [
        Instruction::new(Op::Sub, reg(0), reg(0), reg(4)), // 7 - 7 = 0 illegal
        Instruction::new(Op::Sub, reg(1), reg(0), reg(4)), // 3 - 7 < 0 illegal
        Instruction::new(Op::Div, reg(0), reg(1), reg(4)), // 7 / 3 non-exact illegal
        Instruction::new(Op::Add, reg(0), reg(4), reg(5)), // reg 4 undefined
    ] {
        let prog = LinearProgram::new(vec![bad_inst]);
        assert!(verify_program(&p, &prog).is_err());
    }
}

#[test]
fn duplicate_starts_and_initially_covered_targets() {
    let p = Puzzle {
        id: "dup_start".to_owned(),
        starting_values: vec![5, 9, 5],
        targets: vec![5, 10],
        value_limit: 50,
        registers: 48,
    };
    // Target 5 is already covered; using slot 2 (duplicate 5) + slot 0 (5) = 10, overwriting slot 0.
    let prog = LinearProgram::new(vec![Instruction::new(Op::Add, reg(2), reg(0), reg(0))]);
    let stats = verify_program(&p, &prog).expect("legal duplicate start usage");
    assert_eq!(stats.covered_at_start, 1);

    let mut dag = lift_program_to_dag(&p, &prog).expect("lift dup start");
    dag.canonicalize(&p).expect("canonicalize dup start");
    assert_eq!(dag.op_count(), 1);
    verify_dag(&p, &dag).expect("verified normalized dag");

    // 0-instruction puzzle when all targets are already in starting_values.
    let p_zero = Puzzle {
        id: "zero_ops".to_owned(),
        starting_values: vec![4, 9],
        targets: vec![4, 9],
        value_limit: 10,
        registers: 48,
    };
    let empty = LinearProgram::default();
    assert!(verify_program(&p_zero, &empty).is_ok());
    let mut dag_zero = lift_program_to_dag(&p_zero, &empty).unwrap();
    dag_zero.canonicalize(&p_zero).unwrap();
    assert_eq!(dag_zero.op_count(), 0);
}

#[test]
fn program_length_and_byte_limits() {
    let p = Puzzle {
        id: "limits".to_owned(),
        starting_values: vec![1],
        targets: vec![2],
        value_limit: 100_000,
        registers: 48,
    };

    let inst = Instruction::new(Op::Add, reg(0), reg(0), reg(1));
    let at_4096 = LinearProgram::new(vec![inst; MAX_INSTRUCTIONS]);
    assert!(verify_program(&p, &at_4096).is_ok());

    let at_4097 = LinearProgram::new(vec![inst; MAX_INSTRUCTIONS + 1]);
    assert!(matches!(
        verify_program(&p, &at_4097),
        Err(VerifyError::TooManyInstructions { .. })
    ));
    assert!(matches!(
        at_4097.to_json_string(),
        Err(VerifyError::TooManyInstructions { .. })
    ));

    // Confirm raw JSON cell ceiling enforcement at 131,072 vs 131,073 bytes.
    let filler = " ".repeat(MAX_CELL_BYTES - 2);
    let ok_json = format!("[{filler}]");
    assert_eq!(ok_json.len(), MAX_CELL_BYTES);
    assert!(LinearProgram::from_json_str(&ok_json).is_ok());

    let too_big_json = format!("[ {filler}]");
    assert_eq!(too_big_json.len(), MAX_CELL_BYTES + 1);
    assert!(matches!(
        LinearProgram::from_json_str(&too_big_json),
        Err(VerifyError::CellBytesExceeded { .. })
    ));
}

#[test]
fn tight_headroom_helpers() {
    let p_tight = Puzzle {
        id: "tight".to_owned(),
        starting_values: vec![3],
        targets: vec![1000],
        value_limit: 1025,
        registers: 48,
    };
    assert!(p_tight.is_tight());
    assert_eq!(p_tight.slack(1000), 25);
    assert_eq!(p_tight.max_multiplier(500), 2);
    assert!(!p_tight.can_multiply(500, 3));

    let p_loose = Puzzle {
        id: "loose".to_owned(),
        starting_values: vec![3],
        targets: vec![1000],
        value_limit: 1026,
        registers: 48,
    };
    assert!(!p_loose.is_tight());
}

proptest! {
    #[test]
    fn random_dag_canonicalization_preserves_semantics(
        seed_vals in prop::collection::vec(2u64..50, 2..=6),
        steps in prop::collection::vec((0usize..64, 0usize..64, 0usize..4), 5..40)
    ) {
        let value_limit = 10_000_000u64;
        let mut p = Puzzle {
            id: "prop".to_owned(),
            starting_values: seed_vals,
            targets: vec![],
            value_limit,
            registers: 48,
        };
        let (mut dag, _) = ValueDag::with_roots(&p);
        for (ia, ib, op_i) in steps {
            let n = dag.nodes.len();
            let left = slpebble_core::NodeId((ia % n) as u32);
            let right = slpebble_core::NodeId((ib % n) as u32);
            let op = match op_i {
                0 => Op::Add,
                1 => Op::Sub,
                2 => Op::Mul,
                _ => Op::Div,
            };
            let lv = dag.nodes[left.index()].val;
            let rv = dag.nodes[right.index()].val;
            if let Some(res) = checked_apply(op, lv, rv, value_limit) {
                dag.push_op(res, op, left, right);
            }
        }
        let mut targets: Vec<u64> = dag.nodes.iter().map(|n| n.val).collect();
        targets.sort_unstable();
        targets.dedup();
        if targets.len() > 16 {
            targets.truncate(16);
        }
        p.targets = targets;
        let before_ops = dag.op_count();
        dag.canonicalize(&p).unwrap();
        prop_assert!(dag.op_count() <= before_ops);
        verify_dag(&p, &dag).unwrap();
    }

    #[test]
    fn compact_json_len_matches_serde_json(
        triples in prop::collection::vec((0u8..48, 0u8..48, 0u8..48, 0usize..4), 0..200)
    ) {
        let insts: Vec<Instruction> = triples
            .into_iter()
            .map(|(a, b, d, op_i)| {
                let op = match op_i {
                    0 => Op::Add,
                    1 => Op::Sub,
                    2 => Op::Mul,
                    _ => Op::Div,
                };
                Instruction::new(op, reg(a), reg(b), reg(d))
            })
            .collect();
        let prog = LinearProgram::new(insts);
        prop_assert_eq!(prog.compact_json_len(), prog.to_json_string().unwrap().len());
    }
}

#[test]
fn guarded_and_unguarded_cse_terminate_with_zero_consumer_duplicate_target() {
    // Both `keep` and `dup` cover target `16` with equal ops or dup chosen by DCE;
    // guarded and unguarded CSE must terminate cleanly instead of looping.
    let p = Puzzle {
        id: "cse_loop".to_owned(),
        starting_values: vec![2, 4],
        targets: vec![16],
        value_limit: 1_000,
        registers: 48,
    };
    let mut dag = ValueDag::new();
    let r0 = dag.push_root(2, reg(0));
    let r1 = dag.push_root(4, reg(1));
    let four_a = dag.push_op(4, Op::Add, r0, r0);
    let eight_a = dag.push_op(8, Op::Mul, r0, four_a);
    let _t_dup = dag.push_op(16, Op::Mul, r0, eight_a);
    let _t_keep = dag.push_op(16, Op::Mul, r1, r1);
    dag.multi_instance = true;

    let mut unguarded = dag.clone();
    unguarded.multi_instance = false;
    unguarded.canonicalize(&p).unwrap();
    assert_eq!(unguarded.op_count(), 1);
    verify_dag(&p, &unguarded).unwrap();

    // Guarded CSE rejecting all merges must also terminate.
    let mut guarded_reject = dag.clone();
    guarded_reject
        .canonicalize_with_guard(&p, |_| false)
        .unwrap();
    verify_dag(&p, &guarded_reject).unwrap();

    // Guarded CSE accepting merges must reduce cleanly and terminate.
    dag.canonicalize_with_guard(&p, |_| true).unwrap();
    assert_eq!(dag.op_count(), 1);
    verify_dag(&p, &dag).unwrap();
}

#[test]
fn dce_excludes_roots_from_ancestor_counts_and_preserves_root_split() {
    let p = Puzzle {
        id: "root_bias_18".to_owned(),
        starting_values: vec![2, 3, 5, 10],
        targets: vec![18],
        value_limit: 1_000,
        registers: 48,
    };
    let mut dag = ValueDag::new();
    let x2 = dag.push_root(2, reg(0));
    let x3 = dag.push_root(3, reg(1));
    let x5 = dag.push_root(5, reg(2));
    let x10 = dag.push_root(10, reg(3));
    // Candidate 1 (3 ops, 1 root x2): old node count = 4, Op-only ancestor count = 3.
    let o1 = dag.push_op(4, Op::Add, x2, x2);
    let o2 = dag.push_op(16, Op::Mul, o1, o1);
    let _c1 = dag.push_op(18, Op::Add, o2, x2);
    // Candidate 2 (2 ops, 3 roots x3, x5, x10): old node count = 5, Op-only ancestor count = 2.
    let m1 = dag.push_op(8, Op::Add, x3, x5);
    let _c2 = dag.push_op(18, Op::Add, m1, x10);
    dag.multi_instance = true;
    dag.canonicalize(&p).unwrap();
    assert_eq!(dag.op_count(), 2);
    verify_dag(&p, &dag).unwrap();
}

#[test]
fn root_split_and_recomputation_multi_instance_preserved() {
    let p = Puzzle {
        id: "root_split".to_owned(),
        starting_values: vec![3, 5],
        targets: vec![8, 9],
        value_limit: 100,
        registers: 48,
    };
    // Overwrite reg 0 with 5+3=8, then recompute starting value 3 = 8-5, then 9 = 3*3.
    let prog = LinearProgram::new(vec![
        Instruction::new(Op::Add, reg(0), reg(1), reg(0)),
        Instruction::new(Op::Sub, reg(0), reg(1), reg(2)),
        Instruction::new(Op::Mul, reg(2), reg(2), reg(3)),
    ]);
    let mut dag = lift_program_to_dag(&p, &prog).unwrap();
    assert!(
        dag.multi_instance,
        "recomputing root 3 must set multi_instance"
    );
    dag.canonicalize(&p).unwrap();
    assert!(
        dag.multi_instance,
        "unguarded canonicalize must preserve split root op"
    );
    assert_eq!(dag.op_count(), 3);
    verify_dag(&p, &dag).unwrap();
}

#[test]
fn verify_dag_rejects_duplicate_root_register() {
    let p = Puzzle {
        id: "dup_root_reg".to_owned(),
        starting_values: vec![3],
        targets: vec![6],
        value_limit: 20,
        registers: 48,
    };
    let mut dag = ValueDag::new();
    let r0a = dag.push_root(3, reg(0));
    let r0b = dag.push_root(3, reg(0));
    dag.push_op(6, Op::Add, r0a, r0b);
    assert!(verify_dag(&p, &dag).is_err());
}

#[test]
fn root_dominance_prefers_already_live_roots() {
    let p = Puzzle {
        id: "live_pref".to_owned(),
        starting_values: vec![2, 3, 4, 6, 100],
        targets: vec![1200, 12],
        value_limit: 5_000,
        registers: 48,
    };
    let mut dag = ValueDag::new();
    let r0 = dag.push_root(2, reg(0));
    let r3 = dag.push_root(6, reg(3));
    let r4 = dag.push_root(100, reg(4));
    let four = dag.push_op(4, Op::Add, r0, r0);
    let eight = dag.push_op(8, Op::Mul, r0, four);
    // 12 built in 3 ops (and r3=6 is live via a dummy consumer? No, target 6 isn't needed; make target 1206 = 1200 + 6).
    let twelve = dag.push_op(12, Op::Add, eight, four);
    let big = dag.push_op(1200, Op::Mul, twelve, r4);
    dag.push_op(1206, Op::Add, big, r3);
    let mut p2 = p.clone();
    p2.targets = vec![1206];
    // Guard rejects adding new roots (> 3 roots); `12 = 2 * 6` uses already-live r0 and r3 (<= 3 roots),
    // while `12 = 3 * 4` would pull in dead roots r1 and r2 (> 3 roots).
    dag.canonicalize_with_guard(&p2, |trial| {
        trial
            .nodes
            .iter()
            .filter(|n| matches!(n.kind, slpebble_core::NodeKind::Root { .. }))
            .count()
            <= 3
    })
    .unwrap();
    assert_eq!(dag.op_count(), 3);
    verify_dag(&p2, &dag).unwrap();
}
