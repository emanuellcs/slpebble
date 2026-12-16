//! Ring 1 boundary tests and Ring 2 property tests for `slpebble-core`.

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
}
