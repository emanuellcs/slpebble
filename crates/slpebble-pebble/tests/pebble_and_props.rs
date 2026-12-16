//! Ring 1 register boundary tests and Ring 2 property tests for `slpebble-pebble`.

use proptest::prelude::*;
use slpebble_core::{NodeId, Op, Puzzle, Reg, ValueDag, checked_apply, verify_dag, verify_program};
use slpebble_pebble::{PebbleResult, canonicalize_pebble_safe, schedule_tier1a};

fn reg(i: u8) -> Reg {
    Reg::new(i).unwrap()
}

fn build_48_live_puzzle(all_48_used_in_chain: bool, self_op_last: bool) -> (Puzzle, ValueDag) {
    let starts: Vec<u64> = (10u64..58u64).collect();
    let mut dag = ValueDag::new();
    let roots: Vec<NodeId> = (0..48u8)
        .map(|i| dag.push_root(starts[i as usize], reg(i)))
        .collect();

    let mut targets = Vec::new();
    if self_op_last {
        // Root 47 dies immediately inside self-op `roots[47] * roots[47]` (D_t != empty, peak = 48).
        let sq = starts[47] * starts[47];
        dag.push_op(sq, Op::Mul, roots[47], roots[47]);
        targets.push(sq);

        let mut acc = roots[0];
        let mut acc_val = starts[0];
        for i in 1..47usize {
            acc_val += starts[i];
            acc = dag.push_op(acc_val, Op::Add, acc, roots[i]);
        }
        targets.push(acc_val);
    } else if all_48_used_in_chain {
        // All 48 roots are needed by the final chain, so the extra sink forces peak 49.
        dag.push_op(starts[0] + starts[1], Op::Add, roots[0], roots[1]);
        targets.push(starts[0] + starts[1]);

        let mut acc = roots[0];
        let mut acc_val = starts[0];
        for i in 1..48usize {
            acc_val += starts[i];
            acc = dag.push_op(acc_val, Op::Add, acc, roots[i]);
        }
        targets.push(acc_val);
    } else {
        // Only 47 roots are active; the fresh sink target uses slot 47 (peak = 48).
        dag.push_op(starts[0] + starts[1], Op::Add, roots[0], roots[1]);
        targets.push(starts[0] + starts[1]);

        let mut acc = roots[0];
        let mut acc_val = starts[0];
        for i in 1..47usize {
            acc_val += starts[i];
            acc = dag.push_op(acc_val, Op::Add, acc, roots[i]);
        }
        targets.push(acc_val);
    }

    targets.sort_unstable();
    let puzzle = Puzzle {
        id: "sink_48".to_owned(),
        starting_values: starts,
        targets,
        value_limit: 1_000_000,
        registers: 48,
    };
    dag.recompute_hashes();
    (puzzle, dag)
}

#[test]
fn sink_target_47_vs_48_and_self_op_theorem2() {
    let (p47, dag47) = build_48_live_puzzle(false, false);
    let res47 = schedule_tier1a(&p47, &dag47).unwrap();
    assert!(matches!(
        res47,
        PebbleResult::Feasible { peak_regs: 48, .. }
    ));
    if let PebbleResult::Feasible { program, .. } = res47 {
        verify_program(&p47, &program).unwrap();
    }

    let (p48_bad, dag48_bad) = build_48_live_puzzle(true, false);
    let res48_bad = schedule_tier1a(&p48_bad, &dag48_bad).unwrap();
    assert!(matches!(
        res48_bad,
        PebbleResult::Infeasible { peak_regs: 49, .. }
    ));

    let (p48_self, dag48_self) = build_48_live_puzzle(false, true);
    let res48_self = schedule_tier1a(&p48_self, &dag48_self).unwrap();
    assert!(matches!(
        res48_self,
        PebbleResult::Feasible { peak_regs: 48, .. }
    ));
    if let PebbleResult::Feasible { program, .. } = res48_self {
        verify_program(&p48_self, &program).unwrap();
    }
}

#[test]
fn canonicalize_pebble_safe_merges_when_feasible() {
    let starts = vec![3, 5, 7];
    let mut dag = ValueDag::new();
    let r0 = dag.push_root(3, reg(0));
    let r1 = dag.push_root(5, reg(1));
    let r2 = dag.push_root(7, reg(2));

    let c1 = dag.push_op(8, Op::Add, r0, r1);
    let one = dag.push_op(1, Op::Div, r0, r0);
    let c2 = dag.push_op(8, Op::Add, one, r2);
    dag.push_op(11, Op::Add, c1, r0);
    dag.push_op(13, Op::Add, c2, r1);
    dag.multi_instance = true;

    let p = Puzzle {
        id: "guard_merge".to_owned(),
        starting_values: starts,
        targets: vec![11, 13],
        value_limit: 100,
        registers: 48,
    };

    let mut unguarded = dag.clone();
    unguarded.canonicalize(&p).unwrap();
    assert!(unguarded.multi_instance);
    assert_eq!(unguarded.op_count(), 5);

    let res = canonicalize_pebble_safe(&p, &mut dag).unwrap();
    assert!(res.is_feasible());
    assert!(!dag.multi_instance);
    assert_eq!(dag.op_count(), 3);
    verify_dag(&p, &dag).unwrap();
}

#[test]
fn canonicalize_with_guard_preserves_required_split_on_rejection() {
    // Two duplicate pairs: value 8 (must stay split) and value 14 (safe to merge).
    let starts = vec![3, 5, 7];
    let mut dag = ValueDag::new();
    let r0 = dag.push_root(3, reg(0));
    let r1 = dag.push_root(5, reg(1));
    let r2 = dag.push_root(7, reg(2));

    let split_a = dag.push_op(8, Op::Add, r0, r1);
    let one = dag.push_op(1, Op::Div, r0, r0);
    let split_b = dag.push_op(8, Op::Add, one, r2);
    let dup14_a = dag.push_op(14, Op::Add, r2, r2);
    let dup14_b = dag.push_op(14, Op::Add, r2, r2);

    let t1 = dag.push_op(22, Op::Add, split_a, dup14_a);
    let t2 = dag.push_op(112, Op::Mul, split_b, dup14_b);
    let _ = (t1, t2);
    dag.multi_instance = true;

    let p = Puzzle {
        id: "guard_reject".to_owned(),
        starting_values: starts,
        targets: vec![22, 112],
        value_limit: 200,
        registers: 48,
    };

    // Simulate a pebbling oracle that rejects merging value 8 (requires >= 2 copies of 8).
    dag.canonicalize_with_guard(&p, |trial| {
        trial.nodes.iter().filter(|n| n.val == 8).count() >= 2
    })
    .unwrap();

    // Value 14 was safely merged, while value 8 kept both split instances and multi_instance stayed true.
    assert!(dag.multi_instance);
    assert_eq!(dag.nodes.iter().filter(|n| n.val == 8).count(), 2);
    assert_eq!(dag.nodes.iter().filter(|n| n.val == 14).count(), 1);
    verify_dag(&p, &dag).unwrap();
}

proptest! {
    #[test]
    fn random_wide_dags_schedule_and_verify(
        starts in prop::collection::vec(2u64..40, 2..=8),
        steps in prop::collection::vec((0usize..128, 0usize..128, 0usize..4), 10..60)
    ) {
        let value_limit = 100_000_000u64;
        let mut p = Puzzle {
            id: "pebble_prop".to_owned(),
            starting_values: starts,
            targets: vec![],
            value_limit,
            registers: 48,
        };
        let (mut dag, _) = ValueDag::with_roots(&p);
        for (ia, ib, op_i) in steps {
            let n = dag.nodes.len();
            let left = NodeId((ia % n) as u32);
            let right = NodeId((ib % n) as u32);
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
        if targets.len() > 24 {
            targets.truncate(24);
        }
        p.targets = targets;

        let res = canonicalize_pebble_safe(&p, &mut dag).unwrap();
        verify_dag(&p, &dag).unwrap();
        if let PebbleResult::Feasible { program, peak_regs } = res {
            prop_assert!(peak_regs <= 48);
            verify_program(&p, &program).unwrap();
        }
    }
}
