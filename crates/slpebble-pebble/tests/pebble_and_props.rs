//! Register boundary and property tests for `slpebble-pebble`.

use proptest::prelude::*;
use slpebble_core::{
    NodeId, NodeKind, Op, Puzzle, Reg, ValueDag, checked_apply, verify_dag, verify_program,
};
use slpebble_pebble::{
    CompressedDag, DEFAULT_BEAM_WIDTH, DEFAULT_MAX_SPLITS, PebbleResult, canonicalize_pebble_safe,
    color_schedule, eval_order, eval_order_trace, eval_tier1a_best_unchecked,
    eval_tier1a_or_1b_best_unchecked, find_exact_min_peak_bnb, rematerialize_bottleneck,
    schedule_tier1a, schedule_tier1b, schedule_tier2a,
};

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

fn bf_dfs(
    dag: &ValueDag,
    op_nodes: &[usize],
    preds: &[Vec<usize>],
    used: &mut [bool],
    cur: &mut Vec<NodeId>,
    best: &mut u8,
) {
    if cur.len() == op_nodes.len() {
        let (peak, _, _) = eval_order(dag, cur);
        if peak < *best {
            *best = peak;
        }
        return;
    }
    for &v in op_nodes {
        if !used[v] && preds[v].iter().all(|&p| used[p]) {
            used[v] = true;
            cur.push(NodeId(v as u32));
            bf_dfs(dag, op_nodes, preds, used, cur, best);
            cur.pop();
            used[v] = false;
        }
    }
}

fn bruteforce_exact_min_peak(dag: &ValueDag) -> u8 {
    let n = dag.nodes.len();
    let op_nodes: Vec<usize> = dag
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, node)| matches!(node.kind, NodeKind::Op { .. }).then_some(i))
        .collect();
    if op_nodes.is_empty() {
        return 0;
    }

    let mut preds = vec![vec![]; n];
    for &i in &op_nodes {
        if let NodeKind::Op { left, right, .. } = dag.nodes[i].kind {
            if matches!(dag.nodes[left.index()].kind, NodeKind::Op { .. }) {
                preds[i].push(left.index());
            }
            if right != left && matches!(dag.nodes[right.index()].kind, NodeKind::Op { .. }) {
                preds[i].push(right.index());
            }
        }
    }

    let mut best = u8::MAX;
    let mut used = vec![false; n];
    let mut cur = Vec::with_capacity(op_nodes.len());
    bf_dfs(dag, &op_nodes, &preds, &mut used, &mut cur, &mut best);
    best
}

#[test]
fn theorem2_bruteforce_exact_audit_small_dags() {
    for seed in 1u64..=24 {
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(13);
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let n_starts = 2 + (next_u64() % 3) as usize;
        let starts: Vec<u64> = (0..n_starts).map(|i| 2 + (i as u64) * 3).collect();
        let value_limit = 1_000_000u64;
        let mut p = Puzzle {
            id: format!("bf_{seed}"),
            starting_values: starts,
            targets: vec![],
            value_limit,
            registers: 48,
        };
        let (mut dag, _) = ValueDag::with_roots(&p);

        let target_ops = 5 + (next_u64() % 4) as usize;
        let mut attempts = 0usize;
        while dag.op_count() < target_ops && attempts < 200 {
            attempts += 1;
            let len = dag.nodes.len();
            let a = NodeId((next_u64() as usize % len) as u32);
            let b = NodeId((next_u64() as usize % len) as u32);
            let op = match next_u64() % 4 {
                0 => Op::Add,
                1 => Op::Sub,
                2 => Op::Mul,
                _ => Op::Div,
            };
            if let Some(val) = checked_apply(
                op,
                dag.nodes[a.index()].val,
                dag.nodes[b.index()].val,
                value_limit,
            ) {
                dag.push_op(val, op, a, b);
            }
        }
        let mut targets: Vec<u64> = dag
            .nodes
            .iter()
            .filter(|n| matches!(n.kind, NodeKind::Op { .. }))
            .map(|n| n.val)
            .collect();
        targets.sort_unstable();
        targets.dedup();
        if targets.is_empty() {
            continue;
        }
        if targets.len() > 3 {
            targets.truncate(3);
        }
        p.targets = targets;
        dag.canonicalize(&p).unwrap();
        if dag.op_count() == 0 || dag.op_count() > 9 {
            continue;
        }

        let bf_min = bruteforce_exact_min_peak(&dag);
        let (bnb_ord, bnb_min, proven) = find_exact_min_peak_bnb(&dag, u8::MAX, false, 100_000);
        assert!(proven, "seed {seed}: BnB did not exhaust small DAG");
        assert_eq!(bnb_min, bf_min, "seed {seed}: BnB peak != brute-force");
        let ord = bnb_ord.unwrap();
        assert_eq!(eval_order(&dag, &ord).0, bf_min);
        let (prog, colored_peak) = color_schedule(&dag, &ord).unwrap();
        assert_eq!(colored_peak, bf_min);
        verify_program(&p, &prog).unwrap();

        let _ = CompressedDag::from_dag(&dag);
        if let PebbleResult::Feasible { peak_regs, program } = schedule_tier1a(&p, &dag).unwrap() {
            assert!(peak_regs >= bf_min);
            verify_program(&p, &program).unwrap();
        }
        if let PebbleResult::Feasible { peak_regs, program } =
            schedule_tier1b(&p, &dag, DEFAULT_BEAM_WIDTH).unwrap()
        {
            assert!(peak_regs >= bf_min);
            verify_program(&p, &program).unwrap();
        }
        if let PebbleResult::Feasible { peak_regs, program } =
            schedule_tier2a(&p, &dag, None).unwrap()
        {
            assert!(peak_regs >= bf_min);
            verify_program(&p, &program).unwrap();
        }
    }
}

#[test]
fn tier2b_rematerialization_rescues_49_reg_bottleneck_and_is_preserved() {
    // Construct a strict chain requiring 49 live values without splitting `one = r0 / r0`:
    // 47 roots (r0..r46): v1 = r0/r0 (48 live), c1 = v1+v1 (49 live since final still needs v1),
    // followed by c2..c48 consuming r0..r46, final = c48 + v1, tail = final + r46.
    // Use values `100_000 + 100*i` (all 0 mod 100, bounded quotient < 2) so no chain value
    // (`2 or 3 mod 100`) equals any 1-step operation over roots.
    let starts: Vec<u64> = (0..47u64).map(|i| 100_000 + i * 100).collect();
    assert_eq!(starts.len(), 47);

    let mut dag = ValueDag::new();
    let roots: Vec<NodeId> = (0..47u8)
        .map(|i| dag.push_root(starts[i as usize], reg(i)))
        .collect();

    let v1 = dag.push_op(1, Op::Div, roots[0], roots[0]);
    let mut cur = dag.push_op(2, Op::Add, v1, v1);
    let mut cur_val = 2u64;
    for i in 0..47usize {
        cur_val += starts[i];
        cur = dag.push_op(cur_val, Op::Add, cur, roots[i]);
    }
    let fin_val = cur_val + 1;
    let fin = dag.push_op(fin_val, Op::Add, cur, v1);
    let tail_val = fin_val + starts[46];
    dag.push_op(tail_val, Op::Add, fin, roots[46]);
    dag.recompute_hashes();

    let puzzle = Puzzle {
        id: "tier2b_rescue".to_owned(),
        starting_values: starts,
        targets: vec![tail_val],
        value_limit: 20_000_000_000,
        registers: 48,
    };
    verify_dag(&puzzle, &dag).unwrap();

    // Tiers 1A, 1B, and 2A all prove 49 registers unavoidable without duplication.
    assert!(matches!(
        schedule_tier1a(&puzzle, &dag).unwrap(),
        PebbleResult::Infeasible { peak_regs: 49, .. }
    ));
    assert!(matches!(
        schedule_tier1b(&puzzle, &dag, DEFAULT_BEAM_WIDTH).unwrap(),
        PebbleResult::Infeasible { peak_regs: 49, .. }
    ));
    assert!(matches!(
        schedule_tier2a(&puzzle, &dag, None).unwrap(),
        PebbleResult::Infeasible {
            peak_regs: 49,
            proven_exact: true,
            ..
        }
    ));

    // Tier 2B splits `v1` at cost +1 op (recomputing 1 = r46/r46 later) to achieve <= 48 regs.
    let (mut split_dag, res) =
        rematerialize_bottleneck(&puzzle, &dag, None, DEFAULT_MAX_SPLITS).unwrap();
    match res {
        PebbleResult::Rematerialized {
            program,
            peak_regs,
            extra_ops,
        } => {
            assert!(peak_regs <= 48);
            assert!(extra_ops >= 1);
            verify_program(&puzzle, &program).unwrap();
        }
        other => panic!("expected Rematerialized, got {other:?}"),
    }

    assert!(split_dag.multi_instance);
    let guard_res = canonicalize_pebble_safe(&puzzle, &mut split_dag).unwrap();
    assert!(guard_res.is_feasible());
    assert!(split_dag.multi_instance);
    if let PebbleResult::Feasible { program, peak_regs } = guard_res {
        assert!(peak_regs <= 48);
        verify_program(&puzzle, &program).unwrap();
    }
}

#[test]
fn theorem2_bruteforce_exact_audit_14_op_layered_dag() {
    // Construct a structured 14-op balanced binary/layered reduction DAG (8 leaves + 6 pairwise trees)
    // whose valid permutation space is tractable for full brute-force audit.
    let starts: Vec<u64> = vec![3, 5, 7, 11, 13, 17, 19, 23];
    let mut dag = ValueDag::new();
    let r: Vec<NodeId> = starts
        .iter()
        .enumerate()
        .map(|(i, &v)| dag.push_root(v, reg(i as u8)))
        .collect();
    // Layer 1 (4 disjoint pairs -> 4 ops)
    let p0 = dag.push_op(starts[0] + starts[1], Op::Add, r[0], r[1]); // 8
    let p1 = dag.push_op(starts[2] + starts[3], Op::Add, r[2], r[3]); // 18
    let p2 = dag.push_op(starts[4] + starts[5], Op::Add, r[4], r[5]); // 30
    let p3 = dag.push_op(starts[6] + starts[7], Op::Add, r[6], r[7]); // 42
    // Layer 2 (4 cross links -> 4 ops)
    let q0 = dag.push_op(8 * 18, Op::Mul, p0, p1); // 144
    let q1 = dag.push_op(30 * 42, Op::Mul, p2, p3); // 1260
    let q2 = dag.push_op(18 + 30, Op::Add, p1, p2); // 48
    let q3 = dag.push_op(8 + 42, Op::Add, p0, p3); // 50
    // Layer 3 (4 ops)
    let s0 = dag.push_op(144 + 1260, Op::Add, q0, q1); // 1404
    let s1 = dag.push_op(48 * 50, Op::Mul, q2, q3); // 2400
    let s2 = dag.push_op(1404 + 2400, Op::Add, s0, s1); // 3804
    let s3 = dag.push_op(1260 - 144, Op::Sub, q1, q0); // 1116
    // Layer 4 (2 ops -> total 14 ops!)
    let u0 = dag.push_op(3804 - 1116, Op::Sub, s2, s3); // 2688
    let fin_v = 2688 + starts[0];
    dag.push_op(fin_v, Op::Add, u0, r[0]);
    dag.recompute_hashes();
    // Wait s3 is unused unless consumed in fin; make u0 use s3 and s2, and fin = u0 + p0 (already 2696), or just target both u0 and (s2 - 8):
    let puzzle = Puzzle {
        id: "bf_14".to_owned(),
        starting_values: starts,
        targets: vec![fin_v],
        value_limit: 100_000,
        registers: 48,
    };
    dag.canonicalize(&puzzle).unwrap();
    // Note: keep op_count <= 14 (`bf_dfs` checks all valid topological orderings).
    assert_eq!(dag.op_count(), 14);
    let bf_min = bruteforce_exact_min_peak(&dag);
    let (_, bnb_min, proven) = find_exact_min_peak_bnb(&dag, u8::MAX, false, 200_000);
    assert!(proven);
    assert_eq!(bnb_min, bf_min);
}

#[test]
fn order_eval_reg_cost_and_large_peak_saturation() {
    let (p47, dag47) = build_48_live_puzzle(false, false);
    let r1a = schedule_tier1a(&p47, &dag47).unwrap();
    assert!(r1a.is_feasible());
    let op_order: Vec<NodeId> = dag47
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| matches!(n.kind, NodeKind::Op { .. }).then_some(NodeId(i as u32)))
        .collect();
    let ev = eval_order_trace(&dag47, &op_order, true);
    assert_eq!(ev.r_step.len(), op_order.len());
    if ev.peak <= 48 {
        assert_eq!(ev.reg_cost(), 0);
    } else {
        let expected_near: usize = ev.r_step.iter().map(|&r| r.saturating_sub(46)).sum();
        assert_eq!(ev.reg_cost(), 16 * (ev.peak - 48) + expected_near);
    }

    // Build an op chain holding > 256 live values simultaneously to check u8::MAX saturation.
    let mut wide_dag = ValueDag::new();
    let r0 = wide_dag.push_root(2, reg(0));
    let mut leaves = Vec::with_capacity(260);
    let mut cur = r0;
    for k in 1..=260u64 {
        cur = wide_dag.push_op(k * 2 + 2, Op::Add, cur, r0);
        leaves.push(cur);
    }
    // Consume leaves[0] last so >= 260 intermediates stay live simultaneously.
    let mut acc = leaves[1];
    let mut acc_val = wide_dag.nodes[acc.index()].val;
    for &leaf in &leaves[2..] {
        acc_val += wide_dag.nodes[leaf.index()].val;
        acc = wide_dag.push_op(acc_val, Op::Add, acc, leaf);
    }
    acc_val += wide_dag.nodes[leaves[0].index()].val;
    wide_dag.push_op(acc_val, Op::Add, acc, leaves[0]);

    let wide_ops: Vec<NodeId> = wide_dag
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| matches!(n.kind, NodeKind::Op { .. }).then_some(NodeId(i as u32)))
        .collect();
    let (peak_u8, _, _) = eval_order(&wide_dag, &wide_ops);
    assert_eq!(peak_u8, u8::MAX);
    let wide_ev = eval_order_trace(&wide_dag, &wide_ops, false);
    assert!(wide_ev.peak >= 260);
}

#[test]
fn compressed_dag_uses_sethi_ullman_order() {
    let mut dag = ValueDag::new();
    let r0 = dag.push_root(2, reg(0));
    let r1 = dag.push_root(3, reg(1));
    let r2 = dag.push_root(5, reg(2));
    let r3 = dag.push_root(7, reg(3));

    // Lighter left tree (1 op): 2 + 3 = 5.
    let left_light = dag.push_op(5, Op::Add, r0, r1);
    // Heavier right tree (demand 2): (5+7)=12, (2*3)=6 (not needed; make (5+7)*(r2+r3? use distinct leaves)).
    let r4 = dag.push_root(11, reg(4));
    let r5 = dag.push_root(13, reg(5));
    let b1 = dag.push_op(12, Op::Add, r2, r3);
    let b2 = dag.push_op(24, Op::Add, r4, r5);
    let right_heavy = dag.push_op(288, Op::Mul, b1, b2);
    let _top = dag.push_op(293, Op::Add, left_light, right_heavy);

    let comp = CompressedDag::from_dag(&dag);
    let all_super: Vec<usize> = (0..comp.super_nodes.len()).collect();
    let expanded = comp.expand_order(&all_super);
    assert_eq!(expanded.len(), dag.op_count());
    let (peak, _, _) = eval_order(&dag, &expanded);
    assert_eq!(
        peak, 6,
        "heavier subtree first must yield minimal tree demand"
    );
}

#[test]
fn tier2b_uses_general_2op_root_split_and_excludes_bottleneck_consumed_nodes() {
    // 48 roots: r0 = 1_000_307 has strictly a 2-op live recipe (r1 * r2 + r3) with no 1-op recipe
    // (100, 10_003, 7, 1_000_307 share no pairwise 1-op relation, including self-ops).
    // All remaining roots r4..r47 are large spaced values so only r0..r3 are cleanly rematerializable.
    let mut starts = vec![1_000_307u64, 100, 10_003, 7];
    for i in 0..44u64 {
        starts.push(1_000_000_000 + 10_000 * (i * i + i + 3));
    }
    assert_eq!(starts.len(), 48);

    let mut dag = ValueDag::new();
    let roots: Vec<NodeId> = (0..48u8)
        .map(|i| dag.push_root(starts[i as usize], reg(i)))
        .collect();

    // First op creates peak = 49 (all 48 roots still referenced after this step).
    // Consume r4 at step 1 and r5 at step 2 so both die immediately after the bottleneck window
    // without offering a 1-op recipe for r5; each of r0..r3 has strictly a 2-op recipe from the other 3.
    let mut cur_val = starts[4] + starts[5];
    let mut cur = dag.push_op(cur_val, Op::Add, roots[4], roots[5]);
    cur_val += starts[4];
    cur = dag.push_op(cur_val, Op::Add, cur, roots[4]);
    cur_val += starts[5];
    cur = dag.push_op(cur_val, Op::Add, cur, roots[5]);
    for i in 6..48usize {
        cur_val += starts[i];
        cur = dag.push_op(cur_val, Op::Add, cur, roots[i]);
    }
    // Consume r0, r1, r2, r3 only after the bottleneck window ends.
    for i in [0usize, 1, 2, 3] {
        cur_val += starts[i];
        cur = dag.push_op(cur_val, Op::Add, cur, roots[i]);
    }
    dag.recompute_hashes();

    let puzzle = Puzzle {
        id: "tier2b_root_2op".to_owned(),
        starting_values: starts,
        targets: vec![cur_val],
        value_limit: 500_000_000_000,
        registers: 48,
    };
    verify_dag(&puzzle, &dag).unwrap();
    assert!(matches!(
        schedule_tier1a(&puzzle, &dag).unwrap(),
        PebbleResult::Infeasible { peak_regs: 49, .. }
    ));

    let (mut split_dag, res) =
        rematerialize_bottleneck(&puzzle, &dag, None, DEFAULT_MAX_SPLITS).unwrap();
    match res {
        PebbleResult::Rematerialized {
            program,
            peak_regs,
            extra_ops,
        } => {
            assert!(peak_regs <= 48);
            assert_eq!(extra_ops, 2);
            verify_program(&puzzle, &program).unwrap();
        }
        other => panic!("expected Rematerialized, got {other:?}"),
    }
    verify_dag(&puzzle, &split_dag).unwrap();
    let guard_res = canonicalize_pebble_safe(&puzzle, &mut split_dag).unwrap();
    assert!(guard_res.is_feasible());
}

#[test]
fn tier2b_backtracks_across_multi_split_50_reg_bottleneck() {
    // 47 roots (r0..r46) + v1 = r0/r0 + v2 = v1+v1 both needed again at the end force peak = 50.
    // Values are spaced multiples of 100 so v1 and v2 are rematerialized across depth 2 (50 -> 49 -> 48).
    let starts: Vec<u64> = (0..47u64).map(|i| 100_000 + i * 100).collect();
    let mut dag = ValueDag::new();
    let roots: Vec<NodeId> = (0..47u8)
        .map(|i| dag.push_root(starts[i as usize], reg(i)))
        .collect();

    let v1 = dag.push_op(1, Op::Div, roots[0], roots[0]);
    let v2 = dag.push_op(2, Op::Add, v1, v1);
    let mut cur_val = 4u64;
    let mut cur = dag.push_op(cur_val, Op::Add, v2, v2);
    for i in 0..47usize {
        cur_val += starts[i];
        cur = dag.push_op(cur_val, Op::Add, cur, roots[i]);
    }
    cur_val += 1;
    cur = dag.push_op(cur_val, Op::Add, cur, v1);
    cur_val += 2;
    cur = dag.push_op(cur_val, Op::Add, cur, v2);
    cur_val += starts[46];
    dag.push_op(cur_val, Op::Add, cur, roots[46]);
    dag.recompute_hashes();

    let puzzle = Puzzle {
        id: "tier2b_depth2_50reg".to_owned(),
        starting_values: starts,
        targets: vec![cur_val],
        value_limit: 20_000_000_000,
        registers: 48,
    };
    verify_dag(&puzzle, &dag).unwrap();
    assert!(matches!(
        schedule_tier1a(&puzzle, &dag).unwrap(),
        PebbleResult::Infeasible { peak_regs: 50, .. }
    ));

    let (split_dag, res) =
        rematerialize_bottleneck(&puzzle, &dag, None, DEFAULT_MAX_SPLITS).unwrap();
    match res {
        PebbleResult::Rematerialized {
            program,
            peak_regs,
            extra_ops,
        } => {
            assert!(peak_regs <= 48);
            assert!(extra_ops >= 2);
            verify_program(&puzzle, &program).unwrap();
        }
        other => panic!("expected depth-2 Rematerialized, got {other:?}"),
    }
    verify_dag(&puzzle, &split_dag).unwrap();
}

#[test]
fn eval_tier1a_and_1b_best_unchecked_matches_eval_order_trace() {
    let (_, dag48) = build_48_live_puzzle(false, false);
    let (o1a_ok, e1a_ok) = eval_tier1a_best_unchecked(&dag48).unwrap();
    assert_eq!(e1a_ok, eval_order_trace(&dag48, &o1a_ok, false));
    assert!(e1a_ok.peak <= 48);
    assert_eq!(e1a_ok.reg_cost(), 0);

    let (_, dag49) = build_48_live_puzzle(true, false);
    let (o1a, e1a) = eval_tier1a_best_unchecked(&dag49).unwrap();
    assert_eq!(e1a, eval_order_trace(&dag49, &o1a, false));
    assert!(e1a.peak >= 49);
    assert!(e1a.reg_cost() > 0);

    let (o1ab, e1ab) = eval_tier1a_or_1b_best_unchecked(&dag49, 16).unwrap();
    assert_eq!(e1ab, eval_order_trace(&dag49, &o1ab, false));
    assert!(
        (e1ab.peak, e1ab.overflow_steps, e1ab.reg_cost())
            <= (e1a.peak, e1a.overflow_steps, e1a.reg_cost())
    );
}
